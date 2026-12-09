#pragma once
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <cmath>
#include <cfenv>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/mma.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cutlass/util/device_memory.h"
#include <cuda_runtime.h>
#include "reading_model_json.h"
#include "conv2d_configs.h"
#include "linear_configs.h"
#include "device_launch_parameters.h"
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>
#include "requantize_gpu.cuh"
#include "maxpool_gpu.cuh"
#include "dequant_gpu.cuh"
#include <filesystem>
#include <type_traits>

// the fields the requant stage needs, independent of the layer type
struct RequantParams
{
	std::string name;        // layer name, used in error messages
	std::string out;         // output tensor name (key in the shape map)
	std::string mult_file;
	std::string bias_file;
	int  q_min = 0;
	int  q_max = 0;
	int  out_channels = 0;   // K for conv, N_out for linear
	bool out_packed = false; // write two 4-bit values per byte
};

inline RequantParams get_requant_params(const Layer& L)
{
	RequantParams p;

	switch (L.kind)
	{
	case OpKind::Conv:
		p.name = L.conv.name;
		p.out = L.conv.out;
		p.mult_file = L.conv.mult_file;
		p.bias_file = L.conv.bias_file;
		p.q_min = L.conv.requant_min;
		p.q_max = L.conv.requant_max;
		p.out_channels = L.conv.weight_shape[0];      // {K, R, S, C}
		p.out_packed = L.conv.out_packed;
		break;

	case OpKind::Linear:
		// the final layer produces float logits and has no requant range
		if (L.linear.out_dtype == "float32")
			throw std::runtime_error(L.linear.name
				+ ": float32 output, use the dequantization kernel instead of requant.");
		p.name = L.linear.name;
		p.out = L.linear.out;
		p.mult_file = L.linear.mult_file;
		p.bias_file = L.linear.bias_file;
		p.q_min = L.linear.requant_min;
		p.q_max = L.linear.requant_max;
		p.out_channels = L.linear.weight_shape[0];    // {N_out, K_in}
		p.out_packed = L.linear.out_packed;
		break;

	default:
		throw std::runtime_error("requant kernel was given a layer that is not a conv or linear.");
	}

	return p;
}

class dequantInt32ToFloat_kernel
{
public:
	dequantInt32ToFloat_kernel(const Layer& l,
		const std::map<std::string, std::vector<int>>& shapes,
		const std::string& dir)
		: name_(l.linear.name)
	{
		if (l.kind != OpKind::Linear || l.linear.out_dtype != "float32")
			throw std::runtime_error("dequant kernel needs a linear layer with float32 output.");
		if (l.linear.out_packed)
			throw std::runtime_error(name_ + ": float32 output cannot be packed.");

		const std::vector<int>& s = shapes.at(l.linear.out);     // {N, 1, 1, N_out}
		N_out_ = s[3];
		total_ = s[0] * s[1] * s[2] * s[3];

		if (N_out_ != l.linear.weight_shape[0])
			throw std::runtime_error(name_ + ": N_out in the shape map != N_out in the weights.");

		try { allocate(dir, l.linear); }
		catch (...) { release(); throw; }
	}

	~dequantInt32ToFloat_kernel() { release(); }
	dequantInt32ToFloat_kernel(const dequantInt32ToFloat_kernel&) = delete;
	dequantInt32ToFloat_kernel& operator=(const dequantInt32ToFloat_kernel&) = delete;

	void run(const int32_t* d_acc, cudaStream_t stream = nullptr) const
	{
		if (d_acc == nullptr)
			throw std::runtime_error(name_ + ": null accumulator pointer.");

		const int threads = 128;
		const int blocks = (total_ + threads - 1) / threads;
		dequant_int32_to_float_kernel << <blocks, threads, 0, stream >> > (
			d_acc, out_, mult_, bias_, N_out_, total_);
		const cudaError_t st = cudaGetLastError();
		if (st != cudaSuccess)
			throw std::runtime_error(name_ + ": dequant launch failed: " + cudaGetErrorString(st));
	}

	float* output_device_ptr() const { return out_; }
	size_t output_elements() const { return size_t(total_); }

private:
	void allocate(const std::string& dir, const LinearOp& op)
	{
		auto m = read_binary_file<float>(dir + "/" + op.mult_file, N_out_);
		auto b = read_binary_file<float>(dir + "/" + op.bias_file, N_out_);
		if (cudaMalloc(&mult_, N_out_ * sizeof(float)) != cudaSuccess ||
			cudaMalloc(&bias_, N_out_ * sizeof(float)) != cudaSuccess ||
			cudaMalloc(&out_, total_ * sizeof(float)) != cudaSuccess)
			throw std::runtime_error(name_ + ": cudaMalloc failed");
		cudaMemcpy(mult_, m.data(), N_out_ * sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(bias_, b.data(), N_out_ * sizeof(float), cudaMemcpyHostToDevice);
	}

	void release()
	{
		cudaFree(mult_); mult_ = nullptr;
		cudaFree(bias_); bias_ = nullptr;
		cudaFree(out_);  out_ = nullptr;
	}

	std::string name_;
	float* mult_ = nullptr;
	float* bias_ = nullptr;
	float* out_ = nullptr;
	int N_out_ = 0, total_ = 0;
};


class requantizeInt32ToInt8_kernel
{
public:

	requantizeInt32ToInt8_kernel(const Layer& in_layer,
		const std::map<std::string, std::vector<int>>& in_tensor_shape_map,
		const std::string& in_model_directory)
		: p_(get_requant_params(in_layer)),
		tensor_shape_map(in_tensor_shape_map),
		model_directory(in_model_directory)
	{
		if (p_.q_min < 0 || p_.q_max > 255)
			throw std::runtime_error(p_.name + ": requant range [" + std::to_string(p_.q_min)
				+ ", " + std::to_string(p_.q_max) + "] does not fit in uint8");

		// a packed output holds 4-bit values only
		if (p_.out_packed && p_.q_max > 15)
			throw std::runtime_error(p_.name + ": packed output needs q_max <= 15, got "
				+ std::to_string(p_.q_max));

		// a constructor that throws never runs the destructor,
		// so free anything already allocated before rethrowing
		try { allocateMem(); }
		catch (...) { release(); throw; }
	}

	~requantizeInt32ToInt8_kernel() { release(); }
	requantizeInt32ToInt8_kernel(const requantizeInt32ToInt8_kernel&) = delete;
	requantizeInt32ToInt8_kernel& operator=(const requantizeInt32ToInt8_kernel&) = delete;

	// d_acc: the int32 accumulators from the conv or linear kernel
	void run(const int32_t* d_acc, cudaStream_t stream = nullptr) const
	{
		if (d_acc == nullptr)
			throw std::runtime_error(p_.name + ": null accumulator pointer.");

		const int threads = 256;

		if (p_.out_packed)
		{
			// one thread per output byte (two adjacent channels)
			const int pairs = total_ / 2;
			const int blocks = (pairs + threads - 1) / threads;
			requant_int32_to_uint4_packed_kernel << <blocks, threads, 0, stream >> > (
				d_acc, outDevice_, multDevice_, biasDevice_, K_, pairs, p_.q_min, p_.q_max);
		}
		else
		{
			const int blocks = (total_ + threads - 1) / threads;
			requant_int32_to_int8_kernel << <blocks, threads, 0, stream >> > (
				d_acc, outDevice_, multDevice_, biasDevice_, K_, total_, p_.q_min, p_.q_max);
		}

		const cudaError_t st = cudaGetLastError();
		if (st != cudaSuccess)
			throw std::runtime_error(p_.name + ": requant launch failed: "
				+ cudaGetErrorString(st));
	}

	uint8_t* output_device_ptr() const { return outDevice_; }
	size_t   output_elements()   const { return size_t(total_); }      // logical values
	size_t   output_bytes()      const { return size_t(out_bytes_); }  // bytes in the buffer
	bool     output_packed()     const { return p_.out_packed; }

private:

	static std::vector<float> read_float_file(const std::string& path, size_t count)
	{
		std::ifstream f(path, std::ios::binary);
		if (!f)
			throw std::runtime_error("Could not open file: " + path);

		std::vector<float> data(count);
		f.read(reinterpret_cast<char*>(data.data()), count * sizeof(float));

		if (!f)
			throw std::runtime_error("File too short (expected " + std::to_string(count)
				+ " floats): " + path);
		return data;
	}

	static void check(cudaError_t st, const char* what)
	{
		if (st != cudaSuccess)
			throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(st));
	}

	void allocateMem()
	{
		// conv output: {N, P, Q, K}, linear output: {N, 1, 1, N_out}
		// both have the channel / feature count as the last (fastest) index
		const std::vector<int>& s = tensor_shape_map.at(p_.out);
		K_ = s[3];
		total_ = s[0] * s[1] * s[2] * s[3];

		if (K_ != p_.out_channels)
			throw std::runtime_error(p_.name + ": channels in shape map != channels in weights");

		// packing pairs adjacent channels, so K (and therefore total_) must be even
		if (p_.out_packed && (K_ % 2 != 0))
			throw std::runtime_error(p_.name + ": packed output needs an even channel count");

		// bytes in the output buffer: half as many when two 4-bit values share a byte
		out_bytes_ = p_.out_packed ? total_ / 2 : total_;

		std::vector<float> multHost = read_float_file(model_directory + "/" + p_.mult_file, K_);
		std::vector<float> biasHost = read_float_file(model_directory + "/" + p_.bias_file, K_);

		check(cudaMalloc(&multDevice_, K_ * sizeof(float)), "cudaMalloc(mult)");
		check(cudaMalloc(&biasDevice_, K_ * sizeof(float)), "cudaMalloc(bias)");
		check(cudaMalloc(&outDevice_, out_bytes_ * sizeof(uint8_t)), "cudaMalloc(out)");

		check(cudaMemcpy(multDevice_, multHost.data(), K_ * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(mult)");
		check(cudaMemcpy(biasDevice_, biasHost.data(), K_ * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(bias)");
	}

	void release()
	{
		cudaFree(multDevice_); multDevice_ = nullptr;   // cudaFree(nullptr) is a safe no-op
		cudaFree(biasDevice_); biasDevice_ = nullptr;
		cudaFree(outDevice_);  outDevice_ = nullptr;
	}

	RequantParams p_;
	std::map<std::string, std::vector<int>> tensor_shape_map;
	std::string model_directory;

	float* multDevice_ = nullptr;
	float* biasDevice_ = nullptr;
	uint8_t* outDevice_ = nullptr;

	int K_ = 0;
	int total_ = 0;        // logical number of output values
	int out_bytes_ = 0;    // bytes actually allocated for the output
};


class maxpool2d_kernel
{
public:

	maxpool2d_kernel(const Layer& in_layer,
		const std::map<std::string, std::vector<int>>& in_tensor_shape_map,
		const std::string& in_model_directory)
		: layer(in_layer),
		tensor_shape_map(in_tensor_shape_map),
		model_directory(in_model_directory)
	{
		if (layer.kind != OpKind::MaxPool)
			throw std::runtime_error("maxpool2d_kernel was given a layer that is not a maxpool.");

		// a constructor that throws never runs the destructor,
		// so free anything already allocated before rethrowing
		try { configure(); allocateMem(); }
		catch (...) { release(); throw; }
	}

	~maxpool2d_kernel() { release(); }
	maxpool2d_kernel(const maxpool2d_kernel&) = delete;
	maxpool2d_kernel& operator=(const maxpool2d_kernel&) = delete;

	// d_in: NHWC activations in the format the manifest describes
	// (packed nibbles when in_packed, one uint8 per value otherwise)
	void run(const uint8_t* d_in, cudaStream_t stream = nullptr) const
	{
		if (d_in == nullptr)
			throw std::runtime_error(layer.pool.name + ": null input pointer.");

		const int threads = 256;

		if (packed_)
		{
			// one thread per output byte (two adjacent channels)
			const int blocks = (out_bytes_ + threads - 1) / threads;
			maxpool_nhwc_uint4_packed_kernel << <blocks, threads, 0, stream >> > (
				d_in, outDevice_,
				H_, W_, C_ / 2, P_, Q_,
				kernel_, stride_, padding_,
				out_bytes_);
		}
		else
		{
			const int blocks = (total_ + threads - 1) / threads;
			maxpool_nhwc_uint8_kernel << <blocks, threads, 0, stream >> > (
				d_in, outDevice_,
				H_, W_, C_, P_, Q_,
				kernel_, stride_, padding_,
				total_);
		}

		const cudaError_t st = cudaGetLastError();
		if (st != cudaSuccess)
			throw std::runtime_error(layer.pool.name + ": launch failed: " + cudaGetErrorString(st));
		// no synchronize here: launches on the same stream run in order
	}

	uint8_t* output_device_ptr() const { return outDevice_; }
	size_t   output_elements()   const { return size_t(total_); }       // logical values
	size_t   output_bytes()      const { return size_t(out_bytes_); }   // bytes in the buffer
	bool     output_packed()     const { return packed_; }

private:

	static void check(cudaError_t st, const char* what)
	{
		if (st != cudaSuccess)
			throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(st));
	}

	// reads the shapes and pooling parameters, and validates them
	void configure()
	{
		const MaxPoolOp& pool = layer.pool;
		const std::vector<int>& in_shape = tensor_shape_map.at(pool.in);     // {N, H, W, C}
		const std::vector<int>& out_shape = tensor_shape_map.at(pool.out);   // {N, P', Q', C}

		N_ = in_shape[0];  H_ = in_shape[1];  W_ = in_shape[2];  C_ = in_shape[3];
		P_ = out_shape[1]; Q_ = out_shape[2];

		if (pool.kernel[0] != pool.kernel[1] ||
			pool.stride[0] != pool.stride[1] ||
			pool.padding[0] != pool.padding[1])
			throw std::runtime_error(pool.name + ": only square kernel/stride/padding supported.");

		kernel_ = pool.kernel[0];
		stride_ = pool.stride[0];
		padding_ = pool.padding[0];

		if (out_shape[0] != N_ || out_shape[3] != C_)
			throw std::runtime_error(pool.name + ": batch or channels changed.");

		if (P_ != (H_ + 2 * padding_ - kernel_) / stride_ + 1 ||
			Q_ != (W_ + 2 * padding_ - kernel_) / stride_ + 1)
			throw std::runtime_error(pool.name + ": shape map disagrees with the pooling formula.");

		// packing: maxpool keeps the bit-width, so input and output must agree
		if (pool.in_packed != pool.out_packed)
			throw std::runtime_error(pool.name + ": in_packed and out_packed must match.");
		packed_ = pool.out_packed;

		// packing pairs adjacent channels, so C must be even
		if (packed_ && (C_ % 2 != 0))
			throw std::runtime_error(pool.name + ": packed pooling needs an even channel count.");

		total_ = N_ * P_ * Q_ * C_;                       // logical output values
		out_bytes_ = packed_ ? total_ / 2 : total_;       // bytes in the output buffer
	}

	void allocateMem()
	{
		check(cudaMalloc(&outDevice_, out_bytes_ * sizeof(uint8_t)), "cudaMalloc(out)");
	}

	void release()
	{
		cudaFree(outDevice_);  outDevice_ = nullptr;    // cudaFree(nullptr) is a safe no-op
	}

	Layer layer;
	std::map<std::string, std::vector<int>> tensor_shape_map;
	std::string model_directory;

	uint8_t* outDevice_ = nullptr;

	int N_ = 0, H_ = 0, W_ = 0, C_ = 0;     // input
	int P_ = 0, Q_ = 0;                     // pooled output spatial size
	int kernel_ = 0, stride_ = 0, padding_ = 0;
	bool packed_ = false;                   // two 4-bit values per byte
	int total_ = 0;                         // N * P' * Q' * C   (logical values)
	int out_bytes_ = 0;                     // bytes allocated for the output
};



// ---------------------------------------------------------------------------
// Properties of the element types a config may use. An unsupported type fails to
// compile, because the primary template is only declared.
// ---------------------------------------------------------------------------
template <typename T> struct elem_traits;
template <> struct elem_traits<int8_t> { static constexpr int bits = 8; static constexpr bool is_signed = true; };
template <> struct elem_traits<uint8_t> { static constexpr int bits = 8; static constexpr bool is_signed = false; };
template <> struct elem_traits<cutlass::int4b_t> { static constexpr int bits = 4; static constexpr bool is_signed = true; };
template <> struct elem_traits<cutlass::uint4b_t> { static constexpr int bits = 4; static constexpr bool is_signed = false; };

inline size_t bytes_for_bits(size_t elems, int bits) { return (elems * size_t(bits) + 7) / 8; }


template <typename Cfg>
class conv2d_kernel
{
public:

	using ConfigType = conv_kernel_config<Cfg>;
	using Operation = typename ConfigType::Operation;

	using ElementInput = typename Cfg::ElementInputA;
	using ElementFilter = typename Cfg::ElementInputB;
	using ElementOutput = typename Cfg::ElementC;
	using ElementAccumulator = typename Cfg::ElementAccumulator;

	static constexpr int kInputBits = elem_traits<ElementInput>::bits;
	static constexpr int kFilterBits = elem_traits<ElementFilter>::bits;

	// the requant / dequant kernels read int32 accumulators
	static_assert(std::is_same<ElementOutput, int32_t>::value,
		"conv2d_kernel expects int32 output");

	conv2d_kernel(const Layer& in_layer,
		const std::map<std::string, std::vector<int>>& in_tensor_shape_map,
		const std::string& in_model_directory)
		: layer(in_layer),
		tensor_shape_map(in_tensor_shape_map),
		model_directory(in_model_directory)
	{
		if (layer.kind != OpKind::Conv)
			throw std::runtime_error("conv2d_kernel was given a layer that is not a conv.");

		validate_config();        // manifest vs. template config
		compute_problem_size();
		validate_problem();       // alignment and shape-map consistency
		allocate_tensors();
		fill_host_tensors();
	}

	// d_input points to the input activations in the format the config expects
	// (packed nibbles when ElementInput is a 4-bit type). The cast is safe because
	// validate_config() already proved that the layer's flags match the config.
	void run(void* d_input, cudaStream_t stream = nullptr)
	{
		if (d_input == nullptr)
			throw std::runtime_error(layer.conv.name + ": null input pointer.");

		using LayoutA = typename Cfg::LayoutInputA;

		cutlass::TensorRef<ElementInput, LayoutA> ref_a(
			reinterpret_cast<ElementInput*>(d_input),
			LayoutA::packed(problem_size.activation_extent()));

		typename Operation::Arguments args(
			problem_size,
			ref_a,
			tensor_b.device_ref(),
			tensor_c.device_ref(),
			tensor_d.device_ref(),
			typename Operation::EpilogueOutputOp::Params(1, 0));

		Operation op;
		cutlass::Status st = op.can_implement(args);
		if (st != cutlass::Status::kSuccess)
			throw std::runtime_error(layer.conv.name + ": can_implement failed: "
				+ cutlass::cutlassGetStatusString(st));

		cutlass::device_memory::allocation<uint8_t> workspace(op.get_workspace_size(args));

		st = op.initialize(args, workspace.get(), stream);
		if (st != cutlass::Status::kSuccess)
			throw std::runtime_error(layer.conv.name + ": initialize failed");

		st = op.run(stream);
		if (st != cutlass::Status::kSuccess)
			throw std::runtime_error(layer.conv.name + ": run failed");
	}

	ElementOutput* output_device_ptr() { return tensor_d.device_data(); }
	cutlass::Tensor4DCoord output_extent() const { return problem_size.output_extent(); }

private:

	Layer layer;
	std::map<std::string, std::vector<int>> tensor_shape_map;
	std::string model_directory;
	cutlass::conv::Conv2dProblemSize problem_size;

	cutlass::HostTensor<ElementFilter, typename Cfg::LayoutInputB> tensor_b;
	cutlass::HostTensor<ElementOutput, typename Cfg::LayoutC> tensor_c;
	cutlass::HostTensor<ElementOutput, typename Cfg::LayoutC> tensor_d;

	[[noreturn]] void fail(const std::string& msg) const
	{
		throw std::runtime_error(layer.conv.name + ": " + msg);
	}

	// ---- 1. the manifest must describe exactly what this config computes ----
	void validate_config() const
	{
		const Conv2dOp& c = layer.conv;

		// input activations
		if (c.in_bits > kInputBits)
			fail("input has " + std::to_string(c.in_bits) + " bits but the config holds only "
				+ std::to_string(kInputBits));
		if (c.in_signed != elem_traits<ElementInput>::is_signed)
			fail(std::string("input signedness mismatch: manifest says ")
				+ (c.in_signed ? "signed" : "unsigned") + ", config uses the opposite");
		if (c.in_packed != (kInputBits == 4))
			fail("in_packed flag disagrees with the config's input element type");

		// weights
		if (c.w_bits > kFilterBits)
			fail("weights have " + std::to_string(c.w_bits) + " bits but the config holds only "
				+ std::to_string(kFilterBits));
		if (c.weight_packed != (kFilterBits == 4))
			fail("weight_packed flag disagrees with the config's weight element type");

		// compute path: int4 only when both operands are 4-bit containers
		const bool cfg_int4 = (kInputBits == 4 && kFilterBits == 4);
		if (cfg_int4 != (c.compute == "int4"))
			fail("manifest compute path '" + c.compute + "' does not match this config");

		// tensor-core operands must have the same width
		if (kInputBits != kFilterBits)
			fail("config mixes operand widths, which the MMA does not support");

		if (c.weight_layout != "KRSC")
			fail("only KRSC weights are supported");
	}

	// ---- 2. problem size ----
	void compute_problem_size()
	{
		const std::vector<int>& in_shape = tensor_shape_map.at(layer.conv.in);
		const int N = in_shape[0], H = in_shape[1], W = in_shape[2], C = in_shape[3];
		const std::vector<int>& f = layer.conv.weight_shape;      // K, R, S, C

		if (C != f[3])
			fail("input channels do not match filter channels");

		problem_size = cutlass::conv::Conv2dProblemSize(
			{ N, H, W, C },
			{ f[0], f[1], f[2], f[3] },
			{ layer.conv.padding[0], layer.conv.padding[0], layer.conv.padding[1], layer.conv.padding[1] },
			{ layer.conv.stride[0], layer.conv.stride[1] },
			{ layer.conv.dilation[0], layer.conv.dilation[1] },
			cutlass::conv::Mode::kCrossCorrelation,
			1);
	}

	// ---- 3. what can only be checked once the problem size is known ----
	void validate_problem() const
	{
		const int C = problem_size.C;
		const int K = problem_size.K;

		// vector accesses along C need C to be a multiple of the alignment (in elements)
		if (C % Cfg::AlignmentA != 0)
			fail("C=" + std::to_string(C) + " is not a multiple of AlignmentA="
				+ std::to_string(Cfg::AlignmentA));
		if (C % Cfg::AlignmentB != 0)
			fail("C=" + std::to_string(C) + " is not a multiple of AlignmentB="
				+ std::to_string(Cfg::AlignmentB));

		// the epilogue writes int32 with this vector width along K
		constexpr int kEpiAlign = Cfg::EpilogueOp::kCount;
		if (K % kEpiAlign != 0)
			fail("K=" + std::to_string(K) + " is not a multiple of the epilogue width "
				+ std::to_string(kEpiAlign));

		// the shape map (used by requant) must agree with the conv geometry
		const std::vector<int>& os = tensor_shape_map.at(layer.conv.out);
		const cutlass::Tensor4DCoord oe = problem_size.output_extent();
		if (os[0] != oe.n() || os[1] != oe.h() || os[2] != oe.w() || os[3] != oe.c())
			fail("output shape in the shape map differs from CUTLASS's output extent");
	}

	void allocate_tensors()
	{
		tensor_b.reset(problem_size.filter_extent());
		tensor_c.reset(problem_size.output_extent());
		tensor_d.reset(problem_size.output_extent());
	}

	void fill_host_tensors()
	{
		const std::string weight_path = model_directory + "/" + layer.conv.weight_file;

		// the byte count follows from the element count and the BIT width
		const size_t elems = size_t(problem_size.K) * problem_size.R * problem_size.S * problem_size.C;
		const size_t weight_bytes = bytes_for_bits(elems, kFilterBits);

		if (size_t(tensor_b.size()) != elems)
			fail("HostTensor element count differs from the manifest's weight_shape");

		std::error_code ec;
		const auto file_bytes = std::filesystem::file_size(weight_path, ec);
		if (ec)
			fail("could not open weight file: " + weight_path);
		if (size_t(file_bytes) != weight_bytes)
			fail("weight file has " + std::to_string(file_bytes) + " bytes, expected "
				+ std::to_string(weight_bytes));

		std::ifstream weight_file(weight_path, std::ios::binary);
		if (!weight_file)
			fail("could not open weight file: " + weight_path);

		weight_file.read(reinterpret_cast<char*>(tensor_b.host_data()),
			static_cast<std::streamsize>(weight_bytes));
		if (!weight_file)
			fail("could not read enough weight data from: " + weight_path);

		cutlass::reference::host::TensorFill(tensor_c.host_view(), ElementOutput{ 0 });
		cutlass::reference::host::TensorFill(tensor_d.host_view(), ElementOutput{ 0 });

		tensor_b.sync_device();
		tensor_c.sync_device();
	}
};



template <typename Cfg>
class linear_kernel
{
public:
	using ElementInput = typename Cfg::ElementInputA;
	using ElementWeight = typename Cfg::ElementInputB;

	static constexpr int kInputBits = elem_traits<ElementInput>::bits;
	static constexpr int kWeightBits = elem_traits<ElementWeight>::bits;

	linear_kernel(const Layer& in_layer,
		const std::map<std::string, std::vector<int>>& shapes,
		const std::string& dir)
		: layer(in_layer)
	{
		if (layer.kind != OpKind::Linear)
			throw std::runtime_error("linear_kernel was given a layer that is not linear.");

		const LinearOp& l = layer.linear;
		const auto& in_shape = shapes.at(l.in);              // {N, 1, 1, K}
		M_ = in_shape[0];
		K_ = l.weight_shape[1];
		N_ = l.weight_shape[0];

		validate(in_shape, shapes.at(l.out));
		load_weights(dir);
		out_.reset(size_t(M_) * N_);
	}

	// d_in: activations in the format the config expects
	// (packed nibbles for 4-bit configs, one byte per value for 8-bit ones)
	void run(const void* d_in, cudaStream_t stream = nullptr)
	{
		if (d_in == nullptr)
			throw std::runtime_error(layer.linear.name + ": null input pointer.");

		typename Cfg::Gemm::Arguments args(
			{ M_, N_, K_ },
			{ reinterpret_cast<const ElementInput*>(d_in), K_ },          // A, lda = K
			{ reinterpret_cast<const ElementWeight*>(weights_.get()), K_ }, // B, ldb = K
			{ out_.get(), N_ },                                           // C (unused, beta = 0)
			{ out_.get(), N_ },                                           // D
			{ 1, 0 });

		typename Cfg::Gemm op;
		cutlass::Status st = op.can_implement(args);
		if (st != cutlass::Status::kSuccess)
			throw std::runtime_error(layer.linear.name + ": can_implement failed: "
				+ cutlass::cutlassGetStatusString(st));

		cutlass::device_memory::allocation<uint8_t> workspace(op.get_workspace_size(args));
		st = op.initialize(args, workspace.get(), stream);
		if (st != cutlass::Status::kSuccess)
			throw std::runtime_error(layer.linear.name + ": initialize failed");
		st = op(stream);
		if (st != cutlass::Status::kSuccess)
			throw std::runtime_error(layer.linear.name + ": run failed");
	}

	int32_t* output_device_ptr() { return out_.get(); }

private:
	[[noreturn]] void fail(const std::string& msg) const
	{
		throw std::runtime_error(layer.linear.name + ": " + msg);
	}

	void validate(const std::vector<int>& in_shape, const std::vector<int>& out_shape) const
	{
		const LinearOp& l = layer.linear;

		if (l.in_bits > kInputBits)   fail("input bits exceed the config's container");
		if (l.w_bits > kWeightBits)  fail("weight bits exceed the config's container");
		if (l.in_signed != elem_traits<ElementInput>::is_signed)
			fail("input signedness differs from the config");
		if (l.in_packed != (kInputBits == 4))
			fail("in_packed disagrees with the config's input type");
		if (l.weight_packed != (kWeightBits == 4))
			fail("weight_packed disagrees with the config's weight type");
		if (kInputBits != kWeightBits)
			fail("config mixes operand widths");
		if ((l.compute == "int4") != (kInputBits == 4 && kWeightBits == 4))
			fail("manifest compute path '" + l.compute + "' does not match this config");
		if (l.weight_layout != "NK")
			fail("only NK weights are supported");

		if (in_shape[1] * in_shape[2] * in_shape[3] != K_)
			fail("input feature count differs from weight K");
		if (K_ % Cfg::AlignmentA != 0 || K_ % Cfg::AlignmentB != 0)
			fail("K=" + std::to_string(K_) + " is not a multiple of the operand alignment");
		if (N_ % Cfg::kEpilogueAlign != 0)
			fail("N=" + std::to_string(N_) + " is not a multiple of the epilogue width "
				+ std::to_string(Cfg::kEpilogueAlign));
		if (out_shape[3] != N_)
			fail("output shape differs from weight N");
	}

	void load_weights(const std::string& dir)
	{
		const LinearOp& l = layer.linear;
		const std::string path = dir + "/" + l.weight_file;

		const size_t bytes = bytes_for_bits(size_t(N_) * K_, kWeightBits);
		std::vector<uint8_t> h_w = read_binary_file<uint8_t>(path, bytes);

		// the file must hold exactly this many bytes (catches stale or mis-packed files)
		std::error_code ec;
		const auto file_bytes = std::filesystem::file_size(path, ec);
		if (ec || size_t(file_bytes) != bytes)
			fail("weight file size " + std::to_string(ec ? 0 : size_t(file_bytes))
				+ " != expected " + std::to_string(bytes));

		weights_.reset(bytes);                   // raw bytes, reinterpreted in run()
		cutlass::device_memory::copy_to_device(weights_.get(), h_w.data(), bytes);
	}

	Layer layer;
	int M_ = 0, N_ = 0, K_ = 0;
	cutlass::device_memory::allocation<uint8_t> weights_;   // packed or unpacked bytes
	cutlass::device_memory::allocation<int32_t> out_;
};