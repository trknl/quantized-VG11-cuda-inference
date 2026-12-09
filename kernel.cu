#include <iostream>
#include <cstdlib>
#include <cstdint>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <cstdio>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <string>
#include <map>

#include <cutlass/cutlass.h>
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"

#include "cutlass/util/host_tensor.h"
#include "cutlass/util/device_memory.h"

#include "reading_model_json.h"
#include "conv2d_configs.h"
#include "io_utils.h"
#include "kernel_classes.h"   // conv2d_kernel, requantizeInt32ToInt8_kernel, maxpool2d_kernel

#include <functional>
#include <memory>

using Pipeline = std::vector<std::function<void()>>;
using ShapeMap = std::map<std::string, std::vector<int>>;

// a tensor to verify after the whole chain has run
struct Check
{
	std::string name;
	const uint8_t* ptr;
	size_t bytes;       // bytes in the device buffer
	bool packed;        // two 4-bit values per byte
	int channels;       // last dimension, only used to print k for mismatches
};

static size_t prod(const std::vector<int>& v)
{
	size_t n = 1;
	for (int x : v) n *= size_t(x);
	return n;
}

// ---------------------------------------------------------------------------
// helpers that build a kernel, append its run step, and return its output pointer
// ---------------------------------------------------------------------------
template <typename Cfg>
static const int32_t* add_conv(const Layer& l, const ShapeMap& shapes, const std::string& dir,
	void* in, Pipeline& pipeline)
{
	auto conv = std::make_shared<conv2d_kernel<Cfg>>(l, shapes, dir);
	pipeline.push_back([conv, in]() { conv->run(in); });
	return conv->output_device_ptr();
}

template <typename Cfg>
static const int32_t* add_linear(const Layer& l, const ShapeMap& shapes, const std::string& dir,
	const void* in, Pipeline& pipeline)
{
	auto lin = std::make_shared<linear_kernel<Cfg>>(l, shapes, dir);
	pipeline.push_back([lin, in]() { lin->run(in); });
	return lin->output_device_ptr();
}

// picks the conv config from the manifest
static const int32_t* add_conv_by_manifest(const Layer& l, const ShapeMap& shapes,
	const std::string& dir, void* in, Pipeline& pipeline)
{
	const Conv2dOp& c = l.conv;
	if (c.compute == "int4")
	{
		if (c.in_signed)
			throw std::runtime_error(c.name + ": signed int4 input is not supported by the configs");
		return add_conv<UInt4Int4ToInt32OpConfig>(l, shapes, dir, in, pipeline);
	}
	if (c.in_signed)
		return add_conv<Int8ToInt32OpConfig>(l, shapes, dir, in, pipeline);
	return add_conv<UInt8Int8ToInt32OpConfig>(l, shapes, dir, in, pipeline);
}

// picks the linear config from the manifest (epilogue width 4 when N % 4 == 0, else 2)
static const int32_t* add_linear_by_manifest(const Layer& l, const ShapeMap& shapes,
	const std::string& dir, const void* in, Pipeline& pipeline)
{
	const LinearOp& op = l.linear;
	const bool w4 = (op.weight_shape[0] % 4 == 0);

	if (op.compute == "int4")
	{
		if (op.in_signed)
			throw std::runtime_error(op.name + ": signed int4 input is not supported by the configs");
		return w4 ? add_linear<UInt4Int4LinearOpConfig<4>>(l, shapes, dir, in, pipeline)
			: add_linear<UInt4Int4LinearOpConfig<2>>(l, shapes, dir, in, pipeline);
	}
	if (op.in_signed)
		throw std::runtime_error(op.name + ": signed int8 linear input is not supported by the configs");
	return w4 ? add_linear<Uint8ToInt32LinearOpConfig<4>>(l, shapes, dir, in, pipeline)
		: add_linear<Uint8ToInt32LinearOpConfig<2>>(l, shapes, dir, in, pipeline);
}

// ---------------------------------------------------------------------------
// verification
// ---------------------------------------------------------------------------
static std::vector<uint8_t> download(const uint8_t* d_ptr, size_t bytes)
{
	std::vector<uint8_t> h(bytes);
	cudaError_t st = cudaMemcpy(h.data(), d_ptr, bytes, cudaMemcpyDeviceToHost);
	if (st != cudaSuccess)
		throw std::runtime_error(std::string("cudaMemcpy failed: ") + cudaGetErrorString(st));
	return h;
}

// compares one activation tensor with its golden files; returns max|diff| over values
static int compare_tensor(const Check& c, const std::string& dir)
{
	const std::vector<uint8_t> got = download(c.ptr, c.bytes);
	const size_t elems = c.packed ? c.bytes * 2 : c.bytes;

	// packed tensors: byte-for-byte check against the packed golden file
	size_t byte_bad = 0;
	if (c.packed)
	{
		std::vector<uint8_t> ref = read_binary_file<uint8_t>(
			dir + "/check/" + c.name + ".packed.bin", c.bytes);
		for (size_t j = 0; j < c.bytes; ++j)
			if (got[j] != ref[j]) ++byte_bad;
	}

	// value-by-value check against the unpacked golden file
	std::vector<uint8_t> ref = read_binary_file<uint8_t>(dir + "/check/" + c.name + ".bin", elems);
	size_t bad = 0, plus = 0, minus = 0;
	int max_diff = 0;
	for (size_t i = 0; i < elems; ++i)
	{
		const int g = c.packed ? ((got[i / 2] >> (4 * (i % 2))) & 0xF) : got[i];
		const int r = ref[i];
		if (g != r)
		{
			++bad;
			(g > r ? plus : minus)++;
			max_diff = std::max(max_diff, std::abs(g - r));
		}
	}

	std::cout << std::left << std::setw(14) << c.name << (c.packed ? " [packed]   " : " [unpacked] ")
		<< "mismatches=" << bad << "/" << elems << "  max|diff|=" << max_diff
		<< "  (+" << plus << " -" << minus << ")";
	if (c.packed) std::cout << "  byte mismatches=" << byte_bad;
	std::cout << "\n";
	return max_diff;
}





int main()
{
	const std::string model_directory =
		R"(C:\Users\MONSTER\Desktop\CUDA Quantization\Full Pipeline\)"
		R"(brevitas quantization\brevitas quantization\model_export_vgg11)";

	const std::string cifar_file =
		R"(C:\Users\MONSTER\Desktop\CUDA Quantization\Full Pipeline\pytorch inference\fp32_model_inference\data\cifar-10-batches-py\test_batch.bin)";
	const size_t image_index = 0;          // which test image to classify (0..9999)

	static const char* class_names[10] = {
		"airplane", "automobile", "bird", "cat", "deer",
		"dog", "frog", "horse", "ship", "truck" };

	try
	{
		// ---------------- load the model description ----------------
		std::vector<Layer> layers = parse_model("model.json", model_directory);
		ShapeMap shapes = get_tensor_shape_map(layers);

		const InputSpec& in = layers[0].input;
		const size_t in_elems = prod(in.shape_nhwc);
		const size_t in_bytes = in.packed ? in_elems / 2 : in_elems;

		cutlass::device_memory::allocation<uint8_t> d_in(in_bytes);

		// ---------------- build the pipeline ----------------
		Pipeline pipeline;
		uint8_t* cur = d_in.get();
		const float* d_logits = nullptr;
		size_t n_logits = 0;

		for (size_t li = 1; li < layers.size(); ++li)
		{
			const Layer& l = layers[li];

			if (l.kind == OpKind::Conv)
			{
				const int32_t* d_acc = add_conv_by_manifest(l, shapes, model_directory, cur, pipeline);
				auto requant = std::make_shared<requantizeInt32ToInt8_kernel>(l, shapes, model_directory);
				pipeline.push_back([requant, d_acc]() { requant->run(d_acc); });
				cur = requant->output_device_ptr();
			}
			else if (l.kind == OpKind::MaxPool)
			{
				auto pool = std::make_shared<maxpool2d_kernel>(l, shapes, model_directory);
				pipeline.push_back([pool, in = cur]() { pool->run(in); });
				cur = pool->output_device_ptr();
			}
			else if (l.kind == OpKind::Flatten)
			{
				// pure reshape: same buffer
			}
			else if (l.kind == OpKind::Linear)
			{
				const int32_t* d_acc = add_linear_by_manifest(l, shapes, model_directory, cur, pipeline);

				if (l.linear.out_dtype == "float32")
				{
					auto deq = std::make_shared<dequantInt32ToFloat_kernel>(l, shapes, model_directory);
					pipeline.push_back([deq, d_acc]() { deq->run(d_acc); });
					d_logits = deq->output_device_ptr();
					n_logits = deq->output_elements();
				}
				else
				{
					auto requant = std::make_shared<requantizeInt32ToInt8_kernel>(l, shapes, model_directory);
					pipeline.push_back([requant, d_acc]() { requant->run(d_acc); });
					cur = requant->output_device_ptr();
				}
			}
		}
		if (d_logits == nullptr)
			throw std::runtime_error("model has no float32 logits output");

		// ---------------- read one raw image: 1 label byte + 3072 CHW bytes ----------------
		const size_t rec_size = 3073;
		std::ifstream f(cifar_file, std::ios::binary);
		if (!f) throw std::runtime_error("cannot open " + cifar_file);
		f.seekg(std::streamoff(image_index * rec_size));
		std::vector<uint8_t> rec(rec_size);
		f.read(reinterpret_cast<char*>(rec.data()), rec_size);
		if (!f) throw std::runtime_error("could not read image record");

		const int label = rec[0];
		const uint8_t* pix = rec.data() + 1;

		// ---------------- quantize the input (normalize, divide by scale, round, clamp) ----------------
		const float mean[3] = { 0.4914f, 0.4822f, 0.4465f };
		const float stdv[3] = { 0.2470f, 0.2435f, 0.2616f };

		const int H = in.shape_nhwc[1], W = in.shape_nhwc[2], Cp = in.shape_nhwc[3];
		const bool sgn = (in.dtype[0] != 'u');
		const int qmin = sgn ? -(1 << (in.bits - 1)) : 0;
		const int qmax = sgn ? (1 << (in.bits - 1)) - 1 : (1 << in.bits) - 1;

		std::vector<int> v(size_t(H) * W * Cp, 0);          // padded channels stay 0
		for (int h = 0; h < H; ++h)
			for (int w = 0; w < W; ++w)
				for (int c = 0; c < 3; ++c)
				{
					const float x = pix[c * H * W + h * W + w] / 255.0f;
					const float n = (x - mean[c]) / stdv[c];
					const int q = int(rintf(n / in.scale));
					v[(size_t(h) * W + w) * Cp + c] = std::min(std::max(q, qmin), qmax);
				}

		std::vector<uint8_t> q(in_bytes);
		if (in.packed)                                      // element 0 in the low nibble
			for (size_t i = 0; i < in_bytes; ++i)
				q[i] = uint8_t((v[2 * i] & 0xF) | ((v[2 * i + 1] & 0xF) << 4));
		else
			for (size_t i = 0; i < in_bytes; ++i)
				q[i] = uint8_t(int8_t(v[i]));

		cudaMemcpy(d_in.get(), q.data(), in_bytes, cudaMemcpyHostToDevice);

		// ---------------- inference ----------------
		for (auto& step : pipeline)
			step();

		std::vector<float> logits(n_logits);
		cudaMemcpy(logits.data(), d_logits, n_logits * sizeof(float), cudaMemcpyDeviceToHost);

		// ---------------- result ----------------
		int pred = 0;
		for (size_t i = 1; i < n_logits; ++i)
			if (logits[i] > logits[pred]) pred = int(i);

		for (size_t i = 0; i < n_logits; ++i)
			std::cout << "logit[" << i << "] = " << logits[i] << "\n";

		std::cout << "\npredicted: " << pred << " (" << class_names[pred] << ")\n"
			<< "label    : " << label << " (" << class_names[label] << ")\n";
		return 0;
	}
	catch (const std::exception& e)
	{
		std::cerr << "Error: " << e.what() << "\n";
		return 1;
	}
}