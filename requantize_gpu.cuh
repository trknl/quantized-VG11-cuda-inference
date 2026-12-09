#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>
#include "reading_model_json.h"


__global__ void requant_int32_to_int8_kernel(
	const int32_t* __restrict__ acc,    // accumulators (tensor D), N x P x Q x K, int32
	uint8_t* __restrict__ out,			// requantized activations, N x P x Q x K, int8
	const float* __restrict__ mult,     // K values: s_x * s_w[k] / s_y
	const float* __restrict__ bias,     // K values: b[k] / s_y
	int K,                              // output channels, used for k = i % K
	int total,                          // N * P * Q * K
	int q_min,                          // requant_min (0 for a fused ReLU)
	int q_max)                          // requant_max
{
	// thread index from 0 to NPQK-1
	int i = threadIdx.x + blockDim.x * blockIdx.x;

	if (i >= total)
	{
		return;
	}

	// channel index k 
	int k = i % K;

	// requantization
	int quant = static_cast<int>(rintf(fmaf(static_cast<float>(acc[i]), mult[k], bias[k])));

	// fusing ReLU
	if (quant <= q_min)
	{
		quant = q_min;
	}
	else if (quant >= q_max)
	{
		quant = q_max;
	}

	// writing result to global memory
	out[i] = static_cast<uint8_t>(quant);
}


// Packed variant: each thread produces ONE output byte = two adjacent channels.
// Element 2j goes in the low nibble, element 2j+1 in the high nibble, matching the exporter.
// Requires K even (so both elements of a pair belong to the same pixel) and q_min >= 0, q_max <= 15.
__global__ void requant_int32_to_uint4_packed_kernel(
	const int32_t* __restrict__ acc,    // N*P*Q*K int32 accumulators
	uint8_t* __restrict__ out,          // N*P*Q*K/2 bytes
	const float* __restrict__ mult,
	const float* __restrict__ bias,
	int K,                              // even
	int total_pairs,                    // N*P*Q*K / 2
	int q_min, int q_max)
{
	const int j = threadIdx.x + blockDim.x * blockIdx.x;   // output byte index
	if (j >= total_pairs) return;

	const int i0 = 2 * j;
	const int k0 = i0 % K;                                  // k0 is even, so k0+1 < K

	int v0 = static_cast<int>(rintf(fmaf(static_cast<float>(acc[i0]), mult[k0], bias[k0])));
	int v1 = static_cast<int>(rintf(fmaf(static_cast<float>(acc[i0 + 1]), mult[k0 + 1], bias[k0 + 1])));

	v0 = min(max(v0, q_min), q_max);
	v1 = min(max(v1, q_min), q_max);

	out[j] = static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
}

