#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>
#include "reading_model_json.h"



__global__ void dequant_int32_to_float_kernel(
	const int32_t* __restrict__ acc,   // M x N_out int32 accumulators
	float* __restrict__ out,           // M x N_out float32 logits
	const float* __restrict__ mult,    // N_out values: s_x * s_w[k]
	const float* __restrict__ bias,    // N_out values: plain float bias
	int N_out, int total)
{
	int i = threadIdx.x + blockDim.x * blockIdx.x;
	if (i >= total) return;

	int k = i % N_out;
	out[i] = fmaf(static_cast<float>(acc[i]), mult[k], bias[k]);   // no rounding, no clamp, no ReLU
}