#pragma once
#include <cstdint>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

// One thread per output element. NHWC in, NHWC out (the conv output NPQK is read as NHWC).
__global__ void maxpool_nhwc_uint8_kernel(
	const uint8_t* __restrict__ in,   // N x H x W x C
	uint8_t* __restrict__ out,        // N x P x Q x C   (P, Q = pooled output size)
	int H, int W, int C,              // input spatial size and channels
	int P, int Q,                     // output spatial size
	int kernel, int stride, int padding,
	int total)                        // N * P * Q * C
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= total) return;

	// decode the output index with the OUTPUT sizes: C is the fastest index
	const int c = i % C;
	const int q = (i / C) % Q;
	const int p = (i / (C * Q)) % P;
	const int n = i / (C * Q * P);

	// unsigned data: 0 is the smallest possible value (padding never wins)
	int best = 0;

	for (int r = 0; r < kernel; ++r)
	{
		const int h = p * stride - padding + r;
		if (h < 0 || h >= H) continue;

		for (int s = 0; s < kernel; ++s)
		{
			const int w = q * stride - padding + s;
			if (w < 0 || w >= W) continue;

			// the INPUT address uses the input's W and C
			const int v = in[((n * H + h) * W + w) * C + c];
			if (v > best) best = v;
		}
	}

	out[i] = static_cast<uint8_t>(best);   // output is dense NHWC, so its address is i
}


// Packed variant: each thread produces ONE output byte = two adjacent channels.
// The low nibbles and the high nibbles are pooled separately. Taking the max of whole
// bytes would compare the channel pair as a single number, which is wrong.
// Requires C even (the pair never straddles a pixel boundary).
__global__ void maxpool_nhwc_uint4_packed_kernel(
	const uint8_t* __restrict__ in,   // N x H x W x C/2 bytes
	uint8_t* __restrict__ out,        // N x P x Q x C/2 bytes
	int H, int W, int Cb,             // Cb = C / 2 (bytes per pixel)
	int P, int Q,
	int kernel, int stride, int padding,
	int total_bytes)                  // N * P * Q * Cb
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= total_bytes) return;

	// decode the output BYTE index: Cb is the fastest index
	const int cb = i % Cb;
	const int q = (i / Cb) % Q;
	const int p = (i / (Cb * Q)) % P;
	const int n = i / (Cb * Q * P);

	int best_lo = 0, best_hi = 0;     // unsigned data: 0 is the smallest value

	for (int r = 0; r < kernel; ++r)
	{
		const int h = p * stride - padding + r;
		if (h < 0 || h >= H) continue;

		for (int s = 0; s < kernel; ++s)
		{
			const int w = q * stride - padding + s;
			if (w < 0 || w >= W) continue;

			const int v = in[((n * H + h) * W + w) * Cb + cb];
			best_lo = max(best_lo, v & 0xF);      // channel 2*cb
			best_hi = max(best_hi, v >> 4);       // channel 2*cb + 1
		}
	}

	out[i] = static_cast<uint8_t>(best_lo | (best_hi << 4));
}