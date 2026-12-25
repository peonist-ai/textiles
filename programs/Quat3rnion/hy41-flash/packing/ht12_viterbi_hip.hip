// Copyright 2026 Quat3rnion
// SPDX-License-Identifier: Apache-2.0
//
// Exact Global-Optimal 12-bit (4096-state) Viterbi HIP Encoder for LDS12-HT5 / HT4 / HT3.
// Zero beam pruning, zero atomics, zero sorting, bank-conflict-free LDS DP.
// Build: hipcc -O3 --offload-arch=gfx1151 -shared -fPIC ht12_viterbi_hip.hip -o libht12_viterbi_hip.so

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

namespace {
constexpr int kStates = 4096;

template<int Bits>
__global__ void ht12_viterbi_kernel(
    const float *__restrict__ rows,
    const float *__restrict__ cb_in,
    uint8_t *__restrict__ codes_out,
    uint8_t *__restrict__ trace_ws,
    int n_rows, int len) {

    constexpr int kSym = 1 << Bits;         // 32 (HT5), 16 (HT4), 8 (HT3)
    constexpr int kH = kStates >> Bits;     // 128 (HT5), 256 (HT4), 512 (HT3)
    constexpr int kG = kH >> Bits;          // 4 (HT5), 16 (HT4), 64 (HT3)

    __shared__ float cb[kStates];           // 16 KB exact Gaussian f32 codebook
    __shared__ float dp_a[kH];
    __shared__ float dp_b[kH];

    const int h = int(threadIdx.x);
    const int slot = int(blockIdx.x);
    uint8_t *trace = trace_ws + size_t(slot) * size_t(len) * size_t(kH);

    for (int i = h; i < kStates; i += kH) cb[i] = cb_in[i];
    __syncthreads();

    const int h_hi = h >> Bits;

    for (int r = slot; r < n_rows; r += int(gridDim.x)) {
        const float *x = rows + size_t(r) * size_t(len);
        uint8_t *q = codes_out + size_t(r) * size_t(len);

        float *prev = dp_a;
        float *curr = dp_b;
        prev[h] = (h == 0) ? 0.0f : 1e30f;
        __syncthreads();

        for (int t = 0; t < len; ++t) {
            const float xt = x[t];
            float best_c = 1e30f;
            int best_p = 0;
            #pragma unroll
            for (int p = 0; p < kSym; ++p) {
                const int prev_h = p * kG + h_hi;
                const float pc = prev[prev_h];
                const float diff = xt - cb[p * kH + h];
                const float c = pc + diff * diff;
                if (c < best_c) {
                    best_c = c;
                    best_p = p;
                }
            }
            curr[h] = best_c;
            trace[size_t(t) * size_t(kH) + size_t(h)] = uint8_t(best_p);
            __syncthreads();
            if ((t & 63) == 63) {
                const float c0 = curr[0];
                __syncthreads();
                curr[h] -= c0;
                __syncthreads();
            }
            float *tmp = prev; prev = curr; curr = tmp;
        }

        if (h == 0) {
            int best_h = 0;
            float best_c = prev[0];
            for (int j = 1; j < kH; ++j) {
                if (prev[j] < best_c) {
                    best_c = prev[j];
                    best_h = j;
                }
            }
            int cur_h = best_h;
            for (int t = len - 1; t >= 0; --t) {
                q[t] = uint8_t(cur_h & (kSym - 1));
                int p = int(trace[size_t(t) * size_t(kH) + size_t(cur_h)]);
                cur_h = p * kG + (cur_h >> Bits);
            }
        }
        __syncthreads();
    }
}
} // namespace

extern "C" int ht12_viterbi_hip_rows(
    const float *h_rows, const float *h_cb, uint8_t *h_codes,
    int n_rows, int len, int bits) {
    if (n_rows <= 0 || len <= 0) return -1;
    if (bits != 3 && bits != 4 && bits != 5) return -2;

    int kH = kStates >> bits;
    int n_slots = (bits == 5) ? 120 : (bits == 4 ? 120 : 80);
    if (n_slots > n_rows) n_slots = n_rows;

    float *d_rows = nullptr, *d_cb = nullptr;
    uint8_t *d_codes = nullptr, *d_trace = nullptr;
    size_t row_bytes = size_t(n_rows) * size_t(len) * sizeof(float);
    size_t code_bytes = size_t(n_rows) * size_t(len) * sizeof(uint8_t);
    size_t trace_bytes = size_t(n_slots) * size_t(len) * size_t(kH) * sizeof(uint8_t);

    if (hipMalloc(&d_rows, row_bytes) != hipSuccess) return -3;
    if (hipMalloc(&d_cb, kStates * sizeof(float)) != hipSuccess) { (void)hipFree(d_rows); return -4; }
    if (hipMalloc(&d_codes, code_bytes) != hipSuccess) { (void)hipFree(d_rows); (void)hipFree(d_cb); return -5; }
    if (hipMalloc(&d_trace, trace_bytes) != hipSuccess) { (void)hipFree(d_rows); (void)hipFree(d_cb); (void)hipFree(d_codes); return -6; }

    (void)hipMemcpy(d_rows, h_rows, row_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cb, h_cb, kStates * sizeof(float), hipMemcpyHostToDevice);

    if (bits == 5)
        hipLaunchKernelGGL(ht12_viterbi_kernel<5>, dim3(n_slots), dim3(128), 0, 0, d_rows, d_cb, d_codes, d_trace, n_rows, len);
    else if (bits == 4)
        hipLaunchKernelGGL(ht12_viterbi_kernel<4>, dim3(n_slots), dim3(256), 0, 0, d_rows, d_cb, d_codes, d_trace, n_rows, len);
    else
        hipLaunchKernelGGL(ht12_viterbi_kernel<3>, dim3(n_slots), dim3(512), 0, 0, d_rows, d_cb, d_codes, d_trace, n_rows, len);

    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error: %s\n", hipGetErrorString(err));
        (void)hipFree(d_rows); (void)hipFree(d_cb); (void)hipFree(d_codes); (void)hipFree(d_trace);
        return -7;
    }
    (void)hipMemcpy(h_codes, d_codes, code_bytes, hipMemcpyDeviceToHost);
    (void)hipFree(d_rows); (void)hipFree(d_cb); (void)hipFree(d_codes); (void)hipFree(d_trace);
    return 0;
}
