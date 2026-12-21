// tests/models/museglimmer/q8_prefill_parity.cu - a Q8_0 pack's prompt products, W8A8 int8 (prefill/q8_gemm.hpp) against v1
// (the matrix written out as bf16 for the call, cuBLAS BF16 GEMM, fp32 accumulation), on synthetic Q8_0 matrices of the
// release's shapes (n_embd 6656, 32 x 128 query heads, 2 x 128 kv heads, n_ff 19968) over a range of chunk lengths.
//
// Two things are checked, and they are different:
//   1. the int8 kernel against an exact (double) product of the very int8 planes it was given: the kernel's own error, a
//      few fp32 roundings, bound 1e-5 relative RMS.
//   2. the int8 product against v1: the quantization of the activations to int8 (per 32 values, d = amax / 127) is the one
//      thing v1 does not do; its relative RMS error is a property of W8A8, not a kernel defect. Bound kVsV1 below, a measure
//      taken on this data (activations: normal with per-channel outliers) and printed.
// Also: a row's bits do not depend on the chunk length (T = 2048 against T = n, the first n rows bitwise).
// Exit 77 without a device. Needs no pack.
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace wg = basalt::kernels::wgemm;
namespace pq8 = basalt::prefill::q8;

namespace {

constexpr double kKernelExact = 1e-5;   // int8 kernel vs the exact product of its own planes (relative RMS)
constexpr double kVsV1 = 1.2e-2;        // int8 W8A8 vs v1 W8A16: the activations' int8 rounding (relative RMS)

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++fails;
}
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

__host__ __device__ inline uint32_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (uint32_t) x;
}
__host__ __device__ inline float uni(uint64_t x) { return (float) (mix(x) >> 8) * (1.0f / 16777216.0f); }

// ggml block_q8_0 rows: fp16 scale then 32 int8 codes; codes ~ a bell (sum of three uniforms), scales 2e-3 .. 8e-3 as a trained row's
__global__ void gen_blocks(uint8_t* blocks, int64_t nblk, uint64_t seed) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    uint8_t* p = blocks + b * 34;
    const __half d = __float2half(2e-3f + 6e-3f * uni(seed * 7919 + b * 131));
    std::memcpy(p, &d, 2);
    for (int i = 0; i < 32; ++i) {
        const float u = uni(seed + b * 64 + i) + uni(seed + b * 64 + i + 1000003) + uni(seed + b * 64 + i + 2000003) - 1.5f;   // +-1.5
        int q = (int) lrintf(u * 84.0f);
        p[2 + i] = (uint8_t) (int8_t) max(-127, min(127, q));
    }
}

// bf16 rows [rows][K]: a bell with unit-ish scale and a few outlier channels (x 12), as the residual stream's norms leave them
__global__ void gen_act(uint16_t* x, int64_t rows, int64_t K, uint64_t seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * K) return;
    const int64_t r = i / K, k = i % K;
    float v = (uni(seed + i * 3) + uni(seed + i * 3 + 1) + uni(seed + i * 3 + 2) - 1.5f) * 2.0f;
    if (k % 509 == 7) v *= 12.0f;
    const uint32_t bits = __float_as_uint(v);
    x[i] = (uint16_t) ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);   // round to nearest even
    (void) r;
}

float bf16_to_f(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
float half_to_f(uint16_t h) { __half hh; std::memcpy(&hh, &h, 2); return __half2float(hh); }

struct Shape { const char* name; int64_t rows, K; };

double rel_rms(const std::vector<float>& a, const std::vector<float>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double d = (double) a[i] - ref[i]; num += d * d; den += (double) ref[i] * ref[i]; }
    return den > 0 ? std::sqrt(num / den) : 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("skip: no device\n"); return 77; }
    cublasHandle_t blas;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { std::printf("cublasCreate failed\n"); return 1; }
    const Shape shapes[] = {{"attn_qgkv", 8704, 6656}, {"attn_output", 6656, 4096}, {"ffn_gate/up", 19968, 6656}, {"ffn_down", 6656, 19968}};
    const int Ts[] = {1, 2, 7, 33, 255, 300, 1024, 2048};
    const int kC = 2048;
    for (const Shape& sh : shapes) {
        const int64_t R = sh.rows, K = sh.K, nb = K / 32;
        uint8_t* blocks; CU(cudaMalloc(&blocks, (size_t) (R * nb * 34)));
        gen_blocks<<<(unsigned) ((R * nb + 255) / 256), 256>>>(blocks, R * nb, 12345);
        uint8_t* planes; CU(cudaMalloc(&planes, (size_t) (R * nb * 34)));
        wg::q8_planes(blocks, R, K, planes, nullptr);
        uint16_t* wb; CU(cudaMalloc(&wb, (size_t) (R * K * 2)));
        wg::q8_to_bf16(planes, R, K, wb, nullptr);
        uint16_t* sct; CU(cudaMalloc(&sct, pq8::scale_plane_bytes(R, K)));
        pq8::transpose_scales(reinterpret_cast<const uint16_t*>(planes + R * K), R, K, sct, nullptr);
        uint16_t* xb; CU(cudaMalloc(&xb, (size_t) kC * K * 2));
        gen_act<<<(unsigned) (((int64_t) kC * K + 255) / 256), 256>>>(xb, kC, K, 777);
        void* a8; CU(cudaMalloc(&a8, pq8::act_bytes(kC, K)));
        float *y1, *y8, *yfull; CU(cudaMalloc(&y1, (size_t) kC * R * 4)); CU(cudaMalloc(&y8, (size_t) kC * R * 4)); CU(cudaMalloc(&yfull, (size_t) kC * R * 4));
        CU(cudaDeviceSynchronize());
        const float one = 1.0f, zero = 0.0f;
        // T = 2048 first: the rows every shorter chunk must reproduce bit for bit
        pq8::quantize_h(xb, true, kC, K, K, a8, nullptr);
        pq8::gemm(reinterpret_cast<const int8_t*>(planes), sct, R, K, a8, kC, yfull, R, pq8::Epilogue::Store, nullptr);
        CU(cudaDeviceSynchronize());
        for (const int T : Ts) {
            char what[200];
            // v1
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) R, T, (int) K, &one, wb, CUDA_R_16BF, (int) K, xb, CUDA_R_16BF, (int) K, &zero, y1,
                             CUDA_R_32F, (int) R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) { std::printf("cuBLAS failed\n"); return 1; }
            // int8
            pq8::quantize_h(xb, true, T, K, K, a8, nullptr);
            pq8::gemm(reinterpret_cast<const int8_t*>(planes), sct, R, K, a8, T, y8, R, pq8::Epilogue::Store, nullptr);
            CU(cudaDeviceSynchronize());
            std::vector<float> h1((size_t) T * R), h8((size_t) T * R), hf((size_t) T * R);
            CU(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(h8.data(), y8, h8.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(hf.data(), yfull, hf.size() * 4, cudaMemcpyDeviceToHost));
            // 1. the exact product of the int8 planes for sampled (token, output) pairs
            std::vector<int8_t> ac((size_t) T * K);
            CU(cudaMemcpy(ac.data(), a8, ac.size(), cudaMemcpyDeviceToHost));
            const int64_t ld = pq8::act_scale_ld(T);
            std::vector<float> asc((size_t) nb * ld);
            CU(cudaMemcpy(asc.data(), pq8::act_scales(a8, T, K), asc.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<float> ex, got;
            std::vector<int8_t> wr((size_t) K);
            std::vector<uint16_t> wsr((size_t) nb);
            for (int oi = 0; oi < 24; ++oi) {
                const int64_t o = (oi * 2654435761ull + 17) % R;
                CU(cudaMemcpy(wr.data(), planes + o * K, (size_t) K, cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(wsr.data(), planes + R * K + o * nb * 2, (size_t) nb * 2, cudaMemcpyDeviceToHost));
                for (int ti = 0; ti < 6; ++ti) {
                    const int64_t t = (ti * 40503ull + 3) % T;
                    double acc = 0;
                    for (int64_t b = 0; b < nb; ++b) {
                        int32_t dot = 0;
                        for (int i = 0; i < 32; ++i) dot += (int32_t) ac[(size_t) (t * K + b * 32 + i)] * (int32_t) wr[(size_t) (b * 32 + i)];
                        acc += (double) dot * (double) asc[(size_t) (b * ld + t)] * (double) half_to_f(wsr[(size_t) b]);
                    }
                    ex.push_back((float) acc);
                    got.push_back(h8[(size_t) t * R + o]);
                }
            }
            const double e_kernel = rel_rms(got, ex);
            // 2. int8 against v1, every output
            const double e_v1 = rel_rms(h8, h1);
            // 3. the chunk length does not move a row's bits
            const bool same = std::memcmp(h8.data(), hf.data(), h8.size() * 4) == 0;
            std::snprintf(what, sizeof what, "%-12s [%5lld x %5lld] T=%4d  kernel vs exact %.2e  int8 vs v1 %.3e  rows == T2048's: %s", sh.name, (long long) R,
                          (long long) K, T, e_kernel, e_v1, same ? "bitwise" : "NO");
            check(e_kernel <= kKernelExact && e_v1 <= kVsV1 && same, what);
        }
        cudaFree(blocks); cudaFree(planes); cudaFree(wb); cudaFree(sct); cudaFree(xb); cudaFree(a8); cudaFree(y1); cudaFree(y8); cudaFree(yfull);
    }
    cublasDestroy(blas);
    if (fails) { std::printf("%d FAILED\n", fails); return 1; }
    std::printf("ALL Q8 PREFILL PARITY TESTS PASSED\n");
    return 0;
}
