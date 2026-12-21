// tests/models/museglimmer/q6k_parity.cu - the Q6_K products of a UD-Q6_K_XL pack (session_forward.cpp: mat_product) on synthetic
// Q6_K matrices of the release's shapes (n_embd 6656, 2 x 128 kv heads, n_ff 19968):
//   1. native_quantize_q8_1_bf16 makes the very bytes native_quantize_q8_1 makes of the bf16 rows widened to fp32.
//   2. the decode product (Q8_1 rows, native_mmvq Q6_K) against a double product of the matrix's values (dequant_f32) and the
//      bf16 rows: the activations' Q8_1 rounding is the only difference; bound kVsExact (relative RMS), printed.
//   3. the prompt path's weights (dequant_bf16) are the bf16 rounding of dequant_f32's values, bit for bit.
//   4. a row's bits do not depend on the rows beside it: a call of T rows against each row alone (T = 1 .. 64).
// Exit 77 without a device. Needs no pack.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr double kVsExact = 1.5e-2;   // Q8_1 activations vs exact: relative RMS (8-bit rounding per 32 values)

int fails = 0;
cudaStream_t S = nullptr;   // the kernels take an explicit stream
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++fails;
}
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    rng_state ^= rng_state << 13, rng_state ^= rng_state >> 7, rng_state ^= rng_state << 17;
    return (uint32_t) (rng_state >> 16);
}
float uni() { return (float) (rnd() >> 8) * (1.0f / 16777216.0f); }
float bell() { return uni() + uni() + uni() - 1.5f; }

uint16_t to_bf16(float f) {   // RNE
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ggml block_q6_K rows: ql[128], qh[64], int8 scales[16], fp16 d: any bytes are a valid block; scales and d keep the values near a
// trained matrix's (|w| up to ~0.1)
std::vector<uint8_t> make_q6k(int64_t rows, int64_t K) {
    std::vector<uint8_t> w((size_t) (rows * (K / 256) * 210));
    for (size_t b = 0; b < w.size() / 210; ++b) {
        uint8_t* p = w.data() + b * 210;
        for (int i = 0; i < 192; ++i) p[i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) (int) std::lrintf(bell() * 40.0f);
        const __half d = __float2half(5e-5f + 1.5e-4f * uni());
        std::memcpy(p + 208, &d, 2);
    }
    return w;
}

std::vector<uint16_t> make_act(int T, int64_t K) {   // bf16 rows: a bell with per-channel outliers
    std::vector<uint16_t> a((size_t) T * K);
    for (int64_t k = 0; k < K; ++k) {
        const float ch = (k % 97 == 0) ? 8.0f : 1.0f;
        for (int t = 0; t < T; ++t) a[(size_t) t * K + k] = to_bf16(bell() * 2.0f * ch);
    }
    return a;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    CU(cudaMalloc(&d, h.size() * sizeof(T)));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

void run(int64_t N, int64_t K) {
    std::printf("-- Q6_K [%lld][%lld]\n", (long long) N, (long long) K);
    const std::vector<uint8_t> hw = make_q6k(N, K);
    uint8_t* w = dev(hw);
    float* wf = nullptr;
    uint16_t* wb = nullptr;
    CU(cudaMalloc(&wf, (size_t) N * K * 4));
    CU(cudaMalloc(&wb, (size_t) N * K * 2));
    bk::dequant_f32(14, w, 0, N, K, wf, S);
    bk::dequant_bf16(14, w, 0, N, K, wb, S);
    CU(cudaDeviceSynchronize());
    std::vector<float> hwf((size_t) N * K);
    std::vector<uint16_t> hwb((size_t) N * K);
    CU(cudaMemcpy(hwf.data(), wf, hwf.size() * 4, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(hwb.data(), wb, hwb.size() * 2, cudaMemcpyDeviceToHost));
    bool bf_ok = true;
    for (size_t i = 0; i < hwf.size() && bf_ok; ++i) bf_ok = hwb[i] == to_bf16(hwf[i]);
    check(bf_ok, "dequant_bf16 is dequant_f32 rounded to bf16, bit for bit");

    const int Tmax = 64;
    const std::vector<uint16_t> ha = make_act(Tmax, K);
    uint16_t* a = dev(ha);
    uint8_t *xq = nullptr, *xq1 = nullptr;
    const size_t q1 = bk::native_q8_1_bytes((int) K, 1);
    CU(cudaMalloc(&xq, q1 * Tmax));
    CU(cudaMalloc(&xq1, q1 * Tmax));
    // 1. the quantizer
    {
        std::vector<float> hf((size_t) Tmax * K);
        for (size_t i = 0; i < hf.size(); ++i) hf[i] = from_bf16(ha[i]);
        float* af = dev(hf);
        bk::native_quantize_q8_1(af, xq1, (int) K, Tmax, S);
        bk::native_quantize_q8_1_bf16(a, xq, (int) K, Tmax, S);
        CU(cudaDeviceSynchronize());
        std::vector<uint8_t> x0(q1 * Tmax), x1(q1 * Tmax);
        CU(cudaMemcpy(x0.data(), xq1, x0.size(), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(x1.data(), xq, x1.size(), cudaMemcpyDeviceToHost));
        check(x0 == x1, "native_quantize_q8_1_bf16 == native_quantize_q8_1 of the widened rows (bytes)");
        cudaFree(af);
    }
    // 2/4. the product
    float *y = nullptr, *y1 = nullptr;
    CU(cudaMalloc(&y, (size_t) Tmax * N * 4));
    CU(cudaMalloc(&y1, (size_t) N * 4));
    for (int T : {1, 5, 8, 9, 16, 33, 64}) {
        bk::native_mmvq(14, w, xq, y, (int) K, (int) N, T, S);
        CU(cudaDeviceSynchronize());
        std::vector<float> hy((size_t) T * N);
        CU(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
        // against the double product (the first two rows only for the big shapes: the reference is the slow part)
        const int Tref = std::min(T, 2);
        double num = 0, den = 0;
        for (int t = 0; t < Tref; ++t)
            for (int64_t r = 0; r < N; ++r) {
                double s = 0;
                for (int64_t k = 0; k < K; ++k) s += (double) hwf[(size_t) r * K + k] * (double) from_bf16(ha[(size_t) t * K + k]);
                const double e = (double) hy[(size_t) t * N + r] - s;
                num += e * e, den += s * s;
            }
        const double rel = std::sqrt(num / den);
        std::printf("   T=%2d  decode vs exact product: relative RMS %.3e\n", T, rel);
        check(rel < kVsExact, "decode product within the Q8_1 rounding of the exact product");
        // each row alone (the same bits at every column count)
        bool same = true;
        for (int t = 0; t < T && same; ++t) {
            bk::native_mmvq(14, w, xq + (size_t) t * q1, y1, (int) K, (int) N, 1, S);
            CU(cudaDeviceSynchronize());
            std::vector<float> one((size_t) N);
            CU(cudaMemcpy(one.data(), y1, one.size() * 4, cudaMemcpyDeviceToHost));
            same = std::memcmp(one.data(), hy.data() + (size_t) t * N, N * 4) == 0;
        }
        check(same, "every row's bits equal its own single-row call");
    }
    cudaFree(w), cudaFree(wf), cudaFree(wb), cudaFree(a), cudaFree(xq), cudaFree(xq1), cudaFree(y), cudaFree(y1);
}

}  // namespace

// BASALT_BENCH=1: the Q6_K product's time and the weight bytes it reads per second at the model's shapes, T columns (not a check)
void bench() {
    for (auto [N, K] : {std::pair<int64_t, int64_t>{19968, 6656}, {6656, 19968}, {8192, 6656}, {202048, 6656}}) {
        std::vector<uint8_t> hw = make_q6k(N, K);
        uint8_t* w = dev(hw);
        uint16_t* a = dev(make_act(16, K));
        uint8_t* xq = nullptr;
        float* y = nullptr;
        CU(cudaMalloc(&xq, bk::native_q8_1_bytes((int) K, 16)));
        CU(cudaMalloc(&y, (size_t) 16 * N * 4));
        bk::native_quantize_q8_1_bf16(a, xq, (int) K, 16, S);
        for (int T : {1, 4, 8, 16}) {
            for (int i = 0; i < 5; ++i) bk::native_mmvq(14, w, xq, y, (int) K, (int) N, T, S);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0), cudaEventCreate(&e1);
            cudaEventRecord(e0, S);
            const int reps = 50;
            for (int i = 0; i < reps; ++i) bk::native_mmvq(14, w, xq, y, (int) K, (int) N, T, S);
            cudaEventRecord(e1, S);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            ms /= reps;
            std::printf("   Q6_K [%lld][%lld] T=%2d: %.1f us, %.0f GB/s of weights\n", (long long) N, (long long) K, T, ms * 1e3,
                        (double) hw.size() / (ms * 1e-3) / 1e9);
        }
        cudaFree(w), cudaFree(a), cudaFree(xq), cudaFree(y);
    }
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no device: skipped\n");
        return 77;
    }
    CU(cudaStreamCreate(&S));
    if (std::getenv("BASALT_BENCH")) return bench(), 0;
    run(1024, 6656);    // k / v
    run(2048, 4096);    // o-like (K 4096)
    run(6656, 19968);   // down
    std::printf(fails ? "FAILED: %d\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
