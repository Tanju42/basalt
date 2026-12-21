// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace pq8 = basalt::prefill::q8;

Q8Prefill q8_prefill_mode() {
    static const Q8Prefill mode = [] {
        const char* e = std::getenv("BASALT_Q8_PREFILL");
        const std::string v = e ? e : "";
        return v == "bf16" ? Q8Prefill::Bf16 : v == "both" ? Q8Prefill::Both : Q8Prefill::Int8;
    }();
    return mode;
}

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    qg_ = c.take<float>(C * (2 * qd + 2 * kd)), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd))), a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
    gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    // the drafter's matrices (its fc blocks [E][E] the largest); a Q8_0 pack's v1 products: its gate and down (the int8 path needs none)
    wb_n_ = g.q8 && q8_prefill_mode() != Q8Prefill::Int8 ? F * E : g.draft.layers > 0 ? E * E : 0;
    // a Q6_K matrix has no int8 path: every product of one is v1's, over the matrix written out as bf16 (the largest: n_ff x n_embd,
    // or the stacked attention's if one pack holds those as Q6_K)
    if (g.q6k) wb_n_ = std::max({wb_n_, F * E, (2 * qd + 2 * kd) * E, E * qd});
    wb_ = c.take<uint16_t>(wb_n_);
    blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
    zero_ = c.take<float>(1);
    one_ = c.take<float>(1);
    if (g.q8) {   // the products' bf16 inputs, and the MLP's gate and up in fp32 (the SwiGLU rounds once, as the decode window's does)
        ab_ = c.take<uint16_t>(C * std::max(E, qd));
        hb_ = c.take<uint16_t>(C * F);
        gf_ = c.take<float>(C * F);
        uf_ = c.take<float>(C * F);
        if (q8_prefill_mode() != Q8Prefill::Bf16) {
            a8_ = c.take<uint8_t>(pq8::act_bytes((int64_t) C, (int64_t) std::max({E, qd, F})));
            // a product's weight scales, transposed for the GEMM into one of two planes (gate and up are one launch) as it runs:
            // [K / 32][rows padded], at most the largest text matrix's. A resident transposed copy of every matrix (+6 % of the
            // weights, ~1.7 GB) moved three layers to the slower card; the transpose is ~1 % of a chunk.
            const size_t sct = std::max({pq8::scale_plane_bytes(2 * qd + 2 * kd, E), pq8::scale_plane_bytes(E, qd),
                                         pq8::scale_plane_bytes(F, E), pq8::scale_plane_bytes(E, F)});
            sct_[0] = c.take<uint8_t>(sct);
            sct_[1] = c.take<uint8_t>(sct);
        }
    }
    if (g.draft.layers > 0) {
        dacc_buf_[0] = dacc_buf_[1] = c.take<float>(C * E);
        if (g.q8) dacc_buf_[1] = c.take<float>(C * E), tapx_ = c.take<float>(C * E);   // pipelined prompt chunks (split_prompt)
        dacc_ = dacc_buf_[0];
        dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g) {
    PromptPath p;
    Carve c;
    p.layout(c, g);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_buf_[0]) cudaFreeHost(cpos_h_buf_[0]);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (m.geo().draft.layers > 0 && cudaMallocHost((void**) &cpos_h_buf_[0], 2 * 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    if (cpos_h_buf_[0]) cpos_h_buf_[1] = cpos_h_buf_[0] + 3 * (size_t) kChunk, cpos_h_ = cpos_h_buf_[0];
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    int dev = 0;
    cudaGetDevice(&dev);
    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
        main_bits_ = std::make_unique<MainCardBlas>();
        if (!main_bits_->init(m.device(), err)) return false;
        if (m.has_drafter()) {
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
    }
    q8_int8_ = q8_prefill_mode() != Q8Prefill::Bf16;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    Carve c;
    layout(c, m_->geo());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo());
    cudaMemset(zero_, 0, sizeof(float));
    const float one = 1.0f;
    cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice);
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embed_mat(em, io_, rows, g.n_embd, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products and a Q8_0 pack's: the weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (an NVFP4 matrix's exact, its tensor scale applied
// to the sums; a Q8 matrix's the values its decode window multiplies by, no tensor scale).
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    if ((size_t) (w.rows * w.K) > wb_n_) throw std::runtime_error("museglimmer prompt: a matrix larger than the prompt path's bf16 weights");
    if (w.q8()) bk::wgemm::q8_to_bf16(w.w, w.rows, w.K, wb_, st);
    else if (w.q6k()) bk::dequant_bf16(14, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const float* alpha = w.q8() || w.q6k() ? one_ : w.scale;
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, alpha, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, alpha, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

/// A Q8_0 matrix's fp16 block scales (the planes' [rows][K / 32] after the codes) transposed into `into` for the W8A8 GEMM.
const uint16_t* PromptPath::q8_scales_t(const Mat& w, void* into, cudaStream_t st) {
    pq8::transpose_scales(reinterpret_cast<const uint16_t*>(w.w + (uint64_t) w.rows * w.K), w.rows, w.K, static_cast<uint16_t*>(into), st);
    return static_cast<const uint16_t*>(into);
}

// A Q8_0 pack's layers (forward's order and attention): the activations bf16 rows from the same packs the decode window's
// products read (norm_pack, pack), the MLP's gate and up in fp32 and their SwiGLU rounded once to the down product's bf16 rows.
// Every product is either W8A8 (the default: the bf16 rows quantized per 32 values to int8 planes, int8 tensor cores over the
// weights' own codes and block scales, fp32 sums) or v1 (cuBLAS over the weights' bf16 values, fp32 accumulation).
void PromptPath::forward_q8(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                            cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    const auto attn_input = [&](int l) { wg::norm_pack(x_, m.layer(l).attn_norm, g.rms_eps, E, rows, ab_, nullptr, st); };
    const bool i8 = q8_int8_ && a8_;
    // a product of the bf16 rows `act` (K values a row) into y [rows][ld]
    // (`quantized`: a8_ already holds `act`'s int8 planes, the caller's one quantize for several products of the same rows)
    const auto prod = [&](const Mat& w, float* y, int64_t ld, const uint16_t* act, bool quantized = false) {
        if (!i8 || !w.q8()) return product(w, y, ld, act, rows, st);   // (a Q6_K matrix: v1's)
        const uint16_t* sc = q8_scales_t(w, sct_[0], st);
        if (!quantized) pq8::quantize_h(act, true, rows, w.K, w.K, a8_, st);
        pq8::gemm(reinterpret_cast<const int8_t*>(w.w), sc, w.rows, w.K, a8_, rows, y, ld, pq8::Epilogue::Store, st);
    };
    if (l0 == 0) attn_input(0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (!w.attn_split) {
            prod(w.qgkv, qg_, QG, ab_);
        } else {   // the four apart (a UD mix): each its own type's product, one int8 quantize of the rows for the Q8_0 ones
            const Mat* ms[4] = {&w.aq, &w.ag, &w.ak, &w.av};
            const int64_t at[4] = {0, qd, 2 * qd, 2 * qd + kd};
            bool quantized = false;
            for (int k = 0; k < 4; ++k) {
                if (i8 && ms[k]->q8() && !quantized) {
                    pq8::quantize_h(ab_, true, rows, E, E, a8_, st);
                    quantized = true;
                }
                prod(*ms[k], qg_ + at[k], QG, ab_, quantized);
            }
        }
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        wg::pack(att_, qd, qd, rows, ab_, st);
        prod(w.o, tmp_, E, ab_);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        wg::norm_pack(x_, w.ffn_norm, g.rms_eps, E, rows, ab_, nullptr, st);
        if (i8 && w.gate.q8() && w.up.q8()) {   // gate and up share their input rows: quantized once, one launch
            pq8::quantize_h(ab_, true, rows, E, E, a8_, st);
            const pq8::Segment seg[2] = {{reinterpret_cast<const int8_t*>(w.gate.w), w.gate.rows, q8_scales_t(w.gate, sct_[0], st), gf_, F},
                                         {reinterpret_cast<const int8_t*>(w.up.w), w.up.rows, q8_scales_t(w.up, sct_[1], st), uf_, F}};
            pq8::gemm_segmented(seg, 2, E, a8_, rows, pq8::Epilogue::Store, st);
        } else {
            prod(w.gate, gf_, F, ab_);
            prod(w.up, uf_, F, ab_);
        }
        swiglu_bf16(gf_, uf_, (int64_t) rows * F, hb_, st);
        prod(w.down, mlp_, E, hb_);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    if (g.q8) return forward_q8(l0, l1, rows, pos0, pos, caches, st, paced);
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) { fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st); };
    if (l0 == 0) attn_input(0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // the attention's products W4A4: their inputs (the normed residual, from the layer before; the gated attention)
        // rounded to NVFP4 with per-token scales
        fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
        fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP W4A4 as the release's recipe runs it: its input and the SwiGLU rounded to NVFP4 with the release's
        // static activation scales, gate and up in one product, their SwiGLU in fp32 rounded once
        fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
        fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
