// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. (A Q8_0 pack's products are bf16 on cuBLAS: see
// forward_q8.) Every product is W4A4 on the FP4 block-scaled
// tensor cores (prefill/fp4_dense.hpp) against the release's NVFP4 weights: the attention's activations rounded to NVFP4
// with per-token scales, the MLP's with the release's static input scales as the release's recipe runs it (decode stays
// A16); the attention runs flash style over the caches (attn_prompt); the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;

/// A Q8_0 pack's prompt products: W8A8 on the int8 tensor cores (prefill/q8_gemm.hpp; the default), or v1: the matrix written out as
/// bf16 for the call and a cuBLAS BF16 GEMM (the numerical reference). BASALT_Q8_PREFILL = int8 (default) | bf16 | both (both
/// paths resident: set_q8_int8 picks one, for the parity tests).
enum class Q8Prefill { Int8, Bf16, Both };
Q8Prefill q8_prefill_mode();

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g`.
    static uint64_t bytes(const Geometry& g);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1);
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of kChunk, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// [vision] The buffers go back to the driver while a request's pictures are encoded (park) and come back after
    /// (unpark: false when the card no longer has their room). Nothing may run a chunk between the two.
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap), through its
    /// block of fc into the chunk's tap sum (drafter.cpp). A no-op without a drafter.
    /// On a split's later card the tap's rows go to the main card's path (taps_to) and its block runs there, in j order.
    void drafter_tap(int j, const float* x, int rows, cudaStream_t st);
    /// [split] A later card's taps: into the main card's path `main` (its x_rows() as their staging) on `main_st`.
    void taps_to(PromptPath* main, cudaStream_t main_st) { main_ = main, main_st_ = main_st; }
    /// [split, pipelined chunks] A later card only sends a tap's rows to the main card (tapx_) and notes it; drain_taps, queued
    /// on the main card's stream, runs the blocks of the taps sent since. On the main card: the tap sum (and its positions' pinned
    /// staging) of chunk k is buffer k % 2, so the next chunk's taps can start before the chunk's commit.
    void defer_taps(bool on) { defer_taps_ = on; }
    void drain_taps(int rows);
    void use_tap_buffer(int p) { dacc_ = dacc_buf_[p & 1]; cpos_h_ = cpos_h_buf_[p & 1]; }
    /// The last chunk's rows (its tap sum) into a session's drafter rings at pos0 .. (drafter.cpp).
    void draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st);
    /// Layers l0 .. l1 - 1 of a chunk of `rows` rows at positions `pos` (device, pos0..). l0 == 0: from the embedded rows
    /// in x_rows(); l0 > 0: the caller has written x_rows() (the residual) and a4_rows(), gs_rows() (layer l0's attention
    /// input). After it, x_rows() holds the residual and, l1 < n_layers, a4_rows(), gs_rows() layer l1's attention input.
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced);
    float* x_rows() const { return x_; }       ///< the residual rows [kChunk][E] (fp32)
    /// [Q8_0 pack, Q8Prefill::Both] the products' path: W8A8 int8 (true) or v1 bf16 cuBLAS (false).
    void set_q8_int8(bool on) { q8_int8_ = on; }
    bool q8_int8() const { return q8_int8_; }
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [kChunk]
    void* ab_rows() const { return ab_; }      ///< a Q8_0 pack: a product's input rows as bf16 [kChunk][max(n_embd, qd)], in place of a4/gs

private:
    struct Carve;
    void layout(Carve& c, const Geometry& g);
    /// y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4 or Q8, its values written out as bf16), on the BF16 tensor cores:
    /// the drafter's products, and every product of a Q8_0 pack's prompt path.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);
    /// A Q8_0 pack's layers: every product the decode window's weights as bf16 on cuBLAS (fp32 accumulation), the activations
    /// bf16 rows as the window's products take them.
    void forward_q8(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                    bool paced);

    const MuseGlimmerModel* m_ = nullptr;
    bool q8_int8_ = true;                                       // a Q8_0 pack's products: int8 tensor cores (else v1)
    void* sct_[2] = {};                                         // Q8_0 W8A8: a product's weight scales, transposed (q8_scales_t)
    const uint16_t* q8_scales_t(const Mat& w, void* into, cudaStream_t st);
    void* a8_ = nullptr;                                        // Q8_0 W8A8: a product's input as Q8 activation planes (q8::act_bytes(C, max(E, qd, n_ff)))
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    void* a4_ = nullptr;                                        // a product's FP4 input [C][max(n_embd, qd)]
    float* gs_ = nullptr;                                       // and its token scales [C]
    void* a4d_ = nullptr;                                       // the SwiGLU as the down product's FP4 input [C][n_ff]
    float* gsd_ = nullptr;                                      // and its token scales [C]
    uint16_t* wb_ = nullptr;                                    // product's weights as bf16 (the drafter's matrices; a Q8_0 pack's: n_ff x n_embd)
    size_t wb_n_ = 0;                                           // and its capacity in values
    uint16_t* ab_ = nullptr;                                    // Q8_0 pack: a product's bf16 input rows [C][max(n_embd, qd)]
    uint16_t* hb_ = nullptr;                                    // and the SwiGLU as the down product's bf16 rows [C][n_ff]
    float *gf_ = nullptr, *uf_ = nullptr;                       // and the gate's and up's products [C][n_ff] (fp32)
    float* one_ = nullptr;                                      // the products' alpha of a matrix without a tensor scale
    static constexpr size_t kBlasWorkspace = 32u << 20;
    void* blas_ = nullptr;                                      // cublasHandle_t
    std::unique_ptr<MainCardBlas> main_bits_;                   // [split] on a later card: the main card's algorithms
    PromptPath* main_ = nullptr;                                // [split] on a later card: the main card's path, its taps' home
    cudaStream_t main_st_ = nullptr;
    cudaEvent_t tap_sent_ = nullptr, tap_used_ = nullptr;       // a tap's rows on the main card, and taken there
    void* blas_ws_ = nullptr;
    float* zero_ = nullptr;                                     // the products' beta
    float* dacc_ = nullptr;                                     // with a drafter: the chunk's tap sum [C][E] (the buffer in use of dacc_buf_)
    float* dacc_buf_[2] = {};                                   // [1] a Q8_0 pack's only: the chunk after's
    float* tapx_ = nullptr;                                     // [Q8_0 pack] a later card's tap rows, on this (the main) card [C][E] fp32
    bool defer_taps_ = false;
    std::vector<int> deferred_;                                 // a later card: the taps sent, not yet run
    int32_t* cpos_h_buf_[2] = {};
    void* dact_ = nullptr;                                      // and its bf16 rows [C][E] (a tap's, then the context's)
    int32_t* cpos_ = nullptr;                                   // and the rows' positions [C][3]
    int32_t* cpos_h_ = nullptr;                                 // (pinned staging)
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::museglimmer
