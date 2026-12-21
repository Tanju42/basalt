// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs (one a card), a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        if (c.done) cudaEventDestroy(c.done);
        if (c.sent) cudaEventDestroy(c.sent);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            const cudaError_t e = cudaStreamSynchronize(c.stream);
            if (e != cudaSuccess) {   // which card, and why: the sticky error otherwise surfaces as "a card's stream failed" alone
                basalt::log::error("basalt museglimmer", "card CUDA%d's stream: %s (%s)", c.dev, cudaGetErrorString(e), cudaGetErrorName(e));
                ok = false;
            }
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaEventCreateWithFlags(&cd.sent, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: the flags, then each later card's input (x fp32, act bf16), then the rows back
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2, flags = 256;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t bytes = flags + (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    uint32_t* flag = reinterpret_cast<uint32_t*>(at);
    at += flags;
    into.assign((size_t) n, Hand{});
    for (int c = 1; c < n; ++c) {
        Hand& h = into[(size_t) c];
        h.flag = flag + 16 * c;   // each flag on its own 64 bytes
        h.x = reinterpret_cast<float*>(at);
        h.act = reinterpret_cast<float*>(at + x);
        at += x + act;
    }
    ret_flag = flag;
    ret = reinterpret_cast<float*>(at);
    at += x;
    tap.assign(kTaps, nullptr);
    for (int j = 0; j < kTaps; ++j)
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            tap[(size_t) j] = reinterpret_cast<float*>(at);
            at += x;
        }
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// ---- a window: one graph a card

// The main card: the embedding, its layers, the rows to the next card; then the last card's final-normed rows back and the
// head over the last `head` rows (as body()).
void Session::split_main_body(int rows, int head, int64_t full_keys, float* logits) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        const Mat& em = m_.embedding();
        embed_mat(em, x.io, rows, E, g_.rms_eps, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, full_keys, stream_);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
    bk::signal_flag(h.flag, 1, stream_);
    bk::wait_flag_ge(sp.ret_flag, 1, stream_);
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps, in j order after the main card's
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(x.mlp, sp.tap[(size_t) j], n, stream_);
            drafter_tap(j, x.mlp, rows);
        }
    if (head <= 0) return;
    bk::copy_from_mapped(x.xn + (size_t) (rows - head) * E, sp.ret + (size_t) (rows - head) * E, (int64_t) head * E, stream_);
    bk::PdlScope pdl(true, true);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, int64_t full_keys) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::wait_flag_ge(in.flag, 1, st);
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, full_keys, st);
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
        bk::signal_flag(out.flag, 1, st);
    } else {
        bk::copy_from_mapped(sp.ret, x.xn, n, st);
        bk::signal_flag(sp.ret_flag, 1, st);
    }
}

// A window over the cards: every card's graph for the window's shape (a decode window's `shape`, or a batch's composition
// from view_), captured before any of them runs (a graph waits on the card before it, so no kernel may load lazily while a
// wait holds a card), the later cards' launched first. The window before has run on every card when the flags come down.
bool Session::split_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err) {
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) *(volatile uint32_t*) sp.into[(size_t) c].flag = 0;
    *(volatile uint32_t*) sp.ret_flag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
    }
    std::vector<core::CapturedGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<core::CapturedGraph> fresh((size_t) n);
        for (int c = n - 1; c >= 0; --c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            if (!fresh[(size_t) c].begin(st, err)) return false;
            if (c > 0) split_card_body(c, rows, full_keys);
            else split_main_body(rows, head, full_keys, logits);
            if (!fresh[(size_t) c].end(st, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    for (int c = n - 1; c > 0; --c) {
        const core::OnDevice on(m_.device_of(c));
        if (!(*gs)[(size_t) c].launch(sp.cards[(size_t) c].stream, err)) return false;
    }
    return (*gs)[0].launch(stream_, err);
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut); the main card's stream waits for the last card.
//
// Pipelined (a Q8_0 pack on two cards, prompt chunks of prefill_chunk): the same work in the same order on each card, but the
// main card takes chunk k + 1 while the second card is on chunk k. For chunk k, in this order on the host:
//   split_main(k)   the main card's layers (its tap sum k % 2); its `done` event
//   split_finish(k - 1)   the main card's side of the taps of the chunk before (their blocks over the rows the second card
//                   sent), the wait for the last card, the drafter commit of that chunk
//   split_rest(k)   the later cards' layers (their taps sent, not run)
// so the main card's stream runs chunk k, then chunk k - 1's taps and commit, then chunk k + 1; the second card waits for
// the main card's `done` and its own earlier chunk. The rows are bit for bit the serial path's: no arithmetic moves, only
// when it runs. What it shares between chunks is double-buffered or event-ordered: the main card's residual and bf16 rows (the
// second card's copies of chunk k are done, `sent`, before chunk k + 1 embeds), the tap sum and its positions (k % 2), the
// rows of a tap sent to the main card (tap_used_ before the next send).
void Session::split_main(const int32_t* tokens, const float* pic, int n, int64_t pos0, int parity) {
    SplitShared& sp = *sh_->split;
    if (parity >= 0) {   // pipelined: the chunk before's copies out of this card's buffers are done before this chunk's rows replace them
        cudaStreamWaitEvent(stream_, sp.cards[1].sent, 0);
        sh_->prompt.use_tap_buffer(parity);
    }
    if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0));
    else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    const core::OnDevice on(sp.cards[0].dev);
    cudaEventRecord(sp.cards[0].done, stream_);
}

void Session::split_rest(int n, int64_t pos0, int parity) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        if (c > 1) {
            const core::OnDevice on(before.dev);
            cudaEventRecord(before.done, prev_st);
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_);
        p.defer_taps(parity >= 0);
        cudaStreamWaitEvent(cd.stream, before.done, 0);
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, (size_t) n * E * 4, cd.stream);
        if (g_.q8) {   // a Q8_0 pack: the next layer's input as bf16 rows
            cudaMemcpyPeerAsync(p.ab_rows(), cd.dev, prev->ab_rows(), before.dev, (size_t) n * E * 2, cd.stream);
        } else {
            cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, basalt::prefill::fp4_dense::act_bytes(n, E), cd.stream);
            cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream);
        }
        if (c == 1) cudaEventRecord(cd.sent, cd.stream);
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false);
        prev = &p;
        prev_st = cd.stream;
    }
    const SplitShared::Card& last = sp.cards.back();
    {
        const core::OnDevice on(last.dev);
        cudaEventRecord(last.done, prev_st);
    }
    if (parity < 0) cudaStreamWaitEvent(stream_, last.done, 0);
}

void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0) {
    split_main(tokens, pic, n, pos0, -1);
    split_rest(n, pos0, -1);
}

// A pipelined chunk's end on the main card's stream (see above): the taps of the later cards' layers, the wait for the last
// card, then the drafter's commit of the chunk.
void Session::split_finish(int n, int64_t pos0, int parity) {
    SplitShared& sp = *sh_->split;
    sh_->prompt.use_tap_buffer(parity);
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const core::OnDevice on(sp.cards[(size_t) c].dev);
        sp.cards[(size_t) c].sh->prompt.drain_taps(n);
    }
    cudaStreamWaitEvent(stream_, sp.cards.back().done, 0);
    if (ds_) sh_->prompt.draft_commit(*ds_, n, pos0, stream_);
}

/// A Q8_0 pack's prompt chunks on two cards run pipelined unless BASALT_Q8_PIPE=0 (at most one tap on the later card: its rows'
/// staging on the main card is one buffer).
bool Session::split_pipelined() const {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_Q8_PIPE");
        return !(e && e[0] == '0');
    }();
    if (!on || !g_.q8 || m_.cut().cards() != 2) return false;
    int late = 0;
    for (int j = 0; j < kTaps; ++j) late += kTapLayers[j] >= m_.cut().end(0);
    return late <= 1;
}

}  // namespace basalt::models::museglimmer
