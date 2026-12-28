// DFlash2 drafter for the two-card step (one chat writing). Strata's own drafter (src/core/dflash2.cpp) behind plain types.
// The drafter reads normalized activations of the target ("taps") and proposes up to kDrafts tokens in one pass (about 1.5 ms on an RTX 2080 Ti).
// Its answers never change the text: the engine keeps a draft only while it equals the token it sampled itself.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

class NcDflash2 {
public:
    static constexpr int kRows = 8;        // tap rows the landing buffer holds
    static constexpr int kDrafts = 7;      // one-chat maximum drafts: 1 + 7 = 8 rows
    static constexpr int kPipeDrafts = 3;  // pipeline maximum drafts per chat (kept at 3)

    NcDflash2();
    ~NcDflash2();
    NcDflash2(const NcDflash2&) = delete;
    NcDflash2& operator=(const NcDflash2&) = delete;

    // pack: tools/nemochonk_dflash2_pack.py's file. vocab: the tokens it may propose; head_rows: their rows of the target's output matrix
    // (row_bytes each, ggml type head_type); embed(token, out): the token's embedding row as floats. Everything is allocated here.
    // max_drafts 0: no draft_batch(), every chat drafts alone.
    bool load(const std::string& pack, int device, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
              std::function<void(int, float*)> embed, std::string& err, int n_slots = 1, int max_drafts = kPipeDrafts);
    int num_slots() const;
    const std::vector<int>& tap_blocks() const;   // blocks whose normalized mixer input is a tap, in order; the final normalized hidden row is the last tap
    int n_taps() const;                           // tap_blocks().size() + 1
    uint64_t vram_bytes() const;

    // The rows the next draft() or context() reads: float [kRows][n_taps][hidden] on the drafter's card, written by the engine.
    float* landing(int slot = 0) const;
    void* stream(int slot = 0) const;             // the chat's CUDA stream on the drafter's card; draft_batch() uses chat 0's
    void reset(int slot = 0);                     // forget everything (another chat, or a position that does not follow)
    // Rows 0..n-1 of landing(slot) are the taps of committed positions pos0 .. pos0+n-1: take them without drafting. Waits.
    bool context(int n, int64_t pos0, std::string& err, int slot = 0);
    // Split draft() into async launch + wait. The anchor embedding upload runs on the drafter's stream;
    // nothing may overwrite landing(slot) or start another launch for this slot until draft_finish() completes. Other slots may launch meanwhile.
    bool draft_launch(int n, int64_t pos0, int anchor, std::string& err, int slot = 0);
    // Wait for the pending launch from draft_launch(). drafts/probs may be null to drain and discard.
    bool draft_finish(int32_t* drafts, float* probs, std::string& err, int slot = 0);
    // The same, then propose the tokens that follow `anchor` (the last token, at position pos0 + n, not yet read by the target).
    // 1 <= n <= kRows. probs: the drafter's certainty of each. Waits.
    bool draft(int n, int64_t pos0, int anchor, int32_t* drafts, float* probs, std::string& err, int slot = 0);
    // Batched drafting across slots `which[0..n-1]` on the drafter's card (Dflash2Batch).
    // taps[i]: device [n_new[i]][n_taps][hidden]; drafts/probs: [n][kPipeDrafts]. Waits on the drafter stream.
    bool draft_batch(const int* which, int n, const float* const* taps, const int* n_new,
                     const int64_t* pos0, const int32_t* anchor, int32_t* drafts, float* probs, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// "cfg" and "mask row" of a pack without a card: used by load() and by the memory estimate before the experts are placed.
struct NcDflash2Info { int hidden = 0; std::vector<int> taps; uint64_t file_bytes = 0; std::vector<float> mask_row; };
bool nc_dflash2_info(const std::string& pack, NcDflash2Info& out, std::string& err);

}  // namespace strata::nemochonk
