// Host-only adaptive pacing for DFlash2 speculative drafting.
// Tracks per-depth round times, calibrates drafter probabilities against realized hits,
// picks the draft count 0..7 maximizing expected tokens/ms, and pauses drafting when it loses to plain decoding.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::nemochonk {

struct NcDraftPace {
    static constexpr int kMaxDrafts = 7;
    static constexpr int kWindowRounds = 32;
    static constexpr int kTrialRounds = 8;
    static constexpr int kPauseMinTokens = 64;
    static constexpr int kPauseMaxTokens = 512;
    static constexpr int kSingleWindowRounds = 16;
    static constexpr int kSingleTrialRounds = 4;
    static constexpr int kSinglePauseMinTokens = 128;
    static constexpr int kSinglePauseMaxTokens = 1024;

    bool single_card = false;

    enum class Mode { Active, Paused, Trial };

    // Measured defaults (ms) for 2x RTX 2080 Ti duo step T=1..8 and drafter pass.
    static constexpr std::array<double, kMaxDrafts + 1> kDefaultStepMs = {
        6.49, 9.18, 11.01, 12.90, 14.9, 16.9, 18.9, 20.9
    };
    std::array<double, kMaxDrafts + 1> step_ms = kDefaultStepMs;
    std::array<uint32_t, kMaxDrafts + 1> step_n = {};
    double draft_ms = 1.48;
    uint32_t draft_n = 0;

    // Running calibration: actual hits / predicted hits (EWMA with gentle prior).
    double hit_ewma = 2.0;
    double pred_ewma = 2.0;

    Mode mode = Mode::Active;
    int pause_len = kPauseMinTokens;
    int pause_rem = 0;

    // Last kWindowRounds rounds while Active.
    std::array<int, kWindowRounds> win_tok = {};
    std::array<double, kWindowRounds> win_ms = {};
    int win_head = 0;
    int win_count = 0;
    int win_tok_sum = 0;
    double win_ms_sum = 0.0;

    // Trial accumulator (kTrialRounds rounds after a pause).
    int trial_rounds = 0;
    int trial_tok = 0;
    double trial_ms = 0.0;

    // Call when switching to a new chat or non-contiguous slot/position.
    // Keeps learned hardware timings; resets pause/trial state and window.
    int window_rounds() const { return single_card ? kSingleWindowRounds : kWindowRounds; }
    int trial_rounds_cap() const { return single_card ? kSingleTrialRounds : kTrialRounds; }
    int pause_min_tokens() const { return single_card ? kSinglePauseMinTokens : kPauseMinTokens; }
    int pause_max_tokens() const { return single_card ? kSinglePauseMaxTokens : kPauseMaxTokens; }

    void on_new_chat() {
        mode = Mode::Active;
        pause_len = pause_min_tokens();
        pause_rem = 0;
        hit_ewma = pred_ewma = 2.0;
        clear_window();
        trial_rounds = 0;
        trial_tok = 0;
        trial_ms = 0.0;
    }

    bool is_paused() const { return mode == Mode::Paused; }
    bool should_draft() const { return mode != Mode::Paused; }

    double cal_factor() const {
        const double raw = (pred_ewma > 1e-6) ? (hit_ewma / pred_ewma) : 1.0;
        return std::clamp(raw, 0.1, 2.0);
    }

    double est_step_ms(int n) const {
        const int idx = std::clamp(n, 0, kMaxDrafts);
        if (step_n[(size_t)idx] > 0) return std::max(step_ms[(size_t)idx], 0.05);
        int hi = -1, lo = -1;
        for (int i = idx - 1; i >= 0; --i) {
            if (step_n[(size_t)i] > 0) {
                if (hi < 0) hi = i;
                else { lo = i; break; }
            }
        }
        if (hi >= 0 && lo >= 0) {
            const double slope = std::max(0.0, (step_ms[(size_t)hi] - step_ms[(size_t)lo]) / static_cast<double>(hi - lo));
            return std::max(step_ms[(size_t)hi] + slope * static_cast<double>(idx - hi), 0.05);
        }
        if (single_card && hi >= 0) {
            int above = -1;
            for (int i = idx + 1; i <= kMaxDrafts; ++i) {
                if (step_n[(size_t)i] > 0) { above = i; break; }
            }
            if (above > hi) {
                const double slope = std::max(0.0, (step_ms[(size_t)above] - step_ms[(size_t)hi]) / static_cast<double>(above - hi));
                return std::max(step_ms[(size_t)hi] + slope * static_cast<double>(idx - hi), 0.05);
            }
        }
        if (hi >= 0) {
            const double scale = step_ms[(size_t)hi] / std::max(kDefaultStepMs[(size_t)hi], 0.05);
            return std::max(kDefaultStepMs[(size_t)idx] * scale, 0.05);
        }
        for (int i = idx + 1; i <= kMaxDrafts; ++i) {  // only longer steps measured: the same scale the other way
            if (step_n[(size_t)i] > 0) return std::max(kDefaultStepMs[(size_t)idx] * step_ms[(size_t)i] / kDefaultStepMs[(size_t)i], 0.05);
        }
        return std::max(step_ms[(size_t)idx], 0.05);
    }

    double plain_tok_per_ms() const {
        return 1.0 / est_step_ms(0);
    }

    // Given drafter probabilities probs[0..kMaxDrafts-1] after draft() ran,
    // pick n in 0..max_drafts maximizing expected tokens / expected round ms.
    int choose_n(const float* probs, int max_drafts) const {
        const int lim = std::clamp(max_drafts, 0, kMaxDrafts);
        if (lim <= 0 || !probs) return 0;

        const double cal = cal_factor();
        const double d_ms = std::max(draft_ms, 0.0);

        int best_n = 0;
        double best_rate = 1.0 / std::max(d_ms + est_step_ms(0), 0.05);
        double surv = 1.0;
        double exp_tok = 1.0;

        for (int n = 1; n <= lim; ++n) {
            const double p = std::clamp(static_cast<double>(probs[n - 1]), 0.0, 1.0);
            const double q = std::clamp(cal * p, 0.0, 1.0);
            surv *= q;
            exp_tok += surv;
            const double rate = exp_tok / std::max(d_ms + est_step_ms(n), 0.05);
            if (rate > best_rate) {
                best_rate = rate;
                best_n = n;
            }
        }
        return best_n;
    }

    // Record one completed round.
    // called_drafter: true if NcDflash2 ran this round.
    // n_sent: number of draft tokens passed to target step (0..7).
    // accepted: number of draft tokens accepted (0..n_sent).
    // emitted: total tokens emitted this round (normally accepted + 1).
    // probs: drafter's raw probabilities [0..n_sent-1] when called_drafter && n_sent > 0.
    // this_draft_ms: exposed wait ms of draft_finish() (or full draft() when not pre-launched; 0 if !called_drafter).
    // this_step_ms: elapsed ms of target duo step + sampling + async pre-launch/rollback queue (disjoint from this_draft_ms,
    //               so this_draft_ms + this_step_ms equals the real wall time of the round).
    // filter_replaced: true if NcEmitFilter rewrote a token (skip calibration update).
    void observe(bool called_drafter, int n_sent, int accepted, int emitted,
                 const float* probs, double this_draft_ms, double this_step_ms,
                 bool filter_replaced = false) {
        const int n = std::clamp(n_sent, 0, kMaxDrafts);
        if (this_step_ms > 0.0) {
            update_ema(step_ms[n], step_n[n], this_step_ms, single_card);
        }
        if (called_drafter && this_draft_ms >= 0.0) {
            update_ema(draft_ms, draft_n, this_draft_ms, single_card);
        }

        if (called_drafter && n > 0 && probs && !filter_replaced) {
            double surv = 1.0;
            double raw_pred = 0.0;
            for (int i = 0; i < n; ++i) {
                surv *= std::clamp(static_cast<double>(probs[i]), 0.0, 1.0);
                raw_pred += surv;
            }
            constexpr double kDecay = 0.96;
            hit_ewma = kDecay * hit_ewma + static_cast<double>(std::max(0, accepted));
            pred_ewma = kDecay * pred_ewma + raw_pred;
        }

        const int tok = std::max(1, emitted);
        const double total_ms = std::max(0.05, (called_drafter ? std::max(0.0, this_draft_ms) : 0.0)
                                               + std::max(0.0, this_step_ms));

        if (mode == Mode::Paused) {
            pause_rem -= tok;
            if (pause_rem <= 0) {
                mode = Mode::Trial;
                hit_ewma = pred_ewma = 2.0;  // a factor learned from a bad stretch would keep choosing no drafts and never change again
                trial_rounds = 0;
                trial_tok = 0;
                trial_ms = 0.0;
            }
            return;
        }

        if (mode == Mode::Trial) {
            if (!called_drafter) return;
            trial_rounds += 1;
            trial_tok += tok;
            trial_ms += total_ms;
            if (trial_rounds >= trial_rounds_cap()) {
                const double trial_rate = static_cast<double>(trial_tok) / std::max(trial_ms, 0.05);
                if (trial_rate >= plain_tok_per_ms()) {
                    mode = Mode::Active;
                    pause_len = pause_min_tokens();
                    clear_window();
                } else {
                    pause_len = std::min(pause_max_tokens(), pause_len * 2);
                    pause_rem = pause_len;
                    mode = Mode::Paused;
                }
                trial_rounds = 0;
                trial_tok = 0;
                trial_ms = 0.0;
            }
            return;
        }

        // Mode::Active
        if (!called_drafter) return;
        push_window(tok, total_ms);
        if (win_count >= window_rounds()) {
            const double draft_rate = static_cast<double>(win_tok_sum) / std::max(win_ms_sum, 0.05);
            if (draft_rate < plain_tok_per_ms()) {
                mode = Mode::Paused;
                pause_len = pause_min_tokens();
                pause_rem = pause_len;
                clear_window();
            }
        }
    }

private:
    static void update_ema(double& avg, uint32_t& count, double val, bool fast_init = false) {
        count += 1;
        const double alpha = fast_init
            ? ((count <= 4u) ? (1.0 / static_cast<double>(count)) : 0.15)
            : ((count <= 10u) ? (1.0 / static_cast<double>(count + 2u)) : 0.1);
        avg += alpha * (val - avg);
    }

    void clear_window() {
        win_head = 0;
        win_count = 0;
        win_tok_sum = 0;
        win_ms_sum = 0.0;
    }

    void push_window(int tok, double ms) {
        const int wcap = window_rounds();
        if (win_count == wcap) {
            win_tok_sum -= win_tok[win_head];
            win_ms_sum -= win_ms[win_head];
        } else {
            win_count += 1;
        }
        win_tok[win_head] = tok;
        win_ms[win_head] = ms;
        win_tok_sum += tok;
        win_ms_sum += ms;
        win_head = (win_head + 1) % wcap;
    }
};


// Group-level adaptive pacing for pipelined DFlash2 drafting (2..8 chats, up to 16 rows/group).
// Tracks measured tick stage times per total row count R=1..16 and drafter times per chat count,
// picks draft counts jointly across all chats of a group to maximize E[tok] / E[ms],
// and falls back to 1 row/chat within ~32 ticks when drafting loses to plain decoding (prose).
struct NcPipeDraftPace {
    static constexpr int kMaxRows = 16;
    static constexpr int kMaxDrafts = 3;
    static constexpr int kWindowTicks = 32;
    static constexpr int kTrialTicks = 24;
    // The drafter sees no text while drafting is paused, so its first guesses after a pause are poor: not judged.
    static constexpr int kWarmTicks = 40;
    static constexpr int kPauseMinTicks = 256;
    static constexpr int kPauseMaxTicks = 2048;
    // 4 chats per group: every draft row is past the 4-row kernels, slower on every kind of text measured.
    static constexpr int kMaxDraftChats = 3;

    enum class Mode { Active, Paused, Trial };

    // Measured defaults (ms): time per tick without the drafter, by rows; drafter by chats.
    std::array<double, kMaxRows + 1> stage_ms = {
        4.00, 4.70, 6.50, 7.40, 8.90, 12.40, 13.60, 14.80, 16.00,
        17.00, 18.40, 19.80, 21.20, 22.60, 24.00, 25.40, 26.80
    };
    std::array<uint32_t, kMaxRows + 1> stage_n = {};
    std::array<double, 9> draft_ms = {0.0, 1.55, 2.00, 2.80, 3.60, 4.40, 5.20, 6.00, 6.80};
    std::array<uint32_t, 9> draft_n = {};

    double hit_ewma = 2.0;
    double pred_ewma = 2.0;

    Mode mode = Mode::Active;
    int pause_len = kPauseMinTicks;
    int pause_rem = 0;
    int warm_rem = kWarmTicks;

    std::array<int, kWindowTicks> win_tok = {};
    std::array<double, kWindowTicks> win_plain_tok = {};
    int win_head = 0;
    int win_count = 0;
    int win_tok_sum = 0;
    double win_plain_tok_sum = 0.0;

    int trial_ticks = 0;
    int trial_tok = 0;
    double trial_plain_tok = 0.0;

    void reset_state() {
        mode = Mode::Active;
        pause_len = kPauseMinTicks;
        pause_rem = 0;
        warm_rem = kWarmTicks;
        hit_ewma = pred_ewma = 2.0;
        clear_window();
        trial_ticks = 0;
        trial_tok = 0;
        trial_plain_tok = 0.0;
    }

    bool is_paused() const { return mode == Mode::Paused; }
    bool should_draft(int n_chats) const { return mode != Mode::Paused && n_chats <= kMaxDraftChats; }

    double cal_factor() const {
        const double raw = (pred_ewma > 1e-6) ? (hit_ewma / pred_ewma) : 1.0;
        return std::clamp(raw, 0.1, 2.0);
    }

    double est_stage_ms(int rows) const {
        return std::max(stage_ms[(size_t)std::clamp(rows, 1, kMaxRows)], 0.05);
    }

    double est_draft_ms(int n_chats) const {
        return std::max(draft_ms[(size_t)std::clamp(n_chats, 1, 8)], 0.0);
    }

    // Choose draft counts out_d[0..n_chats-1] jointly across all chats in the group.
    // probs_flat: [n_chats][kMaxDrafts]; max_d[i]: per-chat cap (0..kMaxDrafts).
    // Returns total drafts added (sum of out_d).
    int choose_drafts(int n_chats, const float* probs_flat, const int* max_d,
                      int row_budget, int* out_d) const {
        for (int i = 0; i < n_chats; ++i) out_d[i] = 0;
        const int budget = std::min(row_budget, kMaxRows);
        if (n_chats <= 0 || !probs_flat || !max_d || budget <= n_chats) return 0;

        struct Cand {
            double surv;
            int chat;
        };
        std::array<Cand, kMaxRows * kMaxDrafts> cands;
        int n_cands = 0;
        const double cal = cal_factor();
        for (int i = 0; i < n_chats; ++i) {
            const int lim = std::clamp(max_d[i], 0, kMaxDrafts);
            double surv = 1.0;
            for (int k = 0; k < lim; ++k) {
                const double p = std::clamp(static_cast<double>(probs_flat[i * kMaxDrafts + k]), 0.0, 1.0);
                surv *= std::clamp(cal * p, 0.0, 1.0);
                if (n_cands < (int)cands.size()) cands[(size_t)n_cands++] = {surv, i};
            }
        }
        std::sort(cands.begin(), cands.begin() + n_cands,
                  [](const Cand& a, const Cand& b) { return a.surv > b.surv; });

        const double d_ms = est_draft_ms(n_chats);
        const int max_add = std::min(n_cands, budget - n_chats);
        double exp_tok = static_cast<double>(n_chats);
        int best_add = 0;
        double best_rate = exp_tok / std::max(d_ms + est_stage_ms(n_chats), 0.05);

        for (int k = 1; k <= max_add; ++k) {
            exp_tok += cands[(size_t)(k - 1)].surv;
            const double rate = exp_tok / std::max(d_ms + est_stage_ms(n_chats + k), 0.05);
            if (rate > best_rate) {
                best_rate = rate;
                best_add = k;
            }
        }
        for (int k = 0; k < best_add; ++k) {
            out_d[cands[(size_t)k].chat] += 1;
        }
        return best_add;
    }

    // Observe one completed drafted/plain pipeline tick for a group of `n_chats` chats and `total_rows` rows.
    void observe(int n_chats, int total_rows, bool called_drafter,
                 int total_drafted, int total_accepted, int total_emitted,
                 double raw_pred_hits, double this_draft_ms, double this_stage_ms, double this_tick_ms,
                 bool any_filter_replaced = false) {
        if (n_chats <= 0) return;
        const int r = std::clamp(total_rows, 1, kMaxRows);
        const int nc = std::clamp(n_chats, 1, 8);
        const double d_ms = called_drafter ? std::max(0.0, this_draft_ms) : 0.0;
        if (this_stage_ms > 0.05) {
            update_ema(stage_ms[(size_t)r], stage_n[(size_t)r], this_stage_ms);
        }
        if (called_drafter && d_ms > 0.0) {
            update_ema(draft_ms[(size_t)nc], draft_n[(size_t)nc], d_ms);
        }
        if (called_drafter && total_drafted > 0 && !any_filter_replaced) {
            constexpr double kDecay = 0.96;
            hit_ewma = kDecay * hit_ewma + static_cast<double>(std::max(0, total_accepted));
            pred_ewma = kDecay * pred_ewma + std::max(0.0, raw_pred_hits);
        }

        const int tok = std::max(n_chats, total_emitted);
        const double tick_ms = std::max(0.05, this_tick_ms);
        const double plain_tok = (static_cast<double>(n_chats) / est_stage_ms(n_chats)) * tick_ms;

        if (mode == Mode::Paused) {
            pause_rem -= 1;
            if (pause_rem <= 0) {
                mode = Mode::Trial;
                warm_rem = kWarmTicks;
                hit_ewma = pred_ewma = 2.0;
                trial_ticks = 0;
                trial_tok = 0;
                trial_plain_tok = 0.0;
            }
            return;
        }

        if (!called_drafter) return;
        if (warm_rem > 0) {
            warm_rem -= 1;
            return;
        }

        if (mode == Mode::Trial) {
            trial_ticks += 1;
            trial_tok += tok;
            trial_plain_tok += plain_tok;
            if (trial_ticks >= kTrialTicks) {
                if (static_cast<double>(trial_tok) >= trial_plain_tok) {
                    mode = Mode::Active;
                    pause_len = kPauseMinTicks;
                    clear_window();
                } else {
                    pause_len = std::min(kPauseMaxTicks, pause_len * 2);
                    pause_rem = pause_len;
                    mode = Mode::Paused;
                }
                trial_ticks = 0;
                trial_tok = 0;
                trial_plain_tok = 0.0;
            }
            return;
        }

        push_window(tok, plain_tok);
        if (win_count >= kWindowTicks && static_cast<double>(win_tok_sum) < win_plain_tok_sum) {
            mode = Mode::Paused;
            pause_len = kPauseMinTicks;
            pause_rem = pause_len;
            clear_window();
        }
    }

private:
    static void update_ema(double& avg, uint32_t& count, double val) {
        count += 1;
        const double alpha = (count <= 10u) ? (1.0 / static_cast<double>(count + 2u)) : 0.1;
        avg += alpha * (val - avg);
    }

    void clear_window() {
        win_head = 0;
        win_count = 0;
        win_tok_sum = 0;
        win_plain_tok_sum = 0.0;
    }

    void push_window(int tok, double plain_tok) {
        if (win_count == kWindowTicks) {
            win_tok_sum -= win_tok[(size_t)win_head];
            win_plain_tok_sum -= win_plain_tok[(size_t)win_head];
        } else {
            win_count += 1;
        }
        win_tok[(size_t)win_head] = tok;
        win_plain_tok[(size_t)win_head] = plain_tok;
        win_tok_sum += tok;
        win_plain_tok_sum += plain_tok;
        win_head = (win_head + 1) % kWindowTicks;
    }
};

}  // namespace strata::nemochonk
