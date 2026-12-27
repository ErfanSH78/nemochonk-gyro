// Host-only unit tests for NcDraftPace (no CUDA).
#include "nc_draft_pace.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using strata::nemochonk::NcDraftPace;
using strata::nemochonk::NcPipeDraftPace;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void test_choose_n_probabilities() {
    NcDraftPace p;
    // High confidence -> pick all 3 drafts.
    const float hi[3] = {0.95f, 0.90f, 0.85f};
    CHECK(p.choose_n(hi, 3) == 3);
    CHECK(p.choose_n(hi, 2) == 2);
    CHECK(p.choose_n(hi, 1) == 1);
    CHECK(p.choose_n(hi, 0) == 0);

    // Very low confidence -> pick 0 drafts (save target step cost).
    const float lo[3] = {0.05f, 0.05f, 0.05f};
    CHECK(p.choose_n(lo, 3) == 0);

    // Sharp drop after draft 1 -> pick 1 draft.
    const float drop1[3] = {0.90f, 0.05f, 0.05f};
    CHECK(p.choose_n(drop1, 3) == 1);

    // Sharp drop after draft 2 -> pick 2 drafts.
    const float drop2[3] = {0.95f, 0.90f, 0.05f};
    CHECK(p.choose_n(drop2, 3) == 2);
}

static void test_choose_n_seven_drafts() {
    NcDraftPace p;
    static_assert(NcDraftPace::kMaxDrafts == 7);
    const float hi7[7] = {0.98f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.91f};
    CHECK(p.choose_n(hi7, 7) == 7);
    CHECK(p.choose_n(hi7, 5) == 5);

    // Sharp drop after draft 5 -> pick 5 drafts.
    const float drop5[7] = {0.98f, 0.96f, 0.95f, 0.94f, 0.93f, 0.05f, 0.05f};
    CHECK(p.choose_n(drop5, 7) == 5);

    // Zero exposed draft wait (overlapped launch) updates draft_ms toward 0.
    for (int i = 0; i < 40; ++i) {
        p.observe(true, 7, 7, 8, hi7, 0.0, 20.9);
    }
    CHECK(p.draft_ms < 0.05);
}

static void test_unmeasured_depth_slope_estimate() {
    // Slower GPU than defaults: depths 0..3 measured at ~3x default; unmeasured depth 4
    // must extrapolate from the measured slope (~44 ms), not keep the raw 14.9 ms default
    // which would make depth 4 look artificially faster than depth 3.
    NcDraftPace slow;
    const float hi7[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    for (int i = 0; i < 40; ++i) {
        slow.observe(false, 0, 0, 1, nullptr, 0.0, 19.5);
        slow.observe(true, 2, 2, 3, hi7, 1.0, 33.0);
        slow.observe(true, 3, 3, 4, hi7, 1.0, 39.0);
    }
    CHECK(slow.step_n[4] == 0);
    CHECK(slow.est_step_ms(4) > slow.step_ms[3] + 3.0);
    // Low-confidence 4th draft must not be chosen just because depth 4's raw default is 14.9 ms.
    const float drop3[7] = {0.95f, 0.95f, 0.95f, 0.05f, 0.05f, 0.05f, 0.05f};
    CHECK(slow.choose_n(drop3, 7) == 3);

    // Faster GPU than defaults: depths 2..3 measured at ~0.25x default; unmeasured depth 4..7
    // must extrapolate from the fast slope (~3.7 ms for depth 4), not stay stuck at 14.9 ms
    // which would prevent depth 4..7 from ever being chosen.
    NcDraftPace fast;
    for (int i = 0; i < 40; ++i) {
        fast.observe(false, 0, 0, 1, nullptr, 0.0, 1.62);
        fast.observe(true, 2, 2, 3, hi7, 0.2, 2.75);
        fast.observe(true, 3, 3, 4, hi7, 0.2, 3.25);
    }
    CHECK(fast.step_n[4] == 0);
    CHECK(fast.est_step_ms(4) < 5.0);
    CHECK(fast.choose_n(hi7, 7) == 7);

    // Only 3-draft steps measured, on a GPU 3x slower than the defaults: the shorter ones are slower too.
    NcDraftPace only3;
    for (int i = 0; i < 40; ++i) only3.observe(true, 3, 3, 4, hi7, 1.0, 39.0);
    CHECK(only3.est_step_ms(0) > 18.0 && only3.est_step_ms(0) < 21.0);
    CHECK(std::fabs(only3.plain_tok_per_ms() * only3.est_step_ms(0) - 1.0) < 1e-9);
}

static void test_pipe_pace_unchanged() {
    static_assert(NcPipeDraftPace::kMaxDrafts == 3);
    NcPipeDraftPace pp;
    const float probs[6] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const int max_d[2] = {7, 7};
    int out_d[2] = {};
    const int added = pp.choose_drafts(2, probs, max_d, 16, out_d);
    CHECK(out_d[0] <= 3 && out_d[1] <= 3);
    CHECK(added == out_d[0] + out_d[1] && added <= 6);
}

static void test_calibration_shifts_choice() {
    NcDraftPace p;
    const float mid[3] = {0.75f, 0.75f, 0.75f};
    CHECK(p.choose_n(mid, 3) == 3);

    // Drafter is overconfident: predicts ~1.73 hits, gets 0 hits repeatedly.
    for (int i = 0; i < 40; ++i) {
        p.observe(true, 3, 0, 1, mid, 1.48, 12.90, false);
    }
    CHECK(p.cal_factor() < 0.3);
    CHECK(p.choose_n(mid, 3) == 0);

    // Filter-replaced rounds must not corrupt calibration.
    NcDraftPace q;
    const double cal0 = q.cal_factor();
    for (int i = 0; i < 20; ++i) {
        q.observe(true, 3, 0, 1, mid, 1.48, 12.90, /*filter_replaced=*/true);
    }
    CHECK(std::fabs(q.cal_factor() - cal0) < 1e-9);
}

static void test_pause_backoff_and_recovery() {
    NcDraftPace p;
    const float probs[3] = {0.5f, 0.5f, 0.5f};

    // Losing prose: 1.5 tok / 14.38 ms = 0.104 tok/ms < plain 1 / 6.49 = 0.154 tok/ms.
    for (int i = 0; i < NcDraftPace::kWindowRounds; ++i) {
        CHECK(p.should_draft());
        const int acc = (i & 1);  // avg 1.5 tok/round
        p.observe(true, 3, acc, acc + 1, probs, 1.48, 12.90);
    }
    CHECK(p.is_paused());
    CHECK(!p.should_draft());
    CHECK(p.pause_len == 64);

    // Run 63 plain tokens -> still paused.
    for (int i = 0; i < 63; ++i) {
        p.observe(false, 0, 0, 1, nullptr, 0.0, 6.49);
        CHECK(p.is_paused());
    }
    // 64th plain token -> enters Trial.
    p.observe(false, 0, 0, 1, nullptr, 0.0, 6.49);
    CHECK(p.mode == NcDraftPace::Mode::Trial);
    CHECK(p.should_draft());

    // Losing trial (8 rounds of 1 tok / 14.38 ms) -> doubles pause to 128.
    for (int i = 0; i < NcDraftPace::kTrialRounds; ++i) {
        CHECK(p.mode == NcDraftPace::Mode::Trial);
        p.observe(true, 3, 0, 1, probs, 1.48, 12.90);
    }
    CHECK(p.is_paused());
    CHECK(p.pause_len == 128);

    // Keep losing trials -> backoff 128 -> 256 -> 512 -> capped at 512.
    for (int expected_pause : {128, 256, 512, 512}) {
        CHECK(p.pause_len == expected_pause);
        for (int i = 0; i < expected_pause; ++i) {
            p.observe(false, 0, 0, 1, nullptr, 0.0, 6.49);
        }
        CHECK(p.mode == NcDraftPace::Mode::Trial);
        for (int i = 0; i < NcDraftPace::kTrialRounds; ++i) {
            p.observe(true, 3, 0, 1, probs, 1.48, 12.90);
        }
        CHECK(p.is_paused());
    }
    CHECK(p.pause_len == 512);

    // Now finish 512-token pause and WIN the trial (3.5 tok / 14.38 ms > 0.154).
    for (int i = 0; i < 512; ++i) {
        p.observe(false, 0, 0, 1, nullptr, 0.0, 6.49);
    }
    CHECK(p.mode == NcDraftPace::Mode::Trial);
    for (int i = 0; i < NcDraftPace::kTrialRounds; ++i) {
        p.observe(true, 3, 3, 4, probs, 1.48, 12.90);
    }
    CHECK(p.mode == NcDraftPace::Mode::Active);
    CHECK(p.pause_len == 64);
    CHECK(p.should_draft());
}

// After a stretch without a single hit the text becomes easy: the pacer must draft again.
static void test_recovers_after_bad_stretch() {
    NcDraftPace p;
    const float sure[3] = {0.95f, 0.95f, 0.95f};
    double ms[4] = {6.49, 9.18, 11.01, 12.90};
    auto round = [&](bool hits) {
        if (!p.should_draft()) { p.observe(false, 0, 0, 1, nullptr, 0.0, ms[0]); return 0; }
        const int n = p.choose_n(sure, 3), a = hits ? n : 0;
        p.observe(true, n, a, a + 1, sure, 1.48, ms[n]);
        return n;
    };
    for (int i = 0; i < 400; ++i) round(false);
    int drafted = 0;
    for (int i = 0; i < 1200; ++i) drafted = round(true);
    CHECK(drafted == 3);
}

static void test_new_chat_resets_pause_keeps_timings() {
    NcDraftPace p;
    const float probs[3] = {0.5f, 0.5f, 0.5f};
    for (int i = 0; i < NcDraftPace::kWindowRounds; ++i) {
        p.observe(true, 3, 0, 1, probs, 2.0, 14.0);
    }
    CHECK(p.is_paused());
    const double learned_draft_ms = p.draft_ms;
    CHECK(learned_draft_ms > 1.6);

    p.on_new_chat();
    CHECK(p.mode == NcDraftPace::Mode::Active);
    CHECK(p.pause_len == 64);
    CHECK(p.should_draft());
    CHECK(std::fabs(p.draft_ms - learned_draft_ms) < 1e-9);
}

int main() {
    test_choose_n_probabilities();
    test_choose_n_seven_drafts();
    test_unmeasured_depth_slope_estimate();
    test_pipe_pace_unchanged();
    test_calibration_shifts_choice();
    test_pause_backoff_and_recovery();
    test_recovers_after_bad_stretch();
    test_new_chat_resets_pause_keeps_timings();
    std::printf("nc_draft_pace_test: all tests passed\n");
    return 0;
}
