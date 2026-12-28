// engine/src/nemochonk/nc_seats_test.cpp - Standalone CUDA-free C++20 unit tests for chat seat placement,
// waiting queue, picture placement/hashing/reuse, and single-flight LRU image cache.
// Builds with g++ or MSVC in C++20 using only -I engine/src/nemochonk (no CUDA, no model file).

#include "nc_chat_store.hpp"
#include "nc_http_json.hpp"
#include "nc_image_cache.hpp"
#include "nc_slot_router.hpp"
#include "nc_tekken.hpp"
#include "nc_think_limit.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace strata::nemochonk;

namespace {

// Minimal deterministic byte-level tokenizer (no tekken.json needed):
// maps each byte b in [0, 255] to vocab token ID (1000 + b).
TekkenTokenizer make_byte_tokenizer() {
    TekkenTokenizer tok;
    tok.vocab_size = 1256;
    tok.num_special_tokens = 1000;
    tok.id_to_bytes.assign((size_t)tok.vocab_size, "");
    tok.is_control.assign((size_t)tok.vocab_size, false);
    for (int i = 0; i < tok.num_special_tokens; ++i) {
        tok.is_control[(size_t)i] = true;
    }
    for (int b = 0; b < 256; ++b) {
        std::string s(1, (char)b);
        tok.bytes_to_rank[s] = b;
        tok.id_to_bytes[(size_t)(tok.num_special_tokens + b)] = s;
    }
    return tok;
}

// Build a realistic Tekken v15 chat token vector:
//   <s> [SYSTEM_PROMPT] <sys_len tokens> [/SYSTEM_PROMPT]
//   followed by `turns` exchanges: [INST] <user_tokens> [/INST] (<reply_tokens> </s> for earlier turns).
std::vector<int> make_chat_prompt(int sys_len, int chat_id, int turns, int msg_len = 32,
                                  int first_msg_override = -1) {
    std::vector<int> p;
    p.reserve((size_t)sys_len + (size_t)turns * (size_t)(msg_len * 2 + 8) + 16);
    p.push_back(TekkenTokenizer::ID_BOS);
    p.push_back(TekkenTokenizer::ID_SYS);
    for (int i = 0; i < sys_len; ++i) p.push_back(2000 + (i % 97));
    p.push_back(TekkenTokenizer::ID_SYS_END);
    for (int t = 0; t < turns; ++t) {
        p.push_back(TekkenTokenizer::ID_INST);
        const int uid = (t == 0 && first_msg_override >= 0) ? first_msg_override : chat_id;
        for (int k = 0; k < msg_len; ++k) p.push_back(5000 + uid * 100 + t * 7 + (k % 5));
        p.push_back(TekkenTokenizer::ID_INST_END);
        if (t + 1 < turns) {
            for (int k = 0; k < msg_len; ++k) p.push_back(9000 + uid * 100 + t * 7 + (k % 5));
            p.push_back(TekkenTokenizer::ID_EOS);
        }
    }
    return p;
}

std::shared_ptr<const NcEncodedImage> make_fake_image(const std::string& bytes, int n_tokens, int dim = 16) {
    auto img = std::make_shared<NcEncodedImage>();
    img->hash = nc_sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    img->n_tokens = n_tokens;
    img->emb_bf16.assign((size_t)n_tokens * (size_t)dim, (uint16_t)0x3F80u);
    img->token_ids.resize((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        img->token_ids[(size_t)i] = nc_image_token_id(img->hash, i);
    }
    return img;
}

// Test 1: New chat with the same 29,000-token start and 7 empty slots goes to an empty slot;
//         the old chat's next request finds its own slot with its full reuse.
bool test_1_new_chat_shared_29k_prefix_uses_empty_slot() {
    std::printf("[nc_seats_test] Test 1: 29k shared prefix with 7 empty slots...\n");
    NcSlotRouter router(8);
    int64_t t = 10000;

    auto c1_t1 = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/1, 64);
    auto d1 = router.select_slot(c1_t1.data(), (int)c1_t1.size(), t);
    if (d1.slot_id != 0 || d1.reason != NcRouteReason::EmptySlot || d1.matched_prefix != 0) {
        std::fprintf(stderr, "FAIL T1: chat 1 turn 1 expected empty slot 0, got slot=%d reason=%s pfx=%d\n",
                     d1.slot_id, nc_route_reason_name(d1.reason), d1.matched_prefix);
        return false;
    }
    router.mark_busy(0, t);

    // Simulate chat 1 completing turn 1 (live end has prompt + reply, checkpoint saved at end of turn 1 prompt).
    std::vector<int> c1_live = c1_t1;
    for (int k = 0; k < 64; ++k) c1_live.push_back(9000 + 1 * 100 + 0 * 7 + (k % 5));
    c1_live.push_back(TekkenTokenizer::ID_EOS);
    t += 5000;
    router.mark_idle(0, (int)c1_live.size(), c1_live, t);
    router.set_checkpoints(0, {c1_t1, c1_live});

    // New chat 2 has the exact same 29,000-token system prompt, different first user message, 7 slots empty.
    auto c2_t1 = make_chat_prompt(29000, /*chat_id=*/2, /*turns=*/1, 64);
    t += 1000;
    auto d2 = router.select_slot(c2_t1.data(), (int)c2_t1.size(), t);
    if (d2.slot_id != 1 || d2.reason != NcRouteReason::EmptySlot || d2.matched_prefix != 0) {
        std::fprintf(stderr, "FAIL T1: chat 2 must take empty slot 1 (not overwrite slot 0), got slot=%d reason=%s pfx=%d\n",
                     d2.slot_id, nc_route_reason_name(d2.reason), d2.matched_prefix);
        return false;
    }
    router.mark_busy(1, t);
    t += 4000;
    router.mark_idle(1, (int)c2_t1.size(), c2_t1, t);
    router.set_checkpoints(1, {c2_t1});

    // Chat 1's next turn must find slot 0 with full live reuse.
    auto c1_t2 = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/2, 64);
    t += 1000;
    auto d1_t2 = router.select_slot(c1_t2.data(), (int)c1_t2.size(), t);
    if (d1_t2.slot_id != 0 || d1_t2.reason != NcRouteReason::PrefixMatch ||
        d1_t2.matched_prefix != (int)c1_live.size()) {
        std::fprintf(stderr, "FAIL T1: chat 1 turn 2 expected slot 0 reuse=%zu, got slot=%d reason=%s pfx=%d\n",
                     c1_live.size(), d1_t2.slot_id, nc_route_reason_name(d1_t2.reason), d1_t2.matched_prefix);
        return false;
    }
    return true;
}

// Test 2: Two young chats with the same start and a different first user message do not share a slot
//         (and neither do two young chats sharing the first turn but differing in the second user message).
bool test_2_young_chats_do_not_share_slot() {
    std::printf("[nc_seats_test] Test 2: Young chats with equal beginnings do not share a slot...\n");
    NcSlotRouter router(4);
    int64_t t = 1000;

    // Case 2a: Same system prompt, different first user message (even if first few tokens of user msg match).
    auto y1 = make_chat_prompt(3000, 10, 1, 20);
    auto y2 = y1;
    // Diverge near the end of the first user message, right before [/INST].
    y2[y2.size() - 2] += 1;

    auto d1 = router.select_slot(y1.data(), (int)y1.size(), t);
    if (d1.slot_id != 0 || d1.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL T2a: y1 expected empty slot 0\n");
        return false;
    }
    router.mark_busy(0, t);
    router.mark_idle(0, (int)y1.size(), y1, t + 1000);
    router.set_checkpoints(0, {y1});

    auto d2 = router.select_slot(y2.data(), (int)y2.size(), t + 2000);
    if (d2.slot_id != 1 || d2.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL T2a: y2 must NOT share slot 0 (got slot=%d reason=%s)\n",
                     d2.slot_id, nc_route_reason_name(d2.reason));
        return false;
    }

    // Case 2b: Same system prompt AND identical first user/assistant turn, different second user message.
    NcSlotRouter r2(4);
    auto m1 = make_chat_prompt(3000, /*chat_id=*/21, /*turns=*/2, 20, /*first_msg_override=*/99);
    auto m2 = make_chat_prompt(3000, /*chat_id=*/22, /*turns=*/2, 20, /*first_msg_override=*/99);
    r2.mark_busy(0, t);
    r2.mark_idle(0, (int)m1.size(), m1, t + 1000);
    r2.set_checkpoints(0, {m1});
    if (NcSlotRouter::is_same_chat(r2.slot(0), m2.data(), (int)m2.size())) {
        std::fprintf(stderr, "FAIL T2b: two young chats differing in second message must not match\n");
        return false;
    }
    auto dm2 = r2.select_slot(m2.data(), (int)m2.size(), t + 2000);
    if (dm2.slot_id != 1 || dm2.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL T2b: m2 expected empty slot 1, got slot=%d reason=%s\n",
                     dm2.slot_id, nc_route_reason_name(dm2.reason));
        return false;
    }

    // Case 2c: Mature chat (6 turns) whose last 2 turns were edited still keeps its own slot.
    auto mature_old = make_chat_prompt(3000, 30, 6, 16);
    auto mature_edit = make_chat_prompt(3000, 30, 4, 16);
    mature_edit.push_back(77777);
    mature_edit.push_back(TekkenTokenizer::ID_EOS);
    mature_edit.push_back(TekkenTokenizer::ID_INST);
    mature_edit.push_back(88888);
    mature_edit.push_back(TekkenTokenizer::ID_INST_END);
    r2.mark_busy(2, t);
    r2.mark_idle(2, (int)mature_old.size(), mature_old, t + 1000);
    if (!NcSlotRouter::is_same_chat(r2.slot(2), mature_edit.data(), (int)mature_edit.size())) {
        std::fprintf(stderr, "FAIL T2c: mature chat with edited tail should still match its own slot\n");
        return false;
    }
    return true;
}

// Test 3: matched_prefix equals the real reuse if the common prefix ends between two checkpoints;
//         when two slots qualify, the one with larger real reuse wins.
bool test_3_matched_prefix_is_real_reuse_between_checkpoints() {
    std::printf("[nc_seats_test] Test 3: matched_prefix equals real reuse between checkpoints...\n");
    NcSlotRouter router(4);
    int64_t t = 5000;

    // Build a 6-turn chat so checkpoints sit at turn 2 and turn 4, live end at turn 6.
    auto t2 = make_chat_prompt(500, 40, 2, 20);
    auto t3 = make_chat_prompt(500, 40, 3, 20);
    auto t4 = make_chat_prompt(500, 40, 4, 20);
    auto t6 = make_chat_prompt(500, 40, 6, 20);

    router.mark_busy(0, t);
    router.mark_idle(0, (int)t6.size(), t6, t + 1000);
    router.set_checkpoints(0, {t2, t4});

    // Construct a continuation that agrees with t6 past t3 (strictly between checkpoint t2 and checkpoint t4),
    // then diverges before t4.
    std::vector<int> query = t3;
    query.push_back(65432);
    query.push_back(TekkenTokenizer::ID_EOS);
    query.push_back(TekkenTokenizer::ID_INST);
    query.push_back(65433);
    query.push_back(TekkenTokenizer::ID_INST_END);

    const int raw_agr = NcSlotRouter::agreement(router.slot(0).tokens, query.data(), (int)query.size());
    if (!(raw_agr > (int)t2.size() && raw_agr < (int)t4.size())) {
        std::fprintf(stderr, "FAIL T3: setup error raw_agr=%d not in (%zu, %zu)\n", raw_agr, t2.size(), t4.size());
        return false;
    }
    auto dec = router.select_slot(query.data(), (int)query.size(), t + 2000);
    if (dec.slot_id != 0 || dec.reason != NcRouteReason::PrefixMatch || dec.matched_prefix != (int)t2.size()) {
        std::fprintf(stderr, "FAIL T3: expected slot 0 with real reuse=%zu (not raw %d), got slot=%d pfx=%d\n",
                     t2.size(), raw_agr, dec.slot_id, dec.matched_prefix);
        return false;
    }

    // Two slots both qualify for the same chat: slot 0 has checkpoint at t2, slot 1 has checkpoint at t3.
    // Slot 1 is older, yet MUST win because its real reuse (t3.size()) is larger than slot 0's (t2.size()).
    router.mark_busy(1, t - 2000);
    router.mark_idle(1, (int)t6.size(), t6, t - 1000);
    router.set_checkpoints(1, {t2, t3});
    auto dec2 = router.select_slot(query.data(), (int)query.size(), t + 3000);
    if (dec2.slot_id != 1 || dec2.matched_prefix != (int)t3.size()) {
        std::fprintf(stderr, "FAIL T3: expected slot 1 with larger real reuse=%zu, got slot=%d pfx=%d\n",
                     t3.size(), dec2.slot_id, dec2.matched_prefix);
        return false;
    }
    return true;
}

// Test 4: Waiting rules with injected clock (no sleeps):
//   - quiet 29.9 s vs 30.0 s
//   - waiting 119.9 s vs 120.0 s (and 0.099 s vs 0.1 s pass gap)
//   - FCFS order among waiters
//   - own slot admitted while others wait (and empty slot)
//   - cancelled waiter lets next waiter go
//   - short prompt (< 2048) never waits and preserves long-chat protection
bool test_4_waiting_rules() {
    std::printf("[nc_seats_test] Test 4: Seat waiting (29.9s/30s, 119.9s/120s, FCFS, own slot, cancel, short)...\n");

    auto c1 = make_chat_prompt(3000, 1, 1, 32);
    auto c1_next = make_chat_prompt(3000, 1, 2, 32);
    auto c2 = make_chat_prompt(3000, 2, 1, 32);
    auto c3 = make_chat_prompt(3000, 3, 1, 32);
    auto c4 = make_chat_prompt(3000, 4, 1, 32);
    auto short_p = make_chat_prompt(64, 99, 1, 16);  // < 2048 tokens

    // 4a: Quiet 29.9 s (wait) vs 30.0 s (admit longest quiet).
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 5000);  // idle at 5.0 s
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 8000);  // idle at 8.0 s

        q.enqueue(10, c3.data(), (int)c3.size(), 10000);
        if (q.admit_next(r, 34900).admitted) {
            std::fprintf(stderr, "FAIL T4a: must NOT admit at 29.9 s quiet (t=34900)\n");
            return false;
        }
        if (q.next_wakeup_ms(r, 34900) != 100) {
            std::fprintf(stderr, "FAIL T4a: expected next_wakeup_ms=100, got %lld\n",
                         (long long)q.next_wakeup_ms(r, 34900));
            return false;
        }
        auto a = q.admit_next(r, 35000);
        if (!a.admitted || a.req_id != 10 || a.decision.slot_id != 0 || !a.was_deferred || a.waited_ms != 25000) {
            std::fprintf(stderr, "FAIL T4a: must admit slot 0 at 30.0 s quiet (t=35000)\n");
            return false;
        }
    }

    // 4b: Waiting 119.9 s (wait) vs 120.0 s (admit after >= 0.1 s pass gap, never over running).
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 100000);
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 100000);
        q.enqueue(20, c3.data(), (int)c3.size(), 0);

        if (q.admit_next(r, 119900).admitted) {
            std::fprintf(stderr, "FAIL T4b: must NOT admit at 119.9 s wait\n");
            return false;
        }
        if (q.next_wakeup_ms(r, 119900) != 100) {
            std::fprintf(stderr, "FAIL T4b: expected next_wakeup_ms=100 at 119.9 s\n");
            return false;
        }
        auto a = q.admit_next(r, 120000);
        if (!a.admitted || a.req_id != 20 || a.waited_ms != 120000) {
            std::fprintf(stderr, "FAIL T4b: must admit at 120.0 s wait\n");
            return false;
        }
    }

    // 4c: After 120 s wait, never evicts a running slot, and waits 0.1 s pass gap after slot finishes.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        q.enqueue(21, c3.data(), (int)c3.size(), 1000);

        if (q.admit_next(r, 500000).admitted) {
            std::fprintf(stderr, "FAIL T4c: must not evict running slot\n");
            return false;
        }
        r.mark_idle(0, (int)c1.size(), c1, 500000);
        if (q.admit_next(r, 500099).admitted) {
            std::fprintf(stderr, "FAIL T4c: must wait 0.1 s pass gap (got admitted at 99 ms)\n");
            return false;
        }
        if (q.next_wakeup_ms(r, 500099) != 1) {
            std::fprintf(stderr, "FAIL T4c: expected next_wakeup_ms=1 at 99 ms gap\n");
            return false;
        }
        auto a = q.admit_next(r, 500100);
        if (!a.admitted || a.decision.slot_id != 0) {
            std::fprintf(stderr, "FAIL T4c: must admit at 100 ms gap\n");
            return false;
        }
    }

    // 4d: FCFS order among waiters + own slot admitted while others wait.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 0);
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 20000);

        q.enqueue(30, c3.data(), (int)c3.size(), 1000);
        q.enqueue(31, c4.data(), (int)c4.size(), 2000);
        // Chat 1 turn 2 arrives behind waiters 30 and 31 at t=10000 -> must get its own slot 0 immediately!
        q.enqueue(32, c1_next.data(), (int)c1_next.size(), 10000);

        auto a_own = q.admit_next(r, 10000);
        if (!a_own.admitted || a_own.req_id != 32 || a_own.decision.slot_id != 0 ||
            a_own.decision.reason != NcRouteReason::PrefixMatch) {
            std::fprintf(stderr, "FAIL T4d: own slot request must bypass waiters (got admitted=%d req=%llu slot=%d)\n",
                         (int)a_own.admitted, (unsigned long long)a_own.req_id, a_own.decision.slot_id);
            return false;
        }
        r.mark_busy(0, 10000);
        r.mark_idle(0, (int)c1_next.size(), c1_next, 15000);

        // At t=45000, slot 0 is quiet 30 s, slot 1 is quiet 25 s -> req 30 MUST go before req 31 (FCFS).
        auto a30 = q.admit_next(r, 45000);
        if (!a30.admitted || a30.req_id != 30 || a30.decision.slot_id != 0) {
            std::fprintf(stderr, "FAIL T4d: FCFS violated, expected req 30 on slot 0\n");
            return false;
        }
        r.mark_busy(0, 45000);
        // Slot 1 is quiet only 25 s -> req 31 still waits.
        if (q.admit_next(r, 49900).admitted) {
            std::fprintf(stderr, "FAIL T4d: req 31 should still wait at 49.9 s\n");
            return false;
        }
        auto a31 = q.admit_next(r, 50000);
        if (!a31.admitted || a31.req_id != 31 || a31.decision.slot_id != 1) {
            std::fprintf(stderr, "FAIL T4d: req 31 should take slot 1 at 50.0 s\n");
            return false;
        }
    }

    // 4e: Cancelled waiter leaves queue and lets next waiter go.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 0);
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 0);

        q.enqueue(40, c3.data(), (int)c3.size(), 1000);
        q.enqueue(41, c4.data(), (int)c4.size(), 2000);
        if (!q.cancel(40) || q.size() != 1) {
            std::fprintf(stderr, "FAIL T4e: cancel(40) failed\n");
            return false;
        }
        auto a41 = q.admit_next(r, 30000);
        if (!a41.admitted || a41.req_id != 41) {
            std::fprintf(stderr, "FAIL T4e: req 41 must go after req 40 cancelled\n");
            return false;
        }
    }

    // 4f: Short prompt (< 2048 tokens) never waits, and respects long-chat protection when another slot is unprotected.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        // Slot 0: long chat (>= 2048 tokens), older timestamp (t=5000), protected (< 10 min).
        // Slot 1: short chat (< 2048 tokens), newer timestamp (t=8000), unprotected.
        auto small_chat = make_chat_prompt(100, 5, 1, 16);
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 5000);
        r.mark_busy(1, 0); r.mark_idle(1, (int)small_chat.size(), small_chat, 8000);

        // Long waiter 50 waits (quiet < 30 s). Short prompt 51 arrives behind it -> immediately takes slot 1,
        // protecting long chat in slot 0!
        q.enqueue(50, c3.data(), (int)c3.size(), 10000);
        q.enqueue(51, short_p.data(), (int)short_p.size(), 10000);
        auto a_short = q.admit_next(r, 10000);
        if (!a_short.admitted || a_short.req_id != 51 || a_short.decision.slot_id != 1 ||
            a_short.decision.evicted_long_chat) {
            std::fprintf(stderr, "FAIL T4f: short prompt must not wait and must evict unprotected slot 1\n");
            return false;
        }
        // Long waiter 50 is still waiting in queue.
        if (q.size() != 1) {
            std::fprintf(stderr, "FAIL T4f: long waiter 50 should remain queued\n");
            return false;
        }
    }

    return true;
}

// Test 5: Three messages with pictures A, B, C parsed through the server's exact OpenAI JSON
//         message parser (http_detail::parse_openai_chat_messages): each sits in its own message
//         (user + tool + user). The next request with picture D keeps everything before D equal.
//         Also checks consecutive user merge (A [IMG] + B -> A[IMG]B) and text-only parity.
bool test_5_pictures_stay_in_own_messages() {
    std::printf("[nc_seats_test] Test 5: Pictures A, B, C stay in own messages (via server JSON parser)...\n");
    const TekkenTokenizer tok = make_byte_tokenizer();

    auto parse_and_expand = [&](const std::string& json_body,
                                const std::vector<std::shared_ptr<const NcEncodedImage>>& expected_imgs,
                                const std::vector<std::string>& expected_urls,
                                std::vector<int>& out_ids,
                                std::vector<NcImageSpan>& out_spans) -> bool {
        http_detail::JVal jreq;
        http_detail::JParser parser{json_body, 0};
        if (!parser.parse_value(jreq) || jreq.type != http_detail::JVal::Obj) {
            std::fprintf(stderr, "FAIL T5: failed to parse OpenAI JSON body\n");
            return false;
        }
        http_detail::JVal* jmsgs = jreq.get_mut("messages");
        if (!jmsgs || jmsgs->type != http_detail::JVal::Arr) {
            std::fprintf(stderr, "FAIL T5: missing messages array\n");
            return false;
        }
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> urls;
        http_detail::parse_openai_chat_messages(*jmsgs, msgs, urls);
        if (urls != expected_urls) {
            std::fprintf(stderr, "FAIL T5: extracted image URLs mismatch (got %zu vs %zu)\n",
                         urls.size(), expected_urls.size());
            return false;
        }
        auto raw = tok.encode_chat_v15_messages(msgs, "low");
        std::string err;
        if (!nc_expand_image_placeholders(raw, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                          expected_imgs, out_ids, out_spans, err)) {
            std::fprintf(stderr, "FAIL T5: expand images: %s\n", err.c_str());
            return false;
        }
        return true;
    };

    auto imgA = make_fake_image("PNG_IMAGE_A_BYTES_001", 4);
    auto imgB = make_fake_image("PNG_IMAGE_B_BYTES_002", 5);
    auto imgC = make_fake_image("PNG_IMAGE_C_BYTES_003", 3);
    auto imgD = make_fake_image("PNG_IMAGE_D_BYTES_004", 6);

    const std::string urlA = "data:image/png;base64,QUFB";
    const std::string urlB = "data:image/png;base64,QkJC";
    const std::string urlC = "data:image/png;base64,Q0ND";
    const std::string urlD = "data:image/png;base64,RERE";

    const std::string json3 =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"sys prompt\"},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"u1-pre:\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlA + "\"}},"
            "{\"type\":\"text\",\"text\":\":u1-post\"}"
        "]},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"inspect\",\"arguments\":\"{\\\"id\\\": 1}\"}}]},"
        "{\"role\":\"tool\",\"content\":["
            "{\"type\":\"text\",\"text\":\"tool-pre:\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlB + "\"}},"
            "{\"type\":\"text\",\"text\":\":tool-post\"}"
        "]},"
        "{\"role\":\"assistant\",\"content\":\"seen B\"},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"u2-pre:\"},"
            "{\"type\":\"input_image\",\"image_url\":\"" + urlC + "\"},"
            "{\"type\":\"text\",\"text\":\":u2-post\"}"
        "]}"
        "]}";

    std::vector<int> exp3;
    std::vector<NcImageSpan> spans3;
    if (!parse_and_expand(json3, {imgA, imgB, imgC}, {urlA, urlB, urlC}, exp3, spans3)) {
        return false;
    }
    if (spans3.size() != 3) {
        std::fprintf(stderr, "FAIL T5: expected 3 image spans, got %zu\n", spans3.size());
        return false;
    }

    // Verify each image sits INSIDE its own message's delimiters:
    //   msg 1 ([INST]..[/INST]) contains span 0 (A)
    //   tool  ([TOOL_RESULTS]..[/TOOL_RESULTS]) contains span 1 (B)
    //   msg 3 ([INST]..[/INST]) contains span 2 (C)
    std::vector<int> inst_open, inst_close, tr_open, tr_close;
    for (int i = 0; i < (int)exp3.size(); ++i) {
        if (exp3[(size_t)i] == TekkenTokenizer::ID_INST) inst_open.push_back(i);
        else if (exp3[(size_t)i] == TekkenTokenizer::ID_INST_END) inst_close.push_back(i);
        else if (exp3[(size_t)i] == TekkenTokenizer::ID_TOOL_RESULTS) tr_open.push_back(i);
        else if (exp3[(size_t)i] == TekkenTokenizer::ID_TOOL_RESULTS_END) tr_close.push_back(i);
    }
    if (inst_open.size() != 2 || inst_close.size() != 2 || tr_open.size() != 1 || tr_close.size() != 1) {
        std::fprintf(stderr, "FAIL T5: unexpected turn counts\n");
        return false;
    }
    const bool a_in_u1 = (spans3[0].start_pos > inst_open[0] && spans3[0].start_pos + spans3[0].len < inst_close[0]);
    const bool b_in_tr = (spans3[1].start_pos > tr_open[0]   && spans3[1].start_pos + spans3[1].len < tr_close[0]);
    const bool c_in_u2 = (spans3[2].start_pos > inst_open[1] && spans3[2].start_pos + spans3[2].len < inst_close[1]);
    if (!a_in_u1 || !b_in_tr || !c_in_u2) {
        std::fprintf(stderr, "FAIL T5: images did not stay in their own messages (a=%d b=%d c=%d)\n",
                     (int)a_in_u1, (int)b_in_tr, (int)c_in_u2);
        return false;
    }
    // Check [IMG_END] immediately follows each image span and every image token ID is <= -2.
    for (const auto& sp : spans3) {
        if (exp3[(size_t)(sp.start_pos + sp.len)] != TekkenTokenizer::ID_IMG_END) {
            std::fprintf(stderr, "FAIL T5: missing [IMG_END] after image span\n");
            return false;
        }
        for (int k = 0; k < sp.len; ++k) {
            if (exp3[(size_t)(sp.start_pos + k)] > -2) {
                std::fprintf(stderr, "FAIL T5: image token id must be <= -2\n");
                return false;
            }
        }
    }

    // Next request appends assistant reply + 4th message with picture D: everything before the new turn is bit-identical!
    const std::string json4 =
        json3.substr(0, json3.size() - 2) +
        ",{\"role\":\"assistant\",\"content\":\"seen C\"},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"u3-pre:\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlD + "\"}},"
            "{\"type\":\"text\",\"text\":\":u3-post\"}"
        "]}]}";

    std::vector<int> exp4;
    std::vector<NcImageSpan> spans4;
    if (!parse_and_expand(json4, {imgA, imgB, imgC, imgD}, {urlA, urlB, urlC, urlD}, exp4, spans4)) {
        return false;
    }
    if (exp4.size() <= exp3.size() || !std::equal(exp3.begin(), exp3.end(), exp4.begin())) {
        std::fprintf(stderr, "FAIL T5: prefix before picture D changed when D was added\n");
        return false;
    }

    // Verify consecutive user messages rule (reference/nemochonk_dialect.py _merge_users) via JSON parser:
    // msg1 = ("A", imgA), msg2 = ("B") -> A[IMG]B (no "\n\n" after picture).
    const std::string json_merge =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"A\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlA + "\"}}]},"
        "{\"role\":\"user\",\"content\":\"B\"}"
        "]}";
    {
        http_detail::JVal jm;
        http_detail::JParser p{json_merge, 0};
        if (!p.parse_value(jm)) { std::fprintf(stderr, "FAIL T5: merge json parse failed\n"); return false; }
        std::vector<TekkenTokenizer::ChatMessage> m_msgs;
        std::vector<std::string> m_urls;
        http_detail::parse_openai_chat_messages(*jm.get_mut("messages"), m_msgs, m_urls);
        auto m_ids = tok.encode_chat_v15_messages(m_msgs, "none");
        std::vector<int> expected_merge = {
            TekkenTokenizer::ID_BOS, TekkenTokenizer::ID_INST, 1000 + 'A',
            TekkenTokenizer::ID_IMG, 1000 + 'B', TekkenTokenizer::ID_INST_END,
            TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END
        };
        if (m_ids != expected_merge) {
            std::fprintf(stderr, "FAIL T5: consecutive user merge with image did not match A[IMG]B\n");
            return false;
        }
    }

    // Verify text-only chat gives exact same token IDs as baseline.
    const std::string json_txt =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"S\"},"
        "{\"role\":\"user\",\"content\":\"hello\"},"
        "{\"role\":\"user\",\"content\":\"world\"}"
        "]}";
    {
        http_detail::JVal jt;
        http_detail::JParser p{json_txt, 0};
        if (!p.parse_value(jt)) { std::fprintf(stderr, "FAIL T5: text json parse failed\n"); return false; }
        std::vector<TekkenTokenizer::ChatMessage> t_msgs;
        std::vector<std::string> t_urls;
        http_detail::parse_openai_chat_messages(*jt.get_mut("messages"), t_msgs, t_urls);
        auto txt_ids = tok.encode_chat_v15_messages(t_msgs, "none");
        std::vector<int> expected_txt = {
            TekkenTokenizer::ID_BOS, TekkenTokenizer::ID_SYS, 1000 + 'S', TekkenTokenizer::ID_SYS_END,
            TekkenTokenizer::ID_INST,
            1000 + 'h', 1000 + 'e', 1000 + 'l', 1000 + 'l', 1000 + 'o',
            1000 + '\n', 1000 + '\n',
            1000 + 'w', 1000 + 'o', 1000 + 'r', 1000 + 'l', 1000 + 'd',
            TekkenTokenizer::ID_INST_END, TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END
        };
        if (txt_ids != expected_txt || !t_urls.empty()) {
            std::fprintf(stderr, "FAIL T5: text-only chat token IDs changed\n");
            return false;
        }
    }
    return true;
}

// Test 6: Same picture count with one picture swapped, or two pictures in the other order:
//         reuse stops at the first difference (checked in both NcSlotRouter and NcPrefixKvTracker).
bool test_6_swapped_or_reordered_picture_stops_reuse() {
    std::printf("[nc_seats_test] Test 6: Swapped or reordered picture stops reuse at first difference...\n");
    const TekkenTokenizer tok = make_byte_tokenizer();

    auto imgA  = make_fake_image("IMG_ALPHA_BYTES", 4);
    auto imgB  = make_fake_image("IMG_BETA_BYTES",  4);  // same token count as A!
    auto imgB2 = make_fake_image("IMG_BETA_BYTES!", 4);  // 1-byte difference, same token count!
    auto imgC  = make_fake_image("IMG_GAMMA_BYTES", 4);

    auto build_prompt = [&](std::shared_ptr<const NcEncodedImage> p1,
                            std::shared_ptr<const NcEncodedImage> p2,
                            std::shared_ptr<const NcEncodedImage> p3,
                            std::vector<int>& out_ids,
                            std::vector<NcImageSpan>& out_spans) -> bool {
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.push_back({"system", "sys", "", {}, {}});
        TekkenTokenizer::ChatMessage u1; u1.role = "user"; u1.parts = {{false, "m1", -1}, {true, "", 0}};
        msgs.push_back(u1);
        msgs.push_back({"assistant", "r1", "", {}, {}});
        TekkenTokenizer::ChatMessage u2; u2.role = "user"; u2.parts = {{false, "m2", -1}, {true, "", 1}};
        msgs.push_back(u2);
        msgs.push_back({"assistant", "r2", "", {}, {}});
        TekkenTokenizer::ChatMessage u3; u3.role = "user"; u3.parts = {{false, "m3", -1}, {true, "", 2}};
        msgs.push_back(u3);
        auto raw = tok.encode_chat_v15_messages(msgs, "low");
        std::string err;
        return nc_expand_image_placeholders(raw, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                            {p1, p2, p3}, out_ids, out_spans, err);
    };

    std::vector<int> base_ids, swap_b_ids, reorder_ab_ids;
    std::vector<NcImageSpan> base_spans, swap_b_spans, reorder_ab_spans;
    if (!build_prompt(imgA, imgB,  imgC, base_ids,       base_spans) ||
        !build_prompt(imgA, imgB2, imgC, swap_b_ids,     swap_b_spans) ||
        !build_prompt(imgB, imgA,  imgC, reorder_ab_ids, reorder_ab_spans)) {
        std::fprintf(stderr, "FAIL T6: failed to build test prompts\n");
        return false;
    }

    // Checkpoints after turn 1 (after A), after turn 2 (after B), and live end after turn 3 (after C).
    std::vector<int> cp_after_a(base_ids.begin(), base_ids.begin() + base_spans[0].start_pos + base_spans[0].len + 2);
    std::vector<int> cp_after_b(base_ids.begin(), base_ids.begin() + base_spans[1].start_pos + base_spans[1].len + 2);

    NcSlotRouter router(2);
    router.mark_busy(0, 1000);
    router.mark_idle(0, (int)base_ids.size(), base_ids, 2000);
    router.set_checkpoints(0, {cp_after_a, cp_after_b});

    // 6a: Swapped B -> B2: raw agreement must stop at the exact first token of B!
    const int agr_swap = NcSlotRouter::agreement(router.slot(0).tokens, swap_b_ids.data(), (int)swap_b_ids.size());
    if (agr_swap != base_spans[1].start_pos) {
        std::fprintf(stderr, "FAIL T6a: expected agreement to stop at B start=%d, got %d\n",
                     base_spans[1].start_pos, agr_swap);
        return false;
    }
    // Real reuse stops at cp_after_a (cannot reuse cp_after_b!).
    const int reuse_swap = NcSlotRouter::best_slot_prefix(router.slot(0), swap_b_ids.data(), (int)swap_b_ids.size());
    if (reuse_swap != (int)cp_after_a.size()) {
        std::fprintf(stderr, "FAIL T6a: expected real reuse=%zu (checkpoint before B), got %d\n",
                     cp_after_a.size(), reuse_swap);
        return false;
    }

    // 6b: Reordered (A, B, C) -> (B, A, C): raw agreement must stop at the exact first token of A!
    const int agr_reord = NcSlotRouter::agreement(router.slot(0).tokens, reorder_ab_ids.data(), (int)reorder_ab_ids.size());
    if (agr_reord != base_spans[0].start_pos) {
        std::fprintf(stderr, "FAIL T6b: expected agreement to stop at A start=%d, got %d\n",
                     base_spans[0].start_pos, agr_reord);
        return false;
    }
    const int reuse_reord = NcSlotRouter::best_slot_prefix(router.slot(0), reorder_ab_ids.data(), (int)reorder_ab_ids.size());
    if (reuse_reord != 0) {
        std::fprintf(stderr, "FAIL T6b: expected real reuse=0 when first picture reordered, got %d\n", reuse_reord);
        return false;
    }

    // 6c: NcPrefixKvTracker verifies negative IDs <= -2 match when equal, invalidate on swap, and -1 never matches.
    struct MockCp { int pos = 0; int mtp_pos = 0; std::vector<int> tokens; std::vector<int> mtp_tokens; };
    NcPrefixKvTracker kv;
    std::vector<MockCp> cps;
    kv.on_trunk_write(0, base_ids.data(), (int)base_ids.size(), cps);
    cps.push_back({(int)cp_after_a.size(), 0, cp_after_a, {}});
    cps.push_back({(int)cp_after_b.size(), 0, cp_after_b, {}});

    // Same prompt matches cp_after_b (index 1).
    if (kv.find_best_checkpoint_idx(base_ids.data(), (int)base_ids.size() - 1, false, cps) != 1) {
        std::fprintf(stderr, "FAIL T6c: NcPrefixKvTracker failed to match checkpoint with negative image IDs\n");
        return false;
    }
    // Swapped B matches only cp_after_a (index 0).
    if (kv.find_best_checkpoint_idx(swap_b_ids.data(), (int)swap_b_ids.size() - 1, false, cps) != 0) {
        std::fprintf(stderr, "FAIL T6c: NcPrefixKvTracker must stop at cp_after_a when B swapped\n");
        return false;
    }
    // Reordered A/B matches nothing (-1).
    if (kv.find_best_checkpoint_idx(reorder_ab_ids.data(), (int)reorder_ab_ids.size() - 1, false, cps) != -1) {
        std::fprintf(stderr, "FAIL T6c: NcPrefixKvTracker must return -1 when A/B reordered\n");
        return false;
    }
    // Writing nullptr (-1 unknown) over pos 0 invalidates all checkpoints.
    kv.on_trunk_write(0, nullptr, 1, cps);
    if (!cps.empty()) {
        std::fprintf(stderr, "FAIL T6c: -1 unknown write must invalidate checkpoints\n");
        return false;
    }
    return true;
}

// Test 8: Two threads ask for the same picture at the same moment -> encoded once.
//         LRU byte limit strictly respected.
bool test_8_image_cache_single_flight_and_lru_limit() {
    std::printf("[nc_seats_test] Test 8: Single-flight concurrent encode & LRU byte limit...\n");

    // 8a: Single-flight deduplication across two concurrent threads.
    {
        NcImageCache cache(1024 * 1024);
        const std::string payload = "CONCURRENT_IMAGE_BYTES";
        const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());

        std::atomic<int> encode_calls{0};
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_encoder = false;
        bool allow_finish = false;

        auto encode_fn = [&](std::vector<uint16_t>& bf16, int& ntok, std::string&) -> bool {
            encode_calls.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                in_encoder = true;
            }
            gate_cv.notify_all();
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&]() { return allow_finish; });
            }
            ntok = 8;
            bf16.assign(8 * 16, (uint16_t)0x3F80u);
            return true;
        };

        std::shared_ptr<const NcEncodedImage> r1, r2;
        std::string e1, e2;

        std::thread t1([&]() { r1 = cache.get_or_encode(h, encode_fn, e1); });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_encoder; });
        }

        std::atomic<bool> t2_entered{false};
        std::thread t2([&]() {
            t2_entered.store(true, std::memory_order_release);
            r2 = cache.get_or_encode(h, encode_fn, e2);
        });
        while (!t2_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Wait until t2 is provably joined to t1's in-flight entry (with a generous safety ceiling).
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (cache.inflight_waiters() < 1 && std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::yield();
        }
        const size_t joined_waiters = cache.inflight_waiters();
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            allow_finish = true;
        }
        gate_cv.notify_all();

        t1.join();
        t2.join();

        if (joined_waiters != 1 || encode_calls.load() != 1 || !r1 || !r2 ||
            r1.get() != r2.get() || r1->n_tokens != 8) {
            std::fprintf(stderr, "FAIL T8a: expected 1 joined waiter and 1 encode call, got waiters=%zu calls=%d\n",
                         joined_waiters, encode_calls.load());
            return false;
        }
    }

    // 8b: Byte limit strictly respected, least-recently-used evicted first.
    {
        // Each fake image: 10 tokens * 32 bf16 (640 B) + 10 ints (40 B) = 680 bytes.
        const size_t one_img_bytes = 10u * 32u * sizeof(uint16_t) + 10u * sizeof(int);
        const size_t max_bytes = 2u * one_img_bytes;  // holds at most 2 images
        NcImageCache cache(max_bytes);
        int encode_calls = 0;

        auto fetch = [&](const std::string& name, int n_tok = 10) -> std::shared_ptr<const NcEncodedImage> {
            const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(name.data()), name.size());
            std::string err;
            return cache.get_or_encode(
                h,
                [&](std::vector<uint16_t>& bf16, int& ntok, std::string&) {
                    ++encode_calls;
                    ntok = n_tok;
                    bf16.assign((size_t)n_tok * 32u, (uint16_t)0x3F80u);
                    return true;
                },
                err);
        };

        auto a = fetch("img_A");
        auto b = fetch("img_B");
        if (encode_calls != 2 || cache.entry_count() != 2 || cache.bytes_used() != max_bytes) {
            std::fprintf(stderr, "FAIL T8b: expected 2 entries using %zu B, got %zu entries %zu B\n",
                         max_bytes, cache.entry_count(), cache.bytes_used());
            return false;
        }

        // Touch A -> A becomes MRU, B becomes LRU.
        auto a_hit = fetch("img_A");
        if (encode_calls != 2 || a_hit.get() != a.get()) {
            std::fprintf(stderr, "FAIL T8b: expected cache hit on img_A\n");
            return false;
        }

        // Insert C -> must evict B (LRU) and keep A and C.
        auto c = fetch("img_C");
        if (encode_calls != 3 || cache.entry_count() != 2 || cache.bytes_used() > max_bytes || !c) {
            std::fprintf(stderr, "FAIL T8b: byte limit violated after inserting C (bytes=%zu max=%zu)\n",
                         cache.bytes_used(), max_bytes);
            return false;
        }
        // A must still be a cache hit.
        auto a_still = fetch("img_A");
        if (encode_calls != 3 || a_still.get() != a.get()) {
            std::fprintf(stderr, "FAIL T8b: MRU img_A should not have been evicted\n");
            return false;
        }
        // B must have been evicted (miss -> encode_calls becomes 4).
        auto b_miss = fetch("img_B");
        if (encode_calls != 4 || !b_miss || cache.bytes_used() > max_bytes) {
            std::fprintf(stderr, "FAIL T8b: LRU img_B should have been evicted\n");
            return false;
        }
        // Oversized image (> max_bytes) succeeds without exceeding cache byte limit.
        auto huge = fetch("img_HUGE", 50);
        if (!huge || huge->n_tokens != 50 || cache.bytes_used() > max_bytes) {
            std::fprintf(stderr, "FAIL T8b: oversized image exceeded byte limit (%zu > %zu)\n",
                         cache.bytes_used(), max_bytes);
            return false;
        }
    }
    return true;
}

// Test 9 (F1): Picture store smaller than a chat's pictures.
//   - Store holds 2 pictures; chat has 5 pictures; second request adding a 6th picture encodes EXACTLY 1.
//   - If the engine reuses less than the router said, missing pictures are still encoded.
//   - Shared nc_vision_grid_for_size matches Pixtral rounding (1024x1024 -> 1405 tokens).
//   - nc_decode_base64 stops at '=' padding (N1).
bool test_9_lazy_encode_small_cache_5_plus_1() {
    std::printf("[nc_seats_test] Test 9 (F1): 2-picture store, 5-picture chat, +6th encodes exactly 1...\n");

    // 9a: Verify shared vision grid sizing matches Pixtral formula (1024x1024 -> 1036x1036 -> 37x37+36 = 1405).
    const NcVisionGridSpec g1024 = nc_vision_grid_for_size(1024, 1024, 1540, 14, 2, true);
    if (g1024.dst_w != 1036 || g1024.dst_h != 1036 || g1024.mw != 37 || g1024.mh != 37 || g1024.n_tokens != 1405) {
        std::fprintf(stderr, "FAIL T9a: expected 1024x1024 -> 1405 tokens, got %d (dst=%dx%d)\n",
                     g1024.n_tokens, g1024.dst_w, g1024.dst_h);
        return false;
    }

    // 9b: Verify nc_decode_base64 stops at '=' padding (N1).
    {
        const std::string padded = "QQ==AAAA";
        const auto dec = nc_decode_base64(padded.data(), padded.size());
        if (dec.size() != 1 || dec[0] != (uint8_t)'A') {
            std::fprintf(stderr, "FAIL T9b: nc_decode_base64 did not stop at '=' padding (got %zu bytes)\n", dec.size());
            return false;
        }
    }

    // 9c: Store holds 2 pictures, chat has 5 pictures, second request adds 6th -> encodes EXACTLY 1!
    const TekkenTokenizer tok = make_byte_tokenizer();
    const int kToksPerImg = 8;
    const int kDim = 16;
    const size_t one_img_bytes = (size_t)kToksPerImg * (size_t)kDim * sizeof(uint16_t) + (size_t)kToksPerImg * sizeof(int);
    NcImageCache cache(2u * one_img_bytes);  // holds at most 2 pictures

    auto make_meta = [&](const std::string& tag) -> NcImageMeta {
        NcImageMeta m;
        m.raw_bytes.assign(tag.begin(), tag.end());
        m.hash = nc_sha256(m.raw_bytes.data(), m.raw_bytes.size());
        m.n_tokens = kToksPerImg;
        return m;
    };

    auto build_n_pic_chat = [&](int n_pics, std::vector<int>& out_ids, std::vector<NcImageSpan>& out_spans) -> bool {
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.push_back({"system", "shared sys", "", {}, {}});
        std::vector<NcImageMeta> metas;
        for (int i = 0; i < n_pics; ++i) {
            TekkenTokenizer::ChatMessage u;
            u.role = "user";
            u.parts = {{false, "turn-" + std::to_string(i), -1}, {true, "", i}};
            msgs.push_back(std::move(u));
            metas.push_back(make_meta("PICTURE_PAYLOAD_" + std::to_string(i)));
            if (i + 1 < n_pics) {
                msgs.push_back({"assistant", "reply-" + std::to_string(i), "", {}, {}});
            }
        }
        auto raw = tok.encode_chat_v15_messages(msgs, "low");
        std::string err;
        return nc_expand_image_placeholders(raw, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                            metas, out_ids, out_spans, err);
    };

    int encode_calls = 0;
    auto encode_raw = [&](const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& bf16,
                          int& ntok, std::string& eerr, bool& bad_in) -> bool {
        bad_in = false;
        if (!raw || raw_len == 0) { bad_in = true; eerr = "empty"; return false; }
        ++encode_calls;
        ntok = kToksPerImg;
        bf16.assign((size_t)kToksPerImg * (size_t)kDim, (uint16_t)0x3F80u);
        return true;
    };

    // Request 1: 5 pictures on empty slot -> cache_n = 0 -> encodes 5 (cache retains only the last 2: pic 3 and pic 4).
    std::vector<int> ids5;
    std::vector<NcImageSpan> spans5;
    if (!build_n_pic_chat(5, ids5, spans5)) {
        std::fprintf(stderr, "FAIL T9c: build 5-pic chat failed\n");
        return false;
    }
    std::string err;
    bool cancelled = false, bad_in = false;
    if (!nc_encode_needed_image_spans(spans5, /*cache_n=*/0, cache, encode_raw,
                                      []() { return false; }, err, cancelled, bad_in)) {
        std::fprintf(stderr, "FAIL T9c: request 1 encode failed: %s\n", err.c_str());
        return false;
    }
    if (encode_calls != 5 || cache.entry_count() != 2) {
        std::fprintf(stderr, "FAIL T9c: expected 5 encodes and 2 cached entries, got calls=%d entries=%zu\n",
                     encode_calls, cache.entry_count());
        return false;
    }

    // Record slot 0 as holding the 5-picture chat + its reply.
    NcSlotRouter router(2);
    router.mark_busy(0, 1000);
    router.mark_idle(0, (int)ids5.size(), ids5, 2000);
    router.set_checkpoints(0, {ids5});

    // Request 2: same 5 pictures + 6th picture!
    // Without lazy encoding, pics 0..4 would thrash the 2-pic LRU and cause 6 encodes.
    // With F1, router matches slot 0 (reusing all of ids5), and nc_encode_needed_image_spans encodes EXACTLY 1!
    std::vector<int> ids6;
    std::vector<NcImageSpan> spans6;
    if (!build_n_pic_chat(6, ids6, spans6)) {
        std::fprintf(stderr, "FAIL T9c: build 6-pic chat failed\n");
        return false;
    }
    const auto dec = router.select_slot(ids6.data(), (int)ids6.size(), 3000);
    if (dec.slot_id != 0 || dec.matched_prefix != (int)ids5.size()) {
        std::fprintf(stderr, "FAIL T9c: expected slot 0 reuse=%zu, got slot=%d pfx=%d\n",
                     ids5.size(), dec.slot_id, dec.matched_prefix);
        return false;
    }

    encode_calls = 0;
    if (!nc_encode_needed_image_spans(spans6, /*cache_n=*/dec.matched_prefix, cache, encode_raw,
                                      []() { return false; }, err, cancelled, bad_in)) {
        std::fprintf(stderr, "FAIL T9c: request 2 encode failed: %s\n", err.c_str());
        return false;
    }
    if (encode_calls != 1) {
        std::fprintf(stderr, "FAIL T9c: expected EXACTLY 1 encode for 6th picture, got %d\n", encode_calls);
        return false;
    }
    // Verify earlier spans stayed unencoded (not fetched) with raw_bytes released, and span 5 is encoded.
    for (int i = 0; i < 5; ++i) {
        if (spans6[(size_t)i].img != nullptr || !spans6[(size_t)i].raw_bytes.empty()) {
            std::fprintf(stderr, "FAIL T9c: reused span %d should not be fetched or retain raw_bytes\n", i);
            return false;
        }
    }
    if (!spans6[5].img || !spans6[5].raw_bytes.empty()) {
        std::fprintf(stderr, "FAIL T9c: new span 5 must be encoded and release raw_bytes\n");
        return false;
    }

    // 9d: Engine reuses LESS than router said (e.g. cache_n only covers pics 0..2):
    //     missing tail pics 3, 4, 5 must all be populated (cache hits for 4 & 5, 1 encode for evicted pic 3).
    std::vector<int> ids6b;
    std::vector<NcImageSpan> spans6b;
    if (!build_n_pic_chat(6, ids6b, spans6b)) return false;
    const int partial_cache_n = spans6b[2].start_pos + spans6b[2].len + 1;
    encode_calls = 0;
    if (!nc_encode_needed_image_spans(spans6b, partial_cache_n, cache, encode_raw,
                                      []() { return false; }, err, cancelled, bad_in)) {
        std::fprintf(stderr, "FAIL T9d: partial reuse encode failed: %s\n", err.c_str());
        return false;
    }
    // Cache held pics 4 and 5 after step 9c; pic 3 was evicted so pic 3 encodes (evicting 4), then pic 4 encodes,
    // pic 5 hits -> all three spans 3, 4, 5 MUST have valid `img` pointers!
    if (!spans6b[3].img || !spans6b[4].img || !spans6b[5].img || encode_calls < 1) {
        std::fprintf(stderr, "FAIL T9d: missing tail pictures were not encoded on shorter engine reuse\n");
        return false;
    }
    return true;
}

// Test 10 (F2): --pipeline 1 steady-loop drain counter using NcSeatQueue::can_admit_now.
//   - Waiter not due causes 0 drains over many ticks.
//   - Waiter that becomes due causes exactly 1 drain and is admitted.
//   - Cancelled waiter causes at most 1 drain (both atomic-cancel before due = 0, and due-then-cancelled = 1).
//   - Own slot becoming idle causes exactly 1 drain.
bool test_10_pipeline_steady_loop_drain_counts() {
    std::printf("[nc_seats_test] Test 10 (F2): --pipeline 1 steady-loop drain counts...\n");

    auto c1 = make_chat_prompt(3000, 1, 1, 32);
    auto c2 = make_chat_prompt(3000, 2, 1, 32);
    auto c3 = make_chat_prompt(3000, 3, 1, 32);
    auto c4 = make_chat_prompt(3000, 4, 1, 32);
    auto c1_next = make_chat_prompt(3000, 1, 2, 32);

    // Helper simulating one steady-state pipeline tick + admission pass on drain.
    auto run_tick = [&](NcSlotRouter& r, NcSeatQueue& q, int64_t t, int& drains,
                        NcSeatAdmission& last_adm, const std::function<void()>& on_drain_prune = nullptr) {
        last_adm = NcSeatAdmission{};
        if (r.idle_count() > 0 && q.can_admit_now(r, t)) {
            ++drains;
            if (on_drain_prune) on_drain_prune();
            last_adm = q.admit_next(r, t);
            if (last_adm.admitted) {
                r.mark_busy(last_adm.decision.slot_id, t);
            }
        }
    };

    // 10a: Waiter not due causes 0 drains over 500 ticks; becomes due at 30.0 s -> exactly 1 drain.
    {
        NcSlotRouter r(3);
        NcSeatQueue q;
        // Slots 0 & 1 are busy (decoding in --pipeline 1); slot 2 is idle holding c1 since t=10000.
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        r.mark_busy(2, 0); r.mark_idle(2, (int)c1.size(), c1, 10000);

        std::atomic<bool> cancel3{false};
        q.enqueue(100, c3.data(), (int)c3.size(), 12000, &cancel3);

        int drains = 0;
        NcSeatAdmission adm;
        // 500 ticks from t=12000 to t=39944 (slot 2 quiet < 30 s, wait < 120 s): MUST cause 0 drains!
        for (int k = 0; k < 500; ++k) {
            const int64_t t = 12000 + (int64_t)k * 55;
            run_tick(r, q, t, drains, adm);
        }
        if (drains != 0 || q.size() != 1) {
            std::fprintf(stderr, "FAIL T10a: non-due waiter caused %d drains (expected 0)\n", drains);
            return false;
        }
        // At t=40000 (slot 2 quiet == 30.0 s): MUST cause exactly 1 drain and admit req 100 on slot 2!
        run_tick(r, q, 40000, drains, adm);
        if (drains != 1 || !adm.admitted || adm.req_id != 100 || adm.decision.slot_id != 2) {
            std::fprintf(stderr, "FAIL T10a: due waiter expected 1 drain + admit on slot 2, got drains=%d adm=%d\n",
                         drains, (int)adm.admitted);
            return false;
        }
        // Subsequent ticks with empty queue cause 0 more drains.
        for (int k = 0; k < 100; ++k) {
            run_tick(r, q, 40050 + k * 50, drains, adm);
        }
        if (drains != 1) {
            std::fprintf(stderr, "FAIL T10a: empty queue caused extra drains (%d)\n", drains);
            return false;
        }
    }

    // 10b: Cancelled waiter causes at most 1 drain (subcase 1: atomic cancel before due -> 0 drains;
    //      subcase 2: cancelled right after becoming due before step 2 -> 1 drain, dropped, 0 further drains).
    {
        NcSlotRouter r(3);
        NcSeatQueue q;
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        r.mark_busy(2, 0); r.mark_idle(2, (int)c1.size(), c1, 10000);

        std::atomic<bool> cancel_early{false};
        q.enqueue(200, c3.data(), (int)c3.size(), 12000, &cancel_early);
        cancel_early.store(true, std::memory_order_release);

        int drains = 0;
        NcSeatAdmission adm;
        for (int k = 0; k < 200; ++k) {
            run_tick(r, q, 40000 + k * 500, drains, adm);
        }
        if (drains > 1) {
            std::fprintf(stderr, "FAIL T10b1: early-cancelled waiter caused %d drains (must be <= 1)\n", drains);
            return false;
        }

        // Subcase 2: waiter without atomic pointer cancelled in the drain pass -> exactly 1 drain, never repeats.
        q.clear();
        q.enqueue(201, c4.data(), (int)c4.size(), 12000, nullptr);
        drains = 0;
        bool client_gone = true;
        for (int k = 0; k < 200; ++k) {
            run_tick(r, q, 40000 + k * 500, drains, adm, [&]() {
                if (client_gone) q.cancel(201);
            });
        }
        if (drains != 1 || !q.empty()) {
            std::fprintf(stderr, "FAIL T10b2: cancelled waiter expected 1 drain and drop, got drains=%d rem=%zu\n",
                         drains, q.size());
            return false;
        }
    }

    // 10c: Live waiter behind a cancelled head is admitted on exactly 1 drain, and own-slot becoming idle
    //      admits on exactly 1 drain.
    {
        NcSlotRouter r(3);
        NcSeatQueue q;
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        r.mark_busy(2, 0); r.mark_idle(2, (int)c2.size(), c2, 10000);

        std::atomic<bool> cancel_head{true};
        std::atomic<bool> cancel_live{false};
        q.enqueue(300, c3.data(), (int)c3.size(), 11000, &cancel_head);
        q.enqueue(301, c4.data(), (int)c4.size(), 12000, &cancel_live);

        int drains = 0;
        NcSeatAdmission adm;
        run_tick(r, q, 40000, drains, adm);
        if (drains != 1 || !adm.admitted || adm.req_id != 301 || adm.decision.slot_id != 2) {
            std::fprintf(stderr, "FAIL T10c: live waiter behind cancelled head expected 1 drain + admit 301\n");
            return false;
        }

        // Own slot (slot 0) finishes -> c1_next waiting behind gets admitted on 1 drain even at quiet=0.
        std::atomic<bool> cancel_own{false};
        q.enqueue(302, c1_next.data(), (int)c1_next.size(), 41000, &cancel_own);
        // All slots busy -> 0 drains.
        run_tick(r, q, 42000, drains, adm);
        if (drains != 1) {
            std::fprintf(stderr, "FAIL T10c: must not drain while all slots busy\n");
            return false;
        }
        // Slot 0 finishes with c1 -> now idle -> own slot admits immediately on 1 drain!
        r.mark_idle(0, (int)c1.size(), c1, 42000);
        run_tick(r, q, 42000, drains, adm);
        if (drains != 2 || !adm.admitted || adm.req_id != 302 || adm.decision.slot_id != 0) {
            std::fprintf(stderr, "FAIL T10c: own slot finishing must admit req 302 on 1 drain\n");
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Test 11 (S1): Probed image size normalization matches stbi_load_from_memory.
// ---------------------------------------------------------------------------
bool test_11_probed_image_size_normalization() {
    const uint8_t bmp_hdr[2] = {'B', 'M'};
    const uint8_t png_hdr[4] = {0x89u, 'P', 'N', 'G'};
    std::string err;

    // Top-down Windows BMP reports negative height from stbi_info_from_memory -> normalized to +height.
    {
        int w = 1024, h = -1024;
        if (!nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: top-down BMP rejected: %s\n", err.c_str());
            return false;
        }
        if (w != 1024 || h != 1024) {
            std::fprintf(stderr, "FAIL T11: top-down BMP normalized to %dx%d, expected 1024x1024\n", w, h);
            return false;
        }
        const auto g_td = nc_vision_grid_for_size(w, h, 1540, 14, 2, true);
        const auto g_bu = nc_vision_grid_for_size(1024, 1024, 1540, 14, 2, true);
        if (g_td.n_tokens <= 0 || g_td.n_tokens != g_bu.n_tokens) {
            std::fprintf(stderr, "FAIL T11: top-down BMP grid token mismatch (%d vs %d)\n",
                         g_td.n_tokens, g_bu.n_tokens);
            return false;
        }
    }

    // Non-BMP negative height must be rejected.
    {
        int w = 1024, h = -1024;
        if (nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: non-BMP negative height was not rejected\n");
            return false;
        }
    }

    // Top-down BMP with INT32_MIN height must be rejected without UB.
    {
        int w = 64, h = (-2147483647 - 1);
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: BMP INT32_MIN height was not rejected\n");
            return false;
        }
    }

    // Zero or negative width must be rejected.
    {
        int w = 0, h = 64;
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: zero width was not rejected\n");
            return false;
        }
        w = -16; h = 64;
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: negative width was not rejected\n");
            return false;
        }
    }

    // Dimensions exceeding STBI_MAX_DIMENSIONS (kNcStbiMaxDim = 1 << 24) must be rejected; boundary passes.
    {
        int w = kNcStbiMaxDim + 1, h = 64;
        if (nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: oversized width > kNcStbiMaxDim was not rejected\n");
            return false;
        }
        w = 64; h = kNcStbiMaxDim + 1;
        if (nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: oversized height > kNcStbiMaxDim was not rejected\n");
            return false;
        }
        w = 64; h = -(kNcStbiMaxDim + 1);
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: oversized negative BMP height was not rejected\n");
            return false;
        }
        w = kNcStbiMaxDim; h = 64;
        if (!nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: exact kNcStbiMaxDim boundary rejected: %s\n", err.c_str());
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Test 12 (S2): Single-flight concurrent followers receive leader's bad_input classification.
// ---------------------------------------------------------------------------
bool test_12_single_flight_follower_bad_input() {
    auto run_case = [](bool leader_sets_bad_input, const char* label) -> bool {
        NcImageCache cache(4 * 1024 * 1024);
        const std::string raw = std::string("corrupt-payload-") + label;
        const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());

        std::atomic<int> encode_calls{0};
        std::atomic<bool> leader_entered{false};

        std::shared_ptr<const NcEncodedImage> r1, r2;
        std::string err1, err2;
        bool bad1 = !leader_sets_bad_input;
        bool bad2 = !leader_sets_bad_input;

        auto make_fn = [&](bool& bad_out) {
            return [&](std::vector<uint16_t>&, int&, std::string& e) -> bool {
                encode_calls.fetch_add(1, std::memory_order_relaxed);
                leader_entered.store(true, std::memory_order_release);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (cache.inflight_waiters() < 1 &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                bad_out = leader_sets_bad_input;
                e = leader_sets_bad_input ? "stbi_load_from_memory failed" : "vision CUDA error";
                return false;
            };
        };

        std::thread t1([&]() {
            r1 = cache.get_or_encode(h, make_fn(bad1), err1, &bad1);
        });
        while (!leader_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::thread t2([&]() {
            r2 = cache.get_or_encode(h, make_fn(bad2), err2, &bad2);
        });
        t1.join();
        t2.join();

        if (encode_calls.load() != 1) {
            std::fprintf(stderr, "FAIL T12 (%s): expected 1 encode call, got %d\n",
                         label, encode_calls.load());
            return false;
        }
        if (r1 != nullptr || r2 != nullptr) {
            std::fprintf(stderr, "FAIL T12 (%s): expected nullptr results on failure\n", label);
            return false;
        }
        if (bad1 != leader_sets_bad_input || bad2 != leader_sets_bad_input) {
            std::fprintf(stderr, "FAIL T12 (%s): bad_input mismatch leader=%d follower=%d expected=%d\n",
                         label, (int)bad1, (int)bad2, (int)leader_sets_bad_input);
            return false;
        }
        if (err1.empty() || err2 != err1) {
            std::fprintf(stderr, "FAIL T12 (%s): error propagation mismatch ('%s' vs '%s')\n",
                         label, err1.c_str(), err2.c_str());
            return false;
        }
        return true;
    };

    if (!run_case(true, "bad_input_400")) return false;
    if (!run_case(false, "encoder_err_500")) return false;

    // Also verify end-to-end through nc_encode_needed_image_spans with two concurrent requests.
    {
        NcImageCache cache(4 * 1024 * 1024);
        const std::vector<uint8_t> raw = {'B', 'A', 'D', 'I', 'M', 'G'};
        const NcImageHash h = nc_sha256(raw.data(), raw.size());

        std::vector<NcImageSpan> spans1(1), spans2(1);
        spans1[0].start_pos = 10; spans1[0].len = 16; spans1[0].hash = h; spans1[0].raw_bytes = raw;
        spans2[0].start_pos = 10; spans2[0].len = 16; spans2[0].hash = h; spans2[0].raw_bytes = raw;

        std::atomic<int> encode_calls{0};
        std::atomic<bool> leader_entered{false};
        bool ok1 = true, ok2 = true;
        bool canc1 = false, canc2 = false;
        bool bad1 = false, bad2 = false;
        std::string err1, err2;

        auto encode_raw = [&](const uint8_t*, size_t, std::vector<uint16_t>&, int&,
                              std::string& e, bool& out_bad) -> bool {
            encode_calls.fetch_add(1, std::memory_order_relaxed);
            leader_entered.store(true, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (cache.inflight_waiters() < 1 &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            out_bad = true;
            e = "corrupt image bytes";
            return false;
        };

        std::thread t1([&]() {
            ok1 = nc_encode_needed_image_spans(spans1, 0, cache, encode_raw,
                                               []() { return false; }, err1, canc1, bad1);
        });
        while (!leader_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::thread t2([&]() {
            ok2 = nc_encode_needed_image_spans(spans2, 0, cache, encode_raw,
                                               []() { return false; }, err2, canc2, bad2);
        });
        t1.join();
        t2.join();

        if (encode_calls.load() != 1 || ok1 || ok2 || canc1 || canc2 || !bad1 || !bad2) {
            std::fprintf(stderr,
                         "FAIL T12 (spans): calls=%d ok=(%d,%d) canc=(%d,%d) bad=(%d,%d)\n",
                         encode_calls.load(), (int)ok1, (int)ok2, (int)canc1, (int)canc2,
                         (int)bad1, (int)bad2);
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Test 13 (S3): NcSeatQueue caches own-slot token checks per router version and
//               re-checks immediately on router/queue change.
// ---------------------------------------------------------------------------
bool test_13_seat_queue_version_cached_own_slot() {
    auto chatA  = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/1, 100);
    auto chatA2 = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/2, 100);
    auto chatC  = make_chat_prompt(29000, /*chat_id=*/3, /*turns=*/1, 100);
    auto wait1  = make_chat_prompt(29000, /*chat_id=*/4, /*turns=*/1, 100);
    auto wait2  = make_chat_prompt(29000, /*chat_id=*/5, /*turns=*/1, 100);
    auto wait4  = make_chat_prompt(29000, /*chat_id=*/6, /*turns=*/1, 100);

    NcSlotRouter r(3);
    r.mark_busy(0, 0);  // chatA currently running on slot 0
    r.mark_busy(1, 0);  // another chat currently running on slot 1
    r.mark_busy(2, 0);
    r.mark_idle(2, (int)chatC.size(), chatC, 10000);

    NcSeatQueue q;
    q.enqueue(1, wait1.data(),  (int)wait1.size(),  10100);
    q.enqueue(2, chatA2.data(), (int)chatA2.size(), 10200);  // own slot is busy on slot 0
    q.enqueue(3, wait2.data(),  (int)wait2.size(),  10300);

    r.reset_debug_own_token_comparisons();

    // First tick populates per-entry own-slot cache for current router version.
    if (q.can_admit_now(r, 10500)) {
        std::fprintf(stderr, "FAIL T13: unexpected admission on initial protected tick\n");
        return false;
    }
    const uint64_t cmps0 = r.debug_own_token_comparisons();
    if (cmps0 == 0) {
        std::fprintf(stderr, "FAIL T13: expected >0 token comparisons on first scan\n");
        return false;
    }

    // 500 steady ticks with no router/queue change must do ZERO token comparisons.
    for (int k = 1; k <= 500; ++k) {
        if (q.can_admit_now(r, 10500 + k * 15)) {
            std::fprintf(stderr, "FAIL T13: unexpected admission on steady tick %d\n", k);
            return false;
        }
    }
    if (r.debug_own_token_comparisons() != cmps0) {
        std::fprintf(stderr, "FAIL T13: steady ticks repeated token comparisons (%llu -> %llu)\n",
                     (unsigned long long)cmps0,
                     (unsigned long long)r.debug_own_token_comparisons());
        return false;
    }

    // Enqueueing a 4th waiter scans only the new entry, then subsequent steady ticks do 0 comparisons.
    q.enqueue(4, wait4.data(), (int)wait4.size(), 18100);
    if (q.can_admit_now(r, 18200)) {
        std::fprintf(stderr, "FAIL T13: unexpected admission after enqueueing 4th waiter\n");
        return false;
    }
    const uint64_t cmps1 = r.debug_own_token_comparisons();
    if (cmps1 <= cmps0) {
        std::fprintf(stderr, "FAIL T13: newly enqueued waiter was not scanned\n");
        return false;
    }
    for (int k = 1; k <= 200; ++k) {
        if (q.can_admit_now(r, 18200 + k * 5)) {
            std::fprintf(stderr, "FAIL T13: unexpected admission on post-enqueue steady tick %d\n", k);
            return false;
        }
    }
    if (r.debug_own_token_comparisons() != cmps1) {
        std::fprintf(stderr, "FAIL T13: post-enqueue steady ticks repeated comparisons (%llu -> %llu)\n",
                     (unsigned long long)cmps1,
                     (unsigned long long)r.debug_own_token_comparisons());
        return false;
    }

    // Slot 0 finishes chatA -> router version bumps -> VERY NEXT tick finds chatA2's own slot!
    r.mark_idle(0, (int)chatA.size(), chatA, 19500);
    if (!q.can_admit_now(r, 19500)) {
        std::fprintf(stderr, "FAIL T13: can_admit_now missed own slot becoming idle on next tick\n");
        return false;
    }
    const uint64_t cmps2 = r.debug_own_token_comparisons();
    if (cmps2 <= cmps1) {
        std::fprintf(stderr, "FAIL T13: router state change did not trigger own-slot re-check\n");
        return false;
    }

    const NcSeatAdmission adm = q.admit_next(r, 19500);
    if (!adm.admitted || adm.req_id != 2 || adm.decision.slot_id != 0) {
        std::fprintf(stderr, "FAIL T13: admit_next disagreed with can_admit_now (admitted=%d req=%llu slot=%d)\n",
                     (int)adm.admitted, (unsigned long long)adm.req_id, adm.decision.slot_id);
        return false;
    }
    // admit_next on the same router version reuses the cached Pass 1 result without re-scanning.
    if (r.debug_own_token_comparisons() != cmps2) {
        std::fprintf(stderr, "FAIL T13: admit_next unnecessarily re-scanned after can_admit_now (%llu -> %llu)\n",
                     (unsigned long long)cmps2,
                     (unsigned long long)r.debug_own_token_comparisons());
        return false;
    }

    return true;
}

int btok(unsigned char b) { return 1000 + (int)b; }

bool test_26_think_limit_off() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    NcThinkLimit lim(0, 5, &tok, &n_ids, &e_ids);
    std::vector<int> seq = {TekkenTokenizer::ID_THINK};
    for (int i = 0; i < 20; ++i) seq.push_back(btok(i % 2 ? '\n' : 'a'));
    seq.push_back(TekkenTokenizer::ID_THINK_END);
    seq.push_back(btok('Z'));
    for (int id : seq) {
        if (lim.next(id) != id) {
            std::fprintf(stderr, "FAIL T26: budget=0 modified token %d\n", id);
            return false;
        }
    }
    if (lim.triggered()) {
        std::fprintf(stderr, "FAIL T26: budget=0 should not trigger\n");
        return false;
    }
    return true;
}

int add_piece_tok(TekkenTokenizer& tok, const std::string& piece) {
    const int id = tok.vocab_size++;
    tok.id_to_bytes.push_back(piece);
    tok.is_control.push_back(false);
    return id;
}

bool feed_bytes(NcThinkLimit& lim, const std::string& s) {
    for (unsigned char c : s) {
        if (lim.next(btok(c)) != btok(c)) return false;
    }
    return true;
}

bool expect_seq(NcThinkLimit& lim, const std::vector<int>& seq, int dummy_in) {
    for (int exp : seq) {
        if (lim.next(dummy_in) != exp) return false;
    }
    return true;
}

bool test_27_think_limit_self_stop_before_and_after_nudge() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUD");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");

    {
        NcThinkLimit lim(20, 5, &tok, &n_ids, &e_ids);
        std::vector<int> in = {TekkenTokenizer::ID_THINK, btok('a'), btok('\n'), TekkenTokenizer::ID_THINK_END};
        for (int i = 0; i < 20; ++i) in.push_back(btok('\n'));
        in.push_back(btok('A'));
        for (int id : in) {
            if (lim.next(id) != id) {
                std::fprintf(stderr, "FAIL T27a: self-stop before nudge altered token\n");
                return false;
            }
        }
        if (lim.triggered()) {
            std::fprintf(stderr, "FAIL T27a: should not trigger\n");
            return false;
        }
    }

    {
        NcThinkLimit lim(20, 5, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        for (int i = 0; i < 14; ++i) {
            if (lim.next(btok('a')) != btok('a')) return false;
        }
        if (lim.next(btok('\n')) != btok('\n')) return false;
        if (!expect_seq(lim, n_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T27b: nudge after_nl mismatch\n");
            return false;
        }
        if (lim.next(btok('k')) != btok('k')) {
            std::fprintf(stderr, "FAIL T27b: expected free token after nudge\n");
            return false;
        }
        if (lim.next(TekkenTokenizer::ID_THINK_END) != TekkenTokenizer::ID_THINK_END) {
            std::fprintf(stderr, "FAIL T27b: self [/THINK] after nudge should win\n");
            return false;
        }
        if (lim.next(btok('\n')) != btok('\n')) return false;
        if (lim.next(btok('Z')) != btok('Z')) return false;
        if (lim.nudge_at != 15 || lim.closed_at != 0 || lim.last_thinking_tokens() != 16) {
            std::fprintf(stderr, "FAIL T27b: expected nudge=15 closed=0 thinking=16, got %d %d %d\n",
                         lim.nudge_at, lim.closed_at, lim.last_thinking_tokens());
            return false;
        }
    }

    {
        NcThinkLimit lim(2, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (lim.next(btok('a')) != btok('a')) return false;
        if (lim.next(btok('\n')) != btok('\n')) return false;
        if (lim.next(TekkenTokenizer::ID_EOS) != TekkenTokenizer::ID_EOS) {
            std::fprintf(stderr, "FAIL T27c: EOS should win when nothing is being forced\n");
            return false;
        }
        if (lim.closed_at != 0) {
            std::fprintf(stderr, "FAIL T27c: closed_at should be 0 on EOS\n");
            return false;
        }
    }
    return true;
}

bool test_28_think_limit_end_forced() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUDGE");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");
    NcThinkLimit lim(10, 4, &tok, &n_ids, &e_ids);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    for (int i = 0; i < 5; ++i) {
        if (lim.next(btok('a')) != btok('a')) return false;
    }
    if (lim.next(btok('\n')) != btok('\n')) return false;
    if (!expect_seq(lim, n_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T28: nudge mismatch\n");
        return false;
    }
    if (!feed_bytes(lim, "b\nb\n")) {
        std::fprintf(stderr, "FAIL T28: expected 4 free tokens (including safe point) after nudge before budget 10\n");
        return false;
    }
    if (!expect_seq(lim, e_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T28: end mismatch\n");
        return false;
    }
    if (lim.next(btok('A')) != btok('A')) {
        std::fprintf(stderr, "FAIL T28: answer token altered\n");
        return false;
    }
    if (lim.nudge_at != 6 || lim.closed_at != 10 || lim.last_thinking_tokens() != 10) {
        std::fprintf(stderr, "FAIL T28: expected nudge=6 closed=10 thinking=10, got %d %d %d\n",
                     lim.nudge_at, lim.closed_at, lim.last_thinking_tokens());
        return false;
    }
    return true;
}

bool test_29_think_limit_second_block_fresh_count() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{2, "R"}});
    NcThinkLimit lim(12, 2, &tok, &n_ids, &e_ids, &stages, 1);

    auto run_block = [&]() -> bool {
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, stages[0].text.after_nl, btok('q'))) return false;
        if (!feed_bytes(lim, "aaaa\n")) return false;
        if (!expect_seq(lim, n_ids.after_nl, btok('q'))) return false;
        if (!feed_bytes(lim, "b\n")) return false;
        if (!expect_seq(lim, e_ids.after_nl, btok('q'))) return false;
        return true;
    };

    if (!run_block()) {
        std::fprintf(stderr, "FAIL T29: first block failed\n");
        return false;
    }
    if (lim.next(btok('X')) != btok('X') || lim.next(btok('Y')) != btok('Y')) {
        std::fprintf(stderr, "FAIL T29: tokens between blocks altered\n");
        return false;
    }
    if (!run_block()) {
        std::fprintf(stderr, "FAIL T29: second block did not start fresh\n");
        return false;
    }
    if (lim.revisit_at.size() != 2 || lim.revisit_at[0] != 5 || lim.revisit_at[1] != 5) {
        std::fprintf(stderr, "FAIL T29: expected revisit_at={5,5}, got size=%zu\n", lim.revisit_at.size());
        return false;
    }
    return true;
}

bool test_30_think_limit_wait_safe_and_cap_200() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    {
        NcThinkLimit lim(3, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaa")) return false;
        if (lim.next(btok('b')) != btok('b')) {
            std::fprintf(stderr, "FAIL T30a: cut into line before newline\n");
            return false;
        }
        if (lim.next(btok('\n')) != btok('\n')) {
            std::fprintf(stderr, "FAIL T30a: newline token itself should pass\n");
            return false;
        }
        if (!expect_seq(lim, e_ids.after_nl, btok('c'))) {
            std::fprintf(stderr, "FAIL T30a: should force after_nl after newline\n");
            return false;
        }
        if (lim.closed_at != 5) {
            std::fprintf(stderr, "FAIL T30a: expected closed_at=5, got %d\n", lim.closed_at);
            return false;
        }
    }

    {
        NcThinkLimit lim(3, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaa")) return false;
        for (int i = 0; i < 200; ++i) {
            if (lim.next(btok('x')) != btok('x')) {
                std::fprintf(stderr, "FAIL T30b: forced too early at wait %d\n", i);
                return false;
            }
        }
        if (!expect_seq(lim, e_ids.after_inline, btok('x'))) {
            std::fprintf(stderr, "FAIL T30b: did not force after_inline after 200 wait tokens\n");
            return false;
        }
        if (lim.closed_at != 203) {
            std::fprintf(stderr, "FAIL T30b: expected closed_at=203, got %d\n", lim.closed_at);
            return false;
        }
    }
    return true;
}

bool test_31_think_limit_wait_utf8_after_200() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    {
        NcThinkLimit lim(2, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "ab")) return false;
        for (int i = 0; i < 199; ++i) {
            if (lim.next(btok('x')) != btok('x')) return false;
        }
        if (lim.next(btok(0xF0)) != btok(0xF0)) return false;
        if (lim.next(btok(0x9F)) != btok(0x9F)) {
            std::fprintf(stderr, "FAIL T31a: cut mid-UTF8 byte 2\n");
            return false;
        }
        if (lim.next(btok(0x98)) != btok(0x98)) {
            std::fprintf(stderr, "FAIL T31a: cut mid-UTF8 byte 3\n");
            return false;
        }
        if (lim.next(btok(0x80)) != btok(0x80)) {
            std::fprintf(stderr, "FAIL T31a: cut mid-UTF8 byte 4\n");
            return false;
        }
        if (!expect_seq(lim, e_ids.after_inline, btok('z'))) {
            std::fprintf(stderr, "FAIL T31a: should force after_inline once UTF-8 completes\n");
            return false;
        }
        if (lim.closed_at != 205) {
            std::fprintf(stderr, "FAIL T31a: expected closed_at=205, got %d\n", lim.closed_at);
            return false;
        }
    }

    {
        NcThinkLimit lim(2, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "ab")) return false;
        for (int i = 0; i < 199; ++i) {
            if (lim.next(btok('x')) != btok('x')) return false;
        }
        if (lim.next(btok(0xF0)) != btok(0xF0)) return false;
        for (int i = 0; i < 4; ++i) {
            if (lim.next(btok(0xF0)) != btok(0xF0)) {
                std::fprintf(stderr, "FAIL T31b: forced before 4 UTF-8 wait tokens (%d)\n", i);
                return false;
            }
        }
        if (!expect_seq(lim, e_ids.after_inline, btok(0x80))) {
            std::fprintf(stderr, "FAIL T31b: did not force after 4 UTF-8 wait tokens\n");
            return false;
        }
        if (lim.closed_at != 206) {
            std::fprintf(stderr, "FAIL T31b: expected closed_at=206, got %d\n", lim.closed_at);
            return false;
        }
    }
    return true;
}

bool test_32_think_limit_think_end_during_forced_nudge() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUD");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    NcThinkLimit lim(10, 4, &tok, &n_ids, &e_ids);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim, "aaaaa\n")) return false;
    if (lim.next(btok('x')) != n_ids.after_nl[0]) return false;
    if (lim.next(TekkenTokenizer::ID_THINK_END) != n_ids.after_nl[1]) {
        std::fprintf(stderr, "FAIL T32: [/THINK] should be dropped while nudge is forced\n");
        return false;
    }
    if (lim.next(TekkenTokenizer::ID_EOS) != n_ids.after_nl[2]) {
        std::fprintf(stderr, "FAIL T32: EOS should be dropped while nudge is forced\n");
        return false;
    }
    if (lim.next(TekkenTokenizer::ID_THINK_END) != TekkenTokenizer::ID_THINK_END) {
        std::fprintf(stderr, "FAIL T32: [/THINK] after nudge finished should win\n");
        return false;
    }
    return true;
}

bool test_33_think_limit_budget_1() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    NcThinkLimit lim(1, 400, &tok, &n_ids, &e_ids);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (lim.next(btok('\n')) != btok('\n')) {
        std::fprintf(stderr, "FAIL T33: first token should pass with budget=1\n");
        return false;
    }
    if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T33: expected forced end after_nl\n");
        return false;
    }
    if (lim.nudge_at != 0 || lim.closed_at != 1) {
        std::fprintf(stderr, "FAIL T33: expected nudge=0 closed=1, got %d %d\n", lim.nudge_at, lim.closed_at);
        return false;
    }
    return true;
}

bool test_34_think_limit_nudge_ge_budget() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    for (int nudge_val : {5, 400}) {
        NcThinkLimit lim(5, nudge_val, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        for (int i = 0; i < 5; ++i) {
            if (lim.next(btok('\n')) != btok('\n')) {
                std::fprintf(stderr, "FAIL T34: unexpected force before budget (nudge=%d)\n", nudge_val);
                return false;
            }
        }
        if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T34: expected end (not nudge) when nudge=%d >= budget=5\n", nudge_val);
            return false;
        }
        if (lim.nudge_at != 0 || lim.closed_at != 5) {
            std::fprintf(stderr, "FAIL T34: expected nudge=0 closed=5, got %d %d\n", lim.nudge_at, lim.closed_at);
            return false;
        }
    }
    return true;
}

bool test_35_think_limit_formatting_and_variants() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "Wrap up.   \t \n\n");
    if (tok.decode(n_ids.after_nl, false) != "Wrap up." ||
        tok.decode(n_ids.after_inline, false) != "\n\nWrap up.") {
        std::fprintf(stderr, "FAIL T35: nudge variants wrong: '%s' / '%s'\n",
                     tok.decode(n_ids.after_nl, false).c_str(),
                     tok.decode(n_ids.after_inline, false).c_str());
        return false;
    }
    auto e_ids = NcThinkLimit::encode_end(tok, "Done now.   \n");
    if (e_ids.after_nl.empty() || e_ids.after_nl.back() != TekkenTokenizer::ID_THINK_END ||
        e_ids.after_inline.empty() || e_ids.after_inline.back() != TekkenTokenizer::ID_THINK_END) {
        std::fprintf(stderr, "FAIL T35: end must finish with [/THINK]\n");
        return false;
    }
    std::vector<int> e_nl_txt(e_ids.after_nl.begin(), e_ids.after_nl.end() - 1);
    std::vector<int> e_in_txt(e_ids.after_inline.begin(), e_ids.after_inline.end() - 1);
    if (tok.decode(e_nl_txt, false) != "Done now." ||
        tok.decode(e_in_txt, false) != "\n\nDone now.") {
        std::fprintf(stderr, "FAIL T35: end variants wrong: '%s' / '%s'\n",
                     tok.decode(e_nl_txt, false).c_str(),
                     tok.decode(e_in_txt, false).c_str());
        return false;
    }
    if (!NcThinkLimit::encode_nudge(tok, "   \n").empty()) {
        std::fprintf(stderr, "FAIL T35: whitespace-only nudge should be empty\n");
        return false;
    }
    auto e_blank = NcThinkLimit::encode_end(tok, "   \n");
    if (e_blank.after_nl.size() != 1 || e_blank.after_nl[0] != TekkenTokenizer::ID_THINK_END ||
        e_blank.after_inline.size() != 1 || e_blank.after_inline[0] != TekkenTokenizer::ID_THINK_END) {
        std::fprintf(stderr, "FAIL T35: whitespace-only end should be just [/THINK]\n");
        return false;
    }
    return true;
}

bool test_36_think_limit_safe_points() {
    TekkenTokenizer tok = make_byte_tokenizer();
    const int t_space_Next = add_piece_tok(tok, " Next");
    const int t_nl_Next = add_piece_tok(tok, "\nNext");
    const int t_ws_nl = add_piece_tok(tok, "  \n ");
    const int t_space_this = add_piece_tok(tok, " this");
    const int t_py = add_piece_tok(tok, "py");
    const int t_space_next = add_piece_tok(tok, " next");
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");

    auto check_trigger = [&](const std::string& prefix, int next_tok, bool expect_fire, bool expect_nl_variant, const char* label) -> bool {
        NcThinkLimit lim((int)prefix.size(), 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, prefix)) {
            std::fprintf(stderr, "FAIL T36 (%s): unexpected fire during prefix\n", label);
            return false;
        }
        const int got = lim.next(next_tok);
        if (!expect_fire) {
            if (got != next_tok) {
                std::fprintf(stderr, "FAIL T36 (%s): should NOT count as safe point\n", label);
                return false;
            }
            return true;
        }
        const auto& exp_seq = expect_nl_variant ? e_ids.after_nl : e_ids.after_inline;
        if (got != exp_seq[0]) {
            std::fprintf(stderr, "FAIL T36 (%s): expected safe point fire (first tok %d, got %d)\n", label, exp_seq[0], got);
            return false;
        }
        for (size_t i = 1; i < exp_seq.size(); ++i) {
            if (lim.next(btok('q')) != exp_seq[i]) {
                std::fprintf(stderr, "FAIL T36 (%s): variant mismatch at %zu\n", label, i);
                return false;
            }
        }
        return true;
    };

    if (!check_trigger("abc\n", btok('x'), true, true, "line end")) return false;
    if (!check_trigger("abc\n   \t", btok('x'), true, true, "line end with trailing spaces")) return false;
    if (!check_trigger("Done.", t_space_Next, true, false, "period + space Upper")) return false;
    if (!check_trigger("Done!", t_nl_Next, true, false, "bang + nl Upper")) return false;
    if (!check_trigger("Done?", t_ws_nl, true, false, "question + ws-with-nl")) return false;
    if (!check_trigger("He said \"Done.\"", t_space_Next, true, false, "period + closing quote")) return false;
    if (!check_trigger("(Done!)", t_space_Next, true, false, "bang + closing paren")) return false;
    if (!check_trigger("[Done?]", t_space_Next, true, false, "question + closing bracket")) return false;

    if (!check_trigger("version 1.", t_space_Next, false, false, "version 1. + space Upper")) return false;
    if (!check_trigger("version 1.", t_ws_nl, false, false, "version 1. + ws-with-nl")) return false;
    if (!check_trigger("e.g.", t_space_this, false, false, "e.g. this")) return false;
    if (!check_trigger("e.g.", t_space_Next, false, false, "e.g. Next")) return false;
    if (!check_trigger("Wait..", t_space_Next, false, false, "two periods + space Upper")) return false;
    if (!check_trigger("Done. ", btok('N'), true, false, "space as its own token + Upper")) return false;
    if (!check_trigger("x.", t_py, false, false, "x.py")) return false;
    if (!check_trigger("Done.", t_space_next, false, false, "period + lowercase")) return false;
    return true;
}

bool test_37_think_limit_reminder_not_counted() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "This is a twenty-byte reminder");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{2, "Long take-back reminder text!!"}});
    NcThinkLimit lim(12, 4, &tok, &n_ids, &e_ids, &stages, 1);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim, "wait\n")) return false;
    if (!expect_seq(lim, stages[0].text.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T37: stage did not fire\n");
        return false;
    }
    if (!feed_bytes(lim, "aa\n")) return false;
    if (!expect_seq(lim, n_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T37: budget reminder did not fire at 8\n");
        return false;
    }
    if (!feed_bytes(lim, "bbb\n")) return false;
    if (!expect_seq(lim, e_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T37: end did not fire at 12\n");
        return false;
    }
    if (lim.revisit_at.size() != 1 || lim.revisit_at[0] != 5 ||
        lim.nudge_at != 8 || lim.closed_at != 12 || lim.last_thinking_tokens() != 12) {
        std::fprintf(stderr, "FAIL T37: wrong counts (nudge=%d closed=%d thinking=%d)\n",
                     lim.nudge_at, lim.closed_at, lim.last_thinking_tokens());
        return false;
    }
    return true;
}

bool test_38_think_limit_end_wins_over_reminders() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUDGE");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{2, "REV"}});

    {
        NcThinkLimit lim(10, 4, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaaaaaaaa\n")) {
            std::fprintf(stderr, "FAIL T38a: nudge should not force without safe point\n");
            return false;
        }
        if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T38a: end should win at budget 10\n");
            return false;
        }
        if (lim.nudge_at != 0 || lim.closed_at != 10) {
            std::fprintf(stderr, "FAIL T38a: expected nudge=0 closed=10, got %d %d\n", lim.nudge_at, lim.closed_at);
            return false;
        }
    }

    {
        NcThinkLimit lim(10, 5, &tok, &n_ids, &e_ids, &stages, 1);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, n_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T38b: budget reminder should win over take-back reminder\n");
            return false;
        }
        if (lim.nudge_at != 5 || !lim.revisit_at.empty()) {
            std::fprintf(stderr, "FAIL T38b: expected nudge=5 and no revisit yet\n");
            return false;
        }
    }

    {
        NcThinkLimit lim(5, 0, &tok, &n_ids, &e_ids, &stages, 1);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T38c: end should win over take-back reminder\n");
            return false;
        }
        if (lim.closed_at != 5 || !lim.revisit_at.empty()) {
            std::fprintf(stderr, "FAIL T38c: expected closed=5 and no revisit\n");
            return false;
        }
    }
    return true;
}

bool test_39_think_limit_revisit_stages() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    {
        auto stages = NcThinkLimit::encode_revisit_stages(tok, {{15, "wait! Stop now"}, {35, "Final check"}});
        NcThinkLimit lim(200, 0, &tok, &n_ids, &e_ids, &stages, 2);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;

        if (!feed_bytes(lim, "wait. wait. \n")) {
            std::fprintf(stderr, "FAIL T39a: fired before N=15\n");
            return false;
        }
        if (!lim.revisit_at.empty()) return false;

        if (!feed_bytes(lim, "aa.\nwait\n")) {
            std::fprintf(stderr, "FAIL T39a: fired after only 1 hit (K=2)\n");
            return false;
        }
        if (!feed_bytes(lim, "actually\n")) {
            std::fprintf(stderr, "FAIL T39a: altered token before safe point\n");
            return false;
        }
        if (!expect_seq(lim, stages[0].text.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T39a: stage 0 did not fire\n");
            return false;
        }
        if (!feed_bytes(lim, "\nperhaps\n")) {
            std::fprintf(stderr, "FAIL T39a: stage 1 fired after 1 hit (count not restarted or forced text scanned)\n");
            return false;
        }
        if (!feed_bytes(lim, "maybe\n")) {
            std::fprintf(stderr, "FAIL T39a: altered token before stage 1 safe point\n");
            return false;
        }
        if (!expect_seq(lim, stages[1].text.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T39a: stage 1 did not fire\n");
            return false;
        }
        if (!feed_bytes(lim, "\nwait.\nactually.\nhmm.\n")) {
            std::fprintf(stderr, "FAIL T39a: fired after all stages exhausted\n");
            return false;
        }
        if (lim.revisit_at.size() != 2 || lim.revisit_at[0] != 31 || lim.revisit_at[1] != 46) {
            std::fprintf(stderr, "FAIL T39a: expected revisit_at={31,46}, got size=%zu\n", lim.revisit_at.size());
            return false;
        }
    }

    {
        auto stages = NcThinkLimit::encode_revisit_stages(tok, {{5, "S1"}, {10, "S2"}});
        NcThinkLimit lim(100, 0, &tok, &n_ids, &e_ids, &stages, 1);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaaaaaaaaa\n")) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, stages[1].text.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T39b: expected latest due stage S2 to fire\n");
            return false;
        }
        if (!feed_bytes(lim, "\nwait\nactually\n")) {
            std::fprintf(stderr, "FAIL T39b: should not fire again after latest stage\n");
            return false;
        }
        if (lim.revisit_at.size() != 1 || lim.revisit_at[0] != 16) {
            std::fprintf(stderr, "FAIL T39b: expected revisit_at={16}\n");
            return false;
        }
    }
    return true;
}

bool test_40_think_limit_revisit_sentence_start_and_split() {
    TekkenTokenizer tok = make_byte_tokenizer();
    const int t_bu = add_piece_tok(tok, "bu");
    const int t_t_wait_nl = add_piece_tok(tok, "t wait\n");
    const int t_ill_recall = add_piece_tok(tok, "I\xE2\x80\x99ll recall\n");
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{1, "S1"}, {2, "S2"}});

    NcThinkLimit lim(200, 0, &tok, &n_ids, &e_ids, &stages, 1);
    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;

    if (!feed_bytes(lim, "I will wait and actually check.\n")) {
        std::fprintf(stderr, "FAIL T40: mid-sentence phrases should not count\n");
        return false;
    }
    if (!lim.revisit_at.empty()) return false;

    if (lim.next(t_bu) != t_bu || lim.next(t_t_wait_nl) != t_t_wait_nl) {
        std::fprintf(stderr, "FAIL T40: split phrase tokens altered\n");
        return false;
    }
    if (!expect_seq(lim, stages[1].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T40: split phrase did not trigger stage\n");
        return false;
    }

    NcThinkLimit lim2(200, 0, &tok, &n_ids, &e_ids, &stages, 1);
    if (lim2.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (lim2.next(t_ill_recall) != t_ill_recall) return false;
    if (!expect_seq(lim2, stages[0].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T40: U+2019 \"i'll recall\" did not trigger\n");
        return false;
    }

    auto custom = NcThinkLimit::parse_revisit_phrases("Pivot Now|Change Track");
    NcThinkLimit lim3(200, 0, &tok, &n_ids, &e_ids, &stages, 1, &custom);
    if (lim3.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim3, "wait.\nactually.\n")) {
        std::fprintf(stderr, "FAIL T40: built-in phrase triggered when custom phrases set\n");
        return false;
    }
    if (!feed_bytes(lim3, "pivot now\n")) return false;
    if (!expect_seq(lim3, stages[1].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T40: custom phrase did not trigger\n");
        return false;
    }
    return true;
}

bool test_41_think_limit_revisit_without_budget() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{5, "Stay focused"}});

    NcThinkLimit lim(0, 400, &tok, &n_ids, &e_ids, &stages, 1);
    if (!lim.enabled()) {
        std::fprintf(stderr, "FAIL T41: stages without budget must enable limiter\n");
        return false;
    }
    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim, "aaaa\n")) return false;
    if (!feed_bytes(lim, "if so\n")) return false;
    if (!expect_seq(lim, stages[0].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T41: stage did not fire without budget\n");
        return false;
    }
    for (int i = 0; i < 300; ++i) {
        const int t = btok(i % 10 == 9 ? '\n' : 'z');
        if (lim.next(t) != t) {
            std::fprintf(stderr, "FAIL T41: unexpected force at %d without budget\n", i);
            return false;
        }
    }
    if (lim.next(TekkenTokenizer::ID_THINK_END) != TekkenTokenizer::ID_THINK_END) return false;
    if (!lim.triggered() || lim.nudge_at != 0 || lim.closed_at != 0 ||
        lim.revisit_at.size() != 1 || lim.revisit_at[0] != 11 ||
        lim.last_thinking_tokens() != 311 || lim.format_revisit_at() != "11") {
        std::fprintf(stderr, "FAIL T41: unexpected stats (nudge=%d closed=%d thinking=%d rev=%s)\n",
                     lim.nudge_at, lim.closed_at, lim.last_thinking_tokens(), lim.format_revisit_at().c_str());
        return false;
    }
    return true;
}

struct SeatsTempDirGuard {
    std::string path;
    ~SeatsTempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

std::string make_seats_temp_dir(const char* tag) {
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    static std::atomic<int> seq{0};
    const int id = ++seq;
    const auto p = std::filesystem::temp_directory_path() /
                   (std::string("nc_seats_store_") + tag + "_" + std::to_string(pid) + "_" + std::to_string(id));
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p.string();
}

std::vector<int> make_seq_tokens(int n, int seed) {
    std::vector<int> t((size_t)n);
    for (int i = 0; i < n; ++i) t[(size_t)i] = 100 + ((i * 17 + seed * 31) % 30000);
    return t;
}

std::shared_ptr<NcKvSegmentData> make_fake_segment(bool is_mtp, int row_begin, int row_end, uint8_t tag) {
    auto seg = std::make_shared<NcKvSegmentData>();
    seg->is_mtp = is_mtp;
    seg->row_begin = row_begin;
    seg->row_end = row_end;
    const size_t nrows = (size_t)(row_end - row_begin);
    NcDsaLayerSegment lay;
    lay.k_codes.assign(nrows * 16, tag);
    lay.v_codes.assign(nrows * 16, (uint8_t)(tag ^ 0x5Au));
    lay.idx_k.assign(nrows * 8, (uint8_t)(tag + 1u));
    seg->layers.push_back(std::move(lay));
    return seg;
}

std::shared_ptr<NcKvTailData> make_fake_tail(int tail_begin, int pos, uint8_t tag) {
    auto tail = std::make_shared<NcKvTailData>();
    tail->trunk_tail_begin = tail_begin;
    tail->trunk_pos = pos;
    tail->mtp_tail_begin = 0;
    tail->mtp_pos = 0;
    tail->has_mtp = false;
    NcDsaLayerTail lay;
    const size_t rem = (size_t)std::max(0, pos - tail_begin);
    lay.k_rows.assign(rem * 16, tag);
    lay.v_rows.assign(rem * 16, (uint8_t)(tag ^ 0x33u));
    lay.idx_k.assign(rem * 8, (uint8_t)(tag + 2u));
    lay.meta = {pos / 128, -1, -1, -1};
    tail->dsa_layers.push_back(std::move(lay));
    return tail;
}

NcExportedCheckpoint make_fake_ckpt(int pos, uint64_t seq, const std::vector<int>& tokens, uint8_t tag) {
    NcExportedCheckpoint ck;
    ck.part_id = 0;
    ck.pos = pos;
    ck.mtp_pos = 0;
    ck.created_seq = seq;
    auto d = std::make_shared<NcCheckpointData>();
    d->pos = pos;
    d->mtp_pos = 0;
    d->tokens.assign(tokens.begin(), tokens.begin() + std::min<size_t>((size_t)pos, tokens.size()));
    NcGdpLayerSnap g;
    g.q_conv.assign(64, tag);
    g.k_conv.assign(64, (uint8_t)(tag + 1u));
    g.v_conv.assign(64, (uint8_t)(tag + 2u));
    g.ssm.assign(256, (uint8_t)(tag + 3u));
    d->gdp.push_back(std::move(g));
    d->saved_last_h.assign(32, (uint16_t)(0x3C00u + tag));
    ck.data = std::move(d);
    return ck;
}

// Test 14: Checkpoint dropping rule and 128-row rounding.
bool test_14_checkpoint_drop_rule() {
    std::printf("[nc_seats_test] Test 14: Checkpoint dropping rule...\n");
    if (nc_round_up_128(1) != 128 || nc_round_up_128(128) != 128 ||
        nc_round_up_128(129) != 256 || nc_round_up_128(28672) != 28672) {
        std::fprintf(stderr, "FAIL T14: nc_round_up_128 mismatch\n");
        return false;
    }

    // Positions: [1000, 1500, 28672, 32000, 36000, 40000]
    // Seqs:      [1,    2,    3,     4,     5,     6]
    // Protected: first checkpoint_every multiple (28672, idx 2) and two newest (seqs 5 and 6 -> idx 4, 5).
    // Candidates: idx 0 (hole 1500 - 0 = 1500), idx 1 (hole 28672 - 1000 = 27672), idx 3 (hole 36000 - 28672 = 7328).
    // Smallest hole is idx 0.
    const std::vector<int> pos1 = {1000, 1500, 28672, 32000, 36000, 40000};
    const std::vector<uint64_t> seq1 = {1, 2, 3, 4, 5, 6};
    const int drop1 = nc_select_checkpoint_to_drop(pos1, seq1, 28672);
    if (drop1 != 0) {
        std::fprintf(stderr, "FAIL T14: expected drop idx 0 (hole=1500), got %d\n", drop1);
        return false;
    }

    // Now make idx 3 have the smallest hole (30000 - 28672 = 1328 vs idx 0 hole 10000 - 0 = 10000).
    // idx 2 (28672) is protected as first multiple; idx 4 and idx 5 are protected as two newest.
    const std::vector<int> pos2 = {5000, 10000, 28672, 29000, 30000, 40000};
    const std::vector<uint64_t> seq2 = {1, 2, 3, 4, 5, 6};
    const int drop2 = nc_select_checkpoint_to_drop(pos2, seq2, 28672);
    if (drop2 != 3) {
        std::fprintf(stderr, "FAIL T14: expected drop idx 3 (hole=1328), got %d\n", drop2);
        return false;
    }

    // Verify first multiple is never dropped even if it has the smallest hole.
    const std::vector<int> pos3 = {28000, 28672, 29000, 40000, 50000};
    const std::vector<uint64_t> seq3 = {1, 2, 3, 4, 5};
    const int drop3 = nc_select_checkpoint_to_drop(pos3, seq3, 28672);
    if (drop3 == 1 || drop3 == 3 || drop3 == 4) {
        std::fprintf(stderr, "FAIL T14: dropped protected checkpoint idx %d\n", drop3);
        return false;
    }
    return true;
}

// Test 15: Only new rows written, shared system prompt stored once, branch after edit, 4096-token SSD rule.
bool test_15_chat_store_incremental_sharing_and_branch() {
    std::printf("[nc_seats_test] Test 15: Incremental segments, shared prefix, branch, 4096-token SSD rule...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t15")};

    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_15";
    cfg.ram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.ssd_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 4096;
    cfg.min_seg_rows = 4096;
    cfg.quiet = true;

    NcChatStore store;
    std::string err;
    if (!store.init(cfg, err) || !store.ssd_active()) {
        std::fprintf(stderr, "FAIL T15: store init failed: %s\n", err.c_str());
        return false;
    }

    // Save chat A at 5120 tokens with force_ssd=true (complete rows = 5120, >= 4096 -> written to SSD).
    const std::vector<int> tok_a1 = make_seq_tokens(5120, 1);
    NcChatSaveInput in1;
    in1.cur_pos = 5120;
    in1.tokens = tok_a1;
    in1.new_trunk_seg = make_fake_segment(false, 0, 5120, 0x11);
    in1.tail = make_fake_tail(5120, 5120, 0x11);
    in1.checkpoints.push_back(make_fake_ckpt(5120, 1, tok_a1, 0x11));
    in1.force_ssd = true;
    const NcChatSaveResult r1 = store.save_chat(in1);
    store.wait_for_writes();
    if (!r1.saved || r1.trunk_segs.size() != 1 || r1.saved_trunk_rows != 5120) {
        std::fprintf(stderr, "FAIL T15: initial save failed\n");
        return false;
    }
    const uint64_t written_after_r1 = store.stats().total_ssd_written_bytes;
    if (written_after_r1 == 0) {
        std::fprintf(stderr, "FAIL T15: expected SSD bytes > 0 after first save\n");
        return false;
    }

    // Advance chat A by 1024 tokens (< 4096 delta): force_ssd is refused, RAM-only updates without SSD write.
    std::vector<int> tok_a2 = tok_a1;
    auto extra1 = make_seq_tokens(1024, 2);
    tok_a2.insert(tok_a2.end(), extra1.begin(), extra1.end());
    if (store.would_save(tok_a2, /*force_ssd=*/true)) {
        std::fprintf(stderr, "FAIL T15: would_save(force_ssd=true) should be false for <4096 delta\n");
        return false;
    }
    std::vector<NcSlotSegRef> keep2;
    int exp_from2 = 0;
    store.plan_slot_export(r1.trunk_segs, 6144, keep2, exp_from2);
    if (keep2.size() != 1 || exp_from2 != 5120) {
        std::fprintf(stderr, "FAIL T15: plan_slot_export mismatch (keep=%zu from=%d)\n", keep2.size(), exp_from2);
        return false;
    }
    NcChatSaveInput in2;
    in2.parent_chat_id = r1.chat_id;
    in2.cur_pos = 6144;
    in2.tokens = tok_a2;
    in2.reused_trunk_segs = keep2;
    in2.new_trunk_seg = make_fake_segment(false, 5120, 6144, 0x22);
    in2.tail = make_fake_tail(6144, 6144, 0x22);
    in2.checkpoints.push_back(make_fake_ckpt(5120, 1, tok_a2, 0x11));
    in2.checkpoints.back().part_id = r1.ckpt_part_ids[0].second;
    in2.checkpoints.push_back(make_fake_ckpt(6144, 2, tok_a2, 0x22));
    in2.force_ssd = false;
    const NcChatSaveResult r2 = store.save_chat(in2);
    store.wait_for_writes();
    if (!r2.saved || store.stats().total_ssd_written_bytes != written_after_r1) {
        std::fprintf(stderr, "FAIL T15: <4096 delta must not write to SSD (before=%llu after=%llu)\n",
                     (unsigned long long)written_after_r1,
                     (unsigned long long)store.stats().total_ssd_written_bytes);
        return false;
    }

    // Advance chat A to 9728 tokens (delta from SSD-saved 5120 is 4608 >= 4096): only [5120, 9728) written.
    std::vector<int> tok_a3 = tok_a1;
    auto extra2 = make_seq_tokens(4608, 3);
    tok_a3.insert(tok_a3.end(), extra2.begin(), extra2.end());
    NcChatSaveInput in3;
    in3.parent_chat_id = r1.chat_id;
    in3.cur_pos = 9728;
    in3.tokens = tok_a3;
    in3.reused_trunk_segs = r1.trunk_segs;
    auto seg_a3 = make_fake_segment(false, 5120, 9728, 0x33);
    const size_t seg_a3_bytes = seg_a3->byte_size();
    in3.new_trunk_seg = seg_a3;
    in3.tail = make_fake_tail(9728, 9728, 0x33);
    in3.checkpoints.push_back(make_fake_ckpt(5120, 1, tok_a3, 0x11));
    in3.checkpoints.back().part_id = r1.ckpt_part_ids[0].second;
    in3.checkpoints.push_back(make_fake_ckpt(9728, 3, tok_a3, 0x33));
    in3.force_ssd = true;
    const NcChatSaveResult r3 = store.save_chat(in3);
    store.wait_for_writes();
    const uint64_t delta_written_r3 = store.stats().total_ssd_written_bytes - written_after_r1;
    if (!r3.saved || r3.trunk_segs.size() != 2 ||
        r3.trunk_segs[0].part_id != r1.trunk_segs[0].part_id ||
        delta_written_r3 == 0 || delta_written_r3 >= seg_a3_bytes + in1.new_trunk_seg->byte_size()) {
        std::fprintf(stderr, "FAIL T15: incremental write re-wrote old segment or failed (delta=%llu)\n",
                     (unsigned long long)delta_written_r3);
        return false;
    }

    // Shared system prompt: chat B shares [0, 5120) with chat A and appends its own [5120, 9728).
    std::vector<int> tok_b = tok_a1;
    auto extra_b = make_seq_tokens(4608, 9);
    tok_b.insert(tok_b.end(), extra_b.begin(), extra_b.end());
    NcChatSaveInput in_b;
    in_b.cur_pos = 9728;
    in_b.tokens = tok_b;
    in_b.reused_trunk_segs = r1.trunk_segs;
    in_b.new_trunk_seg = make_fake_segment(false, 5120, 9728, 0x44);
    in_b.tail = make_fake_tail(9728, 9728, 0x44);
    in_b.checkpoints.push_back(make_fake_ckpt(5120, 1, tok_b, 0x11));
    in_b.checkpoints.back().part_id = r1.ckpt_part_ids[0].second;
    in_b.checkpoints.push_back(make_fake_ckpt(9728, 4, tok_b, 0x44));
    in_b.force_ssd = true;
    const NcChatSaveResult rb = store.save_chat(in_b);
    store.wait_for_writes();
    if (!rb.saved || rb.trunk_segs.size() != 2 || rb.trunk_segs[0].part_id != r1.trunk_segs[0].part_id) {
        std::fprintf(stderr, "FAIL T15: shared prefix segment was not reused\n");
        return false;
    }

    // Branch after edit: rewind to 6000 (inside [5120, 9728)) -> plan_slot_export keeps [0, 5120) only.
    std::vector<NcSlotSegRef> keep_br;
    int exp_from_br = 0;
    store.plan_slot_export(r3.trunk_segs, 6000, keep_br, exp_from_br);
    if (keep_br.size() != 1 || keep_br[0].part_id != r1.trunk_segs[0].part_id || exp_from_br != 5120) {
        std::fprintf(stderr, "FAIL T15: branch clamp expected keep=1 from=5120, got keep=%zu from=%d\n",
                     keep_br.size(), exp_from_br);
        return false;
    }

    store.shutdown(5000);
    return true;
}

// Test 16: RAM budget 0 with SSD dir, RAM->SSD spill order, SSD budget eviction with shared parts.
bool test_16_chat_store_budgets_and_eviction() {
    std::printf("[nc_seats_test] Test 16: RAM=0 SSD-only, RAM->SSD spill order, SSD shared-part eviction...\n");

    // 16A: RAM budget 0 with SSD dir goes straight to SSD and is not kept in RAM.
    {
        SeatsTempDirGuard dir{make_seats_temp_dir("t16a")};
        NcChatStoreConfig cfg;
        cfg.chat_dir = dir.path;
        cfg.fingerprint = "test_fp_16a";
        cfg.ram_budget_bytes = 0;
        cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
        cfg.min_tokens = 256;
        cfg.min_ssd_delta = 512;
        cfg.min_seg_rows = 512;
        cfg.quiet = true;

        NcChatStore store;
        std::string err;
        if (!store.init(cfg, err)) {
            std::fprintf(stderr, "FAIL T16A: init failed: %s\n", err.c_str());
            return false;
        }
        const auto tok = make_seq_tokens(1024, 10);
        NcChatSaveInput in;
        in.cur_pos = 1024;
        in.tokens = tok;
        in.new_trunk_seg = make_fake_segment(false, 0, 1024, 0x55);
        in.tail = make_fake_tail(1024, 1024, 0x55);
        in.checkpoints.push_back(make_fake_ckpt(1024, 1, tok, 0x55));
        const auto r = store.save_chat(in);
        store.wait_for_writes();
        const auto st = store.stats();
        if (!r.saved || st.ram_chats != 0 || st.ssd_chats != 1) {
            std::fprintf(stderr, "FAIL T16A: expected ram_chats=0 ssd_chats=1, got ram=%zu ssd=%zu\n",
                         st.ram_chats, st.ssd_chats);
            return false;
        }
        auto q = tok;
        q.push_back(999);
        const auto m = store.find_best_match(q.data(), (int)q.size(), false);
        if (m.chat_id != r.chat_id || m.in_ram) {
            std::fprintf(stderr, "FAIL T16A: expected SSD match with in_ram=false\n");
            return false;
        }
        NcSlotRestorePlan plan;
        if (!store.load_restore_plan(m.chat_id, m.ckpt_part_id, false, plan, err) ||
            plan.trunk_segs.size() != 1 || plan.trunk_segs[0]->layers[0].k_codes[0] != 0x55) {
            std::fprintf(stderr, "FAIL T16A: restore from SSD failed: %s\n", err.c_str());
            return false;
        }
        store.shutdown(5000);
    }

    // 16B: RAM->SSD spill order (oldest spills first when RAM budget is exceeded).
    {
        SeatsTempDirGuard dir{make_seats_temp_dir("t16b")};
        auto seg1 = make_fake_segment(false, 0, 1024, 0x61);
        const size_t one_chat_bytes = seg1->byte_size() + 4096;

        NcChatStoreConfig cfg;
        cfg.chat_dir = dir.path;
        cfg.fingerprint = "test_fp_16b";
        cfg.ram_budget_bytes = one_chat_bytes + one_chat_bytes / 2;  // fits 1 chat, not 2
        cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
        cfg.min_tokens = 256;
        cfg.min_ssd_delta = 512;
        cfg.min_seg_rows = 512;
        cfg.quiet = true;

        NcChatStore store;
        std::string err;
        if (!store.init(cfg, err)) return false;

        const auto tok1 = make_seq_tokens(1024, 21);
        NcChatSaveInput in1;
        in1.cur_pos = 1024;
        in1.tokens = tok1;
        in1.new_trunk_seg = seg1;
        in1.tail = make_fake_tail(1024, 1024, 0x61);
        in1.checkpoints.push_back(make_fake_ckpt(1024, 1, tok1, 0x61));
        const auto r1 = store.save_chat(in1);

        const auto tok2 = make_seq_tokens(1024, 22);
        NcChatSaveInput in2;
        in2.cur_pos = 1024;
        in2.tokens = tok2;
        in2.new_trunk_seg = make_fake_segment(false, 0, 1024, 0x62);
        in2.tail = make_fake_tail(1024, 1024, 0x62);
        in2.checkpoints.push_back(make_fake_ckpt(1024, 2, tok2, 0x62));
        const auto r2 = store.save_chat(in2);
        store.wait_for_writes();

        auto q1 = tok1; q1.push_back(999);
        auto q2 = tok2; q2.push_back(999);
        const auto m1 = store.find_best_match(q1.data(), (int)q1.size(), false);
        const auto m2 = store.find_best_match(q2.data(), (int)q2.size(), false);
        if (m1.chat_id != r1.chat_id || m1.in_ram || m2.chat_id != r2.chat_id || !m2.in_ram) {
            std::fprintf(stderr, "FAIL T16B: expected chat1 spilled (in_ram=%d) and chat2 in RAM (in_ram=%d)\n",
                         (int)m1.in_ram, (int)m2.in_ram);
            return false;
        }
        store.shutdown(5000);
    }

    // 16C: SSD budget eviction deletes unshared parts and keeps shared parts referenced by live chats.
    {
        SeatsTempDirGuard dir{make_seats_temp_dir("t16c")};
        auto seg_shared = make_fake_segment(false, 0, 1024, 0x70);
        const size_t seg_sz = seg_shared->byte_size();

        NcChatStoreConfig cfg;
        cfg.chat_dir = dir.path;
        cfg.fingerprint = "test_fp_16c";
        cfg.ram_budget_bytes = 0;
        // Budget allows ~3 segments (shared + chat1_tail_seg + chat2_tail_seg), so adding chat3 evicts chat1.
        cfg.ssd_budget_bytes = seg_sz * 3 + 32768;
        cfg.min_tokens = 256;
        cfg.min_ssd_delta = 512;
        cfg.min_seg_rows = 512;
        cfg.quiet = true;

        NcChatStore store;
        std::string err;
        if (!store.init(cfg, err)) return false;

        const auto pfx = make_seq_tokens(1024, 30);

        // Chat 1: shared [0, 1024) + own [1024, 2048)
        std::vector<int> tok1 = pfx;
        auto ext1 = make_seq_tokens(1024, 31);
        tok1.insert(tok1.end(), ext1.begin(), ext1.end());
        NcChatSaveInput in1;
        in1.cur_pos = 1024;
        in1.tokens = pfx;
        in1.new_trunk_seg = seg_shared;
        in1.tail = make_fake_tail(1024, 1024, 0x70);
        in1.checkpoints.push_back(make_fake_ckpt(1024, 1, pfx, 0x70));
        const auto r_shared = store.save_chat(in1);
        store.wait_for_writes();

        NcChatSaveInput in1b;
        in1b.parent_chat_id = r_shared.chat_id;
        in1b.cur_pos = 2048;
        in1b.tokens = tok1;
        in1b.reused_trunk_segs = r_shared.trunk_segs;
        in1b.new_trunk_seg = make_fake_segment(false, 1024, 2048, 0x71);
        in1b.tail = make_fake_tail(2048, 2048, 0x71);
        in1b.checkpoints.push_back(make_fake_ckpt(2048, 2, tok1, 0x71));
        const auto r1 = store.save_chat(in1b);
        store.wait_for_writes();

        // Chat 2: shares [0, 1024) with chat 1 + own [1024, 2048)
        std::vector<int> tok2 = pfx;
        auto ext2 = make_seq_tokens(1024, 32);
        tok2.insert(tok2.end(), ext2.begin(), ext2.end());
        NcChatSaveInput in2;
        in2.cur_pos = 2048;
        in2.tokens = tok2;
        in2.reused_trunk_segs = r_shared.trunk_segs;
        in2.new_trunk_seg = make_fake_segment(false, 1024, 2048, 0x72);
        in2.tail = make_fake_tail(2048, 2048, 0x72);
        in2.checkpoints.push_back(make_fake_ckpt(2048, 3, tok2, 0x72));
        const auto r2 = store.save_chat(in2);
        store.wait_for_writes();

        // Chat 3: completely separate 1024-row segment -> exceeds 3-segment SSD budget and evicts oldest (chat 1) only.
        const auto tok3 = make_seq_tokens(1024, 33);
        NcChatSaveInput in3;
        in3.cur_pos = 1024;
        in3.tokens = tok3;
        in3.new_trunk_seg = make_fake_segment(false, 0, 1024, 0x73);
        in3.tail = make_fake_tail(1024, 1024, 0x73);
        in3.checkpoints.push_back(make_fake_ckpt(1024, 4, tok3, 0x73));
        const auto r3 = store.save_chat(in3);
        store.wait_for_writes();

        // Chat 1 should be evicted, while chat 2 still loads cleanly because the shared segment was kept.
        auto q1 = tok1; q1.push_back(999);
        auto q2 = tok2; q2.push_back(999);
        const auto m1 = store.find_best_match(q1.data(), (int)q1.size(), false);
        const auto m2 = store.find_best_match(q2.data(), (int)q2.size(), false);
        if (!r3.saved || m1.chat_id == r1.chat_id || m2.chat_id != r2.chat_id) {
            std::fprintf(stderr, "FAIL T16C: expected chat1 evicted and chat2 kept (m1=%llu m2=%llu)\n",
                         (unsigned long long)m1.chat_id, (unsigned long long)m2.chat_id);
            return false;
        }
        NcSlotRestorePlan plan2;
        if (!store.load_restore_plan(m2.chat_id, m2.ckpt_part_id, false, plan2, err) ||
            plan2.trunk_segs.size() != 2 || plan2.trunk_segs[0]->layers[0].k_codes[0] != 0x70) {
            std::fprintf(stderr, "FAIL T16C: shared segment missing after chat1 eviction: %s\n", err.c_str());
            return false;
        }
        store.shutdown(5000);
    }

    return true;
}

// Test 17: Restart from folder, corruption handling, leftover .nctmp cleanup, second lock, shutdown deadline.
bool test_17_chat_store_restart_corrupt_lock_deadline() {
    std::printf("[nc_seats_test] Test 17: Restart, corruption, .nctmp cleanup, lock, shutdown deadline...\n");
    namespace fs = std::filesystem;
    SeatsTempDirGuard dir{make_seats_temp_dir("t17")};

    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_17";
    cfg.ram_budget_bytes = 0;
    cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 512;
    cfg.min_seg_rows = 512;
    cfg.quiet = true;

    const auto tok1 = make_seq_tokens(1024, 41);
    const auto tok2 = make_seq_tokens(1024, 42);
    const auto tok3 = make_seq_tokens(1024, 43);
    uint64_t id1 = 0, id2 = 0, id3 = 0;
    uint64_t seg1_part = 0, seg2_part = 0, seg3_part = 0;
    std::string fp_dir;

    {
        NcChatStore store1;
        std::string err;
        if (!store1.init(cfg, err) || !store1.ssd_active()) return false;
        fp_dir = store1.fingerprint_dir().string();

        // Second lock on the same folder: runs without SSD instead of failing.
        NcChatStore store_second;
        if (!store_second.init(cfg, err) || store_second.ssd_active()) {
            std::fprintf(stderr, "FAIL T17: second lock must run without SSD\n");
            return false;
        }
        store_second.shutdown(1000);

        auto save_one = [&](const std::vector<int>& tok, uint8_t tag, uint64_t& out_id, uint64_t& out_seg) -> bool {
            NcChatSaveInput in;
            in.cur_pos = 1024;
            in.tokens = tok;
            in.new_trunk_seg = make_fake_segment(false, 0, 1024, tag);
            in.tail = make_fake_tail(1024, 1024, tag);
            in.checkpoints.push_back(make_fake_ckpt(1024, 1, tok, tag));
            const auto r = store1.save_chat(in);
            store1.wait_for_writes();
            if (!r.saved || r.trunk_segs.empty()) return false;
            out_id = r.chat_id;
            out_seg = r.trunk_segs[0].part_id;
            return true;
        };
        if (!save_one(tok1, 0x81, id1, seg1_part) ||
            !save_one(tok2, 0x82, id2, seg2_part) ||
            !save_one(tok3, 0x83, id3, seg3_part)) {
            std::fprintf(stderr, "FAIL T17: initial saves failed\n");
            return false;
        }
        store1.shutdown(5000);
    }

    // Plant a leftover .nctmp file before restart.
    const fs::path leftover_tmp = fs::path(fp_dir) / "orphan_leftover.nctmp";
    {
        std::ofstream ofs(leftover_tmp, std::ios::binary);
        ofs << "partial";
    }

    // Restart from folder: leftover .nctmp must be removed and saved chats must restore.
    {
        NcChatStore store2;
        std::string err;
        if (!store2.init(cfg, err) || !store2.ssd_active()) {
            std::fprintf(stderr, "FAIL T17: restart init failed: %s\n", err.c_str());
            return false;
        }
        if (fs::exists(leftover_tmp)) {
            std::fprintf(stderr, "FAIL T17: leftover .nctmp was not removed at startup\n");
            return false;
        }

        auto q1 = tok1; q1.push_back(999);
        auto q2 = tok2; q2.push_back(999);
        auto q3 = tok3; q3.push_back(999);
        const auto m1 = store2.find_best_match(q1.data(), (int)q1.size(), false);
        const auto m2 = store2.find_best_match(q2.data(), (int)q2.size(), false);
        const auto m3 = store2.find_best_match(q3.data(), (int)q3.size(), false);
        NcSlotRestorePlan plan;
        if (m1.chat_id != id1 || m1.ckpt_part_id == 0 ||
            m2.chat_id != id2 || m2.ckpt_part_id == 0 ||
            m3.chat_id != id3 || m3.ckpt_part_id == 0 ||
            !store2.load_restore_plan(m1.chat_id, m1.ckpt_part_id, false, plan, err) ||
            plan.trunk_segs[0]->layers[0].k_codes[0] != 0x81) {
            std::fprintf(stderr, "FAIL T17: restart restore chat1 failed: %s\n", err.c_str());
            return false;
        }

        auto seg_path = [&](uint64_t pid) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "seg_%016llx.ncpart", (unsigned long long)pid);
            return fs::path(fp_dir) / buf;
        };
        if (!fs::exists(seg_path(seg1_part)) || !fs::exists(seg_path(seg2_part)) || !fs::exists(seg_path(seg3_part))) {
            std::fprintf(stderr, "FAIL T17: expected seg_*.ncpart files on disk\n");
            return false;
        }

        // Corruption 1: flipped byte in chat1's segment file -> checksum mismatch.
        {
            std::fstream fs_corrupt(seg_path(seg1_part), std::ios::in | std::ios::out | std::ios::binary);
            fs_corrupt.seekg(32, std::ios::beg);
            char b = 0;
            fs_corrupt.read(&b, 1);
            b ^= 0x01;
            fs_corrupt.seekp(32, std::ios::beg);
            fs_corrupt.write(&b, 1);
        }
        if (store2.load_restore_plan(id1, m1.ckpt_part_id, false, plan, err)) {
            std::fprintf(stderr, "FAIL T17: flipped byte should fail restore\n");
            return false;
        }

        // Corruption 2: truncated segment file for chat2.
        {
            std::error_code ec;
            fs::resize_file(seg_path(seg2_part), 20, ec);
        }
        if (store2.load_restore_plan(id2, m2.ckpt_part_id, false, plan, err)) {
            std::fprintf(stderr, "FAIL T17: truncated file should fail restore\n");
            return false;
        }

        // Corruption 3: missing segment file for chat3.
        {
            std::error_code ec;
            fs::remove(seg_path(seg3_part), ec);
        }
        if (store2.load_restore_plan(id3, m3.ckpt_part_id, false, plan, err)) {
            std::fprintf(stderr, "FAIL T17: missing part should fail restore\n");
            return false;
        }
        store2.shutdown(5000);
    }

    // Shutdown deadline: slow writer stops within deadline instead of hanging.
    {
        SeatsTempDirGuard slow_dir{make_seats_temp_dir("t17_slow")};
        NcChatStoreConfig scfg = cfg;
        scfg.chat_dir = slow_dir.path;
        scfg.fingerprint = "test_fp_17_slow";
        scfg.debug_write_delay_ms = 250;

        NcChatStore slow_store;
        std::string err;
        if (!slow_store.init(scfg, err)) return false;
        for (int i = 0; i < 6; ++i) {
            const auto tk = make_seq_tokens(1024, 50 + i);
            NcChatSaveInput in;
            in.cur_pos = 1024;
            in.tokens = tk;
            in.new_trunk_seg = make_fake_segment(false, 0, 1024, (uint8_t)(0x90 + i));
            in.tail = make_fake_tail(1024, 1024, (uint8_t)(0x90 + i));
            in.checkpoints.push_back(make_fake_ckpt(1024, (uint64_t)(i + 1), tk, (uint8_t)(0x90 + i)));
            in.force_ssd = true;
            slow_store.save_chat(in);
        }
        const auto t0 = std::chrono::steady_clock::now();
        slow_store.shutdown(150);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0).count();
        if (elapsed_ms > 900) {
            std::fprintf(stderr, "FAIL T17: shutdown exceeded deadline (elapsed=%lld ms)\n",
                         (long long)elapsed_ms);
            return false;
        }
    }

    return true;
}

// Test 18 (S1): Branch inside a segment (clamped ref), save, and restore.
bool test_18_chat_store_clamped_segment_ref() {
    std::printf("[nc_seats_test] Test 18: Clamped segment ref after branch (S1)...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t18")};
    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_18";
    cfg.ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 512;
    cfg.min_seg_rows = 1024;
    cfg.quiet = true;

    NcChatStore store;
    std::string err;
    if (!store.init(cfg, err)) return false;

    const auto tok_a = make_seq_tokens(4096, 101);
    NcChatSaveInput in_a;
    in_a.cur_pos = 4096;
    in_a.tokens = tok_a;
    in_a.new_trunk_seg = make_fake_segment(false, 0, 4096, 0x11);
    in_a.tail = make_fake_tail(4096, 4096, 0x11);
    in_a.checkpoints.push_back(make_fake_ckpt(4096, 1, tok_a, 0x11));
    const auto ra = store.save_chat(in_a);
    if (!ra.saved || ra.trunk_segs.size() != 1) return false;

    // Branch at row 2048 inside [0, 4096): slot clamps saved_trunk_segs[0].row_end to 2048.
    std::vector<NcSlotSegRef> clamped = {{ra.trunk_segs[0].part_id, 0, 2048}};
    std::vector<NcSlotSegRef> keep;
    int exp_from = 0;
    store.plan_slot_export(clamped, 4096, keep, exp_from);
    if (keep.size() != 1 || keep[0].row_end != 2048 || exp_from != 2048) {
        std::fprintf(stderr, "FAIL T18: plan_slot_export failed on clamped ref\n");
        return false;
    }

    std::vector<int> tok_b(tok_a.begin(), tok_a.begin() + 2048);
    auto ext_b = make_seq_tokens(2048, 102);
    tok_b.insert(tok_b.end(), ext_b.begin(), ext_b.end());
    NcChatSaveInput in_b;
    in_b.cur_pos = 4096;
    in_b.tokens = tok_b;
    in_b.reused_trunk_segs = keep;
    in_b.new_trunk_seg = make_fake_segment(false, 2048, 4096, 0x22);
    in_b.tail = make_fake_tail(4096, 4096, 0x22);
    in_b.checkpoints.push_back(make_fake_ckpt(4096, 2, tok_b, 0x22));
    const auto rb = store.save_chat(in_b);
    if (!rb.saved) return false;

    auto qb = tok_b; qb.push_back(999);
    const auto mb = store.find_best_match(qb.data(), (int)qb.size(), false);
    NcSlotRestorePlan plan;
    if (mb.chat_id != rb.chat_id ||
        !store.load_restore_plan(mb.chat_id, mb.ckpt_part_id, false, plan, err) ||
        plan.trunk_segs.size() != 2 || plan.trunk_seg_ends.size() != 2 ||
        plan.trunk_seg_ends[0] != 2048 || plan.trunk_seg_ends[1] != 4096 ||
        plan.trunk_segs[0]->row_end != 4096 || plan.trunk_segs[1]->layers[0].k_codes[0] != 0x22) {
        std::fprintf(stderr, "FAIL T18: clamped segment restore failed: %s\n", err.c_str());
        return false;
    }
    store.shutdown(5000);
    return true;
}

// Test 19 (S2): Three chats with RAM budget for two spills only the oldest.
bool test_19_chat_store_ram_budget_no_over_evict() {
    std::printf("[nc_seats_test] Test 19: RAM budget for 2 of 3 chats spills only oldest (S2)...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t19")};

    auto probe_seg = make_fake_segment(false, 0, 1024, 0x10);
    const auto probe_tok = make_seq_tokens(1024, 200);
    auto probe_tail = make_fake_tail(1024, 1024, 0x10);
    auto probe_ckpt = make_fake_ckpt(1024, 1, probe_tok, 0x10);
    const size_t one_chat = probe_seg->byte_size() + probe_tail->byte_size() + probe_ckpt.data->byte_size();

    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_19";
    cfg.ram_budget_bytes = one_chat * 2 + one_chat / 2;  // fits 2 chats, not 3
    cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 512;
    cfg.min_seg_rows = 512;
    cfg.debug_write_delay_ms = 60;
    cfg.quiet = true;

    NcChatStore store;
    std::string err;
    if (!store.init(cfg, err)) return false;

    auto save_chat_n = [&](int seed, uint8_t tag, std::vector<int>& out_tok) {
        out_tok = make_seq_tokens(1024, seed);
        NcChatSaveInput in;
        in.cur_pos = 1024;
        in.tokens = out_tok;
        in.new_trunk_seg = make_fake_segment(false, 0, 1024, tag);
        in.tail = make_fake_tail(1024, 1024, tag);
        in.checkpoints.push_back(make_fake_ckpt(1024, (uint64_t)seed, out_tok, tag));
        return store.save_chat(in);
    };

    std::vector<int> t1, t2, t3;
    const auto r1 = save_chat_n(201, 0x11, t1);
    const auto r2 = save_chat_n(202, 0x12, t2);
    const auto r3 = save_chat_n(203, 0x13, t3);
    store.wait_for_writes();

    const auto st = store.stats();
    auto q1 = t1; q1.push_back(999);
    auto q2 = t2; q2.push_back(999);
    auto q3 = t3; q3.push_back(999);
    const auto m1 = store.find_best_match(q1.data(), (int)q1.size(), false);
    const auto m2 = store.find_best_match(q2.data(), (int)q2.size(), false);
    const auto m3 = store.find_best_match(q3.data(), (int)q3.size(), false);
    if (st.ram_chats != 2 || st.ssd_chats != 1 ||
        m1.chat_id != r1.chat_id || m1.in_ram ||
        m2.chat_id != r2.chat_id || !m2.in_ram ||
        m3.chat_id != r3.chat_id || !m3.in_ram) {
        std::fprintf(stderr, "FAIL T19: expected ram=2 ssd=1 (m1_ram=%d m2_ram=%d m3_ram=%d), got ram=%zu ssd=%zu\n",
                     (int)m1.in_ram, (int)m2.in_ram, (int)m3.in_ram, st.ram_chats, st.ssd_chats);
        return false;
    }
    store.shutdown(5000);
    return true;
}

// Test 20 (S3): Two quick saves of one chat with debug_write_delay_ms, restore, restart and restore.
bool test_20_chat_store_overlapping_writes_same_chat() {
    std::printf("[nc_seats_test] Test 20: Two quick saves of one chat while writing (S3)...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t20")};
    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_20";
    cfg.ram_budget_bytes = 0;
    cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 512;
    cfg.min_seg_rows = 512;
    cfg.debug_write_delay_ms = 60;
    cfg.quiet = true;

    const auto tok1 = make_seq_tokens(1024, 301);
    std::vector<int> tok2 = tok1;
    auto ext2 = make_seq_tokens(1024, 302);
    tok2.insert(tok2.end(), ext2.begin(), ext2.end());
    std::vector<int> tok3 = tok2;
    auto ext3 = make_seq_tokens(1024, 303);
    tok3.insert(tok3.end(), ext3.begin(), ext3.end());
    auto q3 = tok3; q3.push_back(999);

    uint64_t cid = 0;
    {
        NcChatStore store;
        std::string err;
        if (!store.init(cfg, err)) return false;

        NcChatSaveInput in1;
        in1.cur_pos = 1024;
        in1.tokens = tok1;
        in1.new_trunk_seg = make_fake_segment(false, 0, 1024, 0x31);
        in1.tail = make_fake_tail(1024, 1024, 0x31);
        in1.checkpoints.push_back(make_fake_ckpt(1024, 1, tok1, 0x31));
        const auto r1 = store.save_chat(in1);
        store.wait_for_writes();
        if (!r1.saved) return false;
        cid = r1.chat_id;

        // Queue two saves of the same chat back-to-back without waiting in between.
        NcChatSaveInput in2;
        in2.parent_chat_id = cid;
        in2.cur_pos = 2048;
        in2.tokens = tok2;
        in2.reused_trunk_segs = r1.trunk_segs;
        in2.new_trunk_seg = make_fake_segment(false, 1024, 2048, 0x32);
        in2.tail = make_fake_tail(2048, 2048, 0x32);
        in2.checkpoints.push_back(make_fake_ckpt(2048, 2, tok2, 0x32));
        const auto r2 = store.save_chat(in2);

        NcChatSaveInput in3;
        in3.parent_chat_id = cid;
        in3.cur_pos = 3072;
        in3.tokens = tok3;
        in3.reused_trunk_segs = r2.trunk_segs;
        in3.new_trunk_seg = make_fake_segment(false, 2048, 3072, 0x33);
        in3.tail = make_fake_tail(3072, 3072, 0x33);
        in3.checkpoints.push_back(make_fake_ckpt(3072, 3, tok3, 0x33));
        const auto r3 = store.save_chat(in3);
        store.wait_for_writes();

        const auto m = store.find_best_match(q3.data(), (int)q3.size(), false);
        NcSlotRestorePlan plan;
        if (!r2.saved || !r3.saved || m.chat_id != cid || m.matched_pos != 3072 ||
            !store.load_restore_plan(m.chat_id, m.ckpt_part_id, false, plan, err) ||
            plan.trunk_segs.size() != 3 ||
            plan.trunk_segs[0]->layers[0].k_codes[0] != 0x31 ||
            plan.trunk_segs[1]->layers[0].k_codes[0] != 0x32 ||
            plan.trunk_segs[2]->layers[0].k_codes[0] != 0x33) {
            std::fprintf(stderr, "FAIL T20: live restore after quick saves failed: %s\n", err.c_str());
            return false;
        }
        store.shutdown(5000);
    }

    // Restart from disk and verify all 3 segments still exist and restore cleanly.
    {
        cfg.debug_write_delay_ms = 0;
        NcChatStore store2;
        std::string err;
        if (!store2.init(cfg, err)) return false;
        const auto m = store2.find_best_match(q3.data(), (int)q3.size(), false);
        NcSlotRestorePlan plan;
        if (m.chat_id != cid || m.matched_pos != 3072 ||
            !store2.load_restore_plan(m.chat_id, m.ckpt_part_id, false, plan, err) ||
            plan.trunk_segs.size() != 3 ||
            plan.trunk_segs[0]->layers[0].k_codes[0] != 0x31 ||
            plan.trunk_segs[1]->layers[0].k_codes[0] != 0x32 ||
            plan.trunk_segs[2]->layers[0].k_codes[0] != 0x33) {
            std::fprintf(stderr, "FAIL T20: restart restore after quick saves failed: %s\n", err.c_str());
            return false;
        }
        store2.shutdown(5000);
    }
    return true;
}

// Test 21 (S4): Chat is findable and restorable while its SSD write is still running.
bool test_21_chat_store_find_during_write() {
    std::printf("[nc_seats_test] Test 21: Find and restore while SSD write is running (S4)...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t21")};
    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_21";
    cfg.ram_budget_bytes = 0;
    cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 512;
    cfg.min_seg_rows = 512;
    cfg.debug_write_delay_ms = 200;
    cfg.quiet = true;

    NcChatStore store;
    std::string err;
    if (!store.init(cfg, err)) return false;

    const auto tok = make_seq_tokens(1024, 401);
    NcChatSaveInput in;
    in.cur_pos = 1024;
    in.tokens = tok;
    in.new_trunk_seg = make_fake_segment(false, 0, 1024, 0xA1);
    in.tail = make_fake_tail(1024, 1024, 0xA1);
    in.checkpoints.push_back(make_fake_ckpt(1024, 1, tok, 0xA1));
    const auto r = store.save_chat(in);
    if (!r.saved || store.stats().pending_writes == 0) {
        std::fprintf(stderr, "FAIL T21: expected pending write in progress\n");
        return false;
    }

    auto q = tok; q.push_back(999);
    const auto m = store.find_best_match(q.data(), (int)q.size(), false);
    NcSlotRestorePlan plan;
    if (m.chat_id != r.chat_id || m.matched_pos != 1024 ||
        !store.load_restore_plan(m.chat_id, m.ckpt_part_id, false, plan, err) ||
        plan.trunk_segs.size() != 1 || plan.trunk_segs[0]->layers[0].k_codes[0] != 0xA1) {
        std::fprintf(stderr, "FAIL T21: find/restore during write failed (chat=%llu pos=%d err=%s)\n",
                     (unsigned long long)m.chat_id, m.matched_pos, err.c_str());
        return false;
    }
    auto tok_plus = tok;
    auto extra = make_seq_tokens(256, 402);
    tok_plus.insert(tok_plus.end(), extra.begin(), extra.end());
    if (store.would_save(tok_plus, false)) {
        std::fprintf(stderr, "FAIL T21: best_ssd_prefix_pos_locked ignored pending write\n");
        return false;
    }

    store.wait_for_writes();
    store.shutdown(5000);
    return true;
}

// Test 22 (S5): Grow by less than min_ssd_delta, evict from RAM, old SSD copy still found and restored.
bool test_22_chat_store_ram_evict_keeps_ssd_copy() {
    std::printf("[nc_seats_test] Test 22: RAM evict after small growth keeps valid SSD copy (S5)...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t22")};

    auto probe_seg = make_fake_segment(false, 0, 2048, 0xB0);
    const auto probe_tok = make_seq_tokens(2048, 500);
    auto probe_tail = make_fake_tail(2048, 2048, 0xB0);
    auto probe_ckpt = make_fake_ckpt(2048, 1, probe_tok, 0xB0);
    const size_t one_chat = probe_seg->byte_size() + probe_tail->byte_size() + probe_ckpt.data->byte_size();

    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_22";
    cfg.ram_budget_bytes = one_chat;  // fits B alone, not A's growth + B
    cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 1024;
    cfg.min_seg_rows = 512;
    cfg.quiet = true;

    NcChatStore store;
    std::string err;
    if (!store.init(cfg, err)) return false;

    // 1. Put chat A (2048 tokens) on SSD.
    const auto tok_a1 = make_seq_tokens(2048, 501);
    NcChatSaveInput in_a1;
    in_a1.cur_pos = 2048;
    in_a1.tokens = tok_a1;
    in_a1.new_trunk_seg = make_fake_segment(false, 0, 2048, 0xB1);
    in_a1.tail = make_fake_tail(2048, 2048, 0xB1);
    in_a1.checkpoints.push_back(make_fake_ckpt(2048, 1, tok_a1, 0xB1));
    in_a1.force_ssd = true;
    const auto ra1 = store.save_chat(in_a1);
    store.wait_for_writes();
    if (!ra1.saved) return false;

    // 2. Grow chat A by 512 tokens (< min_ssd_delta=1024) in RAM only.
    std::vector<int> tok_a2 = tok_a1;
    auto ext = make_seq_tokens(512, 502);
    tok_a2.insert(tok_a2.end(), ext.begin(), ext.end());
    NcChatSaveInput in_a2;
    in_a2.parent_chat_id = ra1.chat_id;
    in_a2.cur_pos = 2560;
    in_a2.tokens = tok_a2;
    in_a2.reused_trunk_segs = ra1.trunk_segs;
    in_a2.new_trunk_seg = make_fake_segment(false, 2048, 2560, 0xB2);
    in_a2.tail = make_fake_tail(2560, 2560, 0xB2);
    in_a2.checkpoints.push_back(make_fake_ckpt(2048, 1, tok_a2, 0xB1));
    in_a2.checkpoints.back().part_id = ra1.ckpt_part_ids[0].second;
    in_a2.checkpoints.push_back(make_fake_ckpt(2560, 2, tok_a2, 0xB2));
    in_a2.force_ssd = false;
    const auto ra2 = store.save_chat(in_a2);
    if (!ra2.saved || ra2.chat_id != ra1.chat_id) return false;

    // 3. Save chat B in RAM to evict chat A from RAM (triggers ram_evict_kept_ssd).
    const auto tok_b = make_seq_tokens(2048, 503);
    NcChatSaveInput in_b;
    in_b.cur_pos = 2048;
    in_b.tokens = tok_b;
    in_b.new_trunk_seg = make_fake_segment(false, 0, 2048, 0xB3);
    in_b.tail = make_fake_tail(2048, 2048, 0xB3);
    in_b.checkpoints.push_back(make_fake_ckpt(2048, 3, tok_b, 0xB3));
    const auto rb = store.save_chat(in_b);
    store.wait_for_writes();
    if (!rb.saved || store.stats().ram_chats != 1) {
        std::fprintf(stderr, "FAIL T22: expected B in RAM and A evicted from RAM (ram_chats=%zu)\n",
                     store.stats().ram_chats);
        return false;
    }

    // 4. Old SSD copy of chat A (2048 tokens) must still be found and restored.
    auto qa = tok_a2; qa.push_back(999);
    const auto ma = store.find_best_match(qa.data(), (int)qa.size(), false);
    NcSlotRestorePlan plan;
    if (ma.chat_id != ra1.chat_id || ma.matched_pos != 2048 || ma.in_ram ||
        !store.load_restore_plan(ma.chat_id, ma.ckpt_part_id, false, plan, err) ||
        plan.target_pos != 2048 || plan.trunk_segs.size() != 1 ||
        plan.trunk_segs[0]->layers[0].k_codes[0] != 0xB1) {
        std::fprintf(stderr, "FAIL T22: old SSD copy lost after ram_evict_kept_ssd (chat=%llu pos=%d ram=%d err=%s)\n",
                     (unsigned long long)ma.chat_id, ma.matched_pos, (int)ma.in_ram, err.c_str());
        return false;
    }
    store.shutdown(5000);
    return true;
}

// Test 23 (P3): SSD eviction must not delete an SSD-only part still referenced by a RAM version.
bool test_23_chat_store_ssd_evict_keeps_ram_pinned_parts() {
    std::printf("[nc_seats_test] Test 23: SSD eviction keeps SSD-only part referenced by RAM chat (P3)...\n");
    SeatsTempDirGuard dir{make_seats_temp_dir("t23")};

    const size_t seg_sz = make_fake_segment(false, 0, 1024, 0xC0)->byte_size();
    NcChatStoreConfig cfg;
    cfg.chat_dir = dir.path;
    cfg.fingerprint = "test_fp_23";
    cfg.ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.ssd_budget_bytes = seg_sz + 16384;  // fits 1 chat on SSD, not 2
    cfg.min_tokens = 256;
    cfg.min_ssd_delta = 512;
    cfg.min_seg_rows = 512;
    cfg.quiet = true;

    NcChatStore store;
    std::string err;
    if (!store.init(cfg, err)) return false;

    // 1. Save chat A (1024 tokens) straight to SSD so segment [0, 1024) lives only on SSD.
    const auto tok_a1 = make_seq_tokens(1024, 601);
    NcChatSaveInput in_a1;
    in_a1.cur_pos = 1024;
    in_a1.tokens = tok_a1;
    in_a1.new_trunk_seg = make_fake_segment(false, 0, 1024, 0xC1);
    in_a1.tail = make_fake_tail(1024, 1024, 0xC1);
    in_a1.checkpoints.push_back(make_fake_ckpt(1024, 1, tok_a1, 0xC1));
    in_a1.force_ssd = true;
    const auto ra1 = store.save_chat(in_a1);
    store.wait_for_writes();
    if (!ra1.saved) return false;

    // 2. Grow chat A in RAM, reusing the SSD-only segment [0, 1024).
    std::vector<int> tok_a2 = tok_a1;
    auto ext = make_seq_tokens(512, 602);
    tok_a2.insert(tok_a2.end(), ext.begin(), ext.end());
    NcChatSaveInput in_a2;
    in_a2.parent_chat_id = ra1.chat_id;
    in_a2.cur_pos = 1536;
    in_a2.tokens = tok_a2;
    in_a2.reused_trunk_segs = ra1.trunk_segs;
    in_a2.new_trunk_seg = make_fake_segment(false, 1024, 1536, 0xC2);
    in_a2.tail = make_fake_tail(1536, 1536, 0xC2);
    in_a2.checkpoints.push_back(make_fake_ckpt(1024, 1, tok_a2, 0xC1));
    in_a2.checkpoints.back().part_id = ra1.ckpt_part_ids[0].second;
    in_a2.checkpoints.push_back(make_fake_ckpt(1536, 2, tok_a2, 0xC2));
    in_a2.force_ssd = false;
    const auto ra2 = store.save_chat(in_a2);
    if (!ra2.saved || ra2.chat_id != ra1.chat_id) return false;

    // 3. Save chat B straight to SSD so SSD budget evicts chat A's ssd version.
    const auto tok_b = make_seq_tokens(1024, 603);
    NcChatSaveInput in_b;
    in_b.cur_pos = 1024;
    in_b.tokens = tok_b;
    in_b.new_trunk_seg = make_fake_segment(false, 0, 1024, 0xC3);
    in_b.tail = make_fake_tail(1024, 1024, 0xC3);
    in_b.checkpoints.push_back(make_fake_ckpt(1024, 3, tok_b, 0xC3));
    in_b.force_ssd = true;
    const auto rb = store.save_chat(in_b);
    store.wait_for_writes();
    if (!rb.saved) return false;

    // 4. Chat A in RAM must still be found and restore with both segments intact.
    auto qa = tok_a2; qa.push_back(999);
    const auto ma = store.find_best_match(qa.data(), (int)qa.size(), false);
    NcSlotRestorePlan plan;
    if (ma.chat_id != ra1.chat_id || ma.matched_pos != 1536 || !ma.in_ram ||
        !store.load_restore_plan(ma.chat_id, ma.ckpt_part_id, false, plan, err) ||
        plan.trunk_segs.size() != 2 ||
        plan.trunk_segs[0]->layers[0].k_codes[0] != 0xC1 ||
        plan.trunk_segs[1]->layers[0].k_codes[0] != 0xC2) {
        std::fprintf(stderr, "FAIL T23: RAM chat lost SSD-only part after SSD eviction (chat=%llu pos=%d err=%s)\n",
                     (unsigned long long)ma.chat_id, ma.matched_pos, err.c_str());
        return false;
    }
    store.shutdown(5000);
    return true;
}

bool test_24_prefill_slices_two_splits() {
    using strata::nemochonk::NcEncodedImage;
    using strata::nemochonk::NcImageSpan;
    using strata::nemochonk::NcPrefillSlice;
    using strata::nemochonk::nc_build_prefill_slices;

    struct Exp {
        bool is_image;
        int start_pos;
        int len;
        int img_off;
        bool ckpt;
    };
    auto check = [](const char* name, const std::vector<NcPrefillSlice>& got,
                    const std::vector<Exp>& exp) -> bool {
        if (got.size() != exp.size()) {
            std::fprintf(stderr, "[test_24] %s: size %zu != %zu\n", name, got.size(), exp.size());
            return false;
        }
        for (size_t i = 0; i < exp.size(); ++i) {
            if (got[i].is_image != exp[i].is_image ||
                got[i].start_pos != exp[i].start_pos ||
                got[i].len != exp[i].len ||
                got[i].img_off != exp[i].img_off ||
                got[i].checkpoint_after != exp[i].ckpt) {
                std::fprintf(stderr,
                             "[test_24] %s[%zu]: got(img=%d,pos=%d,len=%d,off=%d,ckpt=%d) "
                             "exp(img=%d,pos=%d,len=%d,off=%d,ckpt=%d)\n",
                             name, i, (int)got[i].is_image, got[i].start_pos, got[i].len,
                             got[i].img_off, (int)got[i].checkpoint_after, (int)exp[i].is_image,
                             exp[i].start_pos, exp[i].len, exp[i].img_off, (int)exp[i].ckpt);
                return false;
            }
        }
        return true;
    };

    const std::vector<NcImageSpan> no_imgs;

    // 4-arg call stays identical.
    if (!check("four_arg", nc_build_prefill_slices(100, no_imgs, 0, 40),
               {{false, 0, 40, 0, true}, {false, 40, 60, 0, false}})) {
        return false;
    }

    // Two splits without pictures.
    if (!check("two_splits_text", nc_build_prefill_slices(100, no_imgs, 0, 40, 99),
               {{false, 0, 40, 0, true}, {false, 40, 59, 0, true}, {false, 99, 1, 0, false}})) {
        return false;
    }

    // Two splits with pictures: one crossing split_pos, one ending at split_pos2 = prompt_len - 1.
    auto img1 = std::make_shared<NcEncodedImage>();
    auto img2 = std::make_shared<NcEncodedImage>();
    NcImageSpan sp1;
    sp1.start_pos = 30;
    sp1.len = 20;
    sp1.img = img1;
    NcImageSpan sp2;
    sp2.start_pos = 80;
    sp2.len = 19;
    sp2.img = img2;
    const std::vector<NcImageSpan> imgs = {sp1, sp2};
    const auto got_imgs = nc_build_prefill_slices(100, imgs, 0, 40, 99);
    if (!check("two_splits_imgs", got_imgs,
               {{false, 0, 30, 0, false},
                {true, 30, 10, 0, true},
                {true, 40, 10, 10, false},
                {false, 50, 30, 0, false},
                {true, 80, 19, 0, true},
                {false, 99, 1, 0, false}})) {
        return false;
    }
    if (got_imgs[1].img != img1 || got_imgs[2].img != img1 || got_imgs[4].img != img2) {
        std::fprintf(stderr, "[test_24] two_splits_imgs: wrong image pointer\n");
        return false;
    }

    // Second split equal to the first.
    if (!check("equal_splits", nc_build_prefill_slices(100, no_imgs, 0, 98, 98),
               {{false, 0, 98, 0, true}, {false, 98, 2, 0, false}})) {
        return false;
    }

    // cache_n past the first split.
    if (!check("cache_past_first", nc_build_prefill_slices(100, no_imgs, 50, 40, 99),
               {{false, 50, 49, 0, true}, {false, 99, 1, 0, false}})) {
        return false;
    }

    // Very short prompts: 1, 2, and 9 tokens.
    if (!check("len_1", nc_build_prefill_slices(1, no_imgs, 0, 0, 0),
               {{false, 0, 1, 0, false}})) {
        return false;
    }
    if (!check("len_2", nc_build_prefill_slices(2, no_imgs, 0, 0, 1),
               {{false, 0, 1, 0, true}, {false, 1, 1, 0, false}})) {
        return false;
    }
    if (!check("len_9", nc_build_prefill_slices(9, no_imgs, 0, 0, 8),
               {{false, 0, 8, 0, true}, {false, 8, 1, 0, false}})) {
        return false;
    }
    if (!check("len_9_cached", nc_build_prefill_slices(9, no_imgs, 1, 0, 0),
               {{false, 1, 8, 0, false}})) {
        return false;
    }

    return true;
}

bool test_25_head_checkpoint() {
    std::printf("[nc_seats_test] Test 25: Head checkpoint split, slices, drop rule, and SSD filter...\n");
    using strata::nemochonk::NcImageSpan;
    using strata::nemochonk::NcPrefillSlice;
    using strata::nemochonk::nc_build_prefill_slices;
    using strata::nemochonk::nc_head_split_pos;

    constexpr int kSysEnd = 18;
    constexpr int kToolsEnd = 6;
    constexpr int kInst = 3;
    constexpr int kCkptEvery = 28672;
    constexpr int kMinHead = 2048;

    // 1. Head position cases.
    {
        // No system prompt.
        std::vector<int> p(3000, 100);
        p[1] = kInst;
        if (nc_head_split_pos(p.data(), (int)p.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 0) {
            std::fprintf(stderr, "FAIL T25: expected 0 when no system prompt\n");
            return false;
        }

        // System only.
        std::vector<int> p_sys(3000, 100);
        p_sys[2500] = kSysEnd;
        p_sys[2510] = kInst;
        if (nc_head_split_pos(p_sys.data(), (int)p_sys.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 2501) {
            std::fprintf(stderr, "FAIL T25: system-only head mismatch\n");
            return false;
        }
        // Already cached at or past head -> 0.
        if (nc_head_split_pos(p_sys.data(), (int)p_sys.size(), 2501, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 0) {
            std::fprintf(stderr, "FAIL T25: expected 0 when reused >= head\n");
            return false;
        }

        // System + tools -> later marker wins.
        std::vector<int> p_tools(5000, 100);
        p_tools[2500] = kSysEnd;
        p_tools[4000] = kToolsEnd;
        p_tools[4020] = kInst;
        if (nc_head_split_pos(p_tools.data(), (int)p_tools.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 4001) {
            std::fprintf(stderr, "FAIL T25: system+tools head mismatch\n");
            return false;
        }

        // Markers after first [INST] are ignored.
        std::vector<int> p_after(5000, 100);
        p_after[2500] = kSysEnd;
        p_after[2600] = kInst;
        p_after[4000] = kToolsEnd;
        if (nc_head_split_pos(p_after.data(), (int)p_after.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 2501) {
            std::fprintf(stderr, "FAIL T25: marker after [INST] was not ignored\n");
            return false;
        }
        std::vector<int> p_only_after(4000, 100);
        p_only_after[10] = kInst;
        p_only_after[3000] = kSysEnd;
        if (nc_head_split_pos(p_only_after.data(), (int)p_only_after.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 0) {
            std::fprintf(stderr, "FAIL T25: expected 0 when only marker is after [INST]\n");
            return false;
        }

        // Short head (< 2048 -> 0; == 2048 -> 2048).
        std::vector<int> p_short(3000, 100);
        p_short[2046] = kSysEnd;
        p_short[2100] = kInst;
        if (nc_head_split_pos(p_short.data(), (int)p_short.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 0) {
            std::fprintf(stderr, "FAIL T25: short head (2047) should return 0\n");
            return false;
        }
        std::vector<int> p_exact_min(3000, 100);
        p_exact_min[2047] = kSysEnd;
        p_exact_min[2100] = kInst;
        if (nc_head_split_pos(p_exact_min.data(), (int)p_exact_min.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 2048) {
            std::fprintf(stderr, "FAIL T25: exact min head (2048) mismatch\n");
            return false;
        }

        // Multiple of checkpoint_every in [head - 1024, head].
        std::vector<int> p_mult(30500, 100);
        p_mult[kCkptEvery - 1] = kToolsEnd;  // head == 28672
        p_mult[30000] = kInst;
        if (nc_head_split_pos(p_mult.data(), (int)p_mult.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 0) {
            std::fprintf(stderr, "FAIL T25: head on checkpoint_every multiple should return 0\n");
            return false;
        }
        std::fill(p_mult.begin(), p_mult.end(), 100);
        p_mult[kCkptEvery + 1024 - 1] = kToolsEnd;  // head == 29696 (28672 in [head - 1024, head])
        p_mult[30000] = kInst;
        if (nc_head_split_pos(p_mult.data(), (int)p_mult.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != 0) {
            std::fprintf(stderr, "FAIL T25: head within 1024 after multiple should return 0\n");
            return false;
        }
        std::fill(p_mult.begin(), p_mult.end(), 100);
        p_mult[kCkptEvery + 1025 - 1] = kToolsEnd;  // head == 29697 (1025 after multiple)
        p_mult[30000] = kInst;
        if (nc_head_split_pos(p_mult.data(), (int)p_mult.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != kCkptEvery + 1025) {
            std::fprintf(stderr, "FAIL T25: head 1025 after multiple should be kept\n");
            return false;
        }
        std::fill(p_mult.begin(), p_mult.end(), 100);
        p_mult[kCkptEvery - 2] = kToolsEnd;  // head == 28671 (before multiple)
        p_mult[30000] = kInst;
        if (nc_head_split_pos(p_mult.data(), (int)p_mult.size(), 0, kSysEnd, kToolsEnd, kInst, kCkptEvery, kMinHead) != kCkptEvery - 1) {
            std::fprintf(stderr, "FAIL T25: head before multiple should be kept\n");
            return false;
        }
    }

    // 2. Three splits in nc_build_prefill_slices.
    {
        const std::vector<NcImageSpan> no_imgs;
        const auto s3 = nc_build_prefill_slices(100, no_imgs, 0, 60, 99, 25);
        if (s3.size() != 4 ||
            s3[0].start_pos != 0  || s3[0].len != 25 || !s3[0].checkpoint_after ||
            s3[1].start_pos != 25 || s3[1].len != 35 || !s3[1].checkpoint_after ||
            s3[2].start_pos != 60 || s3[2].len != 39 || !s3[2].checkpoint_after ||
            s3[3].start_pos != 99 || s3[3].len != 1  ||  s3[3].checkpoint_after) {
            std::fprintf(stderr, "FAIL T25: three splits slice layout mismatch (size=%zu)\n", s3.size());
            return false;
        }
        const auto s3_dup = nc_build_prefill_slices(100, no_imgs, 0, 60, 99, 60);
        if (s3_dup.size() != 3 ||
            s3_dup[0].start_pos != 0  || s3_dup[0].len != 60 || !s3_dup[0].checkpoint_after ||
            s3_dup[1].start_pos != 60 || s3_dup[1].len != 39 || !s3_dup[1].checkpoint_after ||
            s3_dup[2].start_pos != 99 || s3_dup[2].len != 1  ||  s3_dup[2].checkpoint_after) {
            std::fprintf(stderr, "FAIL T25: duplicate third split mismatch (size=%zu)\n", s3_dup.size());
            return false;
        }
    }

    // 3. Drop rule keeps the head checkpoint even when it has the smallest hole.
    {
        const std::vector<int> pos = {2500, 2600, 28672, 40000, 50000};
        const std::vector<uint64_t> seq = {1, 2, 3, 4, 5};
        // Without protection, idx 0 has hole 2600 vs idx 1 hole 26172.
        if (nc_select_checkpoint_to_drop(pos, seq, 28672) != 0) {
            std::fprintf(stderr, "FAIL T25: baseline drop rule should pick idx 0\n");
            return false;
        }
        if (nc_select_checkpoint_to_drop(pos, seq, 28672, /*protected_idx=*/0) != 1) {
            std::fprintf(stderr, "FAIL T25: drop rule dropped protected head checkpoint\n");
            return false;
        }
        // Protected head must not count among the two newest others.
        const std::vector<int> pos_new = {1400, 1500, 2500, 3000};
        const std::vector<uint64_t> seq_new = {1, 2, 4, 3};
        if (nc_select_checkpoint_to_drop(pos_new, seq_new, 0, /*protected_idx=*/2) != 0) {
            std::fprintf(stderr, "FAIL T25: protected head counted among two newest others\n");
            return false;
        }
        // Limit 4 with head + checkpoint_every + 2 newest must still pick a drop candidate.
        const std::vector<int> pos4 = {2500, 28672, 35000, 40000};
        const std::vector<uint64_t> seq4 = {1, 2, 3, 4};
        if (nc_select_checkpoint_to_drop(pos4, seq4, 28672, /*protected_idx=*/0) != 2) {
            std::fprintf(stderr, "FAIL T25: size-4 list with head + checkpoint_every failed to drop\n");
            return false;
        }
    }

    // 4. SSD filter keeps only the later head checkpoint and still keeps two newest others.
    {
        SeatsTempDirGuard dir{make_seats_temp_dir("t25")};
        NcChatStoreConfig cfg;
        cfg.chat_dir = dir.path;
        cfg.fingerprint = "test_fp_25";
        cfg.ram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
        cfg.ssd_budget_bytes = 256ULL * 1024ULL * 1024ULL;
        cfg.checkpoint_every = kCkptEvery;
        cfg.min_tokens = 256;
        cfg.min_ssd_delta = 4096;
        cfg.min_seg_rows = 4096;
        cfg.quiet = true;

        NcChatStore store;
        std::string err;
        if (!store.init(cfg, err) || !store.ssd_active()) {
            std::fprintf(stderr, "FAIL T25: store init failed: %s\n", err.c_str());
            return false;
        }

        std::vector<int> toks = make_seq_tokens(5120, 7);
        toks[511] = kSysEnd;     // earlier head marker (pos 512)
        toks[1023] = kToolsEnd;  // later head marker before [INST] (pos 1024) - must be kept
        toks[1100] = kInst;      // first [INST]
        toks[2047] = kSysEnd;    // marker after [INST] (pos 2048) - must not hijack head
        toks[3071] = 1000;       // other #1 (newest-1)
        toks[5119] = 1001;       // other #2 (newest)

        NcChatSaveInput in;
        in.cur_pos = 5120;
        in.tokens = toks;
        in.new_trunk_seg = make_fake_segment(false, 0, 5120, 0x51);
        in.tail = make_fake_tail(5120, 5120, 0x51);
        in.checkpoints.push_back(make_fake_ckpt(512,  1, toks, 0x11));
        in.checkpoints.push_back(make_fake_ckpt(1024, 2, toks, 0x22));
        in.checkpoints.push_back(make_fake_ckpt(2048, 3, toks, 0x2a));
        in.checkpoints.push_back(make_fake_ckpt(3072, 4, toks, 0x33));
        in.checkpoints.push_back(make_fake_ckpt(5120, 5, toks, 0x44));
        in.force_ssd = true;
        const NcChatSaveResult r = store.save_chat(in);
        store.wait_for_writes();
        store.shutdown(5000);
        if (!r.saved) {
            std::fprintf(stderr, "FAIL T25: save_chat failed\n");
            return false;
        }

        // Reopen from SSD only to verify filter_ssd_checkpoints result.
        NcChatStore store2;
        if (!store2.init(cfg, err) || !store2.ssd_active()) {
            std::fprintf(stderr, "FAIL T25: store2 init failed: %s\n", err.c_str());
            return false;
        }
        const std::vector<int> pref_512(toks.begin(), toks.begin() + 512);
        const std::vector<int> pref_1024(toks.begin(), toks.begin() + 1024);
        const std::vector<int> pref_3072(toks.begin(), toks.begin() + 3072);
        if (store2.has_exact_prefix_checkpoint(pref_512)) {
            std::fprintf(stderr, "FAIL T25: earlier head marker (512) should have been filtered on SSD\n");
            store2.shutdown(5000);
            return false;
        }
        if (!store2.has_exact_prefix_checkpoint(pref_1024)) {
            std::fprintf(stderr, "FAIL T25: head checkpoint (1024) was dropped by SSD filter\n");
            store2.shutdown(5000);
            return false;
        }
        if (!store2.has_exact_prefix_checkpoint(pref_3072) || !store2.has_exact_prefix_checkpoint(toks)) {
            std::fprintf(stderr, "FAIL T25: two newest non-head checkpoints (3072, 5120) must be kept on SSD\n");
            store2.shutdown(5000);
            return false;
        }

        std::vector<int> diverged(toks.begin(), toks.begin() + 2000);
        diverged[1024] = toks[1024] + 1;
        const auto m = store2.find_best_match(diverged.data(), (int)diverged.size(), false);
        if (m.matched_pos != 1024) {
            std::fprintf(stderr, "FAIL T25: expected mid-chat SSD match at 1024, got %d\n", m.matched_pos);
            store2.shutdown(5000);
            return false;
        }
        store2.shutdown(5000);
    }

    return true;
}

bool test_42_crc64_same_in_every_path() {
    std::printf("[nc_seats_test] Test 42: Checksum is the same bit by bit, by table and with PCLMULQDQ...\n");
    using namespace strata::nemochonk::chat_store_detail;
    std::mt19937_64 rng(0x5EED123456789ABCULL);

    // Lengths 0..300 at offsets 0..7 (covering unaligned starts and all tail remainders).
    std::vector<uint8_t> small(320);
    for (auto& b : small) b = (uint8_t)(rng() & 0xFFu);
    for (size_t len = 0; len <= 300; ++len) {
        for (size_t off = 0; off < 8; ++off) {
            uint64_t ref = ~0ULL;  // bit by bit, straight from the polynomial
            for (size_t i = 0; i < len; ++i) {
                ref ^= small[off + i];
                for (int b = 0; b < 8; ++b) ref = (ref >> 1) ^ ((ref & 1) ? 0xC96C5795D7870F42ULL : 0ULL);
            }
            ref ^= ~0ULL;
            if (ref != crc64_ecma_table(small.data() + off, len)) return false;
            const uint64_t got = crc64_ecma(small.data() + off, len);
            if (ref != got) return false;
        }
    }

    // Large random buffers at aligned and odd offsets.
    const size_t big_sizes[] = {4096, 65537, 1000003, 4u * 1024u * 1024u + 19u};
    const size_t offsets[]   = {0, 1, 3, 7, 13, 15};
    std::vector<uint8_t> big(4u * 1024u * 1024u + 64u);
    for (size_t i = 0; i < big.size(); i += 8) {
        const uint64_t v = rng();
        const size_t n = (big.size() - i < 8) ? (big.size() - i) : 8;
        std::memcpy(big.data() + i, &v, n);
    }
    for (size_t sz : big_sizes) {
        for (size_t off : offsets) {
            const uint64_t ref = crc64_ecma_table(big.data() + off, sz);
            const uint64_t got = crc64_ecma(big.data() + off, sz);
            if (ref != got) return false;
        }
    }

    // Streaming update with mixed small and large odd-sized chunks.
    uint64_t state = 0xFFFFFFFFFFFFFFFFULL;
    const size_t stream_len = 200003;
    const size_t stream_off = 5;
    size_t pos = 0;
    const size_t chunks[] = {1, 7, 15, 16, 63, 64, 65, 127, 128, 129, 1021, 16387};
    size_t ci = 0;
    while (pos < stream_len) {
        const size_t take = std::min(chunks[ci % (sizeof(chunks) / sizeof(chunks[0]))], stream_len - pos);
        state = crc64_ecma_update(state, big.data() + stream_off + pos, take);
        pos += take;
        ++ci;
    }
    if ((state ^ 0xFFFFFFFFFFFFFFFFULL) != crc64_ecma_table(big.data() + stream_off, stream_len)) {
        return false;
    }
    return true;
}


bool test_43_prefill_budget_time_share_and_cap() {
    NcPrefillBudget b;
    const int step_chunk = 2048;

    // Initial cap is bounded around step_chunk / 3 (~682 rows).
    const int cap0 = b.long_cap(step_chunk);
    if (cap0 < 64 || cap0 > 700) {
        std::fprintf(stderr, "[test_43] unexpected initial long_cap=%d\n", cap0);
        return false;
    }
    if (b.long_paused(true) || b.long_paused(false)) {
        std::fprintf(stderr, "[test_43] budget should not start paused\n");
        return false;
    }

    // Simulate 6 long-read turns with fake pass time (240 + 0.42 * rows ms) and 12 ms decode steps.
    double read_ms_total = 0.0;
    double dec_ms_total = 0.0;
    for (int turn = 0; turn < 6; ++turn) {
        if (b.long_paused(true)) {
            std::fprintf(stderr, "[test_43] turn %d unexpectedly paused\n", turn);
            return false;
        }
        const int rows = b.long_cap(step_chunk);
        const double r_ms = 240.0 + 0.42 * (double)rows;
        b.on_long_read(rows, r_ms, step_chunk, /*has_writers=*/true);
        read_ms_total += r_ms;
        if (!b.long_paused(true)) {
            std::fprintf(stderr, "[test_43] turn %d did not pause long reads after %.1f ms pass\n", turn, r_ms);
            return false;
        }
        if (b.long_paused(false)) {
            std::fprintf(stderr, "[test_43] should not pause when no writers exist\n");
            return false;
        }
        int dec_steps = 0;
        while (b.long_paused(true)) {
            b.on_decode(12.0);
            dec_ms_total += 12.0;
            ++dec_steps;
            if (dec_steps > 200) {
                std::fprintf(stderr, "[test_43] decode debt did not drain\n");
                return false;
            }
        }
    }

    // Cap should converge near ~600 rows (~500 ms pass) and read share <= ~50%.
    const int tuned_cap = b.long_cap(step_chunk);
    if (tuned_cap < 550 || tuned_cap > 680) {
        std::fprintf(stderr, "[test_43] tuned_cap=%d out of expected [550, 680]\n", tuned_cap);
        return false;
    }
    const double read_frac = read_ms_total / (read_ms_total + dec_ms_total);
    if (read_frac > 0.51) {
        std::fprintf(stderr, "[test_43] read share too high: %.3f\n", read_frac);
        return false;
    }

    // Clearing writers drops debt immediately.
    b.on_long_read(600, 492.0, step_chunk, true);
    if (!b.long_paused(true)) return false;
    b.on_no_writers();
    if (b.long_paused(true)) return false;

    std::printf("PASS test_43_prefill_budget_time_share_and_cap (cap=%d, read_frac=%.3f)\n",
                tuned_cap, read_frac);
    return true;
}

bool test_44_image_prepare_queue_newest_wins_and_priority() {
    NcImageCache cache(64ull * 1024ull * 1024ull);
    std::mutex g_mu;
    std::condition_variable g_cv;
    bool release_first = false;
    bool first_entered = false;
    std::vector<uint8_t> order;

    auto make_bytes = [](uint8_t tag) { return std::vector<uint8_t>{tag, 1, 2, 3}; };
    auto hash_of = [](const std::vector<uint8_t>& v) { return nc_sha256(v.data(), v.size()); };

    NcImagePrepareQueue q(
        cache,
        [&](const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
            int& out_tokens, std::string& /*err*/, bool& /*bad_in*/) -> bool {
            const uint8_t tag = (raw_len > 0) ? raw[0] : 0;
            if (tag == 10) {
                std::unique_lock<std::mutex> lk(g_mu);
                first_entered = true;
                g_cv.notify_all();
                g_cv.wait(lk, [&]() { return release_first; });
            }
            {
                std::lock_guard<std::mutex> lk(g_mu);
                order.push_back(tag);
                g_cv.notify_all();
            }
            out_tokens = 4;
            out_bf16.assign(4 * 8, (uint16_t)tag);
            return true;
        },
        {},
        /*max_prepare_queue=*/2);

    bool full = false;
    const auto b10 = make_bytes(10);
    const auto b11 = make_bytes(11);
    const auto b12 = make_bytes(12);
    const auto b20 = make_bytes(20);
    const auto b30 = make_bytes(30);
    const auto b99 = make_bytes(99);

    if (!q.submit_prepare(hash_of(b10), "screen", b10, full) || full) return false;
    {
        std::unique_lock<std::mutex> lk(g_mu);
        g_cv.wait(lk, [&]() { return first_entered; });
    }

    // Newest-wins on stream "screen": b12 replaces waiting b11 in place.
    if (!q.submit_prepare(hash_of(b11), "screen", b11, full) || full) return false;
    if (!q.submit_prepare(hash_of(b12), "screen", b12, full) || full) return false;
    if (q.pending_prepare_count() != 1) {
        std::fprintf(stderr, "[test_44] expected 1 pending prepare after overwrite, got %zu\n",
                     q.pending_prepare_count());
        return false;
    }

    // Bounded queue (max=2): second stream fits, third stream rejected with out_full=true.
    if (!q.submit_prepare(hash_of(b20), "cam", b20, full) || full) return false;
    if (q.submit_prepare(hash_of(b30), "other", b30, full) || !full) {
        std::fprintf(stderr, "[test_44] expected queue full on 3rd distinct stream\n");
        return false;
    }

    // Chat-needed image preempts waiting prepared images b12 and b20.
    auto chat_task = q.submit_chat(hash_of(b99), b99);

    {
        std::lock_guard<std::mutex> lk(g_mu);
        release_first = true;
    }
    g_cv.notify_all();

    // Wait until all 4 encoded items (10, 99, 12, 20) finish.
    {
        std::unique_lock<std::mutex> lk(g_mu);
        g_cv.wait(lk, [&]() { return order.size() >= 4; });
    }
    q.stop();

    if (order.size() != 4 || order[0] != 10 || order[1] != 99 || order[2] != 12 || order[3] != 20) {
        std::fprintf(stderr, "[test_44] unexpected encode order:");
        for (uint8_t x : order) std::fprintf(stderr, " %u", (unsigned)x);
        std::fprintf(stderr, "\n");
        return false;
    }
    if (!chat_task->done || !chat_task->ok || !chat_task->img) return false;
    if (cache.find(hash_of(b11)) != nullptr) {
        std::fprintf(stderr, "[test_44] dropped frame b11 should not have been encoded\n");
        return false;
    }
    if (cache.find(hash_of(b12)) == nullptr) return false;

    std::printf("PASS test_44_image_prepare_queue_newest_wins_and_priority\n");
    return true;
}

bool test_45_pre_image_split() {
    constexpr int kEos = 2;
    constexpr int kInstEnd = 4;
    constexpr int kToolResEnd = 6;
    constexpr int kSysEnd = 18;
    constexpr int kAvailToolsEnd = 19;
    constexpr int kThink = 35;
    constexpr int kThinkEnd = 36;

    // Build prompt: [text..kEos at 29] [user text 30..34] [image 35..74 (40 toks)] [kInstEnd at 75] [kThink 76] [kThinkEnd 77]
    std::vector<int> prompt(78, 100);
    prompt[29] = kEos;
    for (int i = 35; i < 75; ++i) prompt[(size_t)i] = -500 - i;
    prompt[75] = kInstEnd;
    prompt[76] = kThink;
    prompt[77] = kThinkEnd;

    NcImageSpan sp;
    sp.start_pos = 35;
    sp.len = 40;
    std::vector<NcImageSpan> spans = {sp};

    const int split_pos = 76;  // right after [/INST], as nc_prefix_split_pos gives it
    const int pre_img = nc_pre_image_split_pos(prompt.data(), (int)prompt.size(), spans, 0,
                                               kEos, kInstEnd, kToolResEnd, kSysEnd, kAvailToolsEnd);
    if (pre_img != 30) {
        std::fprintf(stderr, "[test_45] unexpected pre_img split: %d (want 30)\n", pre_img);
        return false;
    }

    const auto slices = nc_build_prefill_slices((int)prompt.size(), spans, 0, split_pos, 0, 0, pre_img);
    bool has_pre_img_ckpt = false;
    bool has_post_inst_ckpt = false;
    for (const auto& s : slices) {
        if (s.start_pos + s.len == 30 && s.checkpoint_after) has_pre_img_ckpt = true;
        if (s.start_pos + s.len == split_pos && s.checkpoint_after) has_post_inst_ckpt = true;
    }
    if (!has_pre_img_ckpt || !has_post_inst_ckpt) {
        std::fprintf(stderr, "[test_45] missing checkpoint_after (pre_img=%d, post_inst=%d)\n",
                     (int)has_pre_img_ckpt, (int)has_post_inst_ckpt);
        return false;
    }

    std::printf("PASS test_45_pre_image_split\n");
    return true;
}

// The screen changed while (or after) a read-ahead read the old one: the real request must take over that slot
// from the save point before the picture, also in a young chat. Other chats must not get it.
static bool test_46_read_ahead_changed_picture_keeps_seat() {
    using V = std::vector<int>;
    auto cat = [](std::initializer_list<V> parts) { V v; for (const V& p : parts) v.insert(v.end(), p.begin(), p.end()); return v; };
    auto txt = [](int n, int base) { V v; for (int i = 0; i < n; ++i) v.push_back(base + i); return v; };
    auto pic = [](int id) { return V(30, -id); };                 // picture tokens are <= -2
    const V I = {kNcTokInstEnd}, E = {kNcTokEos}, R = {kNcTokToolResultsEnd}, tail = txt(2, 9000);
    const V q1 = cat({txt(40, 2000), I}), head = cat({q1, txt(3, 3000), E});
    const int h = (int)head.size();
    struct Shape { const char* name; V ra, real; std::vector<V> others; };
    const std::vector<Shape> shapes = {
        {"question", cat({head, txt(5, 4000), pic(70), txt(5, 5000), I, tail}), cat({head, txt(5, 4000), pic(80), txt(5, 5000), I, tail}),
         {cat({q1, tail}),                                                                 // same first question
          cat({q1, txt(3, 3500), E, txt(5, 4000), pic(80), txt(5, 5000), I, tail}),        // other reply
          cat({head, txt(5, 4500), pic(80), txt(5, 5000), I, tail}),                       // other second question
          cat({head, txt(5, 4500), I, tail})}},
        {"picture in second result", cat({head, txt(5, 4000), R, pic(70), R, tail}), cat({head, txt(5, 4000), R, pic(80), R, tail}),
         {cat({q1, txt(3, 3500), E, txt(5, 4000), R, pic(80), R, tail}), cat({head, txt(5, 4500), R, pic(80), R, tail})}},
        {"text only", cat({head, txt(20, 4000), I, tail}), cat({head, txt(20, 4000), I, tail, {77}}),
         {cat({head, txt(20, 4500), I, tail})}},
        {"two tool results", cat({head, txt(5, 4000), pic(70), R, txt(9, 6000), R, tail}), cat({head, txt(5, 4000), pic(80), R, txt(9, 6000), R, tail}),
         {cat({q1, txt(3, 3500), E, txt(5, 4000), pic(80), R, txt(9, 6000), R, tail})}},
    };
    for (const Shape& sh : shapes) {
        const int n = (int)sh.ra.size();
        auto cut = [&](int k) { return V(sh.ra.begin(), sh.ra.begin() + k); };
        // inside the first turn, at its end, after the reply, before the picture, inside it, before the last token, finished
        for (int pos : {30, 41, h, h + 3, h + 5, h + 15, n - 1, n}) {
            std::vector<V> ck = {cut(20)};
            for (int c : {41, h, n - 1}) if (c <= pos) ck.push_back(cut(c));
            auto ckpts = [&] { return ck; };
            NcSlotRouter router(2);
            router.mark_busy(0, 1000);
            router.mark_idle(0, pos, cut(pos), 1000, false, NcSlotRouter::read_ahead_turn_end(sh.ra, cut(pos)));
            router.set_checkpoints(0, ck);
            const int agr = NcSlotRouter::agreement(sh.ra, sh.real.data(), (int)sh.real.size());
            const int want = pos <= agr ? pos : h;                // all of it, or back to before the last turn
            const auto d = router.select_slot(sh.real.data(), (int)sh.real.size(), 2000);
            if (!NcSlotRouter::should_stop_read_ahead(sh.ra, cut(pos), ckpts, sh.real) || d.slot_id != 0 ||
                d.reason != NcRouteReason::PrefixMatch || d.matched_prefix != want) {
                std::fprintf(stderr, "[test_46] %s pos %d: real request got slot %d prefix %d (want 0, %d)\n",
                             sh.name, pos, d.slot_id, d.matched_prefix, want);
                return false;
            }
            for (size_t k = 0; k < sh.others.size(); ++k) {
                const V& o = sh.others[k];
                // Up to the last reply the slot may hold only what both chats share; then it is free to reuse.
                if (NcSlotRouter::should_stop_read_ahead(sh.ra, cut(pos), ckpts, o) ||
                    (pos > h && router.select_slot(o.data(), (int)o.size(), 2000).slot_id != 1)) {
                    std::fprintf(stderr, "[test_46] %s pos %d: other chat %zu took the slot\n", sh.name, pos, k);
                    return false;
                }
            }
        }
    }
    const V& ra = shapes[0].ra;
    // Late read-ahead of an older turn: the slot already holds more and keeps its own turn end.
    const V longer = cat({ra, txt(4, 7000), E, txt(4, 8000), I, tail});
    if (NcSlotRouter::read_ahead_turn_end(ra, longer) != (int)longer.size() - 2) return false;
    // Another question under the same system prompt does not stop a read-ahead inside its first turn.
    const V part(q1.begin(), q1.begin() + 30), other_q = cat({txt(35, 2000), txt(5, 100), I});
    if (NcSlotRouter::should_stop_read_ahead(q1, part, [&] { return std::vector<V>{part}; }, other_q)) {
        std::fprintf(stderr, "[test_46] wrong stop rule for a first turn\n");
        return false;
    }
    std::printf("PASS test_46_read_ahead_changed_picture_keeps_seat\n");
    return true;
}

}  // namespace

// The tool list must read exactly like the model's chat template: "type" first, then name, description, parameters,
// the client's own key order inside parameters, ", " and ": " as separators, other keys dropped.
static bool test_47_tools_prompt_text() {
    const std::string req =
        "[{\"function\":{\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{\"unit\":{\"type\":\"string\","
        "\"enum\":[\"C\",\"F\"]},\"city\":{\"type\":\"string\",\"description\":\"Stadt \xC3\xBC\"},\"max\":{\"maximum\":0.1234567891}},"
        "\"required\":[\"city\"]},\"name\":\"get_weather\"},\"type\":\"function\"},{\"type\":\"function\",\"function\":{\"name\":\"now\"}}]";
    const std::string want =
        "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"unit\": {\"type\": \"string\", \"enum\": [\"C\", \"F\"]}, \"city\": {\"type\": \"string\", "
        "\"description\": \"Stadt \xC3\xBC\"}, \"max\": {\"maximum\": 0.1234567891}}, \"required\": [\"city\"]}}}, "
        "{\"type\": \"function\", \"function\": {\"name\": \"now\", \"description\": \"\", \"parameters\": {}}}]";
    http_detail::JVal v;
    http_detail::JParser parser{req, 0};
    const std::string got = parser.parse_value(v) ? http_detail::tools_prompt_json(v) : "(parse failed)";
    if (got != want) { std::fprintf(stderr, "FAIL T47:\n got %s\nwant %s\n", got.c_str(), want.c_str()); return false; }
    std::printf("[nc_seats_test] Test 47: tool list text equals the chat template... PASS\n");
    return true;
}

static bool test_48_tool_args_repair_and_request_seed() {
    using namespace http_detail;
    struct { const char* in; const char* out; } cases[] = {
        {R"({"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"}, {"phase": "Test", "items": ["Run"}]})",
         R"({"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"]}, {"phase": "Test", "items": ["Run"]}]})"},
        {R"({"a": ["q\"}", 1 })", R"({"a": ["q\"}", 1 ]})"},
        // valid already: untouched, spaces included
        {R"({"a": [[1, 2]], "b": "[" } )", R"({"a": [[1, 2]], "b": "[" } )"},
        // not this mistake, or ambiguous: untouched
        {R"({"list": ["a", "b"}, "op": "init"})", R"({"list": ["a", "b"}, "op": "init"})"},
        {R"({"list": [[1, 2]})", R"({"list": [[1, 2]})"},
        {R"({"list": ["a", {"b": 1)", R"({"list": ["a", {"b": 1)"},
        {R"({"op": "init"])", R"({"op": "init"])"},
        {R"({"list": ["a",})", R"({"list": ["a",})"},
        {R"(["a"})", R"(["a"})"},
        {"not json", "not json"},
    };
    bool ok = true;
    for (const auto& c : cases) {
        const std::string got = close_open_lists(c.in);
        if (got != c.out) { std::printf("  close_open_lists(%s)\n    got  %s\n    want %s\n", c.in, got.c_str(), c.out); ok = false; }
    }
    const std::string open_list = R"({"items": ["x", "y"})";
    ok = ok && finish_tool_args(open_list, false) == R"({"items": ["x", "y"]})" && finish_tool_args(open_list, true) == open_list &&
         finish_tool_args("", false) == "{}" && finish_tool_args("", true) == "{}";
    JVal num, null;
    num.type = JVal::Num;
    num.n = 7;
    ok = ok && request_seed(&num, 5) == 7 && request_seed(&num, std::nullopt) == 7;
    ok = ok && request_seed(nullptr, 5) == 5 && request_seed(&null, 5) == 5;
    ok = ok && request_seed(nullptr, std::nullopt) != request_seed(nullptr, std::nullopt);
    std::printf("[%s] test_48 tool arguments repair and request seed\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    ok = test_1_new_chat_shared_29k_prefix_uses_empty_slot() && ok;
    ok = test_2_young_chats_do_not_share_slot() && ok;
    ok = test_3_matched_prefix_is_real_reuse_between_checkpoints() && ok;
    ok = test_4_waiting_rules() && ok;
    ok = test_5_pictures_stay_in_own_messages() && ok;
    ok = test_6_swapped_or_reordered_picture_stops_reuse() && ok;
    ok = test_8_image_cache_single_flight_and_lru_limit() && ok;
    ok = test_9_lazy_encode_small_cache_5_plus_1() && ok;
    ok = test_10_pipeline_steady_loop_drain_counts() && ok;
    ok = test_11_probed_image_size_normalization() && ok;
    ok = test_12_single_flight_follower_bad_input() && ok;
    ok = test_13_seat_queue_version_cached_own_slot() && ok;
    ok = test_26_think_limit_off() && ok;
    ok = test_27_think_limit_self_stop_before_and_after_nudge() && ok;
    ok = test_28_think_limit_end_forced() && ok;
    ok = test_29_think_limit_second_block_fresh_count() && ok;
    ok = test_30_think_limit_wait_safe_and_cap_200() && ok;
    ok = test_31_think_limit_wait_utf8_after_200() && ok;
    ok = test_32_think_limit_think_end_during_forced_nudge() && ok;
    ok = test_33_think_limit_budget_1() && ok;
    ok = test_34_think_limit_nudge_ge_budget() && ok;
    ok = test_35_think_limit_formatting_and_variants() && ok;
    ok = test_36_think_limit_safe_points() && ok;
    ok = test_37_think_limit_reminder_not_counted() && ok;
    ok = test_38_think_limit_end_wins_over_reminders() && ok;
    ok = test_39_think_limit_revisit_stages() && ok;
    ok = test_40_think_limit_revisit_sentence_start_and_split() && ok;
    ok = test_41_think_limit_revisit_without_budget() && ok;
    ok = test_14_checkpoint_drop_rule() && ok;
    ok = test_15_chat_store_incremental_sharing_and_branch() && ok;
    ok = test_16_chat_store_budgets_and_eviction() && ok;
    ok = test_17_chat_store_restart_corrupt_lock_deadline() && ok;
    ok = test_18_chat_store_clamped_segment_ref() && ok;
    ok = test_19_chat_store_ram_budget_no_over_evict() && ok;
    ok = test_20_chat_store_overlapping_writes_same_chat() && ok;
    ok = test_21_chat_store_find_during_write() && ok;
    ok = test_22_chat_store_ram_evict_keeps_ssd_copy() && ok;
    ok = test_23_chat_store_ssd_evict_keeps_ram_pinned_parts() && ok;
    ok = test_24_prefill_slices_two_splits() && ok;
    ok = test_25_head_checkpoint() && ok;
    ok = test_42_crc64_same_in_every_path() && ok;
    ok = test_43_prefill_budget_time_share_and_cap() && ok;
    ok = test_44_image_prepare_queue_newest_wins_and_priority() && ok;
    ok = test_45_pre_image_split() && ok;
    ok = test_46_read_ahead_changed_picture_keeps_seat() && ok;
    ok = test_47_tools_prompt_text() && ok;
    ok = test_48_tool_args_repair_and_request_seed() && ok;
    if (!ok) {
        std::fprintf(stderr, "[nc_seats_test] FAILED\n");
        return 1;
    }
    std::printf("[nc_seats_test] ALL SEATS TESTS PASSED\n");
    return 0;
}
