// kv_kvarn_session_test.cpp - end-to-end tests for KVarN conversation-cache parking/restore,
// compaction prefix restore, direct slot KV copy, and SAVE/RESTORE session files at k5v5, k6v5 and k5v6.
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

struct OwnedQsa {
    void* arena = nullptr;
    strata::core::QsaState st{};
    ~OwnedQsa() {
        if (st.host_step) cudaFreeHost(st.host_step);
        if (st.host_pos) cudaFreeHost(st.host_pos);
        if (arena) cudaFree(arena);
    }
};

bool init_qsa(OwnedQsa& o, const strata::core::ModelGeometry& g, int64_t max_cells, int k_bits, int v_bits,
              int64_t kv_resident, const strata::core::QsaState* share_rope = nullptr) {
    strata::core::qsa_set_kv_int8(false);
    strata::core::qsa_set_kv_q4(false);
    strata::core::qsa_set_kv_hybrid(false);
    strata::core::qsa_set_kv_kvarn(true, k_bits, v_bits);
    strata::core::qsa_set_kv_resident(kv_resident);
    const bool with_rope = (share_rope == nullptr);
    const uint64_t bytes = strata::core::qsa_state_bytes(g, max_cells, with_rope, 0);
    if (cudaMalloc(&o.arena, (size_t) bytes) != cudaSuccess) return false;
    const uint64_t used = strata::core::qsa_state_init(g, max_cells, o.arena, o.st, share_rope, 0);
    if (used == 0 || used > bytes) {
        std::fprintf(stderr, "FAIL: qsa_state_init used %llu B > allocated %llu B (with_rope=%d)\n",
                     (unsigned long long) used, (unsigned long long) bytes, with_rope ? 1 : 0);
        return false;
    }
    strata::core::qsa_state_zero(o.st, g, nullptr);
    return cudaDeviceSynchronize() == cudaSuccess;
}

void append_tokens(const strata::core::QsaState& st, const strata::kernels::QsaShapes& s,
                   const float* d_k, const float* d_v, int64_t pos0, int64_t n) {
    using namespace strata::kernels;
    const KvarnBlockPtrs vram = strata::core::qsa_kvarn_vram(st);
    const KvarnBlockPtrs host = st.kv_mode == 1 ? kv_kvarn_ptrs(st.host) : KvarnBlockPtrs{};
    kv_kvarn_append_batch(vram, st.kvarn_grp_meta, st.k_kvarn_stage, st.v_kvarn_stage, st.kvarn_meta,
                          st.page_table, pos0, n, d_k, d_v, st.kv_kvarn_k_bits, st.kv_kvarn_v_bits,
                          s, nullptr, host);
}

std::vector<float> run_decode(const strata::core::QsaState& st, const strata::core::ModelGeometry& g,
                              const strata::kernels::QsaShapes& s, const float* d_q, int64_t n_cells) {
    using namespace strata::kernels;
    const int64_t cap = ((n_cells + 63) / 64) * 64;
    std::vector<int32_t> h_ids((size_t) cap, -1);
    for (int64_t i = 0; i < n_cells; ++i) h_ids[(size_t) i] = (int32_t) i;
    int32_t h_step[kStepCount] = {};
    h_step[kStepWidth] = (int32_t) n_cells;
    int32_t *d_ids = nullptr, *d_step = nullptr;
    float *d_scr = nullptr, *d_out = nullptr;
    const size_t scr_f = (size_t) qsa_decode_attn_scratch_floats(cap, s);
    const size_t out_n = (size_t) s.n_head * (size_t) s.head_dim;
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_step, sizeof(h_step));
    cudaMalloc(&d_scr, scr_f * sizeof(float));
    cudaMalloc(&d_out, out_n * sizeof(float));
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice);
    if (st.kv_mode == 1) strata::core::qsa_kv_resolve(st, g, d_ids, d_step, 1, cap, nullptr);
    qsa_decode_attn_batch(d_q, strata::core::qsa_attn_pools(st), d_ids, d_step, cap, s, d_scr, d_out, 1, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> out(out_n);
    cudaMemcpy(out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_ids); cudaFree(d_step); cudaFree(d_scr); cudaFree(d_out);
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        const float d = std::abs(a[i] - b[i]);
        if (!(d <= m)) m = std::isnan(d) ? INFINITY : d;
    }
    return m;
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            e = 113;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | (e << 23) | (m << 13);
        } else {
            u = s;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

double vec_cos(const std::vector<float>& a, const std::vector<float>& b, bool& all_finite) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        all_finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

struct StageMetrics { double cos = 0.0; double rms = 1e9; bool finite = true; };
StageMetrics stage_slot_metrics(const uint16_t* d_got, const uint16_t* d_ref, int slot, int64_t n_tok, size_t kv_stride) {
    const size_t n = (size_t) n_tok * kv_stride;
    const size_t off = (size_t) slot * (size_t) strata::kernels::KVARN_GROUP * kv_stride;
    std::vector<uint16_t> hg(n), hr(n);
    cudaMemcpy(hg.data(), d_got + off, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hr.data(), d_ref + off, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0;
    StageMetrics m{};
    for (size_t i = 0; i < n; ++i) {
        const float a = f16_to_f32(hr[i]), b = f16_to_f32(hg[i]);
        m.finite &= std::isfinite(a) && std::isfinite(b);
        dot += (double) a * (double) b; na += (double) a * (double) a; nb += (double) b * (double) b;
        const double d = (double) a - (double) b; sq += d * d;
    }
    m.cos = dot / (std::sqrt(na * nb) + 1e-12);
    m.rms = std::sqrt(sq / (double) std::max<size_t>(1, n));
    return m;
}

bool test_config(int k_bits, int v_bits, int64_t kv_resident) {
    using namespace strata::core;
    using namespace strata::kernels;
    const QsaShapes s = qsa_real_shapes();
    ModelGeometry g{};
    g.n_head = s.n_head;
    g.n_head_kv = s.n_head_kv;
    g.head_dim = s.head_dim;
    g.idx_key_dim = s.idx_dim;

    const int64_t max_cells = kv_resident > 0 ? 4608 : 2048;
    const int64_t total_tok = 650;      // groups 0..4 sealed, 10 tokens in live tail group 5
    const int64_t prefix_tok = 384;     // 128-aligned compaction prefix (sink + sealed groups 1..2)
    const int64_t cont_tok = 132;       // continuation past compaction prefix (384..515)
    const int64_t open_pre = 645;       // open-group prefix inside group 5 (exact FP16 in stage)
    const int64_t sealed_unaligned = 300; // unaligned prefix inside evicted sealed group 2 (Subcase 3b unseal)

    OwnedQsa orig, parked_dst, copy_dst, prefix_ref, prefix_dst, file_dst, open_ref, open_dst, unseal_dst,
             unseal_ref, slot_long, slot_short, turn_long_dst, turn_short_dst, g1_live, g1_ref, tags_m1;
    if (!init_qsa(orig, g, max_cells, k_bits, v_bits, kv_resident) ||
        !init_qsa(parked_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(copy_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(prefix_ref, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(prefix_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(file_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(open_ref, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(open_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(unseal_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(unseal_ref, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(slot_long, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(slot_short, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(turn_long_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(turn_short_dst, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(g1_live, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(g1_ref, g, max_cells, k_bits, v_bits, kv_resident, &orig.st) ||
        !init_qsa(tags_m1, g, max_cells, k_bits, v_bits, kv_resident, &orig.st)) {
        std::fprintf(stderr, "FAIL: init_qsa failed (k%dv%d res=%lld)\n", k_bits, v_bits, (long long) kv_resident);
        return false;
    }
    if ((kv_resident > 0) != (orig.st.kv_mode == 1)) {
        std::fprintf(stderr, "FAIL: expected kv_mode=%d got %d\n", kv_resident > 0 ? 1 : 0, orig.st.kv_mode);
        return false;
    }

    std::mt19937 rng(20261216 + k_bits * 101 + v_bits * 13 + (int) kv_resident);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const size_t kv_stride = (size_t) s.n_head_kv * (size_t) s.head_dim;
    std::vector<float> hk((size_t) total_tok * kv_stride), hv((size_t) total_tok * kv_stride);
    std::vector<float> hk2((size_t) cont_tok * kv_stride), hv2((size_t) cont_tok * kv_stride);
    std::vector<float> hq((size_t) s.n_head * (size_t) s.head_dim);
    for (float& x : hk) x = dist(rng);
    for (float& x : hv) x = dist(rng);
    for (float& x : hk2) x = dist(rng);
    for (float& x : hv2) x = dist(rng);
    for (float& x : hq) x = dist(rng);

    float *dk = nullptr, *dv = nullptr, *dk2 = nullptr, *dv2 = nullptr, *dq = nullptr;
    cudaMalloc(&dk, hk.size() * sizeof(float));
    cudaMalloc(&dv, hv.size() * sizeof(float));
    cudaMalloc(&dk2, hk2.size() * sizeof(float));
    cudaMalloc(&dv2, hv2.size() * sizeof(float));
    cudaMalloc(&dq, hq.size() * sizeof(float));
    cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk2, hk2.data(), hk2.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv2, hv2.data(), hv2.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);

    append_tokens(orig.st, s, dk, dv, 0, total_tok);
    append_tokens(prefix_ref.st, s, dk, dv, 0, prefix_tok);
    // Match a never-parked checkpoint rewind at prefix_tok (sealed groups 1..2, exact sink group 0).
    qsa_kv_kvarn_rewind(prefix_ref.st, prefix_tok, nullptr);
    cudaDeviceSynchronize();

    const std::vector<float> ref_full = run_decode(orig.st, g, s, dq, total_tok);
    const std::vector<float> ref_pre = run_decode(prefix_ref.st, g, s, dq, prefix_tok);
    std::string err;

    // 1. Park -> restore -> verify bit-identical decode (including live unsealed tail)
    ConversationKv img;
    uint64_t fp = 0;
    if (!conversation_kv_save(img, orig.st, g, total_tok, true, err) ||
        !conversation_kv_restore(img, parked_dst.st, g, total_tok, true, err) ||
        !conversation_kv_verify(img, parked_dst.st, g, total_tok, true, fp, err)) {
        std::fprintf(stderr, "FAIL: park/restore/verify failed: %s\n", err.c_str());
        return false;
    }
    const float diff_park = max_abs_diff(ref_full, run_decode(parked_dst.st, g, s, dq, total_tok));

    // 2. Direct slot copy (conversation_kv_copy)
    if (!conversation_kv_copy(orig.st, copy_dst.st, g, total_tok, true, err, false)) {
        std::fprintf(stderr, "FAIL: conversation_kv_copy failed: %s\n", err.c_str());
        return false;
    }
    const float diff_copy = max_abs_diff(ref_full, run_decode(copy_dst.st, g, s, dq, total_tok));

    // 3. Compaction prefix restore (upto = 384 < 650), plus append continuation 384..515
    if (!conversation_kv_restore_prefix(img, prefix_dst.st, g, total_tok, prefix_tok, true, err)) {
        std::fprintf(stderr, "FAIL: conversation_kv_restore_prefix failed: %s\n", err.c_str());
        return false;
    }
    const float diff_pre = max_abs_diff(ref_pre, run_decode(prefix_dst.st, g, s, dq, prefix_tok));
    append_tokens(prefix_ref.st, s, dk2, dv2, prefix_tok, cont_tok);
    append_tokens(prefix_dst.st, s, dk2, dv2, prefix_tok, cont_tok);
    cudaDeviceSynchronize();
    const float diff_cont = max_abs_diff(run_decode(prefix_ref.st, g, s, dq, prefix_tok + cont_tok),
                                         run_decode(prefix_dst.st, g, s, dq, prefix_tok + cont_tok));

    // 3b. Item C: open-group exact rewind (both parked prefix restore and in-slot rewind) keeps exact FP16 tokens.
    append_tokens(open_ref.st, s, dk, dv, 0, open_pre);
    cudaDeviceSynchronize();
    const std::vector<float> ref_open = run_decode(open_ref.st, g, s, dq, open_pre);
    if (!conversation_kv_restore_prefix(img, open_dst.st, g, total_tok, open_pre, true, err)) {
        std::fprintf(stderr, "FAIL: open-group prefix restore failed: %s\n", err.c_str());
        return false;
    }
    const float diff_open_park = max_abs_diff(ref_open, run_decode(open_dst.st, g, s, dq, open_pre));
    // In-slot open-group rewind on copy_dst (which currently holds 650 tokens) back to 645:
    qsa_kv_kvarn_rewind(copy_dst.st, open_pre, nullptr);
    cudaDeviceSynchronize();
    const float diff_open_slot = max_abs_diff(ref_open, run_decode(copy_dst.st, g, s, dq, open_pre));
    // Continue past the 768 group boundary from both open_ref, parked open_dst, and in-slot rewound copy_dst:
    append_tokens(open_ref.st, s, dk2, dv2, open_pre, cont_tok);
    append_tokens(open_dst.st, s, dk2, dv2, open_pre, cont_tok);
    append_tokens(copy_dst.st, s, dk2, dv2, open_pre, cont_tok);
    cudaDeviceSynchronize();
    const std::vector<float> ref_open_cont = run_decode(open_ref.st, g, s, dq, open_pre + cont_tok);
    const float diff_open_park_cont = max_abs_diff(ref_open_cont, run_decode(open_dst.st, g, s, dq, open_pre + cont_tok));
    const float diff_open_slot_cont = max_abs_diff(ref_open_cont, run_decode(copy_dst.st, g, s, dq, open_pre + cont_tok));

    // 3c. Item C (Subcase 3b): unaligned prefix restore into evicted sealed group 2 (300 < 650) unseals cleanly.
    if (!conversation_kv_restore_prefix(img, unseal_dst.st, g, total_tok, sealed_unaligned, true, err)) {
        std::fprintf(stderr, "FAIL: unaligned sealed-group prefix restore failed: %s\n", err.c_str());
        return false;
    }
    append_tokens(unseal_ref.st, s, dk, dv, 0, sealed_unaligned);
    cudaDeviceSynchronize();
    // Direct stage-slot check on the 44 unsealed tokens (256..299, slot(2)=2) vs exact FP16 in unseal_ref:
    // measured on unit-Gaussian tiles: 5-bit cos ~0.9989 / rms ~0.047, 6-bit cos ~0.9997 / rms ~0.024.
    // Tightened bounds reject a 1-bit regression (5-bit fails 6-bit; 4-bit fails 5-bit) while keeping ~1.6x margin.
    const double k_cos_min = (k_bits >= 6) ? 0.9993 : 0.9975;
    const double k_rms_max = (k_bits >= 6) ? 0.038  : 0.075;
    const double v_cos_min = (v_bits >= 6) ? 0.9993 : 0.9975;
    const double v_rms_max = (v_bits >= 6) ? 0.038  : 0.075;
    const StageMetrics u3c_k = stage_slot_metrics(unseal_dst.st.k_kvarn_stage, unseal_ref.st.k_kvarn_stage, 2, 44, kv_stride);
    const StageMetrics u3c_v = stage_slot_metrics(unseal_dst.st.v_kvarn_stage, unseal_ref.st.v_kvarn_stage, 2, 44, kv_stride);
    const std::vector<float> ref_unseal = run_decode(unseal_ref.st, g, s, dq, sealed_unaligned);
    const std::vector<float> out_unseal = run_decode(unseal_dst.st, g, s, dq, sealed_unaligned);
    append_tokens(unseal_ref.st, s, dk2, dv2, sealed_unaligned, cont_tok);
    append_tokens(unseal_dst.st, s, dk2, dv2, sealed_unaligned, cont_tok);
    cudaDeviceSynchronize();
    const std::vector<float> ref_unseal_cont = run_decode(unseal_ref.st, g, s, dq, sealed_unaligned + cont_tok);
    const std::vector<float> out_unseal_cont = run_decode(unseal_dst.st, g, s, dq, sealed_unaligned + cont_tok);
    bool unseal_fin = u3c_k.finite && u3c_v.finite;
    const double unseal_cos = vec_cos(ref_unseal, out_unseal, unseal_fin);
    const double unseal_cont_cos = vec_cos(ref_unseal_cont, out_unseal_cont, unseal_fin);
    const bool unseal_ok = unseal_fin &&
                           u3c_k.cos > k_cos_min && u3c_k.rms < k_rms_max &&
                           u3c_v.cos > v_cos_min && u3c_v.rms < v_rms_max &&
                           unseal_cos > 0.9980 && unseal_cont_cos > 0.9980;
    if (!unseal_ok) {
        std::fprintf(stderr, "FAIL: 3c unseal bound failed (k_cos=%.5f k_rms=%.4f v_cos=%.5f v_rms=%.4f "
                             "dec_cos=%.5f cont_cos=%.5f fin=%d)\n",
                     u3c_k.cos, u3c_k.rms, u3c_v.cos, u3c_v.rms, unseal_cos, unseal_cont_cos, unseal_fin ? 1 : 0);
        return false;
    }
    // Out-of-range prefix restore must still be refused.
    std::string oob_err;
    const bool oob_refused = !conversation_kv_restore_prefix(img, prefix_dst.st, g, total_tok, total_tok + 1, true, oob_err);

    // 3d. Shared turn-checkpoint finder (qsa_find_turn_checkpoint, called by generate.cpp) + end-to-end GPU
    // save/restore/rewind/unseal/append/decode at non-128 turn boundary 645 (does not execute run_serve's full loop).
    const int64_t kTurnTok = 151644, kTailRoleTok = 999;
    std::vector<int64_t> prompt_ids((size_t) total_tok, 7);
    prompt_ids[100] = kTurnTok;
    prompt_ids[(size_t) open_pre] = kTurnTok;   // 645 (non-128, 5 tokens before prompt end 650)
    std::vector<int64_t> prompt_ids_tail = prompt_ids;
    prompt_ids_tail[641] = kTurnTok;
    prompt_ids_tail[642] = kTailRoleTok;        // #458: trailing effort turn -> finder must back up to 641
    const int64_t turn_at = qsa_find_turn_checkpoint(prompt_ids.data(), total_tok, 0, kTurnTok, -1);
    const int64_t tail_turn_at = qsa_find_turn_checkpoint(prompt_ids_tail.data(), total_tok, 0, kTurnTok, kTailRoleTok);
    // F3: cover not-found (-1), invalid inputs, from at/after last turn, tail-role without backup, and from > 0.
    const std::vector<int64_t> no_turn_ids(64, 7);
    std::vector<int64_t> single_tail_ids(64, 7);
    single_tail_ids[40] = kTurnTok;
    single_tail_ids[41] = kTailRoleTok;
    const bool ck_edges_ok =
        (qsa_find_turn_checkpoint(no_turn_ids.data(), 64, 0, kTurnTok, kTailRoleTok) == -1) &&
        (qsa_find_turn_checkpoint((const int64_t*) nullptr, 64, 0, kTurnTok, -1) == -1) &&
        (qsa_find_turn_checkpoint(prompt_ids.data(), 0, 0, kTurnTok, -1) == -1) &&
        (qsa_find_turn_checkpoint(prompt_ids.data(), total_tok, 0, -1, -1) == -1) &&
        (qsa_find_turn_checkpoint(prompt_ids.data(), total_tok, open_pre, kTurnTok, -1) == -1) &&
        (qsa_find_turn_checkpoint(prompt_ids.data(), total_tok, open_pre + 1, kTurnTok, -1) == -1) &&
        (qsa_find_turn_checkpoint(single_tail_ids.data(), 64, 0, kTurnTok, kTailRoleTok) == 40) &&
        (qsa_find_turn_checkpoint(prompt_ids.data(), total_tok, 0, kTurnTok, kTailRoleTok) == open_pre) &&
        (qsa_find_turn_checkpoint(prompt_ids.data(), total_tok, 100, kTurnTok, -1) == open_pre) &&
        (qsa_find_turn_checkpoint(prompt_ids_tail.data(), total_tok, 640, kTurnTok, kTailRoleTok) == 641) &&
        (qsa_find_turn_checkpoint(prompt_ids_tail.data(), total_tok, 641, kTurnTok, kTailRoleTok) == open_pre);
    const bool ck_policy_ok = (turn_at == open_pre) && (tail_turn_at == 641) && ck_edges_ok && qsa_kv_checkpoint_allowed(turn_at);
    std::vector<int64_t> slot_checks;
    if (qsa_kv_checkpoint_allowed(prefix_tok)) slot_checks.push_back(prefix_tok);   // periodic 384
    if (turn_at > 0) slot_checks.push_back(turn_at);                                // turn checkpoint 645
    if (!conversation_kv_copy(orig.st, slot_long.st, g, total_tok, true, err, false) ||
        !conversation_kv_copy(orig.st, slot_short.st, g, total_tok, true, err, false)) {
        std::fprintf(stderr, "FAIL: slot admission copy failed: %s\n", err.c_str());
        return false;
    }
    // Long reply (512 tokens, 650..1161) seals and evicts group 5 from the 3-slot stage ring; short reply (20 tokens) keeps it.
    const int64_t reply_long = 512, reply_short = 20;
    append_tokens(slot_long.st, s, dk, dv, total_tok, reply_long);
    append_tokens(slot_short.st, s, dk, dv, total_tok, reply_short);
    cudaDeviceSynchronize();
    // Repeated identical 650-token prompt: slot live length (> 649) cannot be reused directly, so reuse must pick turn_at=645.
    int64_t reused = 0;
    for (int64_t ck_len : slot_checks)
        if (ck_len <= total_tok - 1 && ck_len > reused) reused = ck_len;
    const int64_t fresh = total_tok - reused;
    const bool turn_pick_ok = (reused == turn_at) && (fresh == total_tok - turn_at);
    // copy_from_slot path on the 512-token slot (evicted group 5 -> unseal 640..644) + append 5 fresh tokens 645..649:
    ConversationKv turn_long_img, turn_short_img;
    if (!conversation_kv_save(turn_long_img, slot_long.st, g, reused, true, err) ||
        !conversation_kv_restore(turn_long_img, turn_long_dst.st, g, reused, true, err) ||
        !conversation_kv_save(turn_short_img, slot_short.st, g, reused, true, err) ||
        !conversation_kv_restore(turn_short_img, turn_short_dst.st, g, reused, true, err)) {
        std::fprintf(stderr, "FAIL: slot turn-checkpoint copy_from_slot failed: %s\n", err.c_str());
        return false;
    }
    qsa_kv_kvarn_rewind(turn_long_dst.st, reused, nullptr);
    qsa_kv_kvarn_rewind(turn_short_dst.st, reused, nullptr);
    cudaDeviceSynchronize();
    // Direct stage-slot check on the 5 unsealed tokens (640..644, slot(5)=2) before appending 645..649:
    // catches even 1 zeroed token (cos drops from ~0.998 to ~0.894, rms jumps to ~0.45).
    const StageMetrics u3d_k = stage_slot_metrics(turn_long_dst.st.k_kvarn_stage, orig.st.k_kvarn_stage, 2, 5, kv_stride);
    const StageMetrics u3d_v = stage_slot_metrics(turn_long_dst.st.v_kvarn_stage, orig.st.v_kvarn_stage, 2, 5, kv_stride);
    append_tokens(turn_long_dst.st, s, dk + (size_t) reused * kv_stride, dv + (size_t) reused * kv_stride, reused, fresh);
    append_tokens(turn_short_dst.st, s, dk + (size_t) reused * kv_stride, dv + (size_t) reused * kv_stride, reused, fresh);
    cudaDeviceSynchronize();
    const std::vector<float> out_turn_long = run_decode(turn_long_dst.st, g, s, dq, total_tok);
    const std::vector<float> out_turn_short = run_decode(turn_short_dst.st, g, s, dq, total_tok);
    bool turn_long_finite = u3d_k.finite && u3d_v.finite;
    const double turn_long_cos = vec_cos(ref_full, out_turn_long, turn_long_finite);
    const float diff_turn_short = max_abs_diff(ref_full, out_turn_short);
    // Continue past group-5 seal boundary (768) from the unsealed turn-checkpoint slot:
    append_tokens(turn_long_dst.st, s, dk2, dv2, total_tok, cont_tok);
    cudaDeviceSynchronize();
    const std::vector<float> out_turn_long_cont = run_decode(turn_long_dst.st, g, s, dq, total_tok + cont_tok);
    for (float x : out_turn_long_cont) turn_long_finite &= std::isfinite(x);
    const bool turn_ckpt_ok = ck_policy_ok && turn_pick_ok && turn_long_finite &&
                              u3d_k.cos > k_cos_min && u3d_k.rms < k_rms_max &&
                              u3d_v.cos > v_cos_min && u3d_v.rms < v_rms_max &&
                              turn_long_cos > 0.9992 && diff_turn_short == 0.0f;
    if (!turn_ckpt_ok) {
        std::fprintf(stderr, "FAIL: non-128 slot turn checkpoint check failed "
                             "(policy=%d pick=%d reused=%lld cos=%.6f stg_k=%.5f/%.4f stg_v=%.5f/%.4f short_diff=%.3g finite=%d)\n",
                     ck_policy_ok ? 1 : 0, turn_pick_ok ? 1 : 0, (long long) reused, turn_long_cos,
                     u3d_k.cos, u3d_k.rms, u3d_v.cos, u3d_v.rms, diff_turn_short, turn_long_finite ? 1 : 0);
        return false;
    }

    // 3e. N4: (a) unaligned rewind at g_u == 1 with an exact stage (300 -> 180: g=1 sealed + g=2 in slot 2) keeps slot 1 exact and clears slot 2;
    //         (b) unaligned rewind (300) on a state whose stage tags are already -1 from an earlier aligned rewind (384).
    const int64_t g1_full = 300, g1_upto = 180, g1_ext = 100;
    append_tokens(g1_live.st, s, dk, dv, 0, g1_full);
    append_tokens(g1_ref.st, s, dk, dv, 0, g1_upto);
    cudaDeviceSynchronize();
    int32_t g1_pre_meta[KVARN_META_INTS] = {};
    cudaMemcpy(g1_pre_meta, g1_live.st.kvarn_meta, sizeof(g1_pre_meta), cudaMemcpyDeviceToHost);
    qsa_kv_kvarn_rewind(g1_live.st, g1_upto, nullptr);
    cudaDeviceSynchronize();
    int32_t g1_meta[KVARN_META_INTS] = {};
    cudaMemcpy(g1_meta, g1_live.st.kvarn_meta, sizeof(g1_meta), cudaMemcpyDeviceToHost);
    const bool g1_tags_ok = (g1_pre_meta[0] == 2 && g1_pre_meta[1] == 1 && g1_pre_meta[2] == 2) &&
                            (g1_meta[0] == 1 && g1_meta[1] == 1 && g1_meta[2] == -1 && g1_meta[3] == -1);
    const float diff_g1 = max_abs_diff(run_decode(g1_ref.st, g, s, dq, g1_upto),
                                       run_decode(g1_live.st, g, s, dq, g1_upto));
    append_tokens(g1_ref.st, s, dk2, dv2, g1_upto, g1_ext);
    append_tokens(g1_live.st, s, dk2, dv2, g1_upto, g1_ext);
    cudaDeviceSynchronize();
    const float diff_g1_cont = max_abs_diff(run_decode(g1_ref.st, g, s, dq, g1_upto + g1_ext),
                                            run_decode(g1_live.st, g, s, dq, g1_upto + g1_ext));

    if (!conversation_kv_copy(orig.st, tags_m1.st, g, total_tok, true, err, false)) {
        std::fprintf(stderr, "FAIL: tags_m1 copy failed: %s\n", err.c_str());
        return false;
    }
    qsa_kv_kvarn_rewind(tags_m1.st, prefix_tok, nullptr);          // aligned 384 -> sets tags [1..3] = -1
    cudaDeviceSynchronize();
    int32_t m1_pre[KVARN_META_INTS] = {}, m1_post[KVARN_META_INTS] = {};
    cudaMemcpy(m1_pre, tags_m1.st.kvarn_meta, sizeof(m1_pre), cudaMemcpyDeviceToHost);
    qsa_kv_kvarn_rewind(tags_m1.st, sealed_unaligned, nullptr);    // unaligned 300 on already--1 tags -> must unseal g=2
    cudaDeviceSynchronize();
    cudaMemcpy(m1_post, tags_m1.st.kvarn_meta, sizeof(m1_post), cudaMemcpyDeviceToHost);
    const bool m1_tags_ok = (m1_pre[1] == -1 && m1_pre[2] == -1 && m1_pre[3] == -1) &&
                            (m1_post[0] == 2 && m1_post[1] == -1 && m1_post[2] == 2 && m1_post[3] == -1);
    const float diff_m1 = max_abs_diff(out_unseal, run_decode(tags_m1.st, g, s, dq, sealed_unaligned));
    append_tokens(tags_m1.st, s, dk2, dv2, sealed_unaligned, cont_tok);
    cudaDeviceSynchronize();
    const float diff_m1_cont = max_abs_diff(out_unseal_cont, run_decode(tags_m1.st, g, s, dq, sealed_unaligned + cont_tok));
    const bool n4_ok = g1_tags_ok && diff_g1 == 0.0f && diff_g1_cont == 0.0f &&
                       m1_tags_ok && diff_m1 == 0.0f && diff_m1_cont == 0.0f;
    if (!n4_ok) {
        std::fprintf(stderr, "FAIL: N4 rewind edge cases failed (g1_tags=%d g1=%.3g/%.3g m1_tags=%d m1=%.3g/%.3g)\n",
                     g1_tags_ok ? 1 : 0, diff_g1, diff_g1_cont, m1_tags_ok ? 1 : 0, diff_m1, diff_m1_cont);
        return false;
    }

    // 4. Session file SAVE (streaming via conversation_kv_source) -> RESTORE -> decode
    SessionKvSource src;
    if (!conversation_kv_source(src, orig.st, g, total_tok, true, err)) {
        std::fprintf(stderr, "FAIL: conversation_kv_source failed: %s\n", err.c_str());
        return false;
    }
    SavedConversation meta;
    meta.live.ids.resize((size_t) total_tok, 7);
    SessionConfig cfg{};
    cfg.engine_version = "kvarn-test";
    cfg.backend = "cuda";
    auto kv_name_of = [](int kb, int vb) -> const char* {
        return (kb == 6 && vb == 5) ? "kvarn65" : (kb == 5 && vb == 6) ? "kvarn56" : "kvarn5";
    };
    cfg.kv = kv_name_of(k_bits, v_bits);
    cfg.max_context = max_cells;
    cfg.kv_resident = kv_resident;
    cfg.switches = {{"kvarn_k_bits", k_bits}, {"kvarn_v_bits", v_bits}};
    SessionFileIdentity id{0x123456789abcdef0ull, session_config_fingerprint(cfg)};
    const std::string path =
        (std::filesystem::temp_directory_path() /
         ("strata_kvarn_session_k" + std::to_string(k_bits) + "v" + std::to_string(v_bits) +
          "_r" + std::to_string(kv_resident) + ".bin")).string();
    std::filesystem::remove(path);
    size_t wbytes = 0, rbytes = 0;
    SessionWriteOptions wopt{};
    wopt.durable = false;
    if (!session_file_write(path, meta, std::vector<SessionKvSource>{src}, id, wbytes, err, wopt)) {
        std::fprintf(stderr, "FAIL: session_file_write failed: %s\n", err.c_str());
        return false;
    }
    SavedConversation loaded;
    if (!session_file_read(path, id, loaded, rbytes, err) || loaded.kv.size() != 1 ||
        !conversation_kv_restore(loaded.kv[0], file_dst.st, g, total_tok, true, err)) {
        std::fprintf(stderr, "FAIL: session_file_read/restore failed: %s\n", err.c_str());
        std::filesystem::remove(path);
        return false;
    }
    const float diff_file = max_abs_diff(ref_full, run_decode(file_dst.st, g, s, dq, total_tok));

    // 5. Refuse session file and KV restore across every mismatched mode in {k5v5, k6v5, k5v6}
    const int exp_fmt = (k_bits == 5 && v_bits == 5) ? 4
                      : (k_bits == 6 && v_bits == 5) ? 388
                      : (k_bits == 5 && v_bits == 6) ? 6148
                      : -1;
    const bool fmt_ok = (img.format == exp_fmt) && (loaded.kv[0].format == exp_fmt);
    const int all_modes[3][2] = {{5, 5}, {6, 5}, {5, 6}};
    bool file_refused = true, kv_val_refused = true, kv_err_ok = true, kv_res_refused = true;
    for (const auto& m : all_modes) {
        const int ak = m[0], av = m[1];
        if (ak == k_bits && av == v_bits) continue;
        SessionConfig alt_cfg = cfg;
        alt_cfg.kv = kv_name_of(ak, av);
        alt_cfg.switches = {{"kvarn_k_bits", ak}, {"kvarn_v_bits", av}};
        SessionFileIdentity alt_id{id.model, session_config_fingerprint(alt_cfg)};
        SavedConversation refused_file;
        std::string file_err, kv_err;
        file_refused &= !session_file_read(path, alt_id, refused_file, rbytes, file_err);
        OwnedQsa alt_state;
        if (!init_qsa(alt_state, g, max_cells, ak, av, kv_resident)) {
            std::fprintf(stderr, "FAIL: init alt_state k%dv%d failed\n", ak, av);
            std::filesystem::remove(path);
            return false;
        }
        kv_val_refused &= !conversation_kv_validate(loaded.kv[0], alt_state.st, g, total_tok, true, kv_err);
        kv_err_ok &= (kv_err.find("incompatible K/V geometry") != std::string::npos);
        kv_res_refused &= !conversation_kv_restore(loaded.kv[0], alt_state.st, g, total_tok, true, kv_err);
    }
    std::filesystem::remove(path);
    // Also pin the `format` gate itself when payload sizes match identically (flip only `format` bits).
    ConversationKv forged_fmt = loaded.kv[0];
    forged_fmt.format ^= (1 << 10);
    std::string fmt_err;
    const bool fmt_gate_ok = !conversation_kv_validate(forged_fmt, orig.st, g, total_tok, true, fmt_err) &&
                             fmt_err.find("incompatible K/V geometry") != std::string::npos;
    const bool kv_refused = fmt_ok && kv_val_refused && kv_err_ok && kv_res_refused && fmt_gate_ok;

    std::printf("  [session k%dv%d res=%lld fmt=%d] park=%.3g copy=%.3g prefix=%.3g cont=%.3g file=%.3g "
                "open_park=%.3g/%.3g open_slot=%.3g/%.3g turn_ck=%.6f/%.3g unseal=%.5f/%.5f/%.5f n4=%d oob_ref=%d file_ref=%d kv_ref=%d bytes=%zu\n",
                k_bits, v_bits, (long long) kv_resident, img.format,
                diff_park, diff_copy, diff_pre, diff_cont, diff_file,
                diff_open_park, diff_open_park_cont, diff_open_slot, diff_open_slot_cont,
                turn_long_cos, diff_turn_short,
                unseal_cos, u3c_k.cos, u3c_v.cos, n4_ok ? 1 : 0, oob_refused ? 1 : 0, file_refused ? 1 : 0, kv_refused ? 1 : 0, wbytes);

    cudaFree(dk); cudaFree(dv); cudaFree(dk2); cudaFree(dv2); cudaFree(dq);
    return diff_park == 0.0f && diff_copy == 0.0f && diff_pre == 0.0f && diff_cont == 0.0f &&
           diff_file == 0.0f && diff_open_park == 0.0f && diff_open_park_cont == 0.0f &&
           diff_open_slot == 0.0f && diff_open_slot_cont == 0.0f && turn_ckpt_ok && unseal_ok && n4_ok && oob_refused &&
           file_refused && kv_refused;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_config(5, 5, 0);
    ok &= test_config(6, 5, 0);
    ok &= test_config(5, 6, 0);
    ok &= test_config(5, 5, 4096);
    ok &= test_config(6, 5, 4096);
    ok &= test_config(5, 6, 4096);
    if (!ok) {
        std::fprintf(stderr, "FAIL: kv_kvarn_session_test\n");
        return 1;
    }
    std::printf("PASS: kv_kvarn_session_test\n");
    return 0;
}
