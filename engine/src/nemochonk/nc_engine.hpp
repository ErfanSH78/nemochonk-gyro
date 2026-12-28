// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"
#include "nc_slot_router.hpp"
#include "nc_chat_store.hpp"
#include "strata/core/serve_stop_bound.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Multi-projection K-quant GEMV for T == 1 (passes small table by value; CUDA-graph safe, 0 extra VRAM).
bool nc_kquant_multi_t1_qtype_ok(NcQuantType qt) noexcept;
// Creates the codebook texture on the current device if this card uses it; must run outside CUDA graph capture.
void nc_tq_warm_tex(cudaStream_t stream) noexcept;
void nc_kquant_linear_multi_t1(int n_entries,
                               const NcQuantType* qtypes,
                               const uint8_t* const* ws,
                               __nv_bfloat16* const* cs,
                               const int* ns,
                               const uint8_t* act_img,
                               int K, cudaStream_t stream);
// Multi-projection K-quant GEMV for M = 2..4 (Q4_K / Q6_K; returns false if unavailable so caller falls back).
bool nc_kquant_multi_m24_qtype_ok(NcQuantType qt) noexcept;
uint64_t nc_kquant_multi_m24_launches() noexcept;  // tests: how often the shared launch below ran
bool nc_kquant_linear_multi_m24(int n_entries,
                                const NcQuantType* qtypes,
                                const uint8_t* const* ws,
                                __nv_bfloat16* const* cs,
                                const int* ns,
                                const uint8_t* act_img,
                                int M, int K, cudaStream_t stream);

// Fused wide-stream write + next wide-stream read + RMSNorm (bit-identical to nc_wide_write + nc_wide_read_rmsnorm).
void nc_wide_write_read_rmsnorm(float* streams,
                                const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_param,
                                const float* d_ret_param,
                                float max_forget,
                                const float* d_read_param,
                                const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int H, int R, float eps,
                                cudaStream_t stream, bool prebaked,
                                uint8_t* out_act_q8 = nullptr);

// Fused T == 1 MoE router top-k + device-side task table builder (bit-identical to nc_moe_router_topk + nc_moe_route_t1_tasks).
void nc_moe_router_topk_t1_tasks(const float* router_logits,
                                 const float* router_biases,
                                 int32_t* topk_ids,
                                 float* topk_weights,
                                 const uint8_t* const* d_exp_w1_ptrs,
                                 const uint8_t* const* d_exp_w2_ptrs,
                                 int E, int K, float routed_scale,
                                 bool bias_in_score_space,
                                 const uint8_t** out_w1_ptrs,
                                 const uint8_t** out_w2_ptrs,
                                 int32_t* out_tok_idx,
                                 float* out_weights,
                                 cudaStream_t stream);

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_slots = 1;                  // --parallel / --slots: parallel conversation slots (1..8, default 1)
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string draft_kind;             // --draft mtp|dflash2 (empty = legacy --mtp flag)
    std::string draft_model_path;       // --draft-model FILE (pack for --draft dflash2)
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay coalesced decode / verify
                                        // segments (T <= 6) and T == 1 MoE expert launches as CUDA graphs
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    std::string mtp_draft_vocab_path;   // --mtp-draft-vocab FILE: optional int32 LE shortlist for MTP draft head
    float mtp_draft_p_min = 0.0f;       // --spec-min-p P: stop drafting when draft softmax prob < P (0 = off)
    int mtp_draft_n_min = 0;            // --mtp-draft-n-min N: minimum draft tokens kept before p-min cutoff applies
    float mtp_draft_temp = 0.0f;        // --mtp-draft-temp T: opt-in draft sampling temperature (0 = argmax drafts)
    int mtp_draft_top_k = 0;            // --mtp-draft-top-k K: opt-in draft sampling top-k (0 = off)
    float mtp_draft_top_p = 1.0f;       // --mtp-draft-top-p P: opt-in draft sampling top-p (1.0 = off)
    float mtp_draft_min_p = 0.0f;       // --mtp-draft-min-p P: opt-in draft sampling min-p (0 = off)

    bool mtp_draft_sampling_enabled() const {
        return mtp_draft_temp > 0.0f || mtp_draft_top_k > 0 ||
               (mtp_draft_top_p > 0.0f && mtp_draft_top_p < 1.0f) ||
               (mtp_draft_min_p > 0.0f && mtp_draft_min_p < 1.0f);
    }
    NcSamplingParams mtp_draft_sampling_params() const {
        NcSamplingParams dsp;
        dsp.temp = (mtp_draft_temp > 0.0f) ? mtp_draft_temp : 1.0f;
        dsp.top_p = mtp_draft_top_p;
        dsp.min_p = mtp_draft_min_p;
        dsp.top_k = mtp_draft_top_k;
        return dsp;
    }
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    bool pipeline = false;              // --pipeline 0|1: two-stage 2-GPU decode pipeline (default 0)
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    int kv_resident = 0;                // --kv-resident N: VRAM resident rows per DSA layer per slot (0 = off)
    bool kv_resident_lazy = true;       // --kv-resident-lazy 0|1: reserve VA at load, pin host chunks per slot on demand (Linux)
    int kv_resident_chunk = 4096;       // --kv-resident-chunk N: rows per lazily pinned host chunk (page-aligned)
    bool kv_resident_stats = false;     // --kv-resident-stats: print per-layer/slot resident KV stats to stderr
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0 | kvarn5 | kvarn65 | kvarn56)
    NcIdxKvType idx_kv_type = NcIdxKvType::BF16; // --kv-idx: DSA indexer K cache format (bf16 | q8 | kvarn5)
    std::vector<NcKvType> kv_type_layers;        // --kv-layers CSV: optional per-DSA-layer K/V override (MTP last)
    std::vector<NcIdxKvType> idx_kv_type_layers; // --kv-idx-layers CSV: optional per-DSA-layer indexer K override (MTP last)
    int max_checkpoints = 10;           // --prompt-cache N: max saved prefix checkpoints per slot (min 4)
    int checkpoint_every = 28672;       // --prompt-cache-every N: periodic prefill checkpoint interval (0 = off, rounded up to 128)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t pcie_cold_experts = 0;  // part of the misses: experts uploaded from RAM and computed on the GPU
    uint64_t lru_promotions = 0;
    uint64_t inline_promotions = 0;  // part of both counters above: uploaded once, straight into its resident slot
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    uint64_t gpu_route_layers = 0;
    uint64_t expert_stream_layers = 0;
    uint64_t cuda_graph_captures = 0;
    uint64_t cuda_graph_replays = 0;
    uint64_t cuda_graph_failures = 0;  // segments that could not be captured and run without a graph
    uint64_t duo_steps = 0;
    uint64_t duo_mirrored_dsa_blocks = 0;
    uint64_t head_share_redos = 0;  // chats whose candidates were filtered again with the maximum of both parts
    uint64_t head_share_steps = 0;  // several chats: steps whose output head ran on both cards

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = pcie_cold_experts = lru_promotions = inline_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
        gpu_route_layers = 0;
        expert_stream_layers = 0;
        cuda_graph_captures = 0;
        cuda_graph_replays = 0;
        cuda_graph_failures = 0;
        duo_steps = 0;
        duo_mirrored_dsa_blocks = 0;
        head_share_steps = head_share_redos = 0;
    }
};

struct NcKvResidentLayerStats {
    int dsa_idx = -1;       // 0..num_dsa_layers-1, or -1 for MTP DSA layer
    bool is_mtp = false;
    uint64_t rows_selected = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_copied = 0;
    uint64_t calls = 0;
    uint32_t overflow_count = 0;
    uint64_t prefill_scratch_rows = 0;
    uint64_t prefill_scratch_bytes = 0;
    uint64_t prefill_scratch_calls = 0;
};

struct NcKvResidentStats {
    int slot = 0;
    int resident_rows = 0;
    bool active = false;
    bool lazy = false;
    int chunk_rows = 0;
    uint64_t rows_selected = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_copied = 0;
    uint64_t calls = 0;
    uint32_t overflow_count = 0;
    uint64_t prefill_scratch_rows = 0;
    uint64_t prefill_scratch_bytes = 0;
    uint64_t prefill_scratch_calls = 0;
    uint64_t pinned_bytes = 0;          // currently pinned host bytes for this slot (all DSA + MTP layers)
    uint64_t reserved_bytes = 0;        // reserved host bytes for this slot (all DSA + MTP layers)
    uint64_t total_pinned_bytes = 0;    // currently pinned host bytes across all slots
    uint64_t total_reserved_bytes = 0;  // reserved host bytes across all slots
    std::vector<NcKvResidentLayerStats> layers;
};

inline void nc_print_kv_resident_stats(const NcKvResidentStats& ks, const char* prefix = "[nc]") {
    if (!ks.active) return;
    const double hit_pct = ks.rows_selected > 0
        ? (100.0 * (double)ks.hits / (double)ks.rows_selected) : 0.0;
    const double mib = (double)ks.bytes_copied / (1024.0 * 1024.0);
    const double pin_mib = (double)ks.pinned_bytes / (1024.0 * 1024.0);
    const double res_mib = (double)ks.reserved_bytes / (1024.0 * 1024.0);
    const double tot_pin_mib = (double)ks.total_pinned_bytes / (1024.0 * 1024.0);
    const double tot_res_mib = (double)ks.total_reserved_bytes / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "%s kv-resident slot=%d pool=%d | total: selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B) calls=%llu | prefill-scratch: rows=%llu (%.2f MiB, calls=%llu) | host pinned=%.2f/%.2f MiB (all=%.2f/%.2f MiB)\n",
                 prefix, ks.slot, ks.resident_rows,
                 (unsigned long long)ks.rows_selected, (unsigned long long)ks.hits, hit_pct,
                 (unsigned long long)ks.misses, mib, (unsigned long long)ks.bytes_copied,
                 (unsigned long long)ks.calls,
                 (unsigned long long)ks.prefill_scratch_rows,
                 (double)ks.prefill_scratch_bytes / (1024.0 * 1024.0),
                 (unsigned long long)ks.prefill_scratch_calls,
                 pin_mib, res_mib, tot_pin_mib, tot_res_mib);
    for (const auto& l : ks.layers) {
        const double l_pct = l.rows_selected > 0
            ? (100.0 * (double)l.hits / (double)l.rows_selected) : 0.0;
        if (l.is_mtp) {
            std::fprintf(stderr,
                         "%s   slot=%d layer=mtp  : selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B)\n",
                         prefix, ks.slot,
                         (unsigned long long)l.rows_selected, (unsigned long long)l.hits, l_pct,
                         (unsigned long long)l.misses, (double)l.bytes_copied / (1024.0 * 1024.0),
                         (unsigned long long)l.bytes_copied);
        } else {
            std::fprintf(stderr,
                         "%s   slot=%d layer=dsa%02d: selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B)\n",
                         prefix, ks.slot, l.dsa_idx,
                         (unsigned long long)l.rows_selected, (unsigned long long)l.hits, l_pct,
                         (unsigned long long)l.misses, (double)l.bytes_copied / (1024.0 * 1024.0),
                         (unsigned long long)l.bytes_copied);
        }
    }
    std::fflush(stderr);
}

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    std::vector<int> vram_slots_min_per_moe;
    std::vector<int> vram_slots_max_per_moe;
    std::vector<int> vram_slots_per_layer;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
    int max_slots = 1;
    double slot_kv_state_mib = 0.0;     // per-slot KV + indexer + GDP + MTP state footprint
    double slot_idx_cache_mib = 0.0;    // per-slot indexer K cache VRAM footprint (all DSA + MTP layers)
    double total_idx_cache_gib = 0.0;   // total indexer K cache VRAM footprint across all slots (GiB)
    int kv_resident_rows = 0;           // active VRAM resident rows per DSA layer (0 = off / fits in N)
    bool kv_resident_lazy = false;      // true when lazy per-slot host pinning is active
    int kv_resident_chunk = 0;          // active lazy host chunk size in rows (0 when eager)
    double kv_host_ram_gib = 0.0;       // reserved (or eagerly pinned) host RAM GiB for --kv-resident (all slots)
    double kv_host_pinned_gib = 0.0;    // host RAM GiB pinned at load (0.0 when lazy, == kv_host_ram_gib when eager)
    double kv_prefill_scratch_mib = 0.0; // total per-GPU VRAM prefill KV scratch MiB (0 if off or skipped)
    int kv_prefill_scratch_rows = 0;     // min allocated prefill scratch rows across GPUs with DSA layers (0 if off/skipped)
};


// NcPrefixKvTracker is defined in nc_slot_router.hpp (CUDA-free header).

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

// One picture embedding sub-range inside a mixed text+picture NcBatchItem.
struct NcBatchEmbSpan {
    int row_off = 0;                      // row offset inside the item [0, count)
    int count = 0;                        // > 0 rows
    const uint16_t* emb_bf16 = nullptr;   // [count * config().dim]
};

// One slot's contribution to a batched forward pass (decode token, MTP verify window, or interleaved prefill chunk).
struct NcBatchItem {
    int slot = 0;
    const int* token_ids = nullptr;       // [count] or nullptr when emb_bf16 is provided
    const uint16_t* emb_bf16 = nullptr;   // [count * config().dim] or nullptr when token_ids is provided
    int count = 0;                        // >= 1
    bool need_full_logits = false;        // if true, populate out_last_logits for the last token of this item
    std::vector<float>* out_last_logits = nullptr;
    int* out_greedy_id = nullptr;         // if non-null, GPU argmax token ID for the last token of this item
    float sample_temp = 0.0f;             // >0 with sample_min_p in (0,1) enables GPU candidate filter in pipeline
    float sample_min_p = 0.0f;
    std::vector<std::pair<float, int>>* out_filtered_cands = nullptr; // populated on GPU-filter hit; empty -> use out_last_logits
    float sample_top_p = 1.0f;            // used when out_sampled_id != nullptr (matches forward_and_sample_slot)
    int sample_top_k = 0;
    uint64_t sample_rng_seed = 0;
    int* out_sampled_id = nullptr;        // if non-null, sample last token identically to forward_and_sample_slot
    const NcBatchEmbSpan* emb_spans = nullptr; // optional: picture embedding sub-ranges inside [0, count)
    int num_emb_spans = 0;
    int* out_row_greedy_ids = nullptr;                           // optional: [count] greedy IDs for all rows (pipeline multi-row)
    std::vector<float>* out_row_logits = nullptr;                // optional: [count] full logits vectors for all rows
    std::vector<std::pair<float, int>>* out_row_cands = nullptr; // optional: [count] filtered candidate vectors for all rows
};

// One slot's post-sampling commit & optional draft request for pipeline_commit_and_draft().
struct NcPipeCommitItem {
    int slot = 0;
    int accepted = 0;       // accepted draft tokens (0..sent-1); committed rows = accepted + 1
    int last_token = 0;     // anchor token for the next draft (ignored when !want_draft)
    bool want_draft = false;
};

// One slot's inputs/outputs for a batched MTP / prompt-lookup speculative step.
struct NcMtpBatchSlot {
    int slot = 0;
    int last_token = 0;
    int depth = 3;
    const NcSamplingParams* sp = nullptr; // nullptr = exact greedy verification; non-null = speculative sampling
    std::mt19937_64* rng = nullptr;       // required when sp != nullptr
    std::vector<int> out_tokens;          // accepted draft tokens + bonus/corrected token
    int drafted = 0;                      // number of draft tokens kept for this slot in this step
    int accepted = 0;                     // number of draft tokens accepted for this slot in this step
    NcEmitFilter* filter = nullptr;       // optional: may replace each emitted token
};

// Parse `--serve` GEN `hold=N:ID` (N > 0, ID >= 0). Invalid values leave outputs untouched and return false.
inline bool nc_parse_serve_hold(const std::string& v, int& hold_n, int& hold_id) {
    const size_t colon = v.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= v.size()) return false;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        long long val = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            val = val * 10 + (c - '0');
            if (val > 2147483647LL) return false;
        }
        out = (int)val;
        return true;
    };
    int hn = -1, hid = -1;
    if (!parse_nonneg(v.substr(0, colon), hn) || !parse_nonneg(v.substr(colon + 1), hid)) return false;
    if (hn <= 0 || hid < 0) return false;
    hold_n = hn;
    hold_id = hid;
    return true;
}

// Maximum speculative drafts (for both MTP and suffix lookup) one verify step may propose without overshooting `cap`
// (`slot_cap(max_new, hold)`). `gen_cnt` tokens have already been emitted, with the last one not yet forwarded; if `k`
// drafts are accepted, the step commits `1 + k` tokens and emits `k` drafts plus 1 bonus token (`gen_cnt + k + 1` total).
// Bounding `k <= cap - gen_cnt - 1` guarantees the engine stops at `gen_cnt == cap` with `cur_pos == prompt + cap - 1`.
inline int nc_serve_max_drafts(int gen_cnt, int64_t cap, int max_drafts_cap = 5) {
    const int64_t rem = cap - (int64_t)gen_cnt;
    if (rem <= 1) return 0;
    return (int)std::min<int64_t>((int64_t)std::max(0, max_drafts_cap), rem - 1);
}

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();
    // Writes the hot-expert profile (--expert-profile); min_gap_s > 0 skips the write when the last one is more recent.
    void save_expert_profile(double min_gap_s = 0.0);

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err, bool need_logits = true);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Teacher-forced prefill over token_ids[0..T-1] using the exact same chunking as forward_tokens,
    // computing FP32 logits for positions [score_begin, score_end) and calling cb(pos, logits, vocab_size).
    bool forward_tokens_scored(const int* token_ids, int T,
                               int score_begin, int score_end,
                               const std::function<bool(int pos, const float* logits, int vocab_size)>& cb,
                               std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    // Optional `token_ids` (length T, negative picture hash IDs <= -2) tags positions for KV prefix reuse.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err,
                                 const int* token_ids = nullptr);

    bool has_mmproj() const;
    bool probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens, std::string& err) const;
    bool encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                            int& out_tokens, std::string& err, bool* out_bad_input = nullptr) const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                         NcEmitFilter* filter = nullptr, int max_drafts = -1);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter = nullptr,
                         int max_drafts = -1);

    // ---- Parallel batch-slot API (--parallel / --slots N) ----
    int num_slots() const { return opts_.max_slots; }
    int slot_pos(int slot) const;
    const std::vector<int>& slot_tokens(int slot) const;
    std::vector<std::vector<int>> slot_checkpoint_tokens(int slot) const;
    void reset_slot(int slot);
    bool save_prefix_checkpoint_slot(int slot);
    int reuse_prefix_slot(int slot, const int* token_ids, int prompt_len, std::string& err, bool need_logits = true);
    bool rewind_slot(int slot, int target_pos, std::string& err);

    // ---- Chat store export/import API ----
    std::string chat_model_fingerprint() const;
    int slot_mtp_pos(int slot) const;
    std::vector<int> slot_mtp_tokens(int slot) const;
    int slot_saved_trunk_rows(int slot) const;
    int slot_saved_mtp_rows(int slot) const;
    std::vector<NcSlotSegRef> slot_saved_trunk_segs(int slot) const;
    std::vector<NcSlotSegRef> slot_saved_mtp_segs(int slot) const;
    uint64_t slot_chat_id(int slot) const;
    void set_slot_store_binding(int slot, uint64_t chat_id,
                                int saved_trunk_rows, const std::vector<NcSlotSegRef>& trunk_segs,
                                int saved_mtp_rows, const std::vector<NcSlotSegRef>& mtp_segs);
    void mark_slot_checkpoint_part_id(int slot, int pos, uint64_t part_id);
    bool export_slot_segment(int slot, bool is_mtp, int row_begin, int row_end,
                             NcKvSegmentData& out, std::string& err);
    bool export_slot_tail(int slot, int trunk_tail_begin, int mtp_tail_begin,
                          NcKvTailData& out, std::string& err);
    bool export_slot_checkpoints(int slot, std::vector<NcExportedCheckpoint>& out, std::string& err);
    bool import_slot_state(int slot, const NcSlotRestorePlan& plan, std::string& err);

    bool forward_tokens_slot(int slot, const int* token_ids, int T,
                             bool need_full_logits,
                             std::vector<float>* out_last_logits,
                             int* out_greedy_id,
                             std::string& err);

    bool forward_and_sample_slot(int slot, const int* token_ids, int T,
                                 float temp, float top_p, float min_p, int top_k,
                                 uint64_t rng_seed, int* out_id, std::string& err);

    bool forward_embeddings_bf16_slot(int slot, const uint16_t* emb_bf16, int T,
                                      bool need_full_logits,
                                      std::vector<float>* out_last_logits,
                                      int* out_greedy_id,
                                      std::string& err,
                                      const int* token_ids = nullptr);

    // Run ONE forward pass over all active slots in `items` (dense weights, LM head, and shared routed
    // experts are read once per step; DSA attention, indexer top-k, and GDP recurrence run per slot).
    bool forward_batch(const std::vector<NcBatchItem>& items, std::string& err);

    // Batched speculative decode (MTP and/or per-slot SuffixDrafter) across active slots in one verify pass.
    bool step_mtp_batch(std::vector<NcMtpBatchSlot>& batch, std::string& err);

    // ---- Two-stage 2-GPU decode pipeline (--pipeline 1) ----
    // Active only when --pipeline 1 is set and all static requirements hold (2 GPU stages, no --elastic,
    // no MTP/lookup drafting, no peer offload, all MoE experts in VRAM).
    bool pipeline_active() const;
    int pipeline_max_rows() const;
    int pipeline_prefill_piece() const;
    // Asked before each further piece of a pipelined prompt read. When it returns true the read ends early: the call
    // still succeeds, slot_pos() tells how many tokens were read, and logits or sampled ids of that call are void.
    // Empty = never.
    void set_prefill_yield(std::function<bool()> fn);
    uint64_t pipeline_prefill_overlap_ticks() const;
    void pipeline_note_fallback_once(const char* reason);
    void pipeline_inject_stage_error_once(int stage);  // test hook: fail stage 0 or 1 after running blocks
    void pipeline_inject_late_error_once(int stage);   // test hook: fail retire of stage 0 or 1

    // Stage 0 (GPU0, blocks 0..split-1 + handoff to GPU1) for 1-token plain decode items into handoff buffer `buf` (0 or 1).
    // Validates, pins lazy host KV, stages embeddings on the caller thread, then launches Stage 0 on stage0 worker.
    bool pipeline_launch_stage0(const std::vector<NcBatchItem>& items, int buf, std::string& err, bool want_taps = true);

    // Stage 1 (GPU1, blocks split..N-1 + readout + lm_head + async D2H) for `items` previously run through Stage 0 into `buf`.
    // Launches Stage 1 on stage1 worker and returns immediately so caller can overlap CPU sampling of the prior group.
    bool pipeline_launch_stage1(const std::vector<NcBatchItem>& items, int buf, std::string& err, bool expect_stage0 = false);
    void pipeline_cancel_head_share();

    // Waits for any launched Stage 0 and/or Stage 1 workers, merges stats, and advances sl.cur_pos for a succeeded Stage 1.
    void pipeline_wait_stages(bool& s0_ok, std::string& s0_err, bool& s1_ok, std::string& s1_err);

    // Waits for the async D2H of Stage 1 buffer `buf` and populates `items` outputs (out_last_logits / out_greedy_id).
    bool pipeline_collect_logits(const std::vector<NcBatchItem>& items, int buf, std::string& err);

    // Pipelined DFlash2 drafting (--draft dflash2 with 2..8 chats, disabled by STRATA_NC_DF2_PIPE=0).
    bool pipeline_dflash2_active() const;
    int pipeline_dflash2_max_drafts() const;
    double pipeline_stage_ms(int s) const;
    // Roll back rejected drafts from Stage 1 buffer `buf` (GDP + KV rewind), then draft on card 0 for want_draft items.
    // When defer_g1_rollback is true (or Stage 1 is in flight), card 1's rollback is queued onto card 1's stream
    // after Stage 1 finishes in pipeline_wait_stages().
    // out_drafts / out_probs are sized to commits.size() * 3 (stride 3 per commit item).
    bool pipeline_commit_and_draft(const std::vector<NcPipeCommitItem>& commits, int buf,
                                   std::vector<int32_t>& out_drafts, std::vector<float>& out_probs,
                                   double* out_draft_ms, std::string& err,
                                   bool defer_g1_rollback = false);
    // Test hook: enable pipeline multi-row drafting with a deterministic stub drafter callback.
    using PipeDraftStubFn = std::function<void(int slot, int64_t pos0, int n_new, int anchor,
                                               int max_drafts, int32_t* drafts, float* probs)>;
    bool debug_enable_pipe_draft_stub(int max_drafts, PipeDraftStubFn fn, std::string& err);
    bool debug_enable_duo_draft_stub(int max_drafts, PipeDraftStubFn fn, std::string& err);
    bool debug_enable_single_taps(const std::vector<int>& tap_blocks, std::string& err);
    bool debug_read_single_taps(int n_rows, std::vector<float>& out, std::string& err) const;

    // ---- Two-card single-chat duo mode (auto on sm_75..79 or STRATA_NC_DUO=0|1) ----
    bool duo_active() const;
    bool dflash2_active() const;
    // Chats that step_mtp_batch() drafts for in one call without the pipeline: 1 on two cards; on one card all of them, in turn.
    int dflash2_turn_chats() const;
    void debug_duo_inject_lost_partner_once();
    bool debug_duo_slot_gdp_on_helper(int slot) const;
    bool debug_ckpt_ring_ready() const;  // save points go through the background copy
    void debug_drop_ckpt_ring();         // save points are copied directly from here on (reference for tests)
    int  debug_duo_mirrored_dsa_count() const;
    int  debug_duo_hot_copy_count(int gpu_slot = -1) const;
    bool debug_duo_set_hot_copies(const std::vector<std::vector<int>>& block_experts, std::string& err);
    bool debug_duo_corrupt_hot_copy(int block_idx, int expert_id, int mode, std::string& err);
    void debug_count_experts();  // counts expert use again although all of them are on the cards
    bool debug_duo_reinit(std::string& err);
    bool debug_moe_gate_is_bf16(int block_idx) const;

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    NcKvResidentStats kv_resident_stats(int slot = 0) const;
    void reset_kv_resident_stats(int slot = 0);
    bool debug_poison_kv_vram_pool(int slot, uint8_t byte_val, std::string& err);
    bool debug_count_resident_rows(int slot, int pos_begin, int pos_end, int* out_count, std::string& err) const;
    uint64_t debug_kv_pinned_bytes(int slot) const;
    int debug_slot_mtp_pos(int slot) const;  // -1 for a bad slot
    void debug_set_kv_register_fail_pos(int slot, int fail_pos, int fail_layer = -1);
    void debug_set_expert_stream_delay_ms(int delay_ms);
    void debug_set_streams_in_delay_ms(int delay_ms);
    // Test-only cold-expert prefill streaming hook: fault_mask bits: 1=reuse buffer early,
    // 2=compute before copy done, 4=drop last round, 8=force legacy 2-buffer path.
    void debug_set_cold_stream_test_mode(int copy_delay_ms, int fault_mask);
    int  debug_cold_ring_capacity_experts() const;
    bool debug_quantize_output_head_q8_0(std::string& err);
    bool debug_quantize_all_q8_0(std::string& err);
    bool debug_quantize_q4k_tq2t(bool force_f32_router, bool disable_multi_m24, std::string& err);
    bool debug_evict_moe_expert(int block_idx, int expert_id, std::string& err);
    bool debug_moe_layer_counters(int block_idx,
                                  std::vector<uint64_t>* profile_hits,
                                  std::vector<uint32_t>* expert_hits,
                                  std::vector<uint64_t>* slot_last_use) const;
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }
    const NcEngineOpts& options() const { return opts_; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter, int max_drafts = -1);
    bool forward_input_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err,
                            int score_begin = 0,
                            int score_end = 0,
                            const std::function<bool(int pos, const float* logits, int vocab_size)>& logits_cb = {},
                            float sample_temp = 0.0f,
                            float sample_min_p = 0.0f,
                            std::vector<std::pair<float, int>>* out_filtered_cands = nullptr);
    bool forward_batch_impl(const std::vector<NcBatchItem>& items,
                            bool suppress_mtp_catchup,
                            std::string& err);
    bool forward_input_pipelined(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err,
                                 float sample_temp = 0.0f,
                                 float sample_min_p = 0.0f,
                                 std::vector<std::pair<float, int>>* out_filtered_cands = nullptr);
    struct PipeTapSpec {
        float* dst = nullptr;
        const int* tap_blocks = nullptr;
        int n_block_taps = 0;
        int tap_offset = 0;     // first tap index written by this stage
        int n_taps_stride = 0;  // total taps per row in `dst`
    };
    bool run_stage_blocks(int gi, float* d_streams_buf,
                          const std::vector<int>& slot_ids,
                          const std::vector<int>& row_offs,
                          const std::vector<int>& row_cnts,
                          int T_total, NcStats& stage_stats, std::string& err,
                          const std::vector<int>* pos_override = nullptr,
                          int hist_buf = -1,   // >= 0: keep the recurrent state after every row in this pipeline buffer's history
                          const PipeTapSpec* tap_spec = nullptr);
    bool init_duo_mode(std::string& err);
    bool build_duo_owner_rb_descs(std::string& err);
    void free_duo_owner_rb_descs();
    bool init_duo_expert_copies(std::string& err);
    bool install_duo_hot_copies(const std::vector<std::vector<int>>& chosen_by_block, std::string& err, bool log_summary);
    bool duo_bring_gdp_home(int slot, std::string& err);
    bool duo_discard_gdp_on_helper(int slot, std::string& err);
    void invalidate_and_reset_slot(int s);
    bool retire_pipe_stage0(int buf, std::string* err_out = nullptr);
    bool retire_pipe_stage1(int buf, std::string* err_out = nullptr);
    void retire_all_pipe_pending();
    bool apply_pipe_rollback_gpu(int slot, int buf, int gi, int hist_row, int new_pos, std::string& err);
    bool flush_pending_g1_rollbacks(std::string& err, bool sync_stream = false);
    bool ensure_slot_g1_rollback_flushed(int slot, std::string& err);
    bool init_head_share(std::string& err);
    bool run_head_share(int buf, int V0);
    bool merge_head_share(int buf, int fr, int V0, float temp, float min_p,
                          std::vector<std::pair<float, int>>& out, bool& used, std::string& err);
    struct DuoTapSpec {
        float* landing = nullptr;
        const int* tap_blocks = nullptr;
        int n_block_taps = 0;
        int n_taps = 0;
        int row_offset = 0;
    };
    static constexpr int kDuoMaxT = 8;
    static constexpr int kDf2OneCardChats = 2;  // chats that take turns with DFlash2 on one card (each has its own drafter state)
    struct DuoMultiReadout {
        bool want_greedy = false;
        bool want_filter = false;
        float sample_temp = 0.0f;
        float sample_min_p = 0.0f;
        int32_t greedy_id[2][kDuoMaxT] = {};
        float   greedy_val[2][kDuoMaxT] = {};
        float   filt_max[2][kDuoMaxT] = {};
        int32_t filt_cnt[2][kDuoMaxT] = {};
    };
    bool step_dflash2(NcMtpBatchSlot& item, std::string& err);
    bool step_dflash2_single(NcMtpBatchSlot& item, std::string& err);
    bool duo_step_ready(int slot);   // the next step of this chat may go through forward_duo_impl directly
    bool forward_duo_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                          bool need_full_logits,
                          std::vector<float>* out_last_logits,
                          int* out_greedy_id,
                          std::string& err,
                          float sample_temp,
                          float sample_min_p,
                          std::vector<std::pair<float, int>>* out_filtered_cands,
                          const DuoTapSpec* tap_spec = nullptr,
                          DuoMultiReadout* multi_ro = nullptr);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end,
                               int id_tool_results_end = -1) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos || (id_tool_results_end >= 0 && tok == id_tool_results_end)) {
            return i + 1;
        }
    }
    return 0;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

// Divide VRAM expert places across MoE layers on one GPU by each layer's own share
// (count / max(1, layer_total)). Keeps every layer in [min(min_slots, num_experts), num_experts]
// whenever total_budget_bytes covers the floor, never exceeds total_budget_bytes, handles
// varying expert_bytes and layers with no counts, and gives equal places for equal counts.
inline std::vector<int> nc_plan_moe_layer_slots(
    int num_experts,
    const std::vector<size_t>& expert_bytes,
    const std::vector<const uint64_t*>& layer_counts,
    size_t total_budget_bytes,
    int min_slots = 128) {
    const int n_layers = (int)expert_bytes.size();
    if (n_layers <= 0) return {};
    if (num_experts <= 0) return std::vector<int>((size_t)n_layers, 0);

    uint64_t sum_eb = 0;
    for (size_t eb : expert_bytes) sum_eb += (uint64_t)eb;
    if (sum_eb == 0) return std::vector<int>((size_t)n_layers, num_experts);

    const int equal_slots = (int)std::min<uint64_t>((uint64_t)num_experts, (uint64_t)total_budget_bytes / sum_eb);
    const int floor_slots = std::clamp(min_slots, 0, num_experts);
    if (equal_slots >= num_experts) return std::vector<int>((size_t)n_layers, num_experts);
    if (floor_slots > equal_slots) return std::vector<int>((size_t)n_layers, equal_slots);

    std::vector<int> slots((size_t)n_layers, floor_slots);
    uint64_t used_bytes = (uint64_t)floor_slots * sum_eb;

    struct SlotCand {
        double share;
        int rank;
        int layer;
    };
    std::vector<SlotCand> cands;
    cands.reserve((size_t)n_layers * (size_t)(num_experts - floor_slots));
    std::vector<uint64_t> sorted_c((size_t)num_experts);

    for (int li = 0; li < n_layers; ++li) {
        const uint64_t* c = ((size_t)li < layer_counts.size()) ? layer_counts[(size_t)li] : nullptr;
        uint64_t layer_total = 0;
        if (c != nullptr) {
            for (int e = 0; e < num_experts; ++e) {
                sorted_c[(size_t)e] = c[e];
                layer_total += c[e];
            }
            std::sort(sorted_c.begin(), sorted_c.end(), std::greater<uint64_t>());
        } else {
            std::fill(sorted_c.begin(), sorted_c.end(), 0ULL);
        }
        // use per byte: a smaller expert with the same use is worth more
        const double inv_tot = (layer_total > 0 && expert_bytes[(size_t)li] > 0) ? (1.0 / ((double)layer_total * (double)expert_bytes[(size_t)li])) : 0.0;
        for (int r = floor_slots; r < num_experts; ++r) {
            cands.push_back({(double)sorted_c[(size_t)r] * inv_tot, r, li});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const SlotCand& a, const SlotCand& b) {
        if (a.share != b.share) return a.share > b.share;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.layer < b.layer;
    });

    for (const auto& cand : cands) {
        const size_t li = (size_t)cand.layer;
        const uint64_t eb = (uint64_t)expert_bytes[li];
        if (slots[li] < num_experts && used_bytes + eb <= (uint64_t)total_budget_bytes) {
            slots[li]++;
            used_bytes += eb;
        }
    }
    return slots;
}


// Duo split-head merge helpers (used by NcEngine duo readout and unit tests).
inline int nc_duo_merge_greedy(int V0, int id0, float val0, int id1, float val1) noexcept {
    return (val1 > val0) ? (V0 + id1) : id0;
}

// Merge GPU-filtered candidates from two vocab halves [0, V0) and [V0, V0 + V1).
// When one half overflowed (cnt > max_cands) and its local max could still clear the global cutoff,
// invokes `redo_half(half_idx, global_max, out_cnt, out_vals, out_ids, err)` to re-filter that half.
// Sets `out_used_filter = true` and populates `out_cands` on success; sets `out_used_filter = false`
// when either half still overflows or sees NaN/Inf (caller falls back to copying full logits).
bool nc_duo_merge_filter_halves(
    int V0, float temp, float min_p, int max_cands,
    float max0, int cnt0, std::vector<float>& val0, std::vector<int32_t>& id0,
    float max1, int cnt1, std::vector<float>& val1, std::vector<int32_t>& id1,
    const std::function<bool(int half_idx, float global_max, int& out_cnt,
                             std::vector<float>& out_vals, std::vector<int32_t>& out_ids,
                             std::string& err)>& redo_half,
    std::vector<std::pair<float, int>>& out_cands,
    bool& out_used_filter,
    std::string& err);

// How much longer card 1 worked than card 0 in one tick, without card 0's wait for the hidden states.
// s0/g1: blocks of card 0, blocks + head of card 1; h0/h1: head part of each card. Card 0 gets no more rows
// once its head part takes as long as card 1's, or the results would wait for card 0.
// host_ms: from the logits' arrival to card 0's next work. Card 0 has nothing to do in it, so card 1 gets that much more of the head.
inline double nc_head_share_late1_ms(double s0_ms, double h0_ms, double g1_ms, double h1_ms, double host_ms = 0.0) {
    return std::min(g1_ms - (s0_ms + h0_ms + host_ms), h1_ms - h0_ms);
}

// Moves card 0's row count V0 up when card 1 works longer, down when card 0 does.
inline void nc_head_share_update_rows(double late1_ms, int rows_min, int rows_max, int step,
                                      double& ema_late1_us, int& rows) {
    const double late1_us = late1_ms * 1000.0;
    ema_late1_us = 0.75 * ema_late1_us + 0.25 * late1_us;
    if (std::fabs(ema_late1_us) > 120.0) {
        rows = std::clamp(rows + (ema_late1_us > 0.0 ? step : -step), rows_min, rows_max);
        ema_late1_us = 0.0;
    }
}

}  // namespace strata::nemochonk
