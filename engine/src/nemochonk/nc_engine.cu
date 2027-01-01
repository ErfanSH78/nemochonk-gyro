// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_kvarn.cuh"
#include "nc_kv_stream.cuh"
#include "nc_tq_kernels.cuh"
#include "nc_copy_crew.hpp"
#include "nc_draft_vocab.hpp"
#include "nc_draft_pace.hpp"
#if !defined(STRATA_USE_HIP)
#include "nc_dflash2.hpp"
#endif
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cfloat>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <future>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}

// INT8 Tensor Core (mma.sync m8n8k16) kernels exist on NVIDIA sm_75+ (Turing and newer); off on HIP.
static inline bool nc_imma_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 75;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, TQ2_T, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    bool is_tq2_t  = false;
    bool had_w1    = false;
    bool had_w2    = false;
    const float* h_had_w1_signs    = nullptr;
    const float* h_had_w2_signs    = nullptr;
    const float* d_had_w1_signs    = nullptr;
    const float* d_had_w2_signs    = nullptr;
    const float* peer_had_w1_signs = nullptr;
    const float* peer_had_w2_signs = nullptr;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    NcTqDispatch tq_dispatch;
    NcTqRowFn    tq_w1_cpu_fn = nullptr;
    NcTqRowFn    tq_w2_cpu_fn = nullptr;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Maintained count of experts resident in this GPU's VRAM (expert_to_slot[e] >= 0) and per-layer
    // device pointer tables [E] for GPU-side routing (updated only at load and when a slot changes).
    int vram_resident_count = 0;
    const uint8_t** d_exp_w1_ptrs = nullptr;
    const uint8_t** d_exp_w2_ptrs = nullptr;
    std::vector<const uint8_t*> h_exp_w1_ptrs;
    std::vector<const uint8_t*> h_exp_w2_ptrs;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }

    void set_expert_slot(int e, int new_slot, cudaStream_t upload_stream = nullptr) {
        if (e < 0 || (size_t)e >= expert_to_slot.size()) return;
        const int old_slot = expert_to_slot[(size_t)e];
        if (old_slot < 0 && new_slot >= 0) ++vram_resident_count;
        else if (old_slot >= 0 && new_slot < 0) --vram_resident_count;
        expert_to_slot[(size_t)e] = new_slot;
        if (d_exp_w1_ptrs != nullptr && d_exp_w2_ptrs != nullptr && (size_t)e < h_exp_w1_ptrs.size()) {
            const uint8_t* w1p = (new_slot >= 0 && d_expert_pool != nullptr) ? gpu_w1_p(new_slot, eb) : nullptr;
            const uint8_t* w2p = (new_slot >= 0 && d_expert_pool != nullptr) ? gpu_w2_p(new_slot, eb) : nullptr;
            if (h_exp_w1_ptrs[(size_t)e] != w1p || h_exp_w2_ptrs[(size_t)e] != w2p) {
                h_exp_w1_ptrs[(size_t)e] = w1p;
                h_exp_w2_ptrs[(size_t)e] = w2p;
                if (upload_stream != nullptr) {
                    cudaMemcpyAsync(d_exp_w1_ptrs + e, &h_exp_w1_ptrs[(size_t)e], sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, upload_stream);
                    cudaMemcpyAsync(d_exp_w2_ptrs + e, &h_exp_w2_ptrs[(size_t)e], sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, upload_stream);
                } else {
                    cudaMemcpy(d_exp_w1_ptrs + e, &h_exp_w1_ptrs[(size_t)e], sizeof(const uint8_t*),
                               cudaMemcpyHostToDevice);
                    cudaMemcpy(d_exp_w2_ptrs + e, &h_exp_w2_ptrs[(size_t)e], sizeof(const uint8_t*),
                               cudaMemcpyHostToDevice);
                }
            }
        }
    }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    // K/V row storage: when `streamed` is true, k_cache/v_cache hold the `resident_rows` VRAM pool
    // and host_k_cache/host_v_cache (backed by host_buf) hold the full [0, max_ctx) cache in pinned host RAM.
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcKvarnState kvarn;
    // Relevance-based resident KV streaming state (--kv-resident N)
    bool streamed = false;
    int  resident_rows = 0;
    size_t row_bytes_total = 0;  // bytes copied per missed row (K + V [+ KVarN tok_meta])
    NcPinnedHostBuf host_buf;
    void* host_k_cache = nullptr;
    void* host_v_cache = nullptr;
    NcKvStreamMap stream_map;
    NcKvCopyRuns  copy_runs;
    uint64_t prefill_scratch_rows = 0;
    uint64_t prefill_scratch_calls = 0;
    // Indexer K cache (always kept in VRAM)
    NcIdxKvType idx_kv_type = NcIdxKvType::BF16;
    void* idx_k_cache = nullptr;
    NcVmmRange idx_vmm;
    NcIdxKvarn5State idx_kvarn5;
};

// Single indexed K/V access point per slot for DSA attention reads.
struct NcSlotKvView {
    NcKvType kv_type = NcKvType::BF16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* host_k_cache = nullptr;
    const void* host_v_cache = nullptr;
    const NcPinnedHostBuf* host_buf = nullptr;
    const NcKvarnState* kvarn = nullptr;
    const NcKvStreamMap* stream_map = nullptr;
    const NcKvCopyRuns*  copy_runs  = nullptr;
    uint64_t* prefill_scratch_rows = nullptr;
    uint64_t* prefill_scratch_calls = nullptr;
    int pos = 0;

    bool streamed() const noexcept {
        return stream_map != nullptr && stream_map->active();
    }
};

inline NcSlotKvView make_slot_kv_view(DsaCache& dc, int pos) noexcept {
    NcSlotKvView v;
    v.kv_type               = dc.kv_type;
    v.k_cache               = dc.k_cache;
    v.v_cache               = dc.v_cache;
    v.host_k_cache          = dc.host_k_cache;
    v.host_v_cache          = dc.host_v_cache;
    v.host_buf              = dc.streamed ? &dc.host_buf : nullptr;
    v.kvarn                 = &dc.kvarn;
    v.stream_map            = dc.streamed ? &dc.stream_map : nullptr;
    v.copy_runs             = dc.streamed ? &dc.copy_runs : nullptr;
    v.prefill_scratch_rows  = dc.streamed ? &dc.prefill_scratch_rows : nullptr;
    v.prefill_scratch_calls = dc.streamed ? &dc.prefill_scratch_calls : nullptr;
    v.pos                   = pos;
    return v;
}

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 80;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

#if !defined(STRATA_USE_HIP)
static __global__ void k_nc_debug_spin_cycles(uint64_t cycles) {
    const uint64_t t0 = clock64();
    while ((uint64_t)(clock64() - t0) < cycles) {}
}
#endif

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = NC_KQUANT_GEMV_MAX_M;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    static constexpr int GPU_ROUTE_MAX_T = 8;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t expert_stream = nullptr;
    cudaEvent_t  ev_expert_ready = nullptr;
    cudaEvent_t  ev_expert_done = nullptr;
    bool         expert_stream_pending = false;
    int          expert_stream_mode = 0;  // 0: off, 1: all T, 2: T == 1 only
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=NC_KQUANT_GEMV_MAX_M DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    uint8_t*       d_exp_glat_q8 = nullptr;  // dedicated MoE grouped latent Q8_1 scratch for expert_stream (T <= 8)
    uint8_t*       d_exp_inter_q8 = nullptr; // dedicated MoE intermediate Q8_1 scratch for expert_stream (T <= 8)
    std::unordered_map<int, float*> d_had_signs; // Prism Hadamard explicit sign vectors (width -> device float*)
    const float* had_signs_for(int width) const {
        auto it = d_had_signs.find(width);
        return (it != d_had_signs.end()) ? it->second : nullptr;
    }
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;
    size_t max_float_io = 0;   // same, only F16 and F32 weights

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;
    // promotions of the last prompt layer, launched when the next layer is queued
    MoeLayerWeights*  promo_later = nullptr;
    int               promo_later_T = 0;
    uint64_t          promo_later_lru = 0;
    std::vector<int>  promo_later_cands;

    // PCIe staging ring for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW).
    // Slots [0..1] are aliased by h_cold_stage/d_cold_stage/ev_cold_copy/ev_cold_compute so T <= 8 decode
    // and T in 9..31 keep their exact path without duplicating VRAM or pinned host memory.
    static constexpr int    COLD_STAGE_BUFS          = 2;
    static constexpr size_t COLD_RING_BYTES          = 96ULL << 20;  // total device ring VRAM cap incl. d_cold_stage[0..1]
    static constexpr int    COLD_RING_MAX_BUFS       = 7;            // max device ring slots (7 * 10 * 1.376 MB <= 96 MiB)
    static constexpr int    COLD_HOST_BUFS           = 4;            // pinned host staging buffers (>= 3 for fill/H2D overlap)
    static constexpr int    COLD_ROUND_SLOTS_MAX     = 10;           // experts per streaming round
    static constexpr int    COLD_COALESCE_MAX_ROUNDS = 3;            // max already-copied rounds joined into one launch
    // Pinned host staging for chat store copies, allocated on first use
    uint8_t*    h_chat_stage = nullptr;
    size_t      h_chat_stage_bytes = 0;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = INT_MAX;
    bool            cold_dec_on = false;
    int             cold_ring_bufs = 0;
    int             cold_host_bufs = 0;
    int             cold_ring_cur = 0;
    int             cold_host_cur = 0;
    int             cold_launch_cur = 0;
    uint8_t*        h_cold_ring[COLD_HOST_BUFS] = {};
    uint8_t*        d_cold_ring[COLD_RING_MAX_BUFS] = {};
    cudaEvent_t     ev_cold_host_h2d[COLD_HOST_BUFS] = {};
    cudaEvent_t     ev_cold_ring_copy[COLD_RING_MAX_BUFS] = {};
    cudaEvent_t     ev_cold_ring_compute[COLD_RING_MAX_BUFS] = {};
    cudaEvent_t     ev_cold_launch_h2d[COLD_STAGE_BUFS] = {};
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};      // non-owning alias of h_cold_ring[0..1]
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};      // non-owning alias of d_cold_ring[0..1]
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};      // non-owning alias of ev_cold_ring_copy[0..1]
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};   // non-owning alias of ev_cold_ring_compute[0..1]

    struct ColdReadyRound {
        int base = 0;
        int n_exp = 0;
        int ring_slot = 0;
    };

    struct ColdStreamer {
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
        bool running = false;
        bool stop = false;
        bool job_active = false;
        bool job_done = true;
        bool abort = false;
        bool job_error = false;
        std::string error_msg;
        const uint8_t* const* expert_srcs = nullptr;
        int n_total = 0;
        size_t eb_total = 0;
        int round_slots = 0;
        int copy_delay_ms = 0;
        int fault_mask = 0;
        bool ring_free[COLD_RING_MAX_BUFS] = {};
        std::vector<ColdReadyRound> ready_q;
        size_t ready_head = 0;
        ~ColdStreamer() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                abort = true;
            }
            cv.notify_all();
            if (worker.joinable()) worker.join();
        }
    };
    std::unique_ptr<ColdStreamer> cold_streamer;

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;
    float*         d_idx_kvarn5_q_rot = nullptr;
    float*         d_kvarn_k_rot = nullptr;
    float*         d_kvarn_v_rot = nullptr;

    // Per-GPU prefill K/V scratch for --kv-resident (shared across all DSA layers and slots on this GPU)
    uint8_t*  d_kv_scratch_k = nullptr;
    uint8_t*  d_kv_scratch_v = nullptr;
    uint16_t* d_kv_scratch_tok_meta = nullptr;
    strata::kernels::KvarnAttnPool* d_kv_scratch_kvarn_desc = nullptr;
    int       kv_scratch_max_rows = 0;
    size_t    kv_scratch_k_row_bytes = 0;
    size_t    kv_scratch_v_row_bytes = 0;
    size_t    kv_scratch_meta_row_bytes = 0;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> expert_graphs;
    std::unordered_set<uint64_t> expert_graph_bad;
    // Rollback descriptors live per-slot in Impl::SlotState (freed in NcEngine::unload).
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    bool            latents_on_host = false;   // h_latent_in holds the latents of the queued layer
    cudaEvent_t     ev_emb_h2d[2] = {};
    cudaEvent_t     ev_streams_in = nullptr;  // this card has taken over the previous card's wide streams
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    // Pinned host ring for async GPU-route expert IDs D2H (drained on existing step stream sync).
    static constexpr int ROUTE_IDS_RING = 128;
    static constexpr int ROUTE_IDS_MAX_ELEMS = 128;
    struct PendingRouteIds {
        MoeLayerWeights* moe = nullptr;
        int ring_slot = 0;
        int T = 0;
        int K = 0;
        int promote_thresh = 0;
    };
    int32_t* h_route_ids_ring = nullptr;
    int      route_ids_cur = 0;
    std::vector<PendingRouteIds> pending_route_ids;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    NcLinearWeight draft_output_w;
    std::vector<int32_t> h_draft_vocab;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    __nv_bfloat16* d_mtp_prev_h = nullptr; // [max_slots * H] scratch for batched lookup MTP catchup
    float*         d_logits = nullptr;
    int            logits_cap = 6;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    float*         d_cand_max = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    // Per-slot elastic DSA caches are tracked in Impl::SlotState.

    // Per-GPU reusable MoE expert buckets (owned by the stage thread driving this GPU)
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void abort_cold_stream() {
        if (cold_streamer) {
            std::unique_lock<std::mutex> lk(cold_streamer->mu);
            if (cold_streamer->job_active || !cold_streamer->job_done) {
                cold_streamer->abort = true;
                cold_streamer->cv.notify_all();
                cold_streamer->cv.wait(lk, [&]() { return !cold_streamer->job_active; });
            }
            cold_streamer->ready_q.clear();
            cold_streamer->ready_head = 0;
            for (int i = 0; i < COLD_RING_MAX_BUFS; ++i) cold_streamer->ring_free[i] = true;
        }
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
    }

    void stop_cold_streamer() {
        if (!cold_streamer) return;
        {
            std::lock_guard<std::mutex> lk(cold_streamer->mu);
            cold_streamer->stop = true;
            cold_streamer->abort = true;
        }
        cold_streamer->cv.notify_all();
        if (cold_streamer->worker.joinable()) cold_streamer->worker.join();
        cold_streamer.reset();
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
    }

    void start_cold_streamer(NcCopyCrew* crew, std::mutex* crew_mu) {
        stop_cold_streamer();
        if (cold_ring_bufs < 3 || cold_host_bufs < 3 || cold_stage_slots <= 0 || !crew) return;
        auto st = std::make_unique<ColdStreamer>();
        for (int i = 0; i < COLD_RING_MAX_BUFS; ++i) st->ring_free[i] = true;
        st->running = true;
        ColdStreamer* sp = st.get();
        st->worker = std::thread([this, sp, crew, crew_mu]() {
            (void)cudaSetDevice(dev_id);
            for (;;) {
                std::unique_lock<std::mutex> lk(sp->mu);
                sp->cv.wait(lk, [&]() { return sp->stop || (sp->job_active && !sp->job_done); });
                if (sp->stop) break;
                const uint8_t* const* srcs_all = sp->expert_srcs;
                const int n_total = sp->n_total;
                const size_t eb_total = sp->eb_total;
                const int rslots = sp->round_slots;
                const int delay_ms = sp->copy_delay_ms;
                const int fmask = sp->fault_mask;
                int n_rounds = (rslots > 0) ? ((n_total + rslots - 1) / rslots) : 0;
                if ((fmask & 4) && n_rounds > 0) --n_rounds;  // test fault: drop last round

                cudaError_t ce = cudaSetDevice(dev_id);
                if (ce != cudaSuccess) {
                    sp->job_error = true;
                    sp->error_msg = std::string("cold streamer cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    sp->job_done = true;
                    sp->job_active = false;
                    sp->cv.notify_all();
                    continue;
                }

                for (int ri = 0; ri < n_rounds; ++ri) {
                    const int rs = cold_ring_cur;
                    sp->cv.wait(lk, [&]() { return sp->stop || sp->abort || sp->ring_free[rs]; });
                    if (sp->stop || sp->abort) break;
                    sp->ring_free[rs] = false;
                    cold_ring_cur = (rs + 1) % cold_ring_bufs;
                    const int hb = cold_host_cur;
                    cold_host_cur = (hb + 1) % cold_host_bufs;
                    lk.unlock();

                    const int base = ri * rslots;
                    const int n_exp = std::min(rslots, n_total - base);
                    ce = cudaEventSynchronize(ev_cold_host_h2d[hb]);
                    if (ce == cudaSuccess) {
                        uint8_t* dsts[COLD_ROUND_SLOTS_MAX];
                        const uint8_t* srcs[COLD_ROUND_SLOTS_MAX];
                        for (int si = 0; si < n_exp; ++si) {
                            dsts[si] = h_cold_ring[hb] + (size_t)si * eb_total;
                            srcs[si] = srcs_all[base + si];
                        }
                        {
                            std::lock_guard<std::mutex> clk(*crew_mu);
                            crew->copy(dsts, srcs, n_exp, eb_total);
                        }
                        if ((fmask & 2) || (fmask == 0 && delay_ms > 0)) {
                            const int spin_ms = (fmask & 2) ? std::max(delay_ms, 5) : delay_ms;
#if !defined(STRATA_USE_HIP)
                            int khz = 0;
                            cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev_id);
                            k_nc_debug_spin_cycles<<<1, 1, 0, copy_stream>>>((uint64_t)spin_ms * (uint64_t)std::max(khz, 100000));
#else
                            std::this_thread::sleep_for(std::chrono::milliseconds(spin_ms));
#endif
                        }
                        if (!(fmask & 1)) {
                            ce = cudaStreamWaitEvent(copy_stream, ev_cold_ring_compute[rs], 0);
                        }
                        if (ce == cudaSuccess) {
                            ce = cudaMemcpyAsync(d_cold_ring[rs], h_cold_ring[hb],
                                                 (size_t)n_exp * eb_total, cudaMemcpyHostToDevice, copy_stream);
                        }
                        if (ce == cudaSuccess) ce = cudaEventRecord(ev_cold_host_h2d[hb], copy_stream);
                        if (ce == cudaSuccess) ce = cudaEventRecord(ev_cold_ring_copy[rs], copy_stream);
                    }

                    lk.lock();
                    if (ce != cudaSuccess) {
                        sp->job_error = true;
                        sp->error_msg = std::string("cold streamer CUDA copy error: ") + cudaGetErrorString(ce);
                        sp->ring_free[rs] = true;
                        break;
                    }
                    if (sp->stop || sp->abort) {
                        sp->ring_free[rs] = true;
                        break;
                    }
                    sp->ready_q.push_back({base, n_exp, rs});
                    sp->cv.notify_all();
                }

                sp->job_done = true;
                sp->job_active = false;
                sp->cv.notify_all();
            }
        });
        cold_streamer = std::move(st);
    }

    // Frees the staging buffers of missing experts; the engine then runs without them.
    void release_cold_stage() {
        stop_cold_streamer();
        auto drop = [&](auto*& p) {
            if (!p) return;
            allocs.erase(std::remove(allocs.begin(), allocs.end(), static_cast<void*>(p)), allocs.end());
            cudaFree(p);
            p = nullptr;
        };
        for (int i = 0; i < COLD_HOST_BUFS; ++i) {
            if (ev_cold_host_h2d[i]) { cudaEventDestroy(ev_cold_host_h2d[i]); ev_cold_host_h2d[i] = nullptr; }
            if (h_cold_ring[i])      { cudaFreeHost(h_cold_ring[i]); h_cold_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_RING_MAX_BUFS; ++i) {
            if (ev_cold_ring_copy[i])    { cudaEventDestroy(ev_cold_ring_copy[i]); ev_cold_ring_copy[i] = nullptr; }
            if (ev_cold_ring_compute[i]) { cudaEventDestroy(ev_cold_ring_compute[i]); ev_cold_ring_compute[i] = nullptr; }
            drop(d_cold_ring[i]);
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            ev_cold_copy[i] = nullptr;
            ev_cold_compute[i] = nullptr;
            h_cold_stage[i] = nullptr;
            d_cold_stage[i] = nullptr;
            if (ev_cold_launch_h2d[i]) { cudaEventDestroy(ev_cold_launch_h2d[i]); ev_cold_launch_h2d[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            drop(d_cold_groups[i]);
            drop(d_cold_tok[i]);
            drop(d_cold_wt[i]);
        }
        cold_stage_slots = 0;
        cold_stage_min_t = INT_MAX;
        cold_dec_on = false;
        cold_ring_bufs = 0;
        cold_host_bufs = 0;
        cold_stage_cur = 0;
        cold_ring_cur = 0;
        cold_host_cur = 0;
        cold_launch_cur = 0;
    }

    void free_all() {
        promo_later = nullptr;
        promo_later_cands.clear();
        latents_on_host = false;
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (expert_stream) { cudaStreamSynchronize(expert_stream); expert_stream_pending = false; }
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        release_cold_stage();
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        draft_output_w = NcLinearWeight{};
        h_draft_vocab.clear();
        d_had_signs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        logits_cap = 6;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        free_host(h_route_ids_ring);
        route_ids_cur = 0;
        pending_route_ids.clear();
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : expert_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        expert_graphs.clear();
        expert_graph_bad.clear();
        // per-slot d_rb_desc freed in NcEngine::unload()
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        if (ev_expert_ready) { cudaEventDestroy(ev_expert_ready); ev_expert_ready = nullptr; }
        if (ev_expert_done) { cudaEventDestroy(ev_expert_done); ev_expert_done = nullptr; }
        h2d_groups_pending = false;
        expert_stream_pending = false;
        for (int b = 0; b < 2; ++b) {
            if (ev_emb_h2d[b]) { cudaEventDestroy(ev_emb_h2d[b]); ev_emb_h2d[b] = nullptr; }
        }
        if (ev_streams_in) { cudaEventDestroy(ev_streams_in); ev_streams_in = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (expert_stream) { cudaStreamDestroy(expert_stream); expert_stream = nullptr; }
        if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    std::unordered_map<int, float*> d_had_signs; // Prism Hadamard explicit sign vectors on peer GPU
    const float* had_signs_for(int width) const {
        auto it = d_had_signs.find(width);
        return (it != d_had_signs.end()) ? it->second : nullptr;
    }
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            d_had_signs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    uint16_t* h_emb_stage[2] = {};         // double-buffered pinned embedding staging
    int       emb_stage_gpu[2] = {-1, -1}; // GPU index whose ev_emb_h2d[b] guards h_emb_stage[b]
    float*    h_streams_bridge = nullptr;  // pinned
    int       streams_bridge_gpu = -1;     // card whose ev_streams_in guards h_streams_bridge
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller
    bool gpu_route_on = false;
    bool elastic_resize_in_progress = false;
    int  debug_expert_stream_delay_ms = 0;
    int  debug_streams_in_delay_ms = 0;  // test only: the next card takes the wide streams this much later
    int  debug_cold_stream_delay_ms = 0;
    int  debug_cold_stream_fault_mask = 0;
    bool debug_disable_multi_m24 = false;
    std::mutex copy_crew_mu;

    static bool init_moe_gpu_route_table(GpuCtx& g, MoeLayerWeights& m, std::string& err) {
        const size_t E = m.expert_to_slot.size();
        int resident = 0;
        for (size_t e = 0; e < E; ++e) {
            if (m.expert_to_slot[e] >= 0) ++resident;
        }
        m.vram_resident_count = resident;
        m.d_exp_w1_ptrs = nullptr;
        m.d_exp_w2_ptrs = nullptr;
        m.h_exp_w1_ptrs.clear();
        m.h_exp_w2_ptrs.clear();
        if (!m.is_tq2_t || !m.tq_dispatch.valid() || m.d_expert_pool == nullptr || E == 0) {
            return true;
        }
        cudaSetDevice(g.dev_id);
        m.d_exp_w1_ptrs = g.dev_alloc<const uint8_t*>(E, err);
        if (!m.d_exp_w1_ptrs) return false;
        m.d_exp_w2_ptrs = g.dev_alloc<const uint8_t*>(E, err);
        if (!m.d_exp_w2_ptrs) return false;
        m.h_exp_w1_ptrs.assign(E, nullptr);
        m.h_exp_w2_ptrs.assign(E, nullptr);
        for (size_t e = 0; e < E; ++e) {
            const int sl = m.expert_to_slot[e];
            if (sl >= 0) {
                m.h_exp_w1_ptrs[e] = m.gpu_w1_p(sl, m.eb);
                m.h_exp_w2_ptrs[e] = m.gpu_w2_p(sl, m.eb);
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(m.d_exp_w1_ptrs, m.h_exp_w1_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(m.d_exp_w2_ptrs, m.h_exp_w2_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        return true;
    }

    static void drain_pending_route_ids(GpuCtx& g, NcStats& stats) {
        if (g.pending_route_ids.empty() || g.h_route_ids_ring == nullptr) {
            g.pending_route_ids.clear();
            return;
        }
        for (const auto& item : g.pending_route_ids) {
            MoeLayerWeights& m = *item.moe;
            const int E = (int)m.expert_to_slot.size();
            const int T = item.T;
            const int K = item.K;
            if (T <= GpuCtx::SINGLE_D2H_MAX_T && item.promote_thresh > 0 && !m.expert_hits.empty()) {
                if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                    for (auto& h : m.expert_hits) h >>= 1;
                }
                m.heat_rows += (uint64_t)T;
            }
            const int32_t* h_ids = g.h_route_ids_ring + (size_t)item.ring_slot * GpuCtx::ROUTE_IDS_MAX_ELEMS;
            const int N = T * K;
            for (int i = 0; i < N; ++i) {
                const int e = h_ids[i];
                if (e < 0 || e >= E) continue;
                stats.total_expert_lookups++;
                if (T == 1 && (size_t)e < m.expert_hits.size()) m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                const int slot = m.expert_to_slot[(size_t)e];
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                }
            }
        }
        g.pending_route_ids.clear();
    }

    void drain_all_pending_route_ids(NcStats& stats) {
        for (auto& g : gpus) {
            drain_pending_route_ids(g, stats);
        }
    }

    static void discard_pending_route_ids(GpuCtx& g) {
        if (g.pending_route_ids.empty() && !g.expert_stream_pending) return;
        int prev_dev = -1;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(g.dev_id);
        if (g.expert_stream_pending && g.expert_stream) {
            cudaStreamSynchronize(g.expert_stream);
            g.expert_stream_pending = false;
        }
        if (!g.pending_route_ids.empty() && g.stream) {
            cudaStreamSynchronize(g.stream);
        }
        if (prev_dev >= 0 && prev_dev != g.dev_id) cudaSetDevice(prev_dev);
        g.pending_route_ids.clear();
    }

    void discard_all_pending_route_ids() {
        for (auto& g : gpus) {
            discard_pending_route_ids(g);
        }
    }

    struct ScopedPendingRouteGuard {
        Impl* impl = nullptr;
        GpuCtx* gpu = nullptr;
        bool armed = true;
        explicit ScopedPendingRouteGuard(Impl* im) : impl(im) {}
        explicit ScopedPendingRouteGuard(GpuCtx* g) : gpu(g) {}
        void dismiss() noexcept { armed = false; }
        ~ScopedPendingRouteGuard() {
            if (!armed) return;
            if (gpu) discard_pending_route_ids(*gpu);
            else if (impl) impl->discard_all_pending_route_ids();
        }
    };
    int  eff_kv_resident       = 0;     // active resident rows per DSA layer (0 when off or max_ctx <= kv_resident)
    bool eff_kv_resident_lazy  = false; // true when per-slot lazy host pinning is active
    int  eff_kv_resident_chunk = 0;     // page-aligned lazy host chunk size in rows

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. Bounded by `max_entries`; when full, syncs g.stream and clears the cache before capturing.
    // A capture that fails marks the key and runs eagerly. False only when a graph launch fails.
    template <class F>
    bool run_graph_cached(GpuCtx& g,
                          std::unordered_map<uint64_t, cudaGraphExec_t>& cache,
                          std::unordered_set<uint64_t>& bad,
                          size_t max_entries,
                          uint64_t key, F&& body, NcStats& stats, std::string& err) {
        auto it = cache.find(key);
        bool captured_now = false;
        if (it == cache.end()) {
            if (bad.count(key)) { body(); return true; }
            if (max_entries > 0 && cache.size() >= max_entries) {
                if (g.stream) cudaStreamSynchronize(g.stream);
                for (auto& kv : cache) if (kv.second) cudaGraphExecDestroy(kv.second);
                cache.clear();
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            (void)cudaGetLastError();
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (cudaPeekAtLastError() == cudaErrorNoKernelImageForDevice) {
                if (graph) cudaGraphDestroy(graph);
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g.dev_id) + " (" + g.dev_name +
                      ", sm_" + std::to_string(g.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g.sm_version);
                return false;
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                bad.insert(key);
                stats.cuda_graph_failures++;
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = cache.emplace(key, exec).first;
            captured_now = true;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        if (captured_now) stats.cuda_graph_captures++;
        else              stats.cuda_graph_replays++;
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int tq_expert_count = 0;
    int sk_expert_count = 0;
    NcHadamardSpec hadamard;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]
    std::chrono::steady_clock::time_point eprof_saved_at{};
    uint64_t eprof_saved_hits = 0; // hits already in the file: an idle server does not write it again

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    static constexpr size_t kChatStageBytes = 16ull * 1024ull * 1024ull;

    static bool ensure_chat_stage(GpuCtx& g, std::string& err) {
        if (g.h_chat_stage && g.h_chat_stage_bytes >= kChatStageBytes) return true;
        cudaError_t ce = cudaSetDevice(g.dev_id);
        if (ce != cudaSuccess) {
            err = std::string("chat stage cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return false;
        }
        void* p = nullptr;
        ce = cudaHostAlloc(&p, kChatStageBytes, cudaHostAllocDefault);
        if (ce != cudaSuccess) {
            err = std::string("chat stage cudaHostAlloc failed: ") + cudaGetErrorString(ce);
            return false;
        }
        g.h_chat_stage = static_cast<uint8_t*>(p);
        g.h_chat_stage_bytes = kChatStageBytes;
        return true;
    }

    static bool copy_d2h_staged(GpuCtx& g, uint8_t* dst, const void* src_dev, size_t nbytes, std::string& err) {
        if (nbytes == 0) return true;
        if (!ensure_chat_stage(g, err)) return false;
        cudaError_t ce = cudaSetDevice(g.dev_id);
        if (ce != cudaSuccess) {
            err = std::string("copy_d2h_staged cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return false;
        }
        const uint8_t* src = static_cast<const uint8_t*>(src_dev);
        size_t off = 0;
        while (off < nbytes) {
            const size_t chunk = std::min(g.h_chat_stage_bytes, nbytes - off);
            ce = cudaMemcpyAsync(g.h_chat_stage, src + off, chunk, cudaMemcpyDeviceToHost, g.stream);
            if (ce != cudaSuccess) {
                err = std::string("copy_d2h_staged D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ce = cudaStreamSynchronize(g.stream);
            if (ce != cudaSuccess) {
                err = std::string("copy_d2h_staged sync failed: ") + cudaGetErrorString(ce);
                return false;
            }
            std::memcpy(dst + off, g.h_chat_stage, chunk);
            off += chunk;
        }
        return true;
    }

    static bool copy_h2d_staged(GpuCtx& g, void* dst_dev, const uint8_t* src, size_t nbytes, std::string& err) {
        if (nbytes == 0) return true;
        if (!ensure_chat_stage(g, err)) return false;
        cudaError_t ce = cudaSetDevice(g.dev_id);
        if (ce != cudaSuccess) {
            err = std::string("copy_h2d_staged cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return false;
        }
        uint8_t* dst = static_cast<uint8_t*>(dst_dev);
        size_t off = 0;
        while (off < nbytes) {
            const size_t chunk = std::min(g.h_chat_stage_bytes, nbytes - off);
            std::memcpy(g.h_chat_stage, src + off, chunk);
            ce = cudaMemcpyAsync(dst + off, g.h_chat_stage, chunk, cudaMemcpyHostToDevice, g.stream);
            if (ce != cudaSuccess) {
                err = std::string("copy_h2d_staged H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ce = cudaStreamSynchronize(g.stream);
            if (ce != cudaSuccess) {
                err = std::string("copy_h2d_staged sync failed: ") + cudaGetErrorString(ce);
                return false;
            }
            off += chunk;
        }
        return true;
    }

    static uint8_t* streamed_host_ptr(const DsaCache& dc, const void* dev_mapped_ptr) {
        if (!dc.streamed || !dc.host_buf.ptr || !dc.host_buf.dev_ptr || !dev_mapped_ptr) return nullptr;
        const ptrdiff_t off = static_cast<const uint8_t*>(dev_mapped_ptr) - dc.host_buf.dev_ptr;
        return dc.host_buf.ptr + off;
    }

    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        uint64_t created_seq = 0;
        uint64_t part_id = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::shared_ptr<const NcCheckpointData> data;
        int ring_slot = -1;
        uint64_t ring_gen = 0;
    };
    struct SlotState {
        std::vector<GdpState> gdp_states;       // [num_gdp_layers]
        std::vector<DsaCache> dsa_caches;       // [num_dsa_layers]
        DsaCache mtp_cache;                     // MTP layer DSA cache (when mtp.loaded)
        int mtp_pos = 0;
        __nv_bfloat16* d_saved_last_h = nullptr; // [H] on last GPU
        int cur_pos = 0;
        std::vector<int> active_tokens;
        std::vector<PrefixCheckpoint> checkpoints;
        NcPrefixKvTracker prefix_kv;
        std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
        size_t suffix_synced_len = 0;
        double mtp_accept_ema = 0.70;
        int mtp_eff_depth = 3;
        int mtp_cooldown = 0;
        // Per-GPU MTP verify rollback descriptors for this slot's GDP blocks
        std::vector<NcRollbackDesc*> d_rb_desc;
        NcRollbackDesc* d_pipe_rb_desc[2][2] = {};   // [pipeline buffer][card], from pipe_hist
        int n_pipe_rb_desc[2] = {};
        // Per-card rollback descriptors for non-MoE GDP blocks in duo mode (dst=sl.gdp_states, src=ds.owner_hist)
        NcRollbackDesc* d_duo_owner_rb_desc[2] = {};
        int n_duo_owner_rb_desc[2] = {};
        size_t duo_owner_rb_max_bytes[2] = {};
        std::vector<int> n_rb_desc;
        std::vector<size_t> rb_max_bytes;
        // Per-GPU elastic VMM tracking for this slot's DSA caches
        std::vector<std::vector<DsaCache*>> elastic_dsas;
        std::vector<int> kv_mapped_tokens;
        // Per-GPU CUDA graph cache for this slot's single-slot decode/verify segments (freed with slot state)
        std::vector<std::unordered_map<uint64_t, cudaGraphExec_t>> seg_graphs;
        std::vector<std::unordered_set<uint64_t>> seg_graph_bad;
        // Debug hook for lazy host pinning tests: fail any registration exceeding this row (-1 = off)
        int kv_debug_fail_pos = -1;
        int kv_debug_fail_layer = -1;
        // Chat store delta-tracking per slot
        uint64_t chat_id = 0;
        int saved_trunk_rows = 0;
        int saved_mtp_rows = 0;
        std::vector<NcSlotSegRef> saved_trunk_segs;
        std::vector<NcSlotSegRef> saved_mtp_segs;
        uint64_t ckpt_seq_counter = 0;
        bool gdp_on_helper = false;
        bool duo_disabled_for_slot = false;

        void clamp_saved_trunk(int row_limit) {
            const int aligned = (row_limit > 0) ? ((row_limit / kNcChatGroupRows) * kNcChatGroupRows) : 0;
            if (aligned < saved_trunk_rows) saved_trunk_rows = aligned;
            while (!saved_trunk_segs.empty() && saved_trunk_segs.back().row_end > saved_trunk_rows) {
                if (saved_trunk_segs.back().row_begin >= saved_trunk_rows) {
                    saved_trunk_segs.pop_back();
                } else {
                    saved_trunk_segs.back().row_end = saved_trunk_rows;
                }
            }
        }
        void clamp_saved_mtp(int row_limit) {
            const int aligned = (row_limit > 0) ? ((row_limit / kNcChatGroupRows) * kNcChatGroupRows) : 0;
            if (aligned < saved_mtp_rows) saved_mtp_rows = aligned;
            while (!saved_mtp_segs.empty() && saved_mtp_segs.back().row_end > saved_mtp_rows) {
                if (saved_mtp_segs.back().row_begin >= saved_mtp_rows) {
                    saved_mtp_segs.pop_back();
                } else {
                    saved_mtp_segs.back().row_end = saved_mtp_rows;
                }
            }
        }
        void clear_store_binding() {
            chat_id = 0;
            saved_trunk_rows = 0;
            saved_mtp_rows = 0;
            saved_trunk_segs.clear();
            saved_mtp_segs.clear();
        }
    };

    void destroy_slot_graphs(SlotState& sl) {
        const size_t ng = std::min(sl.seg_graphs.size(), gpus.size());
        for (size_t gi = 0; gi < ng; ++gi) {
            auto& g = gpus[gi];
            if (!sl.seg_graphs[gi].empty()) {
                cudaSetDevice(g.dev_id);
                if (g.stream) cudaStreamSynchronize(g.stream);
                for (auto& kv : sl.seg_graphs[gi]) {
                    if (kv.second) cudaGraphExecDestroy(kv.second);
                }
                sl.seg_graphs[gi].clear();
            }
            if (gi < sl.seg_graph_bad.size()) sl.seg_graph_bad[gi].clear();
        }
    }

    void destroy_all_graphs() {
        for (auto& sl : slots) destroy_slot_graphs(sl);
        for (auto& g : gpus) {
            if (!g.expert_graphs.empty()) {
                cudaSetDevice(g.dev_id);
                if (g.stream) cudaStreamSynchronize(g.stream);
                for (auto& kv : g.expert_graphs) {
                    if (kv.second) cudaGraphExecDestroy(kv.second);
                }
                g.expert_graphs.clear();
            }
            g.expert_graph_bad.clear();
        }
    }
    std::vector<SlotState> slots;

    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }
    static int64_t kv_chunks_for_idx(int tokens, int idx_dim, NcIdxKvType idx_kv_type, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)nc_idx_kv_buffer_bytes(tokens, idx_dim, idx_kv_type);
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->set_expert_slot(e, -1, g.stream);
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t k_row_b = nc_kv_k_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, k_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, v_row_b, gran);
        const int64_t ci = kv_chunks_for_idx(tokens, cfg.dsa_head_dim, dc.idx_kv_type, gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (stats != nullptr && reserve_bytes > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < reserve_bytes + (size_t)gran) {
                    uint64_t bh = borrow_expert_chunk(g, *stats);
                    if (bh != 0) return bh;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_kvarn_aux(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts,
                         uint16_t* host_tok_meta_ptr, std::string& err) {
        if (!nc_kv_is_kvarn(dc.kv_type)) return true;
        const size_t slices   = (size_t)(cfg.head_dim / strata::kernels::KVARN_RECORD_DIM);
        const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(opts.max_ctx);
        const size_t stage_el = (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                                (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg.head_dim;
        const size_t vram_rows = dc.streamed ? (size_t)dc.resident_rows : (size_t)opts.max_ctx;
        auto& kv = dc.kvarn;
        kv.k_codes  = static_cast<uint8_t*>(dc.k_cache);
        kv.v_codes  = static_cast<uint8_t*>(dc.v_cache);
        kv.k_bits   = nc_kv_kvarn_k_bits(dc.kv_type);
        kv.v_bits   = nc_kv_kvarn_v_bits(dc.kv_type);
        kv.head_dim = cfg.head_dim;
        kv.max_ctx  = opts.max_ctx;
        if (!(kv.tok_meta = g.dev_alloc<uint16_t>(vram_rows * slices * 4u, err))) return false;
        if (!(kv.grp_meta = g.dev_alloc<uint16_t>(n_groups * slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM, err))) return false;
        if (!(kv.k_stage  = g.dev_alloc<uint16_t>(stage_el, err))) return false;
        if (!(kv.v_stage  = g.dev_alloc<uint16_t>(stage_el, err))) return false;
        if (!(kv.meta     = g.dev_alloc<int32_t>(strata::kernels::KVARN_META_INTS, err))) return false;
        if (!(kv.desc     = g.dev_alloc<strata::kernels::KvarnAttnPool>(1, err))) return false;
        if (dc.streamed) {
            kv.host_k_codes  = static_cast<uint8_t*>(dc.host_k_cache);
            kv.host_v_codes  = static_cast<uint8_t*>(dc.host_v_cache);
            kv.host_tok_meta = host_tok_meta_ptr;
            kv.page_table    = dc.stream_map.page_table;
            if (!(kv.host_desc = g.dev_alloc<strata::kernels::KvarnAttnPool>(1, err))) return false;
        }
        nc_kvarn_init_state(kv, g.stream);
        return true;
    }

    bool alloc_idx_kvarn5_aux(GpuCtx& g, DsaCache& dc, const NcEngineOpts& opts, std::string& err) {
        if (dc.idx_kv_type != NcIdxKvType::KVARN5) return true;
        auto& ik = dc.idx_kvarn5;
        ik.groups  = static_cast<uint8_t*>(dc.idx_k_cache);
        ik.max_ctx = opts.max_ctx;
        const size_t stage_el = (size_t)NC_IDX_KVARN5_STAGE_GROUPS *
                                (size_t)NC_IDX_KVARN5_GROUP * 128u;
        if (!(ik.stage = g.dev_alloc<uint16_t>(stage_el, err))) return false;
        if (!(ik.meta  = g.dev_alloc<int32_t>(NC_IDX_KVARN5_META_INTS, err))) return false;
        nc_idx_kvarn5_init_state(ik, g.stream);
        return true;
    }

    static NcKvType resolve_layer_kv_type(int dsa_layer_idx, const NcEngineOpts& opts) {
        if (dsa_layer_idx >= 0 && dsa_layer_idx < (int)opts.kv_type_layers.size()) {
            return opts.kv_type_layers[(size_t)dsa_layer_idx];
        }
        return opts.kv_type;
    }

    static NcIdxKvType resolve_layer_idx_kv_type(int dsa_layer_idx, const NcEngineOpts& opts) {
        if (dsa_layer_idx >= 0 && dsa_layer_idx < (int)opts.idx_kv_type_layers.size()) {
            return opts.idx_kv_type_layers[(size_t)dsa_layer_idx];
        }
        return opts.idx_kv_type;
    }

    bool alloc_dsa_cache(GpuCtx& g, int gi, SlotState& sl, DsaCache& dc, const NcConfig& cfg,
                         const NcEngineOpts& opts, int active_kv_resident,
                         NcKvType layer_kv_type, NcIdxKvType layer_idx_kv_type, std::string& err) {
        dc.kv_type = layer_kv_type;
        dc.idx_kv_type = layer_idx_kv_type;
        const size_t k_row_b = nc_kv_k_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t idx_buf_b = nc_idx_kv_buffer_bytes(opts.max_ctx, cfg.dsa_head_dim, dc.idx_kv_type);
        if (active_kv_resident > 0) {
            dc.streamed = true;
            dc.resident_rows = active_kv_resident;
            const bool is_kvarn = nc_kv_is_kvarn(dc.kv_type);
            const size_t slices = is_kvarn ? (size_t)(cfg.head_dim / strata::kernels::KVARN_RECORD_DIM) : 0u;
            const size_t tok_meta_row_b = is_kvarn ? (slices * 4u * sizeof(uint16_t)) : 0u;
            dc.row_bytes_total = k_row_b + v_row_b + tok_meta_row_b;

            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)active_kv_resident * k_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)active_kv_resident * v_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<uint8_t>(idx_buf_b, err))) return false;

            const size_t map_b = nc_kv_stream_map_bytes(opts.max_ctx, active_kv_resident);
            uint8_t* map_arena = g.dev_alloc<uint8_t>(map_b, err);
            if (!map_arena) return false;
            dc.stream_map = nc_kv_stream_bind_map(map_arena, opts.max_ctx, active_kv_resident);
            nc_kv_stream_reset(dc.stream_map, g.stream);

            uint16_t* host_tok_meta_ptr = nullptr;
            if (eff_kv_resident_lazy) {
                const size_t row_b[3] = { k_row_b, v_row_b, tok_meta_row_b };
                const int n_reg = is_kvarn ? 3 : 2;
                if (!nc_kv_pinned_reserve_lazy(opts.max_ctx, eff_kv_resident_chunk, row_b, n_reg, dc.host_buf, err)) {
                    return false;
                }
                uint8_t* hdev = dc.host_buf.dev_ptr;
                dc.host_k_cache = hdev + dc.host_buf.reg_off[0];
                dc.host_v_cache = hdev + dc.host_buf.reg_off[1];
                host_tok_meta_ptr = is_kvarn
                    ? reinterpret_cast<uint16_t*>(hdev + dc.host_buf.reg_off[2])
                    : nullptr;
            } else {
                auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };
                const size_t hk_bytes = align16((size_t)opts.max_ctx * k_row_b);
                const size_t hv_bytes = align16((size_t)opts.max_ctx * v_row_b);
                const size_t hm_bytes = is_kvarn ? align16((size_t)opts.max_ctx * tok_meta_row_b) : 0u;
                const size_t total_host_b = hk_bytes + hv_bytes + hm_bytes;
                if (!nc_kv_pinned_alloc(total_host_b, dc.host_buf, err)) return false;

                uint8_t* hdev = dc.host_buf.dev_ptr;
                dc.host_k_cache = hdev;
                dc.host_v_cache = hdev + hk_bytes;
                host_tok_meta_ptr = is_kvarn
                    ? reinterpret_cast<uint16_t*>(hdev + hk_bytes + hv_bytes)
                    : nullptr;
            }

            if (!alloc_kvarn_aux(g, dc, cfg, opts, host_tok_meta_ptr, err)) return false;
            if (!alloc_idx_kvarn5_aux(g, dc, opts, err)) return false;

            dc.copy_runs = NcKvCopyRuns{};
            dc.copy_runs.src[0] = static_cast<const uint8_t*>(dc.host_k_cache);
            dc.copy_runs.dst[0] = static_cast<uint8_t*>(dc.k_cache);
            dc.copy_runs.len[0] = (int)k_row_b;
            dc.copy_runs.src[1] = static_cast<const uint8_t*>(dc.host_v_cache);
            dc.copy_runs.dst[1] = static_cast<uint8_t*>(dc.v_cache);
            dc.copy_runs.len[1] = (int)v_row_b;
            dc.copy_runs.n = 2;
            if (is_kvarn) {
                dc.copy_runs.src[2] = reinterpret_cast<const uint8_t*>(host_tok_meta_ptr);
                dc.copy_runs.dst[2] = reinterpret_cast<uint8_t*>(dc.kvarn.tok_meta);
                dc.copy_runs.len[2] = (int)tok_meta_row_b;
                dc.copy_runs.n = 3;
            }
            return true;
        }
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * k_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * v_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<uint8_t>(idx_buf_b, err))) return false;
            if (!alloc_kvarn_aux(g, dc, cfg, opts, nullptr, err)) return false;
            return alloc_idx_kvarn5_aux(g, dc, opts, err);
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * k_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * v_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)idx_buf_b)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<void*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, 0, err)) return false;
        if (!alloc_kvarn_aux(g, dc, cfg, opts, nullptr, err)) return false;
        if (!alloc_idx_kvarn5_aux(g, dc, opts, err)) return false;
        sl.elastic_dsas[(size_t)gi].push_back(&dc);
        sl.kv_mapped_tokens[(size_t)gi] = std::max(sl.kv_mapped_tokens[(size_t)gi], init_tok);
        return true;
    }

    // KVarN keeps the rows of a group that is not full yet only in its uncompressed stage. A reset gives those rows
    // up, so checkpoints that end inside such a group cannot be restored any more.
    // kv_tokens / mtp_kv_tokens cover every row written so far: a group they cover fully has been compressed.
    static void drop_unsealed_checkpoints(SlotState& sl) {
        auto uses_kvarn = [](const DsaCache& dc) {
            return nc_kv_is_kvarn(dc.kv_type) || dc.idx_kv_type == NcIdxKvType::KVARN5;
        };
        if (!uses_kvarn(sl.mtp_cache) && std::none_of(sl.dsa_caches.begin(), sl.dsa_caches.end(), uses_kvarn)) return;
        auto lost = [](int cp_pos, size_t written) {
            return (cp_pos & 127) != 0 && written < (size_t)(cp_pos | 127) + 1;
        };
        sl.checkpoints.erase(
            std::remove_if(sl.checkpoints.begin(), sl.checkpoints.end(), [&](const PrefixCheckpoint& c) {
                return lost(c.pos, sl.prefix_kv.kv_tokens.size()) ||
                       lost(c.mtp_pos, sl.prefix_kv.mtp_kv_tokens.size());
            }),
            sl.checkpoints.end());
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.expert_stream) {
            cudaStreamSynchronize(g.expert_stream);
            g.expert_stream_pending = false;
        }
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->set_expert_slot(c, sl, g.stream);
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped_slot(SlotState& sl, int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        struct ScopedResize { bool& f; explicit ScopedResize(bool& x) : f(x) { f = true; } ~ScopedResize() { f = false; } } resize_guard(elastic_resize_in_progress);
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (int gi = 0; gi < (int)gpus.size(); ++gi) {
            auto& g = gpus[(size_t)gi];
            if (sl.elastic_dsas[(size_t)gi].empty() || target <= sl.kv_mapped_tokens[(size_t)gi]) continue;
            drain_elastic_gpu(g);
            drain_pending_route_ids(g, stats);
            for (DsaCache* dc : sl.elastic_dsas[(size_t)gi]) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, reserve_bytes, err)) return false;
            }
            sl.kv_mapped_tokens[(size_t)gi] = target;
        }
        return true;
    }

    void shrink_kv_to_init_slot(SlotState& sl, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        struct ScopedResize { bool& f; explicit ScopedResize(bool& x) : f(x) { f = true; } ~ScopedResize() { f = false; } } resize_guard(elastic_resize_in_progress);
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (int gi = 0; gi < (int)gpus.size(); ++gi) {
            auto& g = gpus[(size_t)gi];
            if (sl.elastic_dsas[(size_t)gi].empty() || sl.kv_mapped_tokens[(size_t)gi] <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            drain_pending_route_ids(g, stats);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : sl.elastic_dsas[(size_t)gi]) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t k_row_b = nc_kv_k_row_bytes(cfg.head_dim, dc->kv_type);
                const size_t v_row_b = nc_kv_v_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, k_row_b);
                shrink_one(dc->v_vmm, v_row_b);
                {
                    const int64_t keep = kv_chunks_for_idx(init_tok, cfg.dsa_head_dim, dc->idx_kv_type, gran);
                    for (int64_t c = dc->idx_vmm.chunks() - 1; c >= keep; --c) {
                        uint64_t h = dc->idx_vmm.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                }
            }
            sl.kv_mapped_tokens[(size_t)gi] = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)sl.prefix_kv.kv_tokens.size() > init_tok) sl.prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)sl.prefix_kv.mtp_kv_tokens.size() > init_tok) sl.prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            sl.clamp_saved_trunk(init_tok);
            sl.clamp_saved_mtp(init_tok);
            sl.checkpoints.erase(
                std::remove_if(sl.checkpoints.begin(), sl.checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                sl.checkpoints.end());
        }
    }

    struct KvPinSnapshot {
        int slot_idx = -1;
        std::vector<int> prev_chunks;
    };

    KvPinSnapshot snapshot_kv_host_pinned_slot(int slot_idx) const {
        KvPinSnapshot snap;
        if (slot_idx < 0 || slot_idx >= (int)slots.size()) return snap;
        snap.slot_idx = slot_idx;
        const auto& sl = slots[(size_t)slot_idx];
        snap.prev_chunks.reserve(sl.dsa_caches.size() + 1u);
        for (const auto& dc : sl.dsa_caches) {
            if (dc.streamed && dc.host_buf.lazy) snap.prev_chunks.push_back(dc.host_buf.pinned_chunks);
        }
        if (mtp.loaded && sl.mtp_cache.streamed && sl.mtp_cache.host_buf.lazy) {
            snap.prev_chunks.push_back(sl.mtp_cache.host_buf.pinned_chunks);
        }
        return snap;
    }

    void restore_kv_host_pinned_slot(const KvPinSnapshot& snap) {
        if (snap.slot_idx < 0 || snap.slot_idx >= (int)slots.size()) return;
        auto& sl = slots[(size_t)snap.slot_idx];
        size_t k = 0;
        for (auto& dc : sl.dsa_caches) {
            if (dc.streamed && dc.host_buf.lazy && k < snap.prev_chunks.size()) {
                nc_kv_pinned_shrink_chunks(dc.host_buf, snap.prev_chunks[k++]);
            }
        }
        if (mtp.loaded && sl.mtp_cache.streamed && sl.mtp_cache.host_buf.lazy && k < snap.prev_chunks.size()) {
            nc_kv_pinned_shrink_chunks(sl.mtp_cache.host_buf, snap.prev_chunks[k++]);
        }
    }

    bool ensure_kv_host_pinned_slot(int slot_idx, int need_rows, std::string& err) {
        if (!eff_kv_resident_lazy || eff_kv_resident <= 0 || need_rows <= 0) return true;
        if (slot_idx < 0 || slot_idx >= (int)slots.size()) return true;
        auto& sl = slots[(size_t)slot_idx];

        std::vector<DsaCache*> caches;
        caches.reserve(sl.dsa_caches.size() + 1u);
        for (auto& dc : sl.dsa_caches) {
            if (dc.streamed && dc.host_buf.lazy) caches.push_back(&dc);
        }
        if (mtp.loaded && sl.mtp_cache.streamed && sl.mtp_cache.host_buf.lazy) {
            caches.push_back(&sl.mtp_cache);
        }
        if (caches.empty()) return true;

        std::vector<int> prev_chunks(caches.size(), 0);
        for (size_t i = 0; i < caches.size(); ++i) {
            prev_chunks[i] = caches[i]->host_buf.pinned_chunks;
        }
        for (size_t i = 0; i < caches.size(); ++i) {
            std::string inner_err;
            const int layer_fail_pos =
                (sl.kv_debug_fail_layer < 0 || sl.kv_debug_fail_layer == (int)i)
                    ? sl.kv_debug_fail_pos : -1;
            if (!nc_kv_pinned_ensure_rows(caches[i]->host_buf, need_rows, layer_fail_pos, inner_err)) {
                for (size_t j = i; j > 0; --j) {
                    nc_kv_pinned_shrink_chunks(caches[j - 1]->host_buf, prev_chunks[j - 1]);
                }
                err = "no pinned RAM left for slot " + std::to_string(slot_idx) +
                      " at position " + std::to_string(need_rows);
                if (!inner_err.empty()) err += " (" + inner_err + ")";
                return false;
            }
        }
        return true;
    }

    // Caller must synchronize all GPU streams accessing `sl` before calling.
    void shrink_kv_host_pinned_slot(SlotState& sl, int keep_rows, bool force_exact) {
        if (!eff_kv_resident_lazy || eff_kv_resident <= 0) return;
        constexpr int kHysteresisChunks = 1;
        bool any_shrunk = false;
        int new_extent = 0;

        auto shrink_dc = [&](DsaCache& dc) {
            if (!dc.streamed || !dc.host_buf.lazy || dc.host_buf.chunk_rows <= 0) return;
            const int clamped = std::max(0, std::min(keep_rows, dc.host_buf.max_rows));
            const int need_chunks = (clamped > 0)
                ? ((clamped + dc.host_buf.chunk_rows - 1) / dc.host_buf.chunk_rows) : 0;
            const int target_chunks = force_exact
                ? need_chunks
                : std::min(dc.host_buf.total_chunks, need_chunks + kHysteresisChunks);
            if (dc.host_buf.pinned_chunks > target_chunks) {
                nc_kv_pinned_shrink_chunks(dc.host_buf, target_chunks);
                const int dc_extent = std::min(dc.host_buf.max_rows, target_chunks * dc.host_buf.chunk_rows);
                new_extent = any_shrunk ? std::min(new_extent, dc_extent) : dc_extent;
                any_shrunk = true;
            }
        };

        for (auto& dc : sl.dsa_caches) shrink_dc(dc);
        if (mtp.loaded) shrink_dc(sl.mtp_cache);

        if (any_shrunk) {
            if ((int)sl.prefix_kv.kv_tokens.size() > new_extent) sl.prefix_kv.kv_tokens.resize((size_t)new_extent);
            if ((int)sl.prefix_kv.mtp_kv_tokens.size() > new_extent) sl.prefix_kv.mtp_kv_tokens.resize((size_t)new_extent);
            sl.clamp_saved_trunk(new_extent);
            sl.clamp_saved_mtp(new_extent);
            sl.checkpoints.erase(
                std::remove_if(sl.checkpoints.begin(), sl.checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > new_extent || c.mtp_pos > new_extent;
                }),
                sl.checkpoints.end());
        }
    }

    uint64_t slot_kv_pinned_bytes(const SlotState& sl) const {
        uint64_t sum = 0;
        for (const auto& dc : sl.dsa_caches) {
            if (dc.streamed) sum += (uint64_t)dc.host_buf.pinned_bytes;
        }
        if (mtp.loaded && sl.mtp_cache.streamed) sum += (uint64_t)sl.mtp_cache.host_buf.pinned_bytes;
        return sum;
    }

    uint64_t slot_kv_reserved_bytes(const SlotState& sl) const {
        uint64_t sum = 0;
        for (const auto& dc : sl.dsa_caches) {
            if (dc.streamed) sum += (uint64_t)dc.host_buf.bytes;
        }
        if (mtp.loaded && sl.mtp_cache.streamed) sum += (uint64_t)sl.mtp_cache.host_buf.bytes;
        return sum;
    }

    static void sync_suffix_and_append(SlotState& sl, const std::vector<int>& committed, int pending_token) {
        if (!sl.suffix_drafter) return;
        if (committed.size() < sl.suffix_synced_len) {
            sl.suffix_drafter->reset();
            sl.suffix_synced_len = 0;
        }
        for (size_t i = sl.suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) sl.suffix_drafter->append((int32_t)committed[i]);
        }
        sl.suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            sl.suffix_drafter->append((int32_t)pending_token);
            sl.suffix_synced_len += 1;
        }
    }

    std::unique_ptr<BatchSamplePool> emb_pool;  // built on the first long prompt

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        constexpr int ROWS = 64;
        if (T < 4 * ROWS) {
            stage_token_embedding_rows(ids, 0, T, H, V, dst_bf16);
            return;
        }
        if (!emb_pool) {
            const int hw = (int)std::thread::hardware_concurrency();
            emb_pool = std::make_unique<BatchSamplePool>(std::clamp(hw / 2, 1, 8));
        }
        emb_pool->run((size_t)((T + ROWS - 1) / ROWS), [&](size_t k) {
            const int t0 = (int)k * ROWS;
            stage_token_embedding_rows(ids, t0, std::min(T, t0 + ROWS), H, V, dst_bf16);
        });
    }

    void stage_token_embedding_rows(const int* ids, int t0, int t1, int H, int V, uint16_t* dst_bf16) const {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = t0; t < t1; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            float stack_tmp[4096];
            std::vector<float> heap_tmp;
            float* tmp = stack_tmp;
            if (H > 4096) {
                heap_tmp.resize((size_t)H);
                tmp = heap_tmp.data();
            }
            for (int t = t0; t < t1; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tmp, H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            }
        }
    }

    PeerCtx peer;
    bool peer_direct_signal = false;

    // Two-stage 2-GPU decode pipeline (--pipeline 1): one worker thread per GPU stage, double-buffered handoff.
    struct PipeWorker {
        std::thread thr;
        std::mutex mu;
        std::condition_variable cv_go;
        std::condition_variable cv_done;
        std::function<void()> task;
        bool busy = false;
        bool stop = false;

        void start() {
            stop = false;
            busy = false;
            thr = std::thread([this]() {
                while (true) {
                    std::function<void()> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || busy; });
                        if (stop && !busy) return;
                        fn = std::move(task);
                    }
                    if (fn) fn();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        task = nullptr;
                        busy = false;
                    }
                    cv_done.notify_one();
                }
            });
        }

        void launch(std::function<void()> fn) {
            {
                std::lock_guard<std::mutex> lk(mu);
                task = std::move(fn);
                busy = true;
            }
            cv_go.notify_one();
        }

        void wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return !busy; });
        }

        void shutdown() {
            if (!thr.joinable()) return;
            wait();
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_one();
            thr.join();
        }
    };

    static bool df2_pipe_env_enabled() {
        const char* e = std::getenv("STRATA_NC_DF2_PIPE");
        return !(e && e[0] == '0');
    }

    struct PipeGroupMeta {
        int buf = 0;
        std::vector<int> slot_ids;
        std::vector<int> row_offs;
        std::vector<int> row_cnts;
        std::vector<int> pos_start;
        std::vector<int> tok_ids;           // flat [total_rows] tokens in row order
        std::vector<int> logit_row_of_item; // flat [total_rows]
        std::vector<int> argmax_row_of_item;// flat [total_rows]
        std::vector<int> filt_row_of_item;  // flat [total_rows]
        std::vector<int> d_logit_row_of_item;// flat [total_rows]
        int total_rows = 0;
        int n_full_logits = 0;
        int n_argmax = 0;
        int n_filt = 0;
        int V0 = 0;  // > 0: GPU 0 computed logits [0, V0) of this group (HeadShare)
        int hs_n0 = 0;
        int hs_n1 = 0;
        int hs_s0_buf = -1;
        bool has_taps = false;
        bool d2h_pending = false;
        bool s1_pending = false;
        bool hs_pending = false;
    };

    // Several chats: GPU 0 computes the first rows of the output head for the group whose blocks GPU 1 just finished,
    // at the end of its own step. Needs the copy of head rows [0, V/2) that duo mode keeps on GPU 0.
    struct HeadShare {
        enum State : int { UNDECIDED = 0, AGREED = 1, OFF = 2, READY = 3 };
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<int> state{OFF};  // UNDECIDED -> AGREED by stage 0's launch or OFF by stage 1; AGREED -> READY or OFF by stage 1
        bool eligible = false;
        bool ok = false;              // stage 0 finished enqueueing its part
        int rows_min = 0, rows_max = 0, step = 0;  // rows moves by step until both cards end together
        static constexpr int kMaxRows = 4;
        int rows[kMaxRows + 1][kMaxRows + 1] = {}; // indexed by [n_s0][n_s1]
        double ema_late1_us[kMaxRows + 1][kMaxRows + 1] = {};
        int active_V0 = 0;            // V0 for the current tick (written before AGREED)
        int last_V0 = 0;              // last shared V0 for unload() log
        int n = 0;                    // chats in the group
        float temp[kMaxRows] = {}, min_p[kMaxRows] = {};
        uint16_t* h_hidden[2] = {};       // pinned [4 * H] per buffer
        cudaEvent_t ev_hidden[2] = {};    // GPU 1 (timing enabled)
        cudaEvent_t ev_start0[2] = {};    // GPU 0: right after its wait for ev_hidden[b] (timing enabled)
        cudaEvent_t ev_done[2] = {};      // GPU 0: after head-share filter + D2H (timing enabled)
        cudaStream_t redo_stream = nullptr;  // GPU 0
        float*   d_logits[2] = {};    // GPU 0 [4 * rows_max]
        float*   d_max[2] = {};       // GPU 0 [4 * pad]
        int32_t* d_cnt[2] = {};
        float*   d_val[2] = {};
        int32_t* d_id[2] = {};
        float*   h_max[2] = {};       // pinned [2][4]: GPU 0's part, then GPU 1's
        int32_t* h_cnt[2] = {};
        float*   h_val[2] = {};
        int32_t* h_id[2] = {};

        void set_state(int st) {
            {
                std::lock_guard<std::mutex> lk(mu);
                state.store(st, std::memory_order_release);
            }
            cv.notify_all();
        }

        bool try_agree(int v0) {
            bool agreed = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (state.load(std::memory_order_acquire) == UNDECIDED) {
                    active_V0 = v0;
                    state.store(AGREED, std::memory_order_release);
                    agreed = true;
                }
            }
            if (agreed) cv.notify_all();
            return agreed;
        }

        int wait_decide(bool wait_s0) {
            int v0 = 0;
            bool changed = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (wait_s0) {
                    cv.wait(lk, [&]() { return state.load(std::memory_order_acquire) != UNDECIDED; });
                }
                const int st = state.load(std::memory_order_acquire);
                if (st == UNDECIDED) {
                    state.store(OFF, std::memory_order_release);
                    changed = true;
                } else if (st == AGREED) {
                    v0 = active_V0;
                }
            }
            if (changed) cv.notify_all();
            return v0;
        }

        bool wait_ready() {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return state.load(std::memory_order_acquire) != AGREED; });
            return state.load(std::memory_order_acquire) == READY;
        }

        // Stage 1 may not leave the state open: stage 0 waits for it.
        void close() noexcept {
            bool changed = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                const int st = state.load(std::memory_order_acquire);
                if (st == UNDECIDED || st == AGREED) {
                    state.store(OFF, std::memory_order_release);
                    changed = true;
                }
            }
            if (changed) cv.notify_all();
        }
    };
    struct HeadShareCloser {
        HeadShare& hs;
        ~HeadShareCloser() { hs.close(); }
    };

    struct PipeState {
        bool eligible = false;
        bool fallback_logged = false;
        int max_rows = 0;
        int pf_piece_rows = 0;
        std::function<bool()> pf_yield;  // set_prefill_yield
        size_t extra_vram_g1_bytes = 0;

        float*   d_streams[2] = {};      // [max(max_rows, pf_piece_rows) * R * H] on GPU1 ([0] aliases g1.d_streams)
        float*   h_bridge[2] = {};       // pinned host [max(max_rows, pf_piece_rows) * R * H], only when !p2p && dev0 != dev1
        bool     h_bridge_owned[2] = {}; // false when aliasing impl_->h_streams_bridge
        float*   d_logits[2] = {};       // [0] aliases g1.d_logits when max_rows <= logits_cap; [1] owned [max_rows * V]
        bool     d_logits0_owned = false;
        bool     df2_pipe_ready = false;
        float*   d_taps_g0[2] = {};      // GPU0 [max_rows * df2_n_taps * H] (taps 0..t0-1 local; t0..n-1 merged here)
        float*   d_taps_g1_on_g0[2] = {};// GPU0 [max_rows * n_taps_g1 * H] (staging for card 1 taps)
        float*   h_taps_bridge[2] = {};  // pinned host [max_rows * n_taps_g1 * H] when !p2p && dev0 != dev1
        float*   d_taps_g1[2] = {};      // GPU1 [max_rows * n_taps_g1 * H]
        float*   h_logits[2] = {};       // pinned host [max_rows * V]
        static constexpr int kPipeMaxCand = 1024;
        static constexpr int kPipeArgmaxPad = 64; // nc_argmax_f32 uses 33 scratch slots
        int32_t* d_argmax_id[2] = {};    // [max_rows] on GPU1 (owned via g1.dev_alloc)
        float*   d_argmax_val[2] = {};   // [max_rows] on GPU1 (owned via g1.dev_alloc)
        int32_t* h_argmax_id[2] = {};    // pinned host [max_rows]
        float*   d_cand_max[2] = {};     // [max_rows * kPipeArgmaxPad] on GPU1
        int32_t* d_cand_cnt[2] = {};     // [max_rows] on GPU1
        float*   d_cand_val[2] = {};     // [max_rows * kPipeMaxCand] on GPU1
        int32_t* d_cand_id[2] = {};      // [max_rows * (kPipeMaxCand + kPipeArgmaxPad)] on GPU1
        int32_t* h_cand_cnt[2] = {};     // pinned host [max_rows]
        float*   h_cand_val[2] = {};     // pinned host [max_rows * kPipeMaxCand]
        int32_t* h_cand_id[2] = {};      // pinned host [max_rows * (kPipeMaxCand + kPipeArgmaxPad)]
        cudaStream_t fallback_copy_stream = nullptr; // non-blocking stream on GPU1 for overflow/NaN fallback D2H
        cudaStream_t bridge_h2d_stream = nullptr;    // non-blocking stream on GPU1 for overlapped bridge H2D

        cudaEvent_t ev_s0_done[2] = {};
        cudaEvent_t ev_bridge_h2d[2] = {};
        cudaEvent_t ev_s1_taps[2] = {};
        cudaEvent_t ev_s1_logits[2] = {};
        cudaEvent_t ev_d2h_done[2] = {};
        cudaEvent_t ev_s0_t0[2] = {}, ev_s0_t1[2] = {};
        cudaEvent_t ev_s1_t0[2] = {}, ev_s1_t1[2] = {};

        PipeWorker w0;
        PipeWorker w1;

        bool s0_launched = false;
        bool s1_launched = false;
        bool s0_ok = true;
        bool s1_ok = true;
        std::string s0_err;
        std::string s1_err;
        NcStats s0_stats;
        NcStats s1_stats;
        float s0_last_ms = 0.0f;
        float s1_last_ms = 0.0f;
        std::chrono::steady_clock::time_point logits_at{};  // when the last group's logits reached the host
        double host_ms = 0.0;                               // from there to stage 0's next start
        bool s0_pending[2] = {};
        int s0_buf = -1;
        std::atomic<bool> bridge_h2d_recorded[2] = {{false}, {false}};
        std::atomic<bool> s1_t1_recorded[2] = {{false}, {false}};

        std::vector<int> s0_slot_ids;
        int s0_rows = 0;
        std::vector<int> s0_slot_ids_buf[2];
        bool s0_has_taps[2] = {};
        std::vector<uint8_t> slot_half_stepped;
        std::atomic<int> inject_err_stage{-1};
        std::atomic<int> inject_late_err_stage{-1};

        PipeGroupMeta s1_meta;
        PipeGroupMeta d2h_meta[2];

        struct PendingG1Rollback {
            int slot = -1;
            int buf = 0;
            int hist_row = 0;
            int new_pos = 0;
        };
        std::vector<PendingG1Rollback> pending_g1_rb;

        bool has_pending_g1_rollback(int slot) const {
            for (const auto& rb : pending_g1_rb) {
                if (rb.slot == slot) return true;
            }
            return false;
        }
        void erase_pending_g1_rollback(int slot) {
            pending_g1_rb.erase(std::remove_if(pending_g1_rb.begin(), pending_g1_rb.end(), [slot](const PendingG1Rollback& rb) { return rb.slot == slot; }), pending_g1_rb.end());
        }

        uint64_t s0_ticks = 0;
        uint64_t s1_ticks = 0;
        uint64_t overlap_ticks = 0;
        uint64_t pf_overlap_ticks = 0;
        double s0_ms_sum = 0.0;
        double s1_ms_sum = 0.0;

        void sync_pending_d2h(int buf) {
            if (buf < 0 || buf > 1) return;
            if (d2h_meta[buf].d2h_pending) {
                if (ev_d2h_done[buf]) cudaEventSynchronize(ev_d2h_done[buf]);
                d2h_meta[buf].d2h_pending = false;
            }
        }

        void shutdown_and_free(int dev0, int dev1) {
            w0.shutdown();
            w1.shutdown();
            if (dev0 >= 0) {
                cudaSetDevice(dev0);
                for (int b = 0; b < 2; ++b) {
                    if (ev_s0_done[b]) { cudaEventDestroy(ev_s0_done[b]); ev_s0_done[b] = nullptr; }
                    if (ev_s0_t0[b])   { cudaEventDestroy(ev_s0_t0[b]);   ev_s0_t0[b] = nullptr; }
                    if (ev_s0_t1[b])   { cudaEventDestroy(ev_s0_t1[b]);   ev_s0_t1[b] = nullptr; }
                }
            }
            if (dev1 >= 0) {
                cudaSetDevice(dev1);
                for (int b = 0; b < 2; ++b) {
                    if (ev_bridge_h2d[b]) { cudaEventDestroy(ev_bridge_h2d[b]); ev_bridge_h2d[b] = nullptr; }
                    if (ev_s1_taps[b])    { cudaEventDestroy(ev_s1_taps[b]);    ev_s1_taps[b] = nullptr; }
                    if (ev_s1_logits[b])  { cudaEventDestroy(ev_s1_logits[b]);  ev_s1_logits[b] = nullptr; }
                    if (ev_d2h_done[b])   { cudaEventDestroy(ev_d2h_done[b]);   ev_d2h_done[b] = nullptr; }
                    if (ev_s1_t0[b])      { cudaEventDestroy(ev_s1_t0[b]);      ev_s1_t0[b] = nullptr; }
                    if (ev_s1_t1[b])      { cudaEventDestroy(ev_s1_t1[b]);      ev_s1_t1[b] = nullptr; }
                }
                if (fallback_copy_stream) { cudaStreamDestroy(fallback_copy_stream); fallback_copy_stream = nullptr; }
                if (bridge_h2d_stream)    { cudaStreamDestroy(bridge_h2d_stream);    bridge_h2d_stream = nullptr; }
            }
            for (int b = 0; b < 2; ++b) {
                if (h_bridge[b])    {
                    if (h_bridge_owned[b]) cudaFreeHost(h_bridge[b]);
                    h_bridge[b] = nullptr;
                    h_bridge_owned[b] = false;
                }
                if (h_logits[b])    { cudaFreeHost(h_logits[b]);    h_logits[b] = nullptr; }
                if (h_argmax_id[b]) { cudaFreeHost(h_argmax_id[b]); h_argmax_id[b] = nullptr; }
                if (h_cand_cnt[b])  { cudaFreeHost(h_cand_cnt[b]);  h_cand_cnt[b] = nullptr; }
                if (h_cand_val[b])  { cudaFreeHost(h_cand_val[b]);  h_cand_val[b] = nullptr; }
                if (h_cand_id[b])   { cudaFreeHost(h_cand_id[b]);   h_cand_id[b] = nullptr; }
                if (h_taps_bridge[b]) { cudaFreeHost(h_taps_bridge[b]); h_taps_bridge[b] = nullptr; }
                d_streams[b] = nullptr;
                d_logits[b] = nullptr;
                d_taps_g0[b] = nullptr;
                d_taps_g1_on_g0[b] = nullptr;
                d_taps_g1[b] = nullptr;
                s0_has_taps[b] = false;
                d_argmax_id[b] = nullptr;
                d_argmax_val[b] = nullptr;
                d_cand_max[b] = nullptr;
                d_cand_cnt[b] = nullptr;
                d_cand_val[b] = nullptr;
                d_cand_id[b] = nullptr;
                d2h_meta[b] = PipeGroupMeta{};
                s0_pending[b] = false;
                s0_slot_ids_buf[b].clear();
                bridge_h2d_recorded[b].store(false, std::memory_order_relaxed);
                s1_t1_recorded[b].store(false, std::memory_order_relaxed);
            }
            s0_buf = -1;
            s0_slot_ids.clear();
            slot_half_stepped.clear();
            pending_g1_rb.clear();
            inject_err_stage.store(-1, std::memory_order_relaxed);
            inject_late_err_stage.store(-1, std::memory_order_relaxed);
            s1_meta = PipeGroupMeta{};
            d_logits0_owned = false;
            df2_pipe_ready = false;
            eligible = false;
            fallback_logged = false;
            max_rows = 0;
            pf_piece_rows = 0;
            extra_vram_g1_bytes = 0;
            s0_launched = s1_launched = false;
            s0_ok = s1_ok = true;
            s0_err.clear();
            s1_err.clear();
            s0_stats.reset();
            s1_stats.reset();
            s0_last_ms = s1_last_ms = 0.0f;
            s0_ticks = s1_ticks = overlap_ticks = pf_overlap_ticks = 0;
            s0_ms_sum = s1_ms_sum = 0.0;
        }
    };
    bool drafter_configured = false; // fixed at load(): true if MTP or lookup drafting was configured
    PipeState pipe;

    // Two-card single-chat duo mode (both cards work on the same token for 1 chat, T = 1..4).
    static inline size_t nc_linear_bytes(const NcLinearWeight& W) {
        if (W.N <= 0 || W.K <= 0) return 0;
        if (W.qtype == NcQuantType::BF16) return (size_t)W.N * (size_t)W.K * 2u;
        if (W.qtype == NcQuantType::FP8_B32) return (size_t)W.N * (size_t)W.K + (size_t)W.N * (size_t)(W.K / 32);
        return (size_t)W.N * nc_qtype_row_bytes(W.qtype, W.K);
    }

    static inline NcLinearWeight nc_linear_row_slice(const NcLinearWeight& W, int row_off, int row_cnt) {
        NcLinearWeight s = W;
        s.N = row_cnt;
        if (W.qtype != NcQuantType::BF16) s.bf16 = nullptr;
        if (row_off <= 0) return s;
        if (W.qtype == NcQuantType::BF16) {
            s.bf16 = W.bf16 ? (W.bf16 + (size_t)row_off * (size_t)W.K) : nullptr;
        } else if (W.qtype == NcQuantType::FP8_B32) {
            s.fp8  = W.fp8  ? (W.fp8  + (size_t)row_off * (size_t)W.K) : nullptr;
            s.e8m0 = W.e8m0 ? (W.e8m0 + (size_t)row_off * (size_t)(W.K / 32)) : nullptr;
        } else {
            const size_t rb = nc_qtype_row_bytes(W.qtype, W.K);
            s.raw = W.raw ? (W.raw + (size_t)row_off * rb) : nullptr;
        }
        return s;
    }

    // Split a non-MoE matrix by rows only when half the matrix read time clearly exceeds one swap at this T.
    static inline bool nc_duo_should_split_rows(const NcLinearWeight& W, int T) {
        if (W.N < 2 || (W.N & 1) != 0) return false;
        const char* force_env = std::getenv("STRATA_NC_DUO_FORCE_SPLIT");
        if (force_env && force_env[0] == '1' && force_env[1] == '\0') return true;
        if (W.N < 256) return false;
        const double w_bytes = (double)nc_linear_bytes(W);
        const double half_mat_us = (0.5 * w_bytes) / 616.0;  // 616 GB/s = 616 B/us on RTX 2080 Ti
        const double swap_bytes = (double)T * (double)(W.N / 2) * 2.0;
        const double swap_us = 7.5 + swap_bytes / 1200.0;    // xch.cu measured fit (7.5 us + B/1200)
        return half_mat_us > swap_us + 2.0;
    }

    struct DuoState {
        static constexpr int kMaxT = NcEngine::kDuoMaxT;
        static_assert(kMaxT == NcEngine::kDuoMaxT, "DuoState::kMaxT must match NcEngine::kDuoMaxT");
#if !defined(STRATA_USE_HIP)
        static_assert(kMaxT == NcDflash2::kRows, "DuoState::kMaxT must match NcDflash2::kRows");
#endif
        static constexpr int kMaxCand = 1024;
        static constexpr int kCandPrefetch = 128;
        static constexpr int kArgmaxPad = 64;
        static constexpr uint64_t kDefaultTimeoutNs = 5000000000ULL;
        static constexpr uint64_t kInjectTimeoutNs  = 50000000ULL;

        bool eligible = false;
        int last_step_slot = -1;
        PipeWorker w0;
        PipeWorker w1;
        uint32_t seq = 1;

        // Mapped portable pinned host swap buffers & cache-line-separated flags
        uint32_t* h_flags = nullptr;       // [128] u32: [0] = GPU0, [64] = GPU1
        uint32_t* d_flags_g[2] = {};       // device pointer to h_flags on GPU 0 and GPU 1
        uint16_t* h_buf[2] = {};           // [4 * slot_elems] BF16 per GPU
        uint16_t* d_buf_mine[2] = {};      // device ptr to h_buf[gi] on GPU gi
        uint16_t* d_buf_his[2] = {};       // device ptr to h_buf[1-gi] on GPU gi
        int slot_elems = 0;

        uint32_t* d_bad[2] = {};           // [1] u32 error word on each GPU
        __nv_bfloat16* d_tmp[2] = {};      // row-split scratch on each GPU

        // Partner weights (partner_blocks[b] lives on GPU 1 - blocks[b].gpu_slot).
        // For mirrored DSA+MoE blocks (dsa_moe_mirrored[b] != 0), partner_blocks[b].moe also
        // holds a self-contained copy of the routed MoE path and all experts.
        std::vector<BlockWeights> partner_blocks;
        std::vector<uint8_t> dsa_moe_mirrored;
        int mirrored_dsa_count[2] = {};
        std::vector<uint8_t> hot_copy_blocks;
        std::vector<const uint8_t**> owner_exp_w1_ptrs;
        std::vector<const uint8_t**> owner_exp_w2_ptrs;
        std::vector<std::vector<uint8_t>> hot_copy_mask;
        int hot_copy_count[2] = {};
        std::vector<void*> allocs[2];

        // Partner GDP states (one active slot at a time; gdp_states[gdp_idx] lives on 1 - owner)
        std::vector<GdpState> gdp_states;
        // Blocks without experts run on both cards; the owner writes the slot's own state, its step history lives here.
        std::vector<GdpState> owner_hist;
        int gdp_owner_slot = -1;
        bool has_gdp_hist = false;
        std::vector<uint8_t> h_gdp_stage;

        // Helper MTP verify rollback descriptors per GPU
        NcRollbackDesc* d_rb_desc[2] = {};
        int n_rb_desc[2] = {};
        size_t rb_max_bytes[2] = {};

        // GPU 0 output-head half [0, V0) and readout buffers
        int V0 = 0;
        int readout_rows = 1;
        size_t gdp_hist_bytes = 0;
        float*         d_readout_logit_g0 = nullptr;
        __nv_bfloat16* d_final_norm_w_g0 = nullptr;
        NcLinearWeight output_w_h0;
        __nv_bfloat16* d_final_h_g0 = nullptr;
        float*         d_logits_g0 = nullptr;
        int32_t*       d_argmax_id_g0 = nullptr;
        float*         d_argmax_val_g0 = nullptr;
        float*         d_cand_max_g0 = nullptr;
        int32_t*       d_cand_cnt_g0 = nullptr;
        float*         d_cand_val_g0 = nullptr;
        int32_t*       d_cand_id_g0 = nullptr;
        float*         h_cand_val[2] = {};
        int32_t*       h_cand_id[2] = {};
        float*         h_logits_half = nullptr;

        bool inject_lost_partner_once = false;
        HeadShare share;

        template <typename T>
        T* alloc_dev(int gi, int dev_id, size_t count, std::string& err) {
            if (count == 0) return nullptr;
            cudaError_t ce = cudaSetDevice(dev_id);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return nullptr; }
            void* p = nullptr;
            ce = cudaMalloc(&p, count * sizeof(T));
            if (ce != cudaSuccess) {
                err = std::string("duo cudaMalloc failed: ") + cudaGetErrorString(ce);
                return nullptr;
            }
            allocs[gi].push_back(p);
            return static_cast<T*>(p);
        }

        void reset_flags_and_bad(int dev0, int dev1) {
            if (h_flags) {
                h_flags[0] = 0;
                h_flags[64] = 0;
            }
            const int devs[2] = {dev0, dev1};
            for (int gi = 0; gi < 2; ++gi) {
                if (devs[gi] >= 0 && d_bad[gi]) {
                    cudaSetDevice(devs[gi]);
                    cudaMemset(d_bad[gi], 0, sizeof(uint32_t));
                }
            }
            seq = 1;
        }

        void shutdown_and_free(int dev0, int dev1) {
            w0.shutdown();
            w1.shutdown();
            const int devs[2] = {dev0, dev1};
            for (int gi = 0; gi < 2; ++gi) {
                if (devs[gi] >= 0) cudaSetDevice(devs[gi]);
                if (d_rb_desc[gi]) { cudaFree(d_rb_desc[gi]); d_rb_desc[gi] = nullptr; }
                n_rb_desc[gi] = 0;
                rb_max_bytes[gi] = 0;
                for (void* p : allocs[gi]) {
                    if (p) cudaFree(p);
                }
                allocs[gi].clear();
                d_bad[gi] = nullptr;
                d_tmp[gi] = nullptr;
                d_flags_g[gi] = nullptr;
                d_buf_mine[gi] = nullptr;
                d_buf_his[gi] = nullptr;
            }
            for (int gi = 0; gi < 2; ++gi) {
                if (h_buf[gi]) { cudaFreeHost(h_buf[gi]); h_buf[gi] = nullptr; }
                if (h_cand_val[gi]) { cudaFreeHost(h_cand_val[gi]); h_cand_val[gi] = nullptr; }
                if (h_cand_id[gi]) { cudaFreeHost(h_cand_id[gi]); h_cand_id[gi] = nullptr; }
            }
            if (h_flags) { cudaFreeHost(h_flags); h_flags = nullptr; }
            if (h_logits_half) { cudaFreeHost(h_logits_half); h_logits_half = nullptr; }
            partner_blocks.clear();
            dsa_moe_mirrored.clear();
            mirrored_dsa_count[0] = 0;
            mirrored_dsa_count[1] = 0;
            hot_copy_blocks.clear();
            owner_exp_w1_ptrs.clear();
            owner_exp_w2_ptrs.clear();
            hot_copy_mask.clear();
            hot_copy_count[0] = 0;
            hot_copy_count[1] = 0;
            gdp_states.clear();
            owner_hist.clear();
            h_gdp_stage.clear();
            gdp_owner_slot = -1;
            last_step_slot = -1;
            has_gdp_hist = false;
            V0 = 0;
            readout_rows = 1;
            gdp_hist_bytes = 0;
            d_readout_logit_g0 = nullptr;
            d_final_norm_w_g0 = nullptr;
            output_w_h0 = NcLinearWeight{};
            d_final_h_g0 = nullptr;
            d_logits_g0 = nullptr;
            d_argmax_id_g0 = nullptr;
            d_argmax_val_g0 = nullptr;
            d_cand_max_g0 = nullptr;
            d_cand_cnt_g0 = nullptr;
            d_cand_val_g0 = nullptr;
            d_cand_id_g0 = nullptr;
            if (dev1 >= 0) {
                cudaSetDevice(dev1);
                for (int b = 0; b < 2; ++b) {
                    if (share.ev_hidden[b]) { cudaEventDestroy(share.ev_hidden[b]); share.ev_hidden[b] = nullptr; }
                }
            }
            if (dev0 >= 0) {
                cudaSetDevice(dev0);
                for (int b = 0; b < 2; ++b) {
                    if (share.ev_start0[b]) { cudaEventDestroy(share.ev_start0[b]); share.ev_start0[b] = nullptr; }
                    if (share.ev_done[b])   { cudaEventDestroy(share.ev_done[b]);   share.ev_done[b] = nullptr; }
                }
                if (share.redo_stream) { cudaStreamDestroy(share.redo_stream); share.redo_stream = nullptr; }
            }
            for (int b = 0; b < 2; ++b) {
                if (share.h_hidden[b]) { cudaFreeHost(share.h_hidden[b]); share.h_hidden[b] = nullptr; }
                if (share.h_max[b]) { cudaFreeHost(share.h_max[b]); share.h_max[b] = nullptr; }
                if (share.h_cnt[b]) { cudaFreeHost(share.h_cnt[b]); share.h_cnt[b] = nullptr; }
                if (share.h_val[b]) { cudaFreeHost(share.h_val[b]); share.h_val[b] = nullptr; }
                if (share.h_id[b])  { cudaFreeHost(share.h_id[b]);  share.h_id[b] = nullptr; }
                share.d_logits[b] = share.d_max[b] = share.d_val[b] = nullptr;
                share.d_cnt[b] = share.d_id[b] = nullptr;
            }
            share.eligible = false;
            slot_elems = 0;
            seq = 1;
            inject_lost_partner_once = false;
            eligible = false;
        }
    };
    DuoState duo;

    // DFlash2 speculative drafter (card 0, single-chat duo + 2..8 chat pipeline).
    int gdp_hist_rows() const { return df2_want ? DuoState::kMaxT : 6; }  // rows every GDP history buffer holds
    bool df2_want = false;
    bool df2_loaded = false;
    size_t df2_est_bytes = 0;          // card 0 VRAM estimate (drafter + slot drafters + card 0 tap buffers)
    size_t df2_pipe_g1_est_bytes = 0;  // card 1 VRAM estimate (pipeline logits/aux + card 1 tap buffers)
    int df2_pipe_max_drafts = 0;
    int df2_pipe_max_rows = 0;
    int df2_taps_g0 = 0;
    // Recurrent states after every row of the groups in flight ([buffer][gdp_idx], df2_pipe_max_rows rows each, a chat's rows start at its
    // row offset in the group). Both cards need both buffers: card 0 starts the next group before sampling, and card 1 runs Stage 1 of the
    // other group before queuing the delayed rollback of the prior group.
    std::vector<GdpState> pipe_hist[2];

    bool alloc_pipe_hist(const NcConfig& cfg, int rows, std::string& err) {
        const size_t n = (size_t)rows;
        for (int b = 0; b < 2; ++b) pipe_hist[b].assign((size_t)cfg.num_gdp_layers, GdpState{});
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = gpus[(size_t)bw.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for (int b = 0; b < 2; ++b) {
                auto& h = pipe_hist[b][(size_t)bw.spec.gdp_idx];
                if (!(h.q_conv_hist = g.dev_alloc<__nv_bfloat16>(n * (size_t)cfg.gdp_q_dim() * 3u, err)) ||
                    !(h.k_conv_hist = g.dev_alloc<__nv_bfloat16>(n * (size_t)cfg.gdp_k_dim() * 3u, err)) ||
                    !(h.v_conv_hist = g.dev_alloc<__nv_bfloat16>(n * (size_t)cfg.gdp_v_dim() * 3u, err)) ||
                    !(h.ssm_hist    = g.dev_alloc<float>(n * (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim, err))) return false;
            }
        }
        return true;
    }
    NcEngine::PipeDraftStubFn df2_pipe_stub;
    NcEngine::PipeDraftStubFn df2_duo_stub;
    int df2_duo_max_drafts = 0;
    int df2_shared_slot = -1;   // the chat in the only drafter when it is shared by all slots
    struct Df2PendingLaunch {
        bool active = false;
        int slot = -1;
        int df2_slot = 0;
        int pos = -1;
        int anchor = 0;
        bool is_stub = false;
        int32_t stub_drafts[NcDraftPace::kMaxDrafts] = {};
        float   stub_probs[NcDraftPace::kMaxDrafts] = {};
    };
    Df2PendingLaunch df2_pend;
    // One card, several chats taking turns: the launches of the chats whose turn it is not, so each draft is made during the others' rounds.
    std::vector<Df2PendingLaunch> df2_parked;
    std::vector<GdpState> df2_own_hist;  // reused per-round backup of non-MoE GDP history pointers
#if !defined(STRATA_USE_HIP)
    std::unique_ptr<NcDflash2> df2;
#endif
    std::vector<int> df2_tap_blocks;
    int df2_n_taps = 0;
    float* d_df2_single_taps = nullptr;  // [kMaxT][df2_n_taps][H] fixed scratch on card 0 for graph-safe capture
    cudaEvent_t df2_tap_ev = nullptr;    // signals card 0 tap copy completion to df2->stream()
    bool df2_single_taps_on = false;     // active during 1-card DFlash2 forward passes and tap parity tests
    std::vector<int> df2_next_pos;
    std::vector<int> df2_n_pend;
    NcDraftPace df2_pace;
    std::vector<NcDraftPace> df2_slot_pace;  // one card: a chat of code and a chat of prose accept very different numbers of drafts
    std::vector<std::pair<float, int>> df2_merged_cands;
    std::vector<float> df2_val0, df2_val1;
    std::vector<int32_t> df2_id0, df2_id1;

    void drain_df2_pending(int only_slot = -1) {
        drain_df2_launch(df2_pend, only_slot);
        for (auto& p : df2_parked) drain_df2_launch(p, only_slot);
    }

    // Makes `slot`'s launch the current one and keeps the other chat's for its next turn.
    void take_df2_turn(int slot) {
        if (df2_parked.size() < slots.size()) df2_parked.resize(slots.size());
        if (df2_pend.active && df2_pend.slot != slot) {
            df2_parked[(size_t)df2_pend.slot] = df2_pend;
            df2_pend = Df2PendingLaunch{};
        }
        if (df2_parked[(size_t)slot].active) {
            df2_pend = df2_parked[(size_t)slot];
            df2_parked[(size_t)slot] = Df2PendingLaunch{};
        }
    }

    void drain_df2_launch(Df2PendingLaunch& p, int only_slot) {
        if (!p.active) return;
        if (only_slot >= 0 && p.slot != only_slot) return;
        const int ds_slot = p.df2_slot;
        const bool was_stub = p.is_stub;
        p.active = false;
        p.slot = -1;
        p.pos = -1;
        p.is_stub = false;
#if !defined(STRATA_USE_HIP)
        if (!was_stub && df2_loaded && df2) {
            // The launched graph took committed rows only and keeps block keys outside the KV ring,
            // so draining and discarding its output leaves the drafter KV valid (df2_n_pend == 0, df2_next_pos exact).
            std::string ignored;
            df2->draft_finish(nullptr, nullptr, ignored, ds_slot);
        }
#else
        (void)ds_slot;
        (void)was_stub;
#endif
    }

    void init_df2_slot_pace() {
        NcDraftPace p;
        p.single_card = true;
        p.on_new_chat();
        df2_slot_pace.assign(slots.size(), p);
    }

    void ensure_df2_slot_vecs() {
        if (df2_next_pos.size() < slots.size()) {
            df2_next_pos.resize(slots.size(), -1);
            df2_n_pend.resize(slots.size(), 0);
        }
    }

    void reset_df2_slot(int s, bool reset_pace = false) {
        drain_df2_pending(gpus.size() == 1 ? s : -1);  // two cards: the chats may share one drafter
        ensure_df2_slot_vecs();
        if (s >= 0 && s < (int)df2_next_pos.size()) {
#if !defined(STRATA_USE_HIP)
            if (df2_loaded && df2) {
                if (df2->num_slots() == 1) {
                    if (df2_shared_slot == s) { df2->reset(0); df2_shared_slot = -1; }
                } else if (s < df2->num_slots()) {
                    df2->reset(s);
                }
            } else if (df2_duo_stub && df2_shared_slot == s) {
                df2_shared_slot = -1;
            }
#else
            if (df2_duo_stub && df2_shared_slot == s) df2_shared_slot = -1;
#endif
            df2_next_pos[(size_t)s] = -1;
            df2_n_pend[(size_t)s] = 0;
        }
        if (reset_pace) (s >= 0 && s < (int)df2_slot_pace.size() ? df2_slot_pace[(size_t)s] : df2_pace).on_new_chat();
    }

    void reset_df2_state(bool reset_pace) {
        drain_df2_pending();
        ensure_df2_slot_vecs();
        for (size_t s = 0; s < df2_next_pos.size(); ++s) {
#if !defined(STRATA_USE_HIP)
            if (df2_loaded && df2 && (int)s < df2->num_slots()) df2->reset((int)s);
#endif
            df2_next_pos[s] = -1;
            df2_n_pend[s] = 0;
        }
        df2_shared_slot = -1;
        if (reset_pace) {
            df2_pace.on_new_chat();
            for (auto& p : df2_slot_pace) p.on_new_chat();
        }
    }

    struct CkptRing {
        static constexpr int kSlots = 4;
        struct LayerCopy {
            int gdp_idx = 0;
            int gpu_slot = 0;
            size_t off = 0;
        };
        struct Entry {
            uint64_t gen = 0;
            std::future<cudaError_t> done;  // valid while the entry is in use
        };
        struct GpuBuf {
            int dev_id = -1;
            size_t slot_bytes = 0;
            cudaStream_t copy_stream = nullptr;
            uint8_t* d_buf[kSlots] = {};
            uint8_t* h_buf[kSlots] = {};
            cudaEvent_t ev_snap[kSlots] = {};
            cudaEvent_t ev_d2h[kSlots] = {};
        };

        bool ready = false;
        int num_gdp_layers = 0;
        size_t q_bytes = 0, k_bytes = 0, v_bytes = 0, s_bytes = 0, h_bytes = 0;
        uint64_t next_gen = 1;
        int next_slot = 0;
        std::vector<GpuBuf> gpus;
        Entry entries[kSlots];
    };
    CkptRing ckpt_ring;

    void destroy_ckpt_ring() {
        for (auto& e : ckpt_ring.entries) if (e.done.valid()) e.done.wait();
        for (auto& gb : ckpt_ring.gpus) {
            if (gb.dev_id >= 0) cudaSetDevice(gb.dev_id);
            if (gb.copy_stream) cudaStreamSynchronize(gb.copy_stream);
            for (int r = 0; r < CkptRing::kSlots; ++r) {
                if (gb.ev_snap[r]) { cudaEventDestroy(gb.ev_snap[r]); gb.ev_snap[r] = nullptr; }
                if (gb.ev_d2h[r])  { cudaEventDestroy(gb.ev_d2h[r]);  gb.ev_d2h[r]  = nullptr; }
                if (gb.d_buf[r])   { cudaFree(gb.d_buf[r]);           gb.d_buf[r]   = nullptr; }
                if (gb.h_buf[r])   { cudaFreeHost(gb.h_buf[r]);       gb.h_buf[r]   = nullptr; }
            }
            if (gb.copy_stream) { cudaStreamDestroy(gb.copy_stream); gb.copy_stream = nullptr; }
            gb.slot_bytes = 0;
        }
        ckpt_ring.gpus.clear();
        for (int r = 0; r < CkptRing::kSlots; ++r) {
            ckpt_ring.entries[r] = CkptRing::Entry{};
        }
        ckpt_ring.ready = false;
    }

    void init_ckpt_ring(const NcConfig& cfg) {
        destroy_ckpt_ring();
        if (gpus.empty()) return;
        ckpt_ring.num_gdp_layers = cfg.num_gdp_layers;
        ckpt_ring.q_bytes = (size_t)cfg.gdp_q_dim() * 3u * 2u;
        ckpt_ring.k_bytes = (size_t)cfg.gdp_k_dim() * 3u * 2u;
        ckpt_ring.v_bytes = (size_t)cfg.gdp_v_dim() * 3u * 2u;
        ckpt_ring.s_bytes = (size_t)cfg.gdp_n_v_heads * (size_t)cfg.gdp_v_head_dim * (size_t)cfg.gdp_qk_head_dim * sizeof(float);
        ckpt_ring.h_bytes = (size_t)cfg.dim * 2u;
        const size_t layer_bytes = ckpt_ring.q_bytes + ckpt_ring.k_bytes + ckpt_ring.v_bytes + ckpt_ring.s_bytes;

        const size_t ng = gpus.size();
        ckpt_ring.gpus.resize(ng);
        for (size_t gi = 0; gi < ng; ++gi) {
            int cnt_home = 0;
            int cnt_duo = 0;
            for (const auto& bw : blocks) {
                if (bw.spec.mixer != MixerKind::GDP) continue;
                if ((size_t)bw.gpu_slot == gi) cnt_home++;
                if (ng == 2) {
                    const int duo_gi = (bw.spec.ffn == FfnKind::MOE) ? (1 - bw.gpu_slot) : bw.gpu_slot;
                    if ((size_t)duo_gi == gi) cnt_duo++;
                }
            }
            const int max_layers = (ng == 2) ? std::max(cnt_home, cnt_duo) : cnt_home;
            size_t slot_bytes = (size_t)max_layers * layer_bytes + ((gi + 1 == ng) ? ckpt_ring.h_bytes : 0u);
            auto& gb = ckpt_ring.gpus[gi];
            gb.dev_id = gpus[gi].dev_id;
            gb.slot_bytes = slot_bytes;
            if (slot_bytes == 0) continue;
            if (cudaSetDevice(gb.dev_id) != cudaSuccess ||
                cudaStreamCreateWithFlags(&gb.copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void)cudaGetLastError();  // running without the ring is fine, later checks must not see this
                destroy_ckpt_ring();
                return;
            }
            for (int r = 0; r < CkptRing::kSlots; ++r) {
                if (cudaMalloc(&gb.d_buf[r], slot_bytes) != cudaSuccess ||
                    cudaHostAlloc(&gb.h_buf[r], slot_bytes, cudaHostAllocDefault) != cudaSuccess ||
                    cudaEventCreateWithFlags(&gb.ev_snap[r], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&gb.ev_d2h[r], cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    destroy_ckpt_ring();
                    return;
                }
            }
        }
        ckpt_ring.ready = true;
    }

    bool ckpt_entry_done(int r) const {
        const auto& e = ckpt_ring.entries[r];
        return !e.done.valid() || e.done.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }

    // Own thread per save point: waits for the card-to-RAM copies, then fills the vectors (about 27 MB),
    // so the scheduler thread does neither.
    // False when no thread could be started; the caller then waits for the copies and gives the entry back.
    bool start_ckpt_fill(int r, const std::shared_ptr<NcCheckpointData>& cdata,
                         std::vector<CkptRing::LayerCopy> layers, size_t last_h_off, uint32_t gpu_mask) {
        auto& e = ckpt_ring.entries[r];
        e.gen = ckpt_ring.next_gen++;
        try { e.done = std::async(std::launch::async,
            [this, r, last_h_off, gpu_mask, layers = std::move(layers),
             weak = std::weak_ptr<NcCheckpointData>(cdata)]() -> cudaError_t {
                for (size_t gi = 0; gi < ckpt_ring.gpus.size(); ++gi) {
                    if (!(gpu_mask & (1u << gi))) continue;
                    cudaError_t ce = cudaSetDevice(ckpt_ring.gpus[gi].dev_id);
                    if (ce == cudaSuccess) ce = cudaEventSynchronize(ckpt_ring.gpus[gi].ev_d2h[r]);
                    if (ce != cudaSuccess) return ce;
                }
                auto target = weak.lock();
                if (!target) return cudaSuccess;  // dropped meanwhile
                try {
                    target->gdp.resize((size_t)ckpt_ring.num_gdp_layers);
                    for (const auto& lc : layers) {
                        const uint8_t* src = ckpt_ring.gpus[(size_t)lc.gpu_slot].h_buf[r] + lc.off;
                        auto& snap = target->gdp[(size_t)lc.gdp_idx];
                        snap.q_conv.assign(src, src + ckpt_ring.q_bytes); src += ckpt_ring.q_bytes;
                        snap.k_conv.assign(src, src + ckpt_ring.k_bytes); src += ckpt_ring.k_bytes;
                        snap.v_conv.assign(src, src + ckpt_ring.v_bytes); src += ckpt_ring.v_bytes;
                        snap.ssm.assign(src, src + ckpt_ring.s_bytes);
                    }
                    target->saved_last_h.resize(ckpt_ring.h_bytes / sizeof(uint16_t));
                    std::memcpy(target->saved_last_h.data(), ckpt_ring.gpus.back().h_buf[r] + last_h_off, ckpt_ring.h_bytes);
                    return cudaSuccess;
                } catch (const std::bad_alloc&) {
                    target->gdp.clear();
                    target->saved_last_h.clear();
                    return cudaErrorMemoryAllocation;
                }
            });
        } catch (const std::exception&) { return false; }
        return true;
    }

    bool resolve_ckpt_entry(int r, uint64_t gen, std::string& err) {
        if (!ckpt_ring.ready || r < 0 || r >= CkptRing::kSlots) return true;
        auto& e = ckpt_ring.entries[r];
        if (!e.done.valid() || (gen != 0 && e.gen != gen)) return true;
        const cudaError_t ce = e.done.get();
        if (ce == cudaSuccess) return true;
        err = std::string("checkpoint copy failed: ") + cudaGetErrorString(ce);
        return false;
    }

    // Data of a save point for a reader: waits for its copy; false when that copy failed, now or earlier.
    bool ckpt_data_ready(const PrefixCheckpoint& cp, const NcConfig& cfg, std::string& err) {
        if (!resolve_ckpt_entry(cp.ring_slot, cp.ring_gen, err)) return false;
        if (cp.data && (int)cp.data->gdp.size() == cfg.num_gdp_layers &&
            (int)cp.data->saved_last_h.size() == cfg.dim) return true;
        err = "checkpoint data incomplete after a failed copy";
        return false;
    }

    bool acquire_ckpt_slot(int& out_slot, std::string& err) {
        for (int k = 0; k < CkptRing::kSlots; ++k) {
            const int r = (ckpt_ring.next_slot + k) % CkptRing::kSlots;
            if (!ckpt_ring.entries[r].done.valid()) {
                out_slot = r;
                ckpt_ring.next_slot = (r + 1) % CkptRing::kSlots;
                return true;
            }
        }
        for (int k = 0; k < CkptRing::kSlots; ++k) {
            const int r = (ckpt_ring.next_slot + k) % CkptRing::kSlots;
            if (ckpt_entry_done(r)) {
                if (!resolve_ckpt_entry(r, 0, err)) return false;
                out_slot = r;
                ckpt_ring.next_slot = (r + 1) % CkptRing::kSlots;
                return true;
            }
        }
        const int r = ckpt_ring.next_slot;
        if (!resolve_ckpt_entry(r, 0, err)) return false;
        out_slot = r;
        ckpt_ring.next_slot = (r + 1) % CkptRing::kSlots;
        return true;
    }

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;
    std::unique_ptr<NcCopyCrew> copy_crew;  // copies missing experts into page-locked buffers

    ~Impl() {
        for (int b = 0; b < 2; ++b) {
            if (h_emb_stage[b]) cudaFreeHost(h_emb_stage[b]);
        }
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true, bool allow_f32_to_bf16 = false) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        } else if (loc->dtype == "F32") {
            const size_t n_elems = (size_t)N * (size_t)K;
            const size_t nb = n_elems * sizeof(float);
            std::vector<uint32_t> u32(n_elems);
            if (!st.read_into(*loc, u32.data(), nb, err)) return false;
            if (track_prefill_deq) {
                g.max_float_io = std::max(g.max_float_io, (size_t)(N + K));
                g.max_deq_elems = std::max(g.max_deq_elems, n_elems);
            }
            bool all_lo_zero = allow_f32_to_bf16 && (n_elems > 0) && ((K & 3) == 0);
            for (size_t i = 0; i < n_elems && all_lo_zero; ++i) {
                if ((u32[i] & 0xFFFFu) != 0u) all_lo_zero = false;
            }
            if (all_lo_zero) {
                std::vector<uint16_t> bf(n_elems);
                for (size_t i = 0; i < n_elems; ++i) bf[i] = (uint16_t)(u32[i] >> 16);
                out.qtype = NcQuantType::BF16;
                out.f32_exact_bf16 = true;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(n_elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), n_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            out.qtype = NcQuantType::F32;
            out.raw = g.dev_alloc<uint8_t>(nb, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, u32.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err, true, /*allow_f32_to_bf16=*/true)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.vram_resident_count = 0;
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return init_moe_gpu_route_table(g, m, err);
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true, bool allow_f32_to_bf16 = false) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
            if (qt == NcQuantType::F16 || qt == NcQuantType::F32) g.max_float_io = std::max(g.max_float_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        if (qt == NcQuantType::F32 && allow_f32_to_bf16 && ((K & 3) == 0)) {
            const size_t n_elems = (size_t)N * (size_t)K;
            const uint32_t* u32 = reinterpret_cast<const uint32_t*>(buf.data());
            bool all_lo_zero = (n_elems > 0);
            for (size_t i = 0; i < n_elems && all_lo_zero; ++i) {
                if ((u32[i] & 0xFFFFu) != 0u) all_lo_zero = false;
            }
            if (all_lo_zero) {
                std::vector<uint16_t> bf(n_elems);
                for (size_t i = 0; i < n_elems; ++i) bf[i] = (uint16_t)(u32[i] >> 16);
                out.qtype = NcQuantType::BF16;
                out.f32_exact_bf16 = true;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(n_elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), n_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, n_elems);
                return true;
            }
        }
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true, bool allow_f32_to_bf16 = false) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq, allow_f32_to_bf16);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
        if (qt == NcQuantType::F16 || qt == NcQuantType::F32) g.max_float_io = std::max(g.max_float_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true,
                                  bool had_w1 = false, bool had_w2 = false, const NcHadamardSpec* had_spec = nullptr) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
            if (!src.has(bpref + ".ffn_pre_exp_norm.weight")) {
                err = "missing required tensor " + bpref + ".ffn_pre_exp_norm.weight for wide-shortcut MoE layer";
                return false;
            }
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        } else if (cfg.mtp_shortcut_moe && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err, true, /*allow_f32_to_bf16=*/true)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        m.is_kquant = false;
        m.is_tq2_t  = false;
        m.had_w1 = false;
        m.had_w2 = false;
        m.h_had_w1_signs = m.h_had_w2_signs = nullptr;
        m.d_had_w1_signs = m.d_had_w2_signs = nullptr;
        m.peer_had_w1_signs = m.peer_had_w2_signs = nullptr;

        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else if (nc_qtype_is_tq(q1) && nc_qtype_is_tq(q2)) {
            if (L <= 0 || I <= 0 || (L % 128) != 0 || (I % 128) != 0) {
                err = "TQ trellis experts require positive expert_latent_dim (" + std::to_string(L) +
                      ") and expert_hidden_dim (" + std::to_string(I) + ") divisible by 128 in " + bpref;
                return false;
            }
            m.tq_dispatch  = nc_tq_resolve_dispatch(q1, q2);
            m.tq_w1_cpu_fn = nc_tq_resolve_cpu_row_fn(q1);
            m.tq_w2_cpu_fn = nc_tq_resolve_cpu_row_fn(q2);
            if (!m.tq_dispatch.valid() || !m.tq_w1_cpu_fn || !m.tq_w2_cpu_fn) {
                err = "unsupported trellis expert pair (" + std::string(nc_qtype_name(q1)) + ", " +
                      std::string(nc_qtype_name(q2)) + ") on this backend in " + bpref;
                return false;
            }
            m.is_tq2_t = true;
            m.w1_qtype = q1;
            m.w2_qtype = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            tq_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        if (had_w1 || had_w2) {
            if (!m.is_tq2_t) {
                err = "prism.hadamard rotation is only supported for TQ2_T/TQK6/TQK7 routed experts (got " +
                      std::string(nc_qtype_name(q1)) + "/" + std::string(nc_qtype_name(q2)) + " in " + bpref + ")";
                return false;
            }
            m.had_w1 = had_w1;
            m.had_w2 = had_w2;
            if (had_spec && had_spec->active && had_spec->explicit_signs) {
                if (m.had_w1) {
                    m.h_had_w1_signs = had_spec->signs_for(L);
                    m.d_had_w1_signs = g.had_signs_for(L);
                    if (!m.h_had_w1_signs || !m.d_had_w1_signs) {
                        err = "missing prism.hadamard sign vector for width " + std::to_string(L) + " in " + bpref;
                        return false;
                    }
                }
                if (m.had_w2) {
                    m.h_had_w2_signs = had_spec->signs_for(I);
                    m.d_had_w2_signs = g.had_signs_for(I);
                    if (!m.h_had_w2_signs || !m.d_had_w2_signs) {
                        err = "missing prism.hadamard sign vector for width " + std::to_string(I) + " in " + bpref;
                        return false;
                    }
                }
            }
        }

        const ExpertFmt slice_fmt = m.is_tq2_t ? ExpertFmt::TQ2_T
                                  : (m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4);
        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = slice_fmt;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.vram_resident_count = 0;
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true,
                                  bool had_w1 = false, bool had_w2 = false, const NcHadamardSpec* had_spec = nullptr) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut, had_w1, had_w2, had_spec);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant || m.is_tq2_t) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return init_moe_gpu_route_table(g, m, err);
    }

    struct DsaPrePtrs {
        const __nv_bfloat16* p_q  = nullptr;
        const __nv_bfloat16* p_k  = nullptr;
        const __nv_bfloat16* p_v  = nullptr;
        const __nv_bfloat16* p_ik = nullptr;
        const __nv_bfloat16* p_iw = nullptr;
    };

    static DsaPrePtrs dsa_pre_ptrs(const GpuCtx& g, const DsaWeights& d, const NcConfig& cfg, int T) noexcept {
        DsaPrePtrs out;
        out.p_q  = g.d_dsa_q;
        out.p_k  = g.d_dsa_k;
        out.p_v  = g.d_dsa_v;
        out.p_ik = g.d_idx_k;
        out.p_iw = g.d_idx_w;
        if (T == 1) {
            const int q_dim     = cfg.n_heads * cfg.head_dim;
            const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
            const int idx_k_dim = cfg.dsa_head_dim;
            if (d.fused_in_mode == 5) {
                out.p_q  = g.d_dsa_fused;
                out.p_k  = out.p_q  + q_dim;
                out.p_v  = out.p_k  + kv_dim;
                out.p_ik = out.p_v  + kv_dim;
                out.p_iw = out.p_ik + idx_k_dim;
            } else if (d.fused_in_mode == 4) {
                out.p_q  = g.d_dsa_fused;
                out.p_k  = out.p_q  + q_dim;
                out.p_ik = out.p_k  + kv_dim;
                out.p_iw = out.p_ik + idx_k_dim;
            }
        }
        return out;
    }

    static bool dsa_wo_q8_on(const DsaWeights& d, const DsaCache& c, const NcConfig& cfg,
                             int pos_start, int T, bool sparse_active) noexcept {
        const int mqa_max_kv = sparse_active ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = nc_kv_is_kvarn(c.kv_type)
            ? (T == 1)
            : ((cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512));
        return (T == 1 && mqa_uses_merge && (cfg.head_dim & 31) == 0 && nc_qtype_is_kquant(d.wo.qtype));
    }

    // Position-free DSA prefix (capturable in CUDA graphs): QKV/idx projections, idx_k norm, and
    // when sparse_active is true, idx_w_proj + idx_q norm + idx_wq_b.
    void run_sibling_linears(GpuCtx& g, const __nv_bfloat16* x_in, const uint8_t* x_q8,
                             int T, int K,
                             const NcLinearWeight* const* lws,
                             __nv_bfloat16* const* outs, int count) const {
        if (x_q8 != nullptr && (K & 255) == 0 && count >= 2 && count <= 6 &&
            (T == 1 || (!debug_disable_multi_m24 && T >= 2 && T <= NC_KQUANT_GEMV_MAX_M))) {
            NcQuantType qts[6];
            const uint8_t* ws_p[6];
            __nv_bfloat16* cs_p[6];
            int ns_p[6];
            int n_fused = 0;
            bool fused_mask[6] = {};
            for (int i = 0; i < count; ++i) {
                const NcLinearWeight* lw = lws[i];
                const bool ok = (T == 1)
                    ? nc_kquant_multi_t1_qtype_ok(lw->qtype)
                    : (nc_kquant_multi_m24_qtype_ok(lw->qtype) &&
                       ((reinterpret_cast<uintptr_t>(lw->raw) & 3u) == 0u));
                if (ok && lw->raw != nullptr && lw->K == K && lw->N > 0) {
                    qts[n_fused]  = lw->qtype;
                    ws_p[n_fused] = lw->raw;
                    cs_p[n_fused] = outs[i];
                    ns_p[n_fused] = lw->N;
                    fused_mask[i] = true;
                    n_fused++;
                }
            }
            if (n_fused >= 2) {
                bool launched = true;
                if (T == 1) {
                    nc_kquant_linear_multi_t1(n_fused, qts, ws_p, cs_p, ns_p, x_q8, K, g.stream);
                } else {
                    launched = nc_kquant_linear_multi_m24(n_fused, qts, ws_p, cs_p, ns_p, x_q8, T, K, g.stream);
                }
                if (launched) {
                    for (int i = 0; i < count; ++i) {
                        if (!fused_mask[i]) {
                            nc_linear(g.cublas, x_in, *lws[i], outs[i], T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                        }
                    }
                    return;
                }
            }
        }
        for (int i = 0; i < count; ++i) {
            nc_linear(g.cublas, x_in, *lws[i], outs[i], T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }
    }

    void run_dsa_mixer_pre(GpuCtx& g, const DsaWeights& d, const NcConfig& cfg,
                           const __nv_bfloat16* x_in, int T, bool sparse_active,
                           const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= NC_KQUANT_GEMV_MAX_M && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T != 1) {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            const NcLinearWeight* lws[2] = {&d.w_fused_in, &d.wv};
            __nv_bfloat16* outs[2] = {g.d_dsa_fused, g.d_dsa_v};
            run_sibling_linears(g, x_in, x_q8, T, cfg.dim, lws, outs, 2);
            if (T != 1) {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            const NcLinearWeight* lws[5] = {&d.wq, &d.wk, &d.wv, &d.idx_wk, &d.idx_w_proj};
            __nv_bfloat16* outs[5] = {g.d_dsa_q, g.d_dsa_k, g.d_dsa_v, g.d_idx_k, g.d_idx_w};
            run_sibling_linears(g, x_in, x_q8, T, cfg.dim, lws, outs, sparse_active ? 5 : 4);
        }

        const DsaPrePtrs ptrs = dsa_pre_ptrs(g, d, cfg, T);
        nc_layernorm_bf16(ptrs.p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);

        if (sparse_active) {
            uint8_t* idxq_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
        }
    }

    // Position-dependent DSA core (always eager): KV append, idx_k append, indexer top-k, and MQA attention.
    void run_dsa_mixer_core(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                            int pos_start, int T, bool sparse_active, bool wo_q8_on) {
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;
        const DsaPrePtrs ptrs = dsa_pre_ptrs(g, d, cfg, T);

        if (nc_kv_is_kvarn(c.kv_type)) {
            nc_kvarn_append(ptrs.p_k, ptrs.p_v, c.kvarn, g.d_kvarn_k_rot, g.d_kvarn_v_rot, pos_start, T, g.stream);
        } else if (c.streamed) {
            nc_kv_cache_append(ptrs.p_k, ptrs.p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type,
                               c.host_k_cache, c.host_v_cache, c.stream_map.page_table);
        } else {
            nc_kv_cache_append(ptrs.p_k, ptrs.p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        }
        if (c.idx_kv_type == NcIdxKvType::KVARN5) {
            nc_idx_kvarn5_append(g.d_idx_kn, c.idx_kvarn5, pos_start, T, g.stream);
        } else {
            nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, c.idx_kv_type);
        }

        const int32_t* sparse_ptr = nullptr;
        if (sparse_active) {
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    ptrs.p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch,
                                    (c.idx_kv_type == NcIdxKvType::Q8 || c.idx_kv_type == NcIdxKvType::KVARN5) ? nc_imma_ok(g.sm_version) : nc_tc_ok(g.sm_version),
                                    false, c.idx_kv_type,
                                    (c.idx_kv_type == NcIdxKvType::KVARN5) ? &c.idx_kvarn5 : nullptr,
                                    g.d_idx_kvarn5_q_rot);
            }
            sparse_ptr = g.d_idx_topk;
        }

        uint8_t* wo_q8 = wo_q8_on ? g.d_act_q8 : nullptr;
        run_dsa_slot_kv_attention(g, make_slot_kv_view(c, pos_start), cfg,
                                  ptrs.p_q, sparse_ptr, g.d_dsa_o, T, wo_q8);
    }

    // Position-free DSA suffix (capturable in CUDA graphs): output projection d.wo.
    void run_dsa_mixer_post(GpuCtx& g, const DsaWeights& d, __nv_bfloat16* x_out, int T, bool wo_q8_on) {
        uint8_t* wo_q8 = wo_q8_on ? g.d_act_q8 : nullptr;
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const bool sparse_active = (pos_start + T > cfg.dsa_topk);
        const bool wo_q8_on = dsa_wo_q8_on(d, c, cfg, pos_start, T, sparse_active);
        run_dsa_mixer_pre(g, d, cfg, x_in, T, sparse_active, x_q8_pre);
        run_dsa_mixer_core(g, d, c, cfg, pos_start, T, sparse_active, wo_q8_on);
        run_dsa_mixer_post(g, d, x_out, T, wo_q8_on);
    }

    // Single indexed K/V attention read entry point per slot (separates K/V row access from indexer K).
    void run_dsa_slot_kv_attention(GpuCtx& g, const NcSlotKvView& kv, const NcConfig& cfg,
                                   const __nv_bfloat16* p_q, const int32_t* sparse_ptr,
                                   __nv_bfloat16* d_out, int T, uint8_t* wo_q8) {
        if (!kv.streamed()) {
            if (nc_kv_is_kvarn(kv.kv_type)) {
                nc_mqa_attention_kvarn(p_q, *kv.kvarn, sparse_ptr, cfg.dsa_topk,
                                       d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                       kv.pos, T, cfg.n_heads, g.stream, wo_q8);
            } else {
                nc_mqa_attention(p_q, kv.k_cache, kv.v_cache, sparse_ptr, cfg.dsa_topk,
                                 d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                 kv.pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv.kv_type,
                                 nc_tc_ok(g.sm_version));
            }
            return;
        }

        // Prefill chunks (T > 8): stage [0, pos + T) once into per-GPU VRAM scratch when the cost
        // rule favors bulk H2D over scattered host_direct reads; otherwise fall back to host_direct.
        // For KVarN with pos + T <= KVARN_STAGE_GROUPS * KVARN_GROUP (512), all reads hit the VRAM
        // FP16 stage, so skip the copy.
        if (T > 8) {
            const int n_rows = kv.pos + T;
            const bool is_kvarn = nc_kv_is_kvarn(kv.kv_type);
            const bool kvarn_in_vram_stage =
                is_kvarn && (n_rows <= strata::kernels::KVARN_STAGE_GROUPS * strata::kernels::KVARN_GROUP);
            const bool scratch_layout_ok =
                !kvarn_in_vram_stage &&
                kv.host_buf != nullptr && kv.copy_runs != nullptr &&
                g.d_kv_scratch_k != nullptr && g.d_kv_scratch_v != nullptr &&
                (size_t)kv.copy_runs->len[0] <= g.kv_scratch_k_row_bytes &&
                (size_t)kv.copy_runs->len[1] <= g.kv_scratch_v_row_bytes &&
                (!is_kvarn || (g.d_kv_scratch_tok_meta != nullptr &&
                               g.d_kv_scratch_kvarn_desc != nullptr &&
                               (size_t)kv.copy_runs->len[2] <= g.kv_scratch_meta_row_bytes));
            if (scratch_layout_ok &&
                nc_kv_should_stage_prefill(kv.pos, T, cfg.dsa_topk, g.kv_scratch_max_rows)) {
                uint8_t* dst[3] = {
                    g.d_kv_scratch_k,
                    g.d_kv_scratch_v,
                    is_kvarn ? reinterpret_cast<uint8_t*>(g.d_kv_scratch_tok_meta) : nullptr,
                };
                if (nc_kv_stage_host_to_scratch(*kv.host_buf, *kv.copy_runs, dst, n_rows, g.stream)) {
                    if (kv.prefill_scratch_rows)  *kv.prefill_scratch_rows  += static_cast<uint64_t>(n_rows);
                    if (kv.prefill_scratch_calls) *kv.prefill_scratch_calls += 1u;
                    if (is_kvarn) {
                        nc_kvarn_write_scratch_desc(*kv.kvarn, g.d_kv_scratch_kvarn_desc,
                                                    g.d_kv_scratch_k, g.d_kv_scratch_v,
                                                    g.d_kv_scratch_tok_meta, g.stream);
                        nc_mqa_attention_kvarn(p_q, *kv.kvarn, sparse_ptr, cfg.dsa_topk,
                                               d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                               kv.pos, T, cfg.n_heads, g.stream, wo_q8,
                                               /*use_host_direct=*/false, g.d_kv_scratch_kvarn_desc);
                    } else {
                        nc_mqa_attention(p_q, g.d_kv_scratch_k, g.d_kv_scratch_v, sparse_ptr, cfg.dsa_topk,
                                         d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                         kv.pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv.kv_type,
                                         nc_tc_ok(g.sm_version), /*page_table=*/nullptr, /*host_direct=*/false);
                    }
                    return;
                }
            }
            if (is_kvarn) {
                nc_mqa_attention_kvarn(p_q, *kv.kvarn, sparse_ptr, cfg.dsa_topk,
                                       d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                       kv.pos, T, cfg.n_heads, g.stream, wo_q8, /*use_host_direct=*/true);
            } else {
                nc_mqa_attention(p_q, kv.host_k_cache, kv.host_v_cache, sparse_ptr, cfg.dsa_topk,
                                 d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                 kv.pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv.kv_type,
                                 nc_tc_ok(g.sm_version), /*page_table=*/nullptr, /*host_direct=*/true);
            }
            return;
        }

        // Decode / MTP-verify (T <= 8): resolve selected rows into the VRAM resident pool and attend
        // through page_table. If T * dsa_topk > n_slots, sub-batch so each resolve fits in n_slots
        // (n_splits is invariant across T <= 8, preserving bit-identical logits).
        const int n_slots = kv.stream_map->n_slots;
        const int sub_T = (sparse_ptr == nullptr || T * cfg.dsa_topk <= n_slots)
            ? T
            : std::max(1, n_slots / std::max(1, cfg.dsa_topk));
        const int q_dim = cfg.n_heads * cfg.head_dim;

        for (int t0 = 0; t0 < T; t0 += sub_T) {
            const int tc = std::min(sub_T, T - t0);
            const int32_t* sp_sub = sparse_ptr ? (sparse_ptr + (size_t)t0 * cfg.dsa_topk) : nullptr;
            nc_kv_stream_resolve(*kv.stream_map, *kv.copy_runs, sp_sub, kv.pos + t0, tc, cfg.dsa_topk, g.stream);
            uint8_t* sub_wo_q8 = (t0 == 0 && tc == T) ? wo_q8 : nullptr;
            if (nc_kv_is_kvarn(kv.kv_type)) {
                nc_mqa_attention_kvarn(p_q + (size_t)t0 * q_dim, *kv.kvarn, sp_sub, cfg.dsa_topk,
                                       d_out + (size_t)t0 * q_dim, g.d_attn_split_o, g.d_attn_split_ml,
                                       kv.pos + t0, tc, cfg.n_heads, g.stream, sub_wo_q8, /*use_host_direct=*/false);
            } else {
                nc_mqa_attention(p_q + (size_t)t0 * q_dim, kv.k_cache, kv.v_cache, sp_sub, cfg.dsa_topk,
                                 d_out + (size_t)t0 * q_dim, g.d_attn_split_o, g.d_attn_split_ml,
                                 kv.pos + t0, tc, cfg.n_heads, cfg.head_dim, g.stream, sub_wo_q8, kv.kv_type,
                                 nc_tc_ok(g.sm_version), kv.stream_map->page_table, /*host_direct=*/false);
            }
        }
    }

    // The batched kernels update every chat's state at the same time, so no chat may appear twice.
    static bool slots_distinct(const std::vector<int>& ids) {
        for (size_t i = 0; i < ids.size(); ++i)
            for (size_t j = 0; j < i; ++j) if (ids[i] == ids[j]) return false;
        return true;
    }

    // Batched DSA mixer across multiple active slots: dense QKV/idx/wo projections run ONCE over T_total,
    // while K/V append, indexer top-k, and sparse MQA attention execute per slot via NcSlotKvView.
    void run_dsa_mixer_batch(GpuCtx& g, const DsaWeights& d, int dsa_idx, bool is_mtp_cache,
                             const std::vector<int>& slot_ids, const std::vector<int>& row_offs,
                             const std::vector<int>& row_cnts, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T_total,
                             const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T_total <= NC_KQUANT_GEMV_MAX_M && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T_total, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T_total == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T_total, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            const NcLinearWeight* lws[2] = {&d.w_fused_in, &d.wv};
            __nv_bfloat16* outs[2] = {g.d_dsa_fused, g.d_dsa_v};
            run_sibling_linears(g, x_in, x_q8, T_total, cfg.dim, lws, outs, 2);
            if (T_total == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T_total, g.stream);
            }
        } else {
            bool any_sparse_pre = false;
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                const auto& sl = slots[(size_t)slot_ids[i]];
                const int pos_s = is_mtp_cache ? sl.mtp_pos : sl.cur_pos;
                if (pos_s + row_cnts[i] > cfg.dsa_topk) { any_sparse_pre = true; break; }
            }
            const NcLinearWeight* lws[5] = {&d.wq, &d.wk, &d.wv, &d.idx_wk, &d.idx_w_proj};
            __nv_bfloat16* outs[5] = {g.d_dsa_q, g.d_dsa_k, g.d_dsa_v, g.d_idx_k, g.d_idx_w};
            run_sibling_linears(g, x_in, x_q8, T_total, cfg.dim, lws, outs, any_sparse_pre ? 5 : 4);
        }

        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T_total, idx_k_dim, cfg.dsa_norm_eps, g.stream);

        bool any_sparse = false;
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            const auto& sl = slots[(size_t)slot_ids[i]];
            const int pos_s = is_mtp_cache ? sl.mtp_pos : sl.cur_pos;
            if (pos_s + row_cnts[i] > cfg.dsa_topk) { any_sparse = true; break; }
        }
        if (any_sparse) {
            uint8_t* idxq_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T_total, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T_total, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const bool can_batch_append = (slot_ids.size() >= 2 && slot_ids.size() <= 4 && T_total == (int)slot_ids.size() &&
                                       slots_distinct(slot_ids));
        bool batch_idx_kvarn5 = can_batch_append;
        bool batch_kvarn = can_batch_append;
        NcIdxKvarn5State idx_k5_states[4];
        int idx_k5_pos[4];
        NcKvarnState kvarn_states[4];
        int kvarn_pos[4];
        bool all_wo_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && g.d_act_q8 != nullptr);
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            const auto& sl = slots[(size_t)slot_ids[i]];
            const DsaCache& c = is_mtp_cache ? sl.mtp_cache : sl.dsa_caches[(size_t)dsa_idx];
            const int pos_s = is_mtp_cache ? sl.mtp_pos : sl.cur_pos;
            const int cnt = row_cnts[i];
            if (batch_idx_kvarn5) {
                if (cnt == 1 && row_offs[i] == (int)i && c.idx_kv_type == NcIdxKvType::KVARN5 && c.idx_kvarn5.active()) {
                    idx_k5_states[i] = c.idx_kvarn5;
                    idx_k5_pos[i] = pos_s;
                } else {
                    batch_idx_kvarn5 = false;
                }
            }
            if (batch_kvarn) {
                if (cnt == 1 && row_offs[i] == (int)i && nc_kv_is_kvarn(c.kv_type) &&
                    c.kvarn.active() && c.kvarn.head_dim == 256) {
                    kvarn_states[i] = c.kvarn;
                    kvarn_pos[i] = pos_s;
                } else {
                    batch_kvarn = false;
                }
            }
            if (all_wo_q8 && !dsa_wo_q8_on(d, c, cfg, pos_s, cnt, pos_s + cnt > cfg.dsa_topk)) {
                all_wo_q8 = false;
            }
        }
        if (batch_kvarn) {
            nc_kvarn_append_batch(p_k, p_v, kvarn_states, g.d_kvarn_k_rot, g.d_kvarn_v_rot,
                                  kvarn_pos, (int)slot_ids.size(), g.stream);
        }
        if (batch_idx_kvarn5) {
            nc_idx_kvarn5_append_batch(g.d_idx_kn, idx_k5_states, idx_k5_pos, (int)slot_ids.size(), g.stream);
        }
        const size_t wo_q8_col_bytes = all_wo_q8 ? nc_act_img_col_bytes(q_dim) : 0u;
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            auto& sl = slots[(size_t)slot_ids[i]];
            DsaCache& c = is_mtp_cache ? sl.mtp_cache : sl.dsa_caches[(size_t)dsa_idx];
            const int pos_s = is_mtp_cache ? sl.mtp_pos : sl.cur_pos;
            const int off = row_offs[i];
            const int cnt = row_cnts[i];

            if (!batch_kvarn) {
                if (nc_kv_is_kvarn(c.kv_type)) {
                    nc_kvarn_append(p_k + (size_t)off * kv_dim, p_v + (size_t)off * kv_dim,
                                    c.kvarn, g.d_kvarn_k_rot, g.d_kvarn_v_rot, pos_s, cnt, g.stream);
                } else if (c.streamed) {
                    nc_kv_cache_append(p_k + (size_t)off * kv_dim, p_v + (size_t)off * kv_dim,
                                       c.k_cache, c.v_cache, pos_s, cnt, cfg.head_dim, g.stream, c.kv_type,
                                       c.host_k_cache, c.host_v_cache, c.stream_map.page_table);
                } else {
                    nc_kv_cache_append(p_k + (size_t)off * kv_dim, p_v + (size_t)off * kv_dim,
                                       c.k_cache, c.v_cache, pos_s, cnt, cfg.head_dim, g.stream, c.kv_type);
                }
            }
            if (!batch_idx_kvarn5) {
                if (c.idx_kv_type == NcIdxKvType::KVARN5) {
                    nc_idx_kvarn5_append(g.d_idx_kn + (size_t)off * idx_k_dim, c.idx_kvarn5, pos_s, cnt, g.stream);
                } else {
                    nc_idx_k_cache_append(g.d_idx_kn + (size_t)off * idx_k_dim, c.idx_k_cache, pos_s, cnt, idx_k_dim, g.stream, c.idx_kv_type);
                }
            }

            const int32_t* sparse_ptr = nullptr;
            if (pos_s + cnt > cfg.dsa_topk) {
                for (int t0 = 0; t0 < cnt; t0 += GpuCtx::IDX_TILE) {
                    const int tc = std::min(GpuCtx::IDX_TILE, cnt - t0);
                    nc_dsa_indexer_topk(g.d_idx_q + (size_t)(off + t0) * idx_q_stride,
                                        p_iw + (size_t)(off + t0) * idx_w_dim,
                                        c.idx_k_cache,
                                        g.d_idx_scores,
                                        g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                        pos_s + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                        g.stream, g.d_idx_topk_scratch,
                                        (c.idx_kv_type == NcIdxKvType::Q8 || c.idx_kv_type == NcIdxKvType::KVARN5) ? nc_imma_ok(g.sm_version) : nc_tc_ok(g.sm_version),
                                        false, c.idx_kv_type,
                                        (c.idx_kv_type == NcIdxKvType::KVARN5) ? &c.idx_kvarn5 : nullptr,
                                        g.d_idx_kvarn5_q_rot);
                }
                sparse_ptr = g.d_idx_topk;
            }

            run_dsa_slot_kv_attention(g, make_slot_kv_view(c, pos_s), cfg,
                                      p_q + (size_t)off * q_dim, sparse_ptr,
                                      g.d_dsa_o + (size_t)off * q_dim, cnt,
                                      all_wo_q8 ? (g.d_act_q8 + (size_t)off * wo_q8_col_bytes) : nullptr);
        }

        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T_total, g.d_fp8_deq, g.stream,
                  all_wo_q8 ? g.d_act_q8 : nullptr, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr, bool fused_in_ready = false) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= NC_KQUANT_GEMV_MAX_M && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            if (!fused_in_ready) nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            if (!fused_in_ready) {
                const NcLinearWeight* lws[2] = {&w.w_fused_in, &w.wv};
                __nv_bfloat16* outs[2] = {g.d_gdp_fused, g.d_gdp_v};
                run_sibling_linears(g, x_in, x_q8, T, cfg.dim, lws, outs, 2);
            } else {
                nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            const NcLinearWeight* lws[6] = {&w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta};
            __nv_bfloat16* outs[6] = {g.d_gdp_q, g.d_gdp_k, g.d_gdp_v, g.d_gdp_gate, g.d_gdp_decay, g.d_gdp_beta};
            run_sibling_linears(g, x_in, x_q8, T, cfg.dim, lws, outs, 6);
        }

        const bool rec = record_gdp_hist && (T <= gdp_hist_rows()) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // The compact WY path beats k_gdp_recurrence_warp128x8 from 512 tokens on Turing and Ada:
        // 1.21 vs 1.52 ms on RTX 2080 Ti, 0.75 vs 1.87 ms on RTX 4090 Laptop (T = 512, 24 heads).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 512;
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        uint8_t* onorm_q8 = (T <= NC_KQUANT_GEMV_MAX_M && (cfg.gdp_v_head_dim & 31) == 0 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Batched GDP mixer across multiple active slots: dense input/output projections and o_norm run ONCE over
    // T_total, while conv1d + gated delta recurrence execute per slot against each slot's GdpState.
    void run_gdp_mixer_batch(GpuCtx& g, const GdpWeights& w, int gdp_idx,
                             const std::vector<int>& slot_ids, const std::vector<int>& row_offs,
                             const std::vector<int>& row_cnts, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T_total,
                             const uint8_t* x_q8_pre = nullptr,
                             const std::vector<GdpState>* hist_pool = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T_total <= NC_KQUANT_GEMV_MAX_M && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T_total, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T_total == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T_total, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            const NcLinearWeight* lws[2] = {&w.w_fused_in, &w.wv};
            __nv_bfloat16* outs[2] = {g.d_gdp_fused, g.d_gdp_v};
            run_sibling_linears(g, x_in, x_q8, T_total, cfg.dim, lws, outs, 2);
            if (T_total == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T_total, g.stream);
            }
        } else {
            const NcLinearWeight* lws[6] = {&w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta};
            __nv_bfloat16* outs[6] = {g.d_gdp_q, g.d_gdp_k, g.d_gdp_v, g.d_gdp_gate, g.d_gdp_decay, g.d_gdp_beta};
            run_sibling_linears(g, x_in, x_q8, T_total, cfg.dim, lws, outs, 6);
        }

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 512;

        const bool do_rec_hist = hist_pool || record_gdp_hist;
        bool batch_gdp = (!do_rec_hist && wy_min_t > 1 && slot_ids.size() >= 2 && slot_ids.size() <= 4 &&
                          T_total == (int)slot_ids.size() && slots_distinct(slot_ids));
        __nv_bfloat16* q_sts[4];
        __nv_bfloat16* k_sts[4];
        __nv_bfloat16* v_sts[4];
        float* ssm_sts[4];
        if (batch_gdp) {
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                if (row_cnts[i] != 1 || row_offs[i] != (int)i) { batch_gdp = false; break; }
                auto& st = slots[(size_t)slot_ids[i]].gdp_states[(size_t)gdp_idx];
                q_sts[i] = st.q_conv;
                k_sts[i] = st.k_conv;
                v_sts[i] = st.v_conv;
                ssm_sts[i] = st.ssm;
            }
        }
        if (batch_gdp) {
            const int B = (int)slot_ids.size();
            nc_gdp_conv1d_silu_qkv_batch(p_q, g.d_gdp_q_c, q_sts, w.q_conv1d, dq,
                                         p_k, g.d_gdp_k_c, k_sts, w.k_conv1d, dk,
                                         p_v, g.d_gdp_v_c, v_sts, w.v_conv1d, dv, B, g.stream);
            nc_gdp_recurrence_batch(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c, p_d, p_b,
                                    w.A_log, w.dt_bias, ssm_sts, g.d_gdp_o, B,
                                    cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                    cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                    cfg.is_gguf, cfg.gdp_hh_outer);
        } else {
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                auto& st = slots[(size_t)slot_ids[i]].gdp_states[(size_t)gdp_idx];
                const int off = row_offs[i];
                const int cnt = row_cnts[i];
                const bool rec = hist_pool ? (cnt > 1) : (record_gdp_hist && (cnt <= gdp_hist_rows()) && (st.ssm_hist != nullptr));
                GdpState hs = st;
                if (hist_pool) {
                    hs = (*hist_pool)[(size_t)gdp_idx];
                    hs.q_conv_hist += (size_t)off * dq * 3u;
                    hs.k_conv_hist += (size_t)off * dk * 3u;
                    hs.v_conv_hist += (size_t)off * dv * 3u;
                    hs.ssm_hist += (size_t)off * cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
                }

                nc_gdp_conv1d_silu_qkv(p_q + (size_t)off * dq, g.d_gdp_q_c + (size_t)off * dq, st.q_conv, w.q_conv1d, dq,
                                       p_k + (size_t)off * dk, g.d_gdp_k_c + (size_t)off * dk, st.k_conv, w.k_conv1d, dk,
                                       p_v + (size_t)off * dv, g.d_gdp_v_c + (size_t)off * dv, st.v_conv, w.v_conv1d, dv,
                                       cnt, g.stream,
                                       rec ? hs.q_conv_hist : nullptr,
                                       rec ? hs.k_conv_hist : nullptr,
                                       rec ? hs.v_conv_hist : nullptr);

                const bool use_wy = (cnt >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                                     cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                     cfg.gdp_num_householder == 3);
                if (!use_wy ||
                    !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                                       g.d_gdp_q_c + (size_t)off * dq, g.d_gdp_k_c + (size_t)off * dk, g.d_gdp_v_c + (size_t)off * dv,
                                       p_d + (size_t)off * dd, p_b + (size_t)off * db,
                                       w.A_log, w.dt_bias, st.ssm, g.d_gdp_o + (size_t)off * dg,
                                       cnt, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                       cfg.is_gguf, cfg.gdp_hh_outer)) {
                    nc_gdp_recurrence(g.d_gdp_q_c + (size_t)off * dq, g.d_gdp_k_c + (size_t)off * dk, g.d_gdp_v_c + (size_t)off * dv,
                                      p_d + (size_t)off * dd, p_b + (size_t)off * db,
                                      w.A_log, w.dt_bias, st.ssm, g.d_gdp_o + (size_t)off * dg,
                                      cnt, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                      cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                      rec ? hs.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
                }
            }
        }

        uint8_t* onorm_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && (cfg.gdp_v_head_dim & 31) == 0 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T_total, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);
        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T_total, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        int  cold_dec_buf = -1;
        bool wait_promo_ev = false;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool defer_task_pkt_h2d = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
        GpuCtx* cold_stream_gpu = nullptr;
        std::vector<const uint8_t*> cold_stream_srcs;

        MoeDispatchPlan() = default;
        MoeDispatchPlan(const MoeDispatchPlan&) = delete;
        MoeDispatchPlan& operator=(const MoeDispatchPlan&) = delete;
        ~MoeDispatchPlan() {
            if (cold_stream_gpu != nullptr) {
                cold_stream_gpu->abort_cold_stream();
                cold_stream_gpu = nullptr;
            }
        }
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m, cudaStream_t upload_stream = nullptr) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.set_expert_slot(c, sl, upload_stream);
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    bool can_gpu_route(const MoeLayerWeights& m, const NcConfig& cfg, int T, bool in_cuda_graph) const noexcept {
#if defined(STRATA_USE_HIP)
        (void)m; (void)cfg; (void)T; (void)in_cuda_graph;
        return false;
#else
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        return gpu_route_on &&
               !in_cuda_graph &&
               !capturing &&
               !elastic_resize_in_progress &&
               m.peer_vram_slots == 0 &&
               m.d_peer_expert_pool == nullptr &&
               m.is_tq2_t &&
               m.tq_dispatch.valid() &&
               m.d_exp_w1_ptrs != nullptr &&
               m.d_exp_w2_ptrs != nullptr &&
               !m.promo_in_flight &&
               m.vram_resident_count == E &&
               E > 0 &&
               T >= 1 && T <= GpuCtx::GPU_ROUTE_MAX_T &&
               K > 0 && T * K <= GpuCtx::ROUTE_IDS_MAX_ELEMS;
#endif
    }

    static bool use_expert_stream(const GpuCtx& g, int T) noexcept {
#if defined(STRATA_USE_HIP)
        (void)g; (void)T;
        return false;
#else
        if (!g.expert_stream || !g.ev_expert_ready || !g.ev_expert_done) return false;
        if (!g.d_exp_glat_q8 || !g.d_exp_inter_q8) return false;
        if (g.expert_stream_mode == 1) return true;
        if (g.expert_stream_mode == 2) return T == 1;
        return false;
#endif
    }

    void wait_peer_after_error(const GpuCtx& g, int n_peer_tasks) {
        if (!peer.active() || n_peer_tasks <= 0) return;
        if (!peer_direct_signal) { cudaEventSynchronize(peer.done_ev); return; }
        cudaSetDevice(peer.dev_id);  // done_ev is not recorded with direct signals
        cudaStreamSynchronize(peer.stream);
        cudaSetDevice(g.dev_id);
    }

    // The crew takes one caller at a time; the streamer threads and the engine threads of all cards share it.
    void copy_crew_locked(uint8_t* const* dst, const uint8_t* const* src, int n, size_t bytes) {
        std::lock_guard<std::mutex> lk(copy_crew_mu);
        copy_crew->copy(dst, src, n, bytes);
    }

    // Test only: positive = delay the experts, negative = delay the router before them (each side of a missing wait).
    void debug_expert_stream_delay(const GpuCtx& g, int delay_ms, cudaStream_t s) const {
#if !defined(STRATA_USE_HIP)
        if (delay_ms <= 0) return;
        int khz = 0;
        (void)cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, g.dev_id);
        k_nc_debug_spin_cycles<<<1, 1, 0, s>>>((uint64_t)delay_ms * (uint64_t)std::max(khz, 100000));
#endif
    }

    static void launch_tq_experts_gpu_route(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                                            int T, uint8_t* glat_q8, uint8_t* inter_q8, cudaStream_t s) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int K = cfg.num_experts_per_tok;
        if (T == 1) {
            m.tq_dispatch.batched(
                g.d_latent_in, 1,
                g.d_w1_ptrs, g.d_w2_ptrs, g.d_task_tok, g.d_task_wt,
                g.d_moe_lat_q8, inter_q8, g.d_latent_accum,
                K, L, I, cfg.clamp_scale,
                m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, s);
        } else {
            const int max_tasks = T * K;
            m.tq_dispatch.grouped_dyn(
                g.d_latent_in, T,
                g.d_groups, max_tasks, max_tasks,
                g.d_task_tok, g.d_task_wt,
                g.d_moe_lat_q8, glat_q8, inter_q8, g.d_latent_accum,
                L, I, cfg.clamp_scale,
                m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, s);
        }
    }

    // GPU-side MoE routing phase 1 (zero host sync, skips latent bf16->f32 and latent D2H):
    // queues router linear, top-k, down_proj, task/group builder kernel, and async IDs D2H to pinned ring.
    void queue_moe_gpu_route(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                             const __nv_bfloat16* shortcut_in, int T,
                             const uint8_t* shortcut_q8, NcStats& stats, int promote_thresh) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        if ((int)g.pending_route_ids.size() >= GpuCtx::ROUTE_IDS_RING) {
            cudaStreamSynchronize(g.stream);
            drain_pending_route_ids(g, stats);
        }

        debug_expert_stream_delay(g, -debug_expert_stream_delay_ms, g.stream);
        const bool use_exp_st = use_expert_stream(g, T);
        const bool overlap_down =
#if !defined(STRATA_USE_HIP)
            (use_exp_st && T <= NC_KQUANT_GEMV_MAX_M && shortcut_q8 != nullptr && nc_qtype_is_kquant(m.down_proj.qtype));
#else
            false;
#endif
        if (overlap_down) {
            cudaEventRecord(g.ev_expert_ready, g.stream);
            cudaStreamWaitEvent(g.expert_stream, g.ev_expert_ready, 0);
            debug_expert_stream_delay(g, debug_expert_stream_delay_ms, g.expert_stream);
            // down_proj reads shortcut_q8 (g.d_act_q8 read-only) and writes g.d_latent_in; touches neither g.d_fp8_deq nor cublas.
            nc_linear(nullptr, shortcut_in, m.down_proj, g.d_latent_in, T, nullptr, g.expert_stream, shortcut_q8, nullptr, 0);
            cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.expert_stream);
            cudaEventRecord(g.ev_expert_done, g.expert_stream);
        }
        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream,
                      shortcut_q8, overlap_down ? nullptr : g.d_act_q8, g.fp8_deq_elems);
        if (T == 1) {
            nc_moe_router_topk_t1_tasks(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                                        m.d_exp_w1_ptrs, m.d_exp_w2_ptrs,
                                        E, K, cfg.routed_scale, cfg.router_bias_in_score_space,
                                        g.d_w1_ptrs, g.d_w2_ptrs, g.d_task_tok, g.d_task_wt, g.stream);
            if (!overlap_down) {
                nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
            }
        } else {
            const int max_g = (L > 1024) ? 4 : 8;
            nc_moe_router_topk_and_group(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                                         m.d_exp_w1_ptrs, m.d_exp_w2_ptrs,
                                         T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, max_g,
                                         g.d_groups, g.d_task_tok, g.d_task_wt, nullptr, g.stream);
            if (!overlap_down) {
                nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
            }
        }

        if (m.vram_resident_count == cfg.num_experts && eprof_path.empty() && g.elastic_moes.empty()) {
            const uint64_t lookups = (uint64_t)T * (uint64_t)K;
            stats.total_expert_lookups += lookups;
            stats.vram_expert_hits += lookups;
        } else if (g.h_route_ids_ring != nullptr) {
            const int rslot = g.route_ids_cur;
            g.route_ids_cur = (rslot + 1) % GpuCtx::ROUTE_IDS_RING;
            cudaMemcpyAsync(g.h_route_ids_ring + (size_t)rslot * GpuCtx::ROUTE_IDS_MAX_ELEMS,
                            g.d_topk_ids, (size_t)T * (size_t)K * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, g.stream);
            g.pending_route_ids.push_back({&m, rslot, T, K, promote_thresh});
        }
        stats.gpu_route_layers++;
        if (overlap_down) {
            // Ensure down_proj finished reading g.d_act_q8 before g.stream overwrites it in attention norm.
            cudaStreamWaitEvent(g.stream, g.ev_expert_done, 0);
        } else {
            cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
        }
#if !defined(STRATA_USE_HIP)
        if (use_exp_st) {
            cudaEventRecord(g.ev_expert_ready, g.stream);
            cudaStreamWaitEvent(g.expert_stream, g.ev_expert_ready, 0);
            debug_expert_stream_delay(g, debug_expert_stream_delay_ms, g.expert_stream);
            launch_tq_experts_gpu_route(g, m, cfg, T, g.d_exp_glat_q8, g.d_exp_inter_q8, g.expert_stream);
            cudaEventRecord(g.ev_expert_done, g.expert_stream);
            g.expert_stream_pending = true;
            stats.expert_stream_layers++;
        }
#endif
    }

    // GPU-side MoE routing phase 2: run TQ2_T experts from device-built task/group arrays + latent norm + up_proj.
    void finish_moe_gpu_route(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                              __nv_bfloat16* routed_out, int T) {
        const int L = cfg.expert_latent_dim;
        if (g.expert_stream_pending) {
            cudaStreamWaitEvent(g.stream, g.ev_expert_done, 0);
            g.expert_stream_pending = false;
        } else {
            launch_tq_experts_gpu_route(g, m, cfg, T, g.d_moe_glat_q8, g.d_moe_inter_q8, g.stream);
        }

        uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // True when every expert of this layer runs on this card: it lives there or is copied there for the piece.
    bool latents_stay_on_card(const GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg, int T) const {
        if (capturing || peer.active()) return false;  // a recorded graph always copies them
        if (m.vram_resident_count == cfg.num_experts && !m.promo_in_flight) return true;
        if (!cold_experts_go_to_card(g, m, T)) return false;
        for (const auto& s : m.slices)
            if (s.fmt != ExpertFmt::MXFP4 && s.fmt != ExpertFmt::KQUANT && s.fmt != ExpertFmt::TQ2_T) return false;
        return true;
    }

    static bool cold_experts_go_to_card(const GpuCtx& g, const MoeLayerWeights& m, int T) {
        return (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
               !m.pinned_mxfp4_no_host && !m.slices.empty() &&
               (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT || m.slices[0].fmt == ExpertFmt::TQ2_T);
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m, g.stream);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= NC_KQUANT_GEMV_MAX_M && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            g.latents_on_host = !latents_stay_on_card(g, m, cfg, T);
            if (g.latents_on_host)
                cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan, bool use_expert_graph = false) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        if (g.promo_later != nullptr) {
            if (T < 32 && g.promo_later_cands.size() > 1) g.promo_later_cands.resize(1);  // keep the first written token quick
            launch_promotions(g, *g.promo_later, g.promo_later_cands, g.promo_later_lru, g.promo_later_T, stats);
            g.promo_later = nullptr;
        }
        cudaEventSynchronize(g.ev_router);
        if (!g.pending_route_ids.empty()) {
            drain_pending_route_ids(g, stats);
        }

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.cold_dec_buf = -1;
        plan.wait_promo_ev = false;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.defer_task_pkt_h2d = (use_expert_graph && plan.use_task_pkt);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        const bool fmt_gpu_cold_ok = !m.pinned_mxfp4_no_host && !m.slices.empty() &&
            (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT || m.slices[0].fmt == ExpertFmt::TQ2_T);
        const bool use_cold_dec = (T <= 8) && g.cold_dec_on && g.cold_stage_slots > 0 && fmt_gpu_cold_ok;
        uint8_t* cold_dst[NcCopyCrew::MAX_BLOCKS];  // cold_stage_slots <= 32
        const uint8_t* cold_src[NcCopyCrew::MAX_BLOCKS];
        bool promo_launched_inline = false;
        auto try_inline_promote = [&](int e, int& out_slot) -> bool {
            if (promo_launched_inline || promote_thresh <= 0 || m.pinned_mxfp4_no_host ||
                m.vram_slots <= 0 || m.promo_in_flight || m.promo_ev == nullptr ||
                (int)m.expert_hits[(size_t)e] < promote_thresh) {
                return false;
            }
            const int ri = g.promo_ring_cur;
            if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) return false;
            const uint64_t safe_ts_cap = std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int victim_slot = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int sl = 0; sl < m.vram_slots; ++sl) {
                if (m.slot_to_expert[(size_t)sl] < 0) { victim_slot = sl; break; }
                if (m.slot_last_use[(size_t)sl] <= safe_ts_cap && m.slot_last_use[(size_t)sl] < best_ts) {
                    best_ts = m.slot_last_use[(size_t)sl];
                    victim_slot = sl;
                }
            }
            if (victim_slot < 0) return false;
            const int old_e = m.slot_to_expert[(size_t)victim_slot];
            if (old_e >= 0) m.set_expert_slot(old_e, -1, g.stream);
            m.slot_to_expert[(size_t)victim_slot] = -1;
            uint8_t* const promo_dst = g.h_promo_ring[ri];
            const uint8_t* const promo_src = m.host_w1_p(e);
            copy_crew_locked(&promo_dst, &promo_src, 1, m.eb.total());
            cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb), g.h_promo_ring[ri], m.eb.total(),
                            cudaMemcpyHostToDevice, g.copy_stream);
            cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
            g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
            cudaEventRecord(m.promo_ev, g.copy_stream);
            m.promo_cands[0] = e;
            m.promo_slots[0] = victim_slot;
            m.promo_count = 1;
            m.promo_in_flight = true;
            m.expert_hits[(size_t)e] = 0;
            stats.lru_promotions++;
            stats.inline_promotions++;
            plan.wait_promo_ev = true;
            promo_launched_inline = true;
            out_slot = victim_slot;
            return true;
        };

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            int cold_buf = -1;
            int cold_staged = 0;
            const int pkt_slot = plan.defer_task_pkt_h2d ? 0 : g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                if (!plan.defer_task_pkt_h2d) g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            if (use_cold_dec) {
                // An inline promotion must not evict an expert that a later k of this token needs.
                for (int k = 0; k < K; ++k) {
                    const int e = h_tids[k];
                    if (e >= 0 && e < E && m.expert_to_slot[(size_t)e] >= 0)
                        m.slot_last_use[(size_t)m.expert_to_slot[(size_t)e]] = m.lru_clock + 1;
                }
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    const auto ef = m.slices[(size_t)e].fmt;
                    const bool e_gpu_ok = use_cold_dec &&
                        (ef == ExpertFmt::MXFP4 || ef == ExpertFmt::KQUANT || ef == ExpertFmt::TQ2_T);
                    int promo_sl = -1;
                    bool staged_on_gpu = false;
                    const uint8_t *cw1p = nullptr, *cw1s = nullptr, *cw2p = nullptr, *cw2s = nullptr;
                    if (e_gpu_ok && try_inline_promote(e, promo_sl)) {
                        cw1p = m.gpu_w1_p(promo_sl, m.eb);
                        cw1s = m.gpu_w1_s(promo_sl, m.eb);
                        cw2p = m.gpu_w2_p(promo_sl, m.eb);
                        cw2s = m.gpu_w2_s(promo_sl, m.eb);
                        staged_on_gpu = true;
                        stats.pcie_cold_experts++;
                    } else if (e_gpu_ok && cold_staged < g.cold_stage_slots) {
                        if (cold_staged == 0) {
                            cold_buf = g.cold_stage_cur;
                            g.cold_stage_cur = (cold_buf + 1) % GpuCtx::COLD_STAGE_BUFS;
                            cudaEventSynchronize(g.ev_cold_compute[cold_buf]);
                            cudaEventSynchronize(g.ev_cold_host_h2d[cold_buf]);  // a streamed copy may still read this buffer
                        }
                        const size_t off = (size_t)cold_staged * m.eb.total();
                        cold_dst[cold_staged] = g.h_cold_stage[cold_buf] + off;
                        cold_src[cold_staged] = m.host_w1_p(e);
                        const uint8_t* db = g.d_cold_stage[cold_buf] + off;
                        cw1p = db;
                        cw1s = db + m.eb.w1_packed;
                        cw2p = cw1s + m.eb.w1_scale;
                        cw2s = cw2p + m.eb.w2_packed;
                        ++cold_staged;
                        staged_on_gpu = true;
                        stats.pcie_cold_experts++;
                    }
                    if (staged_on_gpu) {
                        if (hp) {
                            hp->w1_ptrs[gcnt] = cw1p;
                            hp->s1_ptrs[gcnt] = cw1s;
                            hp->w2_ptrs[gcnt] = cw2p;
                            hp->s2_ptrs[gcnt] = cw2s;
                            hp->tok_idx[gcnt] = 0;
                            hp->weights[gcnt] = wt;
                        } else {
                            g.h_w1_ptrs[gcnt] = cw1p;
                            g.h_s1_ptrs[gcnt] = cw1s;
                            g.h_w2_ptrs[gcnt] = cw2p;
                            g.h_s2_ptrs[gcnt] = cw2s;
                            g.h_task_tok[gcnt] = 0;
                            g.h_task_wt[gcnt]  = wt;
                        }
                        ++gcnt;
                    } else {
                        CpuExpertGroup cg;
                        cg.fmt       = ef;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = 1;
                        cg.token_idx[0] = 0;
                        cg.weight[0]    = wt;
                        cg.had_w1       = m.had_w1;
                        cg.had_w2       = m.had_w2;
                        cg.had_w1_signs = m.h_had_w1_signs;
                        cg.had_w2_signs = m.h_had_w2_signs;
                        cg.w1_tq_fn     = m.tq_w1_cpu_fn;
                        cg.w2_tq_fn     = m.tq_w2_cpu_fn;
                        plan.cpu_groups.push_back(cg);
                    }
                    if (promo_sl < 0 && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (ef == ExpertFmt::MXFP4 || ef == ExpertFmt::KQUANT || ef == ExpertFmt::TQ2_T) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            if (cold_staged > 0) {
                copy_crew_locked(cold_dst, cold_src, cold_staged, m.eb.total());
                cudaMemcpyAsync(g.d_cold_stage[cold_buf], g.h_cold_stage[cold_buf],
                                (size_t)cold_staged * m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[cold_buf], g.copy_stream);
                plan.cold_dec_buf = cold_buf;
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    if (!plan.defer_task_pkt_h2d) {
                        cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                        cudaMemcpyHostToDevice, g.stream);
                    }
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                g.gpu_buckets[(size_t)e].clear();
                if (peer.active()) g.peer_buckets[(size_t)e].clear();
                g.cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        g.gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        g.peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        g.cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::TQ2_T)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!g.cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::TQ2_T) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const bool tq2_imma_shape = (m.is_tq2_t && (cfg.expert_latent_dim & 127) == 0 && (cfg.expert_hidden_dim & 127) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            const size_t max_gpu_g  = (T >= 32 && nc_tc_ok(g.sm_version) && mxfp4_tc_shape) ? 64
                                    : (T > 8 && nc_imma_ok(g.sm_version) && tq2_imma_shape) ? 128 : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64
                                    : (T > 8 && peer.active() && nc_imma_ok(peer.sm_version) && tq2_imma_shape) ? 128 : base_gpu_g;

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            int cold_buf = -1, cold_staged = 0;
            const bool use_pcie_cold = cold_experts_go_to_card(g, m, T);
            for (int e = 0; e < E; ++e) {
                const auto& gb = g.gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = g.peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = g.cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    const auto ef = m.slices[(size_t)e].fmt;
                    const bool ef_gpu_ok = (ef == ExpertFmt::MXFP4 || ef == ExpertFmt::KQUANT || ef == ExpertFmt::TQ2_T);
                    int promo_sl = -1;
                    if (use_cold_dec && ef_gpu_ok && !plan.promote_candidates.empty() &&
                        plan.promote_candidates[0] == e && try_inline_promote(e, promo_sl)) {
                        for (size_t i = 0; i < cb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, cb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.gpu_w1_p(promo_sl, m.eb);
                            grp.w1_scale   = m.gpu_w1_s(promo_sl, m.eb);
                            grp.w2_packed  = m.gpu_w2_p(promo_sl, m.eb);
                            grp.w2_scale   = m.gpu_w2_s(promo_sl, m.eb);
                            grp.tok_offset = tok_off;
                            grp.count      = c;
                            g_grps_dst[grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                g_toks_dst[tok_off + j] = cb[i + j].first;
                                g_wts_dst[tok_off + j]  = cb[i + j].second;
                            }
                            tok_off += c;
                        }
                        stats.pcie_cold_experts++;
                    } else if (use_cold_dec && ef_gpu_ok && cold_staged < g.cold_stage_slots) {
                        if (cold_staged == 0) {
                            cold_buf = g.cold_stage_cur;
                            g.cold_stage_cur = (cold_buf + 1) % GpuCtx::COLD_STAGE_BUFS;
                            cudaEventSynchronize(g.ev_cold_compute[cold_buf]);
                            cudaEventSynchronize(g.ev_cold_host_h2d[cold_buf]);  // a streamed copy may still read this buffer
                        }
                        const size_t off = (size_t)cold_staged * m.eb.total();
                        cold_dst[cold_staged] = g.h_cold_stage[cold_buf] + off;
                        cold_src[cold_staged] = m.host_w1_p(e);
                        const uint8_t* db = g.d_cold_stage[cold_buf] + off;
                        const uint8_t* cw1s = db + m.eb.w1_packed;
                        const uint8_t* cw2p = cw1s + m.eb.w1_scale;
                        const uint8_t* cw2s = cw2p + m.eb.w2_packed;
                        ++cold_staged;
                        for (size_t i = 0; i < cb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, cb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = db;
                            grp.w1_scale   = cw1s;
                            grp.w2_packed  = cw2p;
                            grp.w2_scale   = cw2s;
                            grp.tok_offset = tok_off;
                            grp.count      = c;
                            g_grps_dst[grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                g_toks_dst[tok_off + j] = cb[i + j].first;
                                g_wts_dst[tok_off + j]  = cb[i + j].second;
                            }
                            tok_off += c;
                        }
                        stats.pcie_cold_experts++;
                    } else if (use_pcie_cold && ef_gpu_ok) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                        stats.pcie_cold_experts++;
                    } else {
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            cg.had_w1       = m.had_w1;
                            cg.had_w2       = m.had_w2;
                            cg.had_w1_signs = m.h_had_w1_signs;
                            cg.had_w2_signs = m.h_had_w2_signs;
                            cg.w1_tq_fn     = m.tq_w1_cpu_fn;
                            cg.w2_tq_fn     = m.tq_w2_cpu_fn;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            if (T > 8 && tq2_imma_shape) {
                if (grp_cnt > 1 && nc_imma_ok(g.sm_version)) {
                    std::sort(g_grps_dst, g_grps_dst + grp_cnt,
                              [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                }
                if (p_grp_cnt > 1 && peer.active() && nc_imma_ok(peer.sm_version)) {
                    std::sort(p_grps_dst, p_grps_dst + p_grp_cnt,
                              [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                }
            }
            if (cold_staged > 0) {
                copy_crew_locked(cold_dst, cold_src, cold_staged, m.eb.total());
                cudaMemcpyAsync(g.d_cold_stage[cold_buf], g.h_cold_stage[cold_buf],
                                (size_t)cold_staged * m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[cold_buf], g.copy_stream);
                plan.cold_dec_buf = cold_buf;
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
            // The MTP callers do not check for a failed copy, so their one layer keeps the two-buffer path.
            if (T >= 32 && &m != &mtp.moe && !plan.cold_pcie.empty() && g.cold_ring_bufs >= 3 &&
                g.cold_streamer && g.cold_streamer->running && !(debug_cold_stream_fault_mask & 8)) {
                std::sort(plan.cold_pcie.begin(), plan.cold_pcie.end(),
                          [](const auto& a, const auto& b) {
                              if (a.second.size() != b.second.size()) return a.second.size() > b.second.size();
                              return a.first < b.first;
                          });
                plan.cold_stream_srcs.resize(plan.cold_pcie.size());
                for (size_t ci = 0; ci < plan.cold_pcie.size(); ++ci) {
                    plan.cold_stream_srcs[ci] = m.host_w1_p(plan.cold_pcie[ci].first);
                }
                cudaEventRecord(g.ev_cold_host_h2d[0], g.copy_stream);
                cudaEventRecord(g.ev_cold_host_h2d[1], g.copy_stream);
                if (debug_cold_stream_fault_mask & 2) {
                    const size_t rbytes = (size_t)g.cold_stage_slots * m.eb.total();
                    for (int ri = 0; ri < g.cold_ring_bufs; ++ri) {
                        cudaMemsetAsync(g.d_cold_ring[ri], 0x5A, rbytes, g.stream);
                    }
                }
                {
                    auto& st = *g.cold_streamer;
                    std::lock_guard<std::mutex> lk(st.mu);
                    st.expert_srcs = plan.cold_stream_srcs.data();
                    st.n_total = (int)plan.cold_pcie.size();
                    st.eb_total = m.eb.total();
                    st.round_slots = g.cold_stage_slots;
                    st.copy_delay_ms = debug_cold_stream_delay_ms;
                    st.fault_mask = debug_cold_stream_fault_mask;
                    st.abort = false;
                    st.job_error = false;
                    st.error_msg.clear();
                    st.ready_q.clear();
                    st.ready_head = 0;
                    for (int ri = 0; ri < g.cold_ring_bufs; ++ri) st.ring_free[ri] = true;
                    st.job_done = false;
                    st.job_active = true;
                }
                g.cold_streamer->cv.notify_all();
                plan.cold_stream_gpu = &g;
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_tq2_t) {
                    m.tq_dispatch.batched(
                        peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale,
                        m.had_w1, m.peer_had_w1_signs, m.had_w2, m.peer_had_w2_signs, peer.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_tq2_t) {
                    m.tq_dispatch.grouped(
                        peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale,
                        m.had_w1, m.peer_had_w1_signs, m.had_w2, m.peer_had_w2_signs, peer.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty() && !single_d2h && !g.latents_on_host) {  // not foreseen by latents_stay_on_card
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaStreamSynchronize(g.stream);
            g.latents_on_host = true;
        }
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    // Async LRU promotion batch over the pinned ring and g.copy_stream.
    void launch_promotions(GpuCtx& g, MoeLayerWeights& m, const std::vector<int>& cands, uint64_t pre_chunk_lru, int T, NcStats& stats) {
        if (!cands.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)cands.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? pre_chunk_lru
                                                   : std::min(pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = cands[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.set_expert_slot(old_e, -1, g.stream);
                m.slot_to_expert[(size_t)victim_slot] = -1;
                uint8_t* const pdst = g.h_promo_ring[ri];
                const uint8_t* const psrc = m.host_w1_p(cand);
                copy_crew_locked(&pdst, &psrc, 1, m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Phase 3a: run GPU routed experts (optional T == 1 CUDA graph with fixed packet slot 0),
    // merge peer + CPU cold experts, and launch async LRU promotion on copy_stream.
    bool finish_moe_experts(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T,
                            NcStats& stats, MoeDispatchPlan& plan,
                            int block_idx = -1, bool use_expert_graph = false, std::string* err = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        if (plan.n_gpu_tasks > 0) {
            if (plan.wait_promo_ev && m.promo_ev != nullptr) {
                cudaStreamWaitEvent(g.stream, m.promo_ev, 0);
            }
            if (plan.cold_dec_buf >= 0) {
                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[plan.cold_dec_buf], 0);
            }
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            auto launch_batched_t1 = [&]() {
                if (plan.defer_task_pkt_h2d) {
                    cudaMemcpyAsync(g.d_task_pkt + plan.pkt_slot, g.h_task_pkt + plan.pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, g.stream);
                }
                if (m.is_tq2_t) {
                    m.tq_dispatch.batched(
                        g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale,
                        m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                        dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
                }
            };

            if (!plan.use_grouped_gpu) {
                if (use_expert_graph && plan.defer_task_pkt_h2d && block_idx >= 0 && err != nullptr) {
                    const uint64_t ekey = ((uint64_t)(uint32_t)block_idx << 8) | (uint64_t)(uint32_t)plan.n_gpu_tasks;
                    const size_t max_eg = std::max<size_t>(256, blocks.size() * (size_t)GpuTaskPacket::MAX_K);
                    if (m.is_tq2_t) nc_tq_warm_tex(g.stream);
                    if (!run_graph_cached(g, g.expert_graphs, g.expert_graph_bad, max_eg, ekey,
                                          launch_batched_t1, stats, *err)) {
                        // Leave nothing running that still reads or writes the shared staging buffers.
                        if (plan.cpu_async_started) {
                            cpu_pool->wait_groups_async();
                            plan.cpu_async_started = false;
                        }
                        cudaStreamSynchronize(g.copy_stream);
                        cudaStreamSynchronize(g.stream);
                        wait_peer_after_error(g, plan.n_peer_tasks);
                        return false;
                    }
                } else {
                    launch_batched_t1();
                }
            } else if (m.is_tq2_t) {
                m.tq_dispatch.grouped(
                    g.d_latent_in, T,
                    dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                    dg_toks, dg_wts,
                    g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                    L, I, cfg.clamp_scale,
                    m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
            } else if (m.is_kquant) {
                nc_kquant_experts_gpu_grouped(
                    m.w1_qtype, m.w2_qtype, (T <= NC_KQUANT_GEMV_MAX_M) ? nullptr : g.d_latent_in, T,
                    dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                    dg_toks, dg_wts, g.d_moe_inter,
                    g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
            if (plan.cold_dec_buf >= 0) {
                cudaEventRecord(g.ev_cold_compute[plan.cold_dec_buf], g.stream);
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && !m.is_tq2_t && (L & 31) == 0 && (I & 31) == 0);
            const bool tq2_imma_cold = (m.is_tq2_t && T > 8 && nc_tc_ok(g.sm_version) && (L & 127) == 0 && (I & 127) == 0);
            const size_t max_cg = tq2_imma_cold ? 128u
                                : ((m.is_kquant || m.is_tq2_t) ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u));
            if (plan.cold_stream_gpu != nullptr) {
                auto& st = *g.cold_streamer;
                const int fmask = debug_cold_stream_fault_mask;
                const int max_coalesce = (fmask & 1) ? 1 : GpuCtx::COLD_COALESCE_MAX_ROUNDS;
                bool first_cold_launch = true;
                std::vector<GpuCtx::ColdReadyRound> batch;
                batch.reserve((size_t)max_coalesce);
                for (;;) {
                    batch.clear();
                    {
                        std::unique_lock<std::mutex> lk(st.mu);
                        st.cv.wait(lk, [&]() { return st.ready_head < st.ready_q.size() || st.job_error || st.job_done; });
                        if (st.job_error) {
                            const std::string em = st.error_msg;
                            lk.unlock();
                            g.abort_cold_stream();
                            plan.cold_stream_gpu = nullptr;
                            if (plan.cpu_async_started) {
                                cpu_pool->wait_groups_async();
                                plan.cpu_async_started = false;
                            }
                            wait_peer_after_error(g, plan.n_peer_tasks);
                            if (err) *err = em;
                            return false;
                        }
                        if (st.ready_head >= st.ready_q.size() && st.job_done) break;
                        batch.push_back(st.ready_q[st.ready_head++]);
                        while ((int)batch.size() < max_coalesce && st.ready_head < st.ready_q.size()) {
                            const int next_rs = st.ready_q[st.ready_head].ring_slot;
                            if (cudaEventQuery(g.ev_cold_ring_copy[next_rs]) == cudaSuccess) {
                                batch.push_back(st.ready_q[st.ready_head++]);
                            } else {
                                break;
                            }
                        }
                    }

                    const int lb = g.cold_launch_cur;
                    g.cold_launch_cur ^= 1;
                    cudaEventSynchronize(g.ev_cold_launch_h2d[lb]);

                    int c_grps = 0, c_toks = 0;
                    for (const auto& r : batch) {
                        uint8_t* d_stage_base = g.d_cold_ring[r.ring_slot];
                        for (int si = 0; si < r.n_exp; ++si) {
                            const auto& toks = plan.cold_pcie[(size_t)(r.base + si)].second;
                            const size_t off = (size_t)si * m.eb.total();
                            const uint8_t* dw1_p = d_stage_base + off;
                            const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                            const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                            const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                            for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                                const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                                GpuExpertGroup grp;
                                grp.w1_packed  = dw1_p;
                                grp.w1_scale   = dw1_s;
                                grp.w2_packed  = dw2_p;
                                grp.w2_scale   = dw2_s;
                                grp.tok_offset = c_toks;
                                grp.count      = c;
                                g.h_cold_groups[lb][c_grps++] = grp;
                                for (int j = 0; j < c; ++j) {
                                    g.h_cold_tok[lb][c_toks + j] = toks[ti + j].first;
                                    g.h_cold_wt[lb][c_toks + j]  = toks[ti + j].second;
                                }
                                c_toks += c;
                            }
                        }
                    }
                    if (tq2_imma_cold && c_grps > 1) {
                        std::sort(g.h_cold_groups[lb], g.h_cold_groups[lb] + c_grps,
                                  [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                    }

                    if (!(fmask & 2)) {
                        for (const auto& r : batch) {
                            cudaStreamWaitEvent(g.stream, g.ev_cold_ring_copy[r.ring_slot], 0);
                        }
                    }
                    cudaMemcpyAsync(g.d_cold_groups[lb], g.h_cold_groups[lb], (size_t)c_grps * sizeof(GpuExpertGroup),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_cold_tok[lb], g.h_cold_tok[lb], (size_t)c_toks * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_cold_wt[lb], g.h_cold_wt[lb], (size_t)c_toks * sizeof(float),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_cold_launch_h2d[lb], g.stream);

                    if (fmask & 1) {
                        debug_expert_stream_delay(g, std::max(debug_cold_stream_delay_ms, 5), g.stream);
                    }
                    if (m.is_tq2_t) {
                        const __nv_bfloat16* tq_lat_in = (first_cold_launch && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                        m.tq_dispatch.grouped(
                            tq_lat_in, T,
                            g.d_cold_groups[lb], c_grps, c_toks,
                            g.d_cold_tok[lb], g.d_cold_wt[lb],
                            g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                            L, I, cfg.clamp_scale,
                            m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
                    } else if (m.is_kquant) {
                        const __nv_bfloat16* kq_lat_in = (first_cold_launch && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                        nc_kquant_experts_gpu_grouped(
                            m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                            g.d_cold_groups[lb], c_grps, c_toks,
                            g.d_cold_tok[lb], g.d_cold_wt[lb], g.d_moe_inter,
                            g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream);
                    } else {
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, g.d_cold_groups[lb], c_grps,
                            g.d_cold_tok[lb], g.d_cold_wt[lb], g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                    }
                    first_cold_launch = false;

                    for (const auto& r : batch) {
                        cudaEventRecord(g.ev_cold_ring_compute[r.ring_slot], g.stream);
                    }
                    {
                        std::lock_guard<std::mutex> lk(st.mu);
                        for (const auto& r : batch) st.ring_free[r.ring_slot] = true;
                    }
                    st.cv.notify_all();
                }

                bool had_err = false;
                std::string em;
                {
                    std::unique_lock<std::mutex> lk(st.mu);
                    st.cv.wait(lk, [&]() { return !st.job_active; });
                    had_err = st.job_error;
                    if (had_err) em = st.error_msg;
                }
                plan.cold_stream_gpu = nullptr;
                if (fmask & 2) cudaStreamSynchronize(g.copy_stream);
                if (had_err) {
                    g.abort_cold_stream();
                    if (plan.cpu_async_started) {
                        cpu_pool->wait_groups_async();
                        plan.cpu_async_started = false;
                    }
                    wait_peer_after_error(g, plan.n_peer_tasks);
                    if (err) *err = em;
                    return false;
                }
            } else {
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);
                cudaEventSynchronize(g.ev_cold_host_h2d[buf]);    // streamed prefill shares these buffers
                cudaEventSynchronize(g.ev_cold_launch_h2d[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                const uint8_t* srcs[32];  // cold_stage_slots <= 32
                for (int si = 0; si < n_exp; ++si) srcs[si] = m.host_w1_p(plan.cold_pcie[(size_t)(base + si)].first);
                uint8_t* dsts[32];
                for (int si = 0; si < n_exp; ++si) dsts[si] = h_stage_base + (size_t)si * m.eb.total();
                copy_crew_locked(dsts, srcs, n_exp, m.eb.total());
                for (int si = 0; si < n_exp; ++si) {
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                if (tq2_imma_cold && c_grps > 1) {
                    std::sort(g.h_cold_groups[buf], g.h_cold_groups[buf] + c_grps,
                              [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.ev_cold_launch_h2d[buf], g.stream);
                if (m.is_tq2_t) {
                    const __nv_bfloat16* tq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    m.tq_dispatch.grouped(
                        tq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf],
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale,
                        m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
                } else if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        if (T >= 32) {
            // The copy to the staging buffer would keep the card waiting here; the next layer runs it behind queued work.
            g.promo_later = &m;
            g.promo_later_T = T;
            g.promo_later_lru = plan.pre_chunk_lru;
            g.promo_later_cands = plan.promote_candidates;
        } else {
            launch_promotions(g, m, plan.promote_candidates, plan.pre_chunk_lru, T, stats);
        }
        return true;
    }

    // Phase 3b: position-free MoE tail (latent RMSNorm -> up_proj), capturable in next segment graph.
    void finish_moe_tail(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                         __nv_bfloat16* routed_out, int T) {
        const int L = cfg.expert_latent_dim;
        uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 3 (combined): used by eager / batch / pipelined / MTP paths.
    bool finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan, std::string* err = nullptr) {
        if (!finish_moe_experts(g, m, cfg, T, stats, plan, -1, false, err)) return false;
        finish_moe_tail(g, m, cfg, routed_out, T);
        return true;
    }

    void sync_emb_stage(int buf = 0) {
        if (buf < 0 || buf > 1) return;
        const int gi = emb_stage_gpu[buf];
        if (gi >= 0 && gi < (int)gpus.size()) {
            auto& g = gpus[(size_t)gi];
            if (g.ev_emb_h2d[buf]) cudaEventSynchronize(g.ev_emb_h2d[buf]);
            emb_stage_gpu[buf] = -1;
        }
    }

    void mark_emb_stage_in_flight(GpuCtx& g, int buf = 0) {
        if (buf < 0 || buf > 1) return;
        if (g.ev_emb_h2d[buf]) {
            cudaEventRecord(g.ev_emb_h2d[buf], g.stream);
            for (size_t i = 0; i < gpus.size(); ++i) {
                if (&gpus[i] == &g) { emb_stage_gpu[buf] = (int)i; break; }
            }
        }
    }

    // Every path that writes h_streams_bridge (ps.h_bridge[0] is the same memory) calls this first.
    void sync_streams_bridge() {
        if (streams_bridge_gpu >= 0) cudaEventSynchronize(gpus[(size_t)streams_bridge_gpu].ev_streams_in);
        streams_bridge_gpu = -1;
    }

    // Hands the wide streams of card gi - 1 to card gi. The next piece overwrites h_streams_bridge (or, with P2P, the
    // previous card's d_streams) while card gi may still be one piece behind, so the copy into card gi must end first.
    bool pass_streams_to_card(int gi, size_t sbytes, std::string& err) {
        auto& g = gpus[(size_t)gi];
        auto& gprev = gpus[(size_t)(gi - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gprev.stream));
        if (p2p_pair[(size_t)gi]) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            debug_expert_stream_delay(g, debug_streams_in_delay_ms, g.stream);
            NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            NC_CUDA_CHECK(cudaEventRecord(g.ev_streams_in, g.stream));
            NC_CUDA_CHECK(cudaStreamWaitEvent(gprev.stream, g.ev_streams_in, 0));
        } else {
            sync_streams_bridge();
            NC_CUDA_CHECK(cudaMemcpy(h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            debug_expert_stream_delay(g, debug_streams_in_delay_ms, g.stream);
            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaEventRecord(g.ev_streams_in, g.stream));
            streams_bridge_gpu = gi;
        }
        return true;
    }

    // Per-slot MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch_slot(SlotState& sl, GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                            int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                            bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        sync_emb_stage();
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage[0]);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage[0], (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        mark_emb_stage_in_flight(gl);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        const bool use_gpu_route = can_gpu_route(m.moe, cfg, T, false);
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_shortcut, T, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        sl.prefix_kv.on_mtp_write(sl.mtp_pos, tok_ids, T, is_speculative_draft, sl.checkpoints);
        sl.clamp_saved_mtp(sl.mtp_pos);
        run_dsa_mixer(gl, m.dsa, sl.mtp_cache, cfg, gl.d_normed, gl.d_mixer_out, sl.mtp_pos, T);
        sl.mtp_pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_ffn_in, T, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        if (use_gpu_route) {
            finish_moe_gpu_route(gl, m.moe, cfg, gl.d_routed_out, T);
        } else {
            sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);
        }

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step_slot(SlotState& sl, GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                           __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                           bool is_speculative_draft = false) {
        run_mtp_batch_slot(sl, gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }

    // Batched 1-token MTP draft step across multiple active slots simultaneously.
    void run_mtp_draft_multi(GpuCtx& gl, const NcConfig& cfg,
                             const std::vector<int>& slot_ids, const std::vector<int>& tok_ids,
                             const std::vector<const __nv_bfloat16*>& prev_h_ptrs,
                             __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh,
                             NcStats& stats, bool is_speculative_draft) {
        const int M = (int)slot_ids.size();
        if (M <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        sync_emb_stage();
        stage_token_embeddings(tok_ids.data(), M, H, cfg.vocab_size, h_emb_stage[0]);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage[0], (size_t)M * H * 2, cudaMemcpyHostToDevice, gl.stream);
        mark_emb_stage_in_flight(gl);
        for (int i = 0; i < M; ++i) {
            cudaMemcpyAsync(gl.d_mtp_res + (size_t)i * H, prev_h_ptrs[(size_t)i],
                            (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, M, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.norm_h, gl.d_ffn_in, M, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, M, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, M, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)M * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, M, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        const bool use_gpu_route = can_gpu_route(m.moe, cfg, M, false);
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, M, H, cfg.norm_eps, gl.stream);
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_shortcut, M, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, M);
        }

        std::vector<int> row_offs((size_t)M);
        std::vector<int> row_cnts((size_t)M, 1);
        for (int i = 0; i < M; ++i) {
            row_offs[(size_t)i] = i;
            auto& sl = slots[(size_t)slot_ids[(size_t)i]];
            sl.prefix_kv.on_mtp_write(sl.mtp_pos, &tok_ids[(size_t)i], 1, is_speculative_draft, sl.checkpoints);
            sl.clamp_saved_mtp(sl.mtp_pos);
        }
        run_dsa_mixer_batch(gl, m.dsa, 0, true, slot_ids, row_offs, row_cnts, cfg,
                            gl.d_normed, gl.d_mixer_out, M, nullptr);
        for (int i = 0; i < M; ++i) {
            slots[(size_t)slot_ids[(size_t)i]].mtp_pos += 1;
        }

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)M * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, M, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_ffn_in, M, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, M);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, M);
        if (use_gpu_route) {
            finish_moe_gpu_route(gl, m.moe, cfg, gl.d_routed_out, M);
        } else {
            sync_and_dispatch_moe(gl, m.moe, cfg, M, has_sc && overlap_cpu, promote_thresh, stats, plan);
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, M, stats, plan);
        }

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)M * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)M * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, M, H, cfg.norm_eps, gl.stream);
        }
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

// Counts of the profile that was loaded (aged by 1/8) plus the hits since then. Repeated calls write the same base, so a
// server can save while it runs: a killed process then still leaves a profile for the next start.
void NcEngine::save_expert_profile(double min_gap_s) {
    if (!impl_ || impl_->eprof_path.empty() || cfg_.num_moe_layers <= 0 || cfg_.num_experts <= 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (min_gap_s > 0.0 && std::chrono::duration<double>(now - impl_->eprof_saved_at).count() < min_gap_s) return;
    std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
    if (impl_->eprof_counts.size() == merged.size())
        for (size_t i = 0; i < merged.size(); ++i) merged[i] = impl_->eprof_counts[i] * 7u / 8u;
    uint64_t hits = 0;
    int moe_idx = 0;
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = bw.moe.profile_hits[(size_t)e];
                hits += h;
                merged[(size_t)moe_idx * cfg_.num_experts + e] += h;
            }
        }
        moe_idx++;
    }
    impl_->eprof_saved_at = now;
    if (hits == impl_->eprof_saved_hits) return;
    Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    impl_->eprof_saved_hits = hits;
}

void NcEngine::unload() {
    if (!impl_) return;
    const int d0 = impl_->gpus.size() >= 1 ? impl_->gpus[0].dev_id : -1;
    const int d1 = impl_->gpus.size() >= 2 ? impl_->gpus[1].dev_id : -1;
    impl_->duo.share.close();  // stage 1 may still wait for a stage 0
    impl_->pipe.w0.shutdown();
    impl_->pipe.w1.shutdown();
    impl_->duo.w0.shutdown();
    impl_->duo.w1.shutdown();
    retire_all_pipe_pending();
    if (impl_->pipe.s0_ticks > 0 || impl_->pipe.s1_ticks > 0) {
        const double avg0 = impl_->pipe.s0_ticks ? (impl_->pipe.s0_ms_sum / (double)impl_->pipe.s0_ticks) : 0.0;
        const double avg1 = impl_->pipe.s1_ticks ? (impl_->pipe.s1_ms_sum / (double)impl_->pipe.s1_ticks) : 0.0;
        const int ld0 = d0 >= 0 ? d0 : 0;
        const int ld1 = d1 >= 0 ? d1 : 0;
        std::fprintf(stderr,
                     "[nc] pipeline stats: stage0(GPU%d)=%.2f ms/tick (%llu ticks) | stage1(GPU%d)=%.2f ms/tick (%llu ticks) | overlap=%llu ticks (prefill=%llu)\n",
                     ld0, avg0, (unsigned long long)impl_->pipe.s0_ticks,
                     ld1, avg1, (unsigned long long)impl_->pipe.s1_ticks,
                     (unsigned long long)impl_->pipe.overlap_ticks,
                     (unsigned long long)impl_->pipe.pf_overlap_ticks);
        if (stats_.head_share_steps > 0) {
            std::fprintf(stderr, "[nc] output head shared by both cards in %llu ticks (GPU%d: %d of %d rows, host %.2f ms per tick)\n",
                         (unsigned long long)stats_.head_share_steps, ld0, impl_->duo.share.last_V0, cfg_.vocab_size, impl_->pipe.host_ms);
        }
        std::fflush(stderr);
    }
    if (d0 >= 0 && impl_->duo.share.redo_stream) {
        cudaSetDevice(d0);
        cudaStreamSynchronize(impl_->duo.share.redo_stream);
    }
    if (d1 >= 0 && (impl_->pipe.bridge_h2d_stream || impl_->pipe.fallback_copy_stream)) {
        cudaSetDevice(d1);
        if (impl_->pipe.bridge_h2d_stream) cudaStreamSynchronize(impl_->pipe.bridge_h2d_stream);
        if (impl_->pipe.fallback_copy_stream) cudaStreamSynchronize(impl_->pipe.fallback_copy_stream);
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        if (g.stream) cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        if (g.expert_stream) { cudaStreamSynchronize(g.expert_stream); g.expert_stream_pending = false; }
        Impl::drain_pending_route_ids(g, stats_);
    }
    save_expert_profile();
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    impl_->drain_df2_pending();
    free_duo_owner_rb_descs();
    impl_->destroy_ckpt_ring();
    impl_->pipe.shutdown_and_free(d0, d1);
#if !defined(STRATA_USE_HIP)
    if (impl_->df2) {
        if (d0 >= 0) cudaSetDevice(d0);
        impl_->df2.reset();
    }
#endif
    if (impl_->df2_tap_ev) {
        if (d0 >= 0) cudaSetDevice(d0);
        cudaEventDestroy(impl_->df2_tap_ev);
        impl_->df2_tap_ev = nullptr;
    }
    impl_->d_df2_single_taps = nullptr;
    impl_->df2_single_taps_on = false;
    impl_->df2_slot_pace.clear();
    impl_->df2_parked.clear();
    impl_->df2_loaded = false;
    impl_->df2_want = false;
    impl_->df2_est_bytes = 0;
    impl_->df2_pipe_g1_est_bytes = 0;
    impl_->df2_pipe_max_drafts = 0;
    impl_->df2_pipe_max_rows = 0;
    impl_->df2_taps_g0 = 0;
    for (auto& h : impl_->pipe_hist) h.clear();
    impl_->df2_shared_slot = -1;
    impl_->df2_pipe_stub = nullptr;
    impl_->df2_duo_stub = nullptr;
    impl_->df2_duo_max_drafts = 0;
    impl_->df2_own_hist.clear();
    impl_->df2_tap_blocks.clear();
    impl_->df2_n_taps = 0;
    impl_->df2_next_pos.clear();
    impl_->df2_n_pend.clear();
    impl_->duo.shutdown_and_free(d0, d1);
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& sl : impl_->slots) {
        impl_->destroy_slot_graphs(sl);
        for (int gi = 0; gi < 2; ++gi) {
            for (int pb = 0; pb < 2; ++pb) {
                if (!sl.d_pipe_rb_desc[pb][gi]) continue;
                cudaSetDevice(impl_->gpus[(size_t)gi].dev_id);
                cudaFree(sl.d_pipe_rb_desc[pb][gi]);
                sl.d_pipe_rb_desc[pb][gi] = nullptr;
            }
        }
        for (size_t gi = 0; gi < sl.d_rb_desc.size() && gi < impl_->gpus.size(); ++gi) {
            if (sl.d_rb_desc[gi]) {
                cudaSetDevice(impl_->gpus[gi].dev_id);
                cudaFree(sl.d_rb_desc[gi]);
                sl.d_rb_desc[gi] = nullptr;
            }
        }
        for (auto& dc : sl.dsa_caches) {
            nc_kv_pinned_free(dc.host_buf);
            dc.k_vmm.release();
            dc.v_vmm.release();
            dc.idx_vmm.release();
        }
        nc_kv_pinned_free(sl.mtp_cache.host_buf);
        sl.mtp_cache.k_vmm.release();
        sl.mtp_cache.v_vmm.release();
        sl.mtp_cache.idx_vmm.release();
    }
    impl_->slots.clear();
    for (auto& g : impl_->gpus) {
        if (g.h_chat_stage) {
            cudaSetDevice(g.dev_id);
            cudaFreeHost(g.h_chat_stage);
            g.h_chat_stage = nullptr;
            g.h_chat_stage_bytes = 0;
        }
    }
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    for (int b = 0; b < 2; ++b) {
        if (impl_->h_emb_stage[b]) { cudaFreeHost(impl_->h_emb_stage[b]); impl_->h_emb_stage[b] = nullptr; }
        impl_->emb_stage_gpu[b] = -1;
    }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->streams_bridge_gpu = -1;
    impl_->cpu_pool.reset();
    impl_->copy_crew.reset();
    impl_->emb_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->hadamard = NcHadamardSpec{};
    impl_->tq_expert_count = 0;
    impl_->debug_cold_stream_delay_ms = 0;
    impl_->debug_cold_stream_fault_mask = 0;
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

// Pinned host-to-card copy speed in GB/s of the current device, 0 if it cannot be measured. Pairs of 16 MiB copies (about 2 ms each).
// An idle card lowers its PCIe link and raises it again under load (RTX 4090 Laptop: 6.7 or 12.2 GB/s at first, then 23.8),
// so the copies repeat until the speed is 20 GB/s or more and stops rising, for at most 0.5 s.
static double nc_probe_h2d_gbps(cudaStream_t stream) {
    double gbps = 0.0;
    constexpr size_t PROBE_B = 16ULL << 20;
    void *h_pr = nullptr, *d_pr = nullptr;
    if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
        std::memset(h_pr, 0, PROBE_B);
        cudaEvent_t pe0 = nullptr, pe1 = nullptr;
        cudaEventCreate(&pe0);
        cudaEventCreate(&pe1);
        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
        float ms = 0.0f;
        const auto t_first = std::chrono::steady_clock::now();
        for (;;) {
            cudaEventRecord(pe0, stream);
            cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
            cudaEventRecord(pe1, stream);
            cudaEventSynchronize(pe1);
            float now_ms = 0.0f;
            if (cudaEventElapsedTime(&now_ms, pe0, pe1) != cudaSuccess || now_ms <= 1e-3f) break;
            const bool rising = (ms == 0.0f) || (now_ms < 0.95f * ms);
            if (ms == 0.0f || now_ms < ms) ms = now_ms;
            const double best = (2.0 * (double)PROBE_B) / ((double)ms * 1e6);
            if (best >= 20.0 && !rising) break;
            if (std::chrono::steady_clock::now() - t_first > std::chrono::milliseconds(500)) break;
        }
#if defined(STRATA_USE_HIP)
        {
            // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
            // (warm copy first, then three timed 16 MiB copies, all synchronized).
            (void)cudaStreamSynchronize(stream);
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
            (void)cudaStreamSynchronize(stream);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
        }
#endif
        gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
    if (d_pr) cudaFree(d_pr);
    if (h_pr) cudaFreeHost(h_pr);
    if (gbps == 0.0) (void)cudaGetLastError();  // a failed allocation is not an error of the caller
    return gbps;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    if (opts.max_slots < 1 || opts.max_slots > 8) {
        err = "invalid --parallel/--slots value " + std::to_string(opts.max_slots) + " (must be 1..8)";
        return false;
    }
    if (opts.kv_resident < 0) {
        err = "invalid --kv-resident value " + std::to_string(opts.kv_resident) + " (must be >= 0)";
        return false;
    }
    if (opts.kv_resident > 0 && opts.kv_resident_chunk <= 0) {
        err = "invalid --kv-resident-chunk value " + std::to_string(opts.kv_resident_chunk) + " (must be > 0)";
        return false;
    }
    if (opts.max_checkpoints < 4) {
        err = "invalid --prompt-cache value " + std::to_string(opts.max_checkpoints) + " (must be >= 4)";
        return false;
    }
    if (opts.checkpoint_every < 0) {
        err = "invalid --prompt-cache-every value " + std::to_string(opts.checkpoint_every) + " (must be >= 0)";
        return false;
    }
    if (opts.elastic && opts.kv_resident > 0) {
        err = "--elastic and --kv-resident cannot be combined: --kv-resident keeps a fixed VRAM resident pool "
              "backed by pinned host RAM, while --elastic dynamically maps full KV in CUDA VMM. "
              "Use --kv-resident without --elastic.";
        return false;
    }
    opts_ = opts;
    if (opts_.checkpoint_every > 0) {
        opts_.checkpoint_every = nc_round_up_128(opts_.checkpoint_every);
    }
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) {
#if defined(STRATA_USE_HIP)
            std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
#else
            std::fprintf(stderr, "[nc] --cuda-graph: coalesced decode / verify segments and T=1 experts run as CUDA graphs\n");
#endif
        }
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
        if (!parse_nc_hadamard_from_gguf(impl_->gguf, cfg_, impl_->hadamard, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    const int n_dsa_with_mtp = cfg_.num_dsa_layers + ((opts.load_mtp && cfg_.has_mtp) ? 1 : 0);
    if (!opts.kv_type_layers.empty() &&
        (int)opts.kv_type_layers.size() != cfg_.num_dsa_layers &&
        (int)opts.kv_type_layers.size() != n_dsa_with_mtp) {
        err = "--kv-layers expects " + std::to_string(cfg_.num_dsa_layers) +
              (n_dsa_with_mtp > cfg_.num_dsa_layers ? (" or " + std::to_string(n_dsa_with_mtp)) : "") +
              " entries (one per DSA layer, MTP last), got " + std::to_string(opts.kv_type_layers.size());
        return false;
    }
    if (!opts.idx_kv_type_layers.empty() &&
        (int)opts.idx_kv_type_layers.size() != cfg_.num_dsa_layers &&
        (int)opts.idx_kv_type_layers.size() != n_dsa_with_mtp) {
        err = "--kv-idx-layers expects " + std::to_string(cfg_.num_dsa_layers) +
              (n_dsa_with_mtp > cfg_.num_dsa_layers ? (" or " + std::to_string(n_dsa_with_mtp)) : "") +
              " entries (one per DSA layer, MTP last), got " + std::to_string(opts.idx_kv_type_layers.size());
        return false;
    }
    bool any_layer_kvarn = nc_kv_is_kvarn(opts.kv_type);
    bool any_layer_q8_q4 = (opts.kv_type == NcKvType::Q8_0 || opts.kv_type == NcKvType::Q4_0);
    bool any_layer_idx_q8 = (opts.idx_kv_type == NcIdxKvType::Q8);
    bool any_layer_idx_kvarn5 = (opts.idx_kv_type == NcIdxKvType::KVARN5);
    for (int di = 0; di < n_dsa_with_mtp; ++di) {
        const NcKvType lkv = Impl::resolve_layer_kv_type(di, opts);
        const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(di, opts);
        if (nc_kv_is_kvarn(lkv)) any_layer_kvarn = true;
        if (lkv == NcKvType::Q8_0 || lkv == NcKvType::Q4_0) any_layer_q8_q4 = true;
        if (lidx == NcIdxKvType::Q8) any_layer_idx_q8 = true;
        if (lidx == NcIdxKvType::KVARN5) any_layer_idx_kvarn5 = true;
    }
    if (any_layer_kvarn) {
        if (cfg_.head_dim != 256 || cfg_.n_kv_heads != 1) {
            err = "KVarN KV cache (--kv kvarn5/kvarn65/kvarn56) requires head_dim == 256 and n_kv_heads == 1 (got head_dim " +
                  std::to_string(cfg_.head_dim) + ", n_kv_heads " + std::to_string(cfg_.n_kv_heads) + ")";
            return false;
        }
    }
    if (any_layer_q8_q4 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if ((any_layer_idx_q8 || any_layer_idx_kvarn5) && (cfg_.dsa_head_dim != 128 || cfg_.dsa_n_heads < 1 || cfg_.dsa_n_heads > 8)) {
        err = "Quantized indexer K cache (--kv-idx q8/kvarn5) requires dsa_head_dim == 128 and 1..8 indexer heads (got head_dim " +
              std::to_string(cfg_.dsa_head_dim) + ", heads " + std::to_string(cfg_.dsa_n_heads) + ")";
        return false;
    }
#if defined(STRATA_USE_HIP)
    if (any_layer_idx_kvarn5) {
        err = "KVarN-5 indexer K cache (--kv-idx kvarn5) is not supported on HIP builds";
        return false;
    }
#endif
    {
        const int min_kv_res = std::max(1, cfg_.dsa_topk);
        if (opts.kv_resident > 0 && opts.kv_resident < min_kv_res) {
            err = "--kv-resident " + std::to_string(opts.kv_resident) +
                  " is below the minimum " + std::to_string(min_kv_res) +
                  " (= dsa_topk): one sparse DSA attention step can attend to up to dsa_topk distinct KV rows simultaneously.";
            return false;
        }
        impl_->eff_kv_resident = (opts.kv_resident > 0 && opts.kv_resident < opts.max_ctx) ? opts.kv_resident : 0;
        if (opts.kv_resident > 0 && impl_->eff_kv_resident == 0 && !opts.quiet) {
            std::fprintf(stderr, "[nc] --kv-resident %d >= --ctx %d: context fits in VRAM, KV streaming disabled\n",
                         opts.kv_resident, opts.max_ctx);
        }
    }
    std::vector<int32_t> draft_vocab_ids;
    if (!std::isfinite(opts.mtp_draft_p_min) || opts.mtp_draft_p_min < 0.0f) {
        err = "--spec-min-p must be finite and >= 0";
        return false;
    }
    if (opts.mtp_draft_n_min < 0) {
        err = "--mtp-draft-n-min must be >= 0";
        return false;
    }
    if (!std::isfinite(opts.mtp_draft_temp) || opts.mtp_draft_temp < 0.0f) {
        err = "--mtp-draft-temp must be finite and >= 0";
        return false;
    }
    if (opts.mtp_draft_top_k < 0) {
        err = "--mtp-draft-top-k must be >= 0";
        return false;
    }
    if (!std::isfinite(opts.mtp_draft_top_p) || opts.mtp_draft_top_p <= 0.0f || opts.mtp_draft_top_p > 1.0f) {
        err = "--mtp-draft-top-p must be finite and in (0, 1]";
        return false;
    }
    if (!std::isfinite(opts.mtp_draft_min_p) || opts.mtp_draft_min_p < 0.0f || opts.mtp_draft_min_p >= 1.0f) {
        err = "--mtp-draft-min-p must be finite and in [0, 1)";
        return false;
    }
    bool want_dflash2 = false;
    if (!opts.draft_kind.empty()) {
        if (opts.draft_kind == "mtp") {
            if (!opts.draft_model_path.empty()) {
                err = "--draft-model is only valid with --draft dflash2";
                return false;
            }
            if (!opts.load_mtp) {
                err = "--draft mtp requires --mtp 1 (or --mtp-dir/--mtp-gguf)";
                return false;
            }
        } else if (opts.draft_kind == "dflash2") {
#if defined(STRATA_USE_HIP)
            err = "--draft dflash2 is not supported on HIP builds";
            return false;
#else
            if (opts.load_mtp) {
                err = "--draft dflash2 cannot be combined with --mtp";
                return false;
            }
            if (opts.draft_model_path.empty()) {
                err = "--draft dflash2 requires --draft-model FILE";
                return false;
            }
            if (opts.mtp_draft_vocab_path.empty()) {
                err = "--draft dflash2 requires --mtp-draft-vocab FILE";
                return false;
            }
            want_dflash2 = true;
#endif
        } else {
            err = "invalid --draft value '" + opts.draft_kind + "' (expected 'mtp' or 'dflash2')";
            return false;
        }
    } else if (!opts.draft_model_path.empty()) {
        err = "--draft-model requires --draft dflash2";
        return false;
    }
    if (!opts.mtp_draft_vocab_path.empty()) {
        if (!nc_load_draft_vocab_file(opts.mtp_draft_vocab_path, cfg_.vocab_size, draft_vocab_ids, err)) {
            return false;
        }
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            for (const auto& kv : impl_->mtp_gguf.meta()) {
                if (kv.first.rfind("prism.hadamard.", 0) == 0) {
                    err = "prism.hadamard metadata in external --mtp-gguf is not supported";
                    return false;
                }
            }
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    // A GGUF brings its own expert size with each layer; starting from the MXFP4 size would leave most of the staging unused.
    impl_->max_eb_total = impl_->is_gguf ? 0 : impl_->eb.total();
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->tq_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        // The picture reader's streams have the default priority 0, which is also the lowest one: writing goes first.
        int prio_low = 0, prio_high = 0;
        if (!opts.mmproj_path.empty()) NC_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_low, &prio_high));
        NC_CUDA_CHECK(cudaStreamCreateWithPriority(&g.stream, cudaStreamDefault, prio_high));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
#if !defined(STRATA_USE_HIP)
        NC_CUDA_CHECK(cudaStreamCreateWithPriority(&g.expert_stream, cudaStreamNonBlocking, prio_high));
#endif
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        g.gpu_buckets.resize((size_t)cfg_.num_experts);
        g.peer_buckets.resize((size_t)cfg_.num_experts);
        g.cpu_buckets.resize((size_t)cfg_.num_experts);
#if !defined(STRATA_USE_HIP)
        // Reserve a fixed 32 MiB cuBLAS workspace up front so runtime elastic KV growth never causes
        // on-demand cuBLAS workspace cudaMalloc failures for new prefill shapes (#10711).
        if (cudaMalloc(&g.d_cublas_ws, 32u << 20) == cudaSuccess) {
            cublasSetWorkspace(g.cublas, g.d_cublas_ws, 32u << 20);
        } else {
            cudaGetLastError();
            g.d_cublas_ws = nullptr;
        }
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        if (impl_->gpus[(size_t)(i - 1)].dev_id == impl_->gpus[(size_t)i].dev_id) continue;
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    size_t draft_head_est_bytes = 0;
    if (opts.load_mtp && cfg_.has_mtp && !draft_vocab_ids.empty()) {
        NcQuantType est_qt = NcQuantType::BF16;
        if (impl_->is_gguf) {
            if (const GgufTensorInfo* oti = impl_->gguf.find("output.weight")) {
                est_qt = (oti->qtype == NcQuantType::MXFP4_BLK) ? NcQuantType::BF16 : oti->qtype;
            }
        } else if (const TensorLoc* oloc = impl_->st.find("output.weight")) {
            if (oloc->dtype == "F8_E4M3" || oloc->dtype == "U8") est_qt = NcQuantType::FP8_B32;
        }
        if (!nc_draft_vocab_qtype_supported(est_qt, cfg_.dim)) {
            err = std::string("unsupported output.weight quantization type for --mtp-draft-vocab: ") +
                  nc_qtype_name(est_qt);
            return false;
        }
        draft_head_est_bytes = nc_draft_vocab_head_bytes(est_qt, (int)draft_vocab_ids.size(), cfg_.dim);
    }
#if !defined(STRATA_USE_HIP)
    if (want_dflash2) {
        if (n_gpus != 1 && n_gpus != 2) {
            std::fprintf(stderr, "[nc] dflash2 disabled (requires 1 or 2 GPUs); using plain writing\n");
        } else if (n_gpus == 1 && opts.max_slots > kDf2OneCardChats) {
            std::fprintf(stderr, "[nc] dflash2 disabled (1-GPU mode requires --parallel 1 or 2); using plain writing\n");
        } else if (!impl_->is_gguf) {
            std::fprintf(stderr, "[nc] dflash2 disabled (requires GGUF K-quant output.weight); using plain writing\n");
        } else {
            const GgufTensorInfo* oti = impl_->gguf.find("output.weight");
            if (!oti || !nc_qtype_is_kquant(oti->qtype)) {
                std::fprintf(stderr, "[nc] dflash2 disabled (output.weight is not a K-quant GGUF type); using plain writing\n");
            } else {
                NcDflash2Info df2_info;
                std::string df2_err;
                if (!nc_dflash2_info(opts.draft_model_path, df2_info, df2_err)) {
                    std::fprintf(stderr, "[nc] dflash2 disabled (%s); using plain writing\n", df2_err.c_str());
                } else {
                    const size_t row_b = (size_t)oti->nbytes / (size_t)cfg_.vocab_size;
                    impl_->df2_est_bytes = (size_t)df2_info.file_bytes +
                                           draft_vocab_ids.size() * row_b + (64ULL << 20);
                    if (n_gpus == 1) impl_->df2_est_bytes += (size_t)(opts.max_slots - 1) * (57ULL << 20);  // each further chat's drafter state
                    impl_->df2_tap_blocks.assign(df2_info.taps.begin(), df2_info.taps.end() - 1);
                    impl_->df2_n_taps = (int)df2_info.taps.size();
                    impl_->df2_want = true;
                }
            }
        }
    }
#endif

    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_min_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_max_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_per_layer.assign((size_t)cfg_.num_moe_layers, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        // Shift one extra block off GPU 1 when a large draft head (>= 512 MiB, e.g. 64K BF16) is added,
        // or off GPU 0 when DFlash2 (>= 512 MiB) is placed on GPU 0.
        if (draft_head_est_bytes >= (512ULL << 20) && auto_split < n_blocks - 1) auto_split += 1;
        if (impl_->df2_est_bytes >= (512ULL << 20) && auto_split > 1) auto_split -= 1;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0) + (double)draft_head_est_bytes;
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i]
                         - (i == n_gpus - 1 ? lm_head_reserve : 0.0)
                         - (i == 0 ? (double)impl_->df2_est_bytes : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    double auto_chunk_gbps = 0.0;  // host-to-card speed measured for the automatic chunk, 0 if it was not needed
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const int n_dsa_est_i  = cfg_.num_dsa_layers + ((opts.load_mtp && cfg_.has_mtp) ? 1 : 0);
        const int active_kv_res = impl_->eff_kv_resident;
        const size_t eff_ctx   = opts.elastic ? (size_t)std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens)) : (size_t)opts.max_ctx;
        const size_t kv_vram_rows = (active_kv_res > 0) ? (size_t)active_kv_res : eff_ctx;
        size_t per_slot_kv_est = 0;
        for (int di = 0; di < n_dsa_est_i; ++di) {
            const NcKvType lkv = Impl::resolve_layer_kv_type(di, opts);
            const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(di, opts);
            const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, lkv);
            const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, lkv);
            size_t idx_b = nc_idx_kv_buffer_bytes((int)eff_ctx, cfg_.dsa_head_dim, lidx);
            if (lidx == NcIdxKvType::KVARN5) {
                idx_b += (size_t)NC_IDX_KVARN5_STAGE_GROUPS * (size_t)NC_IDX_KVARN5_GROUP * 128u * sizeof(uint16_t) +
                         (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t);
            }
            per_slot_kv_est += kv_vram_rows * (k_row_b + v_row_b) + idx_b;
            if (active_kv_res > 0) {
                per_slot_kv_est += nc_kv_stream_map_bytes(opts.max_ctx, active_kv_res);
            }
            if (nc_kv_is_kvarn(lkv)) {
                const size_t slices   = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
                const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(opts.max_ctx);
                const size_t tok_m_rows = (active_kv_res > 0) ? (size_t)active_kv_res : (size_t)opts.max_ctx;
                const size_t tok_m_b  = tok_m_rows * slices * 4u * sizeof(uint16_t);
                const size_t grp_m_b  = n_groups * slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM * sizeof(uint16_t);
                const size_t stage_b  = 2u * (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                                        (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg_.head_dim * sizeof(uint16_t);
                per_slot_kv_est += tok_m_b + grp_m_b + stage_b;
            }
        }
        size_t rot_b = 0;
        if (any_layer_kvarn) {
            // Reserve worst-case auto-chunk (4096) FP32 FWHT rotation scratch per GPU.
            rot_b = (size_t)n_gpus * 2u * 4096u * (size_t)cfg_.head_dim * sizeof(float);
        }
        const bool est_gdp_hist = (opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0 || (impl_->df2_want && n_gpus == 1);
        const size_t gdp_layer_b = ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3u * 2u +
                                   (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        const size_t est_gdp_hist_slots = (size_t)impl_->gdp_hist_rows();
        per_slot_kv_est += (size_t)cfg_.num_gdp_layers * gdp_layer_b * (est_gdp_hist ? (1u + est_gdp_hist_slots) : 1u);
        size_t kv_est = per_slot_kv_est * (size_t)opts.max_slots + rot_b;
        const size_t need_b = model_bytes + kv_est + draft_head_est_bytes + impl_->df2_est_bytes;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
#if !defined(STRATA_USE_HIP)
        // One card that cannot hold the model: a larger chunk lets many tokens share one upload of each missing expert.
        // RTX 4090 Laptop, 24 GB/s, 16k prompts: 360 to 498 tokens/s with 256 on the processor, 1887 to 2404 with 2048 and uploads.
        const char* cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        if (Tmax < 2048 && n_gpus == 1 && opts.peer_device < 0 && model_bytes > sum_free_b && sum_free_b >= (12ULL << 30) &&
            !(cold_env && std::atoi(cold_env) == 0)) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[0]));
            if (nc_tc_ok(nc_device_sm_version(opts.gpu_ids[0]))) {
                const double gbps = nc_probe_h2d_gbps(nullptr);
                if (gbps >= 20.0) { Tmax = 2048; auto_chunk_gbps = gbps; }
            }
        }
#endif
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    for (int b = 0; b < 2; ++b) {
        NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage[b], (size_t)Tmax * H * sizeof(uint16_t)));
    }
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        // Work space of the mixers and of the feed-forward part: one block runs one of them at a time on g.stream and nothing in here
        // outlives it, so the sets share the same memory.
        {
            size_t off = 0, need = 0, dsa_end = 0;
            uint8_t* base = nullptr;
            // Copy of the host K/V rows for prompt reading (--kv-resident): without it attention reads the rows over PCIe one by one, which
            // costs a third of the prompt speed. It gets the space the DSA mixer leaves free here, at least 32,768 rows.
            size_t kv_k_b = 0, kv_v_b = 0, kv_m_b = 0;
            int kv_rows = 0;
            if (impl_->eff_kv_resident > 0) {
                auto widen = [&](int d) {
                    const NcKvType lkv = Impl::resolve_layer_kv_type(d, opts);
                    kv_k_b = std::max(kv_k_b, nc_kv_k_row_bytes(cfg_.head_dim, lkv));
                    kv_v_b = std::max(kv_v_b, nc_kv_v_row_bytes(cfg_.head_dim, lkv));
                    if (nc_kv_is_kvarn(lkv))
                        kv_m_b = std::max(kv_m_b, (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM) * 4u * sizeof(uint16_t));
                };
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b)
                    if (cfg_.blocks[(size_t)b].mixer == MixerKind::DSA_MQA) widen(cfg_.blocks[(size_t)b].dsa_idx);
                if (gi == n_gpus - 1 && opts.load_mtp && cfg_.has_mtp) widen(cfg_.num_dsa_layers);
            }
            auto add = [&](auto*& p, size_t count) {
                using E = std::remove_reference_t<decltype(*p)>;
                if (base != nullptr) p = reinterpret_cast<E*>(base + off);
                off += (count * sizeof(E) + 255u) & ~size_t(255);
            };
            auto lay_out = [&]() {
                off = 0;  // GDP mixer
                // The convolution outputs overlap the fused projection after its first row: with several tokens the fused rows are split
                // into q, k, v, ... before the convolution runs, with one token only the first row is read afterwards.
                add(g.d_gdp_fused, (size_t)Tmax * gdp_fused_dim);
                const size_t fused_end = off;
                off = ((size_t)gdp_fused_dim * sizeof(__nv_bfloat16) + 255u) & ~size_t(255);
                add(g.d_gdp_q_c, (size_t)Tmax * cfg_.gdp_q_dim());
                add(g.d_gdp_k_c, (size_t)Tmax * cfg_.gdp_k_dim());
                add(g.d_gdp_v_c, (size_t)Tmax * cfg_.gdp_v_dim());
                off = std::max(off, fused_end);
                add(g.d_gdp_q, (size_t)Tmax * cfg_.gdp_q_dim());
                add(g.d_gdp_k, (size_t)Tmax * cfg_.gdp_k_dim());
                add(g.d_gdp_v, (size_t)Tmax * cfg_.gdp_v_dim());
                add(g.d_gdp_gate, (size_t)Tmax * cfg_.gdp_o_dim());
                add(g.d_gdp_decay, (size_t)Tmax * cfg_.gdp_n_v_heads);
                add(g.d_gdp_beta, (size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder);
                add(g.d_gdp_o, (size_t)Tmax * cfg_.gdp_o_dim());
                add(g.d_gdp_onorm, (size_t)Tmax * cfg_.gdp_o_dim());
                need = std::max(need, off);
                off = 0;  // DSA mixer
                add(g.d_dsa_fused, (size_t)Tmax * dsa_fused_dim);
                add(g.d_dsa_q, (size_t)Tmax * cfg_.n_heads * cfg_.head_dim);
                add(g.d_dsa_k, (size_t)Tmax * cfg_.head_dim);
                add(g.d_dsa_v, (size_t)Tmax * cfg_.head_dim);
                add(g.d_dsa_o, (size_t)Tmax * cfg_.n_heads * cfg_.head_dim);
                add(g.d_idx_qin, (size_t)Tmax * H);
                add(g.d_idx_q, (size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim);
                add(g.d_idx_k, (size_t)Tmax * cfg_.dsa_head_dim);
                add(g.d_idx_kn, (size_t)Tmax * cfg_.dsa_head_dim);
                add(g.d_idx_w, (size_t)Tmax * cfg_.dsa_n_heads);
                add(g.d_idx_topk, (size_t)Tmax * cfg_.dsa_topk);
                add(g.d_idx_scores, (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx);
                add(g.d_idx_topk_scratch, nc_dsa_topk_scratch_u32(opts.max_ctx));
                if (kv_rows > 0) {
                    add(g.d_kv_scratch_k, (size_t)kv_rows * kv_k_b);
                    add(g.d_kv_scratch_v, (size_t)kv_rows * kv_v_b);
                    if (kv_m_b > 0) {
                        add(g.d_kv_scratch_tok_meta, (size_t)kv_rows * kv_m_b / sizeof(uint16_t));
                        add(g.d_kv_scratch_kvarn_desc, 1);
                    }
                }
                dsa_end = off;
                need = std::max(need, off);
                off = 0;  // dense feed-forward
                add(g.d_dense_inter, (size_t)Tmax * cfg_.hidden_dim);
                need = std::max(need, off);
                off = 0;  // expert feed-forward
                add(g.d_shared_inter, (size_t)Tmax * I);
                if (impl_->is_gguf || impl_->has_mtp_gguf) {
                    add(g.d_moe_glat_q8, (size_t)Tmax * K * nc_act_img_col_bytes(L));
                    add(g.d_moe_inter_q8, (size_t)Tmax * K * nc_act_img_col_bytes(I));
                }
                need = std::max(need, off);
            };
            lay_out();
            if (kv_k_b > 0 && kv_v_b > 0) {
                const size_t row_b = kv_k_b + kv_v_b + kv_m_b;
                const size_t spare_b = need - dsa_end;
                const size_t extra_b = sizeof(strata::kernels::KvarnAttnPool) + 4u * 256u;  // descriptor and rounding
                kv_rows = (int)std::min<size_t>((size_t)opts.max_ctx, std::max<size_t>(32768u, spare_b > extra_b ? (spare_b - extra_b) / row_b : 0u));
                lay_out();
                g.kv_scratch_max_rows       = kv_rows;
                g.kv_scratch_k_row_bytes    = kv_k_b;
                g.kv_scratch_v_row_bytes    = kv_v_b;
                g.kv_scratch_meta_row_bytes = kv_m_b;
            }
            if (!(base = g.dev_alloc<uint8_t>(need, err))) return false;
            lay_out();
        }
        const size_t max_split_slots = nc_mqa_min_split_slots(Tmax);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;
        if (any_layer_idx_kvarn5) {
            const size_t q_rot_el = (size_t)GpuCtx::IDX_TILE * (size_t)cfg_.dsa_n_heads * (size_t)cfg_.dsa_head_dim;
            if (!(g.d_idx_kvarn5_q_rot = g.dev_alloc<float>(q_rot_el, err))) return false;
        }
        if (any_layer_kvarn) {
            if (!(g.d_kvarn_k_rot = g.dev_alloc<float>((size_t)Tmax * cfg_.head_dim, err))) return false;
            if (!(g.d_kvarn_v_rot = g.dev_alloc<float>((size_t)Tmax * cfg_.head_dim, err))) return false;
        }

        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf || impl_->has_mtp_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            const int exp_t = std::min(Tmax, GpuCtx::GPU_ROUTE_MAX_T);
            if (exp_t > 0 && K > 0 && L > 0 && I > 0) {
                if (!(g.d_exp_glat_q8  = g.dev_alloc<uint8_t>((size_t)exp_t * (size_t)K * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_exp_inter_q8 = g.dev_alloc<uint8_t>((size_t)exp_t * (size_t)K * nc_act_img_col_bytes(I), err))) return false;
            }
            if (impl_->hadamard.active && impl_->hadamard.explicit_signs) {
                for (const auto& kv : impl_->hadamard.signs_by_width) {
                    float* dp = g.dev_alloc<float>(kv.second.size(), err);
                    if (!dp) return false;
                    NC_CUDA_CHECK(cudaMemcpy(dp, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice));
                    g.d_had_signs[kv.first] = dp;
                }
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_route_ids_ring,
                                     (size_t)GpuCtx::ROUTE_IDS_RING * (size_t)GpuCtx::ROUTE_IDS_MAX_ELEMS * sizeof(int32_t)));
        g.route_ids_cur = 0;
        g.pending_route_ids.clear();
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
#if !defined(STRATA_USE_HIP)
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_expert_ready, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_expert_done, cudaEventDisableTiming));
#endif
        for (int b = 0; b < 2; ++b) {
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_emb_h2d[b], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_streams_in, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

#if defined(STRATA_USE_HIP)
    impl_->gpu_route_on = false;
    for (auto& g : impl_->gpus) g.expert_stream_mode = 0;
#else
    {
        const char* v = std::getenv("STRATA_NC_GPU_ROUTE");
        impl_->gpu_route_on = !(v && v[0] == '0' && v[1] == '\0');
    }
    {
        const char* v = std::getenv("STRATA_NC_EXPERT_STREAM");
        int env_mode = -1;
        if (v && v[0] == '0' && v[1] == '\0') env_mode = 0;
        else if (v && v[0] == '1' && v[1] == '\0') env_mode = 1;
        else if (v && v[0] == '2' && v[1] == '\0') env_mode = 2;
        for (auto& g : impl_->gpus) {
            g.expert_stream_mode = (env_mode >= 0) ? env_mode
                                                   : ((g.sm_version >= 75 && g.sm_version <= 79) ? 1 : 0);
        }
    }
#endif
    impl_->blocks.resize((size_t)n_blocks);
    impl_->slots.resize((size_t)opts.max_slots);
    for (int s = 0; s < opts.max_slots; ++s) {
        auto& sl = impl_->slots[(size_t)s];
        sl.seg_graphs.resize((size_t)n_gpus);
        sl.seg_graph_bad.resize((size_t)n_gpus);
        sl.gdp_states.resize((size_t)cfg_.num_gdp_layers);
        sl.dsa_caches.resize((size_t)cfg_.num_dsa_layers);
        sl.d_rb_desc.assign((size_t)n_gpus, nullptr);
        sl.n_rb_desc.assign((size_t)n_gpus, 0);
        sl.rb_max_bytes.assign((size_t)n_gpus, 0);
        sl.elastic_dsas.resize((size_t)n_gpus);
        sl.kv_mapped_tokens.assign((size_t)n_gpus, 0);
    }
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true,
                                                     impl_->hadamard.has_w1(b), impl_->hadamard.has_w2(b),
                                                     &impl_->hadamard)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        const bool want_mtp_or_lookup = (opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0;
        const int logits_cap = (opts.max_slots == 1)
            ? (impl_->df2_want ? Impl::DuoState::kMaxT : 6)
            : (want_mtp_or_lookup
                ? std::min(48, std::max(8, opts.max_slots * (std::min(opts.mtp_depth, 5) + 1)))
                : std::max(8, opts.max_slots));
        const int argmax_cap = (opts.max_slots == 1) ? 64 : (logits_cap + 48);
        gl.logits_cap = logits_cap;
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)logits_cap * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>((size_t)argmax_cap, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>((size_t)argmax_cap, err))) return false;
        if (!(gl.d_cand_max     = gl.dev_alloc<float>((size_t)logits_cap * 64u, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>((size_t)logits_cap, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>((size_t)logits_cap * 1024u, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>((size_t)logits_cap * (1024u + 64u), err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (impl_->has_mtp_gguf && (impl_->hadamard.mtp_has_w1() || impl_->hadamard.mtp_has_w2()) && !opts.quiet) {
                    std::fprintf(stderr, "[nc] Note: external --mtp-gguf overrides main GGUF embedded MTP prism.hadamard roles\n");
                }
                const bool mtp_had_w1 = (!impl_->has_mtp_gguf) && impl_->hadamard.mtp_has_w1();
                const bool mtp_had_w2 = (!impl_->has_mtp_gguf) && impl_->hadamard.mtp_has_w2();
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false,
                                                     mtp_had_w1, mtp_had_w2, &impl_->hadamard)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (opts.max_slots > 1) {
                if (!(gl.d_mtp_prev_h = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_slots * H, err))) return false;
            }
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
            if (!draft_vocab_ids.empty()) {
                auto alloc_fn = [&](size_t nb, std::string& aerr) -> uint8_t* {
                    return gl.dev_alloc<uint8_t>(nb, aerr);
                };
                if (!nc_gather_draft_head(gl.output_w, draft_vocab_ids, gl.draft_output_w, alloc_fn, gl.stream, err)) {
                    return false;
                }
                gl.h_draft_vocab = draft_vocab_ids;
                const double draft_mib = (double)nc_draft_vocab_head_bytes(gl.output_w.qtype, gl.draft_output_w.N, H) / (1024.0 * 1024.0);
                const double full_mib  = (double)nc_draft_vocab_head_bytes(gl.output_w.qtype, cfg_.vocab_size, H) / (1024.0 * 1024.0);
                if (!opts.quiet) {
                    std::fprintf(stderr, "[nc] MTP draft head: %d/%d tokens (%s, %.1f MiB vs %.1f MiB full)\n",
                                 gl.draft_output_w.N, cfg_.vocab_size, nc_qtype_name(gl.output_w.qtype), draft_mib, full_mib);
                }
            }
        } else if (!draft_vocab_ids.empty() && !opts.quiet) {
            std::fprintf(stderr, "[nc] Note: --mtp-draft-vocab has no effect because MTP is not loaded\n");
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // ---- Per-slot KV + indexer + GDP + MTP state budget check and allocation ----
    {
        const bool mtp_or_lookup_hist = impl_->is_gguf
            ? ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0)
            : (opts.load_mtp || opts.lookup_min_match > 0);
        const size_t gdp_base_b = ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3u * 2u +
                                  (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

        const bool alloc_gdp_hist = mtp_or_lookup_hist || (impl_->df2_want && n_gpus == 1);
        const size_t slot_gdp_hist_slots = (size_t)impl_->gdp_hist_rows();
        const size_t gdp_layer_b = gdp_base_b * (alloc_gdp_hist ? (1u + slot_gdp_hist_slots) : 1u);

        const int active_kv_res = impl_->eff_kv_resident;
        const size_t idx_vram_ctx = opts.elastic
            ? (size_t)std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens))
            : (size_t)opts.max_ctx;
        const size_t kv_vram_rows = (active_kv_res > 0) ? (size_t)active_kv_res : idx_vram_ctx;

        auto calc_dsa_layer_bytes = [&](int dsa_layer_idx, size_t& out_idx_b) -> size_t {
            const NcKvType lkv = Impl::resolve_layer_kv_type(dsa_layer_idx, opts);
            const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(dsa_layer_idx, opts);
            const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, lkv);
            const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, lkv);
            out_idx_b = nc_idx_kv_buffer_bytes((int)idx_vram_ctx, cfg_.dsa_head_dim, lidx);
            if (lidx == NcIdxKvType::KVARN5) {
                out_idx_b += (size_t)NC_IDX_KVARN5_STAGE_GROUPS * (size_t)NC_IDX_KVARN5_GROUP * 128u * sizeof(uint16_t) +
                             (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t);
            }
            size_t b = kv_vram_rows * (k_row_b + v_row_b) + out_idx_b;
            if (active_kv_res > 0) {
                b += nc_kv_stream_map_bytes(opts.max_ctx, active_kv_res);
            }
            if (nc_kv_is_kvarn(lkv)) {
                const size_t slices   = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
                const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(opts.max_ctx);
                const size_t tok_m_rows = (active_kv_res > 0) ? (size_t)active_kv_res : (size_t)opts.max_ctx;
                const size_t tok_m_b  = tok_m_rows * slices * 4u * sizeof(uint16_t);
                const size_t grp_m_b  = n_groups * slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM * sizeof(uint16_t);
                const size_t stage_b  = 2u * (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                                        (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg_.head_dim * sizeof(uint16_t);
                const size_t desc_cnt = (active_kv_res > 0) ? 2u : 1u;
                b += tok_m_b + grp_m_b + stage_b + 4u * sizeof(int32_t) +
                     desc_cnt * sizeof(strata::kernels::KvarnAttnPool);
            }
            return b;
        };

        // Estimate pipeline DFlash2 memory (slot drafters + GDP history of the groups in flight + wider pipeline buffers)
        // BEFORE per-slot allocation, expert placement, and duo mirrors; shrink max_drafts 3->2->1->0 or P 16->8 if needed.
        const bool want_df2_pipe = impl_->df2_want && opts.pipeline && opts.max_slots >= 2 && opts.max_slots <= 8 && n_gpus == 2 &&
                                   !opts.elastic && !mtp_or_lookup_hist && !impl_->peer.active() &&
                                   opts.dump_taps_dir.empty() && !impl_->seg_graphs_on &&
                                   Impl::df2_pipe_env_enabled();
        impl_->df2_pipe_max_drafts = 0;
        impl_->df2_pipe_max_rows = 0;
        impl_->df2_taps_g0 = 0;
        for (int blk : impl_->df2_tap_blocks) {
            if (n_gpus == 2 && blk < placement_.block_end[0]) impl_->df2_taps_g0++;
        }
        if (want_df2_pipe) {
            const size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            size_t free_now[2] = {0, 0};
            for (int gi = 0; gi < 2; ++gi) {
                size_t tb = 0;
                NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
                cudaMemGetInfo(&free_now[gi], &tb);
            }
            const bool same_dev = (impl_->gpus[0].dev_id == impl_->gpus[1].dev_id);
            size_t n_gdp_g[2] = {0, 0};
            size_t moe_all_b[2] = {0, 0};
            size_t dsa_slot_b[2] = {0, 0}, idx_b = 0;
            const size_t batch_b = 64ULL << 20;   // Dflash2Batch's own buffers and the embedding rows
            for (int b = 0; b < n_blocks; ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer == MixerKind::GDP) n_gdp_g[(size_t)bw.gpu_slot]++;
                else dsa_slot_b[(size_t)bw.gpu_slot] += calc_dsa_layer_bytes(bw.spec.dsa_idx, idx_b);
                if (bw.spec.ffn == FfnKind::MOE) moe_all_b[(size_t)bw.gpu_slot] += (size_t)cfg_.num_experts * bw.moe.eb.total();
            }
            const int max_grp = (opts.max_slots + 1) / 2;
            const int df2_taps_g1 = std::max(0, impl_->df2_n_taps - impl_->df2_taps_g0);
            const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
            auto pipe_g0_tap_bytes = [&](int P) -> size_t {
                return 2u * (size_t)P * (size_t)(impl_->df2_n_taps + df2_taps_g1) * (size_t)H * sizeof(float);
            };
            auto pipe_g1_bytes = [&](int P) -> size_t {
                const size_t log0_b = (P > impl_->gpus[1].logits_cap) ? ((size_t)P * (size_t)cfg_.vocab_size * sizeof(float)) : 0u;
                const size_t log1_b = (size_t)P * (size_t)cfg_.vocab_size * sizeof(float);
                const size_t aux_b = 2u * (size_t)P * (
                    sizeof(int32_t) + sizeof(float) +
                    (size_t)Impl::PipeState::kPipeArgmaxPad * sizeof(float) + sizeof(int32_t) +
                    (size_t)Impl::PipeState::kPipeMaxCand * sizeof(float) + cand_id_stride * sizeof(int32_t));
                const size_t tap_b = 2u * (size_t)P * (size_t)df2_taps_g1 * (size_t)H * sizeof(float);
                return log0_b + log1_b + aux_b + tap_b;
            };
            const size_t slot_drafters_b = (size_t)(opts.max_slots - 1) * (57ULL << 20);
            struct Cand { int d; int p_cap; };
            const Cand cands[] = {{3, 8}, {2, 8}, {1, 8}, {0, 8}};  // above 8 rows a step leaves the fast decode kernels
            int chosen_d = 0;
            int chosen_P = std::max(1, std::min(opts_.max_chunk, max_grp));
            for (const auto& c : cands) {
                const int P = (c.d > 0)
                    ? std::max(1, std::min({opts_.max_chunk, c.p_cap, max_grp * (1 + c.d)}))
                    : std::max(1, std::min(opts_.max_chunk, max_grp));
                const size_t h_rows = (c.d > 0) ? (size_t)P : 0u;   // history rows of one group
                const size_t g0_need = moe_all_b[0] + n_gdp_g[0] * ((size_t)opts.max_slots + 2u * h_rows) * gdp_base_b + dsa_slot_b[0] * (size_t)opts.max_slots +
                                       impl_->df2_est_bytes + ((c.d > 0) ? (slot_drafters_b + batch_b + pipe_g0_tap_bytes(P)) : 0u);
                const size_t g1_need = moe_all_b[1] + n_gdp_g[1] * ((size_t)opts.max_slots + 2u * h_rows) * gdp_base_b + dsa_slot_b[1] * (size_t)opts.max_slots +
                                       ((c.d > 0) ? pipe_g1_bytes(P) : 0u);
                const bool fits = same_dev
                    ? (g0_need + g1_need + reserve_b <= free_now[0])
                    : (g0_need + reserve_b <= free_now[0] && g1_need + reserve_b <= free_now[1]);
                if (fits) {
                    chosen_d = c.d;
                    chosen_P = P;
                    break;
                }
            }
            impl_->df2_pipe_max_drafts = chosen_d;
            impl_->df2_pipe_max_rows = chosen_P;
            if (chosen_d > 0) {
                impl_->df2_est_bytes += slot_drafters_b + batch_b + pipe_g0_tap_bytes(chosen_P);
                impl_->df2_pipe_g1_est_bytes = pipe_g1_bytes(chosen_P);
                if (!impl_->alloc_pipe_hist(cfg_, chosen_P, err)) return false;
            }
            if (!opts.quiet) {
                const double hist_mib = (double)(2u * (n_gdp_g[0] + n_gdp_g[1]) *
                                        (size_t)(chosen_d > 0 ? chosen_P : 0) * gdp_base_b) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                    "[nc] dflash2 pipeline budget: max_drafts=%d, max_rows=%d, slot_drafters=%d (%.0f MiB), gdp_hist=%.1f MiB%s\n",
                    chosen_d, chosen_P, chosen_d > 0 ? opts.max_slots : 0,
                    chosen_d > 0 ? (double)slot_drafters_b / (1024.0 * 1024.0) : 0.0,
                    hist_mib, chosen_d < 3 ? " (reduced to fit VRAM)" : "");
                std::fflush(stderr);
            }
        }

        std::vector<size_t> per_slot_gpu_b((size_t)n_gpus, 0);
        size_t per_slot_idx_b = 0;
        int total_dsa_layers_per_slot = 0;
        for (int b = 0; b < n_blocks; ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer == MixerKind::GDP) {
                per_slot_gpu_b[(size_t)bw.gpu_slot] += gdp_layer_b;
            } else {
                size_t lidx_b = 0;
                per_slot_gpu_b[(size_t)bw.gpu_slot] += calc_dsa_layer_bytes(bw.spec.dsa_idx, lidx_b);
                per_slot_idx_b += lidx_b;
                total_dsa_layers_per_slot++;
            }
        }
        per_slot_gpu_b[(size_t)(n_gpus - 1)] += (size_t)H * sizeof(__nv_bfloat16);
        if (impl_->mtp.loaded) {
            size_t mtp_idx_b = 0;
            per_slot_gpu_b[(size_t)(n_gpus - 1)] += calc_dsa_layer_bytes(cfg_.num_dsa_layers, mtp_idx_b);
            per_slot_idx_b += mtp_idx_b;
            total_dsa_layers_per_slot++;
        }

        impl_->eff_kv_resident_lazy = false;
        impl_->eff_kv_resident_chunk = 0;
        if (active_kv_res > 0 && opts.kv_resident_lazy) {
            std::string lazy_reason;
            if (nc_kv_lazy_supported(opts.gpu_ids.data(), n_gpus, lazy_reason)) {
                auto gcd_sz = [](size_t a, size_t b) {
                    while (b != 0) { size_t t = a % b; a = b; b = t; }
                    return a ? a : size_t(1);
                };
                size_t row_align = 1;
                for (int di = 0; di < total_dsa_layers_per_slot; ++di) {
                    const NcKvType lkv = Impl::resolve_layer_kv_type(di, opts);
                    const bool is_kvarn = nc_kv_is_kvarn(lkv);
                    const size_t slices = is_kvarn ? (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM) : 0u;
                    const size_t tok_meta_row_b = is_kvarn ? (slices * 4u * sizeof(uint16_t)) : 0u;
                    const size_t row_b[3] = { nc_kv_k_row_bytes(cfg_.head_dim, lkv),
                                              nc_kv_v_row_bytes(cfg_.head_dim, lkv),
                                              tok_meta_row_b };
                    const size_t la = nc_kv_lazy_row_align(row_b, is_kvarn ? 3 : 2);
                    row_align = (row_align / gcd_sz(row_align, la)) * la;
                }
                const size_t req_chunk = (size_t)std::max(1, opts.kv_resident_chunk);
                const size_t aligned_chunk = ((req_chunk + row_align - 1u) / row_align) * row_align;
                impl_->eff_kv_resident_lazy = true;
                impl_->eff_kv_resident_chunk = (int)aligned_chunk;
            } else if (!opts.quiet) {
                std::fprintf(stderr, "[nc] --kv-resident-lazy fallback to full host pinning: %s\n",
                             lazy_reason.c_str());
            }
        }

        size_t total_per_slot_b = 0;
        for (size_t b : per_slot_gpu_b) total_per_slot_b += b;
        placement_.max_slots = opts.max_slots;
        placement_.slot_kv_state_mib = (double)total_per_slot_b / (1024.0 * 1024.0);
        placement_.slot_idx_cache_mib = (double)per_slot_idx_b / (1024.0 * 1024.0);
        placement_.total_idx_cache_gib = (double)(per_slot_idx_b * (size_t)opts.max_slots) / (1024.0 * 1024.0 * 1024.0);
        placement_.kv_resident_rows = active_kv_res;
        placement_.kv_resident_lazy = impl_->eff_kv_resident_lazy;
        placement_.kv_resident_chunk = impl_->eff_kv_resident_chunk;

        if (opts.max_slots > 1) {
            const size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            for (int gi = 0; gi < n_gpus; ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                const size_t avail_b = (fb > reserve_b) ? (fb - reserve_b) : 0;
                const size_t need_b  = per_slot_gpu_b[(size_t)gi] * (size_t)opts.max_slots;
                if (need_b > avail_b) {
                    const double need_mib = (double)need_b / (1024.0 * 1024.0);
                    const double slot_mib = (double)per_slot_gpu_b[(size_t)gi] / (1024.0 * 1024.0);
                    const double avail_mib = (double)avail_b / (1024.0 * 1024.0);
                    const double res_mib = (double)reserve_b / (1024.0 * 1024.0);
                    const int max_fit = (per_slot_gpu_b[(size_t)gi] > 0)
                        ? (int)(avail_b / per_slot_gpu_b[(size_t)gi]) : opts.max_slots;
                    char msg[512];
                    std::snprintf(msg, sizeof(msg),
                        "Not enough VRAM on GPU %d for %d parallel slots at --ctx %d (--kv %s%s): "
                        "need %.1f MiB (%.1f MiB/slot on GPU %d, %.1f MiB/slot total), "
                        "available %.1f MiB (after %.1f MiB reserve); max fitting slots: %d",
                        g.dev_id, opts.max_slots, opts.max_ctx, nc_kv_type_name(opts.kv_type),
                        opts.elastic ? ", --elastic" : "",
                        need_mib, slot_mib, g.dev_id, placement_.slot_kv_state_mib,
                        avail_mib, res_mib, max_fit);
                    err = msg;
                    return false;
                }
            }
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t fb0 = 0, tb = 0;
            cudaMemGetInfo(&fb0, &tb);

            for (int s = 0; s < opts.max_slots; ++s) {
                auto& sl = impl_->slots[(size_t)s];
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                    const auto& spec = impl_->blocks[(size_t)b].spec;
                    if (spec.mixer == MixerKind::GDP) {
                        auto& gs = sl.gdp_states[(size_t)spec.gdp_idx];
                        if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                        if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                        if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                        if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                        if (alloc_gdp_hist) {
                            const size_t hs_n = slot_gdp_hist_slots;
                            if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>(hs_n * (size_t)cfg_.gdp_q_dim() * 3u, err))) return false;
                            if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>(hs_n * (size_t)cfg_.gdp_k_dim() * 3u, err))) return false;
                            if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>(hs_n * (size_t)cfg_.gdp_v_dim() * 3u, err))) return false;
                            if (!(gs.ssm_hist    = g.dev_alloc<float>(hs_n * (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                        }
                    } else {
                        auto& dc = sl.dsa_caches[(size_t)spec.dsa_idx];
                        const NcKvType lkv = Impl::resolve_layer_kv_type(spec.dsa_idx, opts);
                        const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(spec.dsa_idx, opts);
                        if (!impl_->alloc_dsa_cache(g, gi, sl, dc, cfg_, opts, active_kv_res, lkv, lidx, err)) return false;
                    }
                }
                if (gi == n_gpus - 1) {
                    if (!(sl.d_saved_last_h = g.dev_alloc<__nv_bfloat16>(H, err))) return false;
                    if (impl_->mtp.loaded) {
                        const NcKvType lkv = Impl::resolve_layer_kv_type(cfg_.num_dsa_layers, opts);
                        const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(cfg_.num_dsa_layers, opts);
                        if (!impl_->alloc_dsa_cache(g, gi, sl, sl.mtp_cache, cfg_, opts, active_kv_res, lkv, lidx, err)) return false;
                    }
                }
            }

            size_t fb1 = 0;
            cudaMemGetInfo(&fb1, &tb);
            const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
            placement_.kv_state_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
        }

        uint64_t total_kv_reserved_b = 0;
        uint64_t total_kv_pinned_b = 0;
        for (const auto& sl : impl_->slots) {
            total_kv_reserved_b += impl_->slot_kv_reserved_bytes(sl);
            total_kv_pinned_b += impl_->slot_kv_pinned_bytes(sl);
        }
        placement_.kv_host_ram_gib = (double)total_kv_reserved_b / (1024.0 * 1024.0 * 1024.0);
        placement_.kv_host_pinned_gib = (double)total_kv_pinned_b / (1024.0 * 1024.0 * 1024.0);
        if (active_kv_res > 0 && !opts.quiet) {
            if (impl_->eff_kv_resident_lazy) {
                std::fprintf(stderr, "[nc] --kv-resident %d: VRAM pool %d rows/layer (%.1f MiB/slot total VRAM state), "
                                     "reserving %.2f GiB host VA / pinning %.2f GiB at load (lazy chunk=%d rows, %d DSA layers x %d slots x %d ctx, --kv %s)\n",
                             active_kv_res, active_kv_res, placement_.slot_kv_state_mib,
                             placement_.kv_host_ram_gib, placement_.kv_host_pinned_gib, impl_->eff_kv_resident_chunk,
                             total_dsa_layers_per_slot, opts.max_slots, opts.max_ctx, nc_kv_type_name(opts.kv_type));
            } else {
                std::fprintf(stderr, "[nc] --kv-resident %d: VRAM pool %d rows/layer (%.1f MiB/slot total VRAM state), "
                                     "pinning %.2f GiB host RAM (%d DSA layers x %d slots x %d ctx, --kv %s)\n",
                             active_kv_res, active_kv_res, placement_.slot_kv_state_mib,
                             placement_.kv_host_pinned_gib, total_dsa_layers_per_slot, opts.max_slots,
                             opts.max_ctx, nc_kv_type_name(opts.kv_type));
            }
        }
    }

    // Expert work space in bf16: the trellis types use d_moe_inter_q8 instead.
    bool need_moe_inter = impl_->mtp.loaded && !impl_->mtp.moe.is_tq2_t;
    for (const auto& bw : impl_->blocks) need_moe_inter |= bw.spec.ffn == FfnKind::MOE && !bw.moe.is_tq2_t;

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (need_moe_inter && !(g.d_moe_inter = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, (size_t)2 * (size_t)Tmax * g.max_float_io);  // BF16 matrix products write straight to the output
        }
        // A gate kept in exact BF16 is widened here too, so that prompts take the same matrix product as an F32 gate.
        auto widen_gate = [&](const NcLinearWeight& gate) {
            if (!gate.f32_exact_bf16) return;
            need = std::max(need, (size_t)2 * ((size_t)gate.N * (size_t)gate.K + (size_t)Tmax * (size_t)(gate.N + gate.K)));
        };
        for (const auto& bw : impl_->blocks)
            if (bw.gpu_slot == gi) widen_gate(bw.moe.gate);
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) widen_gate(impl_->mtp.moe.gate);
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        const char* cold_dec_env = std::getenv("STRATA_NC_COLD_GPU");
        const int cold_dec_mode = cold_dec_env ? std::atoi(cold_dec_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        bool enable_cold_dec = false;
        int cold_min_t = 9;
        if (impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            const bool prefill_eligible = (Tmax >= 32 && nc_tc_ok(g.sm_version));
            const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
            if (prefill_eligible && pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 9;
                std::fprintf(stderr, "[nc]   GPU %d cold-expert GPU prefill FORCED ON (STRATA_PCIE_COLD_PREFILL=%d, min_t=%d, CPU=%d thr)\n",
                             g.dev_id, pcie_cold_mode, cold_min_t, eff_cpu_thr);
            } else if (prefill_eligible && pcie_cold_mode == 0) {
                std::fprintf(stderr, "[nc]   GPU %d cold-expert GPU prefill FORCED OFF (STRATA_PCIE_COLD_PREFILL=0, CPU=%d thr)\n",
                             g.dev_id, eff_cpu_thr);
            }
#if defined(STRATA_USE_HIP)
            const bool dec_auto_eligible = false;
#else
            const bool dec_auto_eligible = (g.sm_version >= 75);
#endif
            if (cold_dec_mode > 0) {
                enable_cold_dec = true;
            } else if (cold_dec_mode == 0) {
                enable_cold_dec = false;
            }
            const bool want_prefill_probe = (prefill_eligible && pcie_cold_mode < 0 && opts.peer_device < 0);
            const bool want_dec_probe = (cold_dec_mode < 0 && dec_auto_eligible);
            if (want_prefill_probe || want_dec_probe) {
                // Stabilized pinned H2D PCIe bandwidth probe (#11477): warmup + best of 5 x 32 MiB copies so transient
                // scheduler/PCIe-power-state jitter does not flip cold-expert GPU prefill/decode ON/OFF between starts.
                constexpr size_t PROBE_B = 32ULL << 20;
                constexpr int PROBE_REPS = 5;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    // Warmup copy to wake PCIe link from L0s/L1 power saving
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    (void)cudaStreamSynchronize(g.copy_stream);
                    double best_gbps = 0.0;
                    for (int rep = 0; rep < PROBE_REPS; ++rep) {
#if defined(STRATA_USE_HIP)
                        const auto t0 = std::chrono::steady_clock::now();
                        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double ms_rep = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#else
                        cudaEventRecord(pe0, g.copy_stream);
                        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        cudaEventRecord(pe1, g.copy_stream);
                        cudaEventSynchronize(pe1);
                        float ms_f = 0.0f;
                        cudaEventElapsedTime(&ms_f, pe0, pe1);
                        const double ms_rep = (double)ms_f;
#endif
                        if (ms_rep > 1e-3) {
                            const double cur = (double)PROBE_B / (ms_rep * 1e6);
                            if (cur > best_gbps) best_gbps = cur;
                        }
                    }
                    const double gbps = best_gbps;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    if (want_prefill_probe && gbps > 0.0) {
                        if (gbps >= 36.0) {
                            enable_cold_stage = true;
                            cold_min_t = 9;
                        } else if (gbps >= 20.0 && Tmax >= 1024) {
                            enable_cold_stage = true;
                            cold_min_t = 9;
                        } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                            enable_cold_stage = true;
                            cold_min_t = 512;
                        }
                    }
                    if (want_dec_probe && gbps >= 10.0) {
                        enable_cold_dec = true;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (best of %dx32 MiB, CPU=%d thr) -> cold-expert GPU prefill %s, decode(T<=8) %s\n",
                                 g.dev_id, gbps, PROBE_REPS, eff_cpu_thr,
                                 enable_cold_stage ? "ON" : "OFF (CPU AVX2)",
                                 enable_cold_dec ? "ON" : "OFF (CPU)");
                    if (d_pr) cudaFree(d_pr);
                    if (h_pr) cudaFreeHost(h_pr);
                }
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((14ULL << 20) / impl_->max_eb_total), 4, GpuCtx::COLD_ROUND_SLOTS_MAX);
            const size_t round_bytes = (size_t)cslots * impl_->max_eb_total;
            const int rbufs = std::clamp((int)(GpuCtx::COLD_RING_BYTES / std::max<size_t>(round_bytes, 1u)),
                                         GpuCtx::COLD_STAGE_BUFS, GpuCtx::COLD_RING_MAX_BUFS);
            const int hbufs = (rbufs >= 3)
                ? std::clamp((int)(GpuCtx::COLD_RING_BYTES / std::max<size_t>(round_bytes, 1u)),
                             3, GpuCtx::COLD_HOST_BUFS)
                : GpuCtx::COLD_STAGE_BUFS;
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int hi = 0; hi < hbufs && ok_cold; ++hi) {
                if (cudaMallocHost(&g.h_cold_ring[hi], round_bytes) != cudaSuccess) {
                    ok_cold = false;
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_host_h2d[hi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_host_h2d[hi], g.copy_stream));
            }
            for (int ri = 0; ri < rbufs && ok_cold; ++ri) {
                if (!(g.d_cold_ring[ri] = g.dev_alloc<uint8_t>(round_bytes, err))) {
                    ok_cold = false;
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_copy[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_compute[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_ring_compute[ri], g.stream));
            }
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_launch_h2d[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_launch_h2d[bi], g.stream));
            }
            if (!ok_cold) {
                err.clear();
                (void)cudaGetLastError();
                g.release_cold_stage();
            } else {
                for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS; ++bi) {
                    g.h_cold_stage[bi]    = g.h_cold_ring[bi];
                    g.d_cold_stage[bi]    = g.d_cold_ring[bi];
                    g.ev_cold_copy[bi]    = g.ev_cold_ring_copy[bi];
                    g.ev_cold_compute[bi] = g.ev_cold_ring_compute[bi];
                }
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
                g.cold_dec_on = enable_cold_dec;
                g.cold_ring_bufs = rbufs;
                g.cold_host_bufs = hbufs;
            }
        }
        if (enable_cold_dec && !g.cold_dec_on) {  // also when the larger prefill staging did not fit
            const int cslots = std::clamp(cfg_.num_experts_per_tok, 4, 16);
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_ring[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    !(g.d_cold_ring[bi] = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err))) {
                    ok_cold = false;
                    err.clear();
                    (void)cudaGetLastError();
                    g.release_cold_stage();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_host_h2d[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_host_h2d[bi], g.copy_stream));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_ring_compute[bi], g.stream));
            }
            if (ok_cold) {
                for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS; ++bi) {
                    g.h_cold_stage[bi]    = g.h_cold_ring[bi];
                    g.d_cold_stage[bi]    = g.d_cold_ring[bi];
                    g.ev_cold_copy[bi]    = g.ev_cold_ring_copy[bi];
                    g.ev_cold_compute[bi] = g.ev_cold_ring_compute[bi];
                }
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = INT_MAX;
                g.cold_dec_on = true;
                g.cold_ring_bufs = GpuCtx::COLD_STAGE_BUFS;
                g.cold_host_bufs = GpuCtx::COLD_STAGE_BUFS;
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (need_moe_inter && !(p.d_moe_inter = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf || impl_->has_mtp_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
            if (impl_->hadamard.active && impl_->hadamard.explicit_signs) {
                for (const auto& kv : impl_->hadamard.signs_by_width) {
                    float* dp = p.dev_alloc<float>(kv.second.size(), err);
                    if (!dp) return false;
                    NC_CUDA_CHECK(cudaMemcpy(dp, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice));
                    p.d_had_signs[kv.first] = dp;
                }
                for (int b = 0; b < n_blocks; ++b) {
                    if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                        auto& mo = impl_->blocks[(size_t)b].moe;
                        if (mo.had_w1) mo.peer_had_w1_signs = p.had_signs_for(L);
                        if (mo.had_w2) mo.peer_had_w2_signs = p.had_signs_for(I);
                    }
                }
                if (impl_->mtp.loaded) {
                    auto& mo = impl_->mtp.moe;
                    if (mo.had_w1) mo.peer_had_w1_signs = p.had_signs_for(L);
                    if (mo.had_w2) mo.peer_had_w2_signs = p.had_signs_for(I);
                }
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    impl_->eprof_saved_at = std::chrono::steady_clock::now();
    impl_->eprof_saved_hits = 0;
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        if (gi == 0 && impl_->df2_est_bytes > 0) reserve_b += impl_->df2_est_bytes;
        if (gi == 1 && impl_->df2_pipe_g1_est_bytes > 0) reserve_b += impl_->df2_pipe_g1_est_bytes;
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        std::vector<int> layer_slots(gpu_moes.size(), slots_per_layer);
        if (placement_.eprof_loaded && !opts.elastic && !impl_->peer.active() &&
            !gpu_moes.empty() && slots_per_layer > 0 && slots_per_layer < cfg_.num_experts) {
            std::vector<size_t> non_mtp_pos;
            std::vector<size_t> non_mtp_eb;
            std::vector<const uint64_t*> non_mtp_counts;
            size_t sum_eb_non_mtp = 0;
            for (size_t idx = 0; idx < gpu_moes.size(); ++idx) {
                const int mi = gpu_moes[idx].second;
                if (mi >= 0 && mi < cfg_.num_moe_layers) {
                    non_mtp_pos.push_back(idx);
                    const size_t eb = gpu_moes[idx].first->eb.total();
                    non_mtp_eb.push_back(eb);
                    sum_eb_non_mtp += eb;
                    non_mtp_counts.push_back(impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts);
                }
            }
            if (non_mtp_pos.size() >= 2) {
                const size_t budget_non_mtp = (size_t)slots_per_layer * sum_eb_non_mtp;
                const std::vector<int> planned = nc_plan_moe_layer_slots(
                    cfg_.num_experts, non_mtp_eb, non_mtp_counts, budget_non_mtp, 128);
                if (planned.size() == non_mtp_pos.size()) {
                    for (size_t k = 0; k < non_mtp_pos.size(); ++k) {
                        layer_slots[non_mtp_pos[k]] = planned[k];
                    }
                }
            }
        }
        int gpu_min_slots = INT_MAX, gpu_max_slots = 0, gpu_sum_slots = 0;
        for (size_t idx = 0; idx < gpu_moes.size(); ++idx) {
            MoeLayerWeights* mp = gpu_moes[idx].first;
            const int mi = gpu_moes[idx].second;
            const int lslots = layer_slots[idx];
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, lslots, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, lslots, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            if (mi >= 0 && mi < cfg_.num_moe_layers) {
                placement_.vram_slots_per_layer[(size_t)mi] = mp->vram_slots;
            }
            gpu_min_slots = std::min(gpu_min_slots, mp->vram_slots);
            gpu_max_slots = std::max(gpu_max_slots, mp->vram_slots);
            gpu_sum_slots += mp->vram_slots;
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        if (!gpu_moes.empty()) {
            placement_.vram_slots_per_moe[(size_t)gi] = gpu_sum_slots / (int)gpu_moes.size();
            placement_.vram_slots_min_per_moe[(size_t)gi] = gpu_min_slots;
            placement_.vram_slots_max_per_moe[(size_t)gi] = gpu_max_slots;
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Pre-compute duo-mode eligibility and VRAM budget so opportunistic KV prefill scratch and
    // BF16 dense prefill cache leave enough headroom for duo partner copies + 1 GiB spare per card.
    const char* duo_env = std::getenv("STRATA_NC_DUO");
    const bool duo_force_off = (duo_env && duo_env[0] == '0' && duo_env[1] == '\0');
    const bool duo_force_on  = (duo_env && duo_env[0] == '1' && duo_env[1] == '\0');
    const bool duo_want  = !duo_force_off && (duo_force_on || (
        n_gpus == 2 &&
        impl_->gpus[0].sm_version >= 75 && impl_->gpus[0].sm_version <= 79 &&
        impl_->gpus[1].sm_version >= 75 && impl_->gpus[1].sm_version <= 79));
    const char* duo_skip_reason = nullptr;
    if (!duo_want) {
        duo_skip_reason = duo_force_off ? "STRATA_NC_DUO=0" : "not sm_75..79";
    } else if (n_gpus != 2) {
        duo_skip_reason = "requires 2 GPU stages";
    } else if (opts_.elastic) {
        duo_skip_reason = "--elastic is on";
    } else if (impl_->peer.active()) {
        duo_skip_reason = "--peer-device is on";
    } else if (placement_.total_vram_experts < placement_.total_moe_experts || placement_.total_peer_experts > 0) {
        duo_skip_reason = "not all MoE experts are in VRAM";
    }
    const bool duo_mtp_hist = impl_->is_gguf
        ? ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0)
        : (opts.load_mtp || opts.lookup_min_match > 0);
    const bool duo_alloc_gdp_hist = duo_mtp_hist || impl_->df2_want;
    const size_t duo_hist_slots = (size_t)impl_->gdp_hist_rows();
    const int duo_V0 = cfg_.vocab_size / 2;
    const int duo_gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
    size_t duo_need_b[2] = {0, 0};
    size_t duo_reserve_b[2] = {0, 0};
    if (!duo_skip_reason) {
        const size_t gdp_base_b = ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3u * 2u +
                                  (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        const size_t gdp_layer_b = gdp_base_b * (duo_alloc_gdp_hist ? (1u + duo_hist_slots) : 1u);
        auto est_gdp_w = [&](const GdpWeights& gw) -> size_t {
            size_t b = 0;
            if (gw.fused_in_mode == 6) {
                b += Impl::nc_linear_bytes(gw.w_fused_in);
            } else if (gw.fused_in_mode == 5) {
                b += Impl::nc_linear_bytes(gw.w_fused_in) + Impl::nc_linear_bytes(gw.wv);
            } else {
                b += Impl::nc_linear_bytes(gw.wq) + Impl::nc_linear_bytes(gw.wk) +
                     Impl::nc_linear_bytes(gw.wv) + Impl::nc_linear_bytes(gw.wo_gate) +
                     Impl::nc_linear_bytes(gw.w_decay) + Impl::nc_linear_bytes(gw.w_beta);
            }
            b += Impl::nc_linear_bytes(gw.wo);
            b += ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * (size_t)cfg_.gdp_conv_kernel * 2u;
            b += (size_t)cfg_.gdp_n_v_heads * 2u * sizeof(float) + (size_t)cfg_.gdp_o_dim() * 2u;
            return b;
        };
        for (const auto& bw : impl_->blocks) {
            const int h = 1 - bw.gpu_slot;
            size_t nb = (size_t)H * 2u + (size_t)R * 3u * sizeof(float);
            if (bw.spec.ffn != FfnKind::NONE) nb += (size_t)H * 2u + (size_t)R * 3u * sizeof(float);
            if (bw.spec.mixer == MixerKind::GDP) {
                nb += est_gdp_w(bw.gdp) + gdp_layer_b;
                if (impl_->df2_want && bw.spec.ffn != FfnKind::MOE) duo_need_b[bw.gpu_slot] += duo_hist_slots * gdp_base_b;
            }
            if (bw.spec.ffn == FfnKind::MOE) {
                nb += Impl::nc_linear_bytes(bw.moe.shared_w1) + Impl::nc_linear_bytes(bw.moe.shared_w2);
            } else if (bw.spec.ffn == FfnKind::DENSE) {
                nb += Impl::nc_linear_bytes(bw.dense.w1) + Impl::nc_linear_bytes(bw.dense.w2);
            }
            duo_need_b[h] += nb;
        }
        const NcLinearWeight out_h0_meta = Impl::nc_linear_row_slice(impl_->gpus[1].output_w, 0, duo_V0);
        duo_need_b[0] += Impl::nc_linear_bytes(out_h0_meta) +
                         (size_t)duo_V0 * sizeof(float) * (1u + 2u * (size_t)Impl::HeadShare::kMaxRows) +
                         (size_t)Impl::DuoState::kMaxT * (size_t)H * 2u + (2ULL << 20);
        const size_t tmp_elems = (size_t)Impl::DuoState::kMaxT * (size_t)std::max({H, (duo_gdp_fused_dim + 1) / 2, (cfg_.hidden_dim + 1) / 2});
        duo_need_b[0] += tmp_elems * 2u;
        duo_need_b[1] += tmp_elems * 2u;
        if (impl_->df2_want) {
            duo_need_b[0] += (size_t)(Impl::DuoState::kMaxT - 1) * (size_t)duo_V0 * sizeof(float) + impl_->df2_est_bytes;
            if (impl_->df2_pipe_max_drafts > 0 && impl_->df2_n_taps > impl_->df2_taps_g0) {
                duo_need_b[1] += 2u * (size_t)impl_->df2_pipe_max_rows *
                                 (size_t)(impl_->df2_n_taps - impl_->df2_taps_g0) * (size_t)H * sizeof(float);
            }
        }
        size_t pipe_extra_g1_b = 0;
        if (opts_.pipeline && n_gpus == 2 && !opts_.elastic && !impl_->mtp.loaded &&
            opts_.lookup_min_match <= 0 && !impl_->peer.active() &&
            opts_.dump_taps_dir.empty() && !impl_->seg_graphs_on) {
            const int pmr = (impl_->df2_pipe_max_rows > 0)
                ? impl_->df2_pipe_max_rows
                : std::max(1, std::min(opts_.max_chunk, (opts_.max_slots + 1) / 2));
            const char* piece_env = std::getenv("STRATA_NC_PIPE_PIECE");
            const int piece_want = piece_env ? std::atoi(piece_env) : 0;
            const int ppf = std::max(1, std::min(piece_want > 0 ? piece_want : 2048, opts_.max_chunk));
            const int srows = std::max(pmr, ppf);
            const size_t extra_stream_b = (2 * srows <= opts_.max_chunk) ? 0u : ((size_t)srows * (size_t)R * (size_t)H * sizeof(float));
            const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
            pipe_extra_g1_b =
                extra_stream_b +
                ((pmr > impl_->gpus[1].logits_cap) ? 2u : 1u) * (size_t)pmr * (size_t)cfg_.vocab_size * sizeof(float) +
                2u * (size_t)pmr * (sizeof(int32_t) + sizeof(float)) +
                2u * (size_t)pmr * (
                    (size_t)Impl::PipeState::kPipeArgmaxPad * sizeof(float) +
                    sizeof(int32_t) +
                    (size_t)Impl::PipeState::kPipeMaxCand * sizeof(float) +
                    cand_id_stride * sizeof(int32_t));
        }
        const size_t base_spare = std::max<size_t>(1ULL << 30, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        if (impl_->gpus[0].dev_id == impl_->gpus[1].dev_id) {
            duo_reserve_b[0] = duo_need_b[0] + duo_need_b[1] + pipe_extra_g1_b + base_spare;
            duo_reserve_b[1] = duo_reserve_b[0];
        } else {
            duo_reserve_b[0] = duo_need_b[0] + base_spare;
            duo_reserve_b[1] = duo_need_b[1] + pipe_extra_g1_b + base_spare;
        }
    }

    // Reserve one shared prefill K/V scratch per GPU from VRAM left after mandatory buffers and MoE experts.
    // Scales down to fit available headroom (down to floor min(max_ctx, max(Tmax, dsa_topk))); falls back to host_direct above that.
    if (impl_->eff_kv_resident > 0) {
        const size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        const int min_rows = std::min(opts.max_ctx, std::max(Tmax, cfg_.dsa_topk));
        size_t total_prefill_scratch_b = 0;
        int min_alloc_rows = 0;
        bool saw_dsa_gpu = false;
        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            size_t max_k_b = 0, max_v_b = 0, max_m_b = 0;
            auto note_dsa = [&](int dsa_layer_idx) {
                const NcKvType lkv = Impl::resolve_layer_kv_type(dsa_layer_idx, opts);
                max_k_b = std::max(max_k_b, nc_kv_k_row_bytes(cfg_.head_dim, lkv));
                max_v_b = std::max(max_v_b, nc_kv_v_row_bytes(cfg_.head_dim, lkv));
                if (nc_kv_is_kvarn(lkv)) {
                    const size_t slices = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
                    max_m_b = std::max(max_m_b, slices * 4u * sizeof(uint16_t));
                }
            };
            for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                const auto& spec = impl_->blocks[(size_t)b].spec;
                if (spec.mixer == MixerKind::DSA_MQA) note_dsa(spec.dsa_idx);
            }
            if (gi == n_gpus - 1 && impl_->mtp.loaded) note_dsa(cfg_.num_dsa_layers);
            const size_t row_b = max_k_b + max_v_b + max_m_b;
            if (max_k_b == 0 || max_v_b == 0 || row_b == 0) continue;

            const size_t desc_bytes = (max_m_b > 0) ? sizeof(strata::kernels::KvarnAttnPool) : 0u;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t fb0 = 0, tb = 0;
            cudaMemGetInfo(&fb0, &tb);
            const size_t df2_res_b = (gi == 0 && n_gpus == 1) ? impl_->df2_est_bytes : (size_t)0;
            const size_t eff_reserve_b = std::max(reserve_b + df2_res_b, (gi < 2) ? duo_reserve_b[gi] : (size_t)0);
            const size_t avail_b = (fb0 > eff_reserve_b + desc_bytes) ? (fb0 - eff_reserve_b - desc_bytes) : 0u;
            const int fit_rows = (int)std::min<size_t>((size_t)opts.max_ctx, avail_b / row_b);
            const int shared_rows = g.kv_scratch_max_rows;
            int alloc_rows = shared_rows;
            if (fit_rows >= min_rows && fit_rows > alloc_rows) {
                const size_t k_bytes = (size_t)fit_rows * max_k_b;
                const size_t v_bytes = (size_t)fit_rows * max_v_b;
                const size_t m_bytes = (size_t)fit_rows * max_m_b;
                const size_t scratch_b = k_bytes + v_bytes + m_bytes + desc_bytes;
                void *pk = nullptr, *pv = nullptr, *pm = nullptr, *pd = nullptr;
                if (cudaMalloc(&pk, k_bytes) == cudaSuccess &&
                    cudaMalloc(&pv, v_bytes) == cudaSuccess &&
                    (m_bytes == 0 || cudaMalloc(&pm, m_bytes) == cudaSuccess) &&
                    (desc_bytes == 0 || cudaMalloc(&pd, desc_bytes) == cudaSuccess)) {
                    g.allocs.push_back(pk);
                    g.allocs.push_back(pv);
                    if (pm) g.allocs.push_back(pm);
                    if (pd) g.allocs.push_back(pd);
                    g.d_kv_scratch_k            = static_cast<uint8_t*>(pk);
                    g.d_kv_scratch_v            = static_cast<uint8_t*>(pv);
                    g.d_kv_scratch_tok_meta     = static_cast<uint16_t*>(pm);
                    g.d_kv_scratch_kvarn_desc   = static_cast<strata::kernels::KvarnAttnPool*>(pd);
                    g.kv_scratch_max_rows       = fit_rows;
                    g.kv_scratch_k_row_bytes    = max_k_b;
                    g.kv_scratch_v_row_bytes    = max_v_b;
                    g.kv_scratch_meta_row_bytes = max_m_b;
                    size_t fb1 = 0;
                    cudaMemGetInfo(&fb1, &tb);
                    const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : scratch_b;
                    placement_.kv_state_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
                    total_prefill_scratch_b += scratch_b;
                    alloc_rows = fit_rows;
                } else {
                    if (pd) cudaFree(pd);
                    if (pm) cudaFree(pm);
                    if (pv) cudaFree(pv);
                    if (pk) cudaFree(pk);
                    (void)cudaGetLastError();
                }
            }
            if (alloc_rows == shared_rows && alloc_rows > 0) total_prefill_scratch_b += (size_t)alloc_rows * row_b + desc_bytes;  // in the mixers' work space
            min_alloc_rows = saw_dsa_gpu ? std::min(min_alloc_rows, alloc_rows) : alloc_rows;
            saw_dsa_gpu = true;
            if (!opts.quiet) {
                if (alloc_rows < opts.max_ctx) {
                    std::fprintf(stderr, "[nc] GPU %d: partial prefill K/V scratch %d/%d rows (%.1f MiB); chunks above %d rows fall back to host_direct\n",
                                 g.dev_id, alloc_rows, opts.max_ctx,
                                 (double)((size_t)alloc_rows * row_b + desc_bytes) / (1024.0 * 1024.0), alloc_rows);
                }
            }
        }
        placement_.kv_prefill_scratch_mib = (double)total_prefill_scratch_b / (1024.0 * 1024.0);
        placement_.kv_prefill_scratch_rows = min_alloc_rows;
    }

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t df2_res_b = (gi == 0 && n_gpus == 1) ? impl_->df2_est_bytes : (size_t)0;
        const size_t keep_b = std::max<size_t>({(256ULL << 20) + df2_res_b, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0) + df2_res_b, (gi < 2) ? duo_reserve_b[gi] : (size_t)0});
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    impl_->copy_crew = std::make_unique<NcCopyCrew>(std::min(4, impl_->cpu_pool->num_threads() - 1));
    for (auto& g : impl_->gpus) {
        if (g.cold_ring_bufs >= 3) g.start_cold_streamer(impl_->copy_crew.get(), &impl_->copy_crew_mu);
    }
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        for (int s = 0; s < opts.max_slots; ++s) {
            auto& sl = impl_->slots[(size_t)s];
            sl.suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
                min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
            sl.suffix_drafter->configure_from_env();
            sl.suffix_synced_len = 0;
        }
    }
    if (!opts.mmproj_path.empty()) {
        int mm_dev = opts.gpu_ids[0];
        if (opts.gpu_ids.size() > 1) {
            size_t best_free = 0;
            for (int dev : opts.gpu_ids) {
                size_t free_b = 0, total_b = 0;
                if (cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    if (free_b >= best_free) {
                        best_free = free_b;
                        mm_dev = dev;
                    }
                }
            }
            (void)cudaSetDevice(opts.gpu_ids[0]);
            (void)cudaGetLastError();
        }
        if (!impl_->mmproj.load(opts.mmproj_path, mm_dev, err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
#if !defined(STRATA_USE_HIP)
    for (int gi = 0; gi < n_gpus; ++gi) {
        bool has_tq_moe = (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi && impl_->mtp.moe.is_tq2_t);
        if (!has_tq_moe) {
            for (const auto& bw : impl_->blocks) {
                if (bw.gpu_slot == gi && bw.spec.ffn == FfnKind::MOE && bw.moe.is_tq2_t) {
                    has_tq_moe = true;
                    break;
                }
            }
        }
        if (has_tq_moe) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
            nc_tq_warm_tex(impl_->gpus[(size_t)gi].stream);
        }
    }
#endif
    for (int s = 0; s < opts.max_slots; ++s) reset_slot(s);
    impl_->drafter_configured = impl_->mtp.loaded || (opts_.lookup_min_match > 0);

    if (opts_.pipeline) {
        const char* fb_reason = nullptr;
        if (n_gpus != 2) fb_reason = "requires 2 GPU stages";
        else if (opts_.elastic) fb_reason = "--elastic is on";
        else if (impl_->mtp.loaded) fb_reason = "MTP drafting is on";
        else if (opts_.lookup_min_match > 0) fb_reason = "n-gram lookup drafting is on";
        else if (impl_->peer.active()) fb_reason = "--peer-device is on";
        else if (placement_.total_vram_experts < placement_.total_moe_experts || placement_.total_peer_experts > 0)
            fb_reason = "not all MoE experts are in VRAM";
        else if (!opts_.dump_taps_dir.empty()) fb_reason = "--dump-taps is on";
        else if (impl_->seg_graphs_on) fb_reason = "--cuda-graph is on";

        if (fb_reason) {
            impl_->pipe.eligible = false;
            impl_->pipe.fallback_logged = true;
            if (!opts_.quiet) {
                std::fprintf(stderr, "[nc] --pipeline 1: falling back to sequential path (%s)\n", fb_reason);
                std::fflush(stderr);
            }
        } else {
            auto& g0 = impl_->gpus[0];
            auto& g1 = impl_->gpus[1];
            auto& ps = impl_->pipe;
            ps.max_rows = (impl_->df2_pipe_max_rows > 0)
                ? impl_->df2_pipe_max_rows
                : std::max(1, std::min(opts_.max_chunk, (opts_.max_slots + 1) / 2));
            const char* piece_env = std::getenv("STRATA_NC_PIPE_PIECE");
            const int piece_want = piece_env ? std::atoi(piece_env) : 0;
            ps.pf_piece_rows = std::max(1, std::min(piece_want > 0 ? piece_want : 2048, opts_.max_chunk));
            const int stream_rows = std::max(ps.max_rows, ps.pf_piece_rows);
            const size_t stream_elems = (size_t)stream_rows * (size_t)R * (size_t)H;
            const size_t logits_elems = (size_t)ps.max_rows * (size_t)cfg_.vocab_size;

            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            for (int b = 0; b < 2; ++b) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_s0_done[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s0_t0[b]));
                NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s0_t1[b]));
            }

            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            size_t extra_stream_bytes = 0;
            // g1.d_streams is already [opts_.max_chunk * R * H] and unused while pipeline runs.
            ps.d_streams[0] = g1.d_streams;
            if (2 * stream_rows <= opts_.max_chunk) {
                ps.d_streams[1] = g1.d_streams + stream_elems;
            } else {
                if (!(ps.d_streams[1] = g1.dev_alloc<float>(stream_elems, err))) return false;
                extra_stream_bytes = stream_elems * sizeof(float);
            }
            const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
            for (int b = 0; b < 2; ++b) {
                if (!(ps.d_argmax_id[b]  = g1.dev_alloc<int32_t>((size_t)ps.max_rows, err))) return false;
                if (!(ps.d_argmax_val[b] = g1.dev_alloc<float>((size_t)ps.max_rows, err))) return false;
                if (!(ps.d_cand_max[b]   = g1.dev_alloc<float>((size_t)ps.max_rows * Impl::PipeState::kPipeArgmaxPad, err))) return false;
                if (!(ps.d_cand_cnt[b]   = g1.dev_alloc<int32_t>((size_t)ps.max_rows, err))) return false;
                if (!(ps.d_cand_val[b]   = g1.dev_alloc<float>((size_t)ps.max_rows * Impl::PipeState::kPipeMaxCand, err))) return false;
                if (!(ps.d_cand_id[b]    = g1.dev_alloc<int32_t>((size_t)ps.max_rows * cand_id_stride, err))) return false;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_bridge_h2d[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_s1_taps[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_s1_logits[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_d2h_done[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s1_t0[b]));
                NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s1_t1[b]));
            }
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&ps.fallback_copy_stream, cudaStreamNonBlocking));
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&ps.bridge_h2d_stream, cudaStreamNonBlocking));
            if (ps.max_rows <= g1.logits_cap) {
                ps.d_logits[0] = g1.d_logits;
                ps.d_logits0_owned = false;
            } else {
                if (!(ps.d_logits[0] = g1.dev_alloc<float>(logits_elems, err))) return false;
                ps.d_logits0_owned = true;
            }
            if (!(ps.d_logits[1] = g1.dev_alloc<float>(logits_elems, err))) return false;

            for (int b = 0; b < 2; ++b) {
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_logits[b], logits_elems * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_argmax_id[b], (size_t)ps.max_rows * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_cnt[b], (size_t)ps.max_rows * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_val[b], (size_t)ps.max_rows * Impl::PipeState::kPipeMaxCand * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_id[b], (size_t)ps.max_rows * cand_id_stride * sizeof(int32_t)));
            }
            if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
                ps.h_bridge[0] = impl_->h_streams_bridge;
                ps.h_bridge_owned[0] = false;
                if (2 * stream_rows <= opts_.max_chunk) {
                    ps.h_bridge[1] = impl_->h_streams_bridge + stream_elems;
                    ps.h_bridge_owned[1] = false;
                } else {
                    NC_CUDA_CHECK(cudaMallocHost(&ps.h_bridge[1], stream_elems * sizeof(float)));
                    ps.h_bridge_owned[1] = true;
                }
            }

            ps.extra_vram_g1_bytes =
                extra_stream_bytes +
                logits_elems * sizeof(float) +
                2u * (size_t)ps.max_rows * (sizeof(int32_t) + sizeof(float)) +
                2u * (size_t)ps.max_rows * (
                    (size_t)Impl::PipeState::kPipeArgmaxPad * sizeof(float) +
                    sizeof(int32_t) +
                    (size_t)Impl::PipeState::kPipeMaxCand * sizeof(float) +
                    cand_id_stride * sizeof(int32_t));
            ps.slot_half_stepped.assign((size_t)opts_.max_slots, 0);
            ps.w0.start();
            ps.w1.start();
            ps.eligible = true;

            if (!opts_.quiet) {
                std::fprintf(stderr,
                             "[nc] --pipeline 1: 2-stage pipeline enabled (stage0=GPU%d blocks %d..%d, stage1=GPU%d blocks %d..%d+head, max_group=%d, pf_piece=%d, extra_vram=0.00 MiB GPU0 / %.2f MiB GPU1)\n",
                             g0.dev_id, placement_.block_start[0], placement_.block_end[0] - 1,
                             g1.dev_id, placement_.block_start[1], placement_.block_end[1] - 1,
                             ps.max_rows, ps.pf_piece_rows, (double)ps.extra_vram_g1_bytes / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
        }
    }

    // ---- Two-card single-chat duo mode (auto on sm_75..79 or STRATA_NC_DUO=0|1) ----
    if (!init_duo_mode(err)) return false;

#if !defined(STRATA_USE_HIP)
    if (impl_->df2_want) {
        const bool df2_single_ok = (n_gpus == 1);
        if (impl_->mtp.loaded) {
            std::fprintf(stderr, "[nc] dflash2 disabled (MTP head is loaded); using plain writing\n");
        } else if (!df2_single_ok && !impl_->duo.eligible) {
            std::fprintf(stderr, "[nc] dflash2 disabled (two-card duo mode not active); using plain writing\n");
        } else {
            const GgufTensorInfo* oti = impl_->gguf.find("output.weight");
            auto& g_head = impl_->gpus.back();
            const size_t total_out_b = Impl::nc_linear_bytes(g_head.output_w);
            const size_t row_b = total_out_b / (size_t)cfg_.vocab_size;
            std::vector<uint8_t> full_out(total_out_b);
            std::vector<uint8_t> head_rows(draft_vocab_ids.size() * row_b);
            NC_CUDA_CHECK(cudaSetDevice(g_head.dev_id));
            NC_CUDA_CHECK(cudaMemcpy(full_out.data(), g_head.output_w.raw, total_out_b, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < draft_vocab_ids.size(); ++i) {
                const size_t tid = (size_t)draft_vocab_ids[i];
                std::memcpy(head_rows.data() + i * row_b, full_out.data() + tid * row_b, row_b);
            }
            full_out.clear();
            full_out.shrink_to_fit();

            auto embed_fn = [this](int tok, float* out) {
                const int dim = cfg_.dim;
                const int V = cfg_.vocab_size;
                const int tid = (tok >= 0 && tok < V) ? tok : 0;
                const uint8_t* src = impl_->tok_emb_raw.get() + (size_t)tid * impl_->tok_emb_row_bytes;
                if (impl_->tok_emb_qtype == NcQuantType::BF16) {
                    const uint16_t* b = reinterpret_cast<const uint16_t*>(src);
                    for (int i = 0; i < dim; ++i) {
                        uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                        std::memcpy(&out[i], &u, sizeof(float));
                    }
                } else {
                    nc_dq::dequant_row_f32(impl_->tok_emb_qtype, src, out, dim);
                }
            };

            std::string df2_err;
            const int df2_n_slots = (df2_single_ok || (impl_->pipe.eligible && impl_->df2_pipe_max_drafts > 0)) ? opts.max_slots : 1;
            const int df2_max_d = df2_single_ok ? 0 : (impl_->df2_pipe_max_drafts > 0) ? impl_->df2_pipe_max_drafts : NcDflash2::kPipeDrafts;
            auto& g0 = impl_->gpus[0];
            auto df2_inst = std::make_unique<NcDflash2>();
            if (!df2_inst->load(opts.draft_model_path, g0.dev_id, draft_vocab_ids,
                                head_rows.data(), row_b, (int)oti->gguf_type, embed_fn, df2_err,
                                df2_n_slots, df2_max_d)) {
                std::fprintf(stderr, "[nc] dflash2 disabled (%s); using plain writing\n", df2_err.c_str());
            } else {
                impl_->df2 = std::move(df2_inst);
                impl_->df2_loaded = true;
                impl_->df2_tap_blocks = impl_->df2->tap_blocks();
                impl_->df2_n_taps = impl_->df2->n_taps();
                impl_->df2_next_pos.assign(impl_->slots.size(), -1);
                impl_->df2_n_pend.assign(impl_->slots.size(), 0);
                impl_->df2_taps_g0 = 0;
                for (int blk : impl_->df2_tap_blocks) {
                    if (blk < placement_.block_end[0]) impl_->df2_taps_g0++;
                }
                if (df2_single_ok) {
                    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                    const size_t tap_elems = (size_t)Impl::DuoState::kMaxT * (size_t)impl_->df2_n_taps * (size_t)H;
                    impl_->d_df2_single_taps = g0.dev_alloc<float>(tap_elems, df2_err);
                    cudaError_t ev_rc = impl_->d_df2_single_taps
                        ? cudaEventCreateWithFlags(&impl_->df2_tap_ev, cudaEventDisableTiming)
                        : cudaErrorMemoryAllocation;
                    if (!impl_->d_df2_single_taps || ev_rc != cudaSuccess) {
                        if (impl_->df2_tap_ev) {
                            cudaEventDestroy(impl_->df2_tap_ev);
                            impl_->df2_tap_ev = nullptr;
                        }
                        impl_->d_df2_single_taps = nullptr;
                        impl_->df2.reset();
                        impl_->df2_loaded = false;
                        std::fprintf(stderr, "[nc] dflash2 disabled (%s); using plain writing\n",
                                     df2_err.empty() ? cudaGetErrorString(ev_rc) : df2_err.c_str());
                    } else {
                        impl_->init_df2_slot_pace();
                    }
                }
                if (impl_->pipe.eligible && impl_->df2_pipe_max_drafts > 0 && df2_n_slots >= opts.max_slots) {
                    auto& g1 = impl_->gpus[1];
                    auto& ps = impl_->pipe;
                    bool taps_ok = true;
                    const int n_t1 = std::max(0, impl_->df2_n_taps - impl_->df2_taps_g0);
                    const size_t all_elems = (size_t)ps.max_rows * (size_t)impl_->df2_n_taps * (size_t)H;
                    const size_t t1_elems = (size_t)ps.max_rows * (size_t)n_t1 * (size_t)H;
                    for (int b = 0; b < 2 && taps_ok; ++b) {
                        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                        if (!(ps.d_taps_g0[b] = g0.dev_alloc<float>(all_elems, df2_err))) taps_ok = false;
                        if (taps_ok && t1_elems > 0) {
                            if (!(ps.d_taps_g1_on_g0[b] = g0.dev_alloc<float>(t1_elems, df2_err))) taps_ok = false;
                            if (taps_ok && !impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
                                if (cudaMallocHost(&ps.h_taps_bridge[b], t1_elems * sizeof(float)) != cudaSuccess) taps_ok = false;
                            }
                            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
                            if (taps_ok && !(ps.d_taps_g1[b] = g1.dev_alloc<float>(t1_elems, df2_err))) taps_ok = false;
                        }
                    }
                    ps.df2_pipe_ready = taps_ok;
                    if (!taps_ok) {
                        impl_->df2_pipe_max_drafts = 0;
                        std::fprintf(stderr, "[nc] dflash2 pipeline taps alloc failed; falling back to plain pipeline\n");
                    }
                }
                impl_->h_spec_logits.resize((size_t)cfg_.vocab_size);
                impl_->df2_merged_cands.reserve((size_t)Impl::DuoState::kMaxCand * 2u);
                impl_->df2_val0.reserve(Impl::DuoState::kMaxCand);
                impl_->df2_val1.reserve(Impl::DuoState::kMaxCand);
                impl_->df2_id0.reserve(Impl::DuoState::kMaxCand);
                impl_->df2_id1.reserve(Impl::DuoState::kMaxCand);
                if (!opts.quiet) {
                    std::fprintf(stderr,
                                 "[nc] dflash2 loaded on GPU%d: vocab=%zu, taps=%d, drafter=%.1f MiB, duo_gdp_hist=%.1f MiB\n",
                                 g0.dev_id, draft_vocab_ids.size(), impl_->df2_n_taps,
                                 (double)impl_->df2->vram_bytes() / (1024.0 * 1024.0),
                                 (double)impl_->duo.gdp_hist_bytes / (1024.0 * 1024.0));
                    std::fflush(stderr);
                }
            }
        }
    }
#endif

    if (!init_duo_expert_copies(err)) return false;
    // All experts are on the cards and the usage file has done its work: counting on would only cost time in every step.
    if (placement_.eprof_loaded && !opts.elastic && !impl_->peer.active() &&
        placement_.total_vram_experts >= placement_.total_moe_experts) impl_->eprof_path.clear();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        const char* kv_label = opts.kv_type_layers.empty() ? nc_kv_type_name(opts.kv_type) : "mixed";
        const char* idx_label = opts.idx_kv_type_layers.empty() ? nc_idx_kv_type_name(opts.idx_kv_type) : "mixed";
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d TQ_exp=%d SK=%d had=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | kv-idx=%s (%.1f MiB/slot, %.2f GiB) | chunk=%d | slots=%d (%.1f MiB/slot)\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->tq_expert_count, impl_->sk_expert_count,
                     (int)impl_->hadamard.active,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, kv_label, idx_label,
                     placement_.slot_idx_cache_mib, placement_.total_idx_cache_gib, opts_.max_chunk,
                     opts_.max_slots, placement_.slot_kv_state_mib);
        if (impl_->mtp.loaded) {
            const std::string vocab_lbl = impl_->gpus.back().h_draft_vocab.empty()
                ? "full"
                : std::to_string(impl_->gpus.back().h_draft_vocab.size());
            if (opts_.mtp_draft_sampling_enabled()) {
                const NcSamplingParams dsp = opts_.mtp_draft_sampling_params();
                std::fprintf(stderr, "[nc]   MTP draft: depth=%d adaptive=%d p_min=%.3f n_min=%d sample=on (temp=%.3f top_k=%d top_p=%.3f min_p=%.4f) vocab=%s\n",
                             opts_.mtp_depth, (int)opts_.mtp_adaptive, opts_.mtp_draft_p_min, opts_.mtp_draft_n_min,
                             dsp.temp, dsp.top_k, dsp.top_p, dsp.min_p, vocab_lbl.c_str());
            } else {
                std::fprintf(stderr, "[nc]   MTP draft: depth=%d adaptive=%d p_min=%.3f n_min=%d sample=off (argmax) vocab=%s\n",
                             opts_.mtp_depth, (int)opts_.mtp_adaptive, opts_.mtp_draft_p_min, opts_.mtp_draft_n_min,
                             vocab_lbl.c_str());
            }
        }
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            if (placement_.vram_slots_min_per_moe[(size_t)gi] != placement_.vram_slots_max_per_moe[(size_t)gi]) {
                std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d..%d, avg %d/%d slots/MoE = %.1f%%)\n",
                             opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                             placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                             placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                             placement_.expert_vram_gib[(size_t)gi],
                             placement_.vram_slots_min_per_moe[(size_t)gi], placement_.vram_slots_max_per_moe[(size_t)gi],
                             placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                             100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
            } else {
                std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                             opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                             placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                             placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                             placement_.expert_vram_gib[(size_t)gi],
                             placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                             100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
            }
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        const double exp_pct = (total_moe_exp > 0) ? (100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp) : 0.0;
        if (placement_.kv_resident_rows > 0) {
            if (placement_.kv_resident_lazy) {
                std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM: experts=%.2f GiB, kv-resident=%.2f GiB reserved / %.2f GiB pinned (%d rows/layer, lazy chunk=%d, prefill-scratch=%.1f MiB [%d/%d rows])\n",
                             total_vram_exp + total_peer_exp, total_moe_exp, exp_pct,
                             total_peer_exp, placement_.expert_ram_gib, placement_.kv_host_ram_gib,
                             placement_.kv_host_pinned_gib, placement_.kv_resident_rows,
                             placement_.kv_resident_chunk, placement_.kv_prefill_scratch_mib,
                             placement_.kv_prefill_scratch_rows, opts.max_ctx);
            } else {
                std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM: experts=%.2f GiB, kv-resident=%.2f GiB pinned (%d rows/layer, prefill-scratch=%.1f MiB [%d/%d rows])\n",
                             total_vram_exp + total_peer_exp, total_moe_exp, exp_pct,
                             total_peer_exp, placement_.expert_ram_gib, placement_.kv_host_pinned_gib,
                             placement_.kv_resident_rows, placement_.kv_prefill_scratch_mib,
                             placement_.kv_prefill_scratch_rows, opts.max_ctx);
            }
        } else {
            std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                         total_vram_exp + total_peer_exp, total_moe_exp, exp_pct,
                         total_peer_exp, placement_.expert_ram_gib);
        }
    }
    impl_->init_ckpt_ring(cfg_);
    return true;
}

int NcEngine::slot_pos(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slots[(size_t)slot].cur_pos;
}

const std::vector<int>& NcEngine::slot_tokens(int slot) const {
    static const std::vector<int> kEmpty;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return kEmpty;
    return impl_->slots[(size_t)slot].active_tokens;
}

std::vector<std::vector<int>> NcEngine::slot_checkpoint_tokens(int slot) const {
    std::vector<std::vector<int>> out;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return out;
    const auto& sl = impl_->slots[(size_t)slot];
    out.reserve(sl.checkpoints.size());
    for (const auto& cp : sl.checkpoints) {
        if (sl.prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) {
            out.push_back(cp.tokens);
        }
    }
    return out;
}

void NcEngine::reset_state() {
    reset_slot(0);
}

void NcEngine::reset_slot(int slot) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return;
    if (impl_->pipe.eligible) {
        if (slot < (int)impl_->pipe.slot_half_stepped.size()) {
            impl_->pipe.slot_half_stepped[(size_t)slot] = 0;
        }
        impl_->pipe.erase_pending_g1_rollback(slot);
    }
    auto& sl = impl_->slots[(size_t)slot];
    if (sl.gdp_on_helper) {
        sl.gdp_on_helper = false;
        if (impl_->duo.gdp_owner_slot == slot) impl_->duo.gdp_owner_slot = -1;
    }
    if (impl_->duo.last_step_slot == slot) impl_->duo.last_step_slot = -1;
    if (impl_->df2_loaded || impl_->df2_duo_stub) impl_->reset_df2_slot(slot, true);
    sl.duo_disabled_for_slot = false;
    sl.clear_store_binding();
    sl.cur_pos = 0;
    sl.active_tokens.clear();
    if (slot == 0) {
        cur_pos_ = 0;
        active_tokens_.clear();
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (dc.streamed) {
                nc_kv_stream_reset(dc.stream_map, g.stream);
                dc.prefill_scratch_rows = 0;
                dc.prefill_scratch_calls = 0;
            }
            if (nc_kv_is_kvarn(dc.kv_type)) {
                nc_kvarn_rewind(dc.kvarn, 0, g.stream);
            }
            if (dc.idx_kv_type == NcIdxKvType::KVARN5) {
                nc_idx_kvarn5_rewind(dc.idx_kvarn5, 0, g.stream);
            }
        }
    }
    if (impl_->mtp.loaded) {
        sl.mtp_pos = 0;
        if (sl.mtp_cache.streamed || nc_kv_is_kvarn(sl.mtp_cache.kv_type) ||
            sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
            auto& gl = impl_->gpus.back();
            cudaSetDevice(gl.dev_id);
            if (sl.mtp_cache.streamed) {
                nc_kv_stream_reset(sl.mtp_cache.stream_map, gl.stream);
                sl.mtp_cache.prefill_scratch_rows = 0;
                sl.mtp_cache.prefill_scratch_calls = 0;
            }
            if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) {
                nc_kvarn_rewind(sl.mtp_cache.kvarn, 0, gl.stream);
            }
            if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, 0, gl.stream);
            }
        }
    }
    impl_->drop_unsealed_checkpoints(sl);
    impl_->shrink_kv_to_init_slot(sl, cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.expert_stream) {
            cudaStreamSynchronize(g.expert_stream);
            g.expert_stream_pending = false;
        }
    }
    impl_->shrink_kv_host_pinned_slot(sl, 0, /*force_exact=*/true);
}

NcKvResidentStats NcEngine::kv_resident_stats(int slot) const {
    NcKvResidentStats out{};
    out.slot = slot;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return out;
    out.resident_rows = impl_->eff_kv_resident;
    out.active = (impl_->eff_kv_resident > 0);
    if (!out.active) return out;
    out.lazy = impl_->eff_kv_resident_lazy;
    out.chunk_rows = impl_->eff_kv_resident_chunk;

    const auto& sl = impl_->slots[(size_t)slot];
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!dc.streamed) continue;
        const auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        const NcKvStreamCounters c = nc_kv_stream_read_counters(dc.stream_map);
        NcKvResidentLayerStats ls{};
        ls.dsa_idx        = bw.spec.dsa_idx;
        ls.is_mtp         = false;
        ls.rows_selected  = c.rows_selected;
        ls.hits           = c.hits;
        ls.misses         = c.misses;
        ls.bytes_copied   = c.misses * dc.row_bytes_total;
        ls.calls                 = c.calls;
        ls.overflow_count        = c.overflow_count;
        ls.prefill_scratch_rows  = dc.prefill_scratch_rows;
        ls.prefill_scratch_bytes = dc.prefill_scratch_rows * dc.row_bytes_total;
        ls.prefill_scratch_calls = dc.prefill_scratch_calls;
        out.layers.push_back(ls);
        out.rows_selected         += ls.rows_selected;
        out.hits                  += ls.hits;
        out.misses                += ls.misses;
        out.bytes_copied          += ls.bytes_copied;
        out.calls                 += ls.calls;
        out.overflow_count        += ls.overflow_count;
        out.prefill_scratch_rows  += ls.prefill_scratch_rows;
        out.prefill_scratch_bytes += ls.prefill_scratch_bytes;
        out.prefill_scratch_calls += ls.prefill_scratch_calls;
    }
    if (impl_->mtp.loaded && sl.mtp_cache.streamed) {
        const auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        cudaStreamSynchronize(gl.stream);
        const NcKvStreamCounters c = nc_kv_stream_read_counters(sl.mtp_cache.stream_map);
        NcKvResidentLayerStats ls{};
        ls.dsa_idx               = -1;
        ls.is_mtp                = true;
        ls.rows_selected         = c.rows_selected;
        ls.hits                  = c.hits;
        ls.misses                = c.misses;
        ls.bytes_copied          = c.misses * sl.mtp_cache.row_bytes_total;
        ls.calls                 = c.calls;
        ls.overflow_count        = c.overflow_count;
        ls.prefill_scratch_rows  = sl.mtp_cache.prefill_scratch_rows;
        ls.prefill_scratch_bytes = sl.mtp_cache.prefill_scratch_rows * sl.mtp_cache.row_bytes_total;
        ls.prefill_scratch_calls = sl.mtp_cache.prefill_scratch_calls;
        out.layers.push_back(ls);
        out.rows_selected         += ls.rows_selected;
        out.hits                  += ls.hits;
        out.misses                += ls.misses;
        out.bytes_copied          += ls.bytes_copied;
        out.calls                 += ls.calls;
        out.overflow_count        += ls.overflow_count;
        out.prefill_scratch_rows  += ls.prefill_scratch_rows;
        out.prefill_scratch_bytes += ls.prefill_scratch_bytes;
        out.prefill_scratch_calls += ls.prefill_scratch_calls;
    }
    out.pinned_bytes = impl_->slot_kv_pinned_bytes(sl);
    out.reserved_bytes = impl_->slot_kv_reserved_bytes(sl);
    for (const auto& s_other : impl_->slots) {
        out.total_pinned_bytes += impl_->slot_kv_pinned_bytes(s_other);
        out.total_reserved_bytes += impl_->slot_kv_reserved_bytes(s_other);
    }
    return out;
}

void NcEngine::reset_kv_resident_stats(int slot) {
    if (!impl_ || impl_->eff_kv_resident <= 0 || slot < 0 || slot >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[(size_t)slot];
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!dc.streamed) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        nc_kv_stream_zero_counters(dc.stream_map, g.stream);
        dc.prefill_scratch_rows = 0;
        dc.prefill_scratch_calls = 0;
    }
    if (impl_->mtp.loaded && sl.mtp_cache.streamed) {
        auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        nc_kv_stream_zero_counters(sl.mtp_cache.stream_map, gl.stream);
        sl.mtp_cache.prefill_scratch_rows = 0;
        sl.mtp_cache.prefill_scratch_calls = 0;
    }
}

bool NcEngine::debug_poison_kv_vram_pool(int slot, uint8_t byte_val, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "debug_poison_kv_vram_pool: invalid slot";
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];

    auto poison_one = [&](GpuCtx& g, DsaCache& dc) -> bool {
        if (!dc.streamed) return true;
        const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, dc.kv_type);
        const bool is_kvarn = nc_kv_is_kvarn(dc.kv_type);
        const size_t slices = is_kvarn ? (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM) : 0u;
        const size_t tok_meta_row_b = is_kvarn ? (slices * 4u * sizeof(uint16_t)) : 0u;
        cudaSetDevice(g.dev_id);
        cudaError_t ce = cudaMemsetAsync(dc.k_cache, (int)byte_val, (size_t)dc.resident_rows * k_row_b, g.stream);
        if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaMemsetAsync(dc.v_cache, (int)byte_val, (size_t)dc.resident_rows * v_row_b, g.stream);
        if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        if (is_kvarn && dc.kvarn.tok_meta != nullptr) {
            ce = cudaMemsetAsync(dc.kvarn.tok_meta, (int)byte_val, (size_t)dc.resident_rows * tok_meta_row_b, g.stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        }
        nc_kv_stream_reset(dc.stream_map, g.stream);
        return true;
    };

    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        if (!poison_one(impl_->gpus[(size_t)bw.gpu_slot], sl.dsa_caches[(size_t)bw.spec.dsa_idx])) return false;
    }
    if (impl_->mtp.loaded) {
        if (!poison_one(impl_->gpus.back(), sl.mtp_cache)) return false;
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
    return true;
}

bool NcEngine::debug_count_resident_rows(int slot, int pos_begin, int pos_end, int* out_count, std::string& err) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size() || !out_count) {
        err = "debug_count_resident_rows: invalid argument";
        return false;
    }
    const auto& sl = impl_->slots[(size_t)slot];
    const int lo = std::max(0, pos_begin);
    const int hi = std::min(opts_.max_ctx, pos_end);
    int total = 0;
    if (lo < hi) {
        std::vector<int32_t> pt((size_t)(hi - lo), -1);
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (!dc.streamed || !dc.stream_map.page_table) continue;
            const auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            cudaSetDevice(g.dev_id);
            cudaError_t ce = cudaStreamSynchronize(g.stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            ce = cudaMemcpy(pt.data(), dc.stream_map.page_table + lo,
                            (size_t)(hi - lo) * sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            for (int32_t v : pt) {
                if (v >= 0) ++total;
            }
        }
    }
    *out_count = total;
    return true;
}

uint64_t NcEngine::debug_kv_pinned_bytes(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slot_kv_pinned_bytes(impl_->slots[(size_t)slot]);
}

int NcEngine::debug_slot_mtp_pos(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return -1;
    return impl_->slots[(size_t)slot].mtp_pos;
}

void NcEngine::debug_set_streams_in_delay_ms(int delay_ms) {
    if (impl_) impl_->debug_streams_in_delay_ms = delay_ms;
}

void NcEngine::debug_set_expert_stream_delay_ms(int delay_ms) {
    if (!impl_) return;
    impl_->debug_expert_stream_delay_ms = delay_ms;
}

void NcEngine::debug_set_cold_stream_test_mode(int copy_delay_ms, int fault_mask) {
    if (!impl_) return;
    impl_->debug_cold_stream_delay_ms = std::max(0, copy_delay_ms);
    impl_->debug_cold_stream_fault_mask = fault_mask;
}

int NcEngine::debug_cold_ring_capacity_experts() const {
    if (!impl_ || impl_->gpus.empty()) return 0;
    const auto& g = impl_->gpus[0];
    return g.cold_ring_bufs * g.cold_stage_slots;
}

void NcEngine::debug_set_kv_register_fail_pos(int slot, int fail_pos, int fail_layer) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return;
    impl_->slots[(size_t)slot].kv_debug_fail_pos = fail_pos;
    impl_->slots[(size_t)slot].kv_debug_fail_layer = fail_layer;
}

// Test-only helper: quantizes BF16 output.weight to Q8_0 in place so synthetic mini-model tests
// exercise K-quant lm_head paths.
// Side effects:
//   1. Allocates and poisons (0x5A) g.d_act_q8 on all GPUs and sets impl_->is_gguf = true
//      (leaving cfg_.is_gguf unchanged). This also enables dec_q8 in forward_batch_impl for
//      T_total <= NC_KQUANT_GEMV_MAX_M, which writes layer normed activations into g.d_act_q8 and overwrites the
//      0x5A poison on small batches (matching real GGUF runs).
//   2. Rebuilds gl.draft_output_w via nc_gather_draft_head when gl.h_draft_vocab is non-empty.
//   3. Allocates the new Q8_0 head (and optional draft head) from gl.dev_alloc; the old BF16
//      output.weight buffer remains allocated in gl's pool until unload().
bool NcEngine::debug_quantize_output_head_q8_0(std::string& err) {
    if (impl_ && impl_->pipe.eligible) retire_all_pipe_pending();
    if (impl_ && impl_->duo.eligible) {
        if (impl_->duo.gdp_owner_slot >= 0 && !duo_bring_gdp_home(impl_->duo.gdp_owner_slot, err)) return false;
        const int d0 = impl_->gpus.size() >= 1 ? impl_->gpus[0].dev_id : -1;
        const int d1 = impl_->gpus.size() >= 2 ? impl_->gpus[1].dev_id : -1;
        impl_->duo.shutdown_and_free(d0, d1);
    }
    if (!impl_ || impl_->gpus.empty()) {
        err = "debug_quantize_output_head_q8_0: engine not loaded";
        return false;
    }
    auto& gl = impl_->gpus.back();
    if (gl.output_w.qtype != NcQuantType::BF16 || gl.output_w.bf16 == nullptr || (gl.output_w.K % 32) != 0) {
        err = "debug_quantize_output_head_q8_0: requires BF16 output.weight with K % 32 == 0";
        return false;
    }
    const int max_act_k = std::max({2 * cfg_.dim, cfg_.hidden_dim, cfg_.expert_hidden_dim,
                                    cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
    const size_t act_bytes = (size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(max_act_k);
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (g.d_act_q8 == nullptr) {
            if (!(g.d_act_q8 = g.dev_alloc<uint8_t>(act_bytes, err))) return false;
        }
        NC_CUDA_CHECK(cudaMemset(g.d_act_q8, 0x5A, act_bytes));
    }
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int N = gl.output_w.N;
    const int K = gl.output_w.K;
    std::vector<uint16_t> h_bf16((size_t)N * (size_t)K);
    NC_CUDA_CHECK(cudaMemcpy(h_bf16.data(), gl.output_w.bf16,
                             h_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    auto f32_to_f16_bits = [](float val) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &val, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return (uint16_t)sign;
            mant |= 0x800000u;
            const int shift = 14 - exp;
            const uint32_t round_bit = 1u << (shift - 1);
            return (uint16_t)(sign | ((mant + round_bit) >> shift));
        }
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
    };
    const int nb = K / 32;
    std::vector<uint8_t> h_q8((size_t)N * (size_t)nb * 34u, 0);
    for (int r = 0; r < N; ++r) {
        const uint16_t* row = h_bf16.data() + (size_t)r * (size_t)K;
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const uint32_t u = (uint32_t)row[(size_t)b * 32u + (size_t)k] << 16;
                std::memcpy(&vals[k], &u, 4);
                amax = std::max(amax, std::fabs(vals[k]));
            }
            const float d = amax / 127.0f;
            const uint16_t d_f16 = f32_to_f16_bits(d);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* dst = h_q8.data() + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
            dst[0] = (uint8_t)(d_f16 & 0xFFu);
            dst[1] = (uint8_t)((d_f16 >> 8) & 0xFFu);
            for (int k = 0; k < 32; ++k) {
                int q = (int)std::lrintf(vals[k] * inv_d);
                q = std::clamp(q, -127, 127);
                dst[2 + k] = (uint8_t)(int8_t)q;
            }
        }
    }
    uint8_t* d_q8 = gl.dev_alloc<uint8_t>(h_q8.size(), err);
    if (!d_q8) return false;
    NC_CUDA_CHECK(cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
    gl.output_w.qtype = NcQuantType::Q8_0;
    gl.output_w.raw = d_q8;
    gl.output_w.bf16 = nullptr;
    if (!gl.h_draft_vocab.empty()) {
        gl.draft_output_w = NcLinearWeight{};
        auto alloc_fn = [&](size_t nb, std::string& aerr) -> uint8_t* {
            return gl.dev_alloc<uint8_t>(nb, aerr);
        };
        if (!nc_gather_draft_head(gl.output_w, gl.h_draft_vocab, gl.draft_output_w, alloc_fn, gl.stream, err)) {
            return false;
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }
    impl_->is_gguf = true;
    impl_->destroy_all_graphs();
    return true;
}

// Test-only helper: quantizes all BF16 block linear weights, MoE routed experts, and output.weight
// to Q8_0 in place so synthetic mini-model tests exercise every K-quant activation-image writer.
bool NcEngine::debug_quantize_all_q8_0(std::string& err) {
    if (impl_ && impl_->pipe.eligible) retire_all_pipe_pending();
    if (impl_ && impl_->duo.eligible) {
        if (impl_->duo.gdp_owner_slot >= 0 && !duo_bring_gdp_home(impl_->duo.gdp_owner_slot, err)) return false;
        const int d0 = impl_->gpus.size() >= 1 ? impl_->gpus[0].dev_id : -1;
        const int d1 = impl_->gpus.size() >= 2 ? impl_->gpus[1].dev_id : -1;
        impl_->duo.shutdown_and_free(d0, d1);
    }
    if (!impl_ || impl_->gpus.empty()) {
        err = "debug_quantize_all_q8_0: engine not loaded";
        return false;
    }
    auto f32_to_f16_bits = [](float val) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &val, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return (uint16_t)sign;
            mant |= 0x800000u;
            const int shift = 14 - exp;
            const uint32_t round_bit = 1u << (shift - 1);
            return (uint16_t)(sign | ((mant + round_bit) >> shift));
        }
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
    };
    auto quantize_linear = [&](GpuCtx& g, NcLinearWeight& w) -> bool {
        if (w.qtype != NcQuantType::BF16 || w.bf16 == nullptr) return true;
        if ((w.K % 32) != 0) {
            err = "debug_quantize_all_q8_0: weight K=" + std::to_string(w.K) + " not divisible by 32";
            return false;
        }
        std::vector<uint16_t> h_bf16((size_t)w.N * (size_t)w.K);
        NC_CUDA_CHECK(cudaMemcpy(h_bf16.data(), w.bf16,
                                 h_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const int nb = w.K / 32;
        std::vector<uint8_t> h_q8((size_t)w.N * (size_t)nb * 34u, 0);
        for (int r = 0; r < w.N; ++r) {
            const uint16_t* row = h_bf16.data() + (size_t)r * (size_t)w.K;
            for (int b = 0; b < nb; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const uint32_t u = (uint32_t)row[(size_t)b * 32u + (size_t)k] << 16;
                    std::memcpy(&vals[k], &u, 4);
                    amax = std::max(amax, std::fabs(vals[k]));
                }
                const float d = amax / 127.0f;
                const uint16_t d_f16 = f32_to_f16_bits(d);
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t* dst = h_q8.data() + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
                dst[0] = (uint8_t)(d_f16 & 0xFFu);
                dst[1] = (uint8_t)((d_f16 >> 8) & 0xFFu);
                for (int k = 0; k < 32; ++k) {
                    int q = (int)std::lrintf(vals[k] * inv_d);
                    q = std::clamp(q, -127, 127);
                    dst[2 + k] = (uint8_t)(int8_t)q;
                }
            }
        }
        uint8_t* d_q8 = g.dev_alloc<uint8_t>(h_q8.size(), err);
        if (!d_q8) return false;
        NC_CUDA_CHECK(cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
        w.qtype = NcQuantType::Q8_0;
        w.raw = d_q8;
        w.bf16 = nullptr;
        w.f32_exact_bf16 = false;
        return true;
    };

    const int Tmax = opts_.max_chunk;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;
    const int E = cfg_.num_experts;
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (cfg_.num_moe_layers > 0 && L > 0 && I > 0) {
            const size_t lat_b   = (size_t)Tmax * nc_act_img_col_bytes(L);
            const size_t glat_b  = (size_t)Tmax * (size_t)K * nc_act_img_col_bytes(L);
            const size_t inter_b = (size_t)Tmax * (size_t)K * nc_act_img_col_bytes(I);
            if (!g.d_moe_lat_q8   && !(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>(lat_b, err))) return false;
            if (!g.d_moe_glat_q8  && !(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>(glat_b, err))) return false;
            if (!g.d_moe_inter_q8 && !(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>(inter_b, err))) return false;
            NC_CUDA_CHECK(cudaMemset(g.d_moe_lat_q8, 0x5A, lat_b));
            NC_CUDA_CHECK(cudaMemset(g.d_moe_glat_q8, 0x5A, glat_b));
            NC_CUDA_CHECK(cudaMemset(g.d_moe_inter_q8, 0x5A, inter_b));
        }
    }

    uint64_t erng = 0xD1B54A32D192ED03ULL;
    auto fill_q8_mat = [&](uint8_t* dst, int rows, int cols) {
        const int nb = cols / 32;
        const uint16_t d_f16 = f32_to_f16_bits(0.002f);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = dst + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
                p[0] = (uint8_t)(d_f16 & 0xFFu);
                p[1] = (uint8_t)((d_f16 >> 8) & 0xFFu);
                for (int k = 0; k < 32; ++k) {
                    erng = erng * 6364136223846793005ULL + 1442695040888963407ULL;
                    int q = (int)((erng >> 56) % 127u) - 63;
                    p[2 + k] = (uint8_t)(int8_t)q;
                }
            }
        }
    };

    for (auto& bw : impl_->blocks) {
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            NcLinearWeight* ws[] = {&bw.gdp.w_fused_in, &bw.gdp.wq, &bw.gdp.wk, &bw.gdp.wv,
                                    &bw.gdp.wo_gate, &bw.gdp.w_decay, &bw.gdp.w_beta, &bw.gdp.wo};
            for (NcLinearWeight* w : ws) {
                if (!quantize_linear(g, *w)) return false;
            }
        } else {
            NcLinearWeight* ws[] = {&bw.dsa.w_fused_in, &bw.dsa.wq, &bw.dsa.wk, &bw.dsa.wv,
                                    &bw.dsa.wo, &bw.dsa.idx_wq_b, &bw.dsa.idx_wk, &bw.dsa.idx_w_proj};
            for (NcLinearWeight* w : ws) {
                if (!quantize_linear(g, *w)) return false;
            }
        }
        if (bw.spec.ffn == FfnKind::DENSE) {
            if (!quantize_linear(g, bw.dense.w1)) return false;
            if (!quantize_linear(g, bw.dense.w2)) return false;
        } else if (bw.spec.ffn == FfnKind::MOE) {
            auto& m = bw.moe;
            NcLinearWeight* ws[] = {&m.gate, &m.down_proj, &m.up_proj, &m.shared_w1, &m.shared_w2};
            for (NcLinearWeight* w : ws) {
                if (!quantize_linear(g, *w)) return false;
            }
            if ((L % 32) != 0 || (I % 32) != 0) {
                err = "debug_quantize_all_q8_0: MoE L/I must be divisible by 32";
                return false;
            }
            m.is_kquant = true;
            m.w1_qtype = NcQuantType::Q8_0;
            m.w2_qtype = NcQuantType::Q8_0;
            m.eb = ExpertBytes{};
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(NcQuantType::Q8_0, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(NcQuantType::Q8_0, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            const size_t pool_bytes = (size_t)E * m.eb.total();
            m.host_arena = std::make_unique<uint8_t[]>(pool_bytes);
            std::memset(m.host_arena.get(), 0, pool_bytes);
            m.host_arena_bytes = pool_bytes;
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) {
                const size_t base = (size_t)e * m.eb.total();
                fill_q8_mat(m.host_arena.get() + base, I, L);
                fill_q8_mat(m.host_arena.get() + base + m.eb.w1_packed, L, I);
                m.slices[(size_t)e].fmt = ExpertFmt::KQUANT;
                m.slices[(size_t)e].w1_off = base;
                m.slices[(size_t)e].w2_off = base + m.eb.w1_packed;
                m.slices[(size_t)e].nbytes = m.eb.total();
            }
            m.d_expert_pool = g.dev_alloc<uint8_t>(pool_bytes, err);
            if (!m.d_expert_pool) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.d_expert_pool, m.host_arena.get(), pool_bytes, cudaMemcpyHostToDevice));
            m.vram_slots = E;
            m.vram_resident_count = E;
            m.d_exp_w1_ptrs = nullptr;
            m.d_exp_w2_ptrs = nullptr;
            m.h_exp_w1_ptrs.clear();
            m.h_exp_w2_ptrs.clear();
            m.expert_to_slot.resize((size_t)E);
            m.slot_to_expert.resize((size_t)E);
            m.slot_last_use.assign((size_t)E, 1);
            for (int e = 0; e < E; ++e) {
                m.expert_to_slot[(size_t)e] = e;
                m.slot_to_expert[(size_t)e] = e;
            }
        }
    }
    return debug_quantize_output_head_q8_0(err);
}

bool NcEngine::debug_quantize_q4k_tq2t(bool force_f32_router, bool disable_multi_m24, std::string& err) {
    if (impl_ && impl_->pipe.eligible) retire_all_pipe_pending();
    if (!impl_ || impl_->gpus.empty()) {
        err = "debug_quantize_q4k_tq2t: engine not loaded";
        return false;
    }
    if (impl_->duo.eligible) {
        if (impl_->duo.gdp_owner_slot >= 0 && !duo_bring_gdp_home(impl_->duo.gdp_owner_slot, err)) return false;
        impl_->duo.shutdown_and_free(impl_->gpus[0].dev_id, impl_->gpus[1].dev_id);
    }
    const int E = cfg_.num_experts;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int H = cfg_.dim;
    if ((H % 256) != 0 || (E > 0 && ((L % 256) != 0 || (I % 256) != 0))) {
        err = "debug_quantize_q4k_tq2t: H/L/I must be divisible by 256";
        return false;
    }

    const int K_exp = cfg_.num_experts_per_tok;
    const int Tmax = std::max(1, opts_.max_chunk);
    const int exp_t = std::min(Tmax, GpuCtx::GPU_ROUTE_MAX_T);
    const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
    const size_t act_b   = (size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(max_act_k);
    const size_t lat_b   = (L > 0) ? (size_t)Tmax * nc_act_img_col_bytes(L) : 0u;
    const size_t glat_b  = (L > 0 && K_exp > 0) ? (size_t)Tmax * (size_t)K_exp * nc_act_img_col_bytes(L) : 0u;
    const size_t inter_b = (I > 0 && K_exp > 0) ? (size_t)Tmax * (size_t)K_exp * nc_act_img_col_bytes(I) : 0u;
    const size_t eglat_b = (L > 0 && K_exp > 0 && exp_t > 0) ? (size_t)exp_t * (size_t)K_exp * nc_act_img_col_bytes(L) : 0u;
    const size_t einter_b= (I > 0 && K_exp > 0 && exp_t > 0) ? (size_t)exp_t * (size_t)K_exp * nc_act_img_col_bytes(I) : 0u;
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (!g.d_act_q8       && !(g.d_act_q8       = g.dev_alloc<uint8_t>(act_b, err))) return false;
        if (lat_b   > 0 && !g.d_moe_lat_q8   && !(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>(lat_b, err))) return false;
        if (glat_b  > 0 && !g.d_moe_glat_q8  && !(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>(glat_b, err))) return false;
        if (inter_b > 0 && !g.d_moe_inter_q8 && !(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>(inter_b, err))) return false;
        if (eglat_b > 0 && !g.d_exp_glat_q8  && !(g.d_exp_glat_q8  = g.dev_alloc<uint8_t>(eglat_b, err))) return false;
        if (einter_b> 0 && !g.d_exp_inter_q8 && !(g.d_exp_inter_q8 = g.dev_alloc<uint8_t>(einter_b, err))) return false;
        nc_tq_warm_tex(g.stream);
    }

    auto f32_to_f16_bits = [](float x) -> uint16_t {
        __half h = __float2half(x);
        uint16_t u = 0;
        std::memcpy(&u, &h, 2);
        return u;
    };

    uint64_t rng = 0x51A7A4C0FFEE1234ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };

    auto make_q4k_or_q6k = [&](GpuCtx& g, NcLinearWeight& w, NcQuantType qt) -> bool {
        if (w.N <= 0 || w.K <= 0 || (w.K % 256) != 0) return true;
        if (w.bf16 == nullptr && w.raw == nullptr) return true;
        const size_t rb = nc_qtype_row_bytes(qt, w.K);
        const int nb = w.K / 256;
        std::vector<uint8_t> raw((size_t)w.N * rb, 0);
        for (int r = 0; r < w.N; ++r) {
            // Large vocabulary: the first 256 tokens reach far higher logits, so the rest alone has too many candidates (test_head_share).
            const float up = (w.N > 1024 && r < 256) ? 3.0f : 1.0f;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = raw.data() + (size_t)r * rb + (size_t)b * (rb / (size_t)nb);
                const uint16_t dh = f32_to_f16_bits(up * (0.01f + 0.02f * (float)(next_u32() & 7u) / 7.0f));
                if (qt == NcQuantType::Q4_K) {
                    const uint16_t dm = f32_to_f16_bits(up * 0.004f * (float)(next_u32() & 7u) / 7.0f);
                    p[0] = (uint8_t)(dh & 0xFFu); p[1] = (uint8_t)(dh >> 8);
                    p[2] = (uint8_t)(dm & 0xFFu); p[3] = (uint8_t)(dm >> 8);
                    for (int k = 4; k < 16; ++k) p[k] = (uint8_t)(next_u32() & 0x3Fu);
                    for (int k = 16; k < 144; ++k) p[k] = (uint8_t)(next_u32() & 0xFFu);
                } else {
                    for (int k = 0; k < 192; ++k) p[k] = (uint8_t)(next_u32() & 0xFFu);
                    for (int k = 192; k < 208; ++k) p[k] = (uint8_t)(int8_t)((int)(next_u32() & 15u) - 8);
                    p[208] = (uint8_t)(dh & 0xFFu); p[209] = (uint8_t)(dh >> 8);
                }
            }
        }
        uint8_t* d_raw = g.dev_alloc<uint8_t>(raw.size(), err);
        if (!d_raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        w.qtype = qt;
        w.raw = d_raw;  // fp8 is the same field
        w.bf16 = nullptr;
        w.e8m0 = nullptr;
        w.is_fp8 = false;
        w.f32_exact_bf16 = false;
        return true;
    };

    auto fill_tq = [&](uint8_t* dst, int rows, int cols) {
        const size_t rb = nc_qtype_row_bytes(NcQuantType::TQ2_T, cols);
        const int nb = cols / 128;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = dst + (size_t)r * rb + (size_t)b * 34u;
                const uint16_t dh = f32_to_f16_bits(0.02f + 0.05f * (float)(next_u32() & 15u) / 15.0f);
                p[0] = (uint8_t)(dh & 0xFFu);
                p[1] = (uint8_t)(dh >> 8);
                for (int k = 2; k < 34; ++k) p[k] = (uint8_t)(next_u32() & 0xFFu);
            }
        }
    };

    for (auto& bw : impl_->blocks) {
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            if (bw.gdp.fused_in_mode == 6) {
                const int dq = cfg_.gdp_q_dim(), dk = cfg_.gdp_k_dim(), dv = cfg_.gdp_v_dim();
                const int dg = cfg_.gdp_o_dim(), dd = cfg_.gdp_n_v_heads;
                const int db = cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
                bw.gdp.fused_in_mode = 5;
                bw.gdp.w_fused_in.N = dq + dk + dg + dd + db;
                bw.gdp.w_fused_in.K = H;
                bw.gdp.wv.N = dv;
                bw.gdp.wv.K = H;
                bw.gdp.wv.bf16 = bw.gdp.w_fused_in.bf16;
                if (!make_q4k_or_q6k(g, bw.gdp.w_fused_in, NcQuantType::Q4_K)) return false;
                if (!make_q4k_or_q6k(g, bw.gdp.wv, NcQuantType::Q6_K)) return false;
            } else {
                NcLinearWeight* ws[] = {&bw.gdp.w_fused_in, &bw.gdp.wq, &bw.gdp.wk, &bw.gdp.wv,
                                        &bw.gdp.wo_gate, &bw.gdp.w_decay, &bw.gdp.w_beta};
                for (NcLinearWeight* w : ws) {
                    if (!make_q4k_or_q6k(g, *w, NcQuantType::Q4_K)) return false;
                }
            }
            if ((bw.gdp.wo.K % 256) == 0 && !make_q4k_or_q6k(g, bw.gdp.wo, NcQuantType::Q4_K)) return false;
        } else {
            if (bw.dsa.fused_in_mode == 5) {
                const int q_dim = cfg_.n_heads * cfg_.head_dim;
                const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
                const int idx_k_dim = cfg_.dsa_head_dim;
                const int idx_w_dim = cfg_.dsa_n_heads;
                bw.dsa.fused_in_mode = 4;
                bw.dsa.w_fused_in.N = q_dim + kv_dim + idx_k_dim + idx_w_dim;
                bw.dsa.w_fused_in.K = H;
                bw.dsa.wv.N = kv_dim;
                bw.dsa.wv.K = H;
                bw.dsa.wv.bf16 = bw.dsa.w_fused_in.bf16;
                if (!make_q4k_or_q6k(g, bw.dsa.w_fused_in, NcQuantType::Q4_K)) return false;
                if (!make_q4k_or_q6k(g, bw.dsa.wv, NcQuantType::Q6_K)) return false;
            } else {
                NcLinearWeight* ws[] = {&bw.dsa.w_fused_in, &bw.dsa.wq, &bw.dsa.wk, &bw.dsa.wv,
                                        &bw.dsa.idx_wk, &bw.dsa.idx_w_proj};
                for (NcLinearWeight* w : ws) {
                    if (!make_q4k_or_q6k(g, *w, NcQuantType::Q4_K)) return false;
                }
            }
            if ((bw.dsa.wo.K % 256) == 0 && !make_q4k_or_q6k(g, bw.dsa.wo, NcQuantType::Q4_K)) return false;
            if ((bw.dsa.idx_wq_b.K % 256) == 0 && !make_q4k_or_q6k(g, bw.dsa.idx_wq_b, NcQuantType::Q4_K)) return false;
        }
        if (bw.spec.ffn == FfnKind::DENSE) {
            if (!make_q4k_or_q6k(g, bw.dense.w1, NcQuantType::Q4_K)) return false;
            if ((bw.dense.w2.K % 256) == 0 && !make_q4k_or_q6k(g, bw.dense.w2, NcQuantType::Q4_K)) return false;
        } else if (bw.spec.ffn == FfnKind::MOE) {
            auto& m = bw.moe;
            // Router gate: keep exact BF16 (f32_exact_bf16=true) or widen exact BF16 values to F32 for bit-identical parity.
            if (m.gate.bf16 != nullptr) {
                if (force_f32_router) {
                    const size_t n_el = (size_t)m.gate.N * (size_t)m.gate.K;
                    std::vector<uint16_t> h_bf(n_el);
                    NC_CUDA_CHECK(cudaMemcpy(h_bf.data(), m.gate.bf16, n_el * 2u, cudaMemcpyDeviceToHost));
                    std::vector<float> h_f32(n_el);
                    for (size_t i = 0; i < n_el; ++i) {
                        uint32_t bits = (uint32_t)h_bf[i] << 16;
                        std::memcpy(&h_f32[i], &bits, 4);
                    }
                    float* d_f32 = g.dev_alloc<float>(n_el, err);
                    if (!d_f32) return false;
                    NC_CUDA_CHECK(cudaMemcpy(d_f32, h_f32.data(), n_el * sizeof(float), cudaMemcpyHostToDevice));
                    m.gate.qtype = NcQuantType::F32;
                    m.gate.raw = reinterpret_cast<uint8_t*>(d_f32);
                    m.gate.bf16 = nullptr;
                    m.gate.is_fp8 = false;
                    m.gate.f32_exact_bf16 = false;
                } else {
                    m.gate.qtype = NcQuantType::BF16;
                    m.gate.f32_exact_bf16 = true;
                }
            }
            if (!make_q4k_or_q6k(g, m.down_proj, NcQuantType::Q4_K)) return false;
            if (!make_q4k_or_q6k(g, m.up_proj, NcQuantType::Q4_K)) return false;
            if (!make_q4k_or_q6k(g, m.shared_w1, NcQuantType::Q4_K)) return false;
            if (!make_q4k_or_q6k(g, m.shared_w2, NcQuantType::Q4_K)) return false;

            m.is_kquant = false;
            m.is_tq2_t = true;
            m.w1_qtype = NcQuantType::TQ2_T;
            m.w2_qtype = NcQuantType::TQ2_T;
            m.tq_dispatch = nc_tq_resolve_dispatch(NcQuantType::TQ2_T, NcQuantType::TQ2_T);
            m.tq_w1_cpu_fn = nc_tq_resolve_cpu_row_fn(NcQuantType::TQ2_T);
            m.tq_w2_cpu_fn = nc_tq_resolve_cpu_row_fn(NcQuantType::TQ2_T);
            if (!m.tq_dispatch.valid()) {
                err = "debug_quantize_q4k_tq2t: TQ2_T dispatch unavailable";
                return false;
            }
            m.eb = ExpertBytes{};
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            const size_t pool_bytes = (size_t)E * m.eb.total();
            m.host_arena = std::make_unique<uint8_t[]>(pool_bytes);
            std::memset(m.host_arena.get(), 0, pool_bytes);
            m.host_arena_bytes = pool_bytes;
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) {
                const size_t base = (size_t)e * m.eb.total();
                fill_tq(m.host_arena.get() + base, I, L);
                fill_tq(m.host_arena.get() + base + m.eb.w1_packed, L, I);
                m.slices[(size_t)e].fmt = ExpertFmt::TQ2_T;
                m.slices[(size_t)e].w1_off = base;
                m.slices[(size_t)e].w2_off = base + m.eb.w1_packed;
                m.slices[(size_t)e].nbytes = m.eb.total();
            }
            m.d_expert_pool = g.dev_alloc<uint8_t>(pool_bytes, err);
            if (!m.d_expert_pool) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.d_expert_pool, m.host_arena.get(), pool_bytes, cudaMemcpyHostToDevice));
            m.vram_slots = E;
            m.vram_resident_count = E;
            m.expert_to_slot.resize((size_t)E);
            m.slot_to_expert.resize((size_t)E);
            m.slot_last_use.assign((size_t)E, 1);
            for (int e = 0; e < E; ++e) {
                m.expert_to_slot[(size_t)e] = e;
                m.slot_to_expert[(size_t)e] = e;
            }
            if (!Impl::init_moe_gpu_route_table(g, m, err)) return false;
        }
    }
    impl_->debug_disable_multi_m24 = disable_multi_m24;
    impl_->is_gguf = true;
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if (!make_q4k_or_q6k(gl, gl.output_w, NcQuantType::Q4_K)) return false;
    return true;
}

bool NcEngine::debug_evict_moe_expert(int block_idx, int expert_id, std::string& err) {
    if (impl_ && impl_->pipe.eligible) retire_all_pipe_pending();
    if (impl_ && impl_->duo.eligible) {
        if (impl_->duo.gdp_owner_slot >= 0 && !duo_bring_gdp_home(impl_->duo.gdp_owner_slot, err)) return false;
        const int d0 = impl_->gpus.size() >= 1 ? impl_->gpus[0].dev_id : -1;
        const int d1 = impl_->gpus.size() >= 2 ? impl_->gpus[1].dev_id : -1;
        impl_->duo.shutdown_and_free(d0, d1);
    }
    if (!impl_ || block_idx < 0 || block_idx >= (int)impl_->blocks.size()) {
        err = "debug_evict_moe_expert: invalid block_idx";
        return false;
    }
    auto& bw = impl_->blocks[(size_t)block_idx];
    if (bw.spec.ffn != FfnKind::MOE) {
        err = "debug_evict_moe_expert: block is not MoE";
        return false;
    }
    auto& m = bw.moe;
    const int E = (int)m.expert_to_slot.size();
    if (expert_id < 0 || expert_id >= E) {
        err = "debug_evict_moe_expert: invalid expert_id";
        return false;
    }
    auto& g = impl_->gpus[(size_t)bw.gpu_slot];
    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    if (g.expert_stream) {
        NC_CUDA_CHECK(cudaStreamSynchronize(g.expert_stream));
        g.expert_stream_pending = false;
    }
    Impl::drain_pending_route_ids(g, stats_);
    const int slot = m.expert_to_slot[(size_t)expert_id];
    if (slot < 0) return true;

    const size_t stride = (m.eb.total() + 63u) & ~size_t(63);
    auto& sl = m.slices[(size_t)expert_id];
    // No host copy of this layer was kept: the offsets of every slice are stale, not only this one's.
    if (!m.host_arena || m.pinned_mxfp4_no_host) for (auto& x : m.slices) x.nbytes = 0;
    if (sl.nbytes == 0) {
        const size_t old_bytes = m.host_arena ? m.host_arena_bytes : 0u;
        auto new_buf = std::make_unique<uint8_t[]>(old_bytes + stride);
        if (old_bytes > 0) std::memcpy(new_buf.get(), m.host_arena.get(), old_bytes);
        NC_CUDA_CHECK(cudaMemcpy(new_buf.get() + old_bytes, m.gpu_slot_base(slot, m.eb),
                                 m.eb.total(), cudaMemcpyDeviceToHost));
        sl.w1_off = old_bytes;
        sl.s1_off = old_bytes + m.eb.w1_packed;
        sl.w2_off = old_bytes + m.eb.w1_packed + m.eb.w1_scale;
        sl.s2_off = old_bytes + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
        sl.nbytes = m.eb.total();
        m.host_arena = std::move(new_buf);
        m.host_arena_bytes = old_bytes + stride;
        m.pinned_mxfp4_no_host = false;
    }
    m.set_expert_slot(expert_id, -1, g.stream);
    m.slot_to_expert[(size_t)slot] = -1;
    m.slot_last_use[(size_t)slot] = 0;
    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    return true;
}

bool NcEngine::debug_ckpt_ring_ready() const { return impl_ && impl_->ckpt_ring.ready; }

void NcEngine::debug_drop_ckpt_ring() { if (impl_) impl_->destroy_ckpt_ring(); }

bool NcEngine::debug_moe_layer_counters(int block_idx,
                                        std::vector<uint64_t>* profile_hits,
                                        std::vector<uint32_t>* expert_hits,
                                        std::vector<uint64_t>* slot_last_use) const {
    if (!impl_ || block_idx < 0 || block_idx >= (int)impl_->blocks.size()) return false;
    const auto& bw = impl_->blocks[(size_t)block_idx];
    if (bw.spec.ffn != FfnKind::MOE) return false;
    if (profile_hits)  *profile_hits  = bw.moe.profile_hits;
    if (expert_hits)   *expert_hits   = bw.moe.expert_hits;
    if (slot_last_use) *slot_last_use = bw.moe.slot_last_use;
    return true;
}

bool NcEngine::save_prefix_checkpoint() {
    return save_prefix_checkpoint_slot(0);
}

bool NcEngine::save_prefix_checkpoint_slot(int slot) {
    std::string err;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return false;
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size() &&
        impl_->pipe.slot_half_stepped[(size_t)slot]) {
        return false;
    }
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return false;
    auto& sl = impl_->slots[(size_t)slot];
    if (sl.cur_pos <= 0 || (int)sl.active_tokens.size() != sl.cur_pos) return false;
    if ((int)sl.prefix_kv.kv_tokens.size() < sl.cur_pos) return false;
    for (int i = 0; i < sl.cur_pos; ++i) {
        int t = sl.active_tokens[(size_t)i];
        if (!nc_token_eq(t, sl.prefix_kv.kv_tokens[(size_t)i])) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (sl.mtp_pos < 0 || sl.mtp_pos > (int)sl.prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    auto cdata = std::make_shared<NcCheckpointData>();
    cdata->pos = sl.cur_pos;
    cdata->mtp_pos = impl_->mtp.loaded ? sl.mtp_pos : 0;
    cdata->tokens = sl.active_tokens;
    if (impl_->mtp.loaded && cdata->mtp_pos > 0) {
        cdata->mtp_tokens.assign(sl.prefix_kv.mtp_kv_tokens.begin(),
                                 sl.prefix_kv.mtp_kv_tokens.begin() + cdata->mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t h_bytes = (size_t)cfg_.dim * 2u;
    const size_t ng = impl_->gpus.size();

    auto gdp_src = [&](const BlockWeights& bw, int& src_gi) -> const GdpState& {
        const bool use_helper = (sl.gdp_on_helper && bw.spec.ffn == FfnKind::MOE && ng == 2);
        src_gi = use_helper ? (1 - bw.gpu_slot) : bw.gpu_slot;
        return use_helper ? impl_->duo.gdp_states[(size_t)bw.spec.gdp_idx]
                          : sl.gdp_states[(size_t)bw.spec.gdp_idx];
    };

    int ring_slot = -1;
    uint64_t ring_gen = 0;

    if (impl_->ckpt_ring.ready) {
        int r = -1;
        if (!impl_->acquire_ckpt_slot(r, err)) return false;

        std::vector<size_t> cur_off(ng, 0u);
        std::vector<Impl::CkptRing::LayerCopy> layers;
        layers.reserve((size_t)cfg_.num_gdp_layers);
        uint32_t gpu_mask = 0;

        auto abort_ring = [&]() -> bool {
            for (size_t gi = 0; gi < ng; ++gi) {
                if (!(gpu_mask & (1u << gi))) continue;
                auto& g = impl_->gpus[gi];
                auto& gb = impl_->ckpt_ring.gpus[gi];
                cudaSetDevice(g.dev_id);
                if (g.stream) cudaStreamSynchronize(g.stream);
                if (gb.copy_stream) cudaStreamSynchronize(gb.copy_stream);
            }
            return false;
        };

        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            int src_gi = 0;
            const auto& gs = gdp_src(bw, src_gi);
            auto& g = impl_->gpus[(size_t)src_gi];
            auto& gb = impl_->ckpt_ring.gpus[(size_t)src_gi];
            const size_t off = cur_off[(size_t)src_gi];
            uint8_t* dst = gb.d_buf[r] + off;
            gpu_mask |= (1u << src_gi);
            if (cudaSetDevice(g.dev_id) != cudaSuccess ||
                cudaMemcpyAsync(dst, gs.q_conv, q_bytes, cudaMemcpyDeviceToDevice, g.stream) != cudaSuccess ||
                cudaMemcpyAsync(dst + q_bytes, gs.k_conv, k_bytes, cudaMemcpyDeviceToDevice, g.stream) != cudaSuccess ||
                cudaMemcpyAsync(dst + q_bytes + k_bytes, gs.v_conv, v_bytes, cudaMemcpyDeviceToDevice, g.stream) != cudaSuccess ||
                cudaMemcpyAsync(dst + q_bytes + k_bytes + v_bytes, gs.ssm, s_bytes, cudaMemcpyDeviceToDevice, g.stream) != cudaSuccess) {
                return abort_ring();
            }
            layers.push_back({bw.spec.gdp_idx, src_gi, off});
            cur_off[(size_t)src_gi] += q_bytes + k_bytes + v_bytes + s_bytes;
        }

        const size_t last_gi = ng - 1;
        const size_t lh_off = cur_off[last_gi];
        {
            auto& gl = impl_->gpus[last_gi];
            auto& gb = impl_->ckpt_ring.gpus[last_gi];
            gpu_mask |= (1u << last_gi);
            if (cudaSetDevice(gl.dev_id) != cudaSuccess ||
                cudaMemcpyAsync(gb.d_buf[r] + lh_off, sl.d_saved_last_h, h_bytes,
                                cudaMemcpyDeviceToDevice, gl.stream) != cudaSuccess) {
                return abort_ring();
            }
            cur_off[last_gi] += h_bytes;
        }

        for (size_t gi = 0; gi < ng; ++gi) {
            if (!(gpu_mask & (1u << gi)) || cur_off[gi] == 0) continue;
            auto& g = impl_->gpus[gi];
            auto& gb = impl_->ckpt_ring.gpus[gi];
            if (cudaSetDevice(g.dev_id) != cudaSuccess ||
                cudaEventRecord(gb.ev_snap[r], g.stream) != cudaSuccess ||
                cudaStreamWaitEvent(gb.copy_stream, gb.ev_snap[r], 0) != cudaSuccess ||
                cudaMemcpyAsync(gb.h_buf[r], gb.d_buf[r], cur_off[gi],
                                cudaMemcpyDeviceToHost, gb.copy_stream) != cudaSuccess ||
                cudaEventRecord(gb.ev_d2h[r], gb.copy_stream) != cudaSuccess) {
                return abort_ring();
            }
        }

        if (!impl_->start_ckpt_fill(r, cdata, std::move(layers), lh_off, gpu_mask)) return abort_ring();
        ring_slot = r;
        ring_gen = impl_->ckpt_ring.entries[r].gen;
    } else {
        cdata->gdp.resize((size_t)cfg_.num_gdp_layers);
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            int src_gi = 0;
            const auto& gs = gdp_src(bw, src_gi);
            auto& g = impl_->gpus[(size_t)src_gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            auto& snap = cdata->gdp[(size_t)bw.spec.gdp_idx];
            snap.q_conv.resize(q_bytes);
            snap.k_conv.resize(k_bytes);
            snap.v_conv.resize(v_bytes);
            snap.ssm.resize(s_bytes);
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
        }

        auto& gl = impl_->gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cdata->saved_last_h.resize((size_t)cfg_.dim);
        NC_CUDA_CHECK(cudaMemcpyAsync(cdata->saved_last_h.data(), sl.d_saved_last_h,
                                      h_bytes, cudaMemcpyDeviceToHost, gl.stream));

        for (auto& g : impl_->gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cdata->pos;
    cp.mtp_pos = cdata->mtp_pos;
    cp.created_seq = ++sl.ckpt_seq_counter;
    cp.part_id = 0;
    cp.tokens = cdata->tokens;
    cp.mtp_tokens = cdata->mtp_tokens;
    cp.data = std::move(cdata);
    cp.ring_slot = ring_slot;
    cp.ring_gen = ring_gen;

    for (auto& existing : sl.checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    const size_t max_ckpts = (size_t)std::max(4, opts_.max_checkpoints);
    while (sl.checkpoints.size() >= max_ckpts) {
        std::vector<int> positions;
        std::vector<uint64_t> seqs;
        positions.reserve(sl.checkpoints.size());
        seqs.reserve(sl.checkpoints.size());
        int head_idx = -1;
        int head_pos = -1;
        for (int i = 0; i < (int)sl.checkpoints.size(); ++i) {
            const auto& c = sl.checkpoints[(size_t)i];
            positions.push_back(c.pos);
            seqs.push_back(c.created_seq);
            if (c.pos >= kNcChatMinTokens && c.pos <= nc_first_inst_pos(c.tokens) &&
                nc_is_head_marker_token(c.tokens[(size_t)(c.pos - 1)])) {
                if (head_idx < 0 || c.pos > head_pos ||
                    (c.pos == head_pos && c.created_seq > sl.checkpoints[(size_t)head_idx].created_seq)) {
                    head_idx = i;
                    head_pos = c.pos;
                }
            }
        }
        const int drop_idx = nc_select_checkpoint_to_drop(positions, seqs, opts_.checkpoint_every, head_idx);
        if (drop_idx < 0 || drop_idx >= (int)sl.checkpoints.size()) break;
        sl.checkpoints.erase(sl.checkpoints.begin() + drop_idx);
    }
    sl.checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err, bool need_logits) {
    return reuse_prefix_slot(0, token_ids, prompt_len, err, need_logits);
}

int NcEngine::reuse_prefix_slot(int slot, const int* token_ids, int prompt_len, std::string& err, bool need_logits) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "reuse_prefix_slot: invalid slot " + std::to_string(slot);
        return -1;
    }
    impl_->drain_df2_pending(slot);
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return -1;
    auto& sl = impl_->slots[(size_t)slot];
    if (!token_ids || prompt_len <= 0 || (need_logits && prompt_len <= 1)) {
        reset_slot(slot);
        return 0;
    }
    const int max_match = need_logits ? (prompt_len - 1) : prompt_len; // leave >= 1 token when logits are needed

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (sl.cur_pos > 0 && sl.cur_pos <= max_match &&
        (int)sl.active_tokens.size() == sl.cur_pos &&
        (int)sl.prefix_kv.kv_tokens.size() >= sl.cur_pos &&
        (!impl_->mtp.loaded || (sl.mtp_pos >= 0 && sl.mtp_pos <= (int)sl.prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < sl.cur_pos; ++i) {
            if (!nc_token_eq(sl.active_tokens[(size_t)i], token_ids[i]) ||
                !nc_token_eq(sl.prefix_kv.kv_tokens[(size_t)i], token_ids[i])) {
                match = false;
                break;
            }
        }
        if (match) return sl.cur_pos;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = sl.prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, sl.checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &sl.checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_slot(slot);
        return 0;
    }
    if (!impl_->ckpt_data_ready(*best, cfg_, err)) {
        reset_slot(slot);
        return -1;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    if (!duo_discard_gdp_on_helper(slot, err)) return -1;
    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_slot(slot);
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (bw.spec.mixer == MixerKind::GDP) {
            if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& snap = best->data->gdp[(size_t)bw.spec.gdp_idx];
            if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (nc_kv_is_kvarn(dc.kv_type) || dc.idx_kv_type == NcIdxKvType::KVARN5) {
                if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
                if (nc_kv_is_kvarn(dc.kv_type)) {
                    nc_kvarn_rewind(dc.kvarn, best->pos, g.stream);
                }
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) {
                    nc_idx_kvarn5_rewind(dc.idx_kvarn5, best->pos, g.stream);
                }
                if (!cuda_chk(cudaGetLastError())) return -1;
            }
        }
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (impl_->mtp.loaded && nc_kv_is_kvarn(sl.mtp_cache.kv_type)) {
        nc_kvarn_rewind(sl.mtp_cache.kvarn, best->mtp_pos, gl.stream);
        if (!cuda_chk(cudaGetLastError())) return -1;
    }
    if (impl_->mtp.loaded && sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
        nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, best->mtp_pos, gl.stream);
        if (!cuda_chk(cudaGetLastError())) return -1;
    }
    if (!cuda_chk(cudaMemcpyAsync(sl.d_saved_last_h, best->data->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    sl.cur_pos = best->pos;
    sl.clamp_saved_trunk(best->pos);
    if (impl_->mtp.loaded) {
        sl.mtp_pos = best->mtp_pos;
        sl.clamp_saved_mtp(best->mtp_pos);
    }
    sl.active_tokens = best->tokens;
    if (slot == 0) {
        cur_pos_ = sl.cur_pos;
        active_tokens_ = sl.active_tokens;
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;
    const int keep_rows = impl_->mtp.loaded ? std::max(sl.cur_pos, sl.mtp_pos) : sl.cur_pos;
    impl_->shrink_kv_host_pinned_slot(sl, keep_rows, /*force_exact=*/false); // may move or drop checkpoints
    return sl.cur_pos;
}

bool NcEngine::rewind_slot(int slot, int target_pos, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "rewind_slot: invalid slot " + std::to_string(slot);
        return false;
    }
    impl_->drain_df2_pending(slot);
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return false;
    auto& sl = impl_->slots[(size_t)slot];
    if (target_pos < 0 || target_pos > sl.cur_pos) {
        err = "rewind_slot: target_pos=" + std::to_string(target_pos) +
              " out of range [0, " + std::to_string(sl.cur_pos) + "]";
        return false;
    }
    if (target_pos == sl.cur_pos) return true;
    if (target_pos == 0) {
        reset_slot(slot);
        return true;
    }
    const Impl::PrefixCheckpoint* found = nullptr;
    for (const auto& cp : sl.checkpoints) {
        if (cp.pos == target_pos && sl.prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) {
            found = &cp;
            break;
        }
    }
    if (!found) {
        err = "rewind_slot: no valid checkpoint saved at pos=" + std::to_string(target_pos) +
              " for slot " + std::to_string(slot);
        return false;
    }
    if (!impl_->ckpt_data_ready(*found, cfg_, err)) return false;
    if (!duo_discard_gdp_on_helper(slot, err)) return false;

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (bw.spec.mixer == MixerKind::GDP) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& snap = found->data->gdp[(size_t)bw.spec.gdp_idx];
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream));
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (nc_kv_is_kvarn(dc.kv_type) || dc.idx_kv_type == NcIdxKvType::KVARN5) {
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (nc_kv_is_kvarn(dc.kv_type)) {
                    nc_kvarn_rewind(dc.kvarn, found->pos, g.stream);
                }
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) {
                    nc_idx_kvarn5_rewind(dc.idx_kvarn5, found->pos, g.stream);
                }
                NC_CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if (impl_->mtp.loaded && nc_kv_is_kvarn(sl.mtp_cache.kv_type)) {
        nc_kvarn_rewind(sl.mtp_cache.kvarn, found->mtp_pos, gl.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    if (impl_->mtp.loaded && sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
        nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, found->mtp_pos, gl.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    NC_CUDA_CHECK(cudaMemcpyAsync(sl.d_saved_last_h, found->data->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    sl.cur_pos = found->pos;
    sl.clamp_saved_trunk(found->pos);
    if (impl_->mtp.loaded) {
        sl.mtp_pos = found->mtp_pos;
        sl.clamp_saved_mtp(found->mtp_pos);
    }
    sl.active_tokens = found->tokens;
    if (slot == 0) {
        cur_pos_ = sl.cur_pos;
        active_tokens_ = sl.active_tokens;
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    const int keep_rows = impl_->mtp.loaded ? std::max(sl.cur_pos, sl.mtp_pos) : sl.cur_pos;
    impl_->shrink_kv_host_pinned_slot(sl, keep_rows, /*force_exact=*/false);
    return true;
}

std::string NcEngine::chat_model_fingerprint() const {
    if (!impl_) return {};
    std::string desc;
    desc += "fmt=" + std::to_string(kNcChatFormatVersion) + "\n";
    chat_store_detail::append_path_stat_to_fp(desc, "model", opts_.model_dir);
    if (impl_->mtp.loaded && !opts_.mtp_dir.empty()) {
        chat_store_detail::append_path_stat_to_fp(desc, "mtp", opts_.mtp_dir);
    }
    if (has_mmproj() && !opts_.mmproj_path.empty()) {
        chat_store_detail::append_path_stat_to_fp(desc, "mmproj", opts_.mmproj_path);
    }
    desc += "blocks=" + std::to_string(cfg_.num_blocks()) +
            ";gdp=" + std::to_string(cfg_.num_gdp_layers) +
            ";dsa=" + std::to_string(cfg_.num_dsa_layers) +
            ";dim=" + std::to_string(cfg_.dim) +
            ";hd=" + std::to_string(cfg_.head_dim) +
            ";dhd=" + std::to_string(cfg_.dsa_head_dim) +
            ";gq=" + std::to_string(cfg_.gdp_q_dim()) +
            ";gk=" + std::to_string(cfg_.gdp_k_dim()) +
            ";gv=" + std::to_string(cfg_.gdp_v_dim()) +
            ";gnh=" + std::to_string(cfg_.gdp_n_v_heads) +
            ";gvh=" + std::to_string(cfg_.gdp_v_head_dim) +
            ";gqk=" + std::to_string(cfg_.gdp_qk_head_dim) +
            ";mtp=" + std::to_string(impl_->mtp.loaded ? 1 : 0) + "\n";
    if (!impl_->slots.empty()) {
        const auto& sl0 = impl_->slots[0];
        for (size_t i = 0; i < sl0.dsa_caches.size(); ++i) {
            desc += "dsa" + std::to_string(i) + "=" +
                    std::to_string((int)sl0.dsa_caches[i].kv_type) + "," +
                    std::to_string((int)sl0.dsa_caches[i].idx_kv_type) + "\n";
        }
        if (impl_->mtp.loaded) {
            desc += "mtp_kv=" +
                    std::to_string((int)sl0.mtp_cache.kv_type) + "," +
                    std::to_string((int)sl0.mtp_cache.idx_kv_type) + "\n";
        }
    }
    return chat_store_detail::hash_fingerprint_hex(desc);
}

int NcEngine::slot_mtp_pos(int slot) const {
    if (!impl_ || !impl_->mtp.loaded || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slots[(size_t)slot].mtp_pos;
}

std::vector<int> NcEngine::slot_mtp_tokens(int slot) const {
    if (!impl_ || !impl_->mtp.loaded || slot < 0 || slot >= (int)impl_->slots.size()) return {};
    const auto& sl = impl_->slots[(size_t)slot];
    const int n = std::min(sl.mtp_pos, (int)sl.prefix_kv.mtp_kv_tokens.size());
    if (n <= 0) return {};
    return std::vector<int>(sl.prefix_kv.mtp_kv_tokens.begin(), sl.prefix_kv.mtp_kv_tokens.begin() + n);
}

int NcEngine::slot_saved_trunk_rows(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slots[(size_t)slot].saved_trunk_rows;
}

int NcEngine::slot_saved_mtp_rows(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slots[(size_t)slot].saved_mtp_rows;
}

std::vector<NcSlotSegRef> NcEngine::slot_saved_trunk_segs(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return {};
    return impl_->slots[(size_t)slot].saved_trunk_segs;
}

std::vector<NcSlotSegRef> NcEngine::slot_saved_mtp_segs(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return {};
    return impl_->slots[(size_t)slot].saved_mtp_segs;
}

uint64_t NcEngine::slot_chat_id(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slots[(size_t)slot].chat_id;
}

void NcEngine::set_slot_store_binding(int slot, uint64_t chat_id,
                                      int saved_trunk_rows, const std::vector<NcSlotSegRef>& trunk_segs,
                                      int saved_mtp_rows, const std::vector<NcSlotSegRef>& mtp_segs) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[(size_t)slot];
    sl.chat_id = chat_id;
    sl.saved_trunk_rows = saved_trunk_rows;
    sl.saved_trunk_segs = trunk_segs;
    sl.saved_mtp_rows = saved_mtp_rows;
    sl.saved_mtp_segs = mtp_segs;
}

void NcEngine::mark_slot_checkpoint_part_id(int slot, int pos, uint64_t part_id) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[(size_t)slot];
    for (auto& cp : sl.checkpoints) {
        if (cp.pos == pos) cp.part_id = part_id;
    }
}

bool NcEngine::export_slot_segment(int slot, bool is_mtp, int row_begin, int row_end,
                                   NcKvSegmentData& out, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "export_slot_segment: invalid slot";
        return false;
    }
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size() &&
        impl_->pipe.slot_half_stepped[(size_t)slot]) {
        err = "export_slot_segment: slot is half-stepped in pipeline";
        return false;
    }
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return false;
    if (row_begin < 0 || row_end < row_begin ||
        (row_begin % kNcChatGroupRows) != 0 || (row_end % kNcChatGroupRows) != 0) {
        err = "export_slot_segment: range must be aligned to 128 rows";
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];
    const int avail = is_mtp ? (impl_->mtp.loaded ? sl.mtp_pos : 0) : sl.cur_pos;
    if (row_end > avail) {
        err = "export_slot_segment: row_end exceeds slot pos";
        return false;
    }
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    out = NcKvSegmentData{};
    out.is_mtp = is_mtp;
    out.row_begin = row_begin;
    out.row_end = row_end;
    const size_t n_rows = (size_t)(row_end - row_begin);
    const size_t slices = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
    const size_t tok_meta_row_b = slices * 4u * sizeof(uint16_t);
    const size_t grp_meta_b = slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM * sizeof(uint16_t);
    const size_t g0 = (size_t)(row_begin / strata::kernels::KVARN_GROUP);
    const size_t n_grps = (size_t)((row_end - row_begin) / strata::kernels::KVARN_GROUP);

    auto export_one_dc = [&](GpuCtx& g, const DsaCache& dc, NcDsaLayerSegment& dst) -> bool {
        const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, dc.kv_type);
        const size_t idx_row_b = nc_idx_kv_row_bytes(cfg_.dsa_head_dim, dc.idx_kv_type);
        dst.k_codes.resize(n_rows * k_row_b);
        dst.v_codes.resize(n_rows * v_row_b);
        dst.idx_k.resize(n_rows * idx_row_b);
        if (n_rows > 0) {
            if (dc.streamed) {
                const uint8_t* hk = Impl::streamed_host_ptr(dc, dc.host_k_cache);
                const uint8_t* hv = Impl::streamed_host_ptr(dc, dc.host_v_cache);
                if (!hk || !hv) { err = "export_slot_segment: null streamed host ptr"; return false; }
                std::memcpy(dst.k_codes.data(), hk + (size_t)row_begin * k_row_b, n_rows * k_row_b);
                std::memcpy(dst.v_codes.data(), hv + (size_t)row_begin * v_row_b, n_rows * v_row_b);
            } else {
                const uint8_t* dk = static_cast<const uint8_t*>(dc.k_cache) + (size_t)row_begin * k_row_b;
                const uint8_t* dv = static_cast<const uint8_t*>(dc.v_cache) + (size_t)row_begin * v_row_b;
                if (!Impl::copy_d2h_staged(g, dst.k_codes.data(), dk, n_rows * k_row_b, err)) return false;
                if (!Impl::copy_d2h_staged(g, dst.v_codes.data(), dv, n_rows * v_row_b, err)) return false;
            }
            const uint8_t* didx = static_cast<const uint8_t*>(dc.idx_k_cache) + (size_t)row_begin * idx_row_b;
            if (!Impl::copy_d2h_staged(g, dst.idx_k.data(), didx, n_rows * idx_row_b, err)) return false;
            if (nc_kv_is_kvarn(dc.kv_type)) {
                dst.tok_meta.resize(n_rows * tok_meta_row_b);
                if (dc.streamed) {
                    const uint8_t* hm = Impl::streamed_host_ptr(dc, dc.kvarn.host_tok_meta);
                    if (!hm) { err = "export_slot_segment: null streamed tok_meta ptr"; return false; }
                    std::memcpy(dst.tok_meta.data(), hm + (size_t)row_begin * tok_meta_row_b, n_rows * tok_meta_row_b);
                } else {
                    const uint8_t* dm = reinterpret_cast<const uint8_t*>(dc.kvarn.tok_meta) + (size_t)row_begin * tok_meta_row_b;
                    if (!Impl::copy_d2h_staged(g, dst.tok_meta.data(), dm, n_rows * tok_meta_row_b, err)) return false;
                }
                dst.grp_meta.resize(n_grps * grp_meta_b);
                const uint8_t* dg = reinterpret_cast<const uint8_t*>(dc.kvarn.grp_meta) + g0 * grp_meta_b;
                if (!Impl::copy_d2h_staged(g, dst.grp_meta.data(), dg, n_grps * grp_meta_b, err)) return false;
            }
        }
        return true;
    };

    if (is_mtp) {
        if (!impl_->mtp.loaded) {
            err = "export_slot_segment: MTP not loaded";
            return false;
        }
        out.layers.resize(1);
        if (!export_one_dc(impl_->gpus.back(), sl.mtp_cache, out.layers[0])) return false;
        return true;
    }

    out.layers.resize((size_t)cfg_.num_dsa_layers);
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!export_one_dc(g, dc, out.layers[(size_t)bw.spec.dsa_idx])) return false;
    }
    return true;
}

// FP16 rows of the open groups of one KVarN-5 search index
static constexpr size_t kIdxStageBytes =
    (size_t)NC_IDX_KVARN5_STAGE_GROUPS * NC_IDX_KVARN5_GROUP * 128u * sizeof(uint16_t);

bool NcEngine::export_slot_tail(int slot, int trunk_tail_begin, int mtp_tail_begin,
                                NcKvTailData& out, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "export_slot_tail: invalid slot";
        return false;
    }
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size() &&
        impl_->pipe.slot_half_stepped[(size_t)slot]) {
        err = "export_slot_tail: slot is half-stepped in pipeline";
        return false;
    }
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return false;
    if (!duo_bring_gdp_home(slot, err)) return false;
    auto& sl = impl_->slots[(size_t)slot];
    if (trunk_tail_begin < 0 || trunk_tail_begin > sl.cur_pos) {
        err = "export_slot_tail: bad trunk_tail_begin";
        return false;
    }
    const int mtp_pos = impl_->mtp.loaded ? sl.mtp_pos : 0;
    if (mtp_tail_begin < 0 || mtp_tail_begin > mtp_pos) {
        err = "export_slot_tail: bad mtp_tail_begin";
        return false;
    }
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    out = NcKvTailData{};
    out.trunk_tail_begin = trunk_tail_begin;
    out.trunk_pos = sl.cur_pos;
    out.mtp_tail_begin = mtp_tail_begin;
    out.mtp_pos = mtp_pos;
    out.has_mtp = impl_->mtp.loaded;

    const size_t stage_b = (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                           (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg_.head_dim * sizeof(uint16_t);
    const size_t meta_b = (size_t)strata::kernels::KVARN_META_INTS * sizeof(int32_t);

    auto export_tail_dc = [&](GpuCtx& g, const DsaCache& dc, int t_begin, int t_end, NcDsaLayerTail& dst) -> bool {
        const size_t n_rows = (size_t)(t_end - t_begin);
        const size_t idx_row_b = nc_idx_kv_row_bytes(cfg_.dsa_head_dim, dc.idx_kv_type);
        const bool idx_kvarn5 = dc.idx_kv_type == NcIdxKvType::KVARN5;
        // KVarN-5 packs whole 128-row groups only; the rows of the open group live in its FP16 stage.
        const size_t idx_rows = idx_kvarn5 ? n_rows / NC_IDX_KVARN5_GROUP * NC_IDX_KVARN5_GROUP : n_rows;
        if (idx_rows > 0) {
            dst.idx_k.resize(idx_rows * idx_row_b);
            const uint8_t* didx = static_cast<const uint8_t*>(dc.idx_k_cache) + (size_t)t_begin * idx_row_b;
            if (!Impl::copy_d2h_staged(g, dst.idx_k.data(), didx, idx_rows * idx_row_b, err)) return false;
        }
        if (idx_kvarn5) {
            if (!dc.idx_kvarn5.active()) { err = "export_slot_tail: search index state missing"; return false; }
            dst.idx_stage.resize(kIdxStageBytes);
            dst.idx_meta.resize((size_t)NC_IDX_KVARN5_META_INTS);
            if (!Impl::copy_d2h_staged(g, dst.idx_stage.data(), dc.idx_kvarn5.stage, kIdxStageBytes, err)) return false;
            if (!Impl::copy_d2h_staged(g, reinterpret_cast<uint8_t*>(dst.idx_meta.data()), dc.idx_kvarn5.meta,
                                       (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t), err)) return false;
        }
        if (n_rows > 0) {
            if (!nc_kv_is_kvarn(dc.kv_type)) {
                const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, dc.kv_type);
                const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, dc.kv_type);
                dst.k_rows.resize(n_rows * k_row_b);
                dst.v_rows.resize(n_rows * v_row_b);
                if (dc.streamed) {
                    const uint8_t* hk = Impl::streamed_host_ptr(dc, dc.host_k_cache);
                    const uint8_t* hv = Impl::streamed_host_ptr(dc, dc.host_v_cache);
                    if (!hk || !hv) { err = "export_slot_tail: null streamed host ptr"; return false; }
                    std::memcpy(dst.k_rows.data(), hk + (size_t)t_begin * k_row_b, n_rows * k_row_b);
                    std::memcpy(dst.v_rows.data(), hv + (size_t)t_begin * v_row_b, n_rows * v_row_b);
                } else {
                    const uint8_t* dk = static_cast<const uint8_t*>(dc.k_cache) + (size_t)t_begin * k_row_b;
                    const uint8_t* dv = static_cast<const uint8_t*>(dc.v_cache) + (size_t)t_begin * v_row_b;
                    if (!Impl::copy_d2h_staged(g, dst.k_rows.data(), dk, n_rows * k_row_b, err)) return false;
                    if (!Impl::copy_d2h_staged(g, dst.v_rows.data(), dv, n_rows * v_row_b, err)) return false;
                }
            }
        }
        if (nc_kv_is_kvarn(dc.kv_type)) {
            dst.k_stage.resize(stage_b);
            dst.v_stage.resize(stage_b);
            dst.meta.resize((size_t)strata::kernels::KVARN_META_INTS);
            if (!Impl::copy_d2h_staged(g, dst.k_stage.data(), dc.kvarn.k_stage, stage_b, err)) return false;
            if (!Impl::copy_d2h_staged(g, dst.v_stage.data(), dc.kvarn.v_stage, stage_b, err)) return false;
            if (!Impl::copy_d2h_staged(g, reinterpret_cast<uint8_t*>(dst.meta.data()), dc.kvarn.meta, meta_b, err)) return false;
        }
        return true;
    };

    out.dsa_layers.resize((size_t)cfg_.num_dsa_layers);
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!export_tail_dc(g, dc, trunk_tail_begin, sl.cur_pos, out.dsa_layers[(size_t)bw.spec.dsa_idx])) return false;
    }
    if (impl_->mtp.loaded) {
        if (!export_tail_dc(impl_->gpus.back(), sl.mtp_cache, mtp_tail_begin, sl.mtp_pos, out.mtp_layer)) return false;
    }
    return true;
}

bool NcEngine::export_slot_checkpoints(int slot, std::vector<NcExportedCheckpoint>& out, std::string& err) {
    out.clear();
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "export_slot_checkpoints: invalid slot";
        return false;
    }
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size() &&
        impl_->pipe.slot_half_stepped[(size_t)slot]) {
        err = "export_slot_checkpoints: slot is half-stepped in pipeline";
        return false;
    }
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return false;
    const auto& sl = impl_->slots[(size_t)slot];
    out.reserve(sl.checkpoints.size());
    for (const auto& cp : sl.checkpoints) {
        if (!cp.data || !sl.prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) continue;
        if (!impl_->ckpt_data_ready(cp, cfg_, err)) {
            out.clear();
            return false;
        }
        NcExportedCheckpoint ec;
        ec.part_id = cp.part_id;
        ec.pos = cp.pos;
        ec.mtp_pos = cp.mtp_pos;
        ec.created_seq = cp.created_seq;
        ec.data = cp.data;
        out.push_back(std::move(ec));
    }
    return true;
}

bool NcEngine::import_slot_state(int slot, const NcSlotRestorePlan& plan, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "import_slot_state: invalid slot";
        return false;
    }
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size() &&
        impl_->pipe.slot_half_stepped[(size_t)slot]) {
        err = "import_slot_state: slot is half-stepped in pipeline";
        return false;
    }
    impl_->drain_df2_pending(slot);
    if (!ensure_slot_g1_rollback_flushed(slot, err)) return false;
    if (!plan.target_ckpt || !plan.tail) {
        err = "import_slot_state: missing target checkpoint or tail";
        return false;
    }
    if (plan.target_pos <= 0 || plan.target_pos > opts_.max_ctx) {
        err = "import_slot_state: target_pos out of max_ctx";
        return false;
    }
    if (plan.has_mtp != impl_->mtp.loaded) {
        err = "import_slot_state: MTP presence mismatch";
        return false;
    }
    if (plan.has_mtp && (plan.target_mtp_pos < 0 || plan.target_mtp_pos > opts_.max_ctx)) {
        err = "import_slot_state: target_mtp_pos out of max_ctx";
        return false;
    }
    if ((int)plan.target_ckpt->gdp.size() != cfg_.num_gdp_layers ||
        (int)plan.target_ckpt->saved_last_h.size() != cfg_.dim ||
        (int)plan.tail->dsa_layers.size() != cfg_.num_dsa_layers) {
        err = "import_slot_state: layer count or dim mismatch";
        return false;
    }

    auto& sl = impl_->slots[(size_t)slot];
    auto fail_clean = [&]() -> bool {
        sl.prefix_kv.kv_tokens.clear();
        sl.prefix_kv.mtp_kv_tokens.clear();
        sl.checkpoints.clear();
        reset_slot(slot);
        return false;
    };

    if (!plan.is_live_end) {
        const int trunk_grp_end = nc_round_up_128(plan.target_pos);
        if (trunk_grp_end > opts_.max_ctx && plan.tail->trunk_tail_begin >= trunk_grp_end) {
            err = "import_slot_state: sealed checkpoint group exceeds max_ctx";
            return false;
        }
        if (plan.has_mtp) {
            const int mtp_grp_end = nc_round_up_128(plan.target_mtp_pos);
            if (mtp_grp_end > opts_.max_ctx && plan.tail->mtp_tail_begin >= mtp_grp_end) {
                err = "import_slot_state: sealed MTP checkpoint group exceeds max_ctx";
                return false;
            }
        }
    }
    const int trunk_copy_limit = plan.is_live_end
        ? plan.target_pos
        : std::min(opts_.max_ctx, nc_round_up_128(plan.target_pos));
    const int mtp_copy_limit = plan.has_mtp
        ? (plan.is_live_end ? plan.target_mtp_pos : std::min(opts_.max_ctx, nc_round_up_128(plan.target_mtp_pos)))
        : 0;
    const int need_rows = std::max(trunk_copy_limit, mtp_copy_limit);

    if (!duo_discard_gdp_on_helper(slot, err)) return false;
    if (!impl_->ensure_kv_mapped_slot(sl, need_rows, cfg_, opts_, stats_, err)) return fail_clean();
    if (!impl_->ensure_kv_host_pinned_slot(slot, need_rows, err)) return fail_clean();

    for (auto& g : impl_->gpus) {
        if (cudaSetDevice(g.dev_id) != cudaSuccess || cudaStreamSynchronize(g.stream) != cudaSuccess) {
            err = "import_slot_state: stream sync failed";
            return fail_clean();
        }
    }

    const size_t slices = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
    const size_t tok_meta_row_b = slices * 4u * sizeof(uint16_t);
    const size_t grp_meta_b = slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM * sizeof(uint16_t);
    const size_t stage_b = (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                           (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg_.head_dim * sizeof(uint16_t);
    const size_t meta_b = (size_t)strata::kernels::KVARN_META_INTS * sizeof(int32_t);

    auto import_dc = [&](GpuCtx& g, DsaCache& dc, int layer_idx,
                         const std::vector<std::shared_ptr<const NcKvSegmentData>>& segs,
                         const std::vector<int>& seg_ends,
                         const NcDsaLayerTail& tail, int tail_begin, int tail_end,
                         int target_pos, int copy_limit) -> bool {
        if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "import_slot_state: cudaSetDevice failed"; return false; }
        if (dc.streamed) {
            nc_kv_stream_reset(dc.stream_map, g.stream);
            dc.prefill_scratch_rows = 0;
            dc.prefill_scratch_calls = 0;
            if (cudaStreamSynchronize(g.stream) != cudaSuccess) { err = "import_slot_state: stream reset sync failed"; return false; }
        }
        const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, dc.kv_type);
        const size_t idx_row_b = nc_idx_kv_row_bytes(cfg_.dsa_head_dim, dc.idx_kv_type);
        const bool is_kv = nc_kv_is_kvarn(dc.kv_type);
        const bool idx_kvarn5 = dc.idx_kv_type == NcIdxKvType::KVARN5;

        for (size_t si = 0; si < segs.size(); ++si) {
            const auto& seg = segs[si];
            if (!seg || layer_idx >= (int)seg->layers.size()) {
                err = "import_slot_state: missing segment layer";
                return false;
            }
            if (seg->row_begin >= copy_limit) break;
            const int ref_end = (si < seg_ends.size() && seg_ends[si] > 0) ? seg_ends[si] : seg->row_end;
            int copy_end = std::min(std::min(seg->row_end, ref_end), copy_limit);
            if (si + 1 < segs.size() && segs[si + 1]) {
                copy_end = std::min(copy_end, segs[si + 1]->row_begin);
            }
            if (copy_end <= seg->row_begin) continue;
            const size_t n_rows = (size_t)(copy_end - seg->row_begin);
            const auto& lseg = seg->layers[(size_t)layer_idx];
            if (lseg.k_codes.size() < n_rows * k_row_b ||
                lseg.v_codes.size() < n_rows * v_row_b ||
                lseg.idx_k.size() < n_rows * idx_row_b) {
                err = "import_slot_state: truncated segment data";
                return false;
            }
            if (dc.streamed) {
                uint8_t* hk = Impl::streamed_host_ptr(dc, dc.host_k_cache);
                uint8_t* hv = Impl::streamed_host_ptr(dc, dc.host_v_cache);
                if (!hk || !hv) { err = "import_slot_state: null streamed host ptr"; return false; }
                std::memcpy(hk + (size_t)seg->row_begin * k_row_b, lseg.k_codes.data(), n_rows * k_row_b);
                std::memcpy(hv + (size_t)seg->row_begin * v_row_b, lseg.v_codes.data(), n_rows * v_row_b);
            } else {
                uint8_t* dk = static_cast<uint8_t*>(dc.k_cache) + (size_t)seg->row_begin * k_row_b;
                uint8_t* dv = static_cast<uint8_t*>(dc.v_cache) + (size_t)seg->row_begin * v_row_b;
                if (!Impl::copy_h2d_staged(g, dk, lseg.k_codes.data(), n_rows * k_row_b, err)) return false;
                if (!Impl::copy_h2d_staged(g, dv, lseg.v_codes.data(), n_rows * v_row_b, err)) return false;
            }
            uint8_t* didx = static_cast<uint8_t*>(dc.idx_k_cache) + (size_t)seg->row_begin * idx_row_b;
            if (!Impl::copy_h2d_staged(g, didx, lseg.idx_k.data(), n_rows * idx_row_b, err)) return false;
            if (is_kv) {
                const size_t n_grps = (size_t)((copy_end - seg->row_begin) / strata::kernels::KVARN_GROUP);
                const size_t g0 = (size_t)(seg->row_begin / strata::kernels::KVARN_GROUP);
                if (lseg.tok_meta.size() < n_rows * tok_meta_row_b ||
                    lseg.grp_meta.size() < n_grps * grp_meta_b) {
                    err = "import_slot_state: truncated KVarN segment metadata";
                    return false;
                }
                if (dc.streamed) {
                    uint8_t* hm = Impl::streamed_host_ptr(dc, dc.kvarn.host_tok_meta);
                    if (!hm) { err = "import_slot_state: null streamed tok_meta ptr"; return false; }
                    std::memcpy(hm + (size_t)seg->row_begin * tok_meta_row_b, lseg.tok_meta.data(), n_rows * tok_meta_row_b);
                } else {
                    uint8_t* dm = reinterpret_cast<uint8_t*>(dc.kvarn.tok_meta) + (size_t)seg->row_begin * tok_meta_row_b;
                    if (!Impl::copy_h2d_staged(g, dm, lseg.tok_meta.data(), n_rows * tok_meta_row_b, err)) return false;
                }
                uint8_t* dg = reinterpret_cast<uint8_t*>(dc.kvarn.grp_meta) + g0 * grp_meta_b;
                if (!Impl::copy_h2d_staged(g, dg, lseg.grp_meta.data(), n_grps * grp_meta_b, err)) return false;
            }
        }

        const int t_copy_end = std::min(tail_end, target_pos);
        if (t_copy_end > tail_begin) {
            const size_t n_rows = (size_t)(t_copy_end - tail_begin);
            // KVarN-5: every full group up to the one target_pos falls in (the rewind below reads that one).
            const size_t idx_rows = idx_kvarn5
                ? (size_t)std::min((tail_end - tail_begin) / NC_IDX_KVARN5_GROUP * NC_IDX_KVARN5_GROUP,
                                   nc_round_up_128((int)n_rows))
                : n_rows;
            if (tail.idx_k.size() < idx_rows * idx_row_b) {
                err = "import_slot_state: truncated tail idx_k";
                return false;
            }
            uint8_t* didx = static_cast<uint8_t*>(dc.idx_k_cache) + (size_t)tail_begin * idx_row_b;
            if (!Impl::copy_h2d_staged(g, didx, tail.idx_k.data(), idx_rows * idx_row_b, err)) return false;
            if (!is_kv) {
                if (tail.k_rows.size() < n_rows * k_row_b || tail.v_rows.size() < n_rows * v_row_b) {
                    err = "import_slot_state: truncated tail K/V";
                    return false;
                }
                if (dc.streamed) {
                    uint8_t* hk = Impl::streamed_host_ptr(dc, dc.host_k_cache);
                    uint8_t* hv = Impl::streamed_host_ptr(dc, dc.host_v_cache);
                    if (!hk || !hv) { err = "import_slot_state: null streamed host ptr"; return false; }
                    std::memcpy(hk + (size_t)tail_begin * k_row_b, tail.k_rows.data(), n_rows * k_row_b);
                    std::memcpy(hv + (size_t)tail_begin * v_row_b, tail.v_rows.data(), n_rows * v_row_b);
                } else {
                    uint8_t* dk = static_cast<uint8_t*>(dc.k_cache) + (size_t)tail_begin * k_row_b;
                    uint8_t* dv = static_cast<uint8_t*>(dc.v_cache) + (size_t)tail_begin * v_row_b;
                    if (!Impl::copy_h2d_staged(g, dk, tail.k_rows.data(), n_rows * k_row_b, err)) return false;
                    if (!Impl::copy_h2d_staged(g, dv, tail.v_rows.data(), n_rows * v_row_b, err)) return false;
                }
            }
        }

        if (idx_kvarn5) {
            if (!dc.idx_kvarn5.active() || tail.idx_stage.size() != kIdxStageBytes ||
                tail.idx_meta.size() != (size_t)NC_IDX_KVARN5_META_INTS) {
                err = "import_slot_state: bad search index stage size";
                return false;
            }
            if (!Impl::copy_h2d_staged(g, dc.idx_kvarn5.stage, tail.idx_stage.data(), kIdxStageBytes, err)) return false;
            if (!Impl::copy_h2d_staged(g, dc.idx_kvarn5.meta, reinterpret_cast<const uint8_t*>(tail.idx_meta.data()),
                                       (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t), err)) return false;
            if (!plan.is_live_end) {
                if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "import_slot_state: cudaSetDevice failed"; return false; }
                nc_idx_kvarn5_rewind(dc.idx_kvarn5, target_pos, g.stream);
                cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("import_slot_state: nc_idx_kvarn5_rewind failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }

        if (is_kv) {
            if (tail.k_stage.size() != stage_b || tail.v_stage.size() != stage_b ||
                tail.meta.size() != (size_t)strata::kernels::KVARN_META_INTS) {
                err = "import_slot_state: bad KVarN stage size";
                return false;
            }
            if (!Impl::copy_h2d_staged(g, dc.kvarn.k_stage, tail.k_stage.data(), stage_b, err)) return false;
            if (!Impl::copy_h2d_staged(g, dc.kvarn.v_stage, tail.v_stage.data(), stage_b, err)) return false;
            if (!Impl::copy_h2d_staged(g, dc.kvarn.meta, reinterpret_cast<const uint8_t*>(tail.meta.data()), meta_b, err)) return false;
            if (!plan.is_live_end) {
                if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "import_slot_state: cudaSetDevice failed"; return false; }
                nc_kvarn_rewind(dc.kvarn, target_pos, g.stream);
                cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("import_slot_state: nc_kvarn_rewind failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        return true;
    };

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (bw.spec.mixer == MixerKind::GDP) {
            const auto& snap = plan.target_ckpt->gdp[(size_t)bw.spec.gdp_idx];
            if (snap.q_conv.size() != q_bytes || snap.k_conv.size() != k_bytes ||
                snap.v_conv.size() != v_bytes || snap.ssm.size() != s_bytes) {
                err = "import_slot_state: bad GDP snapshot size";
                return fail_clean();
            }
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            if (!Impl::copy_h2d_staged(g, gs.q_conv, snap.q_conv.data(), q_bytes, err)) return fail_clean();
            if (!Impl::copy_h2d_staged(g, gs.k_conv, snap.k_conv.data(), k_bytes, err)) return fail_clean();
            if (!Impl::copy_h2d_staged(g, gs.v_conv, snap.v_conv.data(), v_bytes, err)) return fail_clean();
            if (!Impl::copy_h2d_staged(g, gs.ssm,    snap.ssm.data(),    s_bytes, err)) return fail_clean();
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (!import_dc(g, dc, bw.spec.dsa_idx, plan.trunk_segs, plan.trunk_seg_ends,
                           plan.tail->dsa_layers[(size_t)bw.spec.dsa_idx],
                           plan.tail->trunk_tail_begin, plan.tail->trunk_pos,
                           plan.target_pos, trunk_copy_limit)) {
                return fail_clean();
            }
        }
    }

    auto& gl = impl_->gpus.back();
    if (impl_->mtp.loaded) {
        if (!import_dc(gl, sl.mtp_cache, 0, plan.mtp_segs, plan.mtp_seg_ends,
                       plan.tail->mtp_layer, plan.tail->mtp_tail_begin, plan.tail->mtp_pos,
                       plan.target_mtp_pos, mtp_copy_limit)) {
            return fail_clean();
        }
    }
    if (!Impl::copy_h2d_staged(gl, sl.d_saved_last_h,
                               reinterpret_cast<const uint8_t*>(plan.target_ckpt->saved_last_h.data()),
                               (size_t)cfg_.dim * 2, err)) {
        return fail_clean();
    }

    for (auto& g : impl_->gpus) {
        if (cudaSetDevice(g.dev_id) != cudaSuccess || cudaStreamSynchronize(g.stream) != cudaSuccess) {
            err = "import_slot_state: final sync failed";
            return fail_clean();
        }
    }

    sl.cur_pos = plan.target_pos;
    sl.mtp_pos = plan.has_mtp ? plan.target_mtp_pos : 0;
    sl.active_tokens = plan.target_ckpt->tokens;
    sl.prefix_kv.kv_tokens = plan.target_ckpt->tokens;
    if (plan.has_mtp) {
        sl.prefix_kv.mtp_kv_tokens = plan.target_ckpt->mtp_tokens;
    } else {
        sl.prefix_kv.mtp_kv_tokens.clear();
    }
    if (slot == 0) {
        cur_pos_ = sl.cur_pos;
        active_tokens_ = sl.active_tokens;
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;

    sl.checkpoints.clear();
    for (const auto& ec : plan.checkpoints) {
        if (!ec.data || ec.pos > plan.target_pos) continue;
        if (plan.has_mtp && ec.mtp_pos > plan.target_mtp_pos) continue;
        Impl::PrefixCheckpoint cp;
        cp.pos = ec.pos;
        cp.mtp_pos = ec.mtp_pos;
        cp.created_seq = ++sl.ckpt_seq_counter;
        cp.part_id = ec.part_id;
        cp.tokens = ec.data->tokens;
        cp.mtp_tokens = ec.data->mtp_tokens;
        cp.data = ec.data;
        sl.checkpoints.push_back(std::move(cp));
    }

    sl.chat_id = plan.chat_id;
    sl.saved_trunk_rows = plan.saved_trunk_rows;
    sl.saved_trunk_segs = plan.saved_trunk_segs;
    sl.saved_mtp_rows = plan.saved_mtp_rows;
    sl.saved_mtp_segs = plan.saved_mtp_segs;
    sl.clamp_saved_trunk(plan.target_pos);
    if (plan.has_mtp) sl.clamp_saved_mtp(plan.target_mtp_pos);
    return true;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(0, token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_tokens_scored(const int* token_ids, int T,
                                     int score_begin, int score_end,
                                     const std::function<bool(int pos, const float* logits, int vocab_size)>& cb,
                                     std::string& err) {
    if (opts_.max_chunk == 1) {  // --chunk 1 scores the path chats are written with, two-card steps included
        const uint64_t duo0 = stats_.duo_steps;
        std::vector<float> logits;
        for (int i = 0; i < T; ++i) {
            const bool scored = i >= score_begin && i < score_end;
            if (!forward_input_impl(0, token_ids + i, nullptr, 1, scored, scored ? &logits : nullptr, nullptr, err)) return false;
            if (scored && !cb(i, logits.data(), cfg_.vocab_size)) return false;
        }
        std::fprintf(stderr, "[kld] %llu of %d tokens ran on two cards at once\n",
                     (unsigned long long)(stats_.duo_steps - duo0), T);
        return true;
    }
    return forward_input_impl(0, token_ids, nullptr, T, false, nullptr, nullptr, err, score_begin, score_end, cb);
}

bool NcEngine::forward_tokens_slot(int slot, const int* token_ids, int T,
                                   bool need_full_logits,
                                   std::vector<float>* out_last_logits,
                                   int* out_greedy_id,
                                   std::string& err) {
    return forward_input_impl(slot, token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    return forward_and_sample_slot(0, token_ids, T, temp, top_p, min_p, top_k, rng_seed, out_id, err);
}

static int nc_sample_cands_seeded(std::vector<std::pair<float, int>>& cands,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed) {
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) return cands.empty() ? 0 : cands[0].second;
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].second;
    }
    return cands.back().second;
}

bool NcEngine::forward_and_sample_slot(int slot, const int* token_ids, int T,
                                       float temp, float top_p, float min_p, int top_k,
                                       uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens_slot(slot, token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens_slot(slot, token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    *out_id = nc_sample_cands_seeded(cands, temp, top_p, min_p, top_k, rng_seed);
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err,
                                       const int* token_ids) {
    return forward_input_impl(0, token_ids, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_embeddings_bf16_slot(int slot, const uint16_t* emb_bf16, int T,
                                            bool need_full_logits,
                                            std::vector<float>* out_last_logits,
                                            int* out_greedy_id,
                                            std::string& err,
                                            const int* token_ids) {
    return forward_input_impl(slot, token_ids, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

namespace {
std::atomic<uint64_t> g_nonpipe_gpu_filter_hits{0};

bool nc_gpu_filter_enabled() noexcept {
    const char* v = std::getenv("STRATA_NC_GPU_FILTER");
    return !(v && v[0] == '0' && v[1] == '\0');
}

bool nc_wants_gpu_filter(bool need_full_logits,
                         const std::vector<std::pair<float, int>>* out_filtered_cands,
                         const int* out_greedy_id,
                         float sample_temp, float sample_min_p) noexcept {
    return nc_gpu_filter_enabled() && need_full_logits && out_filtered_cands != nullptr &&
           out_greedy_id == nullptr && sample_temp > 0.0f && sample_min_p > 0.0f && sample_min_p < 1.0f;
}

bool nc_item_wants_gpu_filter(const NcBatchItem& it) noexcept {
    return nc_wants_gpu_filter(it.need_full_logits, it.out_filtered_cands, it.out_greedy_id,
                               it.sample_temp, it.sample_min_p);
}

bool nc_readout_gpu_filter_1row(float* d_logits, float* d_cand_max, int32_t* d_cand_cnt,
                                float* d_cand_val, int32_t* d_cand_id, cudaStream_t stream,
                                int vocab_size, float sample_temp, float sample_min_p,
                                std::vector<float>* out_last_logits,
                                std::vector<std::pair<float, int>>* out_filtered_cands,
                                std::string& err) {
    constexpr int kMaxCand = 1024;
    nc_filter_logits_f32(d_logits, vocab_size, sample_temp, sample_min_p,
                         d_cand_max, d_cand_cnt, d_cand_val, d_cand_id, kMaxCand, stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (cnt > 0 && cnt <= kMaxCand) {
        g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
        std::vector<float> h_val((size_t)cnt);
        std::vector<int32_t> h_id((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(h_val.data(), d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(h_id.data(), d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        out_filtered_cands->resize((size_t)cnt);
        for (int32_t k = 0; k < cnt; ++k) {
            (*out_filtered_cands)[(size_t)k] = {h_val[(size_t)k], (int)h_id[(size_t)k]};
        }
    } else {
        out_filtered_cands->clear();
        if (out_last_logits) {
            out_last_logits->resize((size_t)vocab_size);
            NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), d_logits,
                                          (size_t)vocab_size * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    return true;
}
}  // namespace

uint64_t nc_nonpipe_gpu_filter_hits() noexcept {
    return g_nonpipe_gpu_filter_hits.load(std::memory_order_relaxed);
}

bool NcEngine::forward_input_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err,
                                  int score_begin,
                                  int score_end,
                                  const std::function<bool(int pos, const float* logits, int vocab_size)>& logits_cb,
                                  float sample_temp,
                                  float sample_min_p,
                                  std::vector<std::pair<float, int>>* out_filtered_cands) {
    if (out_filtered_cands) out_filtered_cands->clear();
    if (T <= 0) return true;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "forward_input_impl: invalid slot " + std::to_string(slot);
        return false;
    }
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    impl_->drain_df2_pending(slot);
    auto& sl = impl_->slots[(size_t)slot];
    if (sl.cur_pos + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(sl.cur_pos) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const int need_host_rows = std::max(
        sl.cur_pos + T,
        (!emb_bf16 && token_ids && impl_->mtp.loaded) ? std::min(opts_.max_ctx, sl.mtp_pos + T) : 0);
    if (!impl_->ensure_kv_host_pinned_slot(slot, need_host_rows, err)) return false;

    if (impl_->pipe.eligible) {
        retire_all_pipe_pending();  // pipe.d_logits[0] aliases g1.d_logits
    }
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    const bool want_score = (logits_cb && score_end > score_begin);
    bool pipe_busy = false;
    if (impl_->pipe.eligible) {
        pipe_busy = impl_->pipe.s0_launched || impl_->pipe.s1_launched;
        if (!pipe_busy) {
            for (uint8_t hs : impl_->pipe.slot_half_stepped) {
                if (hs != 0) { pipe_busy = true; break; }
            }
        }
    }
    if (impl_->duo.eligible && !sl.duo_disabled_for_slot && !pipe_busy &&
        impl_->duo.last_step_slot == slot &&
        T >= 1 && T <= Impl::DuoState::kMaxT && !do_dump && !want_score &&
        (!impl_->record_gdp_hist || impl_->duo.has_gdp_hist)) {
        return forward_duo_impl(slot, token_ids, emb_bf16, T,
                                need_full_logits, out_last_logits, out_greedy_id, err,
                                sample_temp, sample_min_p, out_filtered_cands);
    }
    if (!duo_bring_gdp_home(slot, err)) return false;
    if (impl_->pipe.eligible && !impl_->record_gdp_hist && !do_dump && !want_score &&
        T > std::max(8, impl_->pipe.pf_piece_rows)) {
        return forward_input_pipelined(slot, token_ids, emb_bf16, T,
                                       need_full_logits, out_last_logits, out_greedy_id, err,
                                       sample_temp, sample_min_p, out_filtered_cands);
    }
    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped_slot(sl, sl.cur_pos + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        sl.prefix_kv.on_trunk_write(sl.cur_pos, token_ids ? (token_ids + done) : nullptr,
                                    chunk, sl.checkpoints);
        sl.clamp_saved_trunk(sl.cur_pos);

        impl_->sync_emb_stage();
        if (emb_bf16) {
            std::memcpy(impl_->h_emb_stage[0], emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        } else {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage[0]);
        }
        auto& g0 = impl_->gpus[0];
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        const bool pb = cfg_.is_gguf;
        const bool dec_q8 = (chunk <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);
#if defined(STRATA_USE_HIP)
        const bool use_coalesced_graphs = false;
#else
        const int max_graph_chunk = (impl_->df2_want && n_gpus == 1) ? Impl::DuoState::kMaxT : 6;
        const bool use_coalesced_graphs = impl_->seg_graphs_on && chunk <= max_graph_chunk && !do_dump;
#endif
        const bool capture_taps = (n_gpus == 1) && impl_->df2_single_taps_on &&
                                  (impl_->d_df2_single_taps != nullptr) &&
                                  (impl_->df2_n_taps > 0) &&
                                  (T <= Impl::DuoState::kMaxT) &&
                                  (chunk == T);
        const size_t single_tap_stride = capture_taps ? ((size_t)impl_->df2_n_taps * (size_t)H) : 0u;
        auto emit_single_block_tap = [&](int blk, const __nv_bfloat16* d_src, cudaStream_t st) {
            if (!capture_taps) return;
            for (int ti = 0; ti < (int)impl_->df2_tap_blocks.size(); ++ti) {
                if (impl_->df2_tap_blocks[(size_t)ti] == blk) {
                    nc_bf16_to_f32_strided(d_src,
                                           impl_->d_df2_single_taps + (size_t)ti * (size_t)H,
                                           chunk, H, single_tap_stride, st);
                    break;
                }
            }
        };
        auto emit_single_final_tap = [&](const __nv_bfloat16* d_src, cudaStream_t st) {
            if (!capture_taps) return;
            nc_bf16_to_f32_strided(d_src,
                                   impl_->d_df2_single_taps + (size_t)(impl_->df2_n_taps - 1) * (size_t)H,
                                   chunk, H, single_tap_stride, st);
        };
        const bool want_gpu_filter = is_last_chunk && nc_wants_gpu_filter(need_full_logits, out_filtered_cands, out_greedy_id, sample_temp, sample_min_p);
        uint8_t* head_q8 = (chunk <= NC_KQUANT_GEMV_MAX_M && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        const bool fold_readout = use_coalesced_graphs && is_last_chunk && !want_score && !impl_->mtp.loaded;
        const uint32_t readout_tail_mode = !fold_readout ? 0u
            : (!need_full_logits && out_greedy_id != nullptr && !want_gpu_filter) ? 3u
            : (need_full_logits || out_greedy_id != nullptr) ? 2u : 1u;
        bool readout_done = false;
        bool argmax_done = false;

        if (!use_coalesced_graphs) {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[0],
                                          (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
            impl_->mark_emb_stage_in_flight(g0);
            {
                // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
                // here so the launch check below only sees this launch.
                const cudaError_t stale = cudaGetLastError();
                if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                    std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
            }
            nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
            {
                cudaError_t ke = cudaGetLastError();
                if (ke == cudaErrorNoKernelImageForDevice) {
                    err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                          ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                          std::to_string(g0.sm_version);
                    return false;
                } else if (ke != cudaSuccess) {
                    err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                    return false;
                }
            }

            if (do_dump && done == 0) {
                std::filesystem::create_directories(opts_.dump_taps_dir);
                impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
            }
        }

        const size_t max_slot_graphs = std::max<size_t>(256, impl_->blocks.size() * 12);
        auto make_seg_key = [&](uint32_t start_kind, int start_b, bool sparse_active, bool wo_q8_on,
                                uint32_t tail_mode, bool head_q8_on) -> uint64_t {
            return (uint64_t)(start_kind & 3u)
                 | ((uint64_t)(uint32_t)(start_b & 0xFFFu) << 2)
                 | ((uint64_t)(uint32_t)(chunk & 0xFu) << 14)
                 | ((uint64_t)(impl_->record_gdp_hist ? 1u : 0u) << 18)
                 | ((uint64_t)(dec_q8 ? 1u : 0u) << 19)
                 | ((uint64_t)(sparse_active ? 1u : 0u) << 20)
                 | ((uint64_t)(wo_q8_on ? 1u : 0u) << 21)
                 | ((uint64_t)(tail_mode & 7u) << 22)
                 | ((uint64_t)(head_q8_on ? 1u : 0u) << 25)
                 | ((uint64_t)(capture_taps ? 1u : 0u) << 26);
        };

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                if (!impl_->pass_streams_to_card(gi, (size_t)chunk * R * H * sizeof(float), err)) return false;
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];

            if (!use_coalesced_graphs) {
                for (int b = b0; b < b1; ++b) {
                    auto& bw = impl_->blocks[(size_t)b];
                    const auto& spec = bw.spec;
                    Impl::MoeDispatchPlan moe_plan;

                    const bool use_gpu_route = (spec.ffn == FfnKind::MOE) && impl_->can_gpu_route(bw.moe, cfg_, chunk, false);
                    // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                    auto pre_dispatch = [&]() {
                        if (spec.ffn == FfnKind::MOE) {
                            uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                             ? g.d_act_q8 : nullptr;
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                            if (use_gpu_route) {
                                impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8, stats_, opts_.promote_thresh);
                            } else {
                                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                            }
                        }

                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                             bw.attn_norm, g.d_normed,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                        emit_single_block_tap(b, g.d_normed, g.stream);
                        if (spec.mixer == MixerKind::GDP) {
                            impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)spec.gdp_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                        } else {
                            impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, sl.cur_pos, chunk, attn_q8);
                        }

                        if (spec.ffn == FfnKind::DENSE) {
                            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                            nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                                       cfg_.wide_max_forget,
                                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                                       chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                            uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                            nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        } else if (spec.ffn == FfnKind::MOE) {
                            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                            nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                                       cfg_.wide_max_forget,
                                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                                       chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                            impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                        } else {
                            nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        }
                    };
                    pre_dispatch();

                    if (spec.ffn == FfnKind::MOE) {
                        if (use_gpu_route) {
                            impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, chunk);
                        } else {
                            impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                         opts_.shortcut_overlap, opts_.promote_thresh,
                                                         stats_, moe_plan);
                            if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan, &err)) return false;
                        }
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }

                    if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                        char fn[256];
                        std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                        impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                    }
                }
                continue;
            }

            // Coalesced CUDA graph path (chunk <= 6): each graph joins the previous MoE tail (or embed H2D / DSA post),
            // any intervening Dense GDP blocks, and the next block up to its MoE router wait or DSA core.
            struct PendingWideWrite {
                const __nv_bfloat16* upd = nullptr;
                const __nv_bfloat16* extra = nullptr;
                const float* d_write_logit = nullptr;
                const float* d_ret_logit = nullptr;
            };
            PendingWideWrite pending_ww;
            auto emit_wide_read = [&](const float* d_read_logit, const __nv_bfloat16* norm_w,
                                      __nv_bfloat16* out, uint8_t* out_q8) {
                if (pending_ww.upd != nullptr) {
                    nc_wide_write_read_rmsnorm(g.d_streams, pending_ww.upd, pending_ww.extra,
                                               pending_ww.d_write_logit, pending_ww.d_ret_logit,
                                               cfg_.wide_max_forget,
                                               d_read_logit, norm_w, out,
                                               chunk, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                    pending_ww.upd = nullptr;
                } else {
                    nc_wide_read_rmsnorm(g.d_streams, d_read_logit, norm_w, out,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                }
            };
            auto flush_pending_ww = [&]() {
                if (pending_ww.upd != nullptr) {
                    nc_wide_write(g.d_streams, pending_ww.upd, pending_ww.extra,
                                  pending_ww.d_write_logit, pending_ww.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    pending_ww.upd = nullptr;
                }
            };
            auto emit_dense_ffn = [&](const BlockWeights& bw) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                emit_wide_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                pending_ww = {g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
            };
            auto emit_shared_ffn = [&](const BlockWeights& bw) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                emit_wide_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
            };
            auto emit_moe_router = [&](BlockWeights& bw) {
                uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                 ? g.d_act_q8 : nullptr;
                emit_wide_read(bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut, sc_q8);
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
            };
            auto emit_closing_readout = [&](uint32_t tmode) {
                if (tmode == 0u) return;
                emit_wide_read(g.d_readout_logit, g.d_final_norm_w, g.d_final_h, head_q8);
                emit_single_final_tap(g.d_final_h, g.stream);
                const __nv_bfloat16* lh = g.d_final_h + (size_t)(chunk - 1) * H;
                cudaMemcpyAsync(sl.d_saved_last_h, lh, (size_t)H * 2, cudaMemcpyDeviceToDevice, g.stream);
                if (tmode >= 2u) {
                    nc_linear_f32(g.cublas, lh, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream,
                                  (chunk == 1) ? head_q8 : nullptr, g.d_act_q8, g.fp8_deq_elems);
                }
                if (tmode == 3u) {
                    nc_argmax_f32(g.d_logits, cfg_.vocab_size, g.d_argmax_id, g.d_argmax_val, g.stream);
                }
            };

            // State machine across [b0, b1):
            //   start_kind 0: start of GPU (embed H2D on GPU 0), advance from cur_b = b0
            //   start_kind 1: pending MoE tail of cur_b - 1, then advance from cur_b
            //   start_kind 2: pending DSA post of cur_b (finishes cur_b, and if Dense advances from cur_b + 1)
            uint32_t start_kind = 0u;
            int cur_b = b0;
            bool cur_wo_q8 = false;
            bool first_seg_on_g0 = (gi == 0);
            while (cur_b < b1 || start_kind == 1u || (gi == n_gpus - 1 && fold_readout && !readout_done)) {
                const int start_b = (start_kind == 1u) ? (cur_b - 1) : cur_b;
                // Find the next stop boundary starting from scan_b.
                int stop_b = b1;
                bool stop_is_dsa_core = false;
                bool stop_is_moe_wait = false;
                if (start_kind == 2u && impl_->blocks[(size_t)cur_b].spec.ffn == FfnKind::MOE) {
                    stop_b = cur_b;
                    stop_is_moe_wait = true;
                } else {
                    int scan_b = (start_kind == 2u) ? (cur_b + 1) : cur_b;
                    for (int kb = scan_b; kb < b1; ++kb) {
                        const auto& ks = impl_->blocks[(size_t)kb].spec;
                        if (ks.mixer == MixerKind::DSA_MQA) {
                            stop_b = kb;
                            stop_is_dsa_core = true;
                            break;
                        }
                        if (ks.ffn == FfnKind::MOE) {
                            stop_b = kb;
                            stop_is_moe_wait = true;
                            break;
                        }
                    }
                }
                const bool reaches_gpu_end = (!stop_is_dsa_core && !stop_is_moe_wait);
                const uint32_t seg_tail_mode = (reaches_gpu_end && gi == n_gpus - 1) ? readout_tail_mode : 0u;
                const bool seg_sparse = stop_is_dsa_core && (sl.cur_pos + chunk > cfg_.dsa_topk);
                const bool seg_wo_q8 = (start_kind == 2u) ? cur_wo_q8 : false;

                // Commit pending LRU promotions before capturing/replaying any graph that calls queue_moe_router.
                if (stop_b < b1 && !(start_kind == 2u && stop_b == cur_b)) {
                    auto& sbw = impl_->blocks[(size_t)stop_b];
                    if (sbw.spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(sbw.moe, g.stream);
                }

                const uint64_t key = make_seg_key(start_kind, start_b, seg_sparse, seg_wo_q8,
                                                  seg_tail_mode, seg_tail_mode > 0u && head_q8 != nullptr);
                auto seg_body = [&]() {
                    if (first_seg_on_g0) {
                        cudaMemcpyAsync(g.d_emb_in, impl_->h_emb_stage[0],
                                        (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g.stream);
                        nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, chunk, H, R, g.stream);
                    }
                    pending_ww.upd = nullptr;
                    int kb = cur_b;
                    if (start_kind == 1u) {
                        auto& pbw = impl_->blocks[(size_t)(cur_b - 1)];
                        impl_->finish_moe_tail(g, pbw.moe, cfg_, g.d_routed_out, chunk);
                        pending_ww = {g.d_routed_out, g.d_shared_out,
                                      pbw.ffn_conn.d_write_logit, pbw.ffn_conn.d_ret_logit};
                    } else if (start_kind == 2u) {
                        auto& dbw = impl_->blocks[(size_t)cur_b];
                        impl_->run_dsa_mixer_post(g, dbw.dsa, g.d_mixer_out, chunk, seg_wo_q8);
                        pending_ww = {g.d_mixer_out, nullptr,
                                      dbw.attn_conn.d_write_logit, dbw.attn_conn.d_ret_logit};
                        if (dbw.spec.ffn == FfnKind::MOE) {
                            emit_shared_ffn(dbw);
                            flush_pending_ww();
                            return;
                        }
                        if (dbw.spec.ffn == FfnKind::DENSE) emit_dense_ffn(dbw);
                        kb = cur_b + 1;
                    }
                    for (; kb < stop_b; ++kb) {
                        auto& bw = impl_->blocks[(size_t)kb];
                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        emit_wide_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
                        emit_single_block_tap(kb, g.d_normed, g.stream);
                        impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)bw.spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                        pending_ww = {g.d_mixer_out, nullptr,
                                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
                        if (bw.spec.ffn == FfnKind::DENSE) emit_dense_ffn(bw);  // mixer-only blocks have no FFN
                    }
                    if (stop_b < b1) {
                        auto& bw = impl_->blocks[(size_t)stop_b];
                        if (bw.spec.ffn == FfnKind::MOE) emit_moe_router(bw);
                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        emit_wide_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
                        emit_single_block_tap(stop_b, g.d_normed, g.stream);
                        if (stop_is_dsa_core) {
                            impl_->run_dsa_mixer_pre(g, bw.dsa, cfg_, g.d_normed, chunk, seg_sparse, attn_q8);
                        } else {
                            impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)bw.spec.gdp_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                            pending_ww = {g.d_mixer_out, nullptr,
                                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
                            emit_shared_ffn(bw);
                        }
                    } else if (seg_tail_mode > 0u) {
                        emit_closing_readout(seg_tail_mode);
                    }
                    flush_pending_ww();
                };

                if (!impl_->run_graph_cached(g, sl.seg_graphs[(size_t)gi], sl.seg_graph_bad[(size_t)gi],
                                             max_slot_graphs, key, seg_body, stats_, err)) {
                    for (int gk = 0; gk <= gi; ++gk) {  // work of earlier segments still uses shared buffers
                        auto& gs = impl_->gpus[(size_t)gk];
                        if (gs.copy_stream) cudaStreamSynchronize(gs.copy_stream);
                        if (gs.stream) cudaStreamSynchronize(gs.stream);
                    }
                    return false;
                }
                if (first_seg_on_g0) {
                    impl_->mark_emb_stage_in_flight(g);
                    first_seg_on_g0 = false;
                }

                if (stop_is_dsa_core) {
                    auto& bw = impl_->blocks[(size_t)stop_b];
                    auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                    const bool wo_q8 = Impl::dsa_wo_q8_on(bw.dsa, dc, cfg_, sl.cur_pos, chunk, seg_sparse);
                    impl_->run_dsa_mixer_core(g, bw.dsa, dc, cfg_, sl.cur_pos, chunk, seg_sparse, wo_q8);
                    start_kind = 2u;
                    cur_b = stop_b;
                    cur_wo_q8 = wo_q8;
                } else if (stop_is_moe_wait) {
                    auto& bw = impl_->blocks[(size_t)stop_b];
                    Impl::MoeDispatchPlan moe_plan;
                    const bool use_exp_graph = (chunk == 1);
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan, use_exp_graph);
                    if (!impl_->finish_moe_experts(g, bw.moe, cfg_, chunk, stats_, moe_plan,
                                                   stop_b, use_exp_graph, &err)) {
                        return false;
                    }
                    start_kind = 1u;
                    cur_b = stop_b + 1;
                } else {
                    if (seg_tail_mode > 0u) {
                        readout_done = true;
                        argmax_done = (seg_tail_mode == 3u);
                    }
                    break;
                }
            }
        }

        const bool had_prev = (sl.cur_pos > 0);
        sl.cur_pos += chunk;
        if (slot == 0) cur_pos_ = sl.cur_pos;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        if (!readout_done) {
            nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                                 gl.d_final_norm_w, gl.d_final_h,
                                 chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
            emit_single_final_tap(gl.d_final_h, gl.stream);

            // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
            // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
            if (!emb_bf16 && token_ids && impl_->mtp.loaded) {
                if ((done > 0 || had_prev) && sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, token_ids[done], sl.d_saved_last_h,
                                             nullptr, opts_.shortcut_overlap, 0, stats_);
                }
                if (chunk > 1) {
                    int mtp_batch = std::min(chunk - 1, opts_.max_ctx - sl.mtp_pos);
                    if (mtp_batch > 0) {
                        impl_->run_mtp_batch_slot(sl, gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                                  mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                    }
                }
            }

            // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
            cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }

        if (logits_cb && score_end > score_begin) {
            const int c_start = std::max(done, score_begin);
            const int c_end   = std::min(done + chunk, score_end);
            if (c_end > c_start) {
                const int cap = std::max(1, gl.logits_cap);
                std::vector<float> h_logits((size_t)cap * cfg_.vocab_size);
                for (int p = c_start; p < c_end; p += cap) {
                    const int b = std::min(cap, c_end - p);
                    const int local_off = p - done;
                    nc_linear_f32(gl.cublas,
                                  gl.d_final_h + (size_t)local_off * H,
                                  gl.output_w, gl.d_logits, b,
                                  gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), gl.d_logits,
                                                  (size_t)b * cfg_.vocab_size * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    for (int bi = 0; bi < b; ++bi) {
                        if (!logits_cb(p + bi, h_logits.data() + (size_t)bi * cfg_.vocab_size, cfg_.vocab_size)) {
                            err = "forward_tokens_scored: callback aborted";
                            return false;
                        }
                    }
                }
            }
        }

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            const int tk = token_ids ? token_ids[done - chunk + ci] : -1;
            sl.active_tokens.push_back(tk);
            if (slot == 0) active_tokens_.push_back(tk);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (!readout_done && (need_full_logits || out_greedy_id != nullptr)) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (want_gpu_filter) {
                if (!nc_readout_gpu_filter_1row(gl.d_logits, gl.d_cand_max, gl.d_cand_cnt,
                                                gl.d_cand_val, gl.d_cand_id, gl.stream,
                                                cfg_.vocab_size, sample_temp, sample_min_p,
                                                out_last_logits, out_filtered_cands, err)) {
                    return false;
                }
            } else if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                if (!argmax_done) {
                    nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            if (!impl_->defer_final_sync) {
                impl_->drain_all_pending_route_ids(stats_);
            }
        }
    }
    route_guard.dismiss();
    impl_->duo.last_step_slot = slot;
    return true;
}

bool NcEngine::forward_batch(const std::vector<NcBatchItem>& items, std::string& err) {
    return forward_batch_impl(items, false, err);
}

bool NcEngine::forward_batch_impl(const std::vector<NcBatchItem>& items,
                                  bool suppress_mtp_catchup,
                                  std::string& err) {
    if (items.empty()) return true;
    if (impl_) impl_->drain_df2_pending();
    for (const auto& it : items) {
        if (it.out_filtered_cands) it.out_filtered_cands->clear();
    }
    if (items.size() == 1 && !suppress_mtp_catchup && items[0].num_emb_spans == 0) {
        const auto& it = items[0];
        if (it.out_sampled_id && !it.emb_bf16 && it.token_ids) {
            return forward_and_sample_slot(it.slot, it.token_ids, it.count,
                                           it.sample_temp, it.sample_top_p, it.sample_min_p, it.sample_top_k,
                                           it.sample_rng_seed, it.out_sampled_id, err);
        }
        if (!it.out_sampled_id) {
            return forward_input_impl(it.slot, it.token_ids, it.emb_bf16, it.count,
                                      it.need_full_logits, it.out_last_logits, it.out_greedy_id, err,
                                      0, 0, {}, it.sample_temp, it.sample_min_p, it.out_filtered_cands);
        }
    }

    for (const auto& it : items) {
        if (!duo_bring_gdp_home(it.slot, err)) return false;
    }
    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();

    std::vector<int> slot_ids;
    std::vector<int> row_offs;
    std::vector<int> row_cnts;
    std::vector<bool> had_prev_vec;
    slot_ids.reserve(items.size());
    row_offs.reserve(items.size());
    row_cnts.reserve(items.size());
    had_prev_vec.reserve(items.size());

    int T_total = 0;
    for (const auto& it : items) {
        if (it.slot < 0 || it.slot >= (int)impl_->slots.size()) {
            err = "forward_batch: invalid slot " + std::to_string(it.slot);
            return false;
        }
        if (it.count <= 0) {
            err = "forward_batch: item count must be > 0";
            return false;
        }
        if (it.num_emb_spans < 0 || (it.num_emb_spans > 0 && !it.emb_spans)) {
            err = "forward_batch: invalid emb_spans";
            return false;
        }
        if (it.num_emb_spans > 0 && it.emb_bf16) {
            err = "forward_batch: cannot set both emb_bf16 and emb_spans";
            return false;
        }
        if (it.num_emb_spans > 0) {
            int prev_end = 0;
            int covered = 0;
            for (int si = 0; si < it.num_emb_spans; ++si) {
                const auto& sp = it.emb_spans[si];
                if (sp.row_off < prev_end || sp.count <= 0 || sp.row_off + sp.count > it.count || !sp.emb_bf16) {
                    err = "forward_batch: invalid or overlapping emb_span";
                    return false;
                }
                prev_end = sp.row_off + sp.count;
                covered += sp.count;
            }
            if (covered < it.count && !it.token_ids) {
                err = "forward_batch: token_ids required for non-image rows when using emb_spans";
                return false;
            }
        } else if (!it.token_ids && !it.emb_bf16) {
            err = "forward_batch: both token_ids and emb_bf16 are null";
            return false;
        }
        auto& sl = impl_->slots[(size_t)it.slot];
        if (sl.cur_pos + it.count > opts_.max_ctx) {
            err = "context overflow on slot " + std::to_string(it.slot) +
                  ": pos=" + std::to_string(sl.cur_pos) + " + T=" + std::to_string(it.count) +
                  " > max_ctx=" + std::to_string(opts_.max_ctx);
            return false;
        }
        slot_ids.push_back(it.slot);
        row_offs.push_back(T_total);
        row_cnts.push_back(it.count);
        had_prev_vec.push_back(sl.cur_pos > 0);
        T_total += it.count;
    }

    if (T_total > opts_.max_chunk) {
        err = "forward_batch: total tokens (" + std::to_string(T_total) +
              ") exceeds max_chunk (" + std::to_string(opts_.max_chunk) + ")";
        return false;
    }

    // Ensure per-slot lazy host KV chunks before mutating prefix KV trackers or queueing GPU work
    std::vector<Impl::KvPinSnapshot> kv_pin_snaps;
    if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
        kv_pin_snaps.reserve(items.size());
    }
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        const auto& sl = impl_->slots[(size_t)it.slot];
        const bool has_emb = (it.emb_bf16 != nullptr || it.num_emb_spans > 0);
        const int need_host_rows = std::max(
            sl.cur_pos + it.count,
            (!suppress_mtp_catchup && !has_emb && it.token_ids && impl_->mtp.loaded)
                ? std::min(opts_.max_ctx, sl.mtp_pos + it.count) : 0);
        Impl::KvPinSnapshot snap;
        if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
            snap = impl_->snapshot_kv_host_pinned_slot(it.slot);
        }
        if (!impl_->ensure_kv_host_pinned_slot(it.slot, need_host_rows, err)) {
            for (size_t j = kv_pin_snaps.size(); j > 0; --j) {
                impl_->restore_kv_host_pinned_slot(kv_pin_snaps[j - 1]);
            }
            return false;
        }
        if (snap.slot_idx >= 0) kv_pin_snaps.push_back(std::move(snap));
    }

    if (impl_->pipe.eligible) {
        retire_all_pipe_pending();  // pipe.d_logits[0] aliases g1.d_logits
    }
    // Ensure per-slot elastic VMM mappings, update prefix KV trackers, and stage embeddings
    impl_->sync_emb_stage();
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        auto& sl = impl_->slots[(size_t)it.slot];
        if (!impl_->ensure_kv_mapped_slot(sl, sl.cur_pos + it.count, cfg_, opts_, stats_, err)) return false;
        sl.prefix_kv.on_trunk_write(sl.cur_pos, it.token_ids, it.count, sl.checkpoints);
        sl.clamp_saved_trunk(sl.cur_pos);
        uint16_t* dst = impl_->h_emb_stage[0] + (size_t)row_offs[i] * H;
        if (it.emb_bf16) {
            std::memcpy(dst, it.emb_bf16, (size_t)it.count * H * sizeof(uint16_t));
        } else if (it.num_emb_spans > 0) {
            int cur = 0;
            for (int si = 0; si < it.num_emb_spans; ++si) {
                const auto& sp = it.emb_spans[si];
                if (sp.row_off > cur) {
                    impl_->stage_token_embeddings(it.token_ids + cur, sp.row_off - cur, H, cfg_.vocab_size,
                                                  dst + (size_t)cur * H);
                }
                std::memcpy(dst + (size_t)sp.row_off * H, sp.emb_bf16, (size_t)sp.count * H * sizeof(uint16_t));
                cur = sp.row_off + sp.count;
            }
            if (cur < it.count) {
                impl_->stage_token_embeddings(it.token_ids + cur, it.count - cur, H, cfg_.vocab_size,
                                              dst + (size_t)cur * H);
            }
        } else {
            impl_->stage_token_embeddings(it.token_ids, it.count, H, cfg_.vocab_size, dst);
        }
    }

    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[0],
                                  (size_t)T_total * H * 2, cudaMemcpyHostToDevice, g0.stream));
    impl_->mark_emb_stage_in_flight(g0);
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, T_total, H, R, g0.stream);
    {
        cudaError_t ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            err = std::string("forward_batch CUDA launch error: ") + cudaGetErrorString(ke);
            return false;
        }
    }

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

        if (gi > 0) {
            if (!impl_->pass_streams_to_card(gi, (size_t)T_total * R * H * sizeof(float), err)) return false;
        }

        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        const bool pb = cfg_.is_gguf;
        const bool dec_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);

        for (int b = b0; b < b1; ++b) {
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;

            const bool use_gpu_route = (spec.ffn == FfnKind::MOE) && impl_->can_gpu_route(bw.moe, cfg_, T_total, false);
            if (spec.ffn == FfnKind::MOE) {
                uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                 ? g.d_act_q8 : nullptr;
                nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                     bw.moe.shortcut_pre_norm, g.d_shortcut,
                                     T_total, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                if (use_gpu_route) {
                    impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8, stats_, opts_.promote_thresh);
                } else {
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8);
                }
            }

            uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                 bw.attn_norm, g.d_normed,
                                 T_total, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_batch(g, bw.gdp, spec.gdp_idx, slot_ids, row_offs, row_cnts,
                                           cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
            } else {
                impl_->run_dsa_mixer_batch(g, bw.dsa, spec.dsa_idx, false, slot_ids, row_offs, row_cnts,
                                           cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
            }

            if (spec.ffn == FfnKind::DENSE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                           bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                           cfg_.wide_max_forget,
                                           bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                           T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T_total, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T_total * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_total, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            } else if (spec.ffn == FfnKind::MOE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                           bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                           cfg_.wide_max_forget,
                                           bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                           T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, T_total, ffn_q8);
                if (use_gpu_route) {
                    impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, T_total);
                } else {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, T_total,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, T_total, stats_, moe_plan, &err)) return false;
                }
                nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            } else {
                nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                              bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            }
        }
    }

    auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                         gl.d_final_norm_w, gl.d_final_h,
                         T_total, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, nullptr);

    // Update per-slot positions, active tokens, optional MTP KV catchup, and saved_last_h
    std::vector<size_t> logit_items;
    logit_items.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        auto& sl = impl_->slots[(size_t)it.slot];
        sl.cur_pos += it.count;
        if (it.slot == 0) cur_pos_ = sl.cur_pos;

        const bool has_emb = (it.emb_bf16 != nullptr || it.num_emb_spans > 0);
        if (!suppress_mtp_catchup && !has_emb && it.token_ids && impl_->mtp.loaded) {
            if (had_prev_vec[i] && sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step_slot(sl, gl, cfg_, it.token_ids[0], sl.d_saved_last_h,
                                         nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (it.count > 1) {
                int mtp_batch = std::min(it.count - 1, opts_.max_ctx - sl.mtp_pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch_slot(sl, gl, cfg_, it.token_ids + 1,
                                              gl.d_final_h + (size_t)row_offs[i] * H,
                                              mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }

        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(row_offs[i] + it.count - 1) * H;
        cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        for (int ci = 0; ci < it.count; ++ci) {
            const int tk = it.token_ids ? it.token_ids[ci] : -1;
            sl.active_tokens.push_back(tk);
            if (it.slot == 0) active_tokens_.push_back(tk);
        }

        if (it.need_full_logits || it.out_greedy_id != nullptr || it.out_sampled_id != nullptr) {
            logit_items.push_back(i);
        }
    }

    if (!logit_items.empty()) {
        const int n_req = (int)logit_items.size();
        const int cap = std::max(1, std::min(gl.logits_cap, opts_.max_chunk));
        for (int off = 0; off < n_req; off += cap) {
            const int batch_n = std::min(cap, n_req - off);
            // Pack last-token hidden states contiguously into gl.d_normed so lm_head reads output.weight ONCE
            for (int j = 0; j < batch_n; ++j) {
                const size_t idx = logit_items[(size_t)(off + j)];
                const __nv_bfloat16* src_h = gl.d_final_h + (size_t)(row_offs[idx] + row_cnts[idx] - 1) * H;
                cudaMemcpyAsync(gl.d_normed + (size_t)j * H, src_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
            }
            nc_linear_f32(gl.cublas, gl.d_normed, gl.output_w, gl.d_logits, batch_n,
                          gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

            constexpr int kMaxCand = 1024;
            constexpr size_t kCandIdStride = 1024u + 64u;
            bool any_gpu_argmax = false;
            bool any_gpu_filt = false;
            std::vector<uint8_t> use_filt((size_t)batch_n, 0);
            for (int j = 0; j < batch_n; ++j) {
                const auto& it = items[logit_items[(size_t)(off + j)]];
                if (it.out_sampled_id) {
                    if (it.sample_temp <= 0.0f) {
                        nc_argmax_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                      gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                        any_gpu_argmax = true;
                    } else if (it.sample_top_p >= 1.0f && it.sample_top_k <= 0) {
                        nc_sample_gumbel_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                             it.sample_temp, it.sample_min_p, it.sample_rng_seed,
                                             gl.d_argmax_id + j, gl.d_cand_max + (size_t)j * 64u, gl.stream);
                        any_gpu_argmax = true;
                    } else {
                        use_filt[(size_t)j] = 1;
                        any_gpu_filt = true;
                        nc_filter_logits_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                             it.sample_temp, it.sample_min_p,
                                             gl.d_cand_max + (size_t)j * 64u,
                                             gl.d_cand_cnt + j,
                                             gl.d_cand_val + (size_t)j * kMaxCand,
                                             gl.d_cand_id + (size_t)j * kCandIdStride,
                                             kMaxCand, gl.stream);
                    }
                } else if (nc_item_wants_gpu_filter(it)) {
                    use_filt[(size_t)j] = 1;
                    any_gpu_filt = true;
                    nc_filter_logits_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                         it.sample_temp, it.sample_min_p,
                                         gl.d_cand_max + (size_t)j * 64u,
                                         gl.d_cand_cnt + j,
                                         gl.d_cand_val + (size_t)j * kMaxCand,
                                         gl.d_cand_id + (size_t)j * kCandIdStride,
                                         kMaxCand, gl.stream);
                } else if (it.need_full_logits && it.out_last_logits) {
                    it.out_last_logits->resize((size_t)cfg_.vocab_size);
                    NC_CUDA_CHECK(cudaMemcpyAsync(it.out_last_logits->data(),
                                                  gl.d_logits + (size_t)j * cfg_.vocab_size,
                                                  (size_t)cfg_.vocab_size * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                } else if (it.out_greedy_id) {
                    nc_argmax_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                  gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                    any_gpu_argmax = true;
                }
            }
            std::vector<int32_t> h_argmax;
            if (any_gpu_argmax) {
                h_argmax.resize((size_t)batch_n);
                NC_CUDA_CHECK(cudaMemcpyAsync(h_argmax.data(), gl.d_argmax_id,
                                              (size_t)batch_n * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            std::vector<int32_t> h_cand_cnt;
            if (any_gpu_filt) {
                h_cand_cnt.resize((size_t)batch_n, 0);
                NC_CUDA_CHECK(cudaMemcpyAsync(h_cand_cnt.data(), gl.d_cand_cnt,
                                              (size_t)batch_n * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            for (int j = 0; j < batch_n; ++j) {
                const auto& it = items[logit_items[(size_t)(off + j)]];
                if (it.out_sampled_id) {
                    if (it.sample_temp <= 0.0f || (it.sample_top_p >= 1.0f && it.sample_top_k <= 0)) {
                        *it.out_sampled_id = h_argmax[(size_t)j];
                    } else {
                        const int32_t cnt = h_cand_cnt[(size_t)j];
                        std::vector<std::pair<float, int>> cands;
                        if (cnt > 0 && cnt <= kMaxCand) {
                            std::vector<float> h_val((size_t)cnt);
                            std::vector<int32_t> h_id((size_t)cnt);
                            NC_CUDA_CHECK(cudaMemcpyAsync(h_val.data(), gl.d_cand_val + (size_t)j * kMaxCand,
                                                          (size_t)cnt * sizeof(float),
                                                          cudaMemcpyDeviceToHost, gl.stream));
                            NC_CUDA_CHECK(cudaMemcpyAsync(h_id.data(), gl.d_cand_id + (size_t)j * kCandIdStride,
                                                          (size_t)cnt * sizeof(int32_t),
                                                          cudaMemcpyDeviceToHost, gl.stream));
                            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                            cands.reserve((size_t)cnt);
                            for (int32_t k = 0; k < cnt; ++k) cands.push_back({h_val[(size_t)k], (int)h_id[(size_t)k]});
                        } else {
                            std::vector<float> logits((size_t)cfg_.vocab_size);
                            NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits + (size_t)j * cfg_.vocab_size,
                                                          (size_t)cfg_.vocab_size * sizeof(float),
                                                          cudaMemcpyDeviceToHost, gl.stream));
                            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                            float max_l = logits[0];
                            for (int v = 1; v < cfg_.vocab_size; ++v) if (logits[(size_t)v] > max_l) max_l = logits[(size_t)v];
                            float cut = (it.sample_min_p > 0.0f && it.sample_min_p < 1.0f)
                                ? (max_l + it.sample_temp * std::log(it.sample_min_p)) : -1e30f;
                            cands.reserve(4096);
                            for (int v = 0; v < cfg_.vocab_size; ++v) {
                                if (logits[(size_t)v] >= cut) cands.push_back({logits[(size_t)v], v});
                            }
                        }
                        *it.out_sampled_id = nc_sample_cands_seeded(
                            cands, it.sample_temp, it.sample_top_p, it.sample_min_p, it.sample_top_k, it.sample_rng_seed);
                    }
                } else if (use_filt[(size_t)j]) {
                    const int32_t cnt = h_cand_cnt[(size_t)j];
                    if (cnt > 0 && cnt <= kMaxCand) {
                        g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
                        std::vector<float> h_val((size_t)cnt);
                        std::vector<int32_t> h_id((size_t)cnt);
                        NC_CUDA_CHECK(cudaMemcpyAsync(h_val.data(), gl.d_cand_val + (size_t)j * kMaxCand,
                                                      (size_t)cnt * sizeof(float),
                                                      cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaMemcpyAsync(h_id.data(), gl.d_cand_id + (size_t)j * kCandIdStride,
                                                      (size_t)cnt * sizeof(int32_t),
                                                      cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        it.out_filtered_cands->resize((size_t)cnt);
                        for (int32_t k = 0; k < cnt; ++k) {
                            (*it.out_filtered_cands)[(size_t)k] = {h_val[(size_t)k], (int)h_id[(size_t)k]};
                        }
                    } else {
                        it.out_filtered_cands->clear();
                        if (it.out_last_logits) {
                            it.out_last_logits->resize((size_t)cfg_.vocab_size);
                            NC_CUDA_CHECK(cudaMemcpyAsync(it.out_last_logits->data(),
                                                          gl.d_logits + (size_t)j * cfg_.vocab_size,
                                                          (size_t)cfg_.vocab_size * sizeof(float),
                                                          cudaMemcpyDeviceToHost, gl.stream));
                            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        }
                    }
                } else if (it.need_full_logits && it.out_last_logits && it.out_greedy_id) {
                    int best = 0;
                    float bv = (*it.out_last_logits)[0];
                    for (int v = 1; v < cfg_.vocab_size; ++v) {
                        if ((*it.out_last_logits)[(size_t)v] > bv) {
                            bv = (*it.out_last_logits)[(size_t)v];
                            best = v;
                        }
                    }
                    *it.out_greedy_id = best;
                } else if (!it.need_full_logits && it.out_greedy_id) {
                    *it.out_greedy_id = h_argmax[(size_t)j];
                }
            }
        }
    } else if (!impl_->defer_final_sync) {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }
    if (!impl_->defer_final_sync) {
        impl_->drain_all_pending_route_ids(stats_);
    }
    route_guard.dismiss();
    impl_->duo.last_step_slot = (items.size() == 1) ? items[0].slot : -1;
    return true;
}

bool NcEngine::pipeline_active() const {
    return impl_ && impl_->pipe.eligible;
}

int NcEngine::pipeline_max_rows() const {
    return (impl_ && impl_->pipe.eligible) ? impl_->pipe.max_rows : 0;
}

void NcEngine::set_prefill_yield(std::function<bool()> fn) {
    if (impl_) impl_->pipe.pf_yield = std::move(fn);
}

int NcEngine::pipeline_prefill_piece() const {
    return (impl_ && impl_->pipe.eligible) ? impl_->pipe.pf_piece_rows : 0;
}

uint64_t NcEngine::pipeline_prefill_overlap_ticks() const {
    return (impl_ && impl_->pipe.eligible) ? impl_->pipe.pf_overlap_ticks : 0u;
}

void NcEngine::pipeline_inject_stage_error_once(int stage) {
    if (!impl_ || !impl_->pipe.eligible) return;
    impl_->pipe.inject_err_stage.store(stage, std::memory_order_release);
}

void NcEngine::pipeline_inject_late_error_once(int stage) {
    if (!impl_ || !impl_->pipe.eligible) return;
    impl_->pipe.inject_late_err_stage.store(stage, std::memory_order_release);
}

void NcEngine::invalidate_and_reset_slot(int s) {
    if (!impl_ || s < 0 || s >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[(size_t)s];
    sl.prefix_kv.kv_tokens.clear();
    sl.prefix_kv.mtp_kv_tokens.clear();
    sl.checkpoints.clear();
    reset_slot(s);
}

bool NcEngine::retire_pipe_stage0(int buf, std::string* err_out) {
    auto& ps = impl_->pipe;
    if (buf < 0 || buf > 1 || !ps.s0_pending[buf]) return true;
    ps.s0_pending[buf] = false;
    auto slots = std::move(ps.s0_slot_ids_buf[buf]);
    ps.s0_slot_ids_buf[buf].clear();
    cudaError_t ce = cudaSuccess;
    if (ps.ev_s0_t1[buf]) ce = cudaEventSynchronize(ps.ev_s0_t1[buf]);
    int exp_late = 0;
    if (ce == cudaSuccess &&
        ps.inject_late_err_stage.compare_exchange_strong(exp_late, -1, std::memory_order_acq_rel)) {
        ce = cudaErrorUnknown;
    }
    if (ce != cudaSuccess) {
        for (int s : slots) invalidate_and_reset_slot(s);
        if (err_out) *err_out = std::string("stage0 sync failed: ") + cudaGetErrorString(ce);
        return false;
    }
    float ms = 0.0f;
    if (ps.ev_s0_t0[buf] && ps.ev_s0_t1[buf] &&
        cudaEventElapsedTime(&ms, ps.ev_s0_t0[buf], ps.ev_s0_t1[buf]) == cudaSuccess) {
        ps.s0_last_ms = ms;
        ps.s0_ms_sum += (double)ms;
    }
    return true;
}

bool NcEngine::retire_pipe_stage1(int buf, std::string* err_out) {
    if (buf < 0 || buf > 1) return true;
    auto& ps = impl_->pipe;
    auto& dm = ps.d2h_meta[buf];
    auto& hs = impl_->duo.share;
    const bool need_s1 = dm.s1_pending;
    const bool need_d2h = dm.d2h_pending;
    const bool need_hs = dm.hs_pending;
    if (!need_s1 && !need_d2h && !need_hs) return true;
    const int hs_n0 = dm.hs_n0;
    const int hs_n1 = dm.hs_n1;
    const int hs_s0_buf = dm.hs_s0_buf;
    dm.s1_pending = false;
    dm.d2h_pending = false;
    dm.hs_pending = false;
    dm.hs_n0 = 0;
    dm.hs_n1 = 0;
    dm.hs_s0_buf = -1;

    std::string first_err;
    auto note_err = [&](const std::string& msg) {
        if (first_err.empty()) first_err = msg;
    };

    if (need_s1 && ps.s0_pending[buf] && ps.s0_slot_ids_buf[buf] == dm.slot_ids) {
        std::string s0_err;
        if (!retire_pipe_stage0(buf, &s0_err)) note_err(s0_err);
    }

    bool s1_ok = true;
    if (need_s1 && ps.ev_s1_t1[buf]) {
        cudaError_t ce = cudaEventSynchronize(ps.ev_s1_t1[buf]);
        int exp_late = 1;
        if (ce == cudaSuccess &&
            ps.inject_late_err_stage.compare_exchange_strong(exp_late, -1, std::memory_order_acq_rel)) {
            ce = cudaErrorUnknown;
        }
        if (ce != cudaSuccess) {
            s1_ok = false;
            note_err(std::string("stage1 sync failed: ") + cudaGetErrorString(ce));
        }
    }

    bool hs_ok = true;
    if (need_hs && hs.ev_done[buf]) {
        cudaError_t ce = cudaEventSynchronize(hs.ev_done[buf]);
        if (ce != cudaSuccess) {
            hs_ok = false;
            note_err(std::string("head share sync failed: ") + cudaGetErrorString(ce));
        }
    }

    if (need_d2h && ps.ev_d2h_done[buf]) {
        cudaError_t ce = cudaEventSynchronize(ps.ev_d2h_done[buf]);
        if (ce != cudaSuccess) {
            note_err(std::string("pipeline_collect_logits D2H sync failed: ") + cudaGetErrorString(ce));
        }
    }

    if (!first_err.empty()) {
        for (int s : dm.slot_ids) invalidate_and_reset_slot(s);
        if (err_out) *err_out = first_err;
        return false;
    }
    ps.logits_at = std::chrono::steady_clock::now();

    if (need_hs && hs_ok && hs_s0_buf >= 0 && hs_s0_buf <= 1 &&
        hs_n0 > 0 && hs_n1 > 0 && hs_n0 <= Impl::HeadShare::kMaxRows && hs_n1 <= Impl::HeadShare::kMaxRows &&
        ps.ev_s0_t0[hs_s0_buf] && ps.ev_s0_t1[hs_s0_buf] && ps.ev_s1_t0[buf] && ps.ev_s1_t1[buf]) {
        float s0_ms = 0.0f, h0_ms = 0.0f, g1_ms = 0.0f, h1_ms = 0.0f;
        if (cudaEventElapsedTime(&s0_ms, ps.ev_s0_t0[hs_s0_buf], ps.ev_s0_t1[hs_s0_buf]) == cudaSuccess &&
            cudaEventElapsedTime(&h0_ms, hs.ev_start0[buf], hs.ev_done[buf]) == cudaSuccess &&
            cudaEventElapsedTime(&g1_ms, ps.ev_s1_t0[buf], ps.ev_s1_t1[buf]) == cudaSuccess &&
            cudaEventElapsedTime(&h1_ms, hs.ev_hidden[buf], ps.ev_s1_t1[buf]) == cudaSuccess) {
            nc_head_share_update_rows(nc_head_share_late1_ms(s0_ms, h0_ms, g1_ms, h1_ms, ps.host_ms),
                                      hs.rows_min, hs.rows_max, hs.step,
                                      hs.ema_late1_us[hs_n0][hs_n1], hs.rows[hs_n0][hs_n1]);
        }
    }

    if (need_s1 && s1_ok) {
        float ms = 0.0f;
        if (ps.ev_s1_t0[buf] && ps.ev_s1_t1[buf] &&
            cudaEventElapsedTime(&ms, ps.ev_s1_t0[buf], ps.ev_s1_t1[buf]) == cudaSuccess) {
            ps.s1_last_ms = ms;
            ps.s1_ms_sum += (double)ms;
        }
    }
    return true;
}

void NcEngine::retire_all_pipe_pending() {
    for (int b = 0; b < 2; ++b) {
        retire_pipe_stage0(b);
        retire_pipe_stage1(b);
    }
    if (impl_ && !impl_->pipe.s1_launched && !impl_->pipe.pending_g1_rb.empty()) {
        std::string rb_err;
        flush_pending_g1_rollbacks(rb_err, /*sync_stream=*/true);
    }
}

void NcEngine::pipeline_note_fallback_once(const char* reason) {
    if (!impl_ || !opts_.pipeline || impl_->pipe.fallback_logged) return;
    impl_->pipe.fallback_logged = true;
    if (!opts_.quiet) {
        std::fprintf(stderr, "[nc] --pipeline 1: falling back to sequential path (%s)\n",
                     reason ? reason : "ineligible");
        std::fflush(stderr);
    }
}

bool NcEngine::run_stage_blocks(int gi, float* d_streams_buf,
                                const std::vector<int>& slot_ids,
                                const std::vector<int>& row_offs,
                                const std::vector<int>& row_cnts,
                                int T_total, NcStats& stage_stats, std::string& err,
                                const std::vector<int>* pos_override,
                                int hist_buf,
                                const PipeTapSpec* tap_spec) {
    auto& g = impl_->gpus[(size_t)gi];
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int b0 = placement_.block_start[(size_t)gi];
    const int b1 = placement_.block_end[(size_t)gi];
    const bool pb = cfg_.is_gguf;
    const bool dec_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);

    struct PendingWideWrite {
        const __nv_bfloat16* upd = nullptr;
        const __nv_bfloat16* extra = nullptr;
        const float* d_write_logit = nullptr;
        const float* d_ret_logit = nullptr;
    } pending_ww;
    auto emit_wide_read = [&](const float* d_read_logit, const __nv_bfloat16* norm_w,
                              __nv_bfloat16* out, uint8_t* out_q8) {
        if (pending_ww.upd != nullptr) {
            nc_wide_write_read_rmsnorm(d_streams_buf, pending_ww.upd, pending_ww.extra,
                                       pending_ww.d_write_logit, pending_ww.d_ret_logit,
                                       cfg_.wide_max_forget,
                                       d_read_logit, norm_w, out,
                                       T_total, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
            pending_ww.upd = nullptr;
        } else {
            nc_wide_read_rmsnorm(d_streams_buf, d_read_logit, norm_w, out,
                                 T_total, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
        }
    };
    auto flush_pending_ww = [&]() {
        if (pending_ww.upd != nullptr) {
            nc_wide_write(d_streams_buf, pending_ww.upd, pending_ww.extra,
                          pending_ww.d_write_logit, pending_ww.d_ret_logit,
                          cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            pending_ww.upd = nullptr;
        }
    };

    for (int b = b0; b < b1; ++b) {
        auto& bw = impl_->blocks[(size_t)b];
        const auto& spec = bw.spec;
        Impl::MoeDispatchPlan moe_plan;

        const bool use_gpu_route = (spec.ffn == FfnKind::MOE) && impl_->can_gpu_route(bw.moe, cfg_, T_total, false);
        if (spec.ffn == FfnKind::MOE) {
            uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                             ? g.d_act_q8 : nullptr;
            emit_wide_read(bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut, sc_q8);
            if (use_gpu_route) {
                impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8, stage_stats, opts_.promote_thresh);
            } else {
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8);
            }
        }

        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
        emit_wide_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
        if (tap_spec && tap_spec->dst && tap_spec->tap_blocks && tap_spec->n_taps_stride > 0) {
            for (int ti = 0; ti < tap_spec->n_block_taps; ++ti) {
                if (tap_spec->tap_blocks[ti] == b) {
                    const int dst_slot = ti - tap_spec->tap_offset;
                    if (dst_slot >= 0 && dst_slot < tap_spec->n_taps_stride) {
                        nc_bf16_to_f32_strided(g.d_normed,
                                               tap_spec->dst + (size_t)dst_slot * (size_t)H,
                                               T_total, H, tap_spec->n_taps_stride * H, g.stream);
                    }
                    break;
                }
            }
        }
        if (pos_override && slot_ids.size() == 1) {
            auto& sl = impl_->slots[(size_t)slot_ids[0]];
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)spec.gdp_idx],
                                     cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
            } else {
                impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                     cfg_, g.d_normed, g.d_mixer_out, (*pos_override)[0], T_total, attn_q8);
            }
        } else if (spec.mixer == MixerKind::GDP) {
            impl_->run_gdp_mixer_batch(g, bw.gdp, spec.gdp_idx, slot_ids, row_offs, row_cnts,
                                       cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8,
                                       hist_buf >= 0 ? &impl_->pipe_hist[hist_buf] : nullptr);
        } else {
            impl_->run_dsa_mixer_batch(g, bw.dsa, spec.dsa_idx, false, slot_ids, row_offs, row_cnts,
                                       cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
        }

        if (spec.ffn == FfnKind::DENSE) {
            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
            nc_wide_write_read_rmsnorm(d_streams_buf, g.d_mixer_out, nullptr,
                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                       cfg_.wide_max_forget,
                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                       T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T_total, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
            uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T_total * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_total, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
            pending_ww = {g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
        } else if (spec.ffn == FfnKind::MOE) {
            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
            nc_wide_write_read_rmsnorm(d_streams_buf, g.d_mixer_out, nullptr,
                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                       cfg_.wide_max_forget,
                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                       T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
            impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, T_total, ffn_q8);
            if (use_gpu_route) {
                impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, T_total);
            } else {
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, T_total,
                                             opts_.shortcut_overlap, opts_.promote_thresh,
                                             stage_stats, moe_plan);
                if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, T_total, stage_stats, moe_plan, &err)) return false;
            }
            pending_ww = {g.d_routed_out, g.d_shared_out, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
        } else {
            pending_ww = {g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
        }
    }
    flush_pending_ww();
    cudaError_t ke = cudaGetLastError();
    if (ke != cudaSuccess) {
        err = std::string("pipeline stage ") + std::to_string(gi) + " CUDA launch error: " + cudaGetErrorString(ke);
        return false;
    }
    int expected_inject = gi;
    if (impl_->pipe.inject_err_stage.compare_exchange_strong(expected_inject, -1, std::memory_order_acq_rel)) {
        err = "pipeline stage " + std::to_string(gi) + " injected test failure";
        return false;
    }
    return true;
}

bool NcEngine::forward_input_pipelined(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err,
                                       float sample_temp,
                                       float sample_min_p,
                                       std::vector<std::pair<float, int>>* out_filtered_cands) {
    auto& sl = impl_->slots[(size_t)slot];
    auto& ps = impl_->pipe;
    retire_all_pipe_pending();
    const int base_pos = sl.cur_pos;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int P = ps.pf_piece_rows;

    if (!impl_->ensure_kv_mapped_slot(sl, base_pos + T, cfg_, opts_, stats_, err)) return false;
    impl_->sync_emb_stage(0);
    impl_->sync_emb_stage(1);
    impl_->sync_streams_bridge();

    std::vector<int> p_off;
    std::vector<int> p_len;
    p_off.reserve((size_t)((T + P - 1) / P));
    p_len.reserve((size_t)((T + P - 1) / P));
    for (int off = 0; off < T; off += P) {
        p_off.push_back(off);
        p_len.push_back(std::min(P, T - off));
    }
    int n_pieces = (int)p_off.size();   // shrinks when pf_yield ends the read early
    auto stage_piece = [&](int k) {
        const int buf = k & 1;
        const int off = p_off[(size_t)k];
        const int len = p_len[(size_t)k];
        if (emb_bf16) {
            std::memcpy(impl_->h_emb_stage[buf], emb_bf16 + (size_t)off * H, (size_t)len * H * sizeof(uint16_t));
        } else {
            impl_->stage_token_embeddings(token_ids + off, len, H, cfg_.vocab_size, impl_->h_emb_stage[buf]);
        }
    };
    if (n_pieces > 0) stage_piece(0);

    if (slot >= 0 && slot < (int)ps.slot_half_stepped.size()) {
        ps.slot_half_stepped[(size_t)slot] = 1;
    }

    auto merge_stats = [&](const NcStats& d) {
        stats_.total_expert_lookups += d.total_expert_lookups;
        stats_.vram_expert_hits     += d.vram_expert_hits;
        stats_.peer_expert_hits     += d.peer_expert_hits;
        stats_.cpu_expert_misses    += d.cpu_expert_misses;
        stats_.pcie_cold_experts    += d.pcie_cold_experts;
        stats_.lru_promotions       += d.lru_promotions;
        stats_.inline_promotions    += d.inline_promotions;
        stats_.gpu_route_layers     += d.gpu_route_layers;
        stats_.expert_stream_layers += d.expert_stream_layers;
    };
    auto fail_and_reset = [&]() {
        sl.prefix_kv.kv_tokens.clear();
        sl.prefix_kv.mtp_kv_tokens.clear();
        sl.checkpoints.clear();
        reset_slot(slot);
    };

    for (int tick = 0; tick <= n_pieces; ++tick) {
        if (tick > 0 && tick < n_pieces && ps.pf_yield && ps.pf_yield()) {
            n_pieces = tick;   // card 1 still finishes the piece card 0 has done
            T = p_off[(size_t)(tick - 1)] + p_len[(size_t)(tick - 1)];
        }
        const bool run_s0 = (tick < n_pieces);
        const bool run_s1 = (tick > 0);

        if (run_s0) {
            const int k0 = tick;
            const int b0 = k0 & 1;
            const int off0 = p_off[(size_t)k0];
            const int len0 = p_len[(size_t)k0];
            const int pos0 = base_pos + off0;
            sl.prefix_kv.on_trunk_write(pos0, token_ids ? token_ids + off0 : nullptr, len0, sl.checkpoints);
            sl.clamp_saved_trunk(pos0);

            ps.s0_ok = true;
            ps.s0_err.clear();
            ps.s0_stats.reset();
            ps.s0_last_ms = 0.0f;

            ps.w0.launch([this, slot, len0, pos0, b0, k0, H, R]() {
                auto& p = impl_->pipe;
                auto& g0 = impl_->gpus[0];
                auto& g1 = impl_->gpus[1];
                Impl::ScopedPendingRouteGuard route_guard(&g0);
                cudaError_t ce = cudaSetDevice(g0.dev_id);
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    return;
                }
                if (k0 == 0) {
                    const cudaError_t stale = cudaGetLastError();
                    if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                        std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
                }
                cudaEventRecord(p.ev_s0_t0[0], g0.stream);
                ce = cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[b0],
                                     (size_t)len0 * (size_t)H * 2u, cudaMemcpyHostToDevice, g0.stream);
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 emb H2D failed: ") + cudaGetErrorString(ce);
                    cudaStreamSynchronize(g0.stream);
                    return;
                }
                nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, len0, H, R, g0.stream);
                {
                    cudaError_t ke = cudaGetLastError();
                    if (ke == cudaErrorNoKernelImageForDevice) {
                        p.s0_ok = false;
                        p.s0_err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                                   ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                                   std::to_string(g0.sm_version);
                        cudaStreamSynchronize(g0.stream);
                        return;
                    } else if (ke != cudaSuccess) {
                        p.s0_ok = false;
                        p.s0_err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                        cudaStreamSynchronize(g0.stream);
                        return;
                    }
                }
                const std::vector<int> sids = {slot};
                const std::vector<int> roffs = {0};
                const std::vector<int> rcnts = {len0};
                const std::vector<int> spos = {pos0};
                if (!run_stage_blocks(0, g0.d_streams, sids, roffs, rcnts, len0, p.s0_stats, p.s0_err, &spos)) {
                    p.s0_ok = false;
                    cudaStreamSynchronize(g0.stream);
                    return;
                }
                const size_t sbytes = (size_t)len0 * (size_t)R * (size_t)H * sizeof(float);
                if (impl_->p2p_pair[1]) {
                    ce = cudaMemcpyPeerAsync(p.d_streams[b0], g1.dev_id, g0.d_streams, g0.dev_id, sbytes, g0.stream);
                } else if (g0.dev_id == g1.dev_id) {
                    ce = cudaMemcpyAsync(p.d_streams[b0], g0.d_streams, sbytes, cudaMemcpyDeviceToDevice, g0.stream);
                } else {
                    ce = cudaMemcpyAsync(p.h_bridge[b0], g0.d_streams, sbytes, cudaMemcpyDeviceToHost, g0.stream);
                }
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 handoff copy failed: ") + cudaGetErrorString(ce);
                    cudaStreamSynchronize(g0.stream);
                    return;
                }
                cudaEventRecord(p.ev_s0_t1[0], g0.stream);
                cudaEventRecord(p.ev_s0_done[b0], g0.stream);
                ce = cudaStreamSynchronize(g0.stream);
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 sync failed: ") + cudaGetErrorString(ce);
                    return;
                }
                Impl::drain_pending_route_ids(g0, p.s0_stats);
                route_guard.dismiss();
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, p.ev_s0_t0[0], p.ev_s0_t1[0]) == cudaSuccess) {
                    p.s0_last_ms = ms;
                }
            });
        }

        if (run_s1) {
            const int k1 = tick - 1;
            const int b1 = k1 & 1;
            const int off1 = p_off[(size_t)k1];
            const int len1 = p_len[(size_t)k1];
            const int pos1 = base_pos + off1;
            const bool is_last_piece = (k1 == n_pieces - 1);
            const bool want_logits = is_last_piece && (need_full_logits || out_greedy_id != nullptr);
            const bool want_argmax = is_last_piece && (out_greedy_id != nullptr) && !(need_full_logits && out_last_logits);

            ps.s1_ok = true;
            ps.s1_err.clear();
            ps.s1_stats.reset();
            ps.s1_last_ms = 0.0f;

            ps.w1.launch([this, slot, len1, pos1, b1, is_last_piece, want_logits, want_argmax, H, R]() {
                auto& p = impl_->pipe;
                auto& g0 = impl_->gpus[0];
                auto& g1 = impl_->gpus[1];
                Impl::ScopedPendingRouteGuard route_guard(&g1);
                cudaError_t ce = cudaSetDevice(g1.dev_id);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("prefill stage1 cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    return;
                }
                const size_t sbytes = (size_t)len1 * (size_t)R * (size_t)H * sizeof(float);
                if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
                    ce = cudaMemcpyAsync(p.d_streams[b1], p.h_bridge[b1], sbytes, cudaMemcpyHostToDevice, g1.stream);
                    if (ce != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("prefill stage1 bridge H2D failed: ") + cudaGetErrorString(ce);
                        cudaStreamSynchronize(g1.stream);
                        return;
                    }
                } else {
                    cudaStreamWaitEvent(g1.stream, p.ev_s0_done[b1], 0);
                }

                cudaEventRecord(p.ev_s1_t0[0], g1.stream);
                const std::vector<int> sids = {slot};
                const std::vector<int> roffs = {0};
                const std::vector<int> rcnts = {len1};
                const std::vector<int> spos = {pos1};
                if (!run_stage_blocks(1, p.d_streams[b1], sids, roffs, rcnts, len1, p.s1_stats, p.s1_err, &spos)) {
                    p.s1_ok = false;
                    cudaStreamSynchronize(g1.stream);
                    return;
                }

                if (is_last_piece) {
                    uint8_t* head_q8 = (len1 <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(g1.output_w.qtype)) ? g1.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(p.d_streams[b1], g1.d_readout_logit,
                                         g1.d_final_norm_w, g1.d_final_h,
                                         len1, H, R, cfg_.norm_eps, g1.stream, cfg_.is_gguf, head_q8);
                    const __nv_bfloat16* last_h = g1.d_final_h + (size_t)(len1 - 1) * H;
                    ce = cudaMemcpyAsync(impl_->slots[(size_t)slot].d_saved_last_h, last_h,
                                         (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
                    if (ce != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("prefill stage1 save_last_h failed: ") + cudaGetErrorString(ce);
                        cudaStreamSynchronize(g1.stream);
                        return;
                    }
                    if (want_logits) {
                        nc_linear_f32(g1.cublas, last_h, g1.output_w, g1.d_logits, 1,
                                      g1.d_fp8_deq, g1.stream, (len1 == 1) ? head_q8 : nullptr,
                                      g1.d_act_q8, g1.fp8_deq_elems);
                        if (want_argmax) {
                            nc_argmax_f32(g1.d_logits, cfg_.vocab_size, g1.d_argmax_id, g1.d_argmax_val, g1.stream);
                        }
                    }
                    cudaError_t ke = cudaGetLastError();
                    if (ke != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("prefill stage1 readout launch error: ") + cudaGetErrorString(ke);
                        cudaStreamSynchronize(g1.stream);
                        return;
                    }
                }

                cudaEventRecord(p.ev_s1_t1[0], g1.stream);
                ce = cudaStreamSynchronize(g1.stream);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("prefill stage1 sync failed: ") + cudaGetErrorString(ce);
                    return;
                }
                Impl::drain_pending_route_ids(g1, p.s1_stats);
                route_guard.dismiss();
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, p.ev_s1_t0[0], p.ev_s1_t1[0]) == cudaSuccess) {
                    p.s1_last_ms = ms;
                }
            });
        }

        // Stage piece tick+1 into the alternate pinned buffer while w0 and w1 execute piece tick.
        if (tick + 1 < n_pieces) {
            stage_piece(tick + 1);
        }

        if (run_s0) ps.w0.wait();
        if (run_s1) ps.w1.wait();

        if (run_s0) merge_stats(ps.s0_stats);
        if (run_s1) merge_stats(ps.s1_stats);
        if ((run_s0 && !ps.s0_ok) || (run_s1 && !ps.s1_ok)) {
            err = (run_s0 && !ps.s0_ok) ? ps.s0_err : ps.s1_err;
            fail_and_reset();
            return false;
        }
        if (run_s0) {
            ps.s0_ticks++;
            ps.s0_ms_sum += (double)ps.s0_last_ms;
        }
        if (run_s1) {
            ps.s1_ticks++;
            ps.s1_ms_sum += (double)ps.s1_last_ms;
        }
        if (run_s0 && run_s1) {
            ps.overlap_ticks++;
            ps.pf_overlap_ticks++;
        }
    }

    sl.cur_pos = base_pos + T;
    if (slot == 0) cur_pos_ = sl.cur_pos;
    for (int i = 0; i < T; ++i) {
        const int tk = token_ids ? token_ids[i] : -1;
        sl.active_tokens.push_back(tk);
        if (slot == 0) active_tokens_.push_back(tk);
    }
    if (slot >= 0 && slot < (int)ps.slot_half_stepped.size()) {
        ps.slot_half_stepped[(size_t)slot] = 0;
    }

    auto& g1 = impl_->gpus[1];
    if (nc_wants_gpu_filter(need_full_logits, out_filtered_cands, out_greedy_id, sample_temp, sample_min_p)) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        if (!nc_readout_gpu_filter_1row(g1.d_logits, g1.d_cand_max, g1.d_cand_cnt,
                                        g1.d_cand_val, g1.d_cand_id, g1.stream,
                                        cfg_.vocab_size, sample_temp, sample_min_p,
                                        out_last_logits, out_filtered_cands, err)) {
            return false;
        }
    } else if (need_full_logits && out_last_logits) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        out_last_logits->resize((size_t)cfg_.vocab_size);
        NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), g1.d_logits,
                                      (size_t)cfg_.vocab_size * sizeof(float),
                                      cudaMemcpyDeviceToHost, g1.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        if (out_greedy_id) {
            int best = 0;
            float bv = (*out_last_logits)[0];
            for (int i = 1; i < cfg_.vocab_size; ++i) {
                if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
            }
            *out_greedy_id = best;
        }
    } else if (out_greedy_id) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, g1.d_argmax_id, sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, g1.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
    }
    impl_->duo.last_step_slot = slot;
    return true;
}

bool NcEngine::pipeline_launch_stage0(const std::vector<NcBatchItem>& items, int buf, std::string& err, bool want_taps) {
    if (!pipeline_active()) { err = "pipeline_launch_stage0: pipeline not active"; return false; }
    impl_->drain_df2_pending();
    auto& ps = impl_->pipe;
    struct EarlyFailCloser {
        Impl::HeadShare& hs;
        bool armed;
        ~EarlyFailCloser() { if (armed) hs.close(); }
    } early_closer{impl_->duo.share, ps.s1_launched};
    if (buf < 0 || buf > 1) { err = "pipeline_launch_stage0: invalid buf"; return false; }
    if (items.empty() || (int)items.size() > ps.max_rows) {
        err = "pipeline_launch_stage0: invalid item count " + std::to_string(items.size());
        return false;
    }

    for (const auto& it : items) {
        if (!duo_bring_gdp_home(it.slot, err)) return false;
    }
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_items = (int)items.size();
    std::vector<int> slot_ids;
    std::vector<int> row_offs;
    std::vector<int> row_cnts;
    slot_ids.reserve(items.size());
    row_offs.reserve(items.size());
    row_cnts.reserve(items.size());

    int T_total = 0;
    bool any_multi = false;
    const int max_item_cnt = impl_->pipe_hist[0].empty() ? 1 : 1 + impl_->df2_pipe_max_drafts;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[(size_t)i];
        if (it.slot < 0 || it.slot >= (int)impl_->slots.size()) {
            err = "pipeline_launch_stage0: invalid slot " + std::to_string(it.slot);
            return false;
        }
        if (it.count < 1 || it.count > max_item_cnt || !it.token_ids) {
            err = "pipeline_launch_stage0: invalid item count " + std::to_string(it.count) +
                  " (max " + std::to_string(max_item_cnt) + ")";
            return false;
        }
        const auto& sl = impl_->slots[(size_t)it.slot];
        if (sl.cur_pos + it.count > opts_.max_ctx) {
            err = "context overflow on slot " + std::to_string(it.slot) +
                  ": pos=" + std::to_string(sl.cur_pos) + " + T=" + std::to_string(it.count) +
                  " > max_ctx=" + std::to_string(opts_.max_ctx);
            return false;
        }
        if (it.count > 1) any_multi = true;
        slot_ids.push_back(it.slot);
        row_offs.push_back(T_total);
        row_cnts.push_back(it.count);
        T_total += it.count;
    }
    if (T_total > ps.max_rows) {
        err = "pipeline_launch_stage0: total rows " + std::to_string(T_total) +
              " exceeds pipeline max_rows " + std::to_string(ps.max_rows);
        return false;
    }

    if (!retire_pipe_stage0(buf, &err)) return false;

    // Ensure lazy host KV chunks for this group's slots (disjoint from any in-flight Stage 1 group)
    std::vector<Impl::KvPinSnapshot> kv_pin_snaps;
    if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
        kv_pin_snaps.reserve(items.size());
    }
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[(size_t)i];
        const auto& sl = impl_->slots[(size_t)it.slot];
        Impl::KvPinSnapshot snap;
        if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
            snap = impl_->snapshot_kv_host_pinned_slot(it.slot);
        }
        if (!impl_->ensure_kv_host_pinned_slot(it.slot, sl.cur_pos + it.count, err)) {
            for (size_t j = kv_pin_snaps.size(); j > 0; --j) {
                impl_->restore_kv_host_pinned_slot(kv_pin_snaps[j - 1]);
            }
            return false;
        }
        if (snap.slot_idx >= 0) kv_pin_snaps.push_back(std::move(snap));
    }
    impl_->sync_emb_stage(buf);
    impl_->sync_streams_bridge();
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[(size_t)i];
        auto& sl = impl_->slots[(size_t)it.slot];
        sl.prefix_kv.on_trunk_write(sl.cur_pos, it.token_ids, it.count, sl.checkpoints);
        sl.clamp_saved_trunk(sl.cur_pos);
        uint16_t* dst = impl_->h_emb_stage[buf] + (size_t)row_offs[(size_t)i] * H;
        impl_->stage_token_embeddings(it.token_ids, it.count, H, cfg_.vocab_size, dst);
    }

    const bool capture_taps = want_taps && ps.df2_pipe_ready && impl_->df2_n_taps > 0;
    ps.s0_slot_ids = slot_ids;
    ps.s0_slot_ids_buf[buf] = slot_ids;
    ps.s0_rows = T_total;
    ps.s0_has_taps[buf] = capture_taps;
    ps.s0_buf = buf;
    for (int b = 0; b < 2; ++b) {
        if (ps.d2h_meta[b].hs_pending && ps.d2h_meta[b].hs_s0_buf == buf) ps.d2h_meta[b].hs_s0_buf = -1;
    }
    for (int s : slot_ids) {
        if (s >= 0 && s < (int)ps.slot_half_stepped.size()) ps.slot_half_stepped[(size_t)s] = 1;
    }
    ps.s0_ok = true;
    ps.s0_err.clear();
    ps.s0_stats.reset();
    ps.s0_last_ms = 0.0f;
    ps.s0_launched = true;

    auto& hs = impl_->duo.share;
    int share_V0 = 0;
    if (ps.s1_launched && hs.eligible) {
        const int n0 = std::min(T_total, Impl::HeadShare::kMaxRows);
        const int n1 = std::min(hs.n, Impl::HeadShare::kMaxRows);
        const int v0 = (n0 > 0 && n1 > 0) ? hs.rows[n0][n1] : 0;
        if (v0 > 0) {
            if (hs.try_agree(v0)) share_V0 = v0;
        } else {
            hs.close();
        }
    }
    early_closer.armed = false;
    const int share_buf = ps.s1_meta.buf;

    // On this thread: it would only wait for stage 0's worker, and waking one costs card 0 idle time.
    auto run_stage0 = [this, share_V0, share_buf, any_multi, capture_taps,
                  slot_ids = std::move(slot_ids), row_offs = std::move(row_offs),
                  row_cnts = std::move(row_cnts), T_total, buf, H, R]() {
        auto& p = impl_->pipe;
        auto& g0 = impl_->gpus[0];
        auto& g1 = impl_->gpus[1];
        auto& hs = impl_->duo.share;
        Impl::ScopedPendingRouteGuard route_guard(&g0);
        cudaError_t ce = cudaSetDevice(g0.dev_id);
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return;
        }
        // An error of this stage must not cost stage 1's group its logits.
        struct ShareOnError {
            NcEngine* eng; Impl::HeadShare& hs; cudaStream_t st; int V0, buf; bool armed;
            ~ShareOnError() { if (armed) hs.ok = eng->run_head_share(buf, V0) && cudaStreamSynchronize(st) == cudaSuccess; }
        } share_on_error{this, hs, g0.stream, share_V0, share_buf, share_V0 > 0};
        cudaEventRecord(p.ev_s0_t0[buf], g0.stream);
        const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p.logits_at).count();
        if (host_ms < 5.0) p.host_ms = host_ms;  // longer: a prompt was read in between
        ce = cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[buf],
                             (size_t)T_total * (size_t)H * 2u, cudaMemcpyHostToDevice, g0.stream);
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 emb H2D failed: ") + cudaGetErrorString(ce);
            return;
        }
        impl_->mark_emb_stage_in_flight(g0, buf);
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, T_total, H, R, g0.stream);
        PipeTapSpec tap0;
        const PipeTapSpec* tap0_ptr = nullptr;
        const int n_t0 = capture_taps ? impl_->df2_taps_g0 : 0;
        if (n_t0 > 0 && p.d_taps_g0[buf]) {
            tap0.dst = p.d_taps_g0[buf];
            tap0.tap_blocks = impl_->df2_tap_blocks.data();
            tap0.n_block_taps = n_t0;
            tap0.tap_offset = 0;
            tap0.n_taps_stride = impl_->df2_n_taps;
            tap0_ptr = &tap0;
        }
        if (!run_stage_blocks(0, g0.d_streams, slot_ids, row_offs, row_cnts, T_total,
                              p.s0_stats, p.s0_err, nullptr, any_multi ? buf : -1, tap0_ptr)) {
            p.s0_ok = false;
            cudaStreamSynchronize(g0.stream);  // ensure h_emb_stage H2D finishes before coordinator reuses it
            return;
        }
        const size_t sbytes = (size_t)T_total * (size_t)R * (size_t)H * sizeof(float);
        if (impl_->p2p_pair[1]) {
            if (p.s1_t1_recorded[buf].load(std::memory_order_acquire)) {
                cudaStreamWaitEvent(g0.stream, p.ev_s1_t1[buf], 0);
            }
            ce = cudaMemcpyPeerAsync(p.d_streams[buf], g1.dev_id, g0.d_streams, g0.dev_id, sbytes, g0.stream);
        } else if (g0.dev_id == g1.dev_id) {
            if (p.s1_t1_recorded[buf].load(std::memory_order_acquire)) {
                cudaStreamWaitEvent(g0.stream, p.ev_s1_t1[buf], 0);
            }
            ce = cudaMemcpyAsync(p.d_streams[buf], g0.d_streams, sbytes, cudaMemcpyDeviceToDevice, g0.stream);
        } else {
            if (p.bridge_h2d_recorded[buf].load(std::memory_order_acquire)) {
                cudaStreamWaitEvent(g0.stream, p.ev_bridge_h2d[buf], 0);
            }
            ce = cudaMemcpyAsync(p.h_bridge[buf], g0.d_streams, sbytes, cudaMemcpyDeviceToHost, g0.stream);
        }
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 handoff copy failed: ") + cudaGetErrorString(ce);
            cudaStreamSynchronize(g0.stream);
            return;
        }
        cudaEventRecord(p.ev_s0_t1[buf], g0.stream);
        cudaEventRecord(p.ev_s0_done[buf], g0.stream);
        if (!g0.pending_route_ids.empty()) {
            ce = cudaStreamSynchronize(g0.stream);
            if (ce != cudaSuccess) {
                p.s0_ok = false;
                p.s0_err = std::string("stage0 sync failed: ") + cudaGetErrorString(ce);
                return;
            }
            Impl::drain_pending_route_ids(g0, p.s0_stats);
        }
        share_on_error.armed = false;
        const bool share_ok = share_V0 > 0 && run_head_share(share_buf, share_V0);
        hs.ok = share_ok;
        p.s0_pending[buf] = true;
        route_guard.dismiss();
    };
    run_stage0();
    impl_->duo.last_step_slot = (items.size() == 1) ? items[0].slot : -1;
    return true;
}

bool NcEngine::pipeline_launch_stage1(const std::vector<NcBatchItem>& items, int buf, std::string& err, bool expect_stage0) {
    if (!pipeline_active()) { err = "pipeline_launch_stage1: pipeline not active"; return false; }
    auto& ps = impl_->pipe;
    auto reset_half_stepped_items = [&]() {
        if (ps.s0_launched || ps.s1_launched) return;
        if (buf >= 0 && buf <= 1 && ps.s0_pending[buf]) {
            std::vector<int> ids;
            for (const auto& it : items) ids.push_back(it.slot);
            if (ps.s0_slot_ids_buf[buf] == ids) retire_pipe_stage0(buf);
        }
        for (const auto& it : items) {
            if (it.slot >= 0 && it.slot < (int)ps.slot_half_stepped.size() && ps.slot_half_stepped[(size_t)it.slot]) {
                invalidate_and_reset_slot(it.slot);
            }
        }
    };
    if (buf < 0 || buf > 1) {
        reset_half_stepped_items();
        err = "pipeline_launch_stage1: invalid buf";
        return false;
    }
    if (items.empty() || (int)items.size() > ps.max_rows) {
        reset_half_stepped_items();
        err = "pipeline_launch_stage1: invalid item count " + std::to_string(items.size());
        return false;
    }
    if (!retire_pipe_stage1(buf, &err)) {
        reset_half_stepped_items();
        return false;
    }
    if (!ps.pending_g1_rb.empty() && !flush_pending_g1_rollbacks(err, /*sync_stream=*/false)) {
        reset_half_stepped_items();
        return false;
    }

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int V = cfg_.vocab_size;
    const int n_items = (int)items.size();
    int T_total = 0;
    bool any_multi = false;
    for (int i = 0; i < n_items; ++i) {
        const int cnt = std::max(1, items[(size_t)i].count);
        if (cnt > 1) any_multi = true;
        T_total += cnt;
    }
    if (T_total > ps.max_rows) {
        reset_half_stepped_items();
        err = "pipeline_launch_stage1: total rows " + std::to_string(T_total) +
              " exceeds pipeline max_rows " + std::to_string(ps.max_rows);
        return false;
    }

    const bool gpu_filter_on = nc_gpu_filter_enabled();
    const bool capture_taps = ps.s0_has_taps[buf] && ps.df2_pipe_ready && impl_->df2_n_taps > 0;

    Impl::PipeGroupMeta meta;
    meta.buf = buf;
    meta.total_rows = T_total;
    meta.has_taps = capture_taps;
    meta.slot_ids.reserve(items.size());
    meta.row_offs.reserve(items.size());
    meta.row_cnts.reserve(items.size());
    meta.pos_start.reserve(items.size());
    meta.tok_ids.reserve((size_t)T_total);
    meta.logit_row_of_item.assign((size_t)T_total, -1);
    meta.argmax_row_of_item.assign((size_t)T_total, -1);
    meta.filt_row_of_item.assign((size_t)T_total, -1);
    meta.d_logit_row_of_item.assign((size_t)T_total, -1);

    std::vector<int> row_offs(items.size());
    std::vector<int> row_cnts(items.size(), 1);
    std::vector<int> req_item_idx;
    std::vector<int> req_full_row;
    std::vector<int> req_am_row;
    std::vector<int> req_filt_row;
    std::vector<float> req_filt_temp;
    std::vector<float> req_filt_min_p;
    req_item_idx.reserve((size_t)T_total);
    req_full_row.reserve((size_t)T_total);
    req_am_row.reserve((size_t)T_total);
    req_filt_row.reserve((size_t)T_total);
    req_filt_temp.reserve((size_t)T_total);
    req_filt_min_p.reserve((size_t)T_total);

    int flat_off = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[(size_t)i];
        const int cnt = std::max(1, it.count);
        meta.slot_ids.push_back(it.slot);
        meta.row_offs.push_back(flat_off);
        meta.row_cnts.push_back(cnt);
        meta.pos_start.push_back((it.slot >= 0 && it.slot < (int)impl_->slots.size())
                                 ? impl_->slots[(size_t)it.slot].cur_pos : 0);
        row_offs[(size_t)i] = flat_off;
        row_cnts[(size_t)i] = cnt;
        const bool multi_out = (it.out_row_greedy_ids != nullptr || it.out_row_logits != nullptr || it.out_row_cands != nullptr);
        for (int r = 0; r < cnt; ++r) {
            const int flat = flat_off + r;
            meta.tok_ids.push_back(it.token_ids ? it.token_ids[r] : -1);
            const bool want_row = multi_out || (r == cnt - 1);
            if (!want_row) continue;
            const bool has_filt_dst = (it.out_row_cands != nullptr) || (r == cnt - 1 && it.out_filtered_cands != nullptr);
            const bool has_full_dst = (it.out_row_logits != nullptr) || (r == cnt - 1 && it.out_last_logits != nullptr);
            const bool has_am_dst   = (it.out_row_greedy_ids != nullptr) || (r == cnt - 1 && it.out_greedy_id != nullptr);
            const bool use_filt = gpu_filter_on && it.need_full_logits && has_filt_dst && !has_am_dst &&
                                  it.sample_temp > 0.0f && it.sample_min_p > 0.0f && it.sample_min_p < 1.0f;
            if (use_filt) {
                meta.d_logit_row_of_item[(size_t)flat] = (int)req_item_idx.size();
                meta.filt_row_of_item[(size_t)flat] = meta.n_filt;
                req_item_idx.push_back(flat);
                req_full_row.push_back(-1);
                req_am_row.push_back(-1);
                req_filt_row.push_back(meta.n_filt);
                req_filt_temp.push_back(it.sample_temp);
                req_filt_min_p.push_back(it.sample_min_p);
                meta.n_filt++;
            } else if (it.need_full_logits && has_full_dst) {
                meta.d_logit_row_of_item[(size_t)flat] = (int)req_item_idx.size();
                meta.logit_row_of_item[(size_t)flat] = meta.n_full_logits;
                req_item_idx.push_back(flat);
                req_full_row.push_back(meta.n_full_logits);
                req_am_row.push_back(-1);
                req_filt_row.push_back(-1);
                req_filt_temp.push_back(0.0f);
                req_filt_min_p.push_back(0.0f);
                meta.n_full_logits++;
            } else if (has_am_dst) {
                meta.d_logit_row_of_item[(size_t)flat] = (int)req_item_idx.size();
                meta.argmax_row_of_item[(size_t)flat] = meta.n_argmax;
                req_item_idx.push_back(flat);
                req_full_row.push_back(-1);
                req_am_row.push_back(meta.n_argmax);
                req_filt_row.push_back(-1);
                req_filt_temp.push_back(0.0f);
                req_filt_min_p.push_back(0.0f);
                meta.n_argmax++;
            }
        }
        flat_off += cnt;
    }

    ps.s1_meta = meta;
    ps.s1_ok = true;
    ps.s1_err.clear();
    ps.s1_stats.reset();
    ps.s1_last_ms = 0.0f;
    ps.s1_launched = true;

    const std::vector<int> slot_ids = meta.slot_ids;
    const int n_full = meta.n_full_logits;
    const int n_am = meta.n_argmax;
    const int n_filt = meta.n_filt;

    auto& hs = impl_->duo.share;
    bool can_share = false;
    if (hs.eligible && n_filt > 0 && n_filt <= Impl::HeadShare::kMaxRows && n_full == 0 && n_am == 0) {
        can_share = true;
        hs.n = n_filt;
        for (int j = 0; j < n_filt; ++j) {
            hs.temp[j] = req_filt_temp[(size_t)j];
            hs.min_p[j] = req_filt_min_p[(size_t)j];
        }
    }
    hs.ok = false;
    hs.active_V0 = 0;
    hs.set_state(can_share ? Impl::HeadShare::UNDECIDED : Impl::HeadShare::OFF);
    const bool wait_s0 = can_share && expect_stage0 && !ps.s0_launched;

    ps.w1.launch([this, can_share, wait_s0, any_multi, capture_taps,
                  slot_ids = std::move(slot_ids), row_offs = std::move(row_offs),
                  row_cnts = std::move(row_cnts), req_item_idx = std::move(req_item_idx),
                  req_full_row = std::move(req_full_row), req_am_row = std::move(req_am_row),
                  req_filt_row = std::move(req_filt_row), req_filt_temp = std::move(req_filt_temp),
                  req_filt_min_p = std::move(req_filt_min_p),
                  T_total, buf, H, R, V, n_full, n_am, n_filt]() {
        auto& p = impl_->pipe;
        auto& g0 = impl_->gpus[0];
        auto& g1 = impl_->gpus[1];
        auto& hs = impl_->duo.share;
        Impl::HeadShareCloser share_closer{hs};
        Impl::ScopedPendingRouteGuard route_guard(&g1);
        cudaError_t ce = cudaSetDevice(g1.dev_id);
        if (ce != cudaSuccess) {
            p.s1_ok = false;
            p.s1_err = std::string("stage1 cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return;
        }
        const size_t sbytes = (size_t)T_total * (size_t)R * (size_t)H * sizeof(float);
        if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
            ce = cudaStreamWaitEvent(p.bridge_h2d_stream, p.ev_s0_done[buf], 0);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(p.d_streams[buf], p.h_bridge[buf], sbytes, cudaMemcpyHostToDevice, p.bridge_h2d_stream);
            }
            if (ce == cudaSuccess) ce = cudaEventRecord(p.ev_bridge_h2d[buf], p.bridge_h2d_stream);
            if (ce == cudaSuccess) {
                p.bridge_h2d_recorded[buf].store(true, std::memory_order_release);
                ce = cudaStreamWaitEvent(g1.stream, p.ev_bridge_h2d[buf], 0);
            }
            if (ce != cudaSuccess) {
                p.s1_ok = false;
                p.s1_err = std::string("stage1 bridge H2D failed: ") + cudaGetErrorString(ce);
                return;
            }
        } else {
            cudaStreamWaitEvent(g1.stream, p.ev_s0_done[buf], 0);
        }

        cudaEventRecord(p.ev_s1_t0[buf], g1.stream);
        const int n_t1 = (capture_taps && p.d_taps_g1[buf] && impl_->df2_n_taps > 0)
            ? std::max(0, impl_->df2_n_taps - impl_->df2_taps_g0) : 0;
        PipeTapSpec tap1;
        const PipeTapSpec* tap1_ptr = nullptr;
        if (n_t1 > 0) {
            tap1.dst = p.d_taps_g1[buf];
            tap1.tap_blocks = impl_->df2_tap_blocks.data();
            tap1.n_block_taps = (int)impl_->df2_tap_blocks.size();
            tap1.tap_offset = impl_->df2_taps_g0;
            tap1.n_taps_stride = n_t1;
            tap1_ptr = &tap1;
        }
        if (!run_stage_blocks(1, p.d_streams[buf], slot_ids, row_offs, row_cnts, T_total,
                              p.s1_stats, p.s1_err, nullptr, any_multi ? buf : -1, tap1_ptr)) {
            p.s1_ok = false;
            return;
        }

        const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
        const int n_req = (int)req_item_idx.size();
        bool contig_req = (n_req == T_total);
        for (int j = 0; j < n_req && contig_req; ++j) {
            if (req_item_idx[(size_t)j] != j) contig_req = false;
        }
        uint8_t* head_q8 = (contig_req && T_total <= NC_KQUANT_GEMV_MAX_M && g1.d_act_q8 != nullptr &&
                            nc_qtype_is_kquant(g1.output_w.qtype)) ? g1.d_act_q8 : nullptr;

        nc_wide_read_rmsnorm(p.d_streams[buf], g1.d_readout_logit,
                             g1.d_final_norm_w, g1.d_final_h,
                             T_total, H, R, cfg_.norm_eps, g1.stream, cfg_.is_gguf, head_q8);
        if (n_t1 > 0) {
            nc_bf16_to_f32_strided(g1.d_final_h,
                                   p.d_taps_g1[buf] + (size_t)(n_t1 - 1) * (size_t)H,
                                   T_total, H, n_t1 * H, g1.stream);
            const size_t t1_bytes = (size_t)T_total * (size_t)n_t1 * (size_t)H * sizeof(float);
            cudaEventRecord(p.ev_s1_taps[buf], g1.stream);
            cudaStreamWaitEvent(g1.copy_stream, p.ev_s1_taps[buf], 0);
            if (impl_->p2p_pair[1]) {
                ce = cudaMemcpyPeerAsync(p.d_taps_g1_on_g0[buf], g0.dev_id,
                                         p.d_taps_g1[buf], g1.dev_id, t1_bytes, g1.copy_stream);
            } else if (g0.dev_id == g1.dev_id) {
                ce = cudaMemcpyAsync(p.d_taps_g1_on_g0[buf], p.d_taps_g1[buf], t1_bytes,
                                     cudaMemcpyDeviceToDevice, g1.copy_stream);
            } else {
                ce = cudaMemcpyAsync(p.h_taps_bridge[buf], p.d_taps_g1[buf], t1_bytes,
                                     cudaMemcpyDeviceToHost, g1.copy_stream);
            }
            if (ce != cudaSuccess) {
                p.s1_ok = false;
                p.s1_err = std::string("stage1 tap copy failed: ") + cudaGetErrorString(ce);
                return;
            }
        }

        if (impl_->drafter_configured) {
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                auto& sl = impl_->slots[(size_t)slot_ids[i]];
                const int last_row = row_offs[i] + row_cnts[i] - 1;
                const __nv_bfloat16* last_h = g1.d_final_h + (size_t)last_row * H;
                cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
            }
        }

        int V0 = 0;
        if (n_req > 0) {
            const __nv_bfloat16* head_in = g1.d_final_h;
            if (!contig_req) {
                for (int j = 0; j < n_req; ++j) {
                    const int src_row = req_item_idx[(size_t)j];
                    cudaMemcpyAsync(g1.d_normed + (size_t)j * H, g1.d_final_h + (size_t)src_row * H,
                                    (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
                }
                head_in = g1.d_normed;
            }
            // GPU 0 takes rows [0, V0) when its next step has been launched by now; else this card does them all.
            if (can_share) {
                V0 = hs.wait_decide(wait_s0);
            }
            if (V0 > 0) {
                ce = cudaMemcpyAsync(hs.h_hidden[buf], head_in, (size_t)n_req * (size_t)H * 2u, cudaMemcpyDeviceToHost, g1.stream);
                if (ce == cudaSuccess) ce = cudaEventRecord(hs.ev_hidden[buf], g1.stream);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("stage1 hidden D2H failed: ") + cudaGetErrorString(ce);
                    return;
                }
                hs.set_state(Impl::HeadShare::READY);
            }
            const int V1 = V - V0;
            nc_linear_f32(g1.cublas, head_in, Impl::nc_linear_row_slice(g1.output_w, V0, V1), p.d_logits[buf], n_req,
                          g1.d_fp8_deq, g1.stream, head_q8, g1.d_act_q8, g1.fp8_deq_elems);

            for (int j = 0; j < n_req; ++j) {
                if (req_am_row[(size_t)j] >= 0) {
                    const int am = req_am_row[(size_t)j];
                    nc_argmax_f32(p.d_logits[buf] + (size_t)j * V, V,
                                  p.d_argmax_id[buf] + am, p.d_argmax_val[buf] + am, g1.stream);
                } else if (req_filt_row[(size_t)j] >= 0) {
                    const int fr = req_filt_row[(size_t)j];
                    nc_filter_logits_f32(p.d_logits[buf] + (size_t)j * V1, V1,
                                         req_filt_temp[(size_t)j], req_filt_min_p[(size_t)j],
                                         p.d_cand_max[buf] + (size_t)fr * Impl::PipeState::kPipeArgmaxPad,
                                         p.d_cand_cnt[buf] + fr,
                                         p.d_cand_val[buf] + (size_t)fr * Impl::PipeState::kPipeMaxCand,
                                         p.d_cand_id[buf] + (size_t)fr * cand_id_stride,
                                         Impl::PipeState::kPipeMaxCand, g1.stream);
                }
            }
        }
        cudaEventRecord(p.ev_s1_t1[buf], g1.stream);
        p.s1_t1_recorded[buf].store(true, std::memory_order_release);

        if (n_full > 0 || n_am > 0 || n_filt > 0) {
            cudaEventRecord(p.ev_s1_logits[buf], g1.stream);
            cudaStreamWaitEvent(g1.copy_stream, p.ev_s1_logits[buf], 0);
            for (int j = 0; j < n_req; ++j) {
                if (req_full_row[(size_t)j] >= 0) {
                    const int fl = req_full_row[(size_t)j];
                    ce = cudaMemcpyAsync(p.h_logits[buf] + (size_t)fl * V,
                                         p.d_logits[buf] + (size_t)j * V,
                                         (size_t)V * sizeof(float),
                                         cudaMemcpyDeviceToHost, g1.copy_stream);
                    if (ce != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("stage1 logits D2H failed: ") + cudaGetErrorString(ce);
                        return;
                    }
                }
            }
            if (n_am > 0) {
                ce = cudaMemcpyAsync(p.h_argmax_id[buf], p.d_argmax_id[buf],
                                     (size_t)n_am * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, g1.copy_stream);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("stage1 argmax D2H failed: ") + cudaGetErrorString(ce);
                    return;
                }
            }
            if (n_filt > 0) {
                ce = cudaMemcpyAsync(p.h_cand_cnt[buf], p.d_cand_cnt[buf],
                                     (size_t)n_filt * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, g1.copy_stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(p.h_cand_val[buf], p.d_cand_val[buf],
                                         (size_t)n_filt * Impl::PipeState::kPipeMaxCand * sizeof(float),
                                         cudaMemcpyDeviceToHost, g1.copy_stream);
                }
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(p.h_cand_id[buf], p.d_cand_id[buf],
                                         (size_t)n_filt * cand_id_stride * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, g1.copy_stream);
                }
                if (V0 > 0) {
                    for (int fr = 0; fr < n_filt && ce == cudaSuccess; ++fr) {
                        ce = cudaMemcpyAsync(hs.h_max[buf] + Impl::HeadShare::kMaxRows + fr,
                                             p.d_cand_max[buf] + (size_t)fr * Impl::PipeState::kPipeArgmaxPad,
                                             sizeof(float), cudaMemcpyDeviceToHost, g1.copy_stream);
                    }
                }
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("stage1 cand D2H failed: ") + cudaGetErrorString(ce);
                    return;
                }
            }
        }
        if (n_full > 0 || n_am > 0 || n_filt > 0 || n_t1 > 0) {
            cudaEventRecord(p.ev_d2h_done[buf], g1.copy_stream);
        }

        if (!g1.pending_route_ids.empty()) {
            ce = cudaStreamSynchronize(g1.stream);
            if (ce != cudaSuccess) {
                p.s1_ok = false;
                p.s1_err = std::string("stage1 sync failed: ") + cudaGetErrorString(ce);
                return;
            }
            Impl::drain_pending_route_ids(g1, p.s1_stats);
        }
        route_guard.dismiss();
    });
    return true;
}

void NcEngine::pipeline_cancel_head_share() {
    if (impl_) impl_->duo.share.close();
}

void NcEngine::pipeline_wait_stages(bool& s0_ok, std::string& s0_err, bool& s1_ok, std::string& s1_err) {
    auto& ps = impl_->pipe;
    const bool had_s0 = ps.s0_launched;
    const bool had_s1 = ps.s1_launched;
    auto& hs = impl_->duo.share;
    if (!had_s0) hs.close();
    if (had_s0) ps.w0.wait();
    if (had_s1) ps.w1.wait();
    const bool hs_was_ready = (hs.state.load(std::memory_order_acquire) == Impl::HeadShare::READY);
    const bool shared = had_s1 && ps.s1_ok && hs_was_ready;
    if (shared) {
        if (!hs.ok) {
            ps.s1_ok = false;
            ps.s1_err = "stage1: GPU 0's part of the output head failed";
        } else {
            const int used_V0 = hs.active_V0;
            ps.s1_meta.V0 = used_V0;
            ps.s1_meta.hs_pending = true;
            hs.last_V0 = used_V0;
            stats_.head_share_steps++;
            if (had_s0 && ps.s0_ok) {
                ps.s1_meta.hs_n0 = std::min(ps.s0_rows, Impl::HeadShare::kMaxRows);
                ps.s1_meta.hs_n1 = std::min(hs.n, Impl::HeadShare::kMaxRows);
                ps.s1_meta.hs_s0_buf = ps.s0_buf;
            }
        }
    }
    hs.set_state(Impl::HeadShare::OFF);

    auto merge_stats = [&](const NcStats& d) {
        stats_.total_expert_lookups += d.total_expert_lookups;
        stats_.vram_expert_hits     += d.vram_expert_hits;
        stats_.peer_expert_hits     += d.peer_expert_hits;
        stats_.cpu_expert_misses    += d.cpu_expert_misses;
        stats_.pcie_cold_experts    += d.pcie_cold_experts;
        stats_.lru_promotions       += d.lru_promotions;
        stats_.inline_promotions    += d.inline_promotions;
        stats_.gpu_route_layers     += d.gpu_route_layers;
        stats_.expert_stream_layers += d.expert_stream_layers;
    };

    // Delayed card 1 rollbacks: after stage 1 of the other group, before stage 1 of their own.
    ps.s1_launched = false;
    std::string rb_err;
    if (!flush_pending_g1_rollbacks(rb_err, /*sync_stream=*/false) && ps.s0_ok) {
        for (int s : ps.s0_slot_ids) {
            if (impl_->slots[(size_t)s].cur_pos == 0) {   // the failed rollback reset this chat
                ps.s0_ok = false;
                ps.s0_err = rb_err;
            }
        }
    }

    s0_ok = true;
    s0_err.clear();
    if (had_s0) {
        s0_ok = ps.s0_ok;
        s0_err = ps.s0_err;
        merge_stats(ps.s0_stats);
        if (s0_ok) {
            ps.s0_ticks++;
        } else {
            auto& g0 = impl_->gpus[0];
            cudaSetDevice(g0.dev_id);
            cudaStreamSynchronize(g0.stream);
            if (ps.s0_buf >= 0 && ps.s0_buf <= 1) ps.s0_slot_ids_buf[ps.s0_buf].clear();
            for (int s : ps.s0_slot_ids) invalidate_and_reset_slot(s);
        }
    }

    s1_ok = true;
    s1_err.clear();
    if (had_s1) {
        s1_ok = ps.s1_ok;
        s1_err = ps.s1_err;
        merge_stats(ps.s1_stats);
        if (s1_ok) {
            ps.s1_ticks++;
            for (size_t i = 0; i < ps.s1_meta.slot_ids.size(); ++i) {
                const int s = ps.s1_meta.slot_ids[i];
                const int off = (i < ps.s1_meta.row_offs.size()) ? ps.s1_meta.row_offs[i] : (int)i;
                const int cnt = (i < ps.s1_meta.row_cnts.size()) ? ps.s1_meta.row_cnts[i] : 1;
                auto& sl = impl_->slots[(size_t)s];
                sl.cur_pos += cnt;
                for (int r = 0; r < cnt; ++r) {
                    const int tk = ps.s1_meta.tok_ids[(size_t)(off + r)];
                    sl.active_tokens.push_back(tk);
                    if (s == 0) active_tokens_.push_back(tk);
                }
                if (s >= 0 && s < (int)ps.slot_half_stepped.size()) {
                    ps.slot_half_stepped[(size_t)s] = 0;
                }
                if (s == 0) {
                    cur_pos_ = sl.cur_pos;
                }
            }
            const int b = ps.s1_meta.buf;
            ps.d2h_meta[b] = ps.s1_meta;
            ps.d2h_meta[b].s1_pending = true;
            ps.d2h_meta[b].d2h_pending = (ps.s1_meta.n_full_logits > 0 || ps.s1_meta.n_argmax > 0 ||
                                          ps.s1_meta.n_filt > 0 || ps.s1_meta.has_taps);
        } else {
            auto& g1 = impl_->gpus[1];
            cudaSetDevice(g1.dev_id);
            if (ps.bridge_h2d_stream) cudaStreamSynchronize(ps.bridge_h2d_stream);
            cudaStreamSynchronize(g1.stream);
            cudaStreamSynchronize(g1.copy_stream);
            if (hs_was_ready && impl_->gpus.size() >= 1) {
                auto& g0 = impl_->gpus[0];
                cudaSetDevice(g0.dev_id);
                cudaStreamSynchronize(g0.stream);
            }
            const int b = ps.s1_meta.buf;
            if (b >= 0 && b <= 1 && ps.s0_slot_ids_buf[b] == ps.s1_meta.slot_ids) retire_pipe_stage0(b);  // or it hits the slots' next chats
            for (int s : ps.s1_meta.slot_ids) invalidate_and_reset_slot(s);
        }
    }
    if (had_s0 && had_s1 && s0_ok && s1_ok) {
        ps.overlap_ticks++;
    }
    ps.s0_slot_ids.clear();
    ps.s0_buf = -1;
    ps.s0_launched = false;
}

// Candidates of one chat from both cards' parts of the head. used = false: the caller reads the full logits.
bool NcEngine::merge_head_share(int buf, int fr, int V0, float temp, float min_p,
                                std::vector<std::pair<float, int>>& out, bool& used, std::string& err) {
    auto& ps = impl_->pipe;
    auto& hs = impl_->duo.share;
    constexpr int C = Impl::PipeState::kPipeMaxCand;
    constexpr size_t S = (size_t)(C + Impl::PipeState::kPipeArgmaxPad);
    float* h_val[2] = {hs.h_val[buf] + (size_t)fr * C, ps.h_cand_val[buf] + (size_t)fr * C};
    int32_t* h_id[2] = {hs.h_id[buf] + (size_t)fr * S, ps.h_cand_id[buf] + (size_t)fr * S};
    const int cnt[2] = {hs.h_cnt[buf][fr], ps.h_cand_cnt[buf][fr]};
    std::vector<float> val[2];
    std::vector<int32_t> id[2];
    for (int k = 0; k < 2; ++k) {
        if (cnt[k] <= 0 || cnt[k] > C) continue;
        val[k].assign(h_val[k], h_val[k] + cnt[k]);
        id[k].assign(h_id[k], h_id[k] + cnt[k]);
    }
    auto redo = [&](int k, float global_max, int& out_cnt, std::vector<float>& vals, std::vector<int32_t>& ids, std::string& rerr) -> bool {
        stats_.head_share_redos++;
        const int V_part = (k == 0) ? V0 : cfg_.vocab_size - V0;
        const float* d_log = ((k == 0) ? hs.d_logits[buf] : ps.d_logits[buf]) + (size_t)fr * V_part;
        int32_t* d_cnt = ((k == 0) ? hs.d_cnt[buf] : ps.d_cand_cnt[buf]) + fr;
        float* d_val = ((k == 0) ? hs.d_val[buf] : ps.d_cand_val[buf]) + (size_t)fr * C;
        int32_t* d_id = ((k == 0) ? hs.d_id[buf] : ps.d_cand_id[buf]) + (size_t)fr * S;
        cudaStream_t st = (k == 0) ? hs.redo_stream : ps.fallback_copy_stream;
        cudaError_t ce = cudaSetDevice(impl_->gpus[(size_t)k].dev_id);
        if (ce == cudaSuccess) {
            nc_filter_logits_given_max_f32(d_log, V_part, temp, min_p, global_max, d_cnt, d_val, d_id, C, st);
            ce = cudaGetLastError();
        }
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(&out_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_val[k], d_val, (size_t)C * sizeof(float), cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_id[k], d_id, (size_t)C * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) { rerr = std::string("head share redo failed: ") + cudaGetErrorString(ce); return false; }
        const int m = (out_cnt > 0 && out_cnt <= C) ? out_cnt : 0;
        vals.assign(h_val[k], h_val[k] + m);
        ids.assign(h_id[k], h_id[k] + m);
        return true;
    };
    return nc_duo_merge_filter_halves(V0, temp, min_p, C,
                                      hs.h_max[buf][fr], cnt[0], val[0], id[0],
                                      hs.h_max[buf][Impl::HeadShare::kMaxRows + fr], cnt[1], val[1], id[1],
                                      redo, out, used, err);
}

bool NcEngine::pipeline_collect_logits(const std::vector<NcBatchItem>& items, int buf, std::string& err) {
    if (!pipeline_active() || buf < 0 || buf > 1) {
        err = "pipeline_collect_logits: invalid state";
        return false;
    }
    auto& ps = impl_->pipe;
    auto& dm = ps.d2h_meta[buf];
    if (!retire_pipe_stage1(buf, &err)) {
        return false;
    }
    const int V = cfg_.vocab_size;
    const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
    bool dev1_set = false;
    auto& g1 = impl_->gpus[1];
    auto& hs = impl_->duo.share;
    const int V0 = dm.V0, V1 = V - V0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        const int off = (i < dm.row_offs.size()) ? dm.row_offs[i] : (int)i;
        const int cnt = (i < dm.row_cnts.size()) ? dm.row_cnts[i] : std::max(1, it.count);
        for (int r = 0; r < cnt; ++r) {
            const size_t flat = (size_t)(off + r);
            if (flat >= dm.logit_row_of_item.size()) break;
            const int fl = dm.logit_row_of_item[flat];
            const int am = dm.argmax_row_of_item[flat];
            const int fr = (flat < dm.filt_row_of_item.size()) ? dm.filt_row_of_item[flat] : -1;
            auto* dst_cands  = it.out_row_cands ? &it.out_row_cands[r] : ((r == cnt - 1) ? it.out_filtered_cands : nullptr);
            auto* dst_logits = it.out_row_logits ? &it.out_row_logits[r] : ((r == cnt - 1) ? it.out_last_logits : nullptr);
            int*  dst_greedy = it.out_row_greedy_ids ? &it.out_row_greedy_ids[r] : ((r == cnt - 1) ? it.out_greedy_id : nullptr);

            if (fr >= 0 && dst_cands) {
                const int32_t ccnt = ps.h_cand_cnt[buf][fr];
                bool merged = false;
                if (V0 > 0 && !merge_head_share(buf, fr, V0, it.sample_temp, it.sample_min_p, *dst_cands, merged, err)) return false;
                if (merged) {
                    if (dst_logits) dst_logits->clear();
                } else if (V0 == 0 && ccnt > 0 && ccnt <= Impl::PipeState::kPipeMaxCand) {
                    const float* vals = ps.h_cand_val[buf] + (size_t)fr * Impl::PipeState::kPipeMaxCand;
                    const int32_t* ids = ps.h_cand_id[buf] + (size_t)fr * cand_id_stride;
                    dst_cands->resize((size_t)ccnt);
                    for (int k = 0; k < ccnt; ++k) {
                        (*dst_cands)[(size_t)k] = {vals[k], (int)ids[k]};
                    }
                    if (dst_logits) dst_logits->clear();
                } else {
                    dst_cands->clear();
                    if (dst_logits) {
                        const int d_row = dm.d_logit_row_of_item[flat];
                        if (!dev1_set) {
                            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
                            dev1_set = true;
                        }
                        float* h_dst = ps.h_logits[buf] + (size_t)(dm.n_full_logits + fr) * V;
                        cudaError_t ce = cudaMemcpyAsync(h_dst + V0,
                                                         ps.d_logits[buf] + (size_t)d_row * V1,
                                                         (size_t)V1 * sizeof(float),
                                                         cudaMemcpyDeviceToHost, ps.fallback_copy_stream);
                        if (ce == cudaSuccess) ce = cudaStreamSynchronize(ps.fallback_copy_stream);
                        if (V0 > 0) {
                            dev1_set = false;
                            if (ce == cudaSuccess) ce = cudaSetDevice(impl_->gpus[0].dev_id);
                            if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_dst, hs.d_logits[buf] + (size_t)fr * V0, (size_t)V0 * sizeof(float),
                                                                        cudaMemcpyDeviceToHost, hs.redo_stream);
                            if (ce == cudaSuccess) ce = cudaStreamSynchronize(hs.redo_stream);
                        }
                        if (ce != cudaSuccess) {
                            err = std::string("pipeline_collect_logits overflow fallback D2H failed: ") + cudaGetErrorString(ce);
                            return false;
                        }
                        dst_logits->assign(h_dst, h_dst + V);
                    }
                }
            } else if (fl >= 0 && it.need_full_logits && dst_logits) {
                if (dst_cands) dst_cands->clear();
                const float* src = ps.h_logits[buf] + (size_t)fl * V;
                dst_logits->assign(src, src + V);
                if (dst_greedy) {
                    int best = 0;
                    float bv = src[0];
                    for (int v = 1; v < V; ++v) {
                        if (src[v] > bv) { bv = src[v]; best = v; }
                    }
                    *dst_greedy = best;
                }
            } else if (am >= 0 && !it.need_full_logits && dst_greedy) {
                *dst_greedy = ps.h_argmax_id[buf][am];
            }
        }
    }
    return true;
}

bool NcEngine::pipeline_dflash2_active() const {
    if (!impl_ || !impl_->pipe.eligible || !Impl::df2_pipe_env_enabled()) return false;
    if (impl_->df2_pipe_stub && impl_->df2_pipe_max_drafts > 0) return true;
    return impl_->df2_loaded && impl_->pipe.df2_pipe_ready && impl_->df2_pipe_max_drafts > 0;
}

double NcEngine::pipeline_stage_ms(int s) const { return s ? impl_->pipe.s1_last_ms : impl_->pipe.s0_last_ms; }

int NcEngine::pipeline_dflash2_max_drafts() const {
    return pipeline_dflash2_active() ? impl_->df2_pipe_max_drafts : 0;
}

bool NcEngine::debug_enable_pipe_draft_stub(int max_drafts, PipeDraftStubFn fn, std::string& err) {
    if (!impl_ || !impl_->pipe.eligible) {
        err = "debug_enable_pipe_draft_stub: pipeline not active";
        return false;
    }
    if (!fn || max_drafts <= 0) {
        impl_->df2_pipe_stub = nullptr;
        return true;
    }
    const int md = std::clamp(max_drafts, 1, 3);
    // Widen pipeline buffers to P = min(8, max_chunk, max_grp * (1 + md)) if needed.
    auto& ps = impl_->pipe;
    const int max_grp = ((int)impl_->slots.size() + 1) / 2;
    const int want_P = std::max(ps.max_rows, std::min({opts_.max_chunk, 8, max_grp * (1 + md)}));
    if (want_P > ps.max_rows) {
        auto& g1 = impl_->gpus[1];
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        const size_t logits_elems = (size_t)want_P * (size_t)cfg_.vocab_size;
        const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
        for (int b = 0; b < 2; ++b) {
            if (ps.h_logits[b])    { cudaFreeHost(ps.h_logits[b]);    ps.h_logits[b] = nullptr; }
            if (ps.h_argmax_id[b]) { cudaFreeHost(ps.h_argmax_id[b]); ps.h_argmax_id[b] = nullptr; }
            if (ps.h_cand_cnt[b])  { cudaFreeHost(ps.h_cand_cnt[b]);  ps.h_cand_cnt[b] = nullptr; }
            if (ps.h_cand_val[b])  { cudaFreeHost(ps.h_cand_val[b]);  ps.h_cand_val[b] = nullptr; }
            if (ps.h_cand_id[b])   { cudaFreeHost(ps.h_cand_id[b]);   ps.h_cand_id[b] = nullptr; }
            if (!(ps.d_argmax_id[b]  = g1.dev_alloc<int32_t>((size_t)want_P, err))) return false;
            if (!(ps.d_argmax_val[b] = g1.dev_alloc<float>((size_t)want_P, err))) return false;
            if (!(ps.d_cand_max[b]   = g1.dev_alloc<float>((size_t)want_P * Impl::PipeState::kPipeArgmaxPad, err))) return false;
            if (!(ps.d_cand_cnt[b]   = g1.dev_alloc<int32_t>((size_t)want_P, err))) return false;
            if (!(ps.d_cand_val[b]   = g1.dev_alloc<float>((size_t)want_P * Impl::PipeState::kPipeMaxCand, err))) return false;
            if (!(ps.d_cand_id[b]    = g1.dev_alloc<int32_t>((size_t)want_P * cand_id_stride, err))) return false;
            if (b == 0 && want_P > g1.logits_cap) {
                if (!(ps.d_logits[0] = g1.dev_alloc<float>(logits_elems, err))) return false;
                ps.d_logits0_owned = true;
            } else if (b == 1) {
                if (!(ps.d_logits[1] = g1.dev_alloc<float>(logits_elems, err))) return false;
            }
            NC_CUDA_CHECK(cudaMallocHost(&ps.h_logits[b], logits_elems * sizeof(float)));
            NC_CUDA_CHECK(cudaMallocHost(&ps.h_argmax_id[b], (size_t)want_P * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_cnt[b], (size_t)want_P * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_val[b], (size_t)want_P * Impl::PipeState::kPipeMaxCand * sizeof(float)));
            NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_id[b], (size_t)want_P * cand_id_stride * sizeof(int32_t)));
        }
        ps.max_rows = want_P;
    }
    if (!impl_->alloc_pipe_hist(cfg_, ps.max_rows, err)) return false;
    impl_->df2_pipe_max_drafts = md;
    impl_->df2_pipe_max_rows = ps.max_rows;
    impl_->df2_pipe_stub = std::move(fn);
    impl_->ensure_df2_slot_vecs();
    return true;
}

bool NcEngine::debug_enable_duo_draft_stub(int max_drafts, PipeDraftStubFn fn, std::string& err) {
    if (!impl_) {
        err = "debug_enable_duo_draft_stub: engine not loaded";
        return false;
    }
    const bool single_mode = (impl_->gpus.size() == 1 && (int)impl_->slots.size() <= kDf2OneCardChats);
    if (!single_mode && !impl_->duo.eligible) {
        err = "debug_enable_duo_draft_stub: duo mode not active";
        return false;
    }
    impl_->drain_df2_pending();
    if (!fn || max_drafts <= 0) {
        impl_->df2_duo_stub = nullptr;
        impl_->df2_duo_max_drafts = 0;
        impl_->reset_df2_state(true);
        return true;
    }
    const int md = std::clamp(max_drafts, 1, NcDraftPace::kMaxDrafts);
    auto& g_head = impl_->gpus.back();
    if (g_head.logits_cap < Impl::DuoState::kMaxT) {
        const int new_cap = Impl::DuoState::kMaxT;
        NC_CUDA_CHECK(cudaSetDevice(g_head.dev_id));
        if (!(g_head.d_logits   = g_head.dev_alloc<float>((size_t)new_cap * (size_t)cfg_.vocab_size, err))) return false;
        if (!(g_head.d_cand_max = g_head.dev_alloc<float>((size_t)new_cap * 64u, err))) return false;
        if (!(g_head.d_cand_cnt = g_head.dev_alloc<int32_t>((size_t)new_cap, err))) return false;
        if (!(g_head.d_cand_val = g_head.dev_alloc<float>((size_t)new_cap * 1024u, err))) return false;
        if (!(g_head.d_cand_id  = g_head.dev_alloc<int32_t>((size_t)new_cap * (1024u + 64u), err))) return false;
        g_head.logits_cap = new_cap;
    }
    if (single_mode) {
        const bool need_hist_alloc = !impl_->df2_want;
        impl_->df2_want = true;
        auto& g0 = impl_->gpus[0];
        const size_t n_rows = (size_t)Impl::DuoState::kMaxT;
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        for (auto& sl : impl_->slots) {
            impl_->destroy_slot_graphs(sl);
            bool reallocated_hist = false;
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::GDP) continue;
                auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                if (!gs.q_conv_hist || need_hist_alloc) {
                    if (!(gs.q_conv_hist = g0.dev_alloc<__nv_bfloat16>(n_rows * (size_t)cfg_.gdp_q_dim() * 3u, err))) return false;
                    if (!(gs.k_conv_hist = g0.dev_alloc<__nv_bfloat16>(n_rows * (size_t)cfg_.gdp_k_dim() * 3u, err))) return false;
                    if (!(gs.v_conv_hist = g0.dev_alloc<__nv_bfloat16>(n_rows * (size_t)cfg_.gdp_v_dim() * 3u, err))) return false;
                    if (!(gs.ssm_hist    = g0.dev_alloc<float>(n_rows * (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                    reallocated_hist = true;
                }
            }
            if (reallocated_hist && sl.d_rb_desc[0]) {
                cudaFree(sl.d_rb_desc[0]);
                sl.d_rb_desc[0] = nullptr;
                sl.n_rb_desc[0] = 0;
                sl.rb_max_bytes[0] = 0;
            }
        }
    } else if (!impl_->df2_want || impl_->duo.readout_rows < Impl::DuoState::kMaxT) {
        impl_->df2_want = true;
        if (!debug_duo_reinit(err)) return false;
    }
    impl_->df2_duo_stub = std::move(fn);
    impl_->df2_duo_max_drafts = md;
    impl_->ensure_df2_slot_vecs();
    impl_->reset_df2_state(true);
    impl_->df2_pace = NcDraftPace{};
    if (single_mode) impl_->init_df2_slot_pace();
    impl_->h_spec_logits.resize((size_t)cfg_.vocab_size);
    impl_->df2_merged_cands.reserve((size_t)Impl::DuoState::kMaxCand * 2u);
    impl_->df2_val0.reserve(Impl::DuoState::kMaxCand);
    impl_->df2_val1.reserve(Impl::DuoState::kMaxCand);
    impl_->df2_id0.reserve(Impl::DuoState::kMaxCand);
    impl_->df2_id1.reserve(Impl::DuoState::kMaxCand);
    return true;
}

bool NcEngine::debug_enable_single_taps(const std::vector<int>& tap_blocks, std::string& err) {
    if (!impl_ || impl_->gpus.size() != 1) {
        err = "debug_enable_single_taps: requires 1-GPU engine";
        return false;
    }
    if (tap_blocks.empty()) {
        impl_->df2_single_taps_on = false;
        return true;
    }
    const int n_taps = (int)tap_blocks.size() + 1;
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    if (!impl_->d_df2_single_taps || impl_->df2_n_taps < n_taps) {
        const size_t elems = (size_t)Impl::DuoState::kMaxT * (size_t)n_taps * (size_t)cfg_.dim;
        if (!(impl_->d_df2_single_taps = g0.dev_alloc<float>(elems, err))) return false;
    }
    impl_->destroy_slot_graphs(impl_->slots[0]);
    impl_->df2_tap_blocks = tap_blocks;
    impl_->df2_n_taps = n_taps;
    impl_->df2_single_taps_on = true;
    return true;
}

bool NcEngine::debug_read_single_taps(int n_rows, std::vector<float>& out, std::string& err) const {
    if (!impl_ || impl_->gpus.size() != 1 || !impl_->d_df2_single_taps || impl_->df2_n_taps <= 0) {
        err = "debug_read_single_taps: single-card taps not active";
        return false;
    }
    if (n_rows <= 0 || n_rows > Impl::DuoState::kMaxT) {
        err = "debug_read_single_taps: invalid n_rows";
        return false;
    }
    auto& g0 = impl_->gpus[0];
    const size_t elems = (size_t)n_rows * (size_t)impl_->df2_n_taps * (size_t)cfg_.dim;
    out.resize(elems);
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
    NC_CUDA_CHECK(cudaMemcpy(out.data(), impl_->d_df2_single_taps, elems * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
}

bool NcEngine::apply_pipe_rollback_gpu(int slot, int buf, int gi, int hist_row, int new_pos, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size() || gi < 0 || gi >= (int)impl_->gpus.size()) {
        err = "apply_pipe_rollback_gpu: invalid slot or gpu";
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];
    auto& g = impl_->gpus[(size_t)gi];
    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
    const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim;

    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
    if (sl.d_pipe_rb_desc[buf][gi] == nullptr) {
        std::vector<NcRollbackDesc> descs;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& h = impl_->pipe_hist[buf][(size_t)bw.spec.gdp_idx];
            descs.push_back({gs.q_conv, h.q_conv_hist, (unsigned long long)(q_sz * 2u)});
            descs.push_back({gs.k_conv, h.k_conv_hist, (unsigned long long)(k_sz * 2u)});
            descs.push_back({gs.v_conv, h.v_conv_hist, (unsigned long long)(v_sz * 2u)});
            descs.push_back({gs.ssm,    h.ssm_hist,    (unsigned long long)(s_sz * 4u)});
        }
        if (!descs.empty()) {
            NcRollbackDesc* d_tmp = nullptr;
            cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
            if (de == cudaSuccess)
                de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
            if (de != cudaSuccess) {
                if (d_tmp) cudaFree(d_tmp);
                err = std::string("pipeline rollback descriptors: ") + cudaGetErrorString(de);
                return false;
            }
            sl.d_pipe_rb_desc[buf][gi] = d_tmp;
            sl.n_pipe_rb_desc[gi] = (int)descs.size();
        }
    }
    if (sl.d_pipe_rb_desc[buf][gi]) {
        nc_rollback_copy(sl.d_pipe_rb_desc[buf][gi], sl.n_pipe_rb_desc[gi],
                         hist_row, std::max({q_sz * 2u, k_sz * 2u, v_sz * 2u, s_sz * 4u}), g.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::DSA_MQA || bw.gpu_slot != gi) continue;
        auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
        if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, new_pos, g.stream);
        if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, new_pos, g.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

bool NcEngine::flush_pending_g1_rollbacks(std::string& err, bool sync_stream) {
    if (!impl_ || impl_->pipe.pending_g1_rb.empty()) return true;
    auto& ps = impl_->pipe;
    if (ps.s1_launched) {
        err = "flush_pending_g1_rollbacks: stage 1 is still running";
        return false;
    }
    auto pending = std::move(ps.pending_g1_rb);
    ps.pending_g1_rb.clear();
    bool ok = true;
    for (const auto& rb : pending) {
        std::string rerr;
        if (!apply_pipe_rollback_gpu(rb.slot, rb.buf, 1, rb.hist_row, rb.new_pos, rerr)) {
            if (ok) {
                ok = false;
                err = rerr;
            }
            invalidate_and_reset_slot(rb.slot);
        }
    }
    if (sync_stream && impl_->gpus.size() >= 2) {
        auto& g1 = impl_->gpus[1];
        cudaError_t ce = cudaSetDevice(g1.dev_id);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(g1.stream);
        if (ce != cudaSuccess) {
            if (ok) err = std::string("flush_pending_g1_rollbacks sync failed: ") + cudaGetErrorString(ce);
            ok = false;
            for (const auto& rb : pending) invalidate_and_reset_slot(rb.slot);
        }
    }
    return ok;
}

bool NcEngine::ensure_slot_g1_rollback_flushed(int slot, std::string& err) {
    if (!impl_ || !impl_->pipe.eligible || !impl_->pipe.has_pending_g1_rollback(slot)) return true;
    if (impl_->pipe.s1_launched) {
        err = "slot has pending card 1 rollback while stage 1 is running";
        return false;
    }
    return flush_pending_g1_rollbacks(err, /*sync_stream=*/true);
}

bool NcEngine::pipeline_commit_and_draft(const std::vector<NcPipeCommitItem>& commits, int buf,
                                         std::vector<int32_t>& out_drafts, std::vector<float>& out_probs,
                                         double* out_draft_ms, std::string& err,
                                         bool defer_g1_rollback) {
    if (out_draft_ms) *out_draft_ms = 0.0;
    out_drafts.assign(commits.size() * 3u, 0);
    out_probs.assign(commits.size() * 3u, -1.0f);   // below 0: this chat got no drafts
    if (!pipeline_active() || buf < 0 || buf > 1) {
        err = "pipeline_commit_and_draft: invalid state";
        return false;
    }
    auto& ps = impl_->pipe;
    const auto& dm = ps.d2h_meta[buf];
    const int H = cfg_.dim;
    const bool defer_g1 = (defer_g1_rollback || ps.s1_launched);
    impl_->drain_df2_pending();
    impl_->ensure_df2_slot_vecs();

    std::vector<int> draft_commit_idx;
    std::vector<int> which;
    std::vector<const float*> tap_ptrs;
    std::vector<int> n_new;
    std::vector<int64_t> pos0;
    std::vector<int32_t> anchors;

    for (size_t ci = 0; ci < commits.size(); ++ci) {
        const auto& cm = commits[ci];
        // Find matching entry in dm (the completed Stage 1 group for `buf`)
        int mi = -1;
        for (size_t j = 0; j < dm.slot_ids.size(); ++j) {
            if (dm.slot_ids[j] == cm.slot) { mi = (int)j; break; }
        }
        if (mi < 0) continue;
        const int s = cm.slot;
        auto& sl = impl_->slots[(size_t)s];
        const int off = (mi < (int)dm.row_offs.size()) ? dm.row_offs[(size_t)mi] : mi;
        const int sent = (mi < (int)dm.row_cnts.size()) ? dm.row_cnts[(size_t)mi] : 1;
        const int pstart = (mi < (int)dm.pos_start.size()) ? dm.pos_start[(size_t)mi] : (sl.cur_pos - sent);
        const int acc = std::clamp(cm.accepted, 0, sent - 1);
        const int committed = acc + 1;

        if (committed < sent) {
            const int new_pos = pstart + committed;
            if (!apply_pipe_rollback_gpu(s, buf, 0, off + acc, new_pos, err)) return false;
            if (impl_->gpus.size() >= 2) {
                if (defer_g1) {
                    ps.erase_pending_g1_rollback(s);
                    ps.pending_g1_rb.push_back({s, buf, off + acc, new_pos});
                } else {
                    if (!apply_pipe_rollback_gpu(s, buf, 1, off + acc, new_pos, err)) return false;
                }
            }
            sl.cur_pos = new_pos;
            if ((int)sl.active_tokens.size() > new_pos) sl.active_tokens.resize((size_t)new_pos);
            if (s == 0) {
                cur_pos_ = new_pos;
                if ((int)active_tokens_.size() > new_pos) active_tokens_.resize((size_t)new_pos);
            }
            if ((int)sl.prefix_kv.kv_tokens.size() > new_pos) sl.prefix_kv.kv_tokens.resize((size_t)new_pos);
            sl.clamp_saved_trunk(new_pos);
        }

        if (cm.want_draft && pipeline_dflash2_active() && (dm.has_taps || impl_->df2_pipe_stub)) {
            // Preserve drafter context across 1-chat <-> pipeline transitions when positions follow.
            if (impl_->df2_next_pos[(size_t)s] != pstart) {
                impl_->reset_df2_slot(s, false);
            } else if (impl_->df2_n_pend[(size_t)s] > 0) {
#if !defined(STRATA_USE_HIP)
                if (impl_->df2_loaded && impl_->df2) {
                    const int np = impl_->df2_n_pend[(size_t)s];
                    if (!impl_->df2->context(np, (int64_t)(pstart - np), err, s)) {
                        impl_->reset_df2_slot(s, false);
                        return false;
                    }
                }
#endif
                impl_->df2_n_pend[(size_t)s] = 0;
            }
            draft_commit_idx.push_back((int)ci);
            which.push_back(s);
            const float* tptr = (dm.has_taps && ps.d_taps_g0[buf])
                ? (ps.d_taps_g0[buf] + (size_t)off * (size_t)impl_->df2_n_taps * (size_t)H)
                : nullptr;
            tap_ptrs.push_back(tptr);
            n_new.push_back(committed);
            pos0.push_back((int64_t)pstart);
            anchors.push_back((int32_t)cm.last_token);
        }
    }

    if (which.empty()) return true;

    const auto t_d0 = std::chrono::steady_clock::now();
    if (impl_->df2_pipe_stub) {
        const int md = impl_->df2_pipe_max_drafts;
        for (size_t k = 0; k < which.size(); ++k) {
            const int ci = draft_commit_idx[k];
            int32_t d_tmp[3] = {0, 0, 0};
            float p_tmp[3] = {0.0f, 0.0f, 0.0f};
            impl_->df2_pipe_stub(which[k], pos0[k], n_new[k], anchors[k], md, d_tmp, p_tmp);
            for (int j = 0; j < 3; ++j) {
                out_drafts[(size_t)ci * 3u + (size_t)j] = (j < md) ? d_tmp[j] : 0;
                out_probs[(size_t)ci * 3u + (size_t)j]  = (j < md) ? p_tmp[j] : 0.0f;
            }
            impl_->df2_next_pos[(size_t)which[k]] = (int)pos0[k] + n_new[k];
            impl_->df2_n_pend[(size_t)which[k]] = 0;
        }
    } else {
#if !defined(STRATA_USE_HIP)
        const int n_t1 = std::max(0, impl_->df2_n_taps - impl_->df2_taps_g0);
        if (dm.has_taps && n_t1 > 0 && dm.total_rows > 0 && ps.d_taps_g0[buf] && ps.d_taps_g1_on_g0[buf]) {
            auto& g0 = impl_->gpus[0];
            auto& g1 = impl_->gpus[1];
            cudaStream_t df2_st = static_cast<cudaStream_t>(impl_->df2->stream());
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id && ps.h_taps_bridge[buf]) {
                const size_t t1_bytes = (size_t)dm.total_rows * (size_t)n_t1 * (size_t)H * sizeof(float);
                NC_CUDA_CHECK(cudaMemcpyAsync(ps.d_taps_g1_on_g0[buf], ps.h_taps_bridge[buf],
                                              t1_bytes, cudaMemcpyHostToDevice, df2_st));
            }
            const size_t w_b = (size_t)n_t1 * (size_t)H * sizeof(float);
            const size_t dpitch = (size_t)impl_->df2_n_taps * (size_t)H * sizeof(float);
            const cudaError_t ce = cudaMemcpy2DAsync(ps.d_taps_g0[buf] + (size_t)impl_->df2_taps_g0 * (size_t)H, dpitch,
                                                     ps.d_taps_g1_on_g0[buf], w_b,
                                                     w_b, (size_t)dm.total_rows, cudaMemcpyDeviceToDevice, df2_st);
            if (ce != cudaSuccess) {
                cudaStreamSynchronize(df2_st);  // the copy above still reads this buffer
                err = std::string("pipeline_commit_and_draft: tap copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        std::vector<int32_t> tmp_d(which.size() * 3u, 0);
        std::vector<float> tmp_p(which.size() * 3u, 0.0f);
        if (!impl_->df2->draft_batch(which.data(), (int)which.size(), tap_ptrs.data(),
                                     n_new.data(), pos0.data(), anchors.data(),
                                     tmp_d.data(), tmp_p.data(), err)) {
            for (int s : which) impl_->reset_df2_slot(s, false);
            cudaSetDevice(impl_->gpus[0].dev_id);
            cudaStreamSynchronize(static_cast<cudaStream_t>(impl_->df2->stream()));  // its copies still use this buffer
            return false;
        }
        for (size_t k = 0; k < which.size(); ++k) {
            const int ci = draft_commit_idx[k];
            for (int j = 0; j < 3; ++j) {
                out_drafts[(size_t)ci * 3u + (size_t)j] = tmp_d[k * 3u + (size_t)j];
                out_probs[(size_t)ci * 3u + (size_t)j]  = tmp_p[k * 3u + (size_t)j];
            }
            impl_->df2_next_pos[(size_t)which[k]] = (int)pos0[k] + n_new[k];
            impl_->df2_n_pend[(size_t)which[k]] = 0;
        }
#endif
    }
    if (out_draft_ms) {
        *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               NcEmitFilter* filter, int max_drafts) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err, filter, max_drafts);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter,
                               int max_drafts) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, filter, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter, int max_drafts) {
    if (impl_ && (impl_->df2_loaded || (bool)impl_->df2_duo_stub) && !impl_->slots.empty()) {
        NcMtpBatchSlot item;
        item.slot = 0;
        item.last_token = last_token;
        item.depth = depth;
        item.sp = sp;
        item.rng = rng;
        item.filter = filter;
        if (!step_dflash2(item, err)) return false;
        out_tokens = std::move(item.out_tokens);
        return true;
    }
    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    auto& sl = impl_->slots[0];
    out_tokens.clear();
    if (filter) filter->replaced = false;
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    const int hard_cap = std::min(draft_cap, std::max(0, opts_.max_ctx - sl.cur_pos - 1)); // history holds up to 1 + 5 = 6 positions
    depth = std::min(depth, hard_cap);
    const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk));
    const bool have_lookup = (sl.suffix_drafter && opts_.lookup_min_match > 0 && lookup_cap >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(sl.mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++sl.mtp_cooldown >= 16) {
                sl.mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(filter ? (*filter)(nxt) : nxt);
        route_guard.dismiss();
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = sl.cur_pos;
    const int saved_mtp_pos = sl.mtp_pos;

    std::vector<int> draft_ids;
    std::vector<NcSamplingDist> draft_dists;
    const bool use_draft_sample = (sp != nullptr && sp->temp > 0.0f && opts_.mtp_draft_sampling_enabled());
    const NcSamplingParams draft_sp = opts_.mtp_draft_sampling_params();
    int mtp_steps_run = 0;
    bool used_lookup = false;
    if (have_lookup) {
        Impl::sync_suffix_and_append(sl, sl.active_tokens, last_token);
        const int max_l = std::clamp(lookup_cap, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = sl.suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(filter ? (*filter)(nxt) : nxt);
            route_guard.dismiss();
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(sl.cur_pos, sl.mtp_pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped_slot(sl, need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        if (!impl_->ensure_kv_host_pinned_slot(0, need_mtp_kv, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        if (use_draft_sample) draft_dists.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = sl.d_saved_last_h;
        const bool use_draft_head = !gl.h_draft_vocab.empty();
        const NcLinearWeight& draft_w = use_draft_head ? gl.draft_output_w : gl.output_w;
        const int draft_V = use_draft_head ? gl.draft_output_w.N : cfg_.vocab_size;

        for (int d = 0; d < req_depth; ++d) {
            if (sl.mtp_pos >= opts_.max_ctx) break;
            impl_->run_mtp_step_slot(sl, gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            ++mtp_steps_run;
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, draft_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            const bool check_p_min = (opts_.mtp_draft_p_min > 0.0f && d >= opts_.mtp_draft_n_min);
            if (use_draft_sample) {
                if (check_p_min) {
                    nc_argmax_prob_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                    float prob = 0.0f;
                    NC_CUDA_CHECK(cudaMemcpyAsync(&prob, gl.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    if (prob < opts_.mtp_draft_p_min) break;
                }
                std::vector<float>& drow = impl_->h_spec_logits;
                drow.resize((size_t)draft_V);
                NC_CUDA_CHECK(cudaMemcpyAsync(drow.data(), gl.d_logits, (size_t)draft_V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                NcSamplingDist q;
                nc_sampling_dist(drow.data(), draft_V, draft_sp, q);
                int pred = nc_sample_dist(q, *rng);
                if (use_draft_head) {
                    if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                        err = "MTP draft head: sampled index " + std::to_string(pred) + " outside the " +
                              std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                        return false;
                    }
                    pred = gl.h_draft_vocab[(size_t)pred];
                    for (int& id : q.ids) id = gl.h_draft_vocab[(size_t)id];
                }
                draft_ids.push_back(pred);
                draft_dists.push_back(std::move(q));
                cur_tok = pred;
            } else {
                int pred = 0;
                if (check_p_min) {
                    nc_argmax_prob_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                    float prob = 0.0f;
                    NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(&prob, gl.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    if (prob < opts_.mtp_draft_p_min) break;
                } else {
                    nc_argmax_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                    NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                }
                if (use_draft_head) {
                    if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                        err = "MTP draft head: argmax index " + std::to_string(pred) + " outside the " +
                              std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                        return false;
                    }
                    pred = gl.h_draft_vocab[(size_t)pred];
                }
                draft_ids.push_back(pred);
                cur_tok = pred;
            }
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, sl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();
    // Pin before switching the MTP head off below, so a failure here leaves m.loaded as it was.
    const int need_verify_host = std::min(opts_.max_ctx, std::max(saved_pos, saved_mtp_pos) + Vlen);
    if (!impl_->ensure_kv_host_pinned_slot(0, need_verify_host, err)) return false;
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen <= NC_KQUANT_GEMV_MAX_M (depth <= 5 => Vlen <= 6) verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int32_t> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        impl_->drain_all_pending_route_ids(stats_);

        accepted = nc_greedy_verify_drafts(draft_ids, target_ids.data(), out_tokens, filter);
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, use_draft_sample ? &draft_dists : nullptr, V, *sp, target_logits, *rng, out_tokens, filter);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
        impl_->drain_all_pending_route_ids(stats_);
    }

    if (used_lookup) {
        if (!(filter && filter->replaced)) sl.suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        // Tokens written by the filter say nothing about the drafter.
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty() && !(filter && filter->replaced)) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            sl.mtp_accept_ema = 0.80 * sl.mtp_accept_ema + 0.20 * step_acc;
            if (sl.mtp_accept_ema >= 0.65) {
                sl.mtp_eff_depth = depth;
            } else if (sl.mtp_accept_ema >= 0.45) {
                sl.mtp_eff_depth = std::min(depth, 2);
            } else if (sl.mtp_accept_ema >= 0.25) {
                sl.mtp_eff_depth = 1;
            } else {
                sl.mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (sl.d_rb_desc[(size_t)gi] == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                sl.d_rb_desc[(size_t)gi] = d_tmp;
                sl.n_rb_desc[(size_t)gi] = (int)descs.size();
                sl.rb_max_bytes[(size_t)gi] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(sl.d_rb_desc[(size_t)gi], sl.n_rb_desc[(size_t)gi], accepted, sl.rb_max_bytes[(size_t)gi], g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        if (sl.gdp_on_helper && impl_->duo.eligible && impl_->duo.has_gdp_hist) {
            auto& ds = impl_->duo;
            for (int gi = 0; gi < 2; ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (ds.d_rb_desc[gi] == nullptr) {
                    std::vector<NcRollbackDesc> descs;
                    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                        const auto& bw = impl_->blocks[(size_t)b];
                        if (bw.spec.mixer != MixerKind::GDP || (1 - bw.gpu_slot) != gi) continue;
                        auto& gs = ds.gdp_states[(size_t)bw.spec.gdp_idx];
                        descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                        descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                        descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                        descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                    }
                    if (descs.empty()) continue;
                    NcRollbackDesc* d_tmp = nullptr;
                    cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                    if (de == cudaSuccess)
                        de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                    if (de != cudaSuccess) {
                        if (d_tmp) cudaFree(d_tmp);
                        err = std::string("duo MTP rollback descriptors: ") + cudaGetErrorString(de);
                        return false;
                    }
                    ds.d_rb_desc[gi] = d_tmp;
                    ds.n_rb_desc[gi] = (int)descs.size();
                    ds.rb_max_bytes[gi] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
                }
                nc_rollback_copy(ds.d_rb_desc[gi], ds.n_rb_desc[gi], accepted, ds.rb_max_bytes[gi], g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }
        }
        sl.cur_pos = saved_pos + accepted + 1;
        sl.active_tokens.resize((size_t)sl.cur_pos);
        cur_pos_ = sl.cur_pos;
        active_tokens_.resize((size_t)cur_pos_);
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, sl.cur_pos, g.stream);
            if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, sl.cur_pos, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                             opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && sl.mtp_pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - sl.mtp_pos);
                    impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                              opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                const int prev_mtp_pos = sl.mtp_pos;
                sl.mtp_pos = saved_mtp_pos + accepted + 1;
                if (sl.mtp_pos < prev_mtp_pos) {
                    sl.clamp_saved_mtp(sl.mtp_pos);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                    if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                        NC_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }
        cudaMemcpyAsync(sl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step_slot(sl, gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && sl.mtp_pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - sl.mtp_pos);
                impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                          opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else if (accepted > 0) {
            const int prev_mtp_pos = sl.mtp_pos;
            sl.mtp_pos = saved_mtp_pos + accepted;
            if (sl.mtp_pos < prev_mtp_pos) {
                sl.clamp_saved_mtp(sl.mtp_pos);
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                    NC_CUDA_CHECK(cudaGetLastError());
                }
            }
            if (sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step_slot(sl, gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                         gl.d_mtp_x, false, 0, stats_);
            }
        } else if (mtp_steps_run > 0) {
            // Step 0 already wrote last_token into sl.mtp_cache at saved_mtp_pos; keep sl.mtp_pos = saved_mtp_pos + 1.
            const int prev_mtp_pos = sl.mtp_pos;
            sl.mtp_pos = saved_mtp_pos + 1;
            if (sl.mtp_pos < prev_mtp_pos) {
                sl.clamp_saved_mtp(sl.mtp_pos);
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                    NC_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }
    if (!gl.pending_route_ids.empty()) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        Impl::drain_pending_route_ids(gl, stats_);
    }
    route_guard.dismiss();
    return true;
}

bool NcEngine::step_mtp_batch(std::vector<NcMtpBatchSlot>& batch, std::string& err) {
    if (batch.empty()) return true;
    if (impl_ && (impl_->df2_loaded || (bool)impl_->df2_duo_stub) && batch.size() == 1 &&
        batch[0].slot >= 0 && batch[0].slot < (int)impl_->slots.size()) {
        return step_dflash2(batch[0], err);
    }
    if (batch.size() > 1 && (int)batch.size() <= dflash2_turn_chats()) {
        // One card: every chat runs its own round in turn. A joint step cannot replay the captured graphs, and it checks no drafts.
        for (auto& item : batch) if (!step_dflash2(item, err)) return false;
        return true;
    }
    if (batch.size() == 1 && opts_.max_slots == 1 && batch[0].slot == 0) {
        const uint64_t prev_drafted = stats_.mtp_drafted + stats_.lookup_drafted;
        const uint64_t prev_accepted = stats_.mtp_accepted + stats_.lookup_accepted;
        batch[0].drafted = 0;
        batch[0].accepted = 0;
        if (!step_mtp_impl(batch[0].last_token, batch[0].depth, batch[0].sp, batch[0].rng, batch[0].out_tokens, err,
                           batch[0].filter)) {
            return false;
        }
        batch[0].drafted = (int)((stats_.mtp_drafted + stats_.lookup_drafted) - prev_drafted);
        batch[0].accepted = (int)((stats_.mtp_accepted + stats_.lookup_accepted) - prev_accepted);
        return true;
    }

    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    const size_t B = batch.size();
    const int H = cfg_.dim;
    const int V = cfg_.vocab_size;
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    std::vector<int> saved_pos(B, 0);
    std::vector<int> saved_mtp_pos(B, 0);
    std::vector<int> req_depth(B, 0);
    std::vector<int> eff_cap_depth(B, 0);
    std::vector<bool> used_lookup(B, false);
    std::vector<std::vector<int>> draft_ids(B);
    std::vector<std::vector<NcSamplingDist>> draft_dists(B);
    std::vector<bool> slot_stopped(B, false);
    std::vector<int> mtp_steps_run(B, 0);

    // Cap per-slot verify window so total tokens across all B slots fit in one forward pass (<= max_chunk)
    const int per_slot_chunk_cap = std::max(0, (opts_.max_chunk / std::max<int>(1, (int)B)) - 1);

    // Phase 1a: per-slot prompt-lookup drafting and adaptive depth computation
    int max_mtp_req = 0;
    std::vector<Impl::KvPinSnapshot> kv_pin_snaps;
    if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
        kv_pin_snaps.reserve(B);
    }
    auto rollback_kv_pins = [&]() {
        for (size_t j = kv_pin_snaps.size(); j > 0; --j) {
            impl_->restore_kv_host_pinned_slot(kv_pin_snaps[j - 1]);
        }
    };
    for (size_t i = 0; i < B; ++i) {
        auto& item = batch[i];
        item.out_tokens.clear();
        if (item.filter) item.filter->replaced = false;
        item.drafted = 0;
        item.accepted = 0;
        if (item.slot < 0 || item.slot >= (int)impl_->slots.size()) {
            rollback_kv_pins();
            err = "step_mtp_batch: invalid slot " + std::to_string(item.slot);
            return false;
        }
        auto& sl = impl_->slots[(size_t)item.slot];
        saved_pos[i] = sl.cur_pos;
        saved_mtp_pos[i] = sl.mtp_pos;

        int d = std::min(item.depth, std::min(5, std::max(0, opts_.max_ctx - sl.cur_pos - 1)));
        d = std::min(d, per_slot_chunk_cap);
        d = nc_max_verify_drafts(d, opts_.max_chunk);
        eff_cap_depth[i] = d;

        int rd = d;
        if (opts_.mtp_adaptive && impl_->mtp.loaded && d > 1) {
            rd = std::clamp(sl.mtp_eff_depth, 0, d);
            if (rd == 0) {
                if (++sl.mtp_cooldown >= 16) {
                    sl.mtp_cooldown = 0;
                    rd = 1;
                }
            }
        }
        req_depth[i] = rd;

        const bool have_lookup = (sl.suffix_drafter && opts_.lookup_min_match > 0 &&
                                  per_slot_chunk_cap >= 1 &&
                                  nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
        if (have_lookup) {
            Impl::sync_suffix_and_append(sl, sl.active_tokens, item.last_token);
            const int max_l = std::clamp(std::min(per_slot_chunk_cap,
                                                  nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk)), 1, 5);
            int32_t lbuf[5] = {};
            const int ln = sl.suffix_drafter->propose(max_l, lbuf);
            const int min_accept_len = (impl_->mtp.loaded && d >= 2) ? 2 : 1;
            if (ln >= min_accept_len && saved_pos[i] + 1 + ln < opts_.max_ctx) {
                draft_ids[i].reserve((size_t)ln);
                for (int k = 0; k < ln; ++k) draft_ids[i].push_back((int)lbuf[k]);
                used_lookup[i] = true;
            }
        }
        const int max_vlen = 1 + (used_lookup[i] ? (int)draft_ids[i].size() : req_depth[i]);
        const int need_host_rows = std::min(opts_.max_ctx, std::max(sl.cur_pos, sl.mtp_pos) + max_vlen);
        Impl::KvPinSnapshot snap;
        if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
            snap = impl_->snapshot_kv_host_pinned_slot(item.slot);
        }
        if (!impl_->ensure_kv_host_pinned_slot(item.slot, need_host_rows, err)) {
            rollback_kv_pins();
            return false;
        }
        if (snap.slot_idx >= 0) kv_pin_snaps.push_back(std::move(snap));
        if (!used_lookup[i] && impl_->mtp.loaded && req_depth[i] > 0) {
            const int need_mtp_kv = std::min(opts_.max_ctx, std::max(sl.cur_pos, sl.mtp_pos) + req_depth[i] + 1);
            if (!impl_->ensure_kv_mapped_slot(sl, need_mtp_kv, cfg_, opts_, stats_, err)) {
                rollback_kv_pins();
                return false;
            }
            max_mtp_req = std::max(max_mtp_req, req_depth[i]);
        }
    }

    // Phase 1b: Batched MTP drafting across all active slots that need MTP proposals
    if (impl_->mtp.loaded && max_mtp_req > 0) {
        std::vector<int> cur_tok(B);
        std::vector<const __nv_bfloat16*> cur_h(B, nullptr);
        const bool draft_sampling_cfg = opts_.mtp_draft_sampling_enabled();
        const NcSamplingParams draft_sp = opts_.mtp_draft_sampling_params();
        for (size_t i = 0; i < B; ++i) {
            cur_tok[i] = batch[i].last_token;
            cur_h[i] = impl_->slots[(size_t)batch[i].slot].d_saved_last_h;
        }
        for (int step = 0; step < max_mtp_req; ++step) {
            std::vector<size_t> active_idx;
            std::vector<int> d_slots;
            std::vector<int> d_toks;
            std::vector<const __nv_bfloat16*> d_hs;
            for (size_t i = 0; i < B; ++i) {
                auto& sl = impl_->slots[(size_t)batch[i].slot];
                if (!used_lookup[i] && !slot_stopped[i] && step < req_depth[i] && sl.mtp_pos < opts_.max_ctx) {
                    active_idx.push_back(i);
                    d_slots.push_back(batch[i].slot);
                    d_toks.push_back(cur_tok[i]);
                    d_hs.push_back(cur_h[i]);
                }
            }
            if (active_idx.empty()) break;
            const int M = (int)active_idx.size();
            impl_->run_mtp_draft_multi(gl, cfg_, d_slots, d_toks, d_hs, gl.d_final_h,
                                       opts_.shortcut_overlap, opts_.promote_thresh, stats_, step > 0);
            for (size_t i : active_idx) mtp_steps_run[i]++;
            const bool use_draft_head = !gl.h_draft_vocab.empty();
            const NcLinearWeight& draft_w = use_draft_head ? gl.draft_output_w : gl.output_w;
            const int draft_V = use_draft_head ? gl.draft_output_w.N : V;
            nc_linear_f32(gl.cublas, gl.d_final_h, draft_w, gl.d_logits, M,
                          gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            const bool check_p_min = (opts_.mtp_draft_p_min > 0.0f && step >= opts_.mtp_draft_n_min);
            bool any_argmax_id = false;
            for (int j = 0; j < M; ++j) {
                const size_t i = active_idx[(size_t)j];
                const bool slot_sample = draft_sampling_cfg && batch[i].sp != nullptr && batch[i].sp->temp > 0.0f;
                if (check_p_min) {
                    nc_argmax_prob_f32(gl.d_logits + (size_t)j * draft_V, draft_V,
                                       gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                    any_argmax_id = true;
                } else if (!slot_sample) {
                    nc_argmax_f32(gl.d_logits + (size_t)j * draft_V, draft_V,
                                  gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                    any_argmax_id = true;
                }
            }
            std::vector<int32_t> preds((size_t)M, 0);
            std::vector<float> probs((size_t)M, 1.0f);
            if (any_argmax_id) {
                NC_CUDA_CHECK(cudaMemcpyAsync(preds.data(), gl.d_argmax_id, (size_t)M * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            if (check_p_min) {
                NC_CUDA_CHECK(cudaMemcpyAsync(probs.data(), gl.d_argmax_val, (size_t)M * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            if (any_argmax_id || check_p_min) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            for (int j = 0; j < M; ++j) {
                const size_t i = active_idx[(size_t)j];
                if (check_p_min && probs[(size_t)j] < opts_.mtp_draft_p_min) {
                    slot_stopped[i] = true;
                    continue;
                }
                const bool slot_sample = draft_sampling_cfg && batch[i].sp != nullptr && batch[i].sp->temp > 0.0f;
                int32_t pred = 0;
                if (slot_sample) {
                    std::vector<float>& drow = impl_->h_spec_logits;
                    drow.resize((size_t)draft_V);
                    NC_CUDA_CHECK(cudaMemcpyAsync(drow.data(), gl.d_logits + (size_t)j * draft_V,
                                                  (size_t)draft_V * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    NcSamplingDist q;
                    nc_sampling_dist(drow.data(), draft_V, draft_sp, q);
                    pred = nc_sample_dist(q, *batch[i].rng);
                    if (use_draft_head) {
                        if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                            err = "MTP draft head: sampled index " + std::to_string(pred) + " outside the " +
                                  std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                            return false;
                        }
                        pred = gl.h_draft_vocab[(size_t)pred];
                        for (int& id : q.ids) id = gl.h_draft_vocab[(size_t)id];
                    }
                    draft_dists[i].push_back(std::move(q));
                } else {
                    pred = preds[(size_t)j];
                    if (use_draft_head) {
                        if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                            err = "MTP draft head: argmax index " + std::to_string(pred) + " outside the " +
                                  std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                            return false;
                        }
                        pred = gl.h_draft_vocab[(size_t)pred];
                    }
                }
                draft_ids[i].push_back(pred);
                cur_tok[i] = pred;
                cur_h[i] = gl.d_final_h + (size_t)j * H;
            }
        }
    }

    // Save pre-verify d_saved_last_h for any slot using lookup or plain 1-token decode with MTP loaded
    if (impl_->mtp.loaded && gl.d_mtp_prev_h != nullptr) {
        for (size_t i = 0; i < B; ++i) {
            if (used_lookup[i] || (draft_ids[i].empty() && mtp_steps_run[i] == 0 && saved_pos[i] > 0)) {
                auto& sl = impl_->slots[(size_t)batch[i].slot];
                cudaMemcpyAsync(gl.d_mtp_prev_h + (size_t)batch[i].slot * H,
                                sl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
            }
        }
    }

    // Phase 2: SINGLE batched trunk verify pass over all active slots' [last_token, drafts...]
    std::vector<std::vector<int>> verify_in(B);
    std::vector<NcBatchItem> verify_items(B);
    std::vector<int> row_offs(B, 0);
    int V_total = 0;
    for (size_t i = 0; i < B; ++i) {
        verify_in[i].reserve(1 + draft_ids[i].size());
        verify_in[i].push_back(batch[i].last_token);
        for (int d : draft_ids[i]) verify_in[i].push_back(d);
        row_offs[i] = V_total;
        V_total += (int)verify_in[i].size();

        verify_items[i].slot = batch[i].slot;
        verify_items[i].token_ids = verify_in[i].data();
        verify_items[i].count = (int)verify_in[i].size();
        verify_items[i].need_full_logits = false;
        verify_items[i].out_greedy_id = nullptr;
    }

    impl_->record_gdp_hist = true;
    impl_->defer_final_sync = true;
    bool ok = forward_batch_impl(verify_items, /*suppress_mtp_catchup=*/true, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    if (!ok) return false;

    // Phase 3: Batched lm_head + per-slot greedy or speculative-sampling verification
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    std::vector<int> accepted(B, 0);
    const int cap = std::max(1, gl.logits_cap);

    size_t si = 0;
    while (si < B) {
        // Pack as many consecutive slots' verify windows as fit in gl.logits_cap
        size_t sj = si;
        int slice_rows = 0;
        while (sj < B && slice_rows + (int)verify_in[sj].size() <= cap) {
            slice_rows += (int)verify_in[sj].size();
            ++sj;
        }
        const int slice_start_row = row_offs[si];
        // forward_batch_impl never populates gl.d_act_q8 for d_final_h, and earlier slices overwrite it
        // via the chunked GEMV fallback, so pass A_act_img = nullptr to quantize this slice cleanly.
        nc_linear_f32(gl.cublas, gl.d_final_h + (size_t)slice_start_row * H, gl.output_w,
                      gl.d_logits, slice_rows, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        // Queue GPU argmax for all greedy slots in [si, sj)
        bool any_greedy = false;
        for (size_t i = si; i < sj; ++i) {
            if (batch[i].sp == nullptr) {
                const int local_off = row_offs[i] - slice_start_row;
                const int vlen = (int)verify_in[i].size();
                for (int r = 0; r < vlen; ++r) {
                    nc_argmax_f32(gl.d_logits + (size_t)(local_off + r) * V, V,
                                  gl.d_argmax_id + (local_off + r), gl.d_argmax_val + (local_off + r), gl.stream);
                }
                any_greedy = true;
            }
        }
        std::vector<int32_t> slice_argmax;
        if (any_greedy) {
            slice_argmax.resize((size_t)slice_rows);
            NC_CUDA_CHECK(cudaMemcpyAsync(slice_argmax.data(), gl.d_argmax_id,
                                          (size_t)slice_rows * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }

        for (size_t i = si; i < sj; ++i) {
            const int local_off = row_offs[i] - slice_start_row;
            if (batch[i].sp == nullptr) {
                accepted[i] = nc_greedy_verify_drafts(draft_ids[i], slice_argmax.data() + local_off,
                                                      batch[i].out_tokens, batch[i].filter);
            } else {
                std::vector<float>& row = impl_->h_spec_logits;
                row.resize((size_t)V);
                std::string copy_err;
                auto target_logits = [&](int r) -> const float* {
                    cudaError_t ce = cudaMemcpyAsync(row.data(),
                                                     gl.d_logits + (size_t)(local_off + r) * V,
                                                     (size_t)V * sizeof(float),
                                                     cudaMemcpyDeviceToHost, gl.stream);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
                    if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
                    return row.data();
                };
                int acc = nc_spec_verify_drafts(draft_ids[i], !draft_dists[i].empty() ? &draft_dists[i] : nullptr,
                                                V, *batch[i].sp, target_logits, *batch[i].rng, batch[i].out_tokens,
                                                batch[i].filter);
                if (acc < 0) {
                    err = "step_mtp_batch speculative sampling logits copy failed: " + copy_err;
                    return false;
                }
                accepted[i] = acc;
            }
        }
        impl_->drain_all_pending_route_ids(stats_);
        si = sj;
    }

    // Phase 4: Per-slot stats, adaptive depth, zero-replay GDP rollback, KVarN rewind, and MTP KV catchup
    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

    for (size_t i = 0; i < B; ++i) {
        auto& sl = impl_->slots[(size_t)batch[i].slot];
        batch[i].drafted = (int)draft_ids[i].size();
        batch[i].accepted = accepted[i];
        if (!draft_ids[i].empty()) {
            if (used_lookup[i]) {
                if (!(batch[i].filter && batch[i].filter->replaced))
                    sl.suffix_drafter->observe((int)draft_ids[i].size(), accepted[i]);
                stats_.lookup_drafted += (uint64_t)draft_ids[i].size();
                stats_.lookup_accepted += (uint64_t)accepted[i];
                stats_.lookup_steps += 1;
            } else {
                stats_.mtp_drafted += (uint64_t)draft_ids[i].size();
                stats_.mtp_accepted += (uint64_t)accepted[i];
                stats_.mtp_steps += 1;
                if (opts_.mtp_adaptive && eff_cap_depth[i] > 1 && !(batch[i].filter && batch[i].filter->replaced)) {
                    const double step_acc = (double)accepted[i] / (double)draft_ids[i].size();
                    sl.mtp_accept_ema = 0.80 * sl.mtp_accept_ema + 0.20 * step_acc;
                    if (sl.mtp_accept_ema >= 0.65) {
                        sl.mtp_eff_depth = eff_cap_depth[i];
                    } else if (sl.mtp_accept_ema >= 0.45) {
                        sl.mtp_eff_depth = std::min(eff_cap_depth[i], 2);
                    } else if (sl.mtp_accept_ema >= 0.25) {
                        sl.mtp_eff_depth = 1;
                    } else {
                        sl.mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
                    }
                }
            }
        } else if (!used_lookup[i] && mtp_steps_run[i] > 0) {
            stats_.mtp_steps += 1;
        }

        if (accepted[i] < (int)draft_ids[i].size()) {
            for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (sl.d_rb_desc[(size_t)gi] == nullptr) {
                    std::vector<NcRollbackDesc> descs;
                    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                        const auto& bw = impl_->blocks[(size_t)b];
                        if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                        auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                        descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                        descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                        descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                        descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                    }
                    if (descs.empty()) continue;
                    NcRollbackDesc* d_tmp = nullptr;
                    cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                    if (de == cudaSuccess)
                        de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                    if (de != cudaSuccess) {
                        if (d_tmp) cudaFree(d_tmp);
                        err = std::string("step_mtp_batch rollback descriptors: ") + cudaGetErrorString(de);
                        return false;
                    }
                    sl.d_rb_desc[(size_t)gi] = d_tmp;
                    sl.n_rb_desc[(size_t)gi] = (int)descs.size();
                    sl.rb_max_bytes[(size_t)gi] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
                }
                nc_rollback_copy(sl.d_rb_desc[(size_t)gi], sl.n_rb_desc[(size_t)gi],
                                 accepted[i], sl.rb_max_bytes[(size_t)gi], g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }

            sl.cur_pos = saved_pos[i] + accepted[i] + 1;
            sl.active_tokens.resize((size_t)sl.cur_pos);
            if (batch[i].slot == 0) {
                cur_pos_ = sl.cur_pos;
                active_tokens_ = sl.active_tokens;
            }
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
                auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, sl.cur_pos, g.stream);
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, sl.cur_pos, g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            if (impl_->mtp.loaded) {
                if (used_lookup[i] && gl.d_mtp_prev_h != nullptr) {
                    const __nv_bfloat16* prev_h = gl.d_mtp_prev_h + (size_t)batch[i].slot * H;
                    if (sl.mtp_pos < opts_.max_ctx) {
                        impl_->run_mtp_step_slot(sl, gl, cfg_, batch[i].last_token, prev_h, nullptr,
                                                 opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                    }
                    if (accepted[i] > 0 && sl.mtp_pos < opts_.max_ctx) {
                        const int catchup = std::min(accepted[i], opts_.max_ctx - sl.mtp_pos);
                        impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids[i].data(),
                                                  gl.d_final_h + (size_t)row_offs[i] * H, catchup, nullptr,
                                                  opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                    }
                } else if (!used_lookup[i]) {
                    const int prev_mtp_pos = sl.mtp_pos;
                    sl.mtp_pos = saved_mtp_pos[i] + accepted[i] + 1;
                    if (sl.mtp_pos < prev_mtp_pos) {
                        sl.clamp_saved_mtp(sl.mtp_pos);
                        if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                        if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                        if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                            NC_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
            cudaMemcpyAsync(sl.d_saved_last_h,
                            gl.d_final_h + (size_t)(row_offs[i] + accepted[i]) * H,
                            (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        } else if (impl_->mtp.loaded) {
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            if (used_lookup[i] && gl.d_mtp_prev_h != nullptr) {
                const __nv_bfloat16* prev_h = gl.d_mtp_prev_h + (size_t)batch[i].slot * H;
                if (sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, batch[i].last_token, prev_h, nullptr,
                                             opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted[i] > 0 && sl.mtp_pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted[i], opts_.max_ctx - sl.mtp_pos);
                    impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids[i].data(),
                                              gl.d_final_h + (size_t)row_offs[i] * H, catchup, nullptr,
                                              opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else if (!draft_ids[i].empty()) {
                const int prev_mtp_pos = sl.mtp_pos;
                sl.mtp_pos = saved_mtp_pos[i] + accepted[i];
                if (sl.mtp_pos < prev_mtp_pos) {
                    sl.clamp_saved_mtp(sl.mtp_pos);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                    if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                        NC_CUDA_CHECK(cudaGetLastError());
                    }
                }
                if (sl.mtp_pos < opts_.max_ctx && accepted[i] > 0) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, draft_ids[i].back(),
                                             gl.d_final_h + (size_t)(row_offs[i] + accepted[i] - 1) * H,
                                             gl.d_mtp_x, false, 0, stats_);
                }
            } else if (mtp_steps_run[i] > 0) {
                const int prev_mtp_pos = sl.mtp_pos;
                sl.mtp_pos = saved_mtp_pos[i] + 1;
                if (sl.mtp_pos < prev_mtp_pos) {
                    sl.clamp_saved_mtp(sl.mtp_pos);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                    if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                        NC_CUDA_CHECK(cudaGetLastError());
                    }
                }
            } else if (saved_pos[i] > 0 && sl.mtp_pos < opts_.max_ctx && gl.d_mtp_prev_h != nullptr) {
                // Plain 1-token decode inside a mixed MTP batch: keep this slot's MTP cache aligned
                const __nv_bfloat16* prev_h = gl.d_mtp_prev_h + (size_t)batch[i].slot * H;
                impl_->run_mtp_step_slot(sl, gl, cfg_, batch[i].last_token, prev_h, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        }
    }
    if (!gl.pending_route_ids.empty()) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        Impl::drain_pending_route_ids(gl, stats_);
    }
    route_guard.dismiss();
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.probe_image_bytes(raw, raw_len, out_tokens, err);
}

bool NcEngine::encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                                  int& out_tokens, std::string& err, bool* out_bad_input) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_bytes(raw, raw_len, out_bf16, out_tokens, err, out_bad_input);
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}


// ============================================================================
// Two-card single-chat duo mode (implementation)
// ============================================================================

bool nc_duo_merge_filter_halves(
    int V0, float temp, float min_p, int max_cands,
    float max0, int cnt0, std::vector<float>& val0, std::vector<int32_t>& id0,
    float max1, int cnt1, std::vector<float>& val1, std::vector<int32_t>& id1,
    const std::function<bool(int half_idx, float global_max, int& out_cnt,
                             std::vector<float>& out_vals, std::vector<int32_t>& out_ids,
                             std::string& err)>& redo_half,
    std::vector<std::pair<float, int>>& out_cands,
    bool& out_used_filter,
    std::string& err) {
    out_cands.clear();
    out_used_filter = false;
    if (!std::isfinite(max0) || !std::isfinite(max1)) return true;
    if (cnt0 >= kNcFilterNanSentinel || cnt1 >= kNcFilterNanSentinel) return true;

    const float gmax = (max1 > max0) ? max1 : max0;
    const float eff_min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 1e-6f;
    const float raw_cut = gmax + temp * std::log(eff_min_p);
    const float cut = std::isfinite(raw_cut) ? (raw_cut - std::max(1e-4f, std::fabs(raw_cut) * 1e-5f)) : raw_cut;

    const bool ov0 = (cnt0 > max_cands && max0 >= cut);
    const bool ov1 = (cnt1 > max_cands && max1 >= cut);
    if (ov0 && gmax > max0 && !ov1 && redo_half) {
        if (!redo_half(0, gmax, cnt0, val0, id0, err)) return false;
    }
    if (ov1 && gmax > max1 && !ov0 && redo_half) {
        if (!redo_half(1, gmax, cnt1, val1, id1, err)) return false;
    }
    if (cnt0 >= kNcFilterNanSentinel || cnt1 >= kNcFilterNanSentinel) {
        return true;  // NaN/+Inf detected -> caller falls back to full logits
    }
    if ((cnt0 > max_cands && max0 >= cut) || (cnt1 > max_cands && max1 >= cut)) {
        return true;  // still overflowed -> caller falls back to full logits
    }

    const int n0 = (cnt0 > 0 && cnt0 <= max_cands) ? std::min(cnt0, (int)std::min(val0.size(), id0.size())) : 0;
    const int n1 = (cnt1 > 0 && cnt1 <= max_cands) ? std::min(cnt1, (int)std::min(val1.size(), id1.size())) : 0;
    out_cands.reserve((size_t)(n0 + n1));
    for (int i = 0; i < n0; ++i) {
        if (val0[(size_t)i] >= cut) out_cands.push_back({val0[(size_t)i], (int)id0[(size_t)i]});
    }
    for (int i = 0; i < n1; ++i) {
        if (val1[(size_t)i] >= cut) out_cands.push_back({val1[(size_t)i], V0 + (int)id1[(size_t)i]});
    }
    out_used_filter = !out_cands.empty();
    return true;
}

bool NcEngine::duo_active() const {
    return impl_ && impl_->duo.eligible;
}

bool NcEngine::dflash2_active() const {
    return impl_ && (impl_->df2_loaded || (bool)impl_->df2_duo_stub) &&
           (impl_->duo.eligible || impl_->gpus.size() == 1);
}

int NcEngine::dflash2_turn_chats() const {
    return !dflash2_active() ? 0 : (impl_->gpus.size() == 1) ? (int)impl_->slots.size() : 1;
}

void NcEngine::debug_duo_inject_lost_partner_once() {
    if (impl_) impl_->duo.inject_lost_partner_once = true;
}

bool NcEngine::debug_duo_slot_gdp_on_helper(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return false;
    return impl_->slots[(size_t)slot].gdp_on_helper;
}

int NcEngine::debug_duo_mirrored_dsa_count() const {
    if (!impl_ || !impl_->duo.eligible) return 0;
    return impl_->duo.mirrored_dsa_count[0] + impl_->duo.mirrored_dsa_count[1];
}

int NcEngine::debug_duo_hot_copy_count(int gpu_slot) const {
    if (!impl_ || !impl_->duo.eligible) return 0;
    if (gpu_slot == 0 || gpu_slot == 1) return impl_->duo.hot_copy_count[gpu_slot];
    return impl_->duo.hot_copy_count[0] + impl_->duo.hot_copy_count[1];
}

void NcEngine::debug_count_experts() { impl_->eprof_path = Impl::resolve_eprof_path(opts_); }

bool NcEngine::debug_duo_set_hot_copies(const std::vector<std::vector<int>>& block_experts, std::string& err) {
    if (impl_ && impl_->pipe.eligible) retire_all_pipe_pending();
    if (!impl_ || impl_->gpus.size() < 2) return true;
    const int d0 = impl_->gpus[0].dev_id;
    const int d1 = impl_->gpus[1].dev_id;
    if (impl_->duo.eligible) {
        if (impl_->duo.gdp_owner_slot >= 0 && !duo_bring_gdp_home(impl_->duo.gdp_owner_slot, err)) return false;
        impl_->duo.shutdown_and_free(d0, d1);
    }
    if (!init_duo_mode(err)) return false;
    if (!impl_->duo.eligible) return true;
    return install_duo_hot_copies(block_experts, err, false);
}

bool NcEngine::debug_duo_corrupt_hot_copy(int block_idx, int expert_id, int mode, std::string& err) {
    if (!impl_ || !impl_->duo.eligible) {
        err = "debug_duo_corrupt_hot_copy: duo not active";
        return false;
    }
    auto& ds = impl_->duo;
    const int E = cfg_.num_experts;
    if (block_idx < 0 || block_idx >= (int)impl_->blocks.size() || expert_id < 0 || expert_id >= E) {
        err = "debug_duo_corrupt_hot_copy: invalid block or expert index";
        return false;
    }
    if ((size_t)block_idx >= ds.hot_copy_blocks.size() || ds.hot_copy_blocks[(size_t)block_idx] == 0) {
        err = "debug_duo_corrupt_hot_copy: block has no hot copies";
        return false;
    }
    const auto& bw = impl_->blocks[(size_t)block_idx];
    auto& pm = ds.partner_blocks[(size_t)block_idx].moe;
    const int owner = bw.gpu_slot;
    const int helper = 1 - owner;
    const int owner_dev = impl_->gpus[(size_t)owner].dev_id;
    const int helper_dev = impl_->gpus[(size_t)helper].dev_id;
    if (mode == 1) {
        // Drop expert on both owner and helper.
        const uint8_t* nullp = nullptr;
        NC_CUDA_CHECK(cudaSetDevice(owner_dev));
        NC_CUDA_CHECK(cudaMemcpy(ds.owner_exp_w1_ptrs[(size_t)block_idx] + expert_id, &nullp, sizeof(nullp), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(ds.owner_exp_w2_ptrs[(size_t)block_idx] + expert_id, &nullp, sizeof(nullp), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaSetDevice(helper_dev));
        NC_CUDA_CHECK(cudaMemcpy(pm.d_exp_w1_ptrs + expert_id, &nullp, sizeof(nullp), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pm.d_exp_w2_ptrs + expert_id, &nullp, sizeof(nullp), cudaMemcpyHostToDevice));
        return true;
    }
    if (mode == 2) {
        // Duplicate copied expert onto owner as well so both cards compute it.
        const int slot = bw.moe.expert_to_slot[(size_t)expert_id];
        if (slot < 0) {
            err = "debug_duo_corrupt_hot_copy: expert not resident on owner";
            return false;
        }
        const uint8_t* w1p = bw.moe.gpu_w1_p(slot, bw.moe.eb);
        const uint8_t* w2p = bw.moe.gpu_w2_p(slot, bw.moe.eb);
        NC_CUDA_CHECK(cudaSetDevice(owner_dev));
        NC_CUDA_CHECK(cudaMemcpy(ds.owner_exp_w1_ptrs[(size_t)block_idx] + expert_id, &w1p, sizeof(w1p), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(ds.owner_exp_w2_ptrs[(size_t)block_idx] + expert_id, &w2p, sizeof(w2p), cudaMemcpyHostToDevice));
        return true;
    }
    if (mode == 3) {
        // Perturb helper router bias so helper and owner disagree on top-k.
        float b = 100.0f;
        NC_CUDA_CHECK(cudaSetDevice(helper_dev));
        NC_CUDA_CHECK(cudaMemcpy(pm.router_biases + expert_id, &b, sizeof(b), cudaMemcpyHostToDevice));
        return true;
    }
    err = "debug_duo_corrupt_hot_copy: unknown mode";
    return false;
}

bool NcEngine::debug_duo_reinit(std::string& err) {
    if (impl_ && impl_->pipe.eligible) retire_all_pipe_pending();
    if (!impl_ || impl_->gpus.size() < 2) return true;
    const int d0 = impl_->gpus[0].dev_id;
    const int d1 = impl_->gpus[1].dev_id;
    impl_->drain_df2_pending();
    free_duo_owner_rb_descs();
    if (impl_->duo.eligible) {
        if (impl_->duo.gdp_owner_slot >= 0 && !duo_bring_gdp_home(impl_->duo.gdp_owner_slot, err)) return false;
        impl_->duo.shutdown_and_free(d0, d1);
    }
    if (!init_duo_mode(err)) return false;
    return init_duo_expert_copies(err);
}

bool NcEngine::debug_moe_gate_is_bf16(int block_idx) const {
    if (!impl_ || block_idx < 0 || block_idx >= (int)impl_->blocks.size()) return false;
    const auto& bw = impl_->blocks[(size_t)block_idx];
    if (bw.spec.ffn != FfnKind::MOE) return false;
    return bw.moe.gate.qtype == NcQuantType::BF16 && bw.moe.gate.f32_exact_bf16;
}

bool NcEngine::init_head_share(std::string& err) {
    auto& ds = impl_->duo;
    auto& hs = ds.share;
    auto& g0 = impl_->gpus[0];
    auto& g1 = impl_->gpus[1];
    constexpr size_t N = (size_t)Impl::HeadShare::kMaxRows;
    constexpr size_t C = (size_t)Impl::PipeState::kPipeMaxCand, P = (size_t)Impl::PipeState::kPipeArgmaxPad;
    hs.step = std::min(1024, std::max(16, ds.V0 / 8 / 16 * 16));
    if (ds.V0 < 2 * hs.step) return true;
    hs.rows_max = ds.V0 / hs.step * hs.step;
    hs.rows_min = hs.step;  // not 0: a pair that no longer shares would never be measured again
    const int init_rows = hs.rows_max / 2 / hs.step * hs.step;
    for (int a = 0; a <= Impl::HeadShare::kMaxRows; ++a) {
        for (int b = 0; b <= Impl::HeadShare::kMaxRows; ++b) {
            hs.rows[a][b] = init_rows;
            hs.ema_late1_us[a][b] = 0.0;
        }
    }
    hs.active_V0 = 0;
    hs.last_V0 = init_rows;
    for (int b = 0; b < 2; ++b) {
        if (!(hs.d_logits[b] = ds.alloc_dev<float>(0, g0.dev_id, N * (size_t)hs.rows_max, err))) return false;
        if (!(hs.d_max[b] = ds.alloc_dev<float>(0, g0.dev_id, N * P, err))) return false;
        if (!(hs.d_cnt[b] = ds.alloc_dev<int32_t>(0, g0.dev_id, N, err))) return false;
        if (!(hs.d_val[b] = ds.alloc_dev<float>(0, g0.dev_id, N * C, err))) return false;
        if (!(hs.d_id[b] = ds.alloc_dev<int32_t>(0, g0.dev_id, N * (C + P), err))) return false;
        NC_CUDA_CHECK(cudaHostAlloc(&hs.h_max[b], 2 * N * sizeof(float), cudaHostAllocPortable));
        NC_CUDA_CHECK(cudaHostAlloc(&hs.h_cnt[b], N * sizeof(int32_t), cudaHostAllocPortable));
        NC_CUDA_CHECK(cudaHostAlloc(&hs.h_val[b], N * C * sizeof(float), cudaHostAllocPortable));
        NC_CUDA_CHECK(cudaHostAlloc(&hs.h_id[b], N * (C + P) * sizeof(int32_t), cudaHostAllocPortable));
        NC_CUDA_CHECK(cudaHostAlloc(&hs.h_hidden[b], N * (size_t)cfg_.dim * 2u, cudaHostAllocPortable));
    }
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&hs.redo_stream, cudaStreamNonBlocking));
    for (int b = 0; b < 2; ++b) {
        NC_CUDA_CHECK(cudaEventCreate(&hs.ev_start0[b]));
        NC_CUDA_CHECK(cudaEventCreate(&hs.ev_done[b]));
    }
    NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
    for (int b = 0; b < 2; ++b) {
        NC_CUDA_CHECK(cudaEventCreate(&hs.ev_hidden[b]));
    }
    hs.set_state(Impl::HeadShare::OFF);
    hs.eligible = true;
    return true;
}

// Stage 0's thread: logits [0, V0) of stage 1's group, on g0.stream. False when a call failed.
bool NcEngine::run_head_share(int buf, int V0) {
    auto& ds = impl_->duo;
    auto& hs = ds.share;
    auto& g0 = impl_->gpus[0];
    if (!hs.wait_ready()) return true;  // stage 1 failed and says so itself
    const int H = cfg_.dim, n = hs.n;
    constexpr size_t C = (size_t)Impl::PipeState::kPipeMaxCand, P = (size_t)Impl::PipeState::kPipeArgmaxPad;
    bool ok = cudaStreamWaitEvent(g0.stream, hs.ev_hidden[buf], 0) == cudaSuccess;
    ok = ok && cudaEventRecord(hs.ev_start0[buf], g0.stream) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(ds.d_final_h_g0, hs.h_hidden[buf], (size_t)n * (size_t)H * 2u, cudaMemcpyHostToDevice, g0.stream) == cudaSuccess;
    if (ok) {
        nc_linear_f32(g0.cublas, ds.d_final_h_g0, Impl::nc_linear_row_slice(ds.output_w_h0, 0, V0), hs.d_logits[buf], n,
                      g0.d_fp8_deq, g0.stream, nullptr, g0.d_act_q8, g0.fp8_deq_elems);
        ok = cudaGetLastError() == cudaSuccess;
    }
    for (int j = 0; j < n && ok; ++j) {
        nc_filter_logits_f32(hs.d_logits[buf] + (size_t)j * V0, V0, hs.temp[j], hs.min_p[j], hs.d_max[buf] + (size_t)j * P,
                             hs.d_cnt[buf] + j, hs.d_val[buf] + (size_t)j * C, hs.d_id[buf] + (size_t)j * (C + P), (int)C, g0.stream);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(hs.h_max[buf] + j, hs.d_max[buf] + (size_t)j * P, sizeof(float), cudaMemcpyDeviceToHost, g0.stream) == cudaSuccess;
    }
    ok = ok && cudaMemcpyAsync(hs.h_cnt[buf], hs.d_cnt[buf], (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, g0.stream) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(hs.h_val[buf], hs.d_val[buf], (size_t)n * C * sizeof(float), cudaMemcpyDeviceToHost, g0.stream) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(hs.h_id[buf], hs.d_id[buf], (size_t)n * (C + P) * sizeof(int32_t), cudaMemcpyDeviceToHost, g0.stream) == cudaSuccess;
    ok = ok && cudaEventRecord(hs.ev_done[buf], g0.stream) == cudaSuccess;
    return ok;
}

void NcEngine::free_duo_owner_rb_descs() {
    if (!impl_) return;
    for (auto& sl : impl_->slots) {
        for (int gi = 0; gi < 2; ++gi) {
            if (sl.d_duo_owner_rb_desc[gi]) {
                if (gi < (int)impl_->gpus.size()) cudaSetDevice(impl_->gpus[(size_t)gi].dev_id);
                cudaFree(sl.d_duo_owner_rb_desc[gi]);
                sl.d_duo_owner_rb_desc[gi] = nullptr;
            }
            sl.n_duo_owner_rb_desc[gi] = 0;
            sl.duo_owner_rb_max_bytes[gi] = 0;
        }
    }
}

bool NcEngine::build_duo_owner_rb_descs(std::string& err) {
    free_duo_owner_rb_descs();
    if (!impl_ || impl_->gpus.size() < 2) return true;
    auto& ds = impl_->duo;
    if (ds.owner_hist.empty()) return true;
    const size_t q_b = (size_t)cfg_.gdp_q_dim() * 3u * 2u;
    const size_t k_b = (size_t)cfg_.gdp_k_dim() * 3u * 2u;
    const size_t v_b = (size_t)cfg_.gdp_v_dim() * 3u * 2u;
    const size_t s_b = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t max_b = std::max({q_b, k_b, v_b, s_b});
    for (auto& sl : impl_->slots) {
        for (int gi = 0; gi < 2; ++gi) {
            std::vector<NcRollbackDesc> descs;
            for (const auto& bw : impl_->blocks) {
                if (bw.spec.mixer != MixerKind::GDP || bw.spec.ffn == FfnKind::MOE || bw.gpu_slot != gi) continue;
                const auto& oh = ds.owner_hist[(size_t)bw.spec.gdp_idx];
                auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                if (!oh.q_conv_hist || !gs.q_conv) continue;
                descs.push_back({gs.q_conv, oh.q_conv_hist, (unsigned long long)q_b});
                descs.push_back({gs.k_conv, oh.k_conv_hist, (unsigned long long)k_b});
                descs.push_back({gs.v_conv, oh.v_conv_hist, (unsigned long long)v_b});
                descs.push_back({gs.ssm,    oh.ssm_hist,    (unsigned long long)s_b});
            }
            if (descs.empty()) continue;
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
            NcRollbackDesc* d_tmp = nullptr;
            cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
            if (de == cudaSuccess)
                de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
            if (de != cudaSuccess) {
                if (d_tmp) cudaFree(d_tmp);
                free_duo_owner_rb_descs();
                err = std::string("duo owner rollback descriptors: ") + cudaGetErrorString(de);
                return false;
            }
            sl.d_duo_owner_rb_desc[gi] = d_tmp;
            sl.n_duo_owner_rb_desc[gi] = (int)descs.size();
            sl.duo_owner_rb_max_bytes[gi] = max_b;
        }
    }
    return true;
}

bool NcEngine::init_duo_mode(std::string& err) {
    if (!impl_) return true;
    const int n_gpus = (int)impl_->gpus.size();
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int E = cfg_.num_experts;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;

    const char* duo_env = std::getenv("STRATA_NC_DUO");
    const bool force_off = (duo_env && duo_env[0] == '0' && duo_env[1] == '\0');
    const bool force_on  = (duo_env && duo_env[0] == '1' && duo_env[1] == '\0');
    const bool want = !force_off && (force_on || (
        n_gpus == 2 &&
        impl_->gpus[0].sm_version >= 75 && impl_->gpus[0].sm_version <= 79 &&
        impl_->gpus[1].sm_version >= 75 && impl_->gpus[1].sm_version <= 79));
    const char* skip_reason = nullptr;
    if (!want) {
        skip_reason = force_off ? "STRATA_NC_DUO=0" : "not sm_75..79";
    } else if (n_gpus != 2) {
        skip_reason = "requires 2 GPU stages";
    } else if (opts_.elastic) {
        skip_reason = "--elastic is on";
    } else if (impl_->peer.active()) {
        skip_reason = "--peer-device is on";
    } else if (placement_.total_vram_experts < placement_.total_moe_experts || placement_.total_peer_experts > 0) {
        skip_reason = "not all MoE experts are in VRAM";
    }

    if (!skip_reason) {
        auto& g0 = impl_->gpus[0];
        auto& g1 = impl_->gpus[1];
        auto& ds = impl_->duo;
        const bool mtp_or_lookup_hist = impl_->is_gguf
            ? ((opts_.load_mtp && cfg_.has_mtp) || opts_.lookup_min_match > 0)
            : (opts_.load_mtp || opts_.lookup_min_match > 0);
        const bool alloc_gdp_hist = mtp_or_lookup_hist || impl_->df2_want;
        const size_t hist_slots = (size_t)impl_->gdp_hist_rows();
        const size_t ro_rows = impl_->df2_want ? (size_t)Impl::DuoState::kMaxT : 1u;
        const int V0 = cfg_.vocab_size / 2;
        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const size_t gdp_base_b = ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3u * 2u +
                                  (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        const size_t gdp_layer_b = gdp_base_b * (alloc_gdp_hist ? (1u + hist_slots) : 1u);
        auto est_gdp_w = [&](const GdpWeights& gw) -> size_t {
            size_t b = 0;
            if (gw.fused_in_mode == 6) {
                b += Impl::nc_linear_bytes(gw.w_fused_in);
            } else if (gw.fused_in_mode == 5) {
                b += Impl::nc_linear_bytes(gw.w_fused_in) + Impl::nc_linear_bytes(gw.wv);
            } else {
                b += Impl::nc_linear_bytes(gw.wq) + Impl::nc_linear_bytes(gw.wk) +
                     Impl::nc_linear_bytes(gw.wv) + Impl::nc_linear_bytes(gw.wo_gate) +
                     Impl::nc_linear_bytes(gw.w_decay) + Impl::nc_linear_bytes(gw.w_beta);
            }
            b += Impl::nc_linear_bytes(gw.wo);
            b += ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * (size_t)cfg_.gdp_conv_kernel * 2u;
            b += (size_t)cfg_.gdp_n_v_heads * 2u * sizeof(float) + (size_t)cfg_.gdp_o_dim() * 2u;
            return b;
        };
        size_t need_b[2] = {0, 0};
        for (const auto& bw : impl_->blocks) {
            const int h = 1 - bw.gpu_slot;
            size_t nb = (size_t)H * 2u + (size_t)R * 3u * sizeof(float);
            if (bw.spec.ffn != FfnKind::NONE) nb += (size_t)H * 2u + (size_t)R * 3u * sizeof(float);
            if (bw.spec.mixer == MixerKind::GDP) nb += est_gdp_w(bw.gdp) + gdp_layer_b;
            if (bw.spec.mixer == MixerKind::GDP && impl_->df2_want && bw.spec.ffn != FfnKind::MOE) need_b[bw.gpu_slot] += hist_slots * gdp_base_b;
            if (bw.spec.ffn == FfnKind::MOE) {
                nb += Impl::nc_linear_bytes(bw.moe.shared_w1) + Impl::nc_linear_bytes(bw.moe.shared_w2);
            } else if (bw.spec.ffn == FfnKind::DENSE) {
                nb += Impl::nc_linear_bytes(bw.dense.w1) + Impl::nc_linear_bytes(bw.dense.w2);
            }
            need_b[h] += nb;
        }
        const NcLinearWeight out_h0_meta = Impl::nc_linear_row_slice(g1.output_w, 0, V0);
        need_b[0] += Impl::nc_linear_bytes(out_h0_meta) +
                     (size_t)V0 * sizeof(float) * (1u + 2u * (size_t)Impl::HeadShare::kMaxRows) +
                         (size_t)Impl::DuoState::kMaxT * (size_t)H * 2u + (2ULL << 20);
        const size_t tmp_elems = (size_t)Impl::DuoState::kMaxT * (size_t)std::max({H, (gdp_fused_dim + 1) / 2, (cfg_.hidden_dim + 1) / 2});
        need_b[0] += tmp_elems * 2u;
        need_b[1] += tmp_elems * 2u;
        if (impl_->df2_want) {
            need_b[0] += (ro_rows - 1u) * (size_t)V0 * sizeof(float) + impl_->df2_est_bytes;
        }

        size_t free_b[2] = {0, 0}, tot_b = 0;
        for (int gi = 0; gi < 2; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
            cudaMemGetInfo(&free_b[gi], &tot_b);
        }
        const size_t spare_req = (1ULL << 30);
        const bool fits = (g0.dev_id == g1.dev_id)
            ? (free_b[0] >= need_b[0] + need_b[1] + spare_req)
            : (free_b[0] >= need_b[0] + spare_req && free_b[1] >= need_b[1] + spare_req);

        if (!fits) {
            skip_reason = "less than 1 GiB spare per card after non-expert weight copies";
        } else {
            std::vector<uint8_t> h_copy;
            auto copy_dev_buf = [&](int src_dev, const void* src_ptr, int dst_gi, int dst_dev,
                                    size_t bytes, void*& out_ptr) -> bool {
                out_ptr = nullptr;
                if (!src_ptr || bytes == 0) return true;
                uint8_t* dst = ds.alloc_dev<uint8_t>(dst_gi, dst_dev, bytes, err);
                if (!dst) return false;
                if (src_dev == dst_dev) {
                    NC_CUDA_CHECK(cudaSetDevice(dst_dev));
                    NC_CUDA_CHECK(cudaMemcpy(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice));
                } else {
                    if (h_copy.size() < bytes) h_copy.resize(bytes);
                    NC_CUDA_CHECK(cudaSetDevice(src_dev));
                    NC_CUDA_CHECK(cudaMemcpy(h_copy.data(), src_ptr, bytes, cudaMemcpyDeviceToHost));
                    NC_CUDA_CHECK(cudaSetDevice(dst_dev));
                    NC_CUDA_CHECK(cudaMemcpy(dst, h_copy.data(), bytes, cudaMemcpyHostToDevice));
                }
                out_ptr = dst;
                return true;
            };
            auto copy_linear = [&](int src_dev, const NcLinearWeight& W, int dst_gi, int dst_dev,
                                   NcLinearWeight& outW) -> bool {
                outW = W;
                outW.bf16 = nullptr;
                outW.raw = nullptr;
                outW.e8m0 = nullptr;
                if (W.N <= 0 || W.K <= 0) return true;
                void* p = nullptr;
                if (W.qtype == NcQuantType::BF16) {
                    if (!copy_dev_buf(src_dev, W.bf16, dst_gi, dst_dev, (size_t)W.N * (size_t)W.K * 2u, p)) return false;
                    outW.bf16 = static_cast<__nv_bfloat16*>(p);
                } else if (W.qtype == NcQuantType::FP8_B32) {
                    if (!copy_dev_buf(src_dev, W.fp8, dst_gi, dst_dev, (size_t)W.N * (size_t)W.K, p)) return false;
                    outW.fp8 = static_cast<uint8_t*>(p);
                    void* sp = nullptr;
                    if (!copy_dev_buf(src_dev, W.e8m0, dst_gi, dst_dev, (size_t)W.N * (size_t)(W.K / 32), sp)) return false;
                    outW.e8m0 = static_cast<uint8_t*>(sp);
                } else {
                    const size_t nb = (size_t)W.N * nc_qtype_row_bytes(W.qtype, W.K);
                    if (!copy_dev_buf(src_dev, W.raw, dst_gi, dst_dev, nb, p)) return false;
                    outW.raw = static_cast<uint8_t*>(p);
                }
                return true;
            };
            auto copy_wconn = [&](int src_dev, const WideConnWeights& wc, int dst_gi, int dst_dev,
                                  WideConnWeights& outc) -> bool {
                void* p = nullptr;
                if (!copy_dev_buf(src_dev, wc.d_read_logit, dst_gi, dst_dev, (size_t)R * sizeof(float), p)) return false;
                outc.d_read_logit = static_cast<float*>(p);
                if (!copy_dev_buf(src_dev, wc.d_write_logit, dst_gi, dst_dev, (size_t)R * sizeof(float), p)) return false;
                outc.d_write_logit = static_cast<float*>(p);
                if (!copy_dev_buf(src_dev, wc.d_ret_logit, dst_gi, dst_dev, (size_t)R * sizeof(float), p)) return false;
                outc.d_ret_logit = static_cast<float*>(p);
                return true;
            };

            bool duo_ok = true;
            ds.partner_blocks.resize(impl_->blocks.size());
            ds.dsa_moe_mirrored.assign(impl_->blocks.size(), 0);
            ds.mirrored_dsa_count[0] = 0;
            ds.mirrored_dsa_count[1] = 0;
            ds.gdp_states.resize((size_t)cfg_.num_gdp_layers);
            ds.has_gdp_hist = alloc_gdp_hist;
            ds.V0 = V0;

            for (size_t bi = 0; bi < impl_->blocks.size() && duo_ok; ++bi) {
                const auto& bw = impl_->blocks[bi];
                auto& pw = ds.partner_blocks[bi];
                const int owner = bw.gpu_slot;
                const int helper = 1 - owner;
                const int src_dev = impl_->gpus[(size_t)owner].dev_id;
                const int dst_dev = impl_->gpus[(size_t)helper].dev_id;
                pw.gpu_slot = helper;
                pw.spec = bw.spec;

                void* p = nullptr;
                duo_ok = duo_ok && copy_dev_buf(src_dev, bw.attn_norm, helper, dst_dev, (size_t)H * 2u, p);
                pw.attn_norm = static_cast<__nv_bfloat16*>(p);
                duo_ok = duo_ok && copy_wconn(src_dev, bw.attn_conn, helper, dst_dev, pw.attn_conn);

                if (bw.spec.ffn != FfnKind::NONE) {
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.ffn_norm, helper, dst_dev, (size_t)H * 2u, p);
                    pw.ffn_norm = static_cast<__nv_bfloat16*>(p);
                    duo_ok = duo_ok && copy_wconn(src_dev, bw.ffn_conn, helper, dst_dev, pw.ffn_conn);
                }

                if (bw.spec.mixer == MixerKind::GDP) {
                    pw.gdp.fused_in_mode = bw.gdp.fused_in_mode;
                    if (bw.gdp.fused_in_mode == 6) {
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.w_fused_in, helper, dst_dev, pw.gdp.w_fused_in);
                    } else if (bw.gdp.fused_in_mode == 5) {
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.w_fused_in, helper, dst_dev, pw.gdp.w_fused_in);
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.wv, helper, dst_dev, pw.gdp.wv);
                    } else {
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.wq, helper, dst_dev, pw.gdp.wq);
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.wk, helper, dst_dev, pw.gdp.wk);
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.wv, helper, dst_dev, pw.gdp.wv);
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.wo_gate, helper, dst_dev, pw.gdp.wo_gate);
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.w_decay, helper, dst_dev, pw.gdp.w_decay);
                        duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.w_beta, helper, dst_dev, pw.gdp.w_beta);
                    }
                    duo_ok = duo_ok && copy_linear(src_dev, bw.gdp.wo, helper, dst_dev, pw.gdp.wo);
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.gdp.q_conv1d, helper, dst_dev, (size_t)cfg_.gdp_q_dim() * (size_t)cfg_.gdp_conv_kernel * 2u, p);
                    pw.gdp.q_conv1d = static_cast<__nv_bfloat16*>(p);
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.gdp.k_conv1d, helper, dst_dev, (size_t)cfg_.gdp_k_dim() * (size_t)cfg_.gdp_conv_kernel * 2u, p);
                    pw.gdp.k_conv1d = static_cast<__nv_bfloat16*>(p);
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.gdp.v_conv1d, helper, dst_dev, (size_t)cfg_.gdp_v_dim() * (size_t)cfg_.gdp_conv_kernel * 2u, p);
                    pw.gdp.v_conv1d = static_cast<__nv_bfloat16*>(p);
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.gdp.A_log, helper, dst_dev, (size_t)cfg_.gdp_n_v_heads * sizeof(float), p);
                    pw.gdp.A_log = static_cast<float*>(p);
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.gdp.dt_bias, helper, dst_dev, (size_t)cfg_.gdp_n_v_heads * sizeof(float), p);
                    pw.gdp.dt_bias = static_cast<float*>(p);
                    duo_ok = duo_ok && copy_dev_buf(src_dev, bw.gdp.o_norm, helper, dst_dev, (size_t)cfg_.gdp_o_dim() * 2u, p);
                    pw.gdp.o_norm = static_cast<__nv_bfloat16*>(p);

                    auto& gs = ds.gdp_states[(size_t)bw.spec.gdp_idx];
                    if (duo_ok) {
                        gs.q_conv = ds.alloc_dev<__nv_bfloat16>(helper, dst_dev, (size_t)cfg_.gdp_q_dim() * 3u, err);
                        gs.k_conv = ds.alloc_dev<__nv_bfloat16>(helper, dst_dev, (size_t)cfg_.gdp_k_dim() * 3u, err);
                        gs.v_conv = ds.alloc_dev<__nv_bfloat16>(helper, dst_dev, (size_t)cfg_.gdp_v_dim() * 3u, err);
                        gs.ssm    = ds.alloc_dev<float>(helper, dst_dev, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err);
                        duo_ok = (gs.q_conv && gs.k_conv && gs.v_conv && gs.ssm);
                        if (duo_ok && alloc_gdp_hist) {
                            gs.q_conv_hist = ds.alloc_dev<__nv_bfloat16>(helper, dst_dev, hist_slots * cfg_.gdp_q_dim() * 3u, err);
                            gs.k_conv_hist = ds.alloc_dev<__nv_bfloat16>(helper, dst_dev, hist_slots * cfg_.gdp_k_dim() * 3u, err);
                            gs.v_conv_hist = ds.alloc_dev<__nv_bfloat16>(helper, dst_dev, hist_slots * cfg_.gdp_v_dim() * 3u, err);
                            gs.ssm_hist    = ds.alloc_dev<float>(helper, dst_dev, hist_slots * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err);
                            duo_ok = (gs.q_conv_hist && gs.k_conv_hist && gs.v_conv_hist && gs.ssm_hist);
                            if (duo_ok) ds.gdp_hist_bytes += hist_slots * gdp_base_b;
                            if (duo_ok && impl_->df2_want && bw.spec.ffn != FfnKind::MOE) {
                                ds.owner_hist.resize(ds.gdp_states.size());
                                auto& oh = ds.owner_hist[(size_t)bw.spec.gdp_idx];
                                oh.q_conv_hist = ds.alloc_dev<__nv_bfloat16>(bw.gpu_slot, src_dev, hist_slots * cfg_.gdp_q_dim() * 3u, err);
                                oh.k_conv_hist = ds.alloc_dev<__nv_bfloat16>(bw.gpu_slot, src_dev, hist_slots * cfg_.gdp_k_dim() * 3u, err);
                                oh.v_conv_hist = ds.alloc_dev<__nv_bfloat16>(bw.gpu_slot, src_dev, hist_slots * cfg_.gdp_v_dim() * 3u, err);
                                oh.ssm_hist    = ds.alloc_dev<float>(bw.gpu_slot, src_dev, hist_slots * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err);
                                duo_ok = (oh.q_conv_hist && oh.k_conv_hist && oh.v_conv_hist && oh.ssm_hist);
                                if (duo_ok) ds.gdp_hist_bytes += hist_slots * gdp_base_b;
                            }
                        }
                    }
                }

                if (bw.spec.ffn == FfnKind::MOE) {
                    duo_ok = duo_ok && copy_linear(src_dev, bw.moe.shared_w1, helper, dst_dev, pw.moe.shared_w1);
                    duo_ok = duo_ok && copy_linear(src_dev, bw.moe.shared_w2, helper, dst_dev, pw.moe.shared_w2);
                } else if (bw.spec.ffn == FfnKind::DENSE) {
                    duo_ok = duo_ok && copy_linear(src_dev, bw.dense.w1, helper, dst_dev, pw.dense.w1);
                    duo_ok = duo_ok && copy_linear(src_dev, bw.dense.w2, helper, dst_dev, pw.dense.w2);
                }
            }

            // Output head half [0, V0) and readout buffers on GPU 0
            if (duo_ok) {
                void* p = nullptr;
                duo_ok = duo_ok && copy_dev_buf(g1.dev_id, g1.d_readout_logit, 0, g0.dev_id, (size_t)R * sizeof(float), p);
                ds.d_readout_logit_g0 = static_cast<float*>(p);
                duo_ok = duo_ok && copy_dev_buf(g1.dev_id, g1.d_final_norm_w, 0, g0.dev_id, (size_t)H * 2u, p);
                ds.d_final_norm_w_g0 = static_cast<__nv_bfloat16*>(p);
                duo_ok = duo_ok && copy_linear(g1.dev_id, out_h0_meta, 0, g0.dev_id, ds.output_w_h0);
                if (duo_ok) {
                    ds.readout_rows = (int)ro_rows;
                    ds.d_final_h_g0    = ds.alloc_dev<__nv_bfloat16>(0, g0.dev_id, (size_t)Impl::DuoState::kMaxT * (size_t)H, err);
                    ds.d_logits_g0     = ds.alloc_dev<float>(0, g0.dev_id, ro_rows * (size_t)std::max(1, V0), err);
                    ds.d_argmax_id_g0  = ds.alloc_dev<int32_t>(0, g0.dev_id, Impl::DuoState::kArgmaxPad, err);
                    ds.d_argmax_val_g0 = ds.alloc_dev<float>(0, g0.dev_id, Impl::DuoState::kArgmaxPad, err);
                    ds.d_cand_max_g0   = ds.alloc_dev<float>(0, g0.dev_id, ro_rows * Impl::DuoState::kArgmaxPad, err);
                    ds.d_cand_cnt_g0   = ds.alloc_dev<int32_t>(0, g0.dev_id, ro_rows, err);
                    ds.d_cand_val_g0   = ds.alloc_dev<float>(0, g0.dev_id, ro_rows * Impl::DuoState::kMaxCand, err);
                    ds.d_cand_id_g0    = ds.alloc_dev<int32_t>(0, g0.dev_id, ro_rows * (Impl::DuoState::kMaxCand + Impl::DuoState::kArgmaxPad), err);
                    duo_ok = (ds.d_final_h_g0 && ds.d_logits_g0 && ds.d_argmax_id_g0 && ds.d_argmax_val_g0 &&
                              ds.d_cand_max_g0 && ds.d_cand_cnt_g0 && ds.d_cand_val_g0 && ds.d_cand_id_g0);
                    if (duo_ok) {
                        cudaError_t ce = cudaMallocHost(&ds.h_logits_half, (size_t)std::max(1, V0) * sizeof(float));
                        if (ce != cudaSuccess) { duo_ok = false; err = cudaGetErrorString(ce); }
                    }
                }
            }

            // Swap buffers, flags, error words, and row-split scratch
            if (duo_ok) {
                const int max_split = std::max({H, (gdp_fused_dim + 1) / 2, (cfg_.hidden_dim + 1) / 2});
                const int moe_swap_elems = 2 * H + 2 * L + 2 * cfg_.num_experts_per_tok + 2;
                ds.slot_elems = (((Impl::DuoState::kMaxT * std::max(moe_swap_elems, max_split)) + 63) / 64) * 64;
                const size_t buf_bytes = (size_t)4 * (size_t)ds.slot_elems * sizeof(uint16_t);
                cudaError_t ce = cudaHostAlloc(&ds.h_flags, 128 * sizeof(uint32_t),
                                               cudaHostAllocMapped | cudaHostAllocPortable);
                if (ce != cudaSuccess) { duo_ok = false; err = cudaGetErrorString(ce); }
                if (duo_ok) std::memset(ds.h_flags, 0, 128 * sizeof(uint32_t));
                for (int gi = 0; gi < 2 && duo_ok; ++gi) {
                    const int dev = impl_->gpus[(size_t)gi].dev_id;
                    ce = cudaHostAlloc(&ds.h_buf[gi], buf_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
                    if (ce != cudaSuccess) { duo_ok = false; err = cudaGetErrorString(ce); break; }
                    ce = cudaMallocHost(&ds.h_cand_val[gi], ro_rows * Impl::DuoState::kMaxCand * sizeof(float));
                    if (ce != cudaSuccess) { duo_ok = false; err = cudaGetErrorString(ce); break; }
                    ce = cudaMallocHost(&ds.h_cand_id[gi], ro_rows * Impl::DuoState::kMaxCand * sizeof(int32_t));
                    if (ce != cudaSuccess) { duo_ok = false; err = cudaGetErrorString(ce); break; }
                    ds.d_bad[gi] = ds.alloc_dev<uint32_t>(gi, dev, 1, err);
                    ds.d_tmp[gi] = ds.alloc_dev<__nv_bfloat16>(gi, dev, (size_t)Impl::DuoState::kMaxT * (size_t)max_split, err);
                    if (!ds.d_bad[gi] || !ds.d_tmp[gi]) { duo_ok = false; break; }
                    NC_CUDA_CHECK(cudaSetDevice(dev));
                    NC_CUDA_CHECK(cudaMemset(ds.d_bad[gi], 0, sizeof(uint32_t)));
                }
                for (int gi = 0; gi < 2 && duo_ok; ++gi) {
                    const int dev = impl_->gpus[(size_t)gi].dev_id;
                    NC_CUDA_CHECK(cudaSetDevice(dev));
                    if (cudaHostGetDevicePointer(&ds.d_flags_g[gi], ds.h_flags, 0) != cudaSuccess ||
                        cudaHostGetDevicePointer(&ds.d_buf_mine[gi], ds.h_buf[gi], 0) != cudaSuccess ||
                        cudaHostGetDevicePointer(&ds.d_buf_his[gi], ds.h_buf[1 - gi], 0) != cudaSuccess) {
                        duo_ok = false;
                        err = "duo cudaHostGetDevicePointer failed";
                    }
                }
            }

            // Pre-build duo GDP rollback descriptors so verification rollback never allocates in a round.
            if (duo_ok && alloc_gdp_hist) {
                const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
                const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
                const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
                const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
                for (int gi = 0; gi < 2 && duo_ok; ++gi) {
                    std::vector<NcRollbackDesc> descs;
                    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                        const auto& bw = impl_->blocks[(size_t)b];
                        if (bw.spec.mixer != MixerKind::GDP || (1 - bw.gpu_slot) != gi) continue;
                        auto& gs = ds.gdp_states[(size_t)bw.spec.gdp_idx];
                        descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2u)});
                        descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2u)});
                        descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2u)});
                        descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4u)});
                    }
                    if (descs.empty()) continue;
                    const int dev = impl_->gpus[(size_t)gi].dev_id;
                    NC_CUDA_CHECK(cudaSetDevice(dev));
                    NcRollbackDesc* d_tmp = nullptr;
                    cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                    if (de == cudaSuccess)
                        de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                    if (de != cudaSuccess) {
                        if (d_tmp) cudaFree(d_tmp);
                        duo_ok = false;
                        err = std::string("duo rollback descriptors: ") + cudaGetErrorString(de);
                        break;
                    }
                    ds.d_rb_desc[gi] = d_tmp;
                    ds.n_rb_desc[gi] = (int)descs.size();
                    ds.rb_max_bytes[gi] = std::max({q_sz * 2u, k_sz * 2u, v_sz * 2u, s_sz * 4u});
                }
                if (duo_ok && impl_->df2_want && !build_duo_owner_rb_descs(err)) {
                    duo_ok = false;
                }
            }

            // Mirror as many DSA+MoE blocks' routed path + experts onto the helper card as fit,
            // keeping at least 512 MiB free per card after all other allocations.
            int dsa_total[2] = {0, 0};
            size_t mirrored_bytes[2] = {0, 0};
            if (duo_ok && E > 0) {
                constexpr size_t kMirrorSpareBytes = 512ULL << 20;
                const char* lim_env = std::getenv("STRATA_NC_DUO_MIRROR_MAX_BYTES");
                size_t mirror_cap = std::numeric_limits<size_t>::max();
                if (lim_env && lim_env[0] != '\0') {
                    char* endp = nullptr;
                    unsigned long long v = std::strtoull(lim_env, &endp, 10);
                    if (endp != lim_env) mirror_cap = (size_t)v;
                }
                for (size_t bi = 0; bi < impl_->blocks.size(); ++bi) {
                    const auto& bw = impl_->blocks[bi];
                    if (bw.spec.mixer != MixerKind::DSA_MQA || bw.spec.ffn != FfnKind::MOE) continue;
                    const int owner = bw.gpu_slot;
                    const int helper = 1 - owner;
                    dsa_total[helper]++;

                    const auto& bm = bw.moe;
                    if (bm.vram_resident_count != E || !bm.d_expert_pool || (int)bm.expert_to_slot.size() != E) continue;
                    bool all_on_card = true;
                    for (int e = 0; e < E; ++e) {
                        if (bm.expert_to_slot[(size_t)e] < 0) { all_on_card = false; break; }
                    }
                    if (!all_on_card) continue;

                    const size_t exp_bytes = bm.eb.total();
                    const size_t pool_bytes = (size_t)E * exp_bytes;
                    const size_t block_bytes =
                        pool_bytes +
                        2u * (size_t)E * sizeof(const uint8_t*) +
                        (size_t)R * sizeof(float) +
                        (size_t)H * 2u +
                        Impl::nc_linear_bytes(bm.gate) +
                        (size_t)E * sizeof(float) +
                        Impl::nc_linear_bytes(bm.down_proj) +
                        (size_t)L * 2u +
                        Impl::nc_linear_bytes(bm.up_proj) +
                        (bm.d_had_w1_signs ? (size_t)L * sizeof(float) : 0u) +
                        (bm.d_had_w2_signs ? (size_t)I * sizeof(float) : 0u);

                    if (mirrored_bytes[helper] > mirror_cap || block_bytes > mirror_cap - mirrored_bytes[helper]) continue;
                    const int src_dev = impl_->gpus[(size_t)owner].dev_id;
                    const int dst_dev = impl_->gpus[(size_t)helper].dev_id;
                    size_t fb_now = 0, tb_now = 0;
                    if (cudaSetDevice(dst_dev) != cudaSuccess) continue;
                    cudaMemGetInfo(&fb_now, &tb_now);
                    const size_t extra_spare = (impl_->df2_want && (helper == 0 || g0.dev_id == g1.dev_id))
                        ? impl_->df2_est_bytes : 0u;
                    if (fb_now < block_bytes + kMirrorSpareBytes + extra_spare) continue;

                    const size_t alloc_mark = ds.allocs[helper].size();
                    auto& pm = ds.partner_blocks[bi].moe;
                    auto rollback_mirror = [&]() {
                        cudaSetDevice(dst_dev);
                        for (size_t ai = alloc_mark; ai < ds.allocs[helper].size(); ++ai) {
                            if (ds.allocs[helper][ai]) cudaFree(ds.allocs[helper][ai]);
                        }
                        ds.allocs[helper].resize(alloc_mark);
                        NcLinearWeight sw1 = pm.shared_w1;
                        NcLinearWeight sw2 = pm.shared_w2;
                        pm = MoeLayerWeights{};
                        pm.shared_w1 = sw1;
                        pm.shared_w2 = sw2;
                        err.clear();
                    };

                    bool mok = true;
                    void* p = nullptr;
                    mok = mok && copy_dev_buf(src_dev, bm.d_shortcut_read_logit, helper, dst_dev, (size_t)R * sizeof(float), p);
                    pm.d_shortcut_read_logit = static_cast<float*>(p);
                    mok = mok && copy_dev_buf(src_dev, bm.shortcut_pre_norm, helper, dst_dev, (size_t)H * 2u, p);
                    pm.shortcut_pre_norm = static_cast<__nv_bfloat16*>(p);
                    mok = mok && copy_linear(src_dev, bm.gate, helper, dst_dev, pm.gate);
                    mok = mok && copy_dev_buf(src_dev, bm.router_biases, helper, dst_dev, (size_t)E * sizeof(float), p);
                    pm.router_biases = static_cast<float*>(p);
                    mok = mok && copy_linear(src_dev, bm.down_proj, helper, dst_dev, pm.down_proj);
                    mok = mok && copy_dev_buf(src_dev, bm.latent_norm, helper, dst_dev, (size_t)L * 2u, p);
                    pm.latent_norm = static_cast<__nv_bfloat16*>(p);
                    mok = mok && copy_linear(src_dev, bm.up_proj, helper, dst_dev, pm.up_proj);
                    if (mok && bm.d_had_w1_signs) {
                        mok = copy_dev_buf(src_dev, bm.d_had_w1_signs, helper, dst_dev, (size_t)L * sizeof(float), p);
                        pm.d_had_w1_signs = static_cast<const float*>(p);
                    }
                    if (mok && bm.d_had_w2_signs) {
                        mok = copy_dev_buf(src_dev, bm.d_had_w2_signs, helper, dst_dev, (size_t)I * sizeof(float), p);
                        pm.d_had_w2_signs = static_cast<const float*>(p);
                    }

                    if (mok) {
                        pm.eb = bm.eb;
                        pm.is_kquant = bm.is_kquant;
                        pm.is_tq2_t = bm.is_tq2_t;
                        pm.had_w1 = bm.had_w1;
                        pm.had_w2 = bm.had_w2;
                        pm.w1_qtype = bm.w1_qtype;
                        pm.w2_qtype = bm.w2_qtype;
                        pm.tq_dispatch = bm.tq_dispatch;
                        pm.tq_w1_cpu_fn = bm.tq_w1_cpu_fn;
                        pm.tq_w2_cpu_fn = bm.tq_w2_cpu_fn;
                        pm.pinned_mxfp4_no_host = true;
                        pm.d_expert_pool = ds.alloc_dev<uint8_t>(helper, dst_dev, pool_bytes, err);
                        pm.d_exp_w1_ptrs = ds.alloc_dev<const uint8_t*>(helper, dst_dev, (size_t)E, err);
                        pm.d_exp_w2_ptrs = ds.alloc_dev<const uint8_t*>(helper, dst_dev, (size_t)E, err);
                        mok = (pm.d_expert_pool && pm.d_exp_w1_ptrs && pm.d_exp_w2_ptrs);
                    }
                    if (mok) {
                        if (src_dev != dst_dev && h_copy.size() < exp_bytes) h_copy.resize(exp_bytes);
                        pm.h_exp_w1_ptrs.resize((size_t)E);
                        pm.h_exp_w2_ptrs.resize((size_t)E);
                        pm.expert_to_slot.resize((size_t)E);
                        pm.slot_to_expert.resize((size_t)E);
                        pm.slot_last_use.assign((size_t)E, 1);
                        pm.expert_hits.assign((size_t)E, 0);
                        pm.profile_hits.assign((size_t)E, 0);
                        pm.vram_slots = E;
                        pm.vram_resident_count = E;
                        for (int e = 0; e < E && mok; ++e) {
                            const int src_slot = bm.expert_to_slot[(size_t)e];
                            const uint8_t* src_p = bm.gpu_slot_base(src_slot, bm.eb);
                            uint8_t* dst_p = pm.gpu_slot_base(e, pm.eb);
                            if (src_dev == dst_dev) {
                                if (cudaSetDevice(dst_dev) != cudaSuccess ||
                                    cudaMemcpy(dst_p, src_p, exp_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) mok = false;
                            } else {
                                if (cudaSetDevice(src_dev) != cudaSuccess ||
                                    cudaMemcpy(h_copy.data(), src_p, exp_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaSetDevice(dst_dev) != cudaSuccess ||
                                    cudaMemcpy(dst_p, h_copy.data(), exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess) mok = false;
                            }
                            pm.expert_to_slot[(size_t)e] = e;
                            pm.slot_to_expert[(size_t)e] = e;
                            pm.h_exp_w1_ptrs[(size_t)e] = pm.gpu_w1_p(e, pm.eb);
                            pm.h_exp_w2_ptrs[(size_t)e] = pm.gpu_w2_p(e, pm.eb);
                        }
                        if (mok) {
                            if (cudaSetDevice(dst_dev) != cudaSuccess ||
                                cudaMemcpy(pm.d_exp_w1_ptrs, pm.h_exp_w1_ptrs.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
                                cudaMemcpy(pm.d_exp_w2_ptrs, pm.h_exp_w2_ptrs.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess) {
                                mok = false;
                            }
                        }
                    }

                    if (!mok) {
                        rollback_mirror();
                    } else {
                        ds.dsa_moe_mirrored[bi] = 1;
                        ds.mirrored_dsa_count[helper]++;
                        mirrored_bytes[helper] += block_bytes;
                    }
                }
            }

            if (duo_ok) {
                ds.seq = 1;
                ds.w0.start();
                ds.w1.start();
                ds.eligible = true;
                if (impl_->pipe.eligible && !init_head_share(err)) {
                    free_duo_owner_rb_descs();
                    ds.shutdown_and_free(g0.dev_id, g1.dev_id);
                    std::fprintf(stderr, "[nc] duo mode disabled (output head share: %s)\n", err.c_str());
                    err.clear();
                    return true;
                }
                if (!opts_.quiet) {
                    std::fprintf(stderr,
                                 "[nc] duo mode enabled (GPU%d + GPU%d, partner copies %.2f / %.2f GiB, "
                                 "T=1..%d)\n",
                                 g0.dev_id, g1.dev_id,
                                 (double)need_b[0] / (1024.0 * 1024.0 * 1024.0),
                                 (double)need_b[1] / (1024.0 * 1024.0 * 1024.0),
                                 Impl::DuoState::kMaxT);
                    if (dsa_total[0] > 0 || dsa_total[1] > 0) {
                        std::fprintf(stderr,
                                     "[nc] duo DSA+MoE mirror: GPU%d %d/%d blocks (%.2f GiB), "
                                     "GPU%d %d/%d blocks (%.2f GiB)\n",
                                     g0.dev_id, ds.mirrored_dsa_count[0], dsa_total[0],
                                     (double)mirrored_bytes[0] / (1024.0 * 1024.0 * 1024.0),
                                     g1.dev_id, ds.mirrored_dsa_count[1], dsa_total[1],
                                     (double)mirrored_bytes[1] / (1024.0 * 1024.0 * 1024.0));
                    }
                    std::fflush(stderr);
                }
            } else {
                free_duo_owner_rb_descs();
                ds.shutdown_and_free(g0.dev_id, g1.dev_id);
                if (!opts_.quiet) {
                    std::fprintf(stderr,
                                 "[nc] duo mode disabled (init failed: %s)\n", err.c_str());
                    std::fflush(stderr);
                }
                err.clear();
            }
        }
    }
    if (skip_reason && force_on && !opts_.quiet) {
        std::fprintf(stderr,
                     "[nc] STRATA_NC_DUO=1 ignored (%s)\n", skip_reason);
        std::fflush(stderr);
    }
    return true;
}

bool NcEngine::install_duo_hot_copies(const std::vector<std::vector<int>>& chosen_by_block,
                                      std::string& err, bool log_summary) {
    if (!impl_ || !impl_->duo.eligible || impl_->gpus.size() < 2) return true;
    auto& ds = impl_->duo;
    auto& g0 = impl_->gpus[0];
    auto& g1 = impl_->gpus[1];
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int E = cfg_.num_experts;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    if (E <= 0) return true;

    ds.hot_copy_blocks.assign(impl_->blocks.size(), 0);
    ds.owner_exp_w1_ptrs.assign(impl_->blocks.size(), nullptr);
    ds.owner_exp_w2_ptrs.assign(impl_->blocks.size(), nullptr);
    ds.hot_copy_mask.assign(impl_->blocks.size(), std::vector<uint8_t>());
    ds.hot_copy_count[0] = 0;
    ds.hot_copy_count[1] = 0;

    std::vector<uint8_t> h_copy;
    auto copy_dev_buf = [&](int src_dev, const void* src_ptr, int dst_gi, int dst_dev,
                            size_t bytes, void*& out_ptr) -> bool {
        out_ptr = nullptr;
        if (!src_ptr || bytes == 0) return true;
        uint8_t* dst = ds.alloc_dev<uint8_t>(dst_gi, dst_dev, bytes, err);
        if (!dst) return false;
        if (src_dev == dst_dev) {
            NC_CUDA_CHECK(cudaSetDevice(dst_dev));
            NC_CUDA_CHECK(cudaMemcpy(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice));
        } else {
            if (h_copy.size() < bytes) h_copy.resize(bytes);
            NC_CUDA_CHECK(cudaSetDevice(src_dev));
            NC_CUDA_CHECK(cudaMemcpy(h_copy.data(), src_ptr, bytes, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaSetDevice(dst_dev));
            NC_CUDA_CHECK(cudaMemcpy(dst, h_copy.data(), bytes, cudaMemcpyHostToDevice));
        }
        out_ptr = dst;
        return true;
    };
    auto copy_linear = [&](int src_dev, const NcLinearWeight& W, int dst_gi, int dst_dev,
                           NcLinearWeight& outW) -> bool {
        outW = W;
        outW.bf16 = nullptr;
        outW.raw = nullptr;
        outW.e8m0 = nullptr;
        if (W.N <= 0 || W.K <= 0) return true;
        void* p = nullptr;
        if (W.qtype == NcQuantType::BF16) {
            if (!copy_dev_buf(src_dev, W.bf16, dst_gi, dst_dev, (size_t)W.N * (size_t)W.K * 2u, p)) return false;
            outW.bf16 = static_cast<__nv_bfloat16*>(p);
        } else if (W.qtype == NcQuantType::FP8_B32) {
            if (!copy_dev_buf(src_dev, W.fp8, dst_gi, dst_dev, (size_t)W.N * (size_t)W.K, p)) return false;
            outW.fp8 = static_cast<uint8_t*>(p);
            void* sp = nullptr;
            if (!copy_dev_buf(src_dev, W.e8m0, dst_gi, dst_dev, (size_t)W.N * (size_t)(W.K / 32), sp)) return false;
            outW.e8m0 = static_cast<uint8_t*>(sp);
        } else {
            const size_t nb = (size_t)W.N * nc_qtype_row_bytes(W.qtype, W.K);
            if (!copy_dev_buf(src_dev, W.raw, dst_gi, dst_dev, nb, p)) return false;
            outW.raw = static_cast<uint8_t*>(p);
        }
        return true;
    };

    int total_gdp_moe[2] = {0, 0};
    double sum_share[2] = {0.0, 0.0};
    for (size_t bi = 0; bi < impl_->blocks.size(); ++bi) {
        const auto& bw = impl_->blocks[bi];
        if (bw.spec.mixer != MixerKind::GDP || bw.spec.ffn != FfnKind::MOE) continue;
        const int owner = bw.gpu_slot;
        const int helper = 1 - owner;
        const auto& bm = bw.moe;
        if (!bm.is_tq2_t || !bm.tq_dispatch.valid() ||
            bm.vram_resident_count != E || !bm.d_expert_pool || (int)bm.expert_to_slot.size() != E) {
            continue;
        }
        total_gdp_moe[helper]++;
        if (bi >= chosen_by_block.size() || chosen_by_block[bi].empty()) continue;

        std::vector<uint8_t> mask((size_t)E, 0);
        std::vector<int> chosen;
        chosen.reserve(chosen_by_block[bi].size());
        for (int e : chosen_by_block[bi]) {
            if (e < 0 || e >= E || mask[(size_t)e] != 0) continue;
            if (bm.expert_to_slot[(size_t)e] < 0) continue;
            mask[(size_t)e] = 1;
            chosen.push_back(e);
        }
        if (chosen.empty()) continue;

        const int src_dev = impl_->gpus[(size_t)owner].dev_id;
        const int dst_dev = impl_->gpus[(size_t)helper].dev_id;
        const size_t helper_mark = ds.allocs[helper].size();
        const size_t owner_mark = ds.allocs[owner].size();
        auto& pm = ds.partner_blocks[bi].moe;

        auto rollback_block = [&]() {
            cudaSetDevice(dst_dev);
            for (size_t ai = helper_mark; ai < ds.allocs[helper].size(); ++ai) {
                if (ds.allocs[helper][ai]) cudaFree(ds.allocs[helper][ai]);
            }
            ds.allocs[helper].resize(helper_mark);
            cudaSetDevice(src_dev);
            for (size_t ai = owner_mark; ai < ds.allocs[owner].size(); ++ai) {
                if (ds.allocs[owner][ai]) cudaFree(ds.allocs[owner][ai]);
            }
            ds.allocs[owner].resize(owner_mark);
            NcLinearWeight sw1 = pm.shared_w1;
            NcLinearWeight sw2 = pm.shared_w2;
            pm = MoeLayerWeights{};
            pm.shared_w1 = sw1;
            pm.shared_w2 = sw2;
            ds.owner_exp_w1_ptrs[bi] = nullptr;
            ds.owner_exp_w2_ptrs[bi] = nullptr;
            err.clear();
        };

        bool mok = true;
        void* p = nullptr;
        mok = mok && copy_dev_buf(src_dev, bm.d_shortcut_read_logit, helper, dst_dev, (size_t)R * sizeof(float), p);
        pm.d_shortcut_read_logit = static_cast<float*>(p);
        mok = mok && copy_dev_buf(src_dev, bm.shortcut_pre_norm, helper, dst_dev, (size_t)H * 2u, p);
        pm.shortcut_pre_norm = static_cast<__nv_bfloat16*>(p);
        mok = mok && copy_linear(src_dev, bm.gate, helper, dst_dev, pm.gate);
        mok = mok && copy_dev_buf(src_dev, bm.router_biases, helper, dst_dev, (size_t)E * sizeof(float), p);
        pm.router_biases = static_cast<float*>(p);
        mok = mok && copy_linear(src_dev, bm.down_proj, helper, dst_dev, pm.down_proj);
        mok = mok && copy_dev_buf(src_dev, bm.latent_norm, helper, dst_dev, (size_t)L * 2u, p);
        pm.latent_norm = static_cast<__nv_bfloat16*>(p);
        mok = mok && copy_linear(src_dev, bm.up_proj, helper, dst_dev, pm.up_proj);
        if (mok && bm.d_had_w1_signs) {
            mok = copy_dev_buf(src_dev, bm.d_had_w1_signs, helper, dst_dev, (size_t)L * sizeof(float), p);
            pm.d_had_w1_signs = static_cast<const float*>(p);
        }
        if (mok && bm.d_had_w2_signs) {
            mok = copy_dev_buf(src_dev, bm.d_had_w2_signs, helper, dst_dev, (size_t)I * sizeof(float), p);
            pm.d_had_w2_signs = static_cast<const float*>(p);
        }

        const size_t exp_bytes = bm.eb.total();
        const size_t pool_bytes = chosen.size() * exp_bytes;
        if (mok) {
            pm.eb = bm.eb;
            pm.is_kquant = bm.is_kquant;
            pm.is_tq2_t = bm.is_tq2_t;
            pm.had_w1 = bm.had_w1;
            pm.had_w2 = bm.had_w2;
            pm.w1_qtype = bm.w1_qtype;
            pm.w2_qtype = bm.w2_qtype;
            pm.tq_dispatch = bm.tq_dispatch;
            pm.tq_w1_cpu_fn = bm.tq_w1_cpu_fn;
            pm.tq_w2_cpu_fn = bm.tq_w2_cpu_fn;
            pm.pinned_mxfp4_no_host = true;
            pm.d_expert_pool = ds.alloc_dev<uint8_t>(helper, dst_dev, pool_bytes, err);
            pm.d_exp_w1_ptrs = ds.alloc_dev<const uint8_t*>(helper, dst_dev, (size_t)E, err);
            pm.d_exp_w2_ptrs = ds.alloc_dev<const uint8_t*>(helper, dst_dev, (size_t)E, err);
            ds.owner_exp_w1_ptrs[bi] = ds.alloc_dev<const uint8_t*>(owner, src_dev, (size_t)E, err);
            ds.owner_exp_w2_ptrs[bi] = ds.alloc_dev<const uint8_t*>(owner, src_dev, (size_t)E, err);
            mok = (pm.d_expert_pool && pm.d_exp_w1_ptrs && pm.d_exp_w2_ptrs &&
                   ds.owner_exp_w1_ptrs[bi] && ds.owner_exp_w2_ptrs[bi]);
        }
        if (mok) {
            if (src_dev != dst_dev && h_copy.size() < exp_bytes) h_copy.resize(exp_bytes);
            pm.h_exp_w1_ptrs.assign((size_t)E, nullptr);
            pm.h_exp_w2_ptrs.assign((size_t)E, nullptr);
            std::vector<const uint8_t*> own_w1((size_t)E, nullptr);
            std::vector<const uint8_t*> own_w2((size_t)E, nullptr);
            for (int e = 0; e < E; ++e) {
                if (mask[(size_t)e] != 0) continue;
                const int slot = bm.expert_to_slot[(size_t)e];
                if (slot >= 0) {
                    own_w1[(size_t)e] = bm.gpu_w1_p(slot, bm.eb);
                    own_w2[(size_t)e] = bm.gpu_w2_p(slot, bm.eb);
                }
            }
            for (size_t si = 0; si < chosen.size() && mok; ++si) {
                const int e = chosen[si];
                const int src_slot = bm.expert_to_slot[(size_t)e];
                const uint8_t* src_p = bm.gpu_slot_base(src_slot, bm.eb);
                uint8_t* dst_p = pm.gpu_slot_base((int)si, pm.eb);
                if (src_dev == dst_dev) {
                    if (cudaSetDevice(dst_dev) != cudaSuccess ||
                        cudaMemcpy(dst_p, src_p, exp_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) mok = false;
                } else {
                    if (cudaSetDevice(src_dev) != cudaSuccess ||
                        cudaMemcpy(h_copy.data(), src_p, exp_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaSetDevice(dst_dev) != cudaSuccess ||
                        cudaMemcpy(dst_p, h_copy.data(), exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess) mok = false;
                }
                pm.h_exp_w1_ptrs[(size_t)e] = pm.gpu_w1_p((int)si, pm.eb);
                pm.h_exp_w2_ptrs[(size_t)e] = pm.gpu_w2_p((int)si, pm.eb);
            }
            if (mok) {
                if (cudaSetDevice(dst_dev) != cudaSuccess ||
                    cudaMemcpy(pm.d_exp_w1_ptrs, pm.h_exp_w1_ptrs.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(pm.d_exp_w2_ptrs, pm.h_exp_w2_ptrs.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaSetDevice(src_dev) != cudaSuccess ||
                    cudaMemcpy(ds.owner_exp_w1_ptrs[bi], own_w1.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(ds.owner_exp_w2_ptrs[bi], own_w2.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess) {
                    mok = false;
                }
            }
        }
        if (!mok) {
            rollback_block();
            continue;
        }
        ds.hot_copy_blocks[bi] = 1;
        ds.hot_copy_mask[bi] = std::move(mask);
        ds.hot_copy_count[helper] += (int)chosen.size();

        const int mi = bw.spec.moe_idx;
        if (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers &&
            impl_->eprof_counts.size() == (size_t)cfg_.num_moe_layers * (size_t)E) {
            const uint64_t* cnts = impl_->eprof_counts.data() + (size_t)mi * (size_t)E;
            uint64_t tot = 0, cov = 0;
            for (int e = 0; e < E; ++e) {
                tot += cnts[e];
                if (ds.hot_copy_mask[bi][(size_t)e] != 0) cov += cnts[e];
            }
            if (tot > 0) sum_share[helper] += (double)cov / (double)tot;
        }
    }

    if (log_summary && !opts_.quiet && (ds.hot_copy_count[0] > 0 || ds.hot_copy_count[1] > 0)) {
        const double pct0 = (total_gdp_moe[0] > 0) ? (100.0 * sum_share[0] / (double)total_gdp_moe[0]) : 0.0;
        const double pct1 = (total_gdp_moe[1] > 0) ? (100.0 * sum_share[1] / (double)total_gdp_moe[1]) : 0.0;
        std::fprintf(stderr,
                     "[nc] duo hot expert copies: GPU%d %d copies (%.1f%% share), GPU%d %d copies (%.1f%% share)\n",
                     g0.dev_id, ds.hot_copy_count[0], pct0,
                     g1.dev_id, ds.hot_copy_count[1], pct1);
        std::fflush(stderr);
    }
    return true;
}

bool NcEngine::init_duo_expert_copies(std::string& err) {
    if (!impl_ || !impl_->duo.eligible || impl_->gpus.size() < 2) return true;
    const char* env = std::getenv("STRATA_NC_DUO_COPIES");
    if (!env || env[0] != '1' || env[1] != '\0') return true;   // off by default: slower without drafts, no faster with them
    if (opts_.elastic || impl_->peer.active() ||
        placement_.total_vram_experts < placement_.total_moe_experts ||
        placement_.total_peer_experts > 0) {
        return true;
    }
    const int E = cfg_.num_experts;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    if (E <= 0 || cfg_.num_moe_layers <= 0 || !placement_.eprof_loaded ||
        impl_->eprof_counts.size() != (size_t)cfg_.num_moe_layers * (size_t)E) {
        return true;
    }

    const size_t reserve_b = (size_t)(opts_.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
    const bool same_dev = (impl_->gpus[0].dev_id == impl_->gpus[1].dev_id);
    std::vector<std::vector<int>> chosen_by_block(impl_->blocks.size());

    struct Cand {
        size_t bi;
        int e;
        double share;
        double score;
        size_t exp_bytes;
    };

    size_t shared_budget = 0;
    if (same_dev) {
        size_t fb = 0, tb = 0;
        if (cudaSetDevice(impl_->gpus[0].dev_id) == cudaSuccess) cudaMemGetInfo(&fb, &tb);
        shared_budget = (fb > reserve_b) ? (fb - reserve_b) : 0u;
    }

    // Balance cap per block: beyond ~45% hit share, helper (mixer + shared + copied experts)
    // becomes slower than owner, so remaining VRAM goes to flatter blocks.
    constexpr double kMaxBlockShare = 0.45;

    for (int helper = 0; helper < 2; ++helper) {
        size_t budget = 0;
        if (same_dev) {
            budget = (helper == 0) ? (shared_budget / 2u) : (shared_budget - shared_budget / 2u);
        } else {
            size_t fb = 0, tb = 0;
            if (cudaSetDevice(impl_->gpus[(size_t)helper].dev_id) != cudaSuccess) continue;
            cudaMemGetInfo(&fb, &tb);
            budget = (fb > reserve_b) ? (fb - reserve_b) : 0u;
        }
        if (budget == 0) continue;

        std::vector<size_t> fixed_bytes(impl_->blocks.size(), 0);
        std::vector<uint8_t> opened(impl_->blocks.size(), 0);
        std::vector<double> block_share(impl_->blocks.size(), 0.0);
        std::vector<Cand> cands;

        for (size_t bi = 0; bi < impl_->blocks.size(); ++bi) {
            const auto& bw = impl_->blocks[bi];
            if (bw.spec.mixer != MixerKind::GDP || bw.spec.ffn != FfnKind::MOE) continue;
            if (1 - bw.gpu_slot != helper) continue;
            const auto& bm = bw.moe;
            if (!bm.is_tq2_t || !bm.tq_dispatch.valid() ||
                bm.vram_resident_count != E || !bm.d_expert_pool || (int)bm.expert_to_slot.size() != E) {
                continue;
            }
            const int mi = bw.spec.moe_idx;
            if (mi < 0 || mi >= cfg_.num_moe_layers) continue;
            const uint64_t* cnts = impl_->eprof_counts.data() + (size_t)mi * (size_t)E;
            uint64_t total_hits = 0;
            for (int e = 0; e < E; ++e) total_hits += cnts[e];
            if (total_hits == 0) continue;

            const size_t exp_b = bm.eb.total();
            if (exp_b == 0) continue;
            fixed_bytes[bi] =
                2u * (size_t)E * sizeof(const uint8_t*) +
                (size_t)R * sizeof(float) +
                (size_t)H * 2u +
                Impl::nc_linear_bytes(bm.gate) +
                (size_t)E * sizeof(float) +
                Impl::nc_linear_bytes(bm.down_proj) +
                (size_t)L * 2u +
                Impl::nc_linear_bytes(bm.up_proj) +
                (bm.d_had_w1_signs ? (size_t)L * sizeof(float) : 0u) +
                (bm.d_had_w2_signs ? (size_t)I * sizeof(float) : 0u);

            for (int e = 0; e < E; ++e) {
                if (cnts[e] == 0 || bm.expert_to_slot[(size_t)e] < 0) continue;
                const double sh = (double)cnts[e] / (double)total_hits;
                cands.push_back({bi, e, sh, sh / (double)exp_b, exp_b});
            }
        }

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.bi != b.bi) return a.bi < b.bi;
            return a.e < b.e;
        });

        for (const auto& c : cands) {
            if (block_share[c.bi] >= kMaxBlockShare) continue;
            const size_t need = c.exp_bytes + (opened[c.bi] ? 0u : fixed_bytes[c.bi]);
            if (need > budget) continue;
            budget -= need;
            opened[c.bi] = 1;
            block_share[c.bi] += c.share;
            chosen_by_block[c.bi].push_back(c.e);
        }
    }

    return install_duo_hot_copies(chosen_by_block, err, true);
}

bool NcEngine::duo_bring_gdp_home(int slot, std::string& err) {
    if (!impl_ || !impl_->duo.eligible || slot < 0 || slot >= (int)impl_->slots.size()) return true;
    auto& sl = impl_->slots[(size_t)slot];
    if (!sl.gdp_on_helper) return true;

    auto& ds = impl_->duo;
    for (int gi = 0; gi < 2; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    const size_t q_b = (size_t)cfg_.gdp_q_dim() * 3u * 2u;
    const size_t k_b = (size_t)cfg_.gdp_k_dim() * 3u * 2u;
    const size_t v_b = (size_t)cfg_.gdp_v_dim() * 3u * 2u;
    const size_t s_b = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t max_b = std::max({q_b, k_b, v_b, s_b});
    if (ds.h_gdp_stage.size() < max_b) ds.h_gdp_stage.resize(max_b);

    auto copy_buf = [&](int src_dev, const void* src_p, int dst_dev, void* dst_p, size_t bytes) -> bool {
        if (bytes == 0 || !src_p || !dst_p) return true;
        if (src_dev == dst_dev) {
            NC_CUDA_CHECK(cudaSetDevice(dst_dev));
            NC_CUDA_CHECK(cudaMemcpy(dst_p, src_p, bytes, cudaMemcpyDeviceToDevice));
        } else if (impl_->p2p_pair.size() > 1 && impl_->p2p_pair[1]) {
            NC_CUDA_CHECK(cudaMemcpyPeer(dst_p, dst_dev, src_p, src_dev, bytes));
        } else {
            NC_CUDA_CHECK(cudaSetDevice(src_dev));
            NC_CUDA_CHECK(cudaMemcpy(ds.h_gdp_stage.data(), src_p, bytes, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaSetDevice(dst_dev));
            NC_CUDA_CHECK(cudaMemcpy(dst_p, ds.h_gdp_stage.data(), bytes, cudaMemcpyHostToDevice));
        }
        return true;
    };

    // Only GDP+MoE blocks diverge from home (non-MoE GDP blocks update both owner and helper identically).
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::GDP || bw.spec.ffn != FfnKind::MOE) continue;
        const int owner = bw.gpu_slot;
        const int helper = 1 - owner;
        const int src_dev = impl_->gpus[(size_t)helper].dev_id;
        const int dst_dev = impl_->gpus[(size_t)owner].dev_id;
        const auto& src_gs = ds.gdp_states[(size_t)bw.spec.gdp_idx];
        auto& dst_gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
        if (!copy_buf(src_dev, src_gs.q_conv, dst_dev, dst_gs.q_conv, q_b)) return false;
        if (!copy_buf(src_dev, src_gs.k_conv, dst_dev, dst_gs.k_conv, k_b)) return false;
        if (!copy_buf(src_dev, src_gs.v_conv, dst_dev, dst_gs.v_conv, v_b)) return false;
        if (!copy_buf(src_dev, src_gs.ssm,    dst_dev, dst_gs.ssm,    s_b)) return false;
    }

    sl.gdp_on_helper = false;
    if (ds.gdp_owner_slot == slot) ds.gdp_owner_slot = -1;
    return true;
}

bool NcEngine::duo_discard_gdp_on_helper(int slot, std::string& err) {
    if (impl_ && (impl_->df2_loaded || impl_->df2_duo_stub)) impl_->reset_df2_slot(slot, true);
    if (!impl_ || !impl_->duo.eligible || slot < 0 || slot >= (int)impl_->slots.size()) return true;
    auto& sl = impl_->slots[(size_t)slot];
    if (!sl.gdp_on_helper) return true;
    for (int gi = 0; gi < 2; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }
    sl.gdp_on_helper = false;
    if (impl_->duo.gdp_owner_slot == slot) impl_->duo.gdp_owner_slot = -1;
    return true;
}

bool NcEngine::forward_duo_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                bool need_full_logits,
                                std::vector<float>* out_last_logits,
                                int* out_greedy_id,
                                std::string& err,
                                float sample_temp,
                                float sample_min_p,
                                std::vector<std::pair<float, int>>* out_filtered_cands,
                                const DuoTapSpec* tap_spec,
                                DuoMultiReadout* multi_ro) {
    auto& sl = impl_->slots[(size_t)slot];
    auto& ds = impl_->duo;
    auto& g0 = impl_->gpus[0];
    auto& g1 = impl_->gpus[1];
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int V = cfg_.vocab_size;
    const int V0 = ds.V0;
    const int V1 = V - V0;
    const bool pb = cfg_.is_gguf;
    const bool dec_q8 = (T <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);

    if (!impl_->ensure_kv_mapped_slot(sl, sl.cur_pos + T, cfg_, opts_, stats_, err)) return false;

    // Move GDP states to helper GPU when entering duo mode (or switching active duo slot).
    if (!sl.gdp_on_helper) {
        if (ds.gdp_owner_slot >= 0 && ds.gdp_owner_slot != slot) {
            if (!duo_bring_gdp_home(ds.gdp_owner_slot, err)) return false;
        }
        for (int gi = 0; gi < 2; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        const size_t q_b = (size_t)cfg_.gdp_q_dim() * 3u * 2u;
        const size_t k_b = (size_t)cfg_.gdp_k_dim() * 3u * 2u;
        const size_t v_b = (size_t)cfg_.gdp_v_dim() * 3u * 2u;
        const size_t s_b = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim * sizeof(float);
        const size_t max_b = std::max({q_b, k_b, v_b, s_b});
        if (ds.h_gdp_stage.size() < max_b) ds.h_gdp_stage.resize(max_b);

        auto copy_buf = [&](int src_dev, const void* src_p, int dst_dev, void* dst_p, size_t bytes) -> bool {
            if (bytes == 0 || !src_p || !dst_p) return true;
            if (src_dev == dst_dev) {
                NC_CUDA_CHECK(cudaSetDevice(dst_dev));
                NC_CUDA_CHECK(cudaMemcpy(dst_p, src_p, bytes, cudaMemcpyDeviceToDevice));
            } else if (impl_->p2p_pair.size() > 1 && impl_->p2p_pair[1]) {
                NC_CUDA_CHECK(cudaMemcpyPeer(dst_p, dst_dev, src_p, src_dev, bytes));
            } else {
                NC_CUDA_CHECK(cudaSetDevice(src_dev));
                NC_CUDA_CHECK(cudaMemcpy(ds.h_gdp_stage.data(), src_p, bytes, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaSetDevice(dst_dev));
                NC_CUDA_CHECK(cudaMemcpy(dst_p, ds.h_gdp_stage.data(), bytes, cudaMemcpyHostToDevice));
            }
            return true;
        };

        for (const auto& bw : impl_->blocks) {
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const int owner = bw.gpu_slot;
            const int helper = 1 - owner;
            const int src_dev = impl_->gpus[(size_t)owner].dev_id;
            const int dst_dev = impl_->gpus[(size_t)helper].dev_id;
            const auto& src_gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            auto& dst_gs = ds.gdp_states[(size_t)bw.spec.gdp_idx];
            if (!copy_buf(src_dev, src_gs.q_conv, dst_dev, dst_gs.q_conv, q_b)) return false;
            if (!copy_buf(src_dev, src_gs.k_conv, dst_dev, dst_gs.k_conv, k_b)) return false;
            if (!copy_buf(src_dev, src_gs.v_conv, dst_dev, dst_gs.v_conv, v_b)) return false;
            if (!copy_buf(src_dev, src_gs.ssm,    dst_dev, dst_gs.ssm,    s_b)) return false;
        }
        sl.gdp_on_helper = true;
        ds.gdp_owner_slot = slot;
    }

    const bool inject_lost = ds.inject_lost_partner_once;
    ds.inject_lost_partner_once = false;
    const uint64_t timeout_ns = inject_lost ? Impl::DuoState::kInjectTimeoutNs : Impl::DuoState::kDefaultTimeoutNs;
    const uint32_t base_seq = ds.seq;
    const bool want_gpu_filter = !multi_ro && nc_wants_gpu_filter(need_full_logits, out_filtered_cands, out_greedy_id, sample_temp, sample_min_p);
    const bool want_head = (multi_ro != nullptr) || need_full_logits || (out_greedy_id != nullptr);
    const bool want_greedy_only = !multi_ro && (!need_full_logits && out_greedy_id != nullptr && !want_gpu_filter);
    const bool had_prev = (sl.cur_pos > 0);
    const int pos_start = sl.cur_pos;

    impl_->sync_emb_stage();
    if (emb_bf16) {
        std::memcpy(impl_->h_emb_stage[0], emb_bf16, (size_t)T * (size_t)H * sizeof(uint16_t));
    } else {
        impl_->stage_token_embeddings(token_ids, T, H, V, impl_->h_emb_stage[0]);
    }

    bool ok_g[2] = {true, true};
    std::string err_g[2];
    NcStats st_g[2];
    uint32_t end_seq[2] = {base_seq, base_seq};
    uint32_t bad_h[2] = {0u, 0u};
    int32_t greedy_id_h[2] = {0, 0};
    float greedy_val_h[2] = {-FLT_MAX, -FLT_MAX};
    float filt_max_h[2] = {-FLT_MAX, -FLT_MAX};
    int32_t filt_cnt_h[2] = {0, 0};

    auto run_card = [&](int gi) {
        auto& g = impl_->gpus[(size_t)gi];
        cudaError_t ce = cudaSetDevice(g.dev_id);
        if (ce != cudaSuccess) { ok_g[gi] = false; err_g[gi] = cudaGetErrorString(ce); return; }

        uint32_t* my_flag = ds.d_flags_g[gi] + (gi == 0 ? 0 : 64);
        const volatile uint32_t* his_flag = ds.d_flags_g[gi] + (gi == 0 ? 64 : 0);
        uint16_t* h_mine = ds.d_buf_mine[gi];
        const volatile uint16_t* h_his = ds.d_buf_his[gi];
        uint32_t* d_bad = ds.d_bad[gi];
        const bool skip_sig = (inject_lost && gi == 1);
        uint32_t seq = base_seq;

        auto do_swap = [&](const __nv_bfloat16* s0, int ns0,
                           const __nv_bfloat16* s1, int ns1,
                           __nv_bfloat16* r0, int nr0,
                           __nv_bfloat16* r1, int nr1,
                           bool wait_partner) {
            nc_duo_swap_bf16(s0, ns0, s1, ns1, r0, nr0, r1, nr1,
                             h_mine, h_his, ds.slot_elems,
                             my_flag, his_flag, seq, d_bad, timeout_ns,
                             wait_partner, skip_sig, g.stream);
            ++seq;
        };

        auto do_linear_maybe_split = [&](const __nv_bfloat16* x_in, const NcLinearWeight& W,
                                         __nv_bfloat16* dst, const uint8_t* x_q8) {
            if (Impl::nc_duo_should_split_rows(W, T)) {
                const int N0 = W.N / 2;
                const int N1 = W.N - N0;
                const int my_off  = (gi == 0) ? 0 : N0;
                const int my_cnt  = (gi == 0) ? N0 : N1;
                const int his_off = (gi == 0) ? N0 : 0;
                const int his_cnt = (gi == 0) ? N1 : N0;
                const NcLinearWeight W_part = Impl::nc_linear_row_slice(W, my_off, my_cnt);
                nc_linear(g.cublas, x_in, W_part, ds.d_tmp[gi], T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                nc_duo_swap_split_bf16(ds.d_tmp[gi], dst, T, W.N,
                                       my_off, my_cnt, his_off, his_cnt,
                                       h_mine, h_his, ds.slot_elems,
                                       my_flag, his_flag, seq, d_bad, timeout_ns,
                                       skip_sig, g.stream);
                ++seq;
            } else {
                nc_linear(g.cublas, x_in, W, dst, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
        };

        auto run_moe_routed_path = [&](MoeLayerWeights& moe_w, MoeLayerWeights& stats_moe) -> bool {
            const bool use_gpu_route = impl_->can_gpu_route(moe_w, cfg_, T, false);
            uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(moe_w.gate.qtype) || nc_qtype_is_kquant(moe_w.down_proj.qtype)))
                             ? g.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(g.d_streams, moe_w.d_shortcut_read_logit,
                                 moe_w.shortcut_pre_norm, g.d_shortcut,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
            if (use_gpu_route) {
                const int L = cfg_.expert_latent_dim;
                const int E = cfg_.num_experts;
                const int K = cfg_.num_experts_per_tok;
                if ((int)g.pending_route_ids.size() >= GpuCtx::ROUTE_IDS_RING) {
                    cudaStreamSynchronize(g.stream);
                    impl_->drain_pending_route_ids(g, st_g[gi]);
                }
                const bool overlap_down =
#if !defined(STRATA_USE_HIP)
                    (Impl::use_expert_stream(g, T) &&
                     T <= NC_KQUANT_GEMV_MAX_M && sc_q8 != nullptr && nc_qtype_is_kquant(moe_w.down_proj.qtype));
#else
                    false;
#endif
                if (overlap_down) {
                    cudaEventRecord(g.ev_expert_ready, g.stream);
                    cudaStreamWaitEvent(g.expert_stream, g.ev_expert_ready, 0);
                    nc_linear(nullptr, g.d_shortcut, moe_w.down_proj, g.d_latent_in, T,
                              nullptr, g.expert_stream, sc_q8, nullptr, 0);
                    cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.expert_stream);
                    cudaEventRecord(g.ev_expert_done, g.expert_stream);
                    g.expert_stream_pending = true;
                    st_g[gi].expert_stream_layers++;
                }
                nc_linear_f32(g.cublas, g.d_shortcut, moe_w.gate, g.d_router_logits, T,
                              g.d_fp8_deq, g.stream, sc_q8, overlap_down ? nullptr : g.d_act_q8, g.fp8_deq_elems);
                if (T == 1) {
                    nc_moe_router_topk_t1_tasks(g.d_router_logits, moe_w.router_biases, g.d_topk_ids, g.d_topk_wts,
                                                moe_w.d_exp_w1_ptrs, moe_w.d_exp_w2_ptrs,
                                                E, K, cfg_.routed_scale, cfg_.router_bias_in_score_space,
                                                g.d_w1_ptrs, g.d_w2_ptrs, g.d_task_tok, g.d_task_wt, g.stream);
                    if (!overlap_down) {
                        nc_linear(g.cublas, g.d_shortcut, moe_w.down_proj, g.d_latent_in, T,
                                  g.d_fp8_deq, g.stream, sc_q8, g.d_act_q8, g.fp8_deq_elems);
                    }
                } else {
                    const int max_g = (L > 1024) ? 4 : 8;
                    nc_moe_router_topk_and_group(g.d_router_logits, moe_w.router_biases, g.d_topk_ids, g.d_topk_wts,
                                                 moe_w.d_exp_w1_ptrs, moe_w.d_exp_w2_ptrs,
                                                 T, E, K, cfg_.routed_scale, cfg_.router_bias_in_score_space, max_g,
                                                 g.d_groups, g.d_task_tok, g.d_task_wt, nullptr, g.stream);
                    if (!overlap_down) {
                        nc_linear(g.cublas, g.d_shortcut, moe_w.down_proj, g.d_latent_in, T,
                                  g.d_fp8_deq, g.stream, sc_q8, g.d_act_q8, g.fp8_deq_elems);
                    }
                }
                if (g.h_route_ids_ring != nullptr) {
                    const int rslot = g.route_ids_cur;
                    g.route_ids_cur = (rslot + 1) % GpuCtx::ROUTE_IDS_RING;
                    cudaMemcpyAsync(g.h_route_ids_ring + (size_t)rslot * GpuCtx::ROUTE_IDS_MAX_ELEMS,
                                    g.d_topk_ids, (size_t)T * (size_t)K * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, g.stream);
                    g.pending_route_ids.push_back({&stats_moe, rslot, T, K, opts_.promote_thresh});
                }
                st_g[gi].gpu_route_layers++;
                if (overlap_down) {
                    cudaStreamWaitEvent(g.stream, g.ev_expert_done, 0);
                    g.expert_stream_pending = false;
                } else {
                    cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.stream);
                }
                impl_->launch_tq_experts_gpu_route(g, moe_w, cfg_, T, g.d_moe_glat_q8, g.d_moe_inter_q8, g.stream);
                uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(moe_w.up_proj.qtype)) ? g.d_act_q8 : nullptr;
                nc_rmsnorm_f32_to_bf16(g.d_latent_accum, moe_w.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, lat_q8);
                nc_linear(g.cublas, g.d_latent_normed, moe_w.up_proj, g.d_routed_out, T,
                          g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
            } else {
                Impl::MoeDispatchPlan moe_plan;
                impl_->queue_moe_router(g, moe_w, cfg_, g.d_shortcut, T, sc_q8);
                impl_->sync_and_dispatch_moe(g, moe_w, cfg_, T, opts_.shortcut_overlap, opts_.promote_thresh, st_g[gi], moe_plan);
                if (&moe_w != &stats_moe) {
                    const size_t n_e = std::min(moe_w.profile_hits.size(), stats_moe.profile_hits.size());
                    for (size_t e = 0; e < n_e; ++e) {
                        stats_moe.profile_hits[e] += moe_w.profile_hits[e];
                        moe_w.profile_hits[e] = 0;
                    }
                    const size_t n_h = std::min(moe_w.expert_hits.size(), stats_moe.expert_hits.size());
                    for (size_t e = 0; e < n_h; ++e) {
                        stats_moe.expert_hits[e] += moe_w.expert_hits[e];
                        moe_w.expert_hits[e] = 0;
                    }
                }
                if (!impl_->finish_moe_routed(g, moe_w, cfg_, g.d_routed_out, T, st_g[gi], moe_plan, &err_g[gi])) {
                    ok_g[gi] = false;
                    return false;
                }
            }
            return true;
        };

        auto run_moe_partial_to_accum = [&](const MoeLayerWeights& moe_w,
                                            MoeLayerWeights& stats_moe,
                                            const uint8_t* const* w1_ptrs,
                                            const uint8_t* const* w2_ptrs,
                                            bool record_stats) {
            const int L = cfg_.expert_latent_dim;
            const int E = cfg_.num_experts;
            const int K = cfg_.num_experts_per_tok;
            uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(moe_w.gate.qtype) || nc_qtype_is_kquant(moe_w.down_proj.qtype)))
                             ? g.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(g.d_streams, moe_w.d_shortcut_read_logit,
                                 moe_w.shortcut_pre_norm, g.d_shortcut,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
            if (record_stats && (int)g.pending_route_ids.size() >= GpuCtx::ROUTE_IDS_RING) {
                cudaStreamSynchronize(g.stream);
                impl_->drain_pending_route_ids(g, st_g[gi]);
            }
            const bool overlap_down =
#if !defined(STRATA_USE_HIP)
                (Impl::use_expert_stream(g, T) &&
                 T <= NC_KQUANT_GEMV_MAX_M && sc_q8 != nullptr && nc_qtype_is_kquant(moe_w.down_proj.qtype));
#else
                false;
#endif
            if (overlap_down) {
                cudaEventRecord(g.ev_expert_ready, g.stream);
                cudaStreamWaitEvent(g.expert_stream, g.ev_expert_ready, 0);
                nc_linear(nullptr, g.d_shortcut, moe_w.down_proj, g.d_latent_in, T,
                          nullptr, g.expert_stream, sc_q8, nullptr, 0);
                cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.expert_stream);
                cudaEventRecord(g.ev_expert_done, g.expert_stream);
                g.expert_stream_pending = true;
                if (record_stats) st_g[gi].expert_stream_layers++;
            }
            nc_linear_f32(g.cublas, g.d_shortcut, moe_w.gate, g.d_router_logits, T,
                          g.d_fp8_deq, g.stream, sc_q8, overlap_down ? nullptr : g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                nc_moe_router_topk_t1_tasks(g.d_router_logits, moe_w.router_biases, g.d_topk_ids, g.d_topk_wts,
                                            w1_ptrs, w2_ptrs,
                                            E, K, cfg_.routed_scale, cfg_.router_bias_in_score_space,
                                            g.d_w1_ptrs, g.d_w2_ptrs, g.d_task_tok, g.d_task_wt, g.stream);
            } else {
                const int max_g = (L > 1024) ? 4 : 8;
                nc_moe_router_topk_and_group(g.d_router_logits, moe_w.router_biases, g.d_topk_ids, g.d_topk_wts,
                                             w1_ptrs, w2_ptrs,
                                             T, E, K, cfg_.routed_scale, cfg_.router_bias_in_score_space, max_g,
                                             g.d_groups, g.d_task_tok, g.d_task_wt, nullptr, g.stream);
            }
            if (!overlap_down) {
                nc_linear(g.cublas, g.d_shortcut, moe_w.down_proj, g.d_latent_in, T,
                          g.d_fp8_deq, g.stream, sc_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            if (record_stats) {
                if (g.h_route_ids_ring != nullptr) {
                    const int rslot = g.route_ids_cur;
                    g.route_ids_cur = (rslot + 1) % GpuCtx::ROUTE_IDS_RING;
                    cudaMemcpyAsync(g.h_route_ids_ring + (size_t)rslot * GpuCtx::ROUTE_IDS_MAX_ELEMS,
                                    g.d_topk_ids, (size_t)T * (size_t)K * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, g.stream);
                    g.pending_route_ids.push_back({&stats_moe, rslot, T, K, opts_.promote_thresh});
                }
                st_g[gi].gpu_route_layers++;
            }
            if (overlap_down) {
                cudaStreamWaitEvent(g.stream, g.ev_expert_done, 0);
                g.expert_stream_pending = false;
            } else {
                cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.stream);
            }
            impl_->launch_tq_experts_gpu_route(g, moe_w, cfg_, T, g.d_moe_glat_q8, g.d_moe_inter_q8, g.stream);
        };

        const bool capture_taps = (gi == 0 && tap_spec != nullptr && tap_spec->landing != nullptr && tap_spec->n_taps > 0);
        const int tap_stride = capture_taps ? (tap_spec->n_taps * H) : 0;
        auto tap_dst_ptr = [&](int tap_idx) -> float* {
            return tap_spec->landing + ((size_t)tap_spec->row_offset * (size_t)tap_spec->n_taps + (size_t)tap_idx) * (size_t)H;
        };
        auto find_tap_idx = [&](int blk) -> int {
            if (!capture_taps) return -1;
            for (int ti = 0; ti < tap_spec->n_block_taps; ++ti) {
                if (tap_spec->tap_blocks[ti] == blk) return ti;
            }
            return -1;
        };
        auto copy_tap_from_normed = [&](int tap_idx) {
            nc_bf16_to_f32_strided(g.d_normed, tap_dst_ptr(tap_idx), T, H, tap_stride, g.stream);
        };
        auto read_and_copy_tap = [&](const BlockWeights& w_tap, int tap_idx) {
            // Pass nullptr for out_act_q8 so later MoE/FFN code keeps its own q8 scratch intact.
            nc_wide_read_rmsnorm(g.d_streams, w_tap.attn_conn.d_read_logit,
                                 w_tap.attn_norm, g.d_normed,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            nc_bf16_to_f32_strided(g.d_normed, tap_dst_ptr(tap_idx), T, H, tap_stride, g.stream);
        };

        auto run_mixer_and_shared_path = [&](const BlockWeights& w_mix, bool is_dsa, int tap_idx) {
            uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(g.d_streams, w_mix.attn_conn.d_read_logit,
                                 w_mix.attn_norm, g.d_normed,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
            if (tap_idx >= 0) copy_tap_from_normed(tap_idx);
            if (is_dsa) {
                impl_->run_dsa_mixer(g, w_mix.dsa, sl.dsa_caches[(size_t)w_mix.spec.dsa_idx],
                                     cfg_, g.d_normed, g.d_mixer_out, pos_start, T, attn_q8);
            } else {
                impl_->run_gdp_mixer(g, w_mix.gdp, ds.gdp_states[(size_t)w_mix.spec.gdp_idx],
                                     cfg_, g.d_normed, g.d_mixer_out, T, attn_q8);
            }
            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(w_mix.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
            nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                       w_mix.attn_conn.d_write_logit, w_mix.attn_conn.d_ret_logit,
                                       cfg_.wide_max_forget,
                                       w_mix.ffn_conn.d_read_logit, w_mix.ffn_norm, g.d_ffn_in,
                                       T, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
            impl_->queue_moe_shared(g, w_mix.moe, cfg_, g.d_ffn_in, g.d_shared_out, T, ffn_q8);
        };

        // Both cards embed identically into d_streams (no swap at block 0).
        ce = cudaMemcpyAsync(g.d_emb_in, impl_->h_emb_stage[0], (size_t)T * (size_t)H * 2u, cudaMemcpyHostToDevice, g.stream);
        if (ce != cudaSuccess) { ok_g[gi] = false; err_g[gi] = cudaGetErrorString(ce); return; }
        nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, T, H, R, g.stream);

        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            auto& bw = impl_->blocks[b];
            const auto& spec = bw.spec;
            const bool is_owner = (gi == bw.gpu_slot);
            const BlockWeights& w = is_owner ? bw : ds.partner_blocks[b];
            const bool is_mirrored_dsa = (spec.ffn == FfnKind::MOE && spec.mixer == MixerKind::DSA_MQA &&
                                          b < ds.dsa_moe_mirrored.size() && ds.dsa_moe_mirrored[b] != 0);
            const int tap_idx = find_tap_idx((int)b);

            const bool has_hot_copies = (spec.ffn == FfnKind::MOE && spec.mixer == MixerKind::GDP &&
                                         b < ds.hot_copy_blocks.size() && ds.hot_copy_blocks[b] != 0 &&
                                         impl_->can_gpu_route(bw.moe, cfg_, T, false));

            if (has_hot_copies) {
                const int L = cfg_.expert_latent_dim;
                const int K = cfg_.num_experts_per_tok;
                if (is_owner) {
                    if (tap_idx >= 0) read_and_copy_tap(w, tap_idx);
                    run_moe_partial_to_accum(bw.moe, bw.moe, ds.owner_exp_w1_ptrs[b], ds.owner_exp_w2_ptrs[b], true);
                    nc_duo_swap_bf16(nullptr, 0, nullptr, 0,
                                     g.d_mixer_out, T * H, g.d_shared_out, T * H,
                                     h_mine, h_his, ds.slot_elems,
                                     my_flag, his_flag, seq, d_bad, timeout_ns,
                                     true, skip_sig, g.stream,
                                     g.d_latent_accum, T * L,
                                     g.d_topk_ids, T * K);
                    ++seq;
                    uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(bw.moe.up_proj.qtype)) ? g.d_act_q8 : nullptr;
                    nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, lat_q8);
                    nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out, T,
                              g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  w.attn_conn.d_write_logit, w.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  w.ffn_conn.d_write_logit, w.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                } else {
                    // Run copied experts first while g.d_streams is still the pre-block state.
                    run_moe_partial_to_accum(w.moe, bw.moe, w.moe.d_exp_w1_ptrs, w.moe.d_exp_w2_ptrs, false);
                    run_mixer_and_shared_path(w, false, tap_idx);
                    nc_duo_swap_bf16(g.d_mixer_out, T * H, g.d_shared_out, T * H,
                                     nullptr, 0, nullptr, 0,
                                     h_mine, h_his, ds.slot_elems,
                                     my_flag, his_flag, seq, d_bad, timeout_ns,
                                     true, skip_sig, g.stream,
                                     g.d_latent_accum, T * L,
                                     g.d_topk_ids, T * K);
                    ++seq;
                    uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(w.moe.up_proj.qtype)) ? g.d_act_q8 : nullptr;
                    nc_rmsnorm_f32_to_bf16(g.d_latent_accum, w.moe.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, lat_q8);
                    nc_linear(g.cublas, g.d_latent_normed, w.moe.up_proj, g.d_routed_out, T,
                              g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  w.ffn_conn.d_write_logit, w.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                }
            } else if (spec.ffn == FfnKind::MOE && (spec.mixer == MixerKind::GDP || is_mirrored_dsa)) {
                const bool i_run_routed = is_mirrored_dsa ? !is_owner : is_owner;
                if (i_run_routed) {
                    if (tap_idx >= 0) read_and_copy_tap(w, tap_idx);
                    MoeLayerWeights& moe_w = is_mirrored_dsa ? ds.partner_blocks[b].moe : bw.moe;
                    if (!run_moe_routed_path(moe_w, bw.moe)) return;
                    if (is_mirrored_dsa) st_g[gi].duo_mirrored_dsa_blocks++;
                    // ONE 2-way swap: routed card sends routed_out, receives mixer_out + shared_out
                    do_swap(g.d_routed_out, T * H, nullptr, 0,
                            g.d_mixer_out, T * H, g.d_shared_out, T * H, true);
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  w.attn_conn.d_write_logit, w.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  w.ffn_conn.d_write_logit, w.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                } else {
                    run_mixer_and_shared_path(w, is_mirrored_dsa, tap_idx);
                    // ONE 2-way swap: mixer card sends mixer_out + shared_out, receives routed_out
                    do_swap(g.d_mixer_out, T * H, g.d_shared_out, T * H,
                            g.d_routed_out, T * H, nullptr, 0, true);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  w.ffn_conn.d_write_logit, w.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                }
            } else if (spec.ffn == FfnKind::MOE && spec.mixer == MixerKind::DSA_MQA) {
                if (is_owner) {
                    // Card A: router + experts on expert_stream + DSA mixer -> 1-way send mixer_out -> finish experts -> swap2
                    const bool use_gpu_route = impl_->can_gpu_route(bw.moe, cfg_, T, false);
                    uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                     ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         T, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                    if (use_gpu_route) {
                        impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, T, sc_q8, st_g[gi], opts_.promote_thresh);
                    } else {
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, T, sc_q8);
                    }
                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         T, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (tap_idx >= 0) copy_tap_from_normed(tap_idx);
                    impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, pos_start, T, attn_q8);
                    // Swap 1 (one-way send A -> B, zero spin on A; Swap 2 provides the full barrier)
                    do_swap(g.d_mixer_out, T * H, nullptr, 0, nullptr, 0, nullptr, 0, false);
                    if (use_gpu_route) {
                        impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, T);
                    } else {
                        Impl::MoeDispatchPlan moe_plan;
                        impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, T, opts_.shortcut_overlap, opts_.promote_thresh, st_g[gi], moe_plan);
                        if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, T, st_g[gi], moe_plan, &err_g[gi])) {
                            ok_g[gi] = false;
                            return;
                        }
                    }
                    // Swap 2 (2-way): A sends routed_out, receives shared_out
                    do_swap(g.d_routed_out, T * H, nullptr, 0, g.d_shared_out, T * H, nullptr, 0, true);
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                } else {
                    // Card B: capture tap before waiting on swap (hidden behind card A's DSA mixer).
                    if (tap_idx >= 0) read_and_copy_tap(w, tap_idx);
                    // Card B: receive mixer_out -> stream write + shared expert -> swap2 -> stream write
                    do_swap(nullptr, 0, nullptr, 0, g.d_mixer_out, T * H, nullptr, 0, true);
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(w.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                    nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                               w.attn_conn.d_write_logit, w.attn_conn.d_ret_logit,
                                               cfg_.wide_max_forget,
                                               w.ffn_conn.d_read_logit, w.ffn_norm, g.d_ffn_in,
                                               T, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    impl_->queue_moe_shared(g, w.moe, cfg_, g.d_ffn_in, g.d_shared_out, T, ffn_q8);
                    do_swap(g.d_shared_out, T * H, nullptr, 0, g.d_routed_out, T * H, nullptr, 0, true);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  w.ffn_conn.d_write_logit, w.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                }
            } else {
                // Non-MoE block (Dense FFN or Mixer-only)
                if (spec.mixer == MixerKind::GDP) {
                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, w.attn_conn.d_read_logit,
                                         w.attn_norm, g.d_normed,
                                         T, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (tap_idx >= 0) copy_tap_from_normed(tap_idx);
                    GdpState& gs_ref = is_owner ? sl.gdp_states[(size_t)spec.gdp_idx]
                                                : ds.gdp_states[(size_t)spec.gdp_idx];
                    if ((w.gdp.fused_in_mode == 6 || w.gdp.fused_in_mode == 5) &&
                        Impl::nc_duo_should_split_rows(w.gdp.w_fused_in, T)) {
                        do_linear_maybe_split(g.d_normed, w.gdp.w_fused_in, g.d_gdp_fused, attn_q8);
                        impl_->run_gdp_mixer(g, w.gdp, gs_ref, cfg_, g.d_normed, g.d_mixer_out, T, attn_q8, /*fused_in_ready=*/true);
                    } else {
                        impl_->run_gdp_mixer(g, w.gdp, gs_ref, cfg_, g.d_normed, g.d_mixer_out, T, attn_q8);
                    }
                } else {
                    if (is_owner) {
                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                             bw.attn_norm, g.d_normed,
                                             T, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                        if (tap_idx >= 0) copy_tap_from_normed(tap_idx);
                        impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, pos_start, T, attn_q8);
                        do_swap(g.d_mixer_out, T * H, nullptr, 0, nullptr, 0, nullptr, 0, true);
                    } else {
                        if (tap_idx >= 0) read_and_copy_tap(w, tap_idx);
                        do_swap(nullptr, 0, nullptr, 0, g.d_mixer_out, T * H, nullptr, 0, true);
                    }
                }

                if (spec.ffn == FfnKind::DENSE) {
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(w.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                    nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                               w.attn_conn.d_write_logit, w.attn_conn.d_ret_logit,
                                               cfg_.wide_max_forget,
                                               w.ffn_conn.d_read_logit, w.ffn_norm, g.d_ffn_in,
                                               T, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    do_linear_maybe_split(g.d_ffn_in, w.dense.w1, g.d_dense_inter, ffn_q8);
                    uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(w.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                    do_linear_maybe_split(g.d_dense_inter, w.dense.w2, g.d_ffn_out, dinter_q8);
                    nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                  w.ffn_conn.d_write_logit, w.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                } else {
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  w.attn_conn.d_write_logit, w.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T, H, R, g.stream, pb);
                }
            }
        }

        // Final readout & split output head (still inside the worker threads, zero host wait during token)
        const float* ro_logit = (gi == 0) ? ds.d_readout_logit_g0 : g1.d_readout_logit;
        const __nv_bfloat16* fn_w = (gi == 0) ? ds.d_final_norm_w_g0 : g1.d_final_norm_w;
        __nv_bfloat16* d_fh = (gi == 0) ? ds.d_final_h_g0 : g1.d_final_h;
        const NcLinearWeight head_w = (gi == 0) ? ds.output_w_h0 : Impl::nc_linear_row_slice(g1.output_w, V0, V1);
        uint8_t* head_q8 = (T <= NC_KQUANT_GEMV_MAX_M && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(head_w.qtype)) ? g.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(g.d_streams, ro_logit, fn_w, d_fh, T, H, R, cfg_.norm_eps, g.stream, pb, head_q8);
        if (capture_taps) {
            nc_bf16_to_f32_strided(d_fh, tap_dst_ptr(tap_spec->n_taps - 1), T, H, tap_stride, g.stream);
        }

        const __nv_bfloat16* last_h = d_fh + (size_t)(T - 1) * (size_t)H;
        if (gi == 1 && !(!emb_bf16 && token_ids && impl_->mtp.loaded)) {
            cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
        }

        if (want_head) {
            const int V_part = (gi == 0) ? V0 : V1;
            if (multi_ro != nullptr) {
                float* d_log = (gi == 0) ? ds.d_logits_g0 : g1.d_logits;
                nc_linear_f32(g.cublas, d_fh, head_w, d_log, T, g.d_fp8_deq, g.stream,
                              head_q8, g.d_act_q8, g.fp8_deq_elems);
                if (multi_ro->want_filter) {
                    constexpr size_t kCandIdStride = Impl::DuoState::kMaxCand + Impl::DuoState::kArgmaxPad;
                    constexpr int kCandPrefetch = Impl::DuoState::kCandPrefetch;
                    for (int t = 0; t < T; ++t) {
                        float* d_cmax = ((gi == 0) ? ds.d_cand_max_g0 : g1.d_cand_max) + (size_t)t * Impl::DuoState::kArgmaxPad;
                        int32_t* d_ccnt = ((gi == 0) ? ds.d_cand_cnt_g0 : g1.d_cand_cnt) + t;
                        float* d_cval = ((gi == 0) ? ds.d_cand_val_g0 : g1.d_cand_val) + (size_t)t * Impl::DuoState::kMaxCand;
                        int32_t* d_cid = ((gi == 0) ? ds.d_cand_id_g0 : g1.d_cand_id) + (size_t)t * kCandIdStride;
                        nc_filter_logits_f32(d_log + (size_t)t * (size_t)V_part, V_part,
                                             multi_ro->sample_temp, multi_ro->sample_min_p,
                                             d_cmax, d_ccnt, d_cval, d_cid, Impl::DuoState::kMaxCand, g.stream);
                        cudaMemcpyAsync(&multi_ro->filt_max[gi][t], d_cmax, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                        cudaMemcpyAsync(&multi_ro->filt_cnt[gi][t], d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                        cudaMemcpyAsync(ds.h_cand_val[gi] + (size_t)t * Impl::DuoState::kMaxCand,
                                        d_cval, (size_t)kCandPrefetch * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                        cudaMemcpyAsync(ds.h_cand_id[gi] + (size_t)t * Impl::DuoState::kMaxCand,
                                        d_cid, (size_t)kCandPrefetch * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                    }
                } else if (multi_ro->want_greedy) {
                    int32_t* d_aid = (gi == 0) ? ds.d_argmax_id_g0 : g1.d_argmax_id;
                    float* d_aval = (gi == 0) ? ds.d_argmax_val_g0 : g1.d_argmax_val;
                    for (int t = 0; t < T; ++t) {
                        nc_argmax_f32(d_log + (size_t)t * (size_t)V_part, V_part, d_aid, d_aval, g.stream);
                        cudaMemcpyAsync(&multi_ro->greedy_id[gi][t], d_aid, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                        cudaMemcpyAsync(&multi_ro->greedy_val[gi][t], d_aval, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                    }
                }
            } else {
                float* d_log = (gi == 0) ? ds.d_logits_g0 : (g1.d_logits + V0);
                nc_linear_f32(g.cublas, last_h, head_w, d_log, 1, g.d_fp8_deq, g.stream,
                              (T == 1) ? head_q8 : nullptr, g.d_act_q8, g.fp8_deq_elems);
                if (want_gpu_filter) {
                    float* d_cmax = (gi == 0) ? ds.d_cand_max_g0 : g1.d_cand_max;
                    int32_t* d_ccnt = (gi == 0) ? ds.d_cand_cnt_g0 : g1.d_cand_cnt;
                    float* d_cval = (gi == 0) ? ds.d_cand_val_g0 : g1.d_cand_val;
                    int32_t* d_cid = (gi == 0) ? ds.d_cand_id_g0 : g1.d_cand_id;
                    nc_filter_logits_f32(d_log, V_part, sample_temp, sample_min_p,
                                         d_cmax, d_ccnt, d_cval, d_cid, Impl::DuoState::kMaxCand, g.stream);
                    cudaMemcpyAsync(&filt_max_h[gi], d_cmax, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                    cudaMemcpyAsync(&filt_cnt_h[gi], d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                } else if (want_greedy_only) {
                    int32_t* d_aid = (gi == 0) ? ds.d_argmax_id_g0 : g1.d_argmax_id;
                    float* d_aval = (gi == 0) ? ds.d_argmax_val_g0 : g1.d_argmax_val;
                    nc_argmax_f32(d_log, V_part, d_aid, d_aval, g.stream);
                    cudaMemcpyAsync(&greedy_id_h[gi], d_aid, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                    cudaMemcpyAsync(&greedy_val_h[gi], d_aval, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                }
            }
        }

        cudaMemcpyAsync(&bad_h[gi], d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost, g.stream);
        ce = cudaStreamSynchronize(g.stream);
        if (ce != cudaSuccess) { ok_g[gi] = false; err_g[gi] = cudaGetErrorString(ce); return; }
        end_seq[gi] = seq;
    };

    ds.w0.launch([&]() { run_card(0); });
    ds.w1.launch([&]() { run_card(1); });
    ds.w0.wait();
    ds.w1.wait();

    auto cleanup_duo_failure = [&]() {
        for (int gi = 0; gi < 2; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            cudaSetDevice(g.dev_id);
            if (g.stream) cudaStreamSynchronize(g.stream);
            if (g.expert_stream) {
                cudaStreamSynchronize(g.expert_stream);
                g.expert_stream_pending = false;
            }
            g.pending_route_ids.clear();
        }
        ds.reset_flags_and_bad(g0.dev_id, g1.dev_id);
        sl.gdp_on_helper = false;
        if (ds.gdp_owner_slot == slot) ds.gdp_owner_slot = -1;
        ds.last_step_slot = -1;
        sl.prefix_kv.on_trunk_write(pos_start, nullptr, T, sl.checkpoints);
        sl.clamp_saved_trunk(pos_start);
        reset_slot(slot);
        sl.duo_disabled_for_slot = true;
    };

    if (!ok_g[0] || !ok_g[1]) {
        cleanup_duo_failure();
        err = (!ok_g[0] ? err_g[0] : err_g[1]) + " (slot reset; duo disabled for slot)";
        return false;
    }

    if (bad_h[0] != 0u || bad_h[1] != 0u || (inject_lost && end_seq[0] == base_seq)) {
        const uint32_t bad_seq = bad_h[0] ? bad_h[0] : (bad_h[1] ? bad_h[1] : base_seq);
        cleanup_duo_failure();
        err = "duo mode: lost partner at swap " + std::to_string(bad_seq) + " (slot reset; duo disabled for slot)";
        return false;
    }

    ds.seq = end_seq[0];
    ds.last_step_slot = slot;
    stats_.duo_steps += 1;
    stats_.duo_mirrored_dsa_blocks += st_g[0].duo_mirrored_dsa_blocks + st_g[1].duo_mirrored_dsa_blocks;
    stats_.total_expert_lookups += st_g[0].total_expert_lookups + st_g[1].total_expert_lookups;
    stats_.gpu_route_layers += st_g[0].gpu_route_layers + st_g[1].gpu_route_layers;
    stats_.expert_stream_layers += st_g[0].expert_stream_layers + st_g[1].expert_stream_layers;
    stats_.vram_expert_hits += st_g[0].vram_expert_hits + st_g[1].vram_expert_hits;
    stats_.cpu_expert_misses += st_g[0].cpu_expert_misses + st_g[1].cpu_expert_misses;

    sl.prefix_kv.on_trunk_write(sl.cur_pos, token_ids, T, sl.checkpoints);
    sl.clamp_saved_trunk(sl.cur_pos);
    sl.cur_pos += T;
    if (slot == 0) cur_pos_ = sl.cur_pos;
    for (int ci = 0; ci < T; ++ci) {
        const int tk = token_ids ? token_ids[ci] : -1;
        sl.active_tokens.push_back(tk);
        if (slot == 0) active_tokens_.push_back(tk);
    }

    if (!emb_bf16 && token_ids && impl_->mtp.loaded) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        if (had_prev && sl.mtp_pos < opts_.max_ctx) {
            impl_->run_mtp_step_slot(sl, g1, cfg_, token_ids[0], sl.d_saved_last_h,
                                     nullptr, opts_.shortcut_overlap, 0, stats_);
        }
        if (T > 1) {
            int mtp_batch = std::min(T - 1, opts_.max_ctx - sl.mtp_pos);
            if (mtp_batch > 0) {
                impl_->run_mtp_batch_slot(sl, g1, cfg_, token_ids + 1, g1.d_final_h,
                                          mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
            }
        }
        const __nv_bfloat16* last_h = g1.d_final_h + (size_t)(T - 1) * (size_t)H;
        NC_CUDA_CHECK(cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2u,
                                      cudaMemcpyDeviceToDevice, g1.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
    }

    auto copy_full_logits_to_vec = [&](std::vector<float>& dst) -> bool {
        dst.resize((size_t)V);
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(dst.data(), ds.d_logits_g0, (size_t)V0 * sizeof(float), cudaMemcpyDeviceToHost, g0.stream));
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(dst.data() + V0, g1.d_logits + V0, (size_t)V1 * sizeof(float), cudaMemcpyDeviceToHost, g1.stream));
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        return true;
    };

    if (multi_ro != nullptr) {
        impl_->drain_all_pending_route_ids(stats_);
        return true;
    }

    if (want_gpu_filter) {
        constexpr int kMaxCand = Impl::DuoState::kMaxCand;
        std::vector<float> val0, val1;
        std::vector<int32_t> id0, id1;
        const bool copy0 = (filt_cnt_h[0] > 0 && filt_cnt_h[0] <= kMaxCand);
        const bool copy1 = (filt_cnt_h[1] > 0 && filt_cnt_h[1] <= kMaxCand);
        if (copy0) {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_val[0], ds.d_cand_val_g0, (size_t)filt_cnt_h[0] * sizeof(float), cudaMemcpyDeviceToHost, g0.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_id[0], ds.d_cand_id_g0, (size_t)filt_cnt_h[0] * sizeof(int32_t), cudaMemcpyDeviceToHost, g0.stream));
        }
        if (copy1) {
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_val[1], g1.d_cand_val, (size_t)filt_cnt_h[1] * sizeof(float), cudaMemcpyDeviceToHost, g1.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_id[1], g1.d_cand_id, (size_t)filt_cnt_h[1] * sizeof(int32_t), cudaMemcpyDeviceToHost, g1.stream));
        }
        if (copy0) {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            val0.assign(ds.h_cand_val[0], ds.h_cand_val[0] + filt_cnt_h[0]);
            id0.assign(ds.h_cand_id[0], ds.h_cand_id[0] + filt_cnt_h[0]);
        }
        if (copy1) {
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
            val1.assign(ds.h_cand_val[1], ds.h_cand_val[1] + filt_cnt_h[1]);
            id1.assign(ds.h_cand_id[1], ds.h_cand_id[1] + filt_cnt_h[1]);
        }
        auto redo_half = [&](int half_idx, float global_max, int& out_cnt,
                             std::vector<float>& out_vals, std::vector<int32_t>& out_ids,
                             std::string& rerr) -> bool {
            auto& gh = (half_idx == 0) ? g0 : g1;
            const float* d_log = (half_idx == 0) ? ds.d_logits_g0 : (g1.d_logits + V0);
            const int V_part = (half_idx == 0) ? V0 : V1;
            int32_t* d_ccnt = (half_idx == 0) ? ds.d_cand_cnt_g0 : g1.d_cand_cnt;
            float* d_cval = (half_idx == 0) ? ds.d_cand_val_g0 : g1.d_cand_val;
            int32_t* d_cid = (half_idx == 0) ? ds.d_cand_id_g0 : g1.d_cand_id;
            cudaError_t ce = cudaSetDevice(gh.dev_id);
            if (ce != cudaSuccess) { rerr = cudaGetErrorString(ce); return false; }
            nc_filter_logits_given_max_f32(d_log, V_part, sample_temp, sample_min_p, global_max,
                                           d_ccnt, d_cval, d_cid, kMaxCand, gh.stream);
            int32_t cnt = 0;
            ce = cudaMemcpyAsync(&cnt, d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gh.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gh.stream);
            if (ce != cudaSuccess) { rerr = cudaGetErrorString(ce); return false; }
            out_cnt = cnt;
            out_vals.clear();
            out_ids.clear();
            if (cnt > 0 && cnt <= kMaxCand) {
                ce = cudaMemcpyAsync(ds.h_cand_val[half_idx], d_cval, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gh.stream);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(ds.h_cand_id[half_idx], d_cid, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gh.stream);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(gh.stream);
                if (ce != cudaSuccess) { rerr = cudaGetErrorString(ce); return false; }
                out_vals.assign(ds.h_cand_val[half_idx], ds.h_cand_val[half_idx] + cnt);
                out_ids.assign(ds.h_cand_id[half_idx], ds.h_cand_id[half_idx] + cnt);
            }
            return true;
        };
        bool used_filter = false;
        if (!nc_duo_merge_filter_halves(V0, sample_temp, sample_min_p, kMaxCand,
                                        filt_max_h[0], filt_cnt_h[0], val0, id0,
                                        filt_max_h[1], filt_cnt_h[1], val1, id1,
                                        redo_half, *out_filtered_cands, used_filter, err)) {
            return false;
        }
        if (used_filter) {
            g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            out_filtered_cands->clear();
            if (out_last_logits) {
                if (!copy_full_logits_to_vec(*out_last_logits)) return false;
            }
        }
    } else if (need_full_logits && out_last_logits) {
        if (!copy_full_logits_to_vec(*out_last_logits)) return false;
        if (out_greedy_id) {
            int best = 0;
            float bv = (*out_last_logits)[0];
            for (int i = 1; i < V; ++i) {
                if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
            }
            *out_greedy_id = best;
        }
    } else if (need_full_logits && !out_last_logits) {
        // Caller (e.g. forward_and_sample_slot) expects full logits in g1.d_logits[0..V).
        if (g0.dev_id == g1.dev_id) {
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(g1.d_logits, ds.d_logits_g0, (size_t)V0 * sizeof(float), cudaMemcpyDeviceToDevice, g1.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        } else if (impl_->p2p_pair.size() > 1 && impl_->p2p_pair[1]) {
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaMemcpyPeerAsync(g1.d_logits, g1.dev_id, ds.d_logits_g0, g0.dev_id,
                                              (size_t)V0 * sizeof(float), g1.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        } else {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_logits_half, ds.d_logits_g0, (size_t)V0 * sizeof(float), cudaMemcpyDeviceToHost, g0.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(g1.d_logits, ds.h_logits_half, (size_t)V0 * sizeof(float), cudaMemcpyHostToDevice, g1.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        }
    } else if (want_greedy_only) {
        *out_greedy_id = nc_duo_merge_greedy(V0, greedy_id_h[0], greedy_val_h[0], greedy_id_h[1], greedy_val_h[1]);
    }

    impl_->drain_all_pending_route_ids(stats_);
    return true;
}

// The conditions under which forward_input_impl takes the two-card step.
bool NcEngine::duo_step_ready(int slot) {
    auto& ps = impl_->pipe;
    if (ps.eligible) {
        retire_all_pipe_pending();  // pipe.d_logits[0] aliases g1.d_logits
        if (ps.s0_launched || ps.s1_launched) return false;
        for (uint8_t hs : ps.slot_half_stepped) if (hs != 0) return false;
    }
    return impl_->duo.eligible && !impl_->slots[(size_t)slot].duo_disabled_for_slot && impl_->duo.last_step_slot == slot &&
           (opts_.dump_taps_dir.empty() || impl_->taps_dumped);
}

bool NcEngine::step_dflash2(NcMtpBatchSlot& item, std::string& err) {
#if defined(STRATA_USE_HIP)
    (void)item;
    err = "DFlash2 is not supported on HIP builds";
    return false;
#else
    if (impl_->gpus.size() == 1) return step_dflash2_single(item, err);
    item.out_tokens.clear();
    if (item.filter) item.filter->replaced = false;
    item.drafted = 0;
    item.accepted = 0;

    const int slot = item.slot;
    auto& sl = impl_->slots[(size_t)slot];
    auto& ds = impl_->duo;
    auto& g0 = impl_->gpus[0];
    auto& g1 = impl_->gpus[1];
    const int H = cfg_.dim;
    const int V = cfg_.vocab_size;
    const int V0 = ds.V0;
    const int V1 = V - V0;
    const int pos_start = sl.cur_pos;
    const bool is_greedy = (!item.sp || item.sp->temp <= 0.0f || !item.rng);

    if (!duo_step_ready(slot)) {
        impl_->drain_df2_pending();
        // First token after a prompt or after steps with other chats: one plain step, which also prepares the next two-card step.
        int tid = 0;
        std::vector<float> logits;
        std::vector<std::pair<float, int>> cands;
        std::vector<NcBatchItem> one(1);
        one[0].slot = slot;
        one[0].token_ids = &item.last_token;
        one[0].count = 1;
        one[0].need_full_logits = !is_greedy;
        if (is_greedy) {
            one[0].out_greedy_id = &tid;
        } else {
            one[0].out_last_logits = &logits;
            one[0].sample_temp = item.sp->temp;
            one[0].sample_min_p = item.sp->min_p;
            one[0].out_filtered_cands = &cands;
        }
        if (!forward_batch(one, err)) return false;
        if (!is_greedy) {
            tid = !cands.empty() ? nc_sample_filtered_cands(cands, *item.sp, *item.rng)
                                 : nc_sample_logits(logits.data(), V, *item.sp, *item.rng);
        }
        if (item.filter) tid = (*item.filter)(tid);
        item.out_tokens.push_back(tid);
        return true;
    }
    if (pos_start >= opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(pos_start) + " + T=1 > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }
    if (!impl_->ensure_kv_host_pinned_slot(slot, std::min(opts_.max_ctx, pos_start + Impl::DuoState::kMaxT), err)) return false;

    impl_->ensure_df2_slot_vecs();
    const bool use_stub = !impl_->df2_loaded && (bool)impl_->df2_duo_stub;
    const int df2_num_slots = use_stub ? 1 : impl_->df2->num_slots();
    const int df2_slot = (slot < df2_num_slots) ? slot : 0;
    const int max_d_cap = use_stub ? impl_->df2_duo_max_drafts : NcDflash2::kDrafts;

    int max_drafts = nc_max_verify_drafts(std::min(max_d_cap, opts_.max_ctx - pos_start - 1), opts_.max_chunk);
    if (item.filter) {
        max_drafts = std::min(max_drafts, std::max(0, item.filter->left - 1));
    }

    int32_t raw_drafts[NcDflash2::kDrafts] = {};
    float raw_probs[NcDflash2::kDrafts] = {};
    bool called_drafter = false;
    int n_drafts = 0;
    double draft_ms = 0.0;

    if (impl_->df2_pend.active) {
        const bool match = (impl_->df2_pend.slot == slot &&
                            impl_->df2_pend.df2_slot == df2_slot &&
                            impl_->df2_pend.pos == pos_start &&
                            impl_->df2_pend.anchor == item.last_token &&
                            impl_->df2_pend.is_stub == use_stub &&
                            max_drafts > 0 &&
                            impl_->df2_pace.should_draft());
        if (match) {
            const auto t_d0 = std::chrono::steady_clock::now();
            impl_->df2_pend.active = false;
            impl_->df2_pend.slot = -1;
            impl_->df2_pend.pos = -1;
            if (use_stub) {
                std::memcpy(raw_drafts, impl_->df2_pend.stub_drafts, sizeof(raw_drafts));
                std::memcpy(raw_probs, impl_->df2_pend.stub_probs, sizeof(raw_probs));
            } else {
                if (!impl_->df2->draft_finish(raw_drafts, raw_probs, err, df2_slot)) {
                    impl_->reset_df2_slot(slot, false);
                    return false;
                }
            }
            draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
            called_drafter = true;
            n_drafts = use_stub ? max_drafts : impl_->df2_pace.choose_n(raw_probs, max_drafts);  // tests: not by timing
        } else {
            // Drain and discard before any reset or tap write to landing.
            // The drafter only ingested committed rows and keeps block keys outside its KV ring,
            // so its KV stays valid after discard (df2_n_pend == 0 and df2_next_pos is exact).
            impl_->drain_df2_pending();
        }
    }

    if (df2_num_slots == 1 && impl_->df2_shared_slot != slot) {
        if (impl_->df2_shared_slot >= 0) impl_->reset_df2_slot(impl_->df2_shared_slot, false);
        impl_->df2_next_pos[(size_t)slot] = -1;
    }
    if (impl_->df2_next_pos[(size_t)slot] != pos_start) {
        impl_->reset_df2_slot(slot, true);
        impl_->df2_next_pos[(size_t)slot] = pos_start;
    }
    if (df2_num_slots == 1) impl_->df2_shared_slot = slot;

    int row_offset = impl_->df2_n_pend[(size_t)slot];
    if (!called_drafter && max_drafts > 0 && impl_->df2_n_pend[(size_t)slot] >= 1 && impl_->df2_pace.should_draft()) {
        const int64_t pos0 = (int64_t)(pos_start - impl_->df2_n_pend[(size_t)slot]);
        const auto t_d0 = std::chrono::steady_clock::now();
        if (use_stub) {
            impl_->df2_duo_stub(slot, pos0, impl_->df2_n_pend[(size_t)slot], item.last_token,
                                max_d_cap, raw_drafts, raw_probs);
        } else {
            if (!impl_->df2->draft(impl_->df2_n_pend[(size_t)slot], pos0, item.last_token, raw_drafts, raw_probs, err, df2_slot)) {
                impl_->reset_df2_slot(slot, false);
                return false;
            }
        }
        draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        called_drafter = true;
        row_offset = 0;
        impl_->df2_n_pend[(size_t)slot] = 0;
        n_drafts = use_stub ? max_drafts : impl_->df2_pace.choose_n(raw_probs, max_drafts);
    }

    const int T = 1 + n_drafts;
    if (row_offset + T > NcDflash2::kRows) {
        if (!use_stub) {
            const int64_t pos0 = (int64_t)(pos_start - impl_->df2_n_pend[(size_t)slot]);
            if (!impl_->df2->context(impl_->df2_n_pend[(size_t)slot], pos0, err, df2_slot)) {
                impl_->reset_df2_slot(slot, false);
                return false;
            }
        }
        row_offset = 0;
        impl_->df2_n_pend[(size_t)slot] = 0;
    }

    int tok_in[Impl::DuoState::kMaxT];
    tok_in[0] = item.last_token;
    for (int i = 0; i < n_drafts; ++i) tok_in[1 + i] = raw_drafts[i];

    DuoTapSpec tap_spec;
    if (!use_stub) {
        tap_spec.landing = impl_->df2->landing(df2_slot);
        tap_spec.tap_blocks = impl_->df2_tap_blocks.data();
        tap_spec.n_block_taps = (int)impl_->df2_tap_blocks.size();
        tap_spec.n_taps = impl_->df2_n_taps;
        tap_spec.row_offset = row_offset;
    }

    DuoMultiReadout multi_ro;
    multi_ro.want_greedy = is_greedy;
    multi_ro.want_filter = (!is_greedy && nc_gpu_filter_enabled() &&
                            item.sp->min_p > 0.0f && item.sp->min_p < 1.0f);
    if (multi_ro.want_filter) {
        multi_ro.sample_temp = item.sp->temp;
        multi_ro.sample_min_p = item.sp->min_p;
    }

    const bool first_duo_step = !sl.gdp_on_helper;  // copies the recurrent states to the other card first: not a time to learn from
    const auto t_s0 = std::chrono::steady_clock::now();
    impl_->record_gdp_hist = (n_drafts > 0);
    if (impl_->df2_own_hist.size() < sl.gdp_states.size()) impl_->df2_own_hist.resize(sl.gdp_states.size());
    auto lend_owner_hist = [&](bool on) {
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.mixer != MixerKind::GDP || bw.spec.ffn == FfnKind::MOE) continue;
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            if (on) impl_->df2_own_hist[(size_t)bw.spec.gdp_idx] = gs;
            const GdpState& oh = on ? ds.owner_hist[(size_t)bw.spec.gdp_idx] : impl_->df2_own_hist[(size_t)bw.spec.gdp_idx];
            gs.q_conv_hist = oh.q_conv_hist;
            gs.k_conv_hist = oh.k_conv_hist;
            gs.v_conv_hist = oh.v_conv_hist;
            gs.ssm_hist    = oh.ssm_hist;
        }
    };
    if (n_drafts > 0) lend_owner_hist(true);
    const bool ok = forward_duo_impl(slot, tok_in, nullptr, T,
                                     false, nullptr, nullptr, err,
                                     0.0f, 0.0f, nullptr,
                                     use_stub ? nullptr : &tap_spec, &multi_ro);
    impl_->record_gdp_hist = false;
    if (n_drafts > 0) lend_owner_hist(false);
    if (!ok) {
        impl_->reset_df2_slot(slot, true);
        return false;
    }

    auto copy_full_row = [&](int r) -> bool {
        if ((int)impl_->h_spec_logits.size() < V) impl_->h_spec_logits.resize((size_t)V);
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_spec_logits.data(),
                                      ds.d_logits_g0 + (size_t)r * (size_t)V0,
                                      (size_t)V0 * sizeof(float), cudaMemcpyDeviceToHost, g0.stream));
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_spec_logits.data() + V0,
                                      g1.d_logits + (size_t)r * (size_t)V1,
                                      (size_t)V1 * sizeof(float), cudaMemcpyDeviceToHost, g1.stream));
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        return true;
    };

    constexpr int kMaxCand = Impl::DuoState::kMaxCand;
    constexpr int kCandPrefetch = Impl::DuoState::kCandPrefetch;
    constexpr size_t kCandIdStride = Impl::DuoState::kMaxCand + Impl::DuoState::kArgmaxPad;

    if (multi_ro.want_filter) {
        // First kCandPrefetch candidates per row were copied in forward_duo_impl; fetch only tails.
        bool any_copy0 = false, any_copy1 = false;
        for (int i = 0; i <= n_drafts; ++i) {
            const int c0 = multi_ro.filt_cnt[0][i];
            if (c0 > kCandPrefetch && c0 <= kMaxCand) {
                const size_t tail = (size_t)(c0 - kCandPrefetch);
                if (!any_copy0) { NC_CUDA_CHECK(cudaSetDevice(g0.dev_id)); any_copy0 = true; }
                NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_val[0] + (size_t)i * kMaxCand + kCandPrefetch,
                                              ds.d_cand_val_g0 + (size_t)i * kMaxCand + kCandPrefetch,
                                              tail * sizeof(float), cudaMemcpyDeviceToHost, g0.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_id[0] + (size_t)i * kMaxCand + kCandPrefetch,
                                              ds.d_cand_id_g0 + (size_t)i * kCandIdStride + kCandPrefetch,
                                              tail * sizeof(int32_t), cudaMemcpyDeviceToHost, g0.stream));
            }
        }
        for (int i = 0; i <= n_drafts; ++i) {
            const int c1 = multi_ro.filt_cnt[1][i];
            if (c1 > kCandPrefetch && c1 <= kMaxCand) {
                const size_t tail = (size_t)(c1 - kCandPrefetch);
                if (!any_copy1) { NC_CUDA_CHECK(cudaSetDevice(g1.dev_id)); any_copy1 = true; }
                NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_val[1] + (size_t)i * kMaxCand + kCandPrefetch,
                                              g1.d_cand_val + (size_t)i * kMaxCand + kCandPrefetch,
                                              tail * sizeof(float), cudaMemcpyDeviceToHost, g1.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(ds.h_cand_id[1] + (size_t)i * kMaxCand + kCandPrefetch,
                                              g1.d_cand_id + (size_t)i * kCandIdStride + kCandPrefetch,
                                              tail * sizeof(int32_t), cudaMemcpyDeviceToHost, g1.stream));
            }
        }
        if (any_copy0) {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
        }
        if (any_copy1) {
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        }
    }

    int accepted = n_drafts;
    for (int i = 0; i <= n_drafts; ++i) {
        int tid = 0;
        if (multi_ro.want_greedy) {
            tid = nc_duo_merge_greedy(V0,
                                      multi_ro.greedy_id[0][i], multi_ro.greedy_val[0][i],
                                      multi_ro.greedy_id[1][i], multi_ro.greedy_val[1][i]);
        } else if (multi_ro.want_filter) {
            const int c0 = multi_ro.filt_cnt[0][i];
            const int c1 = multi_ro.filt_cnt[1][i];
            const bool copy0 = (c0 > 0 && c0 <= kMaxCand);
            const bool copy1 = (c1 > 0 && c1 <= kMaxCand);
            impl_->df2_val0.clear(); impl_->df2_id0.clear();
            impl_->df2_val1.clear(); impl_->df2_id1.clear();
            if (copy0) {
                const float* hv0 = ds.h_cand_val[0] + (size_t)i * kMaxCand;
                const int32_t* hi0 = ds.h_cand_id[0] + (size_t)i * kMaxCand;
                impl_->df2_val0.assign(hv0, hv0 + c0);
                impl_->df2_id0.assign(hi0, hi0 + c0);
            }
            if (copy1) {
                const float* hv1 = ds.h_cand_val[1] + (size_t)i * kMaxCand;
                const int32_t* hi1 = ds.h_cand_id[1] + (size_t)i * kMaxCand;
                impl_->df2_val1.assign(hv1, hv1 + c1);
                impl_->df2_id1.assign(hi1, hi1 + c1);
            }
            auto redo_half = [&](int half_idx, float global_max, int& out_cnt,
                                 std::vector<float>& out_vals, std::vector<int32_t>& out_ids,
                                 std::string& rerr) -> bool {
                auto& gh = (half_idx == 0) ? g0 : g1;
                const int V_part = (half_idx == 0) ? V0 : V1;
                const float* d_log = ((half_idx == 0) ? ds.d_logits_g0 : g1.d_logits) + (size_t)i * (size_t)V_part;
                int32_t* d_ccnt = ((half_idx == 0) ? ds.d_cand_cnt_g0 : g1.d_cand_cnt) + i;
                float* d_cval = ((half_idx == 0) ? ds.d_cand_val_g0 : g1.d_cand_val) + (size_t)i * kMaxCand;
                int32_t* d_cid = ((half_idx == 0) ? ds.d_cand_id_g0 : g1.d_cand_id) + (size_t)i * kCandIdStride;
                float* h_cval = ds.h_cand_val[half_idx] + (size_t)i * kMaxCand;
                int32_t* h_cid = ds.h_cand_id[half_idx] + (size_t)i * kMaxCand;
                cudaError_t ce = cudaSetDevice(gh.dev_id);
                if (ce != cudaSuccess) { rerr = cudaGetErrorString(ce); return false; }
                nc_filter_logits_given_max_f32(d_log, V_part, multi_ro.sample_temp, multi_ro.sample_min_p, global_max,
                                               d_ccnt, d_cval, d_cid, kMaxCand, gh.stream);
                int32_t cnt = 0;
                ce = cudaMemcpyAsync(&cnt, d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gh.stream);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(gh.stream);
                if (ce != cudaSuccess) { rerr = cudaGetErrorString(ce); return false; }
                out_cnt = cnt;
                out_vals.clear();
                out_ids.clear();
                if (cnt > 0 && cnt <= kMaxCand) {
                    ce = cudaMemcpyAsync(h_cval, d_cval, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gh.stream);
                    if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_cid, d_cid, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gh.stream);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(gh.stream);
                    if (ce != cudaSuccess) { rerr = cudaGetErrorString(ce); return false; }
                    out_vals.assign(h_cval, h_cval + cnt);
                    out_ids.assign(h_cid, h_cid + cnt);
                }
                return true;
            };
            bool used_filter = false;
            impl_->df2_merged_cands.clear();
            if (!nc_duo_merge_filter_halves(V0, multi_ro.sample_temp, multi_ro.sample_min_p, kMaxCand,
                                            multi_ro.filt_max[0][i], c0, impl_->df2_val0, impl_->df2_id0,
                                            multi_ro.filt_max[1][i], c1, impl_->df2_val1, impl_->df2_id1,
                                            redo_half, impl_->df2_merged_cands, used_filter, err)) {
                return false;
            }
            if (used_filter) {
                g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
                tid = nc_sample_filtered_cands(impl_->df2_merged_cands, *item.sp, *item.rng);
            } else {
                if (!copy_full_row(i)) return false;
                tid = nc_sample_logits(impl_->h_spec_logits.data(), V, *item.sp, *item.rng);
            }
        } else {
            if (!copy_full_row(i)) return false;
            tid = nc_sample_logits(impl_->h_spec_logits.data(), V, *item.sp, *item.rng);
        }

        if (item.filter) tid = (*item.filter)(tid);
        item.out_tokens.push_back(tid);
        if (i == n_drafts || tid != raw_drafts[i] || (item.filter && item.filter->left <= 0)) {
            accepted = i;
            break;
        }
    }

    const int new_pos = pos_start + accepted + 1;
    const int n_commit = row_offset + accepted + 1;
    const int64_t commit_pos0 = (int64_t)(new_pos - n_commit);
    const int next_anchor = item.out_tokens.back();
    const bool filter_done = (item.filter && item.filter->left <= 0);
    int next_max_drafts = nc_max_verify_drafts(std::min(max_d_cap, opts_.max_ctx - new_pos - 1), opts_.max_chunk);
    if (item.filter) {
        next_max_drafts = std::min(next_max_drafts, std::max(0, item.filter->left - 1));
    }

    // Launch next round's drafter BEFORE queuing rollback so it overlaps rollback on both cards.
    // NcEngine has no EOS/stop token id (caller checks stop tokens outside), so suppress when
    // filter->left <= 0, context is full, next_max_drafts <= 0, or pacer is paused; any unused
    // launch on caller-side EOS is harmlessly drained on the next reset/switch/forward/unload.
    bool launch_ok = true;  // on a failed launch the rejected rows are still stepped back below
    if (!filter_done && new_pos < opts_.max_ctx && next_max_drafts > 0 && impl_->df2_pace.should_draft()) {
        if (use_stub) {
            std::memset(impl_->df2_pend.stub_drafts, 0, sizeof(impl_->df2_pend.stub_drafts));
            std::memset(impl_->df2_pend.stub_probs, 0, sizeof(impl_->df2_pend.stub_probs));
            impl_->df2_duo_stub(slot, commit_pos0, n_commit, next_anchor, max_d_cap,
                                impl_->df2_pend.stub_drafts, impl_->df2_pend.stub_probs);
        } else {
            launch_ok = impl_->df2->draft_launch(n_commit, commit_pos0, next_anchor, err, df2_slot);
        }
        impl_->df2_pend.active = launch_ok;
        impl_->df2_pend.slot = slot;
        impl_->df2_pend.df2_slot = df2_slot;
        impl_->df2_pend.pos = new_pos;
        impl_->df2_pend.anchor = next_anchor;
        impl_->df2_pend.is_stub = use_stub;
        impl_->df2_next_pos[(size_t)slot] = new_pos;
        impl_->df2_n_pend[(size_t)slot] = 0;
    } else {
        impl_->df2_next_pos[(size_t)slot] = new_pos;
        impl_->df2_n_pend[(size_t)slot] = n_commit;
    }

    if (accepted < n_drafts) {
        sl.cur_pos = new_pos;
        sl.active_tokens.resize((size_t)new_pos);
        if (slot == 0) {
            cur_pos_ = new_pos;
            active_tokens_.resize((size_t)new_pos);
        }
        if ((int)sl.prefix_kv.kv_tokens.size() > new_pos) {
            sl.prefix_kv.kv_tokens.resize((size_t)new_pos);
        }
        sl.clamp_saved_trunk(new_pos);

        // Roll back DuoState GDP states, non-MoE owner GDP states, kvarn rewinds, and d_saved_last_h
        // grouped per card while the launched drafter runs on card 0's drafter stream.
        for (int gi = 0; gi < 2; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (ds.d_rb_desc[gi] && ds.n_rb_desc[gi] > 0) {
                nc_rollback_copy(ds.d_rb_desc[gi], ds.n_rb_desc[gi], accepted, ds.rb_max_bytes[gi], g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }
            if (sl.d_duo_owner_rb_desc[gi] && sl.n_duo_owner_rb_desc[gi] > 0) {
                nc_rollback_copy(sl.d_duo_owner_rb_desc[gi], sl.n_duo_owner_rb_desc[gi], accepted,
                                 sl.duo_owner_rb_max_bytes[gi], g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::DSA_MQA || bw.gpu_slot != gi) continue;
                auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
                if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, new_pos, g.stream);
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, new_pos, g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }
            if (gi == 1) {
                NC_CUDA_CHECK(cudaMemcpyAsync(sl.d_saved_last_h, g1.d_final_h + (size_t)accepted * (size_t)H,
                                              (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream));
            }
        }
    }
    if (!launch_ok) {
        impl_->reset_df2_slot(slot, false);
        return false;
    }

    item.drafted = n_drafts;
    item.accepted = accepted;
    stats_.mtp_drafted += (uint64_t)n_drafts;
    stats_.mtp_accepted += (uint64_t)accepted;
    stats_.mtp_steps += 1;

    // The whole round without the drafter: a missed draft also pays for stepping back.
    const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();
    impl_->df2_pace.observe(called_drafter, n_drafts, accepted, accepted + 1,
                            called_drafter ? raw_probs : nullptr, draft_ms, first_duo_step ? 0.0 : step_ms,
                            item.filter && item.filter->replaced);
    return true;
#endif
}

bool NcEngine::step_dflash2_single(NcMtpBatchSlot& item, std::string& err) {
#if defined(STRATA_USE_HIP)
    (void)item;
    err = "DFlash2 is not supported on HIP builds";
    return false;
#else
    item.out_tokens.clear();
    if (item.filter) item.filter->replaced = false;
    item.drafted = 0;
    item.accepted = 0;

    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    const int slot = item.slot;
    if (slot < 0 || slot >= (int)impl_->df2_slot_pace.size() || impl_->gpus.size() != 1) {
        err = "step_dflash2_single: requires 1 GPU and a slot with a drafter";
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];
    auto& pace = impl_->df2_slot_pace[(size_t)slot];
    auto& g0 = impl_->gpus[0];
    const int H = cfg_.dim;
    const int V = cfg_.vocab_size;
    const int pos_start = sl.cur_pos;
    const bool is_greedy = (!item.sp || item.sp->temp <= 0.0f || !item.rng);

    if (pos_start >= opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(pos_start) + " + T=1 > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }
    if (!impl_->ensure_kv_host_pinned_slot(slot, std::min(opts_.max_ctx, pos_start + Impl::DuoState::kMaxT), err)) return false;

    impl_->ensure_df2_slot_vecs();
    const bool use_stub = !impl_->df2_loaded && (bool)impl_->df2_duo_stub;
    const int df2_slot = slot;
    const int hard_max_d = std::min({NcDflash2::kDrafts, impl_->gdp_hist_rows() - 1,
                                     NC_KQUANT_GEMV_MAX_M - 1, g0.logits_cap - 1});
    const int max_d_cap = use_stub ? std::min(impl_->df2_duo_max_drafts, hard_max_d) : hard_max_d;

    int max_drafts = nc_max_verify_drafts(std::min(max_d_cap, opts_.max_ctx - pos_start - 1), opts_.max_chunk);
    if (item.filter) {
        max_drafts = std::min(max_drafts, std::max(0, item.filter->left - 1));
    }

    int32_t raw_drafts[NcDflash2::kDrafts] = {};
    float raw_probs[NcDflash2::kDrafts] = {};
    bool called_drafter = false;
    int n_drafts = 0;
    double draft_ms = 0.0;

    impl_->take_df2_turn(slot);
    if (impl_->df2_pend.active) {
        const bool match = (impl_->df2_pend.slot == slot &&
                            impl_->df2_pend.df2_slot == df2_slot &&
                            impl_->df2_pend.pos == pos_start &&
                            impl_->df2_pend.anchor == item.last_token &&
                            impl_->df2_pend.is_stub == use_stub &&
                            max_drafts > 0 &&
                            pace.should_draft());
        if (match) {
            const auto t_d0 = std::chrono::steady_clock::now();
            impl_->df2_pend.active = false;
            impl_->df2_pend.slot = -1;
            impl_->df2_pend.pos = -1;
            if (use_stub) {
                std::memcpy(raw_drafts, impl_->df2_pend.stub_drafts, sizeof(raw_drafts));
                std::memcpy(raw_probs, impl_->df2_pend.stub_probs, sizeof(raw_probs));
            } else {
                if (!impl_->df2->draft_finish(raw_drafts, raw_probs, err, df2_slot)) {
                    impl_->reset_df2_slot(slot, false);
                    return false;
                }
            }
            draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
            called_drafter = true;
            n_drafts = use_stub ? max_drafts : pace.choose_n(raw_probs, max_drafts);
        } else {
            impl_->drain_df2_pending(slot);
        }
    }

    if (impl_->df2_next_pos[(size_t)slot] != pos_start) {
        impl_->reset_df2_slot(slot, true);
        impl_->df2_next_pos[(size_t)slot] = pos_start;
    }
    impl_->df2_shared_slot = slot;

    int row_offset = impl_->df2_n_pend[(size_t)slot];
    if (!called_drafter && max_drafts > 0 && impl_->df2_n_pend[(size_t)slot] >= 1 && pace.should_draft()) {
        const int64_t pos0 = (int64_t)(pos_start - impl_->df2_n_pend[(size_t)slot]);
        const auto t_d0 = std::chrono::steady_clock::now();
        if (use_stub) {
            impl_->df2_duo_stub(slot, pos0, impl_->df2_n_pend[(size_t)slot], item.last_token,
                                max_d_cap, raw_drafts, raw_probs);
        } else {
            if (!impl_->df2->draft(impl_->df2_n_pend[(size_t)slot], pos0, item.last_token, raw_drafts, raw_probs, err, df2_slot)) {
                impl_->reset_df2_slot(slot, false);
                return false;
            }
        }
        draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        called_drafter = true;
        row_offset = 0;
        impl_->df2_n_pend[(size_t)slot] = 0;
        n_drafts = use_stub ? max_drafts : pace.choose_n(raw_probs, max_drafts);
    }

    const int T = 1 + n_drafts;
    if (row_offset + T > NcDflash2::kRows) {
        if (!use_stub) {
            const int64_t pos0 = (int64_t)(pos_start - impl_->df2_n_pend[(size_t)slot]);
            if (!impl_->df2->context(impl_->df2_n_pend[(size_t)slot], pos0, err, df2_slot)) {
                impl_->reset_df2_slot(slot, false);
                return false;
            }
        }
        row_offset = 0;
        impl_->df2_n_pend[(size_t)slot] = 0;
    }

    int verify_in[Impl::DuoState::kMaxT];
    verify_in[0] = item.last_token;
    for (int i = 0; i < n_drafts; ++i) {
        int d = raw_drafts[i];
        if (d < 0 || d >= V) d = 0;
        verify_in[1 + i] = d;
    }

    const bool want_taps = !use_stub && (impl_->d_df2_single_taps != nullptr) && (impl_->df2_n_taps > 0);
    const uint64_t captures_before = stats_.cuda_graph_captures;
    const auto t_s0 = std::chrono::steady_clock::now();
    int accepted = 0;

    if (n_drafts == 0) {
        // Plain 1-token writing step (+ tap capture in graph when drafter is loaded): zero history or rollback overhead.
        int tid = 0;
        std::vector<float> logits;
        std::vector<std::pair<float, int>> cands;
        impl_->df2_single_taps_on = want_taps;
        bool ok = false;
        if (is_greedy) {
            ok = forward_input_impl(slot, verify_in, nullptr, 1, false, nullptr, &tid, err);
        } else {
            ok = forward_input_impl(slot, verify_in, nullptr, 1, true, &logits, nullptr, err,
                                    0, 0, nullptr, item.sp->temp, item.sp->min_p, &cands);
        }
        impl_->df2_single_taps_on = false;
        if (!ok) {
            impl_->reset_df2_slot(slot, false);
            return false;
        }
        if (!is_greedy) {
            tid = !cands.empty() ? nc_sample_filtered_cands(cands, *item.sp, *item.rng)
                                 : nc_sample_logits(logits.data(), V, *item.sp, *item.rng);
        }
        if (item.filter) tid = (*item.filter)(tid);
        item.out_tokens.push_back(tid);
        accepted = 0;
    } else {
        impl_->record_gdp_hist = true;
        impl_->defer_final_sync = true;
        impl_->df2_single_taps_on = want_taps;
        const bool ok = forward_input_impl(slot, verify_in, nullptr, T, false, nullptr, nullptr, err);
        impl_->df2_single_taps_on = false;
        impl_->defer_final_sync = false;
        impl_->record_gdp_hist = false;
        if (!ok) {
            impl_->reset_df2_slot(slot, false);
            return false;
        }

        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        const uint8_t* v_head_q8 = (T <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf && nc_qtype_is_kquant(g0.output_w.qtype))
                                   ? g0.d_act_q8 : nullptr;
        nc_linear_f32(g0.cublas, g0.d_final_h, g0.output_w, g0.d_logits, T,
                      g0.d_fp8_deq, g0.stream, v_head_q8, g0.d_act_q8, g0.fp8_deq_elems);

        auto copy_full_row = [&](int i) -> bool {
            impl_->h_spec_logits.resize((size_t)V);
            NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_spec_logits.data(),
                                          g0.d_logits + (size_t)i * (size_t)V,
                                          (size_t)V * sizeof(float),
                                          cudaMemcpyDeviceToHost, g0.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            return true;
        };

        accepted = n_drafts;
        if (is_greedy) {
            for (int i = 0; i < T; ++i) {
                nc_argmax_f32(g0.d_logits + (size_t)i * (size_t)V, V,
                              g0.d_argmax_id + i, g0.d_argmax_val + i, g0.stream);
            }
            int32_t target_ids[Impl::DuoState::kMaxT] = {};
            NC_CUDA_CHECK(cudaMemcpyAsync(target_ids, g0.d_argmax_id, (size_t)T * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, g0.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            impl_->drain_all_pending_route_ids(stats_);
            for (int i = 0; i <= n_drafts; ++i) {
                int tid = target_ids[i];
                if (item.filter) tid = (*item.filter)(tid);
                item.out_tokens.push_back(tid);
                if (i == n_drafts || tid != raw_drafts[i] || (item.filter && item.filter->left <= 0)) {
                    accepted = i;
                    break;
                }
            }
        } else {
            constexpr int kMaxCand = 1024;
            constexpr size_t kCandIdStride = 1024u + 64u;
            std::vector<std::pair<float, int>> cands;
            const bool want_filter = nc_wants_gpu_filter(true, &cands, nullptr, item.sp->temp, item.sp->min_p);
            int32_t filt_cnt[Impl::DuoState::kMaxT] = {};
            if (want_filter) {
                for (int i = 0; i < T; ++i) {
                    nc_filter_logits_f32(g0.d_logits + (size_t)i * (size_t)V, V,
                                         item.sp->temp, item.sp->min_p,
                                         g0.d_cand_max + (size_t)i * 64u,
                                         g0.d_cand_cnt + i,
                                         g0.d_cand_val + (size_t)i * (size_t)kMaxCand,
                                         g0.d_cand_id + (size_t)i * kCandIdStride,
                                         kMaxCand, g0.stream);
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(filt_cnt, g0.d_cand_cnt, (size_t)T * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, g0.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
                impl_->drain_all_pending_route_ids(stats_);
            }
            std::vector<float> h_val;
            std::vector<int32_t> h_id;
            for (int i = 0; i <= n_drafts; ++i) {
                int tid = 0;
                if (want_filter && filt_cnt[i] > 0 && filt_cnt[i] <= kMaxCand) {
                    const int cnt = filt_cnt[i];
                    h_val.resize((size_t)cnt);
                    h_id.resize((size_t)cnt);
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_val.data(), g0.d_cand_val + (size_t)i * (size_t)kMaxCand,
                                                  (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, g0.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_id.data(), g0.d_cand_id + (size_t)i * kCandIdStride,
                                                  (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, g0.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
                    g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
                    cands.resize((size_t)cnt);
                    for (int k = 0; k < cnt; ++k) cands[(size_t)k] = {h_val[(size_t)k], (int)h_id[(size_t)k]};
                    tid = nc_sample_filtered_cands(cands, *item.sp, *item.rng);
                } else {
                    if (!copy_full_row(i)) return false;
                    if (!want_filter && i == 0) impl_->drain_all_pending_route_ids(stats_);
                    tid = nc_sample_logits(impl_->h_spec_logits.data(), V, *item.sp, *item.rng);
                }
                if (item.filter) tid = (*item.filter)(tid);
                item.out_tokens.push_back(tid);
                if (i == n_drafts || tid != raw_drafts[i] || (item.filter && item.filter->left <= 0)) {
                    accepted = i;
                    break;
                }
            }
        }
    }

    const int new_pos = pos_start + accepted + 1;
    const int n_commit = row_offset + accepted + 1;
    const int64_t commit_pos0 = (int64_t)(new_pos - n_commit);
    const int next_anchor = item.out_tokens.back();
    const bool filter_done = (item.filter && item.filter->left <= 0);
    int next_max_drafts = nc_max_verify_drafts(std::min(max_d_cap, opts_.max_ctx - new_pos - 1), opts_.max_chunk);
    if (item.filter) {
        next_max_drafts = std::min(next_max_drafts, std::max(0, item.filter->left - 1));
    }

    if (accepted < n_drafts && sl.d_rb_desc[0] == nullptr) {  // before the launch, so a failure leaves nothing in flight
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        std::vector<NcRollbackDesc> descs;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
            descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
            descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
            descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
        }
        if (!descs.empty()) {
            NcRollbackDesc* d_tmp = nullptr;
            cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
            if (de == cudaSuccess)
                de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
            if (de != cudaSuccess) {
                if (d_tmp) cudaFree(d_tmp);
                impl_->reset_df2_slot(slot, false);
                err = std::string("DFlash2 rollback descriptors: ") + cudaGetErrorString(de);
                return false;
            }
            sl.d_rb_desc[0] = d_tmp;
            sl.n_rb_desc[0] = (int)descs.size();
            sl.rb_max_bytes[0] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
        }
    }

    if (want_taps && impl_->df2) {
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        const size_t row_elems = (size_t)impl_->df2_n_taps * (size_t)H;
        const size_t copy_bytes = (size_t)(accepted + 1) * row_elems * sizeof(float);
        float* dst_taps = impl_->df2->landing(df2_slot) + (size_t)row_offset * row_elems;
        NC_CUDA_CHECK(cudaMemcpyAsync(dst_taps, impl_->d_df2_single_taps, copy_bytes,
                                      cudaMemcpyDeviceToDevice, g0.stream));
        if (impl_->df2_tap_ev) {
            NC_CUDA_CHECK(cudaEventRecord(impl_->df2_tap_ev, g0.stream));
            NC_CUDA_CHECK(cudaStreamWaitEvent(static_cast<cudaStream_t>(impl_->df2->stream(df2_slot)), impl_->df2_tap_ev, 0));
        }
    }

    // Launch next round's drafter on df2->stream() BEFORE queuing rollback on g0.stream so they overlap.
    bool launch_ok = true;
    if (!filter_done && new_pos < opts_.max_ctx && next_max_drafts > 0 && pace.should_draft()) {
        if (use_stub) {
            std::memset(impl_->df2_pend.stub_drafts, 0, sizeof(impl_->df2_pend.stub_drafts));
            std::memset(impl_->df2_pend.stub_probs, 0, sizeof(impl_->df2_pend.stub_probs));
            impl_->df2_duo_stub(slot, commit_pos0, n_commit, next_anchor, max_d_cap,
                                impl_->df2_pend.stub_drafts, impl_->df2_pend.stub_probs);
        } else {
            launch_ok = impl_->df2->draft_launch(n_commit, commit_pos0, next_anchor, err, df2_slot);
        }
        impl_->df2_pend.active = launch_ok;
        impl_->df2_pend.slot = slot;
        impl_->df2_pend.df2_slot = df2_slot;
        impl_->df2_pend.pos = new_pos;
        impl_->df2_pend.anchor = next_anchor;
        impl_->df2_pend.is_stub = use_stub;
        impl_->df2_next_pos[(size_t)slot] = new_pos;
        impl_->df2_n_pend[(size_t)slot] = 0;
    } else {
        impl_->df2_next_pos[(size_t)slot] = new_pos;
        impl_->df2_n_pend[(size_t)slot] = n_commit;
    }

    if (accepted < n_drafts) {
        sl.cur_pos = new_pos;
        sl.active_tokens.resize((size_t)new_pos);
        if (slot == 0) {
            cur_pos_ = new_pos;
            active_tokens_.resize((size_t)new_pos);
        }
        if ((int)sl.prefix_kv.kv_tokens.size() > new_pos) {
            sl.prefix_kv.kv_tokens.resize((size_t)new_pos);
        }
        sl.clamp_saved_trunk(new_pos);

        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        if (sl.d_rb_desc[0] && sl.n_rb_desc[0] > 0) {
            nc_rollback_copy(sl.d_rb_desc[0], sl.n_rb_desc[0], accepted, sl.rb_max_bytes[0], g0.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
            if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, new_pos, g0.stream);
            if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, new_pos, g0.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(sl.d_saved_last_h, g0.d_final_h + (size_t)accepted * (size_t)H,
                                      (size_t)H * 2u, cudaMemcpyDeviceToDevice, g0.stream));
    }
    if (!launch_ok) {
        impl_->reset_df2_slot(slot, false);
        return false;
    }

    item.drafted = n_drafts;
    item.accepted = accepted;
    stats_.mtp_drafted += (uint64_t)n_drafts;
    stats_.mtp_accepted += (uint64_t)accepted;
    stats_.mtp_steps += 1;

    const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();
    if (stats_.cuda_graph_captures == captures_before) {  // a round that captured a graph is far slower: not a time to learn from
        pace.observe(called_drafter, n_drafts, accepted, accepted + 1,
                                called_drafter ? raw_probs : nullptr, draft_ms, step_ms,
                                item.filter && item.filter->replaced);
    }
    route_guard.dismiss();
    return true;
#endif
}

}  // namespace strata::nemochonk
