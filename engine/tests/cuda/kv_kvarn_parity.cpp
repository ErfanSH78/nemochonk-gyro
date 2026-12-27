// tests/cuda/kv_kvarn_parity.cpp - Parity test: Strata KVarN CUDA kernels vs BeeLlama CPU reference.
//
// CPU reference transcribed verbatim from Anbeeld/beellama.cpp (MIT license, commit 56969cd2,
// ggml/src/ggml-cpu/ops.cpp: kvarn_cpu_sample_std, kvarn_cpu_imbalance, kvarn_cpu_variance_normalize,
// kvarn_cpu_quantize_stage) and the KVarN paper. Tests head_dim = 256, n_head_kv = 2, kvarn5 / kvarn65 / kvarn56
// (4/5/6-bit K/V), large-offset tiles, plus end-to-end sink + sealed + tail + rollback + rewind.
#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kG = strata::kernels::KVARN_GROUP;           // 128
constexpr int kD = strata::kernels::KVARN_RECORD_DIM;      // 128
constexpr int kHD = 256;
constexpr int kNKV = 2;

uint16_t f32_to_f16(float x) { return __half_as_ushort(__float2half_rn(x)); }
float f16_to_f32(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// NaN/Inf-safe max |a - b| accumulators: any non-finite input or diff yields INFINITY so "== 0.0f" / "< tol" fails.
void acc_abs_diff(float& m, float a, float b) {
    if (!std::isfinite(a) || !std::isfinite(b)) { m = INFINITY; return; }
    const float d = std::abs(a - b);
    if (!(d <= m)) m = std::isnan(d) ? INFINITY : d;
}
void acc_abs_diff_d(double& m, double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b)) { m = (double) INFINITY; return; }
    const double d = std::abs(a - b);
    if (!(d <= m)) m = std::isnan(d) ? (double) INFINITY : d;
}

// BeeLlama CPU reference: 256-pt orthonormal Walsh-Hadamard transform (beellama/ggml/src/ggml-cpu/ops.cpp)
void beellama_cpu_hadamard_256(float* x) {
    for (int sl = 0; sl < 2; ++sl) {
        float* p = x + sl * kD;
        for (int len = 1; len < kD; len <<= 1) {
            for (int i = 0; i < kD; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float a = p[i + j];
                    const float b = p[i + j + len];
                    p[i + j] = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
        const float inv = 1.0f / std::sqrt((float) kD);
        for (int i = 0; i < kD; ++i) p[i] *= inv;
    }
    const float inv2 = 1.0f / std::sqrt(2.0f);
    for (int i = 0; i < kD; ++i) {
        const float a = x[i];
        const float b = x[i + kD];
        x[i] = (a + b) * inv2;
        x[i + kD] = (a - b) * inv2;
    }
}

// Faithful BeeLlama CPU sample std (beellama/ggml/src/ggml-cpu/ops.cpp:12333-12343): double mean + two-pass variance.
float beellama_cpu_sample_std(const float* data, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) data[i];
    const double mean = sum / (double) n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double diff = (double) data[i] - mean;
        var += diff * diff;
    }
    return (float) std::sqrt(var / (double) (n - 1));
}

// Faithful BeeLlama CPU imbalance (beellama/ggml/src/ggml-cpu/ops.cpp:12345-12370).
float beellama_cpu_imbalance(const float* tile_rc, const float* s_col, const float* s_row) {
    float col_min = 1e30f, col_max = 0.0f;
    float row_min = 1e30f, row_max = 0.0f;
    float buf[kG];
    for (int c = 0; c < kG; ++c) {
        for (int r = 0; r < kD; ++r) buf[r] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
        const float sd = beellama_cpu_sample_std(buf, kD);
        col_min = std::min(col_min, sd);
        col_max = std::max(col_max, sd);
    }
    for (int r = 0; r < kD; ++r) {
        for (int c = 0; c < kG; ++c) buf[c] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
        const float sd = beellama_cpu_sample_std(buf, kG);
        row_min = std::min(row_min, sd);
        row_max = std::max(row_max, sd);
    }
    return col_max / std::max(col_min, 1e-8f) + row_max / std::max(row_min, 1e-8f);
}

// Faithful BeeLlama CPU reference: 128 x 128 Sinkhorn + affine quantize (beellama/ggml/src/ggml-cpu/ops.cpp:12372-12528).
// Includes identity candidate (s=1), <= tie-breaking, double sample std, and std::round((bal - lo) / qscale).
void beellama_cpu_quantize_tile(const float* tile_rc, uint8_t* rec, int bits) {
    float s_row[kD], s_col[kG];
    float best_row[kD], best_col[kG];
    for (int i = 0; i < kD; ++i) { s_row[i] = 1.0f; best_row[i] = 1.0f; }
    for (int i = 0; i < kG; ++i) { s_col[i] = 1.0f; best_col[i] = 1.0f; }
    float best_imb = beellama_cpu_imbalance(tile_rc, s_col, s_row);
    float buf[kG];

    for (int it = 0; it < strata::kernels::KVARN_SINKHORN_ITERS; ++it) {
        for (int c = 0; c < kG; ++c) {
            for (int r = 0; r < kD; ++r) buf[r] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
            const float sd = std::clamp(beellama_cpu_sample_std(buf, kD), 1e-3f, 1e3f);
            s_col[c] = std::exp(std::clamp(std::log(s_col[c]) + std::log(sd), -0.3f, 10.0f));
        }
        for (int r = 0; r < kD; ++r) {
            for (int c = 0; c < kG; ++c) buf[c] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
            const float sd = std::clamp(beellama_cpu_sample_std(buf, kG), 1e-3f, 1e3f);
            s_row[r] = std::exp(std::clamp(std::log(s_row[r]) + std::log(sd), -0.3f, 10.0f));
        }
        const float imb = beellama_cpu_imbalance(tile_rc, s_col, s_row);
        if (imb <= best_imb) {
            best_imb = imb;
            std::memcpy(best_row, s_row, sizeof(s_row));
            std::memcpy(best_col, s_col, sizeof(s_col));
        }
    }

    const int payload_b = strata::kernels::kv_kvarn_payload_bytes(bits);
    std::memset(rec, 0, (size_t) payload_b);
    uint16_t* meta = reinterpret_cast<uint16_t*>(rec + payload_b);
    const int qmax = (1 << bits) - 1;
    for (int c = 0; c < kG; ++c) meta[2 * kD + c] = f32_to_f16(best_col[c]);
    for (int r = 0; r < kD; ++r) {
        const float sr = best_row[r];
        float bal[kG];
        float lo = 1e30f, hi = -1e30f;
        for (int c = 0; c < kG; ++c) {
            bal[c] = tile_rc[r * kG + c] / (sr * best_col[c]);
            lo = std::min(lo, bal[c]); hi = std::max(hi, bal[c]);
        }
        const float qscale = std::max((hi - lo) / (float) qmax, 1e-10f);
        meta[r] = f32_to_f16(sr * qscale);
        meta[kD + r] = f32_to_f16(sr * lo);
        for (int c = 0; c < kG; ++c) {
            int q = (int) std::round((bal[c] - lo) / qscale);
            q = std::clamp(q, 0, qmax);
            const int bit_pos = (r * kG + c) * bits;
            const int byte_pos = bit_pos >> 3;
            const int bit_off = bit_pos & 7;
            rec[byte_pos] |= (uint8_t) ((q << bit_off) & 0xFF);
            if (bit_off + bits > 8) rec[byte_pos + 1] |= (uint8_t) (q >> (8 - bit_off));
        }
    }
}

void beellama_cpu_dequantize_tile(const uint8_t* rec, float* tile_rc, int bits) {
    const int payload_b = strata::kernels::kv_kvarn_payload_bytes(bits);
    const uint16_t* meta = reinterpret_cast<const uint16_t*>(rec + payload_b);
    const uint32_t mask = (1u << bits) - 1u;
    for (int r = 0; r < kD; ++r) {
        const float sc = f16_to_f32(meta[r]);
        const float zp = f16_to_f32(meta[kD + r]);
        for (int c = 0; c < kG; ++c) {
            const int bit_pos = (r * kG + c) * bits;
            const int byte_pos = bit_pos >> 3;
            const int bit_off = bit_pos & 7;
            uint32_t raw = rec[byte_pos];
            if (bit_off + bits > 8) raw |= ((uint32_t) rec[byte_pos + 1]) << 8;
            const uint32_t q = (raw >> bit_off) & mask;
            tile_rc[r * kG + c] = ((float) q * sc + zp) * f16_to_f32(meta[2 * kD + c]);
        }
    }
}

bool check_raw_parity(const char* label, bool is_v, int bits, const std::vector<float>& src_rot) {
    const size_t n_elems = (size_t) kG * kNKV * kHD;
    std::vector<uint16_t> h_f16(n_elems);
    for (size_t i = 0; i < n_elems; ++i) h_f16[i] = f32_to_f16(src_rot[i]);

    const int slices = kHD / kD;
    const int rec_b = strata::kernels::kv_kvarn_record_bytes(bits);
    const size_t total_rec_b = (size_t) kNKV * slices * rec_b;
    const size_t codes_b = (size_t) kG * kNKV * slices * (size_t) strata::kernels::kv_kvarn_slice_bytes(bits);
    const size_t tok_meta_b = (size_t) kG * kNKV * slices * 4 * sizeof(uint16_t);
    const size_t grp_meta_b = (size_t) kNKV * slices * 3 * kD * sizeof(uint16_t);

    // CPU reference
    std::vector<uint8_t> cpu_recs(total_rec_b);
    std::vector<float> cpu_deq(n_elems);
    for (int kvh = 0; kvh < kNKV; ++kvh) {
        for (int sl = 0; sl < slices; ++sl) {
            std::vector<float> tile(kD * kG);
            for (int r = 0; r < kD; ++r)
                for (int c = 0; c < kG; ++c) {
                    const int tok = is_v ? r : c;
                    const int d = sl * kD + (is_v ? c : r);
                    tile[r * kG + c] = f16_to_f32(h_f16[((size_t) tok * kNKV + kvh) * kHD + d]);
                }
            uint8_t* rec = cpu_recs.data() + ((size_t) kvh * slices + sl) * rec_b;
            beellama_cpu_quantize_tile(tile.data(), rec, bits);
            std::vector<float> out_tile(kD * kG);
            beellama_cpu_dequantize_tile(rec, out_tile.data(), bits);
            for (int r = 0; r < kD; ++r)
                for (int c = 0; c < kG; ++c) {
                    const int tok = is_v ? r : c;
                    const int d = sl * kD + (is_v ? c : r);
                    cpu_deq[((size_t) tok * kNKV + kvh) * kHD + d] = out_tile[r * kG + c];
                }
        }
    }

    // GPU
    uint16_t* d_f16 = nullptr;
    uint8_t* d_codes = nullptr;
    uint16_t* d_tok_meta = nullptr;
    uint16_t* d_grp_meta = nullptr;
    float* d_deq = nullptr;
    cudaMalloc(&d_f16, n_elems * sizeof(uint16_t));
    cudaMalloc(&d_codes, codes_b);
    cudaMalloc(&d_tok_meta, tok_meta_b);
    cudaMalloc(&d_grp_meta, grp_meta_b);
    cudaMalloc(&d_deq, n_elems * sizeof(float));
    cudaMemcpy(d_f16, h_f16.data(), n_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemset(d_codes, 0, codes_b);
    cudaMemset(d_tok_meta, 0, tok_meta_b);
    cudaMemset(d_grp_meta, 0, grp_meta_b);

    strata::kernels::kv_kvarn_quantize_group_raw(d_f16, d_codes, d_tok_meta, d_grp_meta, is_v, bits, kNKV, kHD, nullptr);
    strata::kernels::kv_kvarn_dequantize_group_raw(d_codes, d_tok_meta, d_grp_meta, d_deq, is_v, bits, kNKV, kHD, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> gpu_deq(n_elems);
    cudaMemcpy(gpu_deq.data(), d_deq, n_elems * sizeof(float), cudaMemcpyDeviceToHost);

    // Also test exact GPU dequantize on CPU-produced codes repacked to token-major layout (proves bit-identical repack).
    std::vector<uint8_t> tm_codes(codes_b, 0);
    std::vector<uint16_t> tm_tok_meta(tok_meta_b / sizeof(uint16_t), 0);
    std::vector<uint16_t> tm_grp_meta(grp_meta_b / sizeof(uint16_t), 0);
    const int slice_b = strata::kernels::kv_kvarn_slice_bytes(bits);
    const int payload_b = strata::kernels::kv_kvarn_payload_bytes(bits);
    const uint32_t mask = (1u << bits) - 1u;
    for (int kvh = 0; kvh < kNKV; ++kvh) {
        for (int sl = 0; sl < slices; ++sl) {
            const uint8_t* rec = cpu_recs.data() + ((size_t) kvh * slices + sl) * rec_b;
            const uint16_t* meta = reinterpret_cast<const uint16_t*>(rec + payload_b);
            uint16_t* gm = tm_grp_meta.data() + ((size_t) kvh * slices + sl) * 3 * kD;
            if (!is_v) {
                std::memcpy(gm, meta, kD * sizeof(uint16_t));
                std::memcpy(gm + kD, meta + kD, kD * sizeof(uint16_t));
            } else {
                std::memcpy(gm + 2 * kD, meta + 2 * kD, kD * sizeof(uint16_t));
            }
            for (int tok = 0; tok < kG; ++tok) {
                const size_t row_idx = ((size_t) tok * kNKV + kvh) * slices + sl;
                uint16_t* tm = tm_tok_meta.data() + row_idx * 4;
                if (!is_v) {
                    tm[0] = meta[2 * kD + tok];
                } else {
                    tm[2] = meta[tok];
                    tm[3] = meta[kD + tok];
                }
                uint8_t* dst = tm_codes.data() + row_idx * slice_b;
                for (int d_in = 0; d_in < kD; ++d_in) {
                    const int r = is_v ? tok : d_in, c = is_v ? d_in : tok;
                    const int bp = (r * kG + c) * bits;
                    uint32_t raw = rec[bp >> 3];
                    if ((bp & 7) + bits > 8) raw |= ((uint32_t) rec[(bp >> 3) + 1]) << 8;
                    const uint32_t q = (raw >> (bp & 7)) & mask;
                    const int out_bp = d_in * bits;
                    dst[out_bp >> 3] |= (uint8_t) ((q << (out_bp & 7)) & 0xFF);
                    if ((out_bp & 7) + bits > 8) dst[(out_bp >> 3) + 1] |= (uint8_t) (q >> (8 - (out_bp & 7)));
                }
            }
        }
    }
    cudaMemcpy(d_codes, tm_codes.data(), codes_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok_meta, tm_tok_meta.data(), tok_meta_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_meta, tm_grp_meta.data(), grp_meta_b, cudaMemcpyHostToDevice);
    strata::kernels::kv_kvarn_dequantize_group_raw(d_codes, d_tok_meta, d_grp_meta, d_deq, is_v, bits, kNKV, kHD, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> gpu_deq_from_cpu(n_elems);
    cudaMemcpy(gpu_deq_from_cpu.data(), d_deq, n_elems * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_f16); cudaFree(d_codes); cudaFree(d_tok_meta); cudaFree(d_grp_meta); cudaFree(d_deq);

    double dot = 0, na = 0, nb = 0, sum_abs = 0, max_exact = 0;
    for (size_t i = 0; i < n_elems; ++i) {
        const double a = cpu_deq[i], b = gpu_deq[i];
        dot += a * b; na += a * a; nb += b * b;
        sum_abs += std::abs(a - b);
        acc_abs_diff_d(max_exact, cpu_deq[i], gpu_deq_from_cpu[i]);
    }
    const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    const double mean_abs = sum_abs / (double) n_elems;
    const double rms = std::sqrt(na / (double) n_elems);
    const double rel_mean_abs = mean_abs / std::max(rms, 1e-6);
    std::printf("  [%s %s %d-bit] cos_sim=%.8f mean_abs=%.6g rel_mean_abs=%.6g exact_deq_max=%.3g\n",
                label, is_v ? "V" : "K", bits, cos_sim, mean_abs, rel_mean_abs, max_exact);
    // Normalize mean_abs by tile RMS: on amplitude-96 offset tiles 1 5-bit bin is ~6.45, so ~0.08% tie flips are ~5e-3 abs (~8e-5 rel).
    return cos_sim > 0.99999 && rel_mean_abs < 2e-3 && max_exact < 1e-6;
}

// End-to-end GPU test of stage, seal, speculative rollback across a 128-token boundary (B1), and rewind.
bool check_stage_seal_rollback_rewind(int k_bits, int v_bits) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head_kv = kNKV;
    s.head_dim = kHD;
    const int64_t max_cells = 1024;
    const int row_elems = kNKV * kHD;
    const int64_t n_pages = max_cells / s.page_size;

    const uint64_t k_cod_b = (uint64_t) n_pages * strata::kernels::kv_kvarn_block_code_bytes(s, k_bits);
    const uint64_t v_cod_b = (uint64_t) n_pages * strata::kernels::kv_kvarn_block_code_bytes(s, v_bits);
    const uint64_t tm_b = (uint64_t) n_pages * strata::kernels::kv_kvarn_block_tok_meta_bytes(s);
    const uint64_t gm_b = strata::kernels::kv_kvarn_grp_meta_bytes(s, max_cells);
    const uint64_t stg_b = strata::kernels::kv_kvarn_stage_elems(s) * sizeof(uint16_t);

    uint8_t *d_kcod = nullptr, *d_vcod = nullptr;
    uint16_t *d_tm = nullptr, *d_gm = nullptr, *d_kstg = nullptr, *d_vstg = nullptr;
    int32_t *d_meta = nullptr, *d_steps = nullptr, *d_ids = nullptr, *d_gstep = nullptr;
    strata::kernels::KvarnAttnPool* d_desc = nullptr;
    float *d_ksrc = nullptr, *d_vsrc = nullptr;
    uint16_t *d_kout = nullptr, *d_vout = nullptr;
    const int max_gather = 64;
    cudaMalloc(&d_kcod, k_cod_b);
    cudaMalloc(&d_vcod, v_cod_b);
    cudaMalloc(&d_tm, tm_b);
    cudaMalloc(&d_gm, gm_b);
    cudaMalloc(&d_kstg, stg_b);
    cudaMalloc(&d_vstg, stg_b);
    cudaMalloc(&d_meta, strata::kernels::KVARN_META_INTS * sizeof(int32_t));
    cudaMalloc(&d_desc, sizeof(strata::kernels::KvarnAttnPool));
    cudaMalloc(&d_steps, 16 * strata::kernels::kStepCount * sizeof(int32_t));
    cudaMalloc(&d_ids, max_gather * sizeof(int32_t));
    cudaMalloc(&d_gstep, strata::kernels::kStepCount * sizeof(int32_t));
    cudaMalloc(&d_ksrc, (size_t) max_cells * row_elems * sizeof(float));
    cudaMalloc(&d_vsrc, (size_t) max_cells * row_elems * sizeof(float));
    cudaMalloc(&d_kout, (size_t) max_gather * row_elems * sizeof(uint16_t));
    cudaMalloc(&d_vout, (size_t) max_gather * row_elems * sizeof(uint16_t));

    cudaMemset(d_kcod, 0, k_cod_b);
    cudaMemset(d_vcod, 0, v_cod_b);
    cudaMemset(d_tm, 0, tm_b);
    cudaMemset(d_gm, 0, gm_b);
    cudaMemset(d_kstg, 0, stg_b);
    cudaMemset(d_vstg, 0, stg_b);
    strata::kernels::kv_kvarn_rewind(d_meta, 0, nullptr);
    strata::kernels::KvarnBlockPtrs vram{d_kcod, d_vcod, d_tm};
    strata::kernels::KvarnAttnPool hdesc{};
    hdesc.k_kvarn = d_kcod;
    hdesc.v_kvarn = d_vcod;
    hdesc.kvarn_tok_meta = d_tm;
    hdesc.kvarn_grp_meta = d_gm;
    hdesc.k_kvarn_stage = d_kstg;
    hdesc.v_kvarn_stage = d_vstg;
    hdesc.kvarn_meta = d_meta;
    hdesc.k_bits = k_bits;
    hdesc.v_bits = v_bits;
    hdesc.n_head_kv = kNKV;
    hdesc.page_size = (uint8_t) s.page_size;
    strata::kernels::kv_kvarn_write_desc(d_desc, hdesc, nullptr);

    // Distinct per-position smooth patterns in [-2, 2] so any cross-group contamination is obvious.
    std::vector<float> h_k((size_t) max_cells * row_elems), h_v((size_t) max_cells * row_elems);
    for (int p = 0; p < (int) max_cells; ++p) {
        for (int i = 0; i < row_elems; ++i) {
            h_k[(size_t) p * row_elems + i] = std::sin(0.031f * (float) (p + 1) + 0.017f * (float) i) + 0.002f * (float) (p >> 7);
            h_v[(size_t) p * row_elems + i] = std::cos(0.029f * (float) (p + 1) + 0.013f * (float) i) - 0.002f * (float) (p >> 7);
        }
    }
    cudaMemcpy(d_ksrc, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vsrc, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);

    auto gather_check = [&](const std::vector<int32_t>& cells, const std::vector<float>& ref_k,
                            const std::vector<float>& ref_v, float tol, const char* tag) -> bool {
        const int w = (int) cells.size();
        int32_t gstep[strata::kernels::kStepCount] = {0, 0, 0, w};
        cudaMemcpy(d_ids, cells.data(), (size_t) w * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gstep, gstep, sizeof(gstep), cudaMemcpyHostToDevice);
        strata::kernels::kv_kvarn_gather_step(d_desc, nullptr, d_ids, d_gstep, w, s, d_kout, d_vout, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> got_k((size_t) w * row_elems), got_v((size_t) w * row_elems);
        cudaMemcpy(got_k.data(), d_kout, got_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_v.data(), d_vout, got_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (int ci = 0; ci < w; ++ci) {
            const int p = cells[ci];
            for (int i = 0; i < row_elems; ++i) {
                acc_abs_diff(max_err, f16_to_f32(got_k[(size_t) ci * row_elems + i]), f16_to_f32(f32_to_f16(ref_k[(size_t) p * row_elems + i])));
                acc_abs_diff(max_err, f16_to_f32(got_v[(size_t) ci * row_elems + i]), f16_to_f32(f32_to_f16(ref_v[(size_t) p * row_elems + i])));
            }
        }
        std::printf("  [stage/rollback k%dv%d %s] max_abs=%.6g (tol=%.3g)\n", k_bits, v_bits, tag, max_err, tol);
        return max_err <= tol;
    };

    // Phase A: prefill positions 0..508 (groups 0..3; sg=3, group 2 in slot 2, group 3 in slot 3).
    strata::kernels::kv_kvarn_append_batch(vram, d_gm, d_kstg, d_vstg, d_meta, nullptr, 0, 509, d_ksrc, d_vsrc, k_bits, v_bits, s, nullptr);

    // Phase B (B1 scenario): 8-token verify window 509..516 crossing g=3 -> g=4, with poison in rejected drafts 510..516.
    std::vector<float> win_k(8 * row_elems), win_v(8 * row_elems);
    std::memcpy(win_k.data(), h_k.data() + (size_t) 509 * row_elems, (size_t) row_elems * sizeof(float));
    std::memcpy(win_v.data(), h_v.data() + (size_t) 509 * row_elems, (size_t) row_elems * sizeof(float));
    for (int t = 1; t < 8; ++t) {
        std::fill(win_k.begin() + (size_t) t * row_elems, win_k.begin() + (size_t) (t + 1) * row_elems, 123.0f);
        std::fill(win_v.begin() + (size_t) t * row_elems, win_v.begin() + (size_t) (t + 1) * row_elems, -99.0f);
    }
    float *d_wk = nullptr, *d_wv = nullptr;
    cudaMalloc(&d_wk, win_k.size() * sizeof(float));
    cudaMalloc(&d_wv, win_v.size() * sizeof(float));
    cudaMemcpy(d_wk, win_k.data(), win_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wv, win_v.data(), win_v.size() * sizeof(float), cudaMemcpyHostToDevice);
    int32_t h_steps[8 * strata::kernels::kStepCount] = {};
    for (int t = 0; t < 8; ++t) h_steps[t * strata::kernels::kStepCount + strata::kernels::kStepPos] = 509 + t;
    cudaMemcpy(d_steps, h_steps, sizeof(h_steps), cudaMemcpyHostToDevice);
    strata::kernels::kv_kvarn_append_steps(vram, d_gm, d_kstg, d_vstg, d_meta, nullptr, d_steps, strata::kernels::kStepCount, 8,
                                           d_wk, d_wv, k_bits, v_bits, s, nullptr);

    // Verifier accepts only 509 and rejects 510..516. Next window runs real 510..511 back in group 3 (re-sealing group 3).
    int32_t h_steps2[2 * strata::kernels::kStepCount] = {};
    h_steps2[0 * strata::kernels::kStepCount + strata::kernels::kStepPos] = 510;
    h_steps2[1 * strata::kernels::kStepCount + strata::kernels::kStepPos] = 511;
    cudaMemcpy(d_steps, h_steps2, sizeof(h_steps2), cudaMemcpyHostToDevice);
    strata::kernels::kv_kvarn_append_steps(vram, d_gm, d_kstg, d_vstg, d_meta, nullptr, d_steps, strata::kernels::kStepCount, 2,
                                           d_ksrc + (size_t) 510 * row_elems, d_vsrc + (size_t) 510 * row_elems,
                                           k_bits, v_bits, s, nullptr);

    bool ok = true;
    ok &= gather_check({0, 1, 2, 3, 127}, h_k, h_v, 0.0f, "sink-exact");
    ok &= gather_check({128, 129, 130, 131, 132}, h_k, h_v, 0.25f, "g1-sealed-no-poison");
    ok &= gather_check({256, 257, 258, 259, 260}, h_k, h_v, 0.0f, "g2-exact-after-B1-rollback");
    ok &= gather_check({509, 510, 511}, h_k, h_v, 0.0f, "g3-exact-after-overwrite");

    // Advance groups 4 & 5 (512..767) so group 3 is now read from its re-sealed compressed record (must not contain poison).
    strata::kernels::kv_kvarn_append_batch(vram, d_gm, d_kstg, d_vstg, d_meta, nullptr, 512, 256,
                                           d_ksrc + (size_t) 512 * row_elems, d_vsrc + (size_t) 512 * row_elems,
                                           k_bits, v_bits, s, nullptr);
    ok &= gather_check({509, 510, 511}, h_k, h_v, 0.25f, "g3-resealed-no-poison");

    // Phase C: checkpoint rewind to 128-token boundary R = 256, then append distinct new tokens 256..263.
    strata::kernels::kv_kvarn_rewind(d_meta, 256, nullptr);
    std::vector<float> alt_k = h_k, alt_v = h_v;
    for (int p = 256; p < 264; ++p)
        for (int i = 0; i < row_elems; ++i) {
            alt_k[(size_t) p * row_elems + i] = -0.5f * h_k[(size_t) p * row_elems + i] + 0.3f;
            alt_v[(size_t) p * row_elems + i] = -0.5f * h_v[(size_t) p * row_elems + i] - 0.3f;
        }
    cudaMemcpy(d_ksrc + (size_t) 256 * row_elems, alt_k.data() + (size_t) 256 * row_elems, 8 * (size_t) row_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vsrc + (size_t) 256 * row_elems, alt_v.data() + (size_t) 256 * row_elems, 8 * (size_t) row_elems * sizeof(float), cudaMemcpyHostToDevice);
    strata::kernels::kv_kvarn_append_batch(vram, d_gm, d_kstg, d_vstg, d_meta, nullptr, 256, 8,
                                           d_ksrc + (size_t) 256 * row_elems, d_vsrc + (size_t) 256 * row_elems,
                                           k_bits, v_bits, s, nullptr);
    ok &= gather_check({0, 1, 2, 127}, h_k, h_v, 0.0f, "rewind-sink-exact");
    ok &= gather_check({128, 129, 130, 131}, h_k, h_v, 0.25f, "rewind-g1-from-sealed");
    ok &= gather_check({256, 257, 258, 263}, alt_k, alt_v, 0.0f, "rewind-g2-new-exact");

    cudaFree(d_wk); cudaFree(d_wv);
    cudaFree(d_kcod); cudaFree(d_vcod); cudaFree(d_tm); cudaFree(d_gm);
    cudaFree(d_kstg); cudaFree(d_vstg); cudaFree(d_meta); cudaFree(d_desc);
    cudaFree(d_steps); cudaFree(d_ids); cudaFree(d_gstep);
    cudaFree(d_ksrc); cudaFree(d_vsrc); cudaFree(d_kout); cudaFree(d_vout);
    return ok;
}

// End-to-end GPU test of --kv-resident streaming (kv_mode=1) vs fully resident (kv_mode=0):
// exercises staged chunked prefill across 128-token boundaries, kv_stage_from_host_kvarn / kv_unstage_to_host_kvarn,
// CLOCK evictions + PCIe misses in kv_stream_resolve_kvarn, cross-boundary B1 rollback, rewind, and qsa_decode_attn_step.
bool check_streamed_resident_parity(int k_bits, int v_bits) {
    const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    const int64_t max_cells = 8192;            // 2048 logical blocks (64 groups of 128)
    const int64_t n_pages = max_cells / s.page_size;
    const int64_t n_slots = 1024;              // 4096 resident cells (half the context -> real evictions)
    const int row_elems = (int) (s.n_head_kv * s.head_dim);
    const int q_elems = (int) (s.n_head * s.head_dim);
    const uint64_t kb = strata::kernels::kv_kvarn_block_code_bytes(s, k_bits);
    const uint64_t vb = strata::kernels::kv_kvarn_block_code_bytes(s, v_bits);
    const uint64_t tmb = strata::kernels::kv_kvarn_block_tok_meta_bytes(s);
    const uint64_t gmb = strata::kernels::kv_kvarn_grp_meta_bytes(s, max_cells);
    const uint64_t stgb = strata::kernels::kv_kvarn_stage_elems(s) * sizeof(uint16_t);

    struct Arm {
        uint8_t *kc = nullptr, *vc = nullptr;
        uint16_t *tm = nullptr, *gm = nullptr, *ks = nullptr, *vs = nullptr;
        int32_t *meta = nullptr, *pt = nullptr;
        strata::kernels::KvarnAttnPool* desc = nullptr;
        strata::kernels::KvHostPools vram_hp;
        strata::kernels::KvarnBlockPtrs vram_p;
    };
    auto make_arm = [&](int64_t slots) {
        Arm a;
        cudaMalloc(&a.kc, (size_t) slots * kb);
        cudaMalloc(&a.vc, (size_t) slots * vb);
        cudaMalloc(&a.tm, (size_t) slots * tmb);
        cudaMalloc(&a.gm, (size_t) gmb);
        cudaMalloc(&a.ks, (size_t) stgb);
        cudaMalloc(&a.vs, (size_t) stgb);
        cudaMalloc(&a.meta, strata::kernels::KVARN_META_INTS * sizeof(int32_t));
        cudaMalloc(&a.pt, (size_t) n_pages * sizeof(int32_t));
        cudaMalloc(&a.desc, sizeof(strata::kernels::KvarnAttnPool));
        cudaMemset(a.kc, 0, (size_t) slots * kb);
        cudaMemset(a.vc, 0, (size_t) slots * vb);
        cudaMemset(a.tm, 0, (size_t) slots * tmb);
        cudaMemset(a.gm, 0, (size_t) gmb);
        cudaMemset(a.ks, 0, (size_t) stgb);
        cudaMemset(a.vs, 0, (size_t) stgb);
        strata::kernels::kv_kvarn_rewind(a.meta, 0, nullptr);
        a.vram_p = strata::kernels::KvarnBlockPtrs{a.kc, a.vc, a.tm};
        a.vram_hp.k_kvarn = a.kc; a.vram_hp.v_kvarn = a.vc; a.vram_hp.kvarn_tok_meta = a.tm;
        a.vram_hp.kvarn_k_bits = k_bits; a.vram_hp.kvarn_v_bits = v_bits;
        strata::kernels::KvarnAttnPool hd{};
        hd.k_kvarn = a.kc; hd.v_kvarn = a.vc; hd.kvarn_tok_meta = a.tm; hd.kvarn_grp_meta = a.gm;
        hd.k_kvarn_stage = a.ks; hd.v_kvarn_stage = a.vs; hd.kvarn_meta = a.meta;
        hd.k_bits = k_bits; hd.v_bits = v_bits; hd.n_head_kv = (uint8_t) s.n_head_kv; hd.page_size = (uint8_t) s.page_size;
        strata::kernels::kv_kvarn_write_desc(a.desc, hd, nullptr);
        return a;
    };
    auto free_arm = [](Arm& a) {
        cudaFree(a.kc); cudaFree(a.vc); cudaFree(a.tm); cudaFree(a.gm);
        cudaFree(a.ks); cudaFree(a.vs); cudaFree(a.meta); cudaFree(a.pt); cudaFree(a.desc);
    };

    Arm res = make_arm(n_pages);   // kv_mode = 0
    Arm str = make_arm(n_slots);   // kv_mode = 1
    std::vector<int32_t> ident((size_t) n_pages);
    for (int64_t i = 0; i < n_pages; ++i) ident[(size_t) i] = (int32_t) i;
    cudaMemcpy(res.pt, ident.data(), ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Streamed arm's pinned host copy + prefill staging pool + KvStreamMap
    uint8_t *h_base = nullptr, *d_base = nullptr;
    const size_t host_bytes = (size_t) n_pages * (kb + vb + tmb) + 1024;
    cudaHostAlloc((void**) &h_base, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    cudaHostGetDevicePointer((void**) &d_base, h_base, 0);
    std::memset(h_base, 0, host_bytes);
    strata::kernels::KvHostPools host_hp{};
    host_hp.k_kvarn = d_base;
    host_hp.v_kvarn = d_base + (size_t) n_pages * kb;
    host_hp.kvarn_tok_meta = reinterpret_cast<uint16_t*>(d_base + (size_t) n_pages * (kb + vb));
    host_hp.kvarn_k_bits = k_bits; host_hp.kvarn_v_bits = v_bits;

    strata::kernels::KvHostPools stg_hp{};
    cudaMalloc(&stg_hp.k_kvarn, (size_t) n_pages * kb);
    cudaMalloc(&stg_hp.v_kvarn, (size_t) n_pages * vb);
    cudaMalloc(&stg_hp.kvarn_tok_meta, (size_t) n_pages * tmb);
    stg_hp.kvarn_k_bits = k_bits; stg_hp.kvarn_v_bits = v_bits;

    strata::kernels::KvStreamMap map{};
    map.page_table = str.pt; map.n_blocks = n_pages; map.n_slots = n_slots;
    cudaMalloc(&map.slot_block, (size_t) n_slots * sizeof(int32_t));
    cudaMalloc(&map.slot_stamp, (size_t) n_slots * sizeof(int32_t));
    cudaMalloc(&map.slot_ref,   (size_t) n_slots * sizeof(int32_t));
    cudaMalloc(&map.miss_block, (size_t) n_slots * sizeof(int32_t));
    cudaMalloc(&map.miss_slot,  (size_t) n_slots * sizeof(int32_t));
    cudaMalloc(&map.ctl,        strata::kernels::kKvCtlInts * sizeof(int32_t));
    strata::kernels::kv_stream_reset(map, nullptr);

    std::mt19937 rng(20261216);
    std::normal_distribution<float> dist(0.0f, 0.7f);
    const int64_t n_prefill = 6500;
    std::vector<float> h_k((size_t) (n_prefill + 32) * row_elems), h_v((size_t) (n_prefill + 32) * row_elems);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o0 = nullptr, *d_o1 = nullptr, *d_scr = nullptr;
    cudaMalloc(&d_k, h_k.size() * sizeof(float));
    cudaMalloc(&d_v, h_v.size() * sizeof(float));
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Chunked prefill with non-128-aligned boundaries (tests [g0, g1) unstaging)
    const int64_t cuts[] = {0, 500, 2100, 4600, n_prefill};
    for (int ci = 0; ci < 4; ++ci) {
        const int64_t p0 = cuts[ci], T = cuts[ci + 1] - cuts[ci];
        strata::kernels::kv_kvarn_append_batch(res.vram_p, res.gm, res.ks, res.vs, res.meta, res.pt,
                                               p0, T, d_k + p0 * row_elems, d_v + p0 * row_elems, k_bits, v_bits, s, nullptr);
        strata::kernels::kv_stage_from_host_kvarn(stg_hp, host_hp, (p0 & ~127LL) / s.page_size, s, nullptr);
        strata::kernels::kv_kvarn_append_batch(str.vram_p, str.gm, str.ks, str.vs, str.meta, str.pt,
                                               p0, T, d_k + p0 * row_elems, d_v + p0 * row_elems, k_bits, v_bits, s, nullptr,
                                               {}, strata::kernels::kv_kvarn_ptrs(stg_hp));
        const int64_t g0 = std::max<int64_t>(1, p0 >> 7);
        const int64_t g1 = (p0 + T) >> 7;
        if (g1 > g0)
            strata::kernels::kv_unstage_to_host_kvarn(stg_hp, host_hp, (g0 << 7) / s.page_size, (g1 << 7) / s.page_size, s, nullptr);
    }

    // Decode/verify steps crossing group 50 -> 51 (6528) with poison drafts + B1 rollback
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    int32_t *d_steps = nullptr, *d_ids = nullptr, *d_qstep = nullptr;
    cudaMalloc(&d_steps, 16 * strata::kernels::kStepCount * sizeof(int32_t));
    cudaMalloc(&d_ids, (size_t) cap * sizeof(int32_t));
    cudaMalloc(&d_qstep, strata::kernels::kStepCount * sizeof(int32_t));
    // Advance 6500..6525 so next 6-token window crosses 6528
    strata::kernels::kv_kvarn_append_batch(res.vram_p, res.gm, res.ks, res.vs, res.meta, res.pt,
                                           6500, 26, d_k + 6500 * row_elems, d_v + 6500 * row_elems, k_bits, v_bits, s, nullptr);
    strata::kernels::kv_kvarn_append_batch(str.vram_p, str.gm, str.ks, str.vs, str.meta, str.pt,
                                           6500, 26, d_k + 6500 * row_elems, d_v + 6500 * row_elems, k_bits, v_bits, s, nullptr,
                                           strata::kernels::kv_kvarn_ptrs(host_hp));
    int32_t h_st[6 * strata::kernels::kStepCount] = {};
    for (int t = 0; t < 6; ++t) h_st[t * strata::kernels::kStepCount + strata::kernels::kStepPos] = 6526 + t;
    cudaMemcpy(d_steps, h_st, sizeof(h_st), cudaMemcpyHostToDevice);
    // Window 1 (accepted 6526, rejected 6527..6531) then overwrite 6527..6528 cleanly
    strata::kernels::kv_kvarn_append_steps(res.vram_p, res.gm, res.ks, res.vs, res.meta, res.pt,
                                           d_steps, strata::kernels::kStepCount, 6,
                                           d_k + 6526 * row_elems, d_v + 6526 * row_elems, k_bits, v_bits, s, nullptr);
    strata::kernels::kv_kvarn_append_steps(str.vram_p, str.gm, str.ks, str.vs, str.meta, str.pt,
                                           d_steps, strata::kernels::kStepCount, 6,
                                           d_k + 6526 * row_elems, d_v + 6526 * row_elems, k_bits, v_bits, s, nullptr,
                                           strata::kernels::kv_kvarn_ptrs(host_hp));

    // Compare qsa_decode_attn_step over 3 queries spanning > 1,024 distinct blocks (forces CLOCK eviction + re-fetch)
    std::vector<float> h_q(q_elems);
    for (auto& x : h_q) x = dist(rng);
    cudaMalloc(&d_q, (size_t) q_elems * sizeof(float));
    cudaMalloc(&d_o0, (size_t) q_elems * sizeof(float));
    cudaMalloc(&d_o1, (size_t) q_elems * sizeof(float));
    cudaMalloc(&d_scr, (size_t) strata::kernels::qsa_decode_attn_scratch_floats(cap, s) * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);

    strata::kernels::QsaAttnPools p0{}; p0.kvarn = res.desc; p0.page_table = res.pt;
    strata::kernels::QsaAttnPools p1{}; p1.kvarn = str.desc; p1.page_table = str.pt;
    float max_diff = 0.0f;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<int32_t> sel;
        // Mix sink (0..63), strided sealed blocks across 128..6400 (different windows per pass -> eviction), and tail
        for (int c = 0; c < 64; ++c) sel.push_back(c);
        const int base = 128 + pass * 1800;
        for (int c = base; c < std::min<int>(base + 1800, 6400); ++c) sel.push_back(c);
        for (int c = 6400; c < 6532 && (int) sel.size() < cap; ++c) sel.push_back(c);
        int32_t qs[strata::kernels::kStepCount] = {6531, 6532, 6532 / 4, (int32_t) sel.size()};
        cudaMemcpy(d_ids, sel.data(), sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_qstep, qs, sizeof(qs), cudaMemcpyHostToDevice);
        strata::kernels::kv_stream_resolve_kvarn(map, str.vram_hp, host_hp, d_ids, d_qstep, 1, cap, s, nullptr);
        strata::kernels::qsa_decode_attn_step(d_q, p0, d_ids, d_qstep, cap, s, d_scr, d_o0, nullptr);
        strata::kernels::qsa_decode_attn_step(d_q, p1, d_ids, d_qstep, cap, s, d_scr, d_o1, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> o0(q_elems), o1(q_elems);
        cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < q_elems; ++i) acc_abs_diff(max_diff, o0[i], o1[i]);
    }
    const strata::kernels::KvStreamCounters ctr = strata::kernels::kv_stream_counters(map);
    std::printf("  [streamed k%dv%d kv_mode=1 vs resident] max_abs=%.3g misses=%llu lookups=%llu overflow=%d\n",
                k_bits, v_bits, max_diff, (unsigned long long) ctr.misses, (unsigned long long) ctr.lookups, ctr.overflow ? 1 : 0);
    const bool ok = (max_diff == 0.0f) && (ctr.misses > 0) && !ctr.overflow;

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_scr);
    cudaFree(d_steps); cudaFree(d_ids); cudaFree(d_qstep);
    cudaFree(stg_hp.k_kvarn); cudaFree(stg_hp.v_kvarn); cudaFree(stg_hp.kvarn_tok_meta);
    cudaFree(map.slot_block); cudaFree(map.slot_stamp); cudaFree(map.slot_ref);
    cudaFree(map.miss_block); cudaFree(map.miss_slot); cudaFree(map.ctl);
    cudaFreeHost(h_base);
    free_arm(res); free_arm(str);
    return ok;
}

// Parity test of fast tensor-core prompt attention (qsa_prompt_attn_batch, KV_MODE=6) vs qsa_decode_attn_batch
// on random queries and selections spanning sink, sealed groups, and exact tail (resident and streamed KVarN pools).
bool check_prompt_attn_parity(int k_bits, int v_bits) {
    const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    const int64_t max_cells = 1024;
    const int64_t n_pages = max_cells / s.page_size;
    const int64_t n_q = 24;
    const int64_t cap = 512;
    const int row_elems = (int) (s.n_head_kv * s.head_dim);
    const int q_elems = (int) (s.n_head * s.head_dim);
    const uint64_t kb = strata::kernels::kv_kvarn_block_code_bytes(s, k_bits);
    const uint64_t vb = strata::kernels::kv_kvarn_block_code_bytes(s, v_bits);
    const uint64_t tmb = strata::kernels::kv_kvarn_block_tok_meta_bytes(s);
    const uint64_t gmb = strata::kernels::kv_kvarn_grp_meta_bytes(s, max_cells);
    const uint64_t stgb = strata::kernels::kv_kvarn_stage_elems(s) * sizeof(uint16_t);

    uint8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_tm = nullptr, *d_gm = nullptr, *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_meta = nullptr, *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;
    strata::kernels::KvarnAttnPool* d_desc = nullptr;
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_ref = nullptr, *d_got = nullptr, *d_scr = nullptr;

    cudaMalloc(&d_kc, (size_t) n_pages * kb);
    cudaMalloc(&d_vc, (size_t) n_pages * vb);
    cudaMalloc(&d_tm, (size_t) n_pages * tmb);
    cudaMalloc(&d_gm, (size_t) gmb);
    cudaMalloc(&d_ks, (size_t) stgb);
    cudaMalloc(&d_vs, (size_t) stgb);
    cudaMalloc(&d_meta, strata::kernels::KVARN_META_INTS * sizeof(int32_t));
    cudaMalloc(&d_pt, (size_t) n_pages * sizeof(int32_t));
    cudaMalloc(&d_desc, sizeof(strata::kernels::KvarnAttnPool));
    cudaMalloc(&d_ids, (size_t) n_q * (size_t) cap * sizeof(int32_t));
    cudaMalloc(&d_steps, (size_t) n_q * strata::kernels::kStepCount * sizeof(int32_t));
    cudaMalloc(&d_k, (size_t) max_cells * row_elems * sizeof(float));
    cudaMalloc(&d_v, (size_t) max_cells * row_elems * sizeof(float));
    cudaMalloc(&d_q, (size_t) n_q * q_elems * sizeof(float));
    cudaMalloc(&d_ref, (size_t) n_q * q_elems * sizeof(float));
    cudaMalloc(&d_got, (size_t) n_q * q_elems * sizeof(float));
    cudaMalloc(&d_scr, (size_t) n_q * (size_t) strata::kernels::qsa_decode_attn_scratch_floats(cap, s) * sizeof(float));

    // Permuted page table exercises non-identity physical block mapping as well as identity.
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int64_t i = 0; i < n_pages; ++i) h_pt[(size_t) i] = (int32_t) ((i * 37 + 11) % n_pages);
    cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    strata::kernels::kv_kvarn_rewind(d_meta, 0, nullptr);

    std::mt19937 rng(20261217u + (unsigned) (k_bits * 13 + v_bits));
    std::normal_distribution<float> dist(0.0f, 0.8f);
    std::vector<float> h_k((size_t) max_cells * row_elems), h_v((size_t) max_cells * row_elems);
    std::vector<float> h_q((size_t) n_q * q_elems);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);
    for (auto& x : h_q) x = dist(rng);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Populate 960 tokens -> group 0 exact sink, groups 1..5 sealed, groups 6..7 exact tail.
    strata::kernels::KvarnBlockPtrs vram{d_kc, d_vc, d_tm};
    strata::kernels::kv_kvarn_append_batch(vram, d_gm, d_ks, d_vs, d_meta, d_pt, 0, 960, d_k, d_v, k_bits, v_bits, s, nullptr);
    strata::kernels::KvarnAttnPool hd{};
    hd.k_kvarn = d_kc; hd.v_kvarn = d_vc; hd.kvarn_tok_meta = d_tm; hd.kvarn_grp_meta = d_gm;
    hd.k_kvarn_stage = d_ks; hd.v_kvarn_stage = d_vs; hd.kvarn_meta = d_meta;
    hd.k_bits = k_bits; hd.v_bits = v_bits; hd.n_head_kv = (uint8_t) s.n_head_kv; hd.page_size = (uint8_t) s.page_size;
    strata::kernels::kv_kvarn_write_desc(d_desc, hd, nullptr);

    // Unmap one sealed block (block 100, cells 400..403 in sealed group 3) to exercise page_table < 0 masking.
    h_pt[100] = -1;
    cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    std::vector<int32_t> h_ids((size_t) n_q * (size_t) cap, 0);
    std::vector<int32_t> h_steps((size_t) n_q * strata::kernels::kStepCount, 0);
    for (int64_t qi = 0; qi < n_q; ++qi) {
        const int w = 128 + (int) ((qi * 17) % (cap - 128));  // varied non-multiple-of-32 widths
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepPos] = 959;
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepNKv] = 960;
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepNBid] = 960 / 4;
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepWidth] = w;
        for (int j = 0; j < w; ++j)
            h_ids[(size_t) qi * (size_t) cap + (size_t) j] = (int32_t) (((j * 959) / std::max(1, w - 1)));
        // Inject both sentinel ids (-1) and an unmapped-page cell (401 -> page_table[100] == -1).
        h_ids[(size_t) qi * (size_t) cap + 3] = -1;
        h_ids[(size_t) qi * (size_t) cap + 5] = 401;
        h_ids[(size_t) qi * (size_t) cap + (w - 1)] = -1;
    }
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    strata::kernels::QsaAttnPools pools{};
    pools.kvarn = d_desc;
    pools.page_table = d_pt;
    strata::kernels::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_ref, n_q, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> ref((size_t) n_q * q_elems), got((size_t) n_q * q_elems);
    cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);

    auto run_arm = [&](int v3_mode, const char* expect_name) -> bool {
        strata::kernels::qsa_prompt_attn_set_kvarn_v3(v3_mode);
        cudaMemset(d_got, 0, got.size() * sizeof(float));
        const bool ran = strata::kernels::qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_got, n_q, nullptr);
        cudaDeviceSynchronize();
        const char* kname = strata::kernels::qsa_prompt_attn_last_kvarn_kernel();
        cudaMemcpy(got.data(), d_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0, max_abs = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = ref[i], b = got[i];
            dot += a * b; na += a * a; nb += b * b;
            acc_abs_diff_d(max_abs, a, b);
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const bool name_ok = std::strcmp(kname, expect_name) == 0;
        std::printf("  [prompt_attn k%dv%d %s vs decode_attn (masked)] ran=%d kernel=%s cos_sim=%.8f max_abs=%.4g\n",
                    k_bits, v_bits, expect_name, ran ? 1 : 0, kname, cos_sim, max_abs);
        return ran && name_ok && cos_sim > 0.99999 && max_abs < 5e-3;
    };

    bool all_ok = true;
    if (s.n_head / s.n_head_kv == 8) {
        all_ok &= run_arm(1, "kvarn_v3");
        all_ok &= run_arm(0, "mode6");
    } else {
        all_ok &= run_arm(0, "mode6");
    }
    strata::kernels::qsa_prompt_attn_set_kvarn_v3(-1);

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_tm); cudaFree(d_gm); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_meta); cudaFree(d_pt); cudaFree(d_desc); cudaFree(d_ids); cudaFree(d_steps);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_ref); cudaFree(d_got); cudaFree(d_scr);
    return all_ok;
}

// Verifies 1-launch multi-group batch sealing (aligned and non-128-aligned chunks) produces bit-identical sealed
// K/V codes, tok_meta, grp_meta, active FP16 stage slots, active kvarn_meta tags, and qsa_decode_attn_batch output
// vs 1-group-at-a-time appends AND vs independent kv_kvarn_quantize_group_raw sealing on group 7.
bool check_batch_seal_bit_exact(int k_bits, int v_bits) {
    const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    const int64_t max_cells = 2560;
    const int64_t n_pages = max_cells / s.page_size;
    const int64_t total_toks = 2113;   // crosses 16 complete groups + partial group 16
    const int row_elems = (int) (s.n_head_kv * s.head_dim);
    const int q_elems = (int) (s.n_head * s.head_dim);
    const uint64_t k_bytes = (uint64_t) n_pages * strata::kernels::kv_kvarn_block_code_bytes(s, k_bits);
    const uint64_t v_bytes = (uint64_t) n_pages * strata::kernels::kv_kvarn_block_code_bytes(s, v_bits);
    const uint64_t tm_bytes = (uint64_t) n_pages * strata::kernels::kv_kvarn_block_tok_meta_bytes(s);
    const uint64_t gm_bytes = strata::kernels::kv_kvarn_grp_meta_bytes(s, max_cells);
    const uint64_t stg_bytes = strata::kernels::kv_kvarn_stage_elems(s) * sizeof(uint16_t);

    struct Pool {
        uint8_t *kc = nullptr, *vc = nullptr;
        uint16_t *tm = nullptr, *gm = nullptr, *ks = nullptr, *vs = nullptr;
        int32_t *meta = nullptr;
        strata::kernels::KvarnAttnPool* desc = nullptr;
        strata::kernels::KvarnBlockPtrs ptrs;
    };
    auto make_pool = [&]() {
        Pool p;
        cudaMalloc(&p.kc, k_bytes); cudaMalloc(&p.vc, v_bytes);
        cudaMalloc(&p.tm, tm_bytes); cudaMalloc(&p.gm, gm_bytes);
        cudaMalloc(&p.ks, stg_bytes); cudaMalloc(&p.vs, stg_bytes);
        cudaMalloc(&p.meta, strata::kernels::KVARN_META_INTS * sizeof(int32_t));
        cudaMalloc(&p.desc, sizeof(strata::kernels::KvarnAttnPool));
        cudaMemset(p.kc, 0, k_bytes); cudaMemset(p.vc, 0, v_bytes);
        cudaMemset(p.tm, 0, tm_bytes); cudaMemset(p.gm, 0, gm_bytes);
        cudaMemset(p.ks, 0, stg_bytes); cudaMemset(p.vs, 0, stg_bytes);
        strata::kernels::kv_kvarn_rewind(p.meta, 0, nullptr);
        p.ptrs = strata::kernels::KvarnBlockPtrs{p.kc, p.vc, p.tm};
        strata::kernels::KvarnAttnPool hd{};
        hd.k_kvarn = p.kc; hd.v_kvarn = p.vc; hd.kvarn_tok_meta = p.tm; hd.kvarn_grp_meta = p.gm;
        hd.k_kvarn_stage = p.ks; hd.v_kvarn_stage = p.vs; hd.kvarn_meta = p.meta;
        hd.k_bits = (uint8_t) k_bits; hd.v_bits = (uint8_t) v_bits;
        hd.n_head_kv = (uint8_t) s.n_head_kv; hd.page_size = (uint8_t) s.page_size;
        strata::kernels::kv_kvarn_write_desc(p.desc, hd, nullptr);
        return p;
    };
    auto free_pool = [](Pool& p) {
        cudaFree(p.kc); cudaFree(p.vc); cudaFree(p.tm); cudaFree(p.gm);
        cudaFree(p.ks); cudaFree(p.vs); cudaFree(p.meta); cudaFree(p.desc);
    };

    Pool ref_p = make_pool(), bat_p = make_pool();
    int32_t *d_pt = nullptr, *d_ids = nullptr, *d_step = nullptr;
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int64_t i = 0; i < n_pages; ++i) h_pt[(size_t) i] = (int32_t) i;
    cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t));
    cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    std::mt19937 rng(20261218u + (unsigned) (k_bits * 7 + v_bits));
    std::normal_distribution<float> dist(0.0f, 0.9f);
    std::vector<float> h_k((size_t) total_toks * row_elems), h_v((size_t) total_toks * row_elems), h_q(q_elems);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);
    for (auto& x : h_q) x = dist(rng);
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o0 = nullptr, *d_o1 = nullptr, *d_scr = nullptr;
    cudaMalloc(&d_k, h_k.size() * sizeof(float)); cudaMalloc(&d_v, h_v.size() * sizeof(float));
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_o0, h_q.size() * sizeof(float)); cudaMalloc(&d_o1, h_q.size() * sizeof(float));
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Reference: 128-token single-group chunks (never seals > 1 group per call).
    for (int64_t p0 = 0; p0 < total_toks; p0 += 128) {
        const int64_t T = std::min<int64_t>(128, total_toks - p0);
        strata::kernels::kv_kvarn_append_batch(ref_p.ptrs, ref_p.gm, ref_p.ks, ref_p.vs, ref_p.meta, d_pt,
                                               p0, T, d_k + p0 * row_elems, d_v + p0 * row_elems, k_bits, v_bits, s, nullptr);
    }
    // Candidate: multi-group chunks with non-128-aligned boundaries (0..300, 300..2100, 2100..2113).
    const int64_t cuts[] = {0, 300, 2100, total_toks};
    for (int ci = 0; ci < 3; ++ci) {
        const int64_t p0 = cuts[ci], T = cuts[ci + 1] - cuts[ci];
        strata::kernels::kv_kvarn_append_batch(bat_p.ptrs, bat_p.gm, bat_p.ks, bat_p.vs, bat_p.meta, d_pt,
                                               p0, T, d_k + p0 * row_elems, d_v + p0 * row_elems, k_bits, v_bits, s, nullptr);
    }
    cudaDeviceSynchronize();

    auto bytes_eq = [](const void* d0, const void* d1, size_t n) -> bool {
        std::vector<uint8_t> a(n), b(n);
        cudaMemcpy(a.data(), d0, n, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d1, n, cudaMemcpyDeviceToHost);
        return std::memcmp(a.data(), b.data(), n) == 0;
    };
    const bool sealed_eq = bytes_eq(ref_p.kc, bat_p.kc, k_bytes) && bytes_eq(ref_p.vc, bat_p.vc, v_bytes) &&
                           bytes_eq(ref_p.tm, bat_p.tm, tm_bytes) && bytes_eq(ref_p.gm, bat_p.gm, gm_bytes);

    // Check active FP16 stage slots (sink slot 0, previous full tail group 15, current partial tail group 16)
    // and active kvarn_meta tags ([0], [slot(15)], [slot(16)]).
    const int last_g = (int) ((total_toks - 1) >> 7);   // 16
    const int prev_g = last_g - 1;                      // 15
    auto slot_of = [](int g) { return g == 0 ? 0 : (1 + ((g - 1) % 3)); };
    const size_t slot_b = (size_t) kG * (size_t) row_elems * sizeof(uint16_t);
    const size_t tail_part_b = (size_t) (total_toks - (int64_t) last_g * kG) * (size_t) row_elems * sizeof(uint16_t);
    const bool stage_eq =
        bytes_eq(ref_p.ks, bat_p.ks, slot_b) && bytes_eq(ref_p.vs, bat_p.vs, slot_b) &&
        bytes_eq(ref_p.ks + (size_t) slot_of(prev_g) * (size_t) kG * (size_t) row_elems,
                 bat_p.ks + (size_t) slot_of(prev_g) * (size_t) kG * (size_t) row_elems, slot_b) &&
        bytes_eq(ref_p.vs + (size_t) slot_of(prev_g) * (size_t) kG * (size_t) row_elems,
                 bat_p.vs + (size_t) slot_of(prev_g) * (size_t) kG * (size_t) row_elems, slot_b) &&
        bytes_eq(ref_p.ks + (size_t) slot_of(last_g) * (size_t) kG * (size_t) row_elems,
                 bat_p.ks + (size_t) slot_of(last_g) * (size_t) kG * (size_t) row_elems, tail_part_b) &&
        bytes_eq(ref_p.vs + (size_t) slot_of(last_g) * (size_t) kG * (size_t) row_elems,
                 bat_p.vs + (size_t) slot_of(last_g) * (size_t) kG * (size_t) row_elems, tail_part_b);
    int32_t m_ref[strata::kernels::KVARN_META_INTS] = {}, m_bat[strata::kernels::KVARN_META_INTS] = {};
    cudaMemcpy(m_ref, ref_p.meta, sizeof(m_ref), cudaMemcpyDeviceToHost);
    cudaMemcpy(m_bat, bat_p.meta, sizeof(m_bat), cudaMemcpyDeviceToHost);
    const bool tags_eq = (m_ref[0] == last_g && m_bat[0] == last_g) &&
                         (m_ref[slot_of(prev_g)] == prev_g && m_bat[slot_of(prev_g)] == prev_g) &&
                         (m_ref[slot_of(last_g)] == last_g && m_bat[slot_of(last_g)] == last_g);

    // Independent check vs kv_kvarn_quantize_group_raw on sealed group 7 (not a self-comparison).
    const int g_chk = 7;
    const size_t blk_per_g = (size_t) (kG / s.page_size);
    const size_t gk_b = blk_per_g * (size_t) strata::kernels::kv_kvarn_block_code_bytes(s, k_bits);
    const size_t gv_b = blk_per_g * (size_t) strata::kernels::kv_kvarn_block_code_bytes(s, v_bits);
    const size_t gtm_b = blk_per_g * (size_t) strata::kernels::kv_kvarn_block_tok_meta_bytes(s);
    const size_t ggm_b = (size_t) strata::kernels::kv_kvarn_grp_meta_bytes(s, kG);
    std::vector<uint16_t> h_kf16((size_t) kG * (size_t) row_elems), h_vf16((size_t) kG * (size_t) row_elems);
    for (size_t i = 0; i < h_kf16.size(); ++i) {
        h_kf16[i] = f32_to_f16(h_k[(size_t) g_chk * (size_t) kG * (size_t) row_elems + i]);
        h_vf16[i] = f32_to_f16(h_v[(size_t) g_chk * (size_t) kG * (size_t) row_elems + i]);
    }
    uint16_t *d_kf16 = nullptr, *d_vf16 = nullptr, *d_rtm = nullptr, *d_rgm = nullptr;
    uint8_t *d_rk = nullptr, *d_rv = nullptr;
    cudaMalloc(&d_kf16, slot_b); cudaMalloc(&d_vf16, slot_b);
    cudaMalloc(&d_rk, gk_b); cudaMalloc(&d_rv, gv_b); cudaMalloc(&d_rtm, gtm_b); cudaMalloc(&d_rgm, ggm_b);
    cudaMemset(d_rk, 0, gk_b); cudaMemset(d_rv, 0, gv_b); cudaMemset(d_rtm, 0, gtm_b); cudaMemset(d_rgm, 0, ggm_b);
    cudaMemcpy(d_kf16, h_kf16.data(), slot_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vf16, h_vf16.data(), slot_b, cudaMemcpyHostToDevice);
    strata::kernels::kv_kvarn_quantize_group_raw(d_kf16, d_rk, d_rtm, d_rgm, false, k_bits, (int) s.n_head_kv, (int) s.head_dim, nullptr);
    strata::kernels::kv_kvarn_quantize_group_raw(d_vf16, d_rv, d_rtm, d_rgm, true,  v_bits, (int) s.n_head_kv, (int) s.head_dim, nullptr);
    cudaDeviceSynchronize();
    const bool raw_eq = bytes_eq(d_rk, bat_p.kc + (size_t) g_chk * gk_b, gk_b) &&
                        bytes_eq(d_rv, bat_p.vc + (size_t) g_chk * gv_b, gv_b) &&
                        bytes_eq(d_rtm, bat_p.tm + (size_t) g_chk * (gtm_b / sizeof(uint16_t)), gtm_b) &&
                        bytes_eq(d_rgm, bat_p.gm + (size_t) g_chk * (ggm_b / sizeof(uint16_t)), ggm_b);
    cudaFree(d_kf16); cudaFree(d_vf16); cudaFree(d_rk); cudaFree(d_rv); cudaFree(d_rtm); cudaFree(d_rgm);
    const bool exact_bytes = sealed_eq && stage_eq && tags_eq && raw_eq;

    const int64_t cap = 512;
    std::vector<int32_t> h_ids((size_t) cap);
    for (int64_t j = 0; j < cap; ++j) h_ids[(size_t) j] = (int32_t) ((j * (total_toks - 1)) / (cap - 1));
    int32_t h_st[strata::kernels::kStepCount] = {(int32_t) (total_toks - 1), (int32_t) total_toks, (int32_t) (total_toks / 4), (int32_t) cap};
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_step, sizeof(h_st));
    cudaMalloc(&d_scr, (size_t) strata::kernels::qsa_decode_attn_scratch_floats(cap, s) * sizeof(float));
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step, h_st, sizeof(h_st), cudaMemcpyHostToDevice);

    strata::kernels::QsaAttnPools p0{}; p0.kvarn = ref_p.desc; p0.page_table = d_pt;
    strata::kernels::QsaAttnPools p1{}; p1.kvarn = bat_p.desc; p1.page_table = d_pt;
    strata::kernels::qsa_decode_attn_step(d_q, p0, d_ids, d_step, cap, s, d_scr, d_o0, nullptr);
    strata::kernels::qsa_decode_attn_step(d_q, p1, d_ids, d_step, cap, s, d_scr, d_o1, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> o0(q_elems), o1(q_elems);
    cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_diff = 0.0f;
    for (int i = 0; i < q_elems; ++i) acc_abs_diff(max_diff, o0[i], o1[i]);
    std::printf("  [batch_seal k%dv%d bit-exact] sealed=%d stage=%d tags=%d raw_g7=%d attn_max_abs=%.3g\n",
                k_bits, v_bits, sealed_eq ? 1 : 0, stage_eq ? 1 : 0, tags_eq ? 1 : 0, raw_eq ? 1 : 0, max_diff);

    cudaFree(d_pt); cudaFree(d_ids); cudaFree(d_step); cudaFree(d_scr);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o0); cudaFree(d_o1);
    free_pool(ref_p); free_pool(bat_p);
    return exact_bytes && max_diff == 0.0f;
}

// Batched multi-slot decode (qsa_decode_attn_slots, qsa_decode_attn_batch_rows, kv_stream_resolve_groups,
// plus per-slot B1 cross-boundary MTP rollback) compared bit-for-bit against independent single-chat decode.
bool check_batched_slots_parity(int k_bits, int v_bits) {
    using namespace strata::kernels;
    const QsaShapes s = qsa_real_shapes();
    constexpr int kNSlots = 3;
    constexpr int64_t kMaxCells = 5120;
    constexpr int64_t kResCells = 4096;   // kv_mode=1: 1024 resident slots < 1280 logical pages
    const int64_t n_pages = (kMaxCells + s.page_size - 1) / s.page_size;
    const int64_t n_res_slots = (kResCells + s.page_size - 1) / s.page_size;
    const int64_t cap = 512;
    const int64_t slot_lens[kNSlots] = {260, 390, 515};   // spans sink, sealed groups, and active tail
    const int64_t k_blk_b = (int64_t) kv_kvarn_block_code_bytes(s, k_bits);
    const int64_t v_blk_b = (int64_t) kv_kvarn_block_code_bytes(s, v_bits);
    const int64_t tm_blk_b = (int64_t) kv_kvarn_block_tok_meta_bytes(s);
    const int64_t gm_b = (int64_t) kv_kvarn_grp_meta_bytes(s, kMaxCells);
    const int64_t stg_e = (int64_t) kv_kvarn_stage_elems(s);

    std::mt19937 rng(20261216 + k_bits * 17 + v_bits * 31);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    struct SlotBuf {
        uint8_t *d_k = nullptr, *d_v = nullptr;
        uint16_t *d_tm = nullptr, *d_gm = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        int32_t *d_meta = nullptr, *d_pt = nullptr, *d_sb = nullptr, *d_ss = nullptr, *d_sr = nullptr;
        int32_t *d_mb = nullptr, *d_ms = nullptr, *d_ctl = nullptr;
        KvarnAttnPool* d_desc = nullptr;
        uint8_t *h_k = nullptr, *h_v = nullptr;
        uint16_t* h_tm = nullptr;
        KvHostPools vram_hp{}, host_hp{};
        KvStreamMap map{};
        QsaAttnPools pools{};
    };
    SlotBuf sb[kNSlots]{};
    for (int b = 0; b < kNSlots; ++b) {
        auto& x = sb[b];
        cudaMalloc(&x.d_k, (size_t) n_res_slots * (size_t) k_blk_b);
        cudaMalloc(&x.d_v, (size_t) n_res_slots * (size_t) v_blk_b);
        cudaMalloc(&x.d_tm, (size_t) n_res_slots * (size_t) tm_blk_b);
        cudaMalloc(&x.d_gm, (size_t) gm_b);
        cudaMalloc(&x.d_ks, (size_t) stg_e * sizeof(uint16_t));
        cudaMalloc(&x.d_vs, (size_t) stg_e * sizeof(uint16_t));
        cudaMalloc(&x.d_meta, (size_t) KVARN_META_INTS * sizeof(int32_t));
        cudaMalloc(&x.d_desc, sizeof(KvarnAttnPool));
        cudaMalloc(&x.d_pt, (size_t) n_pages * sizeof(int32_t));
        cudaMalloc(&x.d_sb, (size_t) n_res_slots * sizeof(int32_t));
        cudaMalloc(&x.d_ss, (size_t) n_res_slots * sizeof(int32_t));
        cudaMalloc(&x.d_sr, (size_t) n_res_slots * sizeof(int32_t));
        cudaMalloc(&x.d_mb, (size_t) n_res_slots * sizeof(int32_t));
        cudaMalloc(&x.d_ms, (size_t) n_res_slots * sizeof(int32_t));
        cudaMalloc(&x.d_ctl, (size_t) kKvCtlInts * sizeof(int32_t));
        cudaHostAlloc(&x.h_k, (size_t) n_pages * (size_t) k_blk_b, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&x.h_v, (size_t) n_pages * (size_t) v_blk_b, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&x.h_tm, (size_t) n_pages * (size_t) tm_blk_b, cudaHostAllocMapped | cudaHostAllocPortable);
        std::memset(x.h_k, 0, (size_t) n_pages * (size_t) k_blk_b);
        std::memset(x.h_v, 0, (size_t) n_pages * (size_t) v_blk_b);
        std::memset(x.h_tm, 0, (size_t) n_pages * (size_t) tm_blk_b);
        uint8_t *hk_d = nullptr, *hv_d = nullptr; uint16_t* htm_d = nullptr;
        cudaHostGetDevicePointer(&hk_d, x.h_k, 0);
        cudaHostGetDevicePointer(&hv_d, x.h_v, 0);
        cudaHostGetDevicePointer(&htm_d, x.h_tm, 0);
        x.vram_hp.k_kvarn = x.d_k; x.vram_hp.v_kvarn = x.d_v; x.vram_hp.kvarn_tok_meta = x.d_tm;
        x.vram_hp.kvarn_k_bits = (uint8_t) k_bits; x.vram_hp.kvarn_v_bits = (uint8_t) v_bits;
        x.host_hp.k_kvarn = hk_d; x.host_hp.v_kvarn = hv_d; x.host_hp.kvarn_tok_meta = htm_d;
        x.host_hp.kvarn_k_bits = (uint8_t) k_bits; x.host_hp.kvarn_v_bits = (uint8_t) v_bits;
        x.map.page_table = x.d_pt; x.map.slot_block = x.d_sb; x.map.slot_stamp = x.d_ss;
        x.map.slot_ref = x.d_sr; x.map.miss_block = x.d_mb; x.map.miss_slot = x.d_ms;
        x.map.ctl = x.d_ctl; x.map.n_blocks = n_pages; x.map.n_slots = n_res_slots;
        kv_stream_reset(x.map, nullptr);
        KvarnAttnPool hd{};
        hd.k_kvarn = x.d_k; hd.v_kvarn = x.d_v; hd.kvarn_tok_meta = x.d_tm;
        hd.kvarn_grp_meta = x.d_gm; hd.k_kvarn_stage = x.d_ks; hd.v_kvarn_stage = x.d_vs;
        hd.kvarn_meta = x.d_meta; hd.k_bits = (uint8_t) k_bits; hd.v_bits = (uint8_t) v_bits;
        hd.n_head_kv = (uint8_t) s.n_head_kv; hd.page_size = (uint8_t) s.page_size;
        cudaMemcpy(x.d_desc, &hd, sizeof(hd), cudaMemcpyHostToDevice);
        kv_kvarn_rewind(x.d_meta, 0, nullptr);
        x.pools.page_table = x.d_pt;
        x.pools.kvarn = x.d_desc;

        // Populate slot b: append up to slot_lens[b], then simulate a cross-boundary draft + rollback on slot 1.
        const int64_t len = slot_lens[b];
        std::vector<float> hk((size_t) len * (size_t) s.n_head_kv * (size_t) s.head_dim);
        std::vector<float> hv((size_t) len * (size_t) s.n_head_kv * (size_t) s.head_dim);
        for (float& v : hk) v = dist(rng);
        for (float& v : hv) v = dist(rng);
        float *dk = nullptr, *dv = nullptr;
        cudaMalloc(&dk, hk.size() * sizeof(float));
        cudaMalloc(&dv, hv.size() * sizeof(float));
        cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice);
        KvarnBlockPtrs vram_p{x.d_k, x.d_v, x.d_tm};
        KvarnBlockPtrs host_p{hk_d, hv_d, htm_d};
        if (b == 1) {
            // Populate 0..382 (group 2 unsealed), poison 383..386 across the 384 boundary (sealing poisoned group 2),
            // then roll back to 383 and commit clean 383..389 (re-sealing clean group 2 + overwriting group 3).
            kv_kvarn_append_batch(vram_p, x.d_gm, x.d_ks, x.d_vs, x.d_meta, x.d_pt, 0, 383, dk, dv,
                                  k_bits, v_bits, s, nullptr, host_p);
            std::vector<float> junk((size_t) 4 * (size_t) s.n_head_kv * (size_t) s.head_dim, 99.0f);
            float* dj = nullptr;
            cudaMalloc(&dj, junk.size() * sizeof(float));
            cudaMemcpy(dj, junk.data(), junk.size() * sizeof(float), cudaMemcpyHostToDevice);
            kv_kvarn_append_batch(vram_p, x.d_gm, x.d_ks, x.d_vs, x.d_meta, x.d_pt, 383, 4, dj, dj,
                                  k_bits, v_bits, s, nullptr, host_p);
            cudaFree(dj);
            kv_kvarn_append_batch(vram_p, x.d_gm, x.d_ks, x.d_vs, x.d_meta, x.d_pt, 383, len - 383,
                                  dk + (size_t) 383 * (size_t) s.n_head_kv * (size_t) s.head_dim,
                                  dv + (size_t) 383 * (size_t) s.n_head_kv * (size_t) s.head_dim,
                                  k_bits, v_bits, s, nullptr, host_p);
        } else {
            kv_kvarn_append_batch(vram_p, x.d_gm, x.d_ks, x.d_vs, x.d_meta, x.d_pt, 0, len, dk, dv,
                                  k_bits, v_bits, s, nullptr, host_p);
        }
        cudaDeviceSynchronize();
        cudaFree(dk); cudaFree(dv);
        kv_stream_reset(x.map, nullptr);   // force cold resolve from pinned host copy
    }

    // Build 3 queries (one per slot) selecting a mix of sink, sealed, and active-tail cells.
    std::vector<float> h_q((size_t) kNSlots * (size_t) s.n_head * (size_t) s.head_dim);
    for (float& v : h_q) v = dist(rng);
    std::vector<int32_t> h_ids((size_t) kNSlots * (size_t) cap, -1);
    std::vector<int32_t> h_steps((size_t) kNSlots * (size_t) kStepCount, 0);
    for (int b = 0; b < kNSlots; ++b) {
        const int32_t w = (int32_t) std::min<int64_t>(cap, slot_lens[b]);
        for (int32_t j = 0; j < w; ++j) h_ids[(size_t) b * (size_t) cap + (size_t) j] = (int32_t) (slot_lens[b] - w + j);
        h_steps[(size_t) b * (size_t) kStepCount + kStepWidth] = w;
    }
    float *d_q = nullptr, *d_scr = nullptr, *d_solo = nullptr, *d_slots = nullptr, *d_rows = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr;
    const size_t scr_f = (size_t) qsa_decode_attn_scratch_floats(cap, s);
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t));
    cudaMalloc(&d_scr, (size_t) kNSlots * scr_f * sizeof(float));
    cudaMalloc(&d_solo, h_q.size() * sizeof(float));
    cudaMalloc(&d_slots, h_q.size() * sizeof(float));
    cudaMalloc(&d_rows, h_q.size() * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Reference: independent single-chat resolve + qsa_decode_attn_batch per slot
    for (int b = 0; b < kNSlots; ++b) {
        kv_stream_resolve_kvarn(sb[b].map, sb[b].vram_hp, sb[b].host_hp,
                                d_ids + (size_t) b * (size_t) cap, d_steps + (size_t) b * (size_t) kStepCount,
                                1, cap, s, nullptr);
        qsa_decode_attn_batch(d_q + (size_t) b * (size_t) s.n_head * (size_t) s.head_dim, sb[b].pools,
                              d_ids + (size_t) b * (size_t) cap, d_steps + (size_t) b * (size_t) kStepCount,
                              cap, s, d_scr + (size_t) b * scr_f,
                              d_solo + (size_t) b * (size_t) s.n_head * (size_t) s.head_dim, 1, nullptr);
    }
    cudaDeviceSynchronize();
    for (int b = 0; b < kNSlots; ++b) kv_stream_reset(sb[b].map, nullptr);   // cold reset before grouped resolve

    // Batched: one-launch kv_stream_resolve_groups + qsa_decode_attn_slots + qsa_decode_attn_batch_rows
    KvResolveGroups rg{};
    rg.ng = kNSlots;
    QsaAttnSlotPools sp{};
    QsaAttnPoolsRows pr{};
    pr.n = kNSlots;
    for (int b = 0; b < kNSlots; ++b) {
        rg.map[b] = sb[b].map;
        rg.slots[b] = sb[b].pools;
        rg.host[b] = sb[b].host_hp;
        rg.vram_kvarn[b] = sb[b].vram_hp;
        rg.fmt[b] = kKvKvarn;
        rg.first[b] = b;
        rg.ntok[b] = 1;
        sp.p[b] = sb[b].pools;
        pr.p[b] = sb[b].pools;
    }
    kv_stream_resolve_groups(rg, d_ids, d_steps, cap, s, nullptr);
    const bool slots_ok = qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_slots, kNSlots, nullptr);
    qsa_decode_attn_batch_rows(d_q, pr, d_ids, d_steps, cap, s, d_scr, d_rows, kNSlots, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> o_solo(h_q.size()), o_slots(h_q.size()), o_rows(h_q.size());
    cudaMemcpy(o_solo.data(), d_solo, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_slots.data(), d_slots, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_rows.data(), d_rows, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_slots = 0.0f, max_rows = 0.0f;
    for (size_t i = 0; i < o_solo.size(); ++i) {
        acc_abs_diff(max_slots, o_solo[i], o_slots[i]);
        acc_abs_diff(max_rows, o_solo[i], o_rows[i]);
    }

    // Also verify kv_kvarn_append_groups unsealed stage writes across 3 slots match per-slot kv_kvarn_append_steps
    // bit-for-bit on decoded output (boundary-completing and boundary-crossing seals are checked separately below).
    const int total_step_toks = kNSlots * 2;
    std::vector<int32_t> h_app_steps((size_t) total_step_toks * (size_t) kStepCount, 0);
    std::vector<float> h_app_k((size_t) total_step_toks * (size_t) s.n_head_kv * (size_t) s.head_dim);
    std::vector<float> h_app_v(h_app_k.size());
    for (float& x : h_app_k) x = dist(rng);
    for (float& x : h_app_v) x = dist(rng);
    for (int b = 0; b < kNSlots; ++b) {
        for (int j = 0; j < 2; ++j) {
            const int r = b * 2 + j;
            h_app_steps[(size_t) r * (size_t) kStepCount + kStepPos] = (int32_t) (slot_lens[b] + j);
            h_app_steps[(size_t) r * (size_t) kStepCount + kStepWidth] = (int32_t) std::min<int64_t>(cap, slot_lens[b] + j + 1);
        }
    }
    int32_t* d_app_steps = nullptr;
    float *d_app_k = nullptr, *d_app_v = nullptr;
    cudaMalloc(&d_app_steps, h_app_steps.size() * sizeof(int32_t));
    cudaMalloc(&d_app_k, h_app_k.size() * sizeof(float));
    cudaMalloc(&d_app_v, h_app_v.size() * sizeof(float));
    cudaMemcpy(d_app_steps, h_app_steps.data(), h_app_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_app_k, h_app_k.data(), h_app_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_app_v, h_app_v.data(), h_app_v.size() * sizeof(float), cudaMemcpyHostToDevice);
    KvKvarnAppendGroups kg{};
    kg.ng = kNSlots;
    for (int b = 0; b < kNSlots; ++b) {
        auto& gr = kg.group[b];
        gr.vram = KvarnBlockPtrs{sb[b].d_k, sb[b].d_v, sb[b].d_tm};
        gr.host = KvarnBlockPtrs{sb[b].host_hp.k_kvarn, sb[b].host_hp.v_kvarn, sb[b].host_hp.kvarn_tok_meta};
        gr.grp_meta = sb[b].d_gm;
        gr.k_stage = sb[b].d_ks;
        gr.v_stage = sb[b].d_vs;
        gr.kvarn_meta = sb[b].d_meta;
        gr.page_table = sb[b].d_pt;
        gr.first = b * 2;
        gr.ntok = 2;
        gr.k_bits = (uint8_t) k_bits;
        gr.v_bits = (uint8_t) v_bits;
    }
    kv_kvarn_append_groups(kg, d_app_steps, kStepCount, d_app_k, d_app_v, total_step_toks, s, nullptr);
    for (int b = 0; b < kNSlots; ++b) {
        const int32_t w = (int32_t) std::min<int64_t>(cap, slot_lens[b] + 2);
        for (int32_t j = 0; j < w; ++j) h_ids[(size_t) b * (size_t) cap + (size_t) j] = (int32_t) (slot_lens[b] + 2 - w + j);
        h_steps[(size_t) b * (size_t) kStepCount + kStepWidth] = w;
    }
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    kv_stream_resolve_groups(rg, d_ids, d_steps, cap, s, nullptr);
    qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_slots, kNSlots, nullptr);
    // Re-append the exact same tokens per-slot via kv_kvarn_append_steps (idempotent at same positions) and compare.
    for (int b = 0; b < kNSlots; ++b) {
        kv_kvarn_append_steps(kg.group[b].vram, kg.group[b].grp_meta, kg.group[b].k_stage, kg.group[b].v_stage,
                              kg.group[b].kvarn_meta, kg.group[b].page_table,
                              d_app_steps + (size_t) b * 2 * (size_t) kStepCount, kStepCount, 2,
                              d_app_k + (size_t) b * 2 * (size_t) s.n_head_kv * (size_t) s.head_dim,
                              d_app_v + (size_t) b * 2 * (size_t) s.n_head_kv * (size_t) s.head_dim,
                              k_bits, v_bits, s, nullptr, kg.group[b].host);
    }
    qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_rows, kNSlots, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> o_grp(h_q.size()), o_step(h_q.size());
    cudaMemcpy(o_grp.data(), d_slots, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_step.data(), d_rows, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_grp = 0.0f;
    for (size_t i = 0; i < o_grp.size(); ++i) acc_abs_diff(max_grp, o_grp[i], o_step[i]);
    cudaFree(d_app_steps); cudaFree(d_app_k); cudaFree(d_app_v);

    std::printf("  [batch_slots k%dv%d] slots_ok=%d max_diff_slots=%.3g max_diff_rows=%.3g max_diff_grp_append=%.3g\n",
                k_bits, v_bits, slots_ok ? 1 : 0, max_slots, max_rows, max_grp);

    cudaFree(d_q); cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_scr);
    cudaFree(d_solo); cudaFree(d_slots); cudaFree(d_rows);
    for (int b = 0; b < kNSlots; ++b) {
        auto& x = sb[b];
        cudaFree(x.d_k); cudaFree(x.d_v); cudaFree(x.d_tm); cudaFree(x.d_gm);
        cudaFree(x.d_ks); cudaFree(x.d_vs); cudaFree(x.d_meta); cudaFree(x.d_desc);
        cudaFree(x.d_pt); cudaFree(x.d_sb); cudaFree(x.d_ss); cudaFree(x.d_sr);
        cudaFree(x.d_mb); cudaFree(x.d_ms); cudaFree(x.d_ctl);
        cudaFreeHost(x.h_k); cudaFreeHost(x.h_v); cudaFreeHost(x.h_tm);
    }
    return slots_ok && max_slots == 0.0f && max_rows == 0.0f && max_grp == 0.0f;
}

// F3: pin single-round FP32->FP16 K/V decode in the prompt kernel bit-for-bit against decode reference
// across every quantized code 0..(1<<bits)-1 at multiple scales/zero-points/other factors for 4/5/6 bits.
bool check_prompt_decode_bit_exact() {
    using namespace strata::kernels;
    constexpr int kSlice = KVARN_RECORD_DIM;   // 128
    const float k_oths[4] = {1.0f, 0.375f, 3.125f, 0.015625f};
    const float v_scs[4]  = {0.0625f, 0.137f, 0.0078125f, 1.25f};
    const float v_zps[4]  = {-1.5f, -0.333f, 0.0f, -19.75f};
    int total_checks = 0, mismatches = 0;

    uint8_t* d_codes = nullptr;
    uint16_t *d_gm = nullptr, *d_tm = nullptr, *d_out16 = nullptr;
    float* d_ref32 = nullptr;
    cudaMalloc(&d_codes, (size_t) KVARN_GROUP * 96);
    cudaMalloc(&d_gm, (size_t) (3 * kSlice) * sizeof(uint16_t));
    cudaMalloc(&d_tm, (size_t) KVARN_GROUP * 4 * sizeof(uint16_t));
    cudaMalloc(&d_out16, (size_t) kSlice * sizeof(uint16_t));
    cudaMalloc(&d_ref32, (size_t) KVARN_GROUP * (size_t) kSlice * sizeof(float));
    cudaMemset(d_codes, 0, (size_t) KVARN_GROUP * 96);
    cudaMemset(d_tm, 0, (size_t) KVARN_GROUP * 4 * sizeof(uint16_t));

    for (int bits : {4, 5, 6}) {
        const int n_codes = 1 << bits;
        const int sb = kv_kvarn_slice_bytes(bits);
        std::vector<uint8_t> h_codes((size_t) sb, 0);
        for (int d = 0; d < kSlice; ++d) {
            const uint32_t q = (uint32_t) (d % n_codes);
            const int bpos = d * bits;
            const int by = bpos >> 3, bo = bpos & 7;
            h_codes[(size_t) by] |= (uint8_t) ((q << bo) & 0xFFu);
            if (bo + bits > 8) h_codes[(size_t) (by + 1)] |= (uint8_t) (q >> (8 - bo));
        }
        cudaMemcpy(d_codes, h_codes.data(), (size_t) sb, cudaMemcpyHostToDevice);

        for (int r = 0; r < 4; ++r) {
            std::vector<uint16_t> h_gm(3 * kSlice, 0);
            for (int d = 0; d < kSlice; ++d) {
                const float ks = v_scs[(d + r) & 3] * (1.0f + 0.01f * (float) (d & 7));
                const float kz = v_zps[(d * 3 + r) & 3] + 0.03f * (float) ((d & 15) - 8);
                const float vo = k_oths[(d + r) & 3] * (0.5f + 0.05f * (float) (d & 7));
                h_gm[(size_t) d] = f32_to_f16(ks);
                h_gm[(size_t) (kSlice + d)] = f32_to_f16(kz);
                h_gm[(size_t) (2 * kSlice + d)] = f32_to_f16(vo);
            }
            const uint16_t h_ko = f32_to_f16(k_oths[r]);
            const uint16_t h_vs = f32_to_f16(v_scs[r]);
            const uint16_t h_vz = f32_to_f16(v_zps[r]);
            const uint16_t h_tm0[4] = {h_ko, 0, h_vs, h_vz};
            const float ko_f = f16_to_f32(h_ko), vs_f = f16_to_f32(h_vs), vz_f = f16_to_f32(h_vz);
            cudaMemcpy(d_gm, h_gm.data(), h_gm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tm, h_tm0, sizeof(h_tm0), cudaMemcpyHostToDevice);

            for (bool is_v : {false, true}) {
                qsa_prompt_attn_kvarn_decode_slice_test(d_codes, d_gm, ko_f, vs_f, vz_f, is_v, bits, d_out16, nullptr);
                kv_kvarn_dequantize_group_raw(d_codes, d_tm, d_gm, d_ref32, is_v, bits, 1, kSlice, nullptr);
                cudaDeviceSynchronize();
                std::vector<uint16_t> got16(kSlice);
                std::vector<float> ref32(kSlice);
                cudaMemcpy(got16.data(), d_out16, (size_t) kSlice * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref32.data(), d_ref32, (size_t) kSlice * sizeof(float), cudaMemcpyDeviceToHost);
                for (int d = 0; d < kSlice; ++d) {
                    ++total_checks;
                    if (got16[(size_t) d] != f32_to_f16(ref32[(size_t) d])) ++mismatches;
                }
            }
        }
    }
    cudaFree(d_codes); cudaFree(d_gm); cudaFree(d_tm); cudaFree(d_out16); cudaFree(d_ref32);
    std::printf("  [prompt_decode bit-exact F3] checked=%d mismatches=%d\n", total_checks, mismatches);
    return mismatches == 0;
}

// Verify all pre75 kv_mode=4 decode-attention kernels (single query, slots, slots64, rows) are bit-identical
// against the plain kv_mode=4 kernels at k5v5, k6v5 and k5v6, with exact sink, sealed groups, exact FP16 tail, and masked -1 cells.
bool check_pre75_kvarn_parity(int k_bits, int v_bits) {
    using namespace strata::kernels;
    const QsaShapes s = qsa_real_shapes();
    constexpr int kNSlots = 3;
    constexpr int kSlots64Q = 12;   // > kLegacyAttnSlots (8) -> exercises attn_chunk_slots64_pre75_kernel<4,2,false>
    const int kRowsQ = std::min(6, kAttnRowsMax);
    constexpr int64_t kMaxCells = 1024;
    const int64_t n_pages = (kMaxCells + s.page_size - 1) / s.page_size;
    const int64_t cap = 512;
    const int64_t slot_lens[kNSlots] = {260, 390, 515};
    const int64_t k_blk_b = (int64_t) kv_kvarn_block_code_bytes(s, k_bits);
    const int64_t v_blk_b = (int64_t) kv_kvarn_block_code_bytes(s, v_bits);
    const int64_t tm_blk_b = (int64_t) kv_kvarn_block_tok_meta_bytes(s);
    const int64_t gm_b = (int64_t) kv_kvarn_grp_meta_bytes(s, kMaxCells);
    const int64_t stg_e = (int64_t) kv_kvarn_stage_elems(s);

    std::mt19937 rng(20261217 + k_bits * 29 + v_bits * 41);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    struct SlotState {
        uint8_t *d_k = nullptr, *d_v = nullptr;
        uint16_t *d_tm = nullptr, *d_gm = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        int32_t *d_meta = nullptr, *d_pt = nullptr;
        KvarnAttnPool* d_desc = nullptr;
        QsaAttnPools pools{};
    };
    SlotState sb[kNSlots]{};
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int64_t i = 0; i < n_pages; ++i) h_pt[(size_t) i] = (int32_t) i;

    for (int b = 0; b < kNSlots; ++b) {
        auto& x = sb[b];
        cudaMalloc(&x.d_k, (size_t) n_pages * (size_t) k_blk_b);
        cudaMalloc(&x.d_v, (size_t) n_pages * (size_t) v_blk_b);
        cudaMalloc(&x.d_tm, (size_t) n_pages * (size_t) tm_blk_b);
        cudaMalloc(&x.d_gm, (size_t) gm_b);
        cudaMalloc(&x.d_ks, (size_t) stg_e * sizeof(uint16_t));
        cudaMalloc(&x.d_vs, (size_t) stg_e * sizeof(uint16_t));
        cudaMalloc(&x.d_meta, (size_t) KVARN_META_INTS * sizeof(int32_t));
        cudaMalloc(&x.d_pt, (size_t) n_pages * sizeof(int32_t));
        cudaMalloc(&x.d_desc, sizeof(KvarnAttnPool));
        cudaMemcpy(x.d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        KvarnAttnPool hd{};
        hd.k_kvarn = x.d_k; hd.v_kvarn = x.d_v; hd.kvarn_tok_meta = x.d_tm;
        hd.kvarn_grp_meta = x.d_gm; hd.k_kvarn_stage = x.d_ks; hd.v_kvarn_stage = x.d_vs;
        hd.kvarn_meta = x.d_meta; hd.k_bits = (uint8_t) k_bits; hd.v_bits = (uint8_t) v_bits;
        hd.n_head_kv = (uint8_t) s.n_head_kv; hd.page_size = (uint8_t) s.page_size;
        cudaMemcpy(x.d_desc, &hd, sizeof(hd), cudaMemcpyHostToDevice);
        kv_kvarn_rewind(x.d_meta, 0, nullptr);
        x.pools.page_table = x.d_pt;
        x.pools.kvarn = x.d_desc;

        const int64_t len = slot_lens[b];
        std::vector<float> hk((size_t) len * (size_t) s.n_head_kv * (size_t) s.head_dim);
        std::vector<float> hv(hk.size());
        for (float& v : hk) v = dist(rng);
        for (float& v : hv) v = dist(rng);
        float *dk = nullptr, *dv = nullptr;
        cudaMalloc(&dk, hk.size() * sizeof(float));
        cudaMalloc(&dv, hv.size() * sizeof(float));
        cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice);
        kv_kvarn_append_batch(KvarnBlockPtrs{x.d_k, x.d_v, x.d_tm}, x.d_gm, x.d_ks, x.d_vs, x.d_meta, x.d_pt,
                              0, len, dk, dv, k_bits, v_bits, s, nullptr);
        cudaDeviceSynchronize();
        cudaFree(dk); cudaFree(dv);
    }

    const size_t q_row = (size_t) s.n_head * (size_t) s.head_dim;
    std::vector<float> h_q((size_t) kSlots64Q * q_row);
    for (float& v : h_q) v = dist(rng);
    std::vector<int32_t> h_ids((size_t) kSlots64Q * (size_t) cap, -1);
    std::vector<int32_t> h_steps((size_t) kSlots64Q * (size_t) kStepCount, 0);
    for (int qi = 0; qi < kSlots64Q; ++qi) {
        const int b = qi % kNSlots;
        const int32_t len = (int32_t) slot_lens[b];
        const int32_t w = (int32_t) std::min<int64_t>(cap, len);
        int32_t* row_ids = h_ids.data() + (size_t) qi * (size_t) cap;
        // Include exact sink (0..127), sealed groups (128..), exact FP16 tail, and a masked -1 cell in a 4-cell quad.
        for (int32_t j = 0; j < w; ++j) row_ids[j] = j;
        if (len > w) row_ids[w - 1] = len - 1;
        if (w >= 135) row_ids[133] = -1;
        h_steps[(size_t) qi * (size_t) kStepCount + kStepWidth] = w;
    }

    const size_t scr_f = (size_t) qsa_decode_attn_scratch_floats(cap, s);
    float *d_q = nullptr, *d_scr = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr;
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t));
    cudaMalloc(&d_scr, (size_t) kSlots64Q * scr_f * sizeof(float));
    cudaMalloc(&d_out0, h_q.size() * sizeof(float));
    cudaMalloc(&d_out1, h_q.size() * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    auto diff_n = [&](int nq) -> float {
        cudaDeviceSynchronize();
        const size_t elems = (size_t) nq * q_row;
        std::vector<float> a(elems), b(elems);
        cudaMemcpy(a.data(), d_out0, elems * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_out1, elems * sizeof(float), cudaMemcpyDeviceToHost);
        float m = 0.0f;
        for (size_t i = 0; i < elems; ++i) acc_abs_diff(m, a[i], b[i]);
        return m;
    };

    // 1. Single query (slot 2: sink + sealed + tail + masked -1): attn_chunk_kernel<4> vs attn_chunk_kernel_pre75<4>
    qsa_decode_attn_chunks_only(d_q + 2 * q_row, sb[2].pools, d_ids + 2 * (size_t) cap, d_steps + 2 * kStepCount,
                                cap, s, d_scr, 1, 0, nullptr);
    qsa_decode_attn_merge_only(d_steps + 2 * kStepCount, cap, s, d_scr, d_out0, 1, 0, nullptr);
    qsa_decode_attn_chunks_only(d_q + 2 * q_row, sb[2].pools, d_ids + 2 * (size_t) cap, d_steps + 2 * kStepCount,
                                cap, s, d_scr, 1, 1, nullptr);
    qsa_decode_attn_merge_only(d_steps + 2 * kStepCount, cap, s, d_scr, d_out1, 1, 0, nullptr);
    const float diff_single = diff_n(1);

    // 2. slots (n_q = 3 <= 8): attn_chunk_slots_kernel<4> vs attn_chunk_slots_pre75_kernel<4,2,false>
    QsaAttnSlotPools sp{};
    for (int qi = 0; qi < kSlots64Q; ++qi) sp.p[qi] = sb[qi % kNSlots].pools;
    const bool ok_s0 = qsa_decode_attn_slots_parity(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_out0, kNSlots, 0, nullptr);
    const bool ok_s1 = qsa_decode_attn_slots_parity(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_out1, kNSlots, 1, nullptr);
    const float diff_slots = diff_n(kNSlots);

    // 3. slots64 (n_q = 12 > 8): attn_chunk_slots64_kernel<4> vs attn_chunk_slots64_pre75_kernel<4,2,false>
    const bool ok_64_0 = qsa_decode_attn_slots_parity(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_out0, kSlots64Q, 0, nullptr);
    const bool ok_64_1 = qsa_decode_attn_slots_parity(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_out1, kSlots64Q, 1, nullptr);
    const float diff_slots64 = diff_n(kSlots64Q);

    // 4. rows (n_q = min(6, kAttnRowsMax)): attn_chunk_rows_kernel<4> vs attn_chunk_rows_pre75_kernel<4,2,false>
    QsaAttnPoolsRows pr{};
    pr.n = kRowsQ;
    for (int qi = 0; qi < kRowsQ; ++qi) pr.p[qi] = sb[qi % kNSlots].pools;
    qsa_decode_attn_batch_rows_parity(d_q, pr, d_ids, d_steps, cap, s, d_scr, d_out0, kRowsQ, 0, nullptr);
    qsa_decode_attn_batch_rows_parity(d_q, pr, d_ids, d_steps, cap, s, d_scr, d_out1, kRowsQ, 1, nullptr);
    const float diff_rows = diff_n(kRowsQ);

    std::printf("  [pre75_kvarn k%dv%d bit-exact] single=%.3g slots=%.3g slots64=%.3g rows=%.3g\n",
                k_bits, v_bits, diff_single, diff_slots, diff_slots64, diff_rows);

    cudaFree(d_q); cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_scr); cudaFree(d_out0); cudaFree(d_out1);
    for (int b = 0; b < kNSlots; ++b) {
        auto& x = sb[b];
        cudaFree(x.d_k); cudaFree(x.d_v); cudaFree(x.d_tm); cudaFree(x.d_gm);
        cudaFree(x.d_ks); cudaFree(x.d_vs); cudaFree(x.d_meta); cudaFree(x.d_pt); cudaFree(x.d_desc);
    }
    return ok_s0 && ok_s1 && ok_64_0 && ok_64_1 &&
           diff_single == 0.0f && diff_slots == 0.0f && diff_slots64 == 0.0f && diff_rows == 0.0f;
}

// S1: verify kv_kvarn_append_groups (kvarn_stage_write_groups_kernel + kvarn_seal_groups_kernel) on slots that
// complete and cross 128-token group boundaries in the same launch, plus a pos < 0 early-return slot, comparing
// grp_meta, host & VRAM sealed codes/tok_meta, stage buffers, kvarn_meta tags, and post-seal decode bit-for-bit
// against per-slot kv_kvarn_append_steps on identical copies.
bool check_grouped_append_seal_parity(int k_bits, int v_bits) {
    using namespace strata::kernels;
    const QsaShapes s = qsa_real_shapes();
    constexpr int kNSlots = 5;
    constexpr int64_t kMaxCells = 5120;
    constexpr int64_t kResCells = 4096;   // n_res_slots = 1024 == RT
    const int64_t n_pages = (kMaxCells + s.page_size - 1) / s.page_size;
    const int64_t n_res_slots = (kResCells + s.page_size - 1) / s.page_size;
    const int64_t cap = 640;
    // Slot 0: 255 + 1 (pos 255 -> exact end of g=1); Slot 1: 254 + 4 (254..257 -> cross g=1->2, new tag);
    // Slot 2: 383 + 1 (pos 383 -> exact end of g=2); Slot 3: 511 + 3 (511..513 -> start at 128*4-1, cross g=3->4, wrap tag);
    // Slot 4: 260 + 2 with pos=-1,-1 (early return: state and tags unchanged).
    const int64_t init_lens[kNSlots] = {255, 254, 383, 511, 260};
    const int add_ntok[kNSlots]      = {  1,   4,   1,   3,   2};
    const int seal_g_exp[kNSlots]    = {  1,   1,   2,   3,  -1};
    const size_t kv_stride = (size_t) s.n_head_kv * (size_t) s.head_dim;
    const size_t k_blk_b = (size_t) kv_kvarn_block_code_bytes(s, k_bits);
    const size_t v_blk_b = (size_t) kv_kvarn_block_code_bytes(s, v_bits);
    const size_t tm_blk_b = (size_t) kv_kvarn_block_tok_meta_bytes(s);
    const size_t gm_b = (size_t) kv_kvarn_grp_meta_bytes(s, kMaxCells);
    const size_t stg_b = (size_t) kv_kvarn_stage_elems(s) * sizeof(uint16_t);
    const size_t grp_meta_stride_u16 = (size_t) s.n_head_kv * (size_t) (s.head_dim / KVARN_RECORD_DIM) *
                                       (size_t) (3 * KVARN_RECORD_DIM);

    std::mt19937 rng(20261218 + k_bits * 37 + v_bits * 53);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    struct Buf {
        uint8_t *d_k = nullptr, *d_v = nullptr;
        uint16_t *d_tm = nullptr, *d_gm = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        int32_t *d_meta = nullptr, *d_pt = nullptr, *d_sb = nullptr, *d_ss = nullptr, *d_sr = nullptr;
        int32_t *d_mb = nullptr, *d_ms = nullptr, *d_ctl = nullptr;
        KvarnAttnPool* d_desc = nullptr;
        uint8_t *h_k = nullptr, *h_v = nullptr;
        uint16_t* h_tm = nullptr;
        KvHostPools vram_hp{}, host_hp{};
        KvStreamMap map{};
        QsaAttnPools pools{};
    };
    bool cuda_ok = true;
    auto ck = [&](cudaError_t e, const char* what) -> bool {
        if (e != cudaSuccess) {
            if (cuda_ok) std::fprintf(stderr, "FAIL: grouped_seal k%dv%d CUDA error (%s): %s\n",
                                      k_bits, v_bits, what, cudaGetErrorString(e));
            cuda_ok = false;
            return false;
        }
        return true;
    };
    auto alloc_buf = [&](Buf& x) -> bool {
        ck(cudaMalloc(&x.d_k, (size_t) n_res_slots * k_blk_b), "d_k");
        ck(cudaMalloc(&x.d_v, (size_t) n_res_slots * v_blk_b), "d_v");
        ck(cudaMalloc(&x.d_tm, (size_t) n_res_slots * tm_blk_b), "d_tm");
        ck(cudaMalloc(&x.d_gm, gm_b), "d_gm");
        ck(cudaMalloc(&x.d_ks, stg_b), "d_ks");
        ck(cudaMalloc(&x.d_vs, stg_b), "d_vs");
        ck(cudaMalloc(&x.d_meta, (size_t) KVARN_META_INTS * sizeof(int32_t)), "d_meta");
        ck(cudaMalloc(&x.d_desc, sizeof(KvarnAttnPool)), "d_desc");
        ck(cudaMalloc(&x.d_pt, (size_t) n_pages * sizeof(int32_t)), "d_pt");
        ck(cudaMalloc(&x.d_sb, (size_t) n_res_slots * sizeof(int32_t)), "d_sb");
        ck(cudaMalloc(&x.d_ss, (size_t) n_res_slots * sizeof(int32_t)), "d_ss");
        ck(cudaMalloc(&x.d_sr, (size_t) n_res_slots * sizeof(int32_t)), "d_sr");
        ck(cudaMalloc(&x.d_mb, (size_t) n_res_slots * sizeof(int32_t)), "d_mb");
        ck(cudaMalloc(&x.d_ms, (size_t) n_res_slots * sizeof(int32_t)), "d_ms");
        ck(cudaMalloc(&x.d_ctl, (size_t) kKvCtlInts * sizeof(int32_t)), "d_ctl");
        ck(cudaHostAlloc(&x.h_k, (size_t) n_pages * k_blk_b, cudaHostAllocMapped | cudaHostAllocPortable), "h_k");
        ck(cudaHostAlloc(&x.h_v, (size_t) n_pages * v_blk_b, cudaHostAllocMapped | cudaHostAllocPortable), "h_v");
        ck(cudaHostAlloc(&x.h_tm, (size_t) n_pages * tm_blk_b, cudaHostAllocMapped | cudaHostAllocPortable), "h_tm");
        if (!cuda_ok) return false;
        ck(cudaMemset(x.d_k, 0, (size_t) n_res_slots * k_blk_b), "memset d_k");
        ck(cudaMemset(x.d_v, 0, (size_t) n_res_slots * v_blk_b), "memset d_v");
        ck(cudaMemset(x.d_tm, 0, (size_t) n_res_slots * tm_blk_b), "memset d_tm");
        ck(cudaMemset(x.d_gm, 0, gm_b), "memset d_gm");
        ck(cudaMemset(x.d_ks, 0, stg_b), "memset d_ks");
        ck(cudaMemset(x.d_vs, 0, stg_b), "memset d_vs");
        std::memset(x.h_k, 0, (size_t) n_pages * k_blk_b);
        std::memset(x.h_v, 0, (size_t) n_pages * v_blk_b);
        std::memset(x.h_tm, 0, (size_t) n_pages * tm_blk_b);
        uint8_t *hk_d = nullptr, *hv_d = nullptr; uint16_t* htm_d = nullptr;
        ck(cudaHostGetDevicePointer(&hk_d, x.h_k, 0), "devptr h_k");
        ck(cudaHostGetDevicePointer(&hv_d, x.h_v, 0), "devptr h_v");
        ck(cudaHostGetDevicePointer(&htm_d, x.h_tm, 0), "devptr h_tm");
        if (!cuda_ok) return false;
        x.vram_hp.k_kvarn = x.d_k; x.vram_hp.v_kvarn = x.d_v; x.vram_hp.kvarn_tok_meta = x.d_tm;
        x.vram_hp.kvarn_k_bits = (uint8_t) k_bits; x.vram_hp.kvarn_v_bits = (uint8_t) v_bits;
        x.host_hp.k_kvarn = hk_d; x.host_hp.v_kvarn = hv_d; x.host_hp.kvarn_tok_meta = htm_d;
        x.host_hp.kvarn_k_bits = (uint8_t) k_bits; x.host_hp.kvarn_v_bits = (uint8_t) v_bits;
        x.map.page_table = x.d_pt; x.map.slot_block = x.d_sb; x.map.slot_stamp = x.d_ss;
        x.map.slot_ref = x.d_sr; x.map.miss_block = x.d_mb; x.map.miss_slot = x.d_ms;
        x.map.ctl = x.d_ctl; x.map.n_blocks = n_pages; x.map.n_slots = n_res_slots;
        kv_stream_reset(x.map, nullptr);
        KvarnAttnPool hd{};
        hd.k_kvarn = x.d_k; hd.v_kvarn = x.d_v; hd.kvarn_tok_meta = x.d_tm;
        hd.kvarn_grp_meta = x.d_gm; hd.k_kvarn_stage = x.d_ks; hd.v_kvarn_stage = x.d_vs;
        hd.kvarn_meta = x.d_meta; hd.k_bits = (uint8_t) k_bits; hd.v_bits = (uint8_t) v_bits;
        hd.n_head_kv = (uint8_t) s.n_head_kv; hd.page_size = (uint8_t) s.page_size;
        ck(cudaMemcpy(x.d_desc, &hd, sizeof(hd), cudaMemcpyHostToDevice), "memcpy d_desc");
        kv_kvarn_rewind(x.d_meta, 0, nullptr);
        x.pools.page_table = x.d_pt;
        x.pools.kvarn = x.d_desc;
        return cuda_ok;
    };
    auto free_buf = [](Buf& x) {
        cudaFree(x.d_k); cudaFree(x.d_v); cudaFree(x.d_tm); cudaFree(x.d_gm);
        cudaFree(x.d_ks); cudaFree(x.d_vs); cudaFree(x.d_meta); cudaFree(x.d_desc);
        cudaFree(x.d_pt); cudaFree(x.d_sb); cudaFree(x.d_ss); cudaFree(x.d_sr);
        cudaFree(x.d_mb); cudaFree(x.d_ms); cudaFree(x.d_ctl);
        if (x.h_k) cudaFreeHost(x.h_k);
        if (x.h_v) cudaFreeHost(x.h_v);
        if (x.h_tm) cudaFreeHost(x.h_tm);
    };

    Buf grp_sb[kNSlots]{}, ref_sb[kNSlots]{};
    int32_t slot4_meta_before[KVARN_META_INTS] = {};
    std::vector<int32_t> h_init_ids((size_t) cap, -1);
    for (int64_t i = 0; i < cap; ++i) h_init_ids[(size_t) i] = (int32_t) i;
    int32_t *d_init_ids = nullptr, *d_init_step = nullptr, *d_steps = nullptr;
    float *d_ak = nullptr, *d_av = nullptr, *d_q = nullptr, *d_scr = nullptr, *d_og = nullptr, *d_or = nullptr;
    auto cleanup_all = [&]() {
        cudaFree(d_init_ids); cudaFree(d_init_step); cudaFree(d_steps); cudaFree(d_ak); cudaFree(d_av);
        cudaFree(d_q); cudaFree(d_scr); cudaFree(d_og); cudaFree(d_or);
        for (int b = 0; b < kNSlots; ++b) { free_buf(grp_sb[b]); free_buf(ref_sb[b]); }
    };
    ck(cudaMalloc(&d_init_ids, h_init_ids.size() * sizeof(int32_t)), "d_init_ids");
    ck(cudaMalloc(&d_init_step, (size_t) kStepCount * sizeof(int32_t)), "d_init_step");
    if (!cuda_ok || !ck(cudaMemcpy(d_init_ids, h_init_ids.data(), h_init_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy d_init_ids")) {
        cleanup_all(); return false;
    }

    for (int b = 0; b < kNSlots; ++b) {
        if (!alloc_buf(grp_sb[b]) || !alloc_buf(ref_sb[b])) { cleanup_all(); return false; }
        const int64_t len = init_lens[b];
        std::vector<float> hk((size_t) len * kv_stride), hv((size_t) len * kv_stride);
        for (float& v : hk) v = dist(rng);
        for (float& v : hv) v = dist(rng);
        float *dk = nullptr, *dv = nullptr;
        ck(cudaMalloc(&dk, hk.size() * sizeof(float)), "init dk");
        ck(cudaMalloc(&dv, hv.size() * sizeof(float)), "init dv");
        if (cuda_ok) {
            ck(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy init dk");
            ck(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy init dv");
        }
        if (!cuda_ok) { cudaFree(dk); cudaFree(dv); cleanup_all(); return false; }
        for (Buf* dst : {&grp_sb[b], &ref_sb[b]}) {
            kv_kvarn_append_batch(KvarnBlockPtrs{dst->d_k, dst->d_v, dst->d_tm}, dst->d_gm, dst->d_ks, dst->d_vs,
                                  dst->d_meta, dst->d_pt, 0, len, dk, dv, k_bits, v_bits, s, nullptr,
                                  kv_kvarn_ptrs(dst->host_hp));
            // Make slots 0..1 VRAM-resident before sealing (exercises phys >= 0); keep slots 2..4 host-only (phys < 0).
            if (b < 2) {
                int32_t h_st[kStepCount] = {};
                h_st[kStepWidth] = (int32_t) (len + 4);
                ck(cudaMemcpy(d_init_step, h_st, sizeof(h_st), cudaMemcpyHostToDevice), "memcpy d_init_step");
                kv_stream_resolve_kvarn(dst->map, dst->vram_hp, dst->host_hp, d_init_ids, d_init_step, 1, cap, s, nullptr);
            }
        }
        ck(cudaDeviceSynchronize(), "init sync");
        if (b == 4) ck(cudaMemcpy(slot4_meta_before, grp_sb[b].d_meta, sizeof(slot4_meta_before), cudaMemcpyDeviceToHost), "slot4_meta");
        cudaFree(dk); cudaFree(dv);
        if (!cuda_ok) { cleanup_all(); return false; }
    }

    int total_toks = 0;
    int first_of[kNSlots] = {};
    for (int b = 0; b < kNSlots; ++b) { first_of[b] = total_toks; total_toks += add_ntok[b]; }
    std::vector<int32_t> h_steps((size_t) total_toks * (size_t) kStepCount, 0);
    std::vector<float> h_ak((size_t) total_toks * kv_stride), h_av((size_t) total_toks * kv_stride);
    for (float& v : h_ak) v = dist(rng);
    for (float& v : h_av) v = dist(rng);
    for (int b = 0; b < kNSlots; ++b) {
        for (int j = 0; j < add_ntok[b]; ++j) {
            const int r = first_of[b] + j;
            const int32_t pos = (b == 4) ? -1 : (int32_t) (init_lens[b] + j);
            h_steps[(size_t) r * (size_t) kStepCount + kStepPos] = pos;
            h_steps[(size_t) r * (size_t) kStepCount + kStepWidth] = pos >= 0 ? (pos + 1) : (int32_t) init_lens[b];
        }
    }
    ck(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)), "d_steps");
    ck(cudaMalloc(&d_ak, h_ak.size() * sizeof(float)), "d_ak");
    ck(cudaMalloc(&d_av, h_av.size() * sizeof(float)), "d_av");
    if (!cuda_ok) { cleanup_all(); return false; }
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy d_steps");
    ck(cudaMemcpy(d_ak, h_ak.data(), h_ak.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_ak");
    ck(cudaMemcpy(d_av, h_av.data(), h_av.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_av");
    if (!cuda_ok) { cleanup_all(); return false; }

    KvKvarnAppendGroups kg{};
    kg.ng = kNSlots;
    for (int b = 0; b < kNSlots; ++b) {
        auto& gr = kg.group[b];
        gr.vram = KvarnBlockPtrs{grp_sb[b].d_k, grp_sb[b].d_v, grp_sb[b].d_tm};
        gr.host = kv_kvarn_ptrs(grp_sb[b].host_hp);
        gr.grp_meta = grp_sb[b].d_gm;
        gr.k_stage = grp_sb[b].d_ks;
        gr.v_stage = grp_sb[b].d_vs;
        gr.kvarn_meta = grp_sb[b].d_meta;
        gr.page_table = grp_sb[b].d_pt;
        gr.first = first_of[b];
        gr.ntok = add_ntok[b];
        gr.k_bits = (uint8_t) k_bits;
        gr.v_bits = (uint8_t) v_bits;
    }
    kv_kvarn_append_groups(kg, d_steps, kStepCount, d_ak, d_av, total_toks, s, nullptr);
    for (int b = 0; b < kNSlots; ++b) {
        kv_kvarn_append_steps(KvarnBlockPtrs{ref_sb[b].d_k, ref_sb[b].d_v, ref_sb[b].d_tm}, ref_sb[b].d_gm,
                              ref_sb[b].d_ks, ref_sb[b].d_vs, ref_sb[b].d_meta, ref_sb[b].d_pt,
                              d_steps + (size_t) first_of[b] * (size_t) kStepCount, kStepCount, add_ntok[b],
                              d_ak + (size_t) first_of[b] * kv_stride, d_av + (size_t) first_of[b] * kv_stride,
                              k_bits, v_bits, s, nullptr, kv_kvarn_ptrs(ref_sb[b].host_hp));
    }
    if (!ck(cudaDeviceSynchronize(), "append_groups sync")) { cleanup_all(); return false; }

    bool gm_eq = true, host_eq = true, vram_eq = true, stg_eq = true, tags_eq = true, sealed_nonzero = true, tags_valid = true;
    const size_t n_check_pages = (size_t) ((514 + s.page_size - 1) / s.page_size);
    std::vector<uint8_t> g_gm(gm_b), r_gm(gm_b), g_stg(stg_b), r_stg(stg_b);
    std::vector<uint8_t> g_vk((size_t) n_res_slots * k_blk_b), r_vk((size_t) n_res_slots * k_blk_b);
    std::vector<uint8_t> g_vv((size_t) n_res_slots * v_blk_b), r_vv((size_t) n_res_slots * v_blk_b);
    std::vector<uint8_t> g_vt((size_t) n_res_slots * tm_blk_b), r_vt((size_t) n_res_slots * tm_blk_b);
    std::vector<int32_t> g_pt((size_t) n_pages), r_pt((size_t) n_pages);
    std::vector<int32_t> g_sb((size_t) n_res_slots), r_sb((size_t) n_res_slots);
    for (int b = 0; b < kNSlots; ++b) {
        ck(cudaMemcpy(g_gm.data(), grp_sb[b].d_gm, gm_b, cudaMemcpyDeviceToHost), "memcpy g_gm");
        ck(cudaMemcpy(r_gm.data(), ref_sb[b].d_gm, gm_b, cudaMemcpyDeviceToHost), "memcpy r_gm");
        gm_eq &= (std::memcmp(g_gm.data(), r_gm.data(), gm_b) == 0);
        if (seal_g_exp[b] >= 1) {
            const uint16_t* gm_u16 = reinterpret_cast<const uint16_t*>(g_gm.data()) +
                                     (size_t) seal_g_exp[b] * grp_meta_stride_u16;
            bool any_nz = false;
            for (size_t i = 0; i < grp_meta_stride_u16; ++i) any_nz |= (gm_u16[i] != 0);
            sealed_nonzero &= any_nz;
        }
        host_eq &= (std::memcmp(grp_sb[b].h_k, ref_sb[b].h_k, n_check_pages * k_blk_b) == 0);
        host_eq &= (std::memcmp(grp_sb[b].h_v, ref_sb[b].h_v, n_check_pages * v_blk_b) == 0);
        host_eq &= (std::memcmp(grp_sb[b].h_tm, ref_sb[b].h_tm, n_check_pages * tm_blk_b) == 0);
        ck(cudaMemcpy(g_vk.data(), grp_sb[b].d_k, g_vk.size(), cudaMemcpyDeviceToHost), "memcpy g_vk");
        ck(cudaMemcpy(r_vk.data(), ref_sb[b].d_k, r_vk.size(), cudaMemcpyDeviceToHost), "memcpy r_vk");
        ck(cudaMemcpy(g_vv.data(), grp_sb[b].d_v, g_vv.size(), cudaMemcpyDeviceToHost), "memcpy g_vv");
        ck(cudaMemcpy(r_vv.data(), ref_sb[b].d_v, r_vv.size(), cudaMemcpyDeviceToHost), "memcpy r_vv");
        ck(cudaMemcpy(g_vt.data(), grp_sb[b].d_tm, g_vt.size(), cudaMemcpyDeviceToHost), "memcpy g_vt");
        ck(cudaMemcpy(r_vt.data(), ref_sb[b].d_tm, r_vt.size(), cudaMemcpyDeviceToHost), "memcpy r_vt");
        // Compare VRAM-resident pages logically through each Buf's page_table / slot_block map, since
        // kv_stream_resolve_kvarn assigns physical VRAM slots concurrently and maps may permute slot indices.
        ck(cudaMemcpy(g_pt.data(), grp_sb[b].d_pt, (size_t) n_pages * sizeof(int32_t), cudaMemcpyDeviceToHost), "memcpy g_pt");
        ck(cudaMemcpy(r_pt.data(), ref_sb[b].d_pt, (size_t) n_pages * sizeof(int32_t), cudaMemcpyDeviceToHost), "memcpy r_pt");
        ck(cudaMemcpy(g_sb.data(), grp_sb[b].d_sb, (size_t) n_res_slots * sizeof(int32_t), cudaMemcpyDeviceToHost), "memcpy g_sb");
        ck(cudaMemcpy(r_sb.data(), ref_sb[b].d_sb, (size_t) n_res_slots * sizeof(int32_t), cudaMemcpyDeviceToHost), "memcpy r_sb");
        int64_t res_pages = 0;
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t gs = g_pt[(size_t) p], rs = r_pt[(size_t) p];
            if ((gs >= 0) != (rs >= 0)) { vram_eq = false; continue; }
            if (gs < 0) continue;
            if (gs >= n_res_slots || rs >= n_res_slots ||
                g_sb[(size_t) gs] != (int32_t) p || r_sb[(size_t) rs] != (int32_t) p) {
                vram_eq = false;
                continue;
            }
            vram_eq &= (std::memcmp(g_vk.data() + (size_t) gs * k_blk_b, r_vk.data() + (size_t) rs * k_blk_b, k_blk_b) == 0);
            vram_eq &= (std::memcmp(g_vv.data() + (size_t) gs * v_blk_b, r_vv.data() + (size_t) rs * v_blk_b, v_blk_b) == 0);
            vram_eq &= (std::memcmp(g_vt.data() + (size_t) gs * tm_blk_b, r_vt.data() + (size_t) rs * tm_blk_b, tm_blk_b) == 0);
            vram_eq &= (std::memcmp(g_vk.data() + (size_t) gs * k_blk_b, grp_sb[b].h_k + (size_t) p * k_blk_b, k_blk_b) == 0);
            vram_eq &= (std::memcmp(g_vv.data() + (size_t) gs * v_blk_b, grp_sb[b].h_v + (size_t) p * v_blk_b, v_blk_b) == 0);
            vram_eq &= (std::memcmp(g_vt.data() + (size_t) gs * tm_blk_b, reinterpret_cast<const uint8_t*>(grp_sb[b].h_tm) + (size_t) p * tm_blk_b, tm_blk_b) == 0);
            ++res_pages;
        }
        vram_eq &= (b < 2) ? (res_pages > 0) : (res_pages == 0);
        ck(cudaMemcpy(g_stg.data(), grp_sb[b].d_ks, stg_b, cudaMemcpyDeviceToHost), "memcpy g_ks");
        ck(cudaMemcpy(r_stg.data(), ref_sb[b].d_ks, stg_b, cudaMemcpyDeviceToHost), "memcpy r_ks");
        stg_eq &= (g_stg == r_stg);
        ck(cudaMemcpy(g_stg.data(), grp_sb[b].d_vs, stg_b, cudaMemcpyDeviceToHost), "memcpy g_vs");
        ck(cudaMemcpy(r_stg.data(), ref_sb[b].d_vs, stg_b, cudaMemcpyDeviceToHost), "memcpy r_vs");
        stg_eq &= (g_stg == r_stg);
        int32_t g_m[KVARN_META_INTS] = {}, r_m[KVARN_META_INTS] = {};
        ck(cudaMemcpy(g_m, grp_sb[b].d_meta, sizeof(g_m), cudaMemcpyDeviceToHost), "memcpy g_meta");
        ck(cudaMemcpy(r_m, ref_sb[b].d_meta, sizeof(r_m), cudaMemcpyDeviceToHost), "memcpy r_meta");
        tags_eq &= (std::memcmp(g_m, r_m, sizeof(g_m)) == 0);
        if (b == 0) tags_valid &= (g_m[0] == 1 && g_m[1] == 1);
        if (b == 1) tags_valid &= (g_m[0] == 2 && g_m[1] == 1 && g_m[2] == 2);
        if (b == 2) tags_valid &= (g_m[0] == 2 && g_m[2] == 2);
        if (b == 3) tags_valid &= (g_m[0] == 4 && g_m[3] == 3 && g_m[1] == 4);
        if (b == 4) tags_valid &= (std::memcmp(g_m, slot4_meta_before, sizeof(g_m)) == 0);
    }

    // Clear stage tags via kv_kvarn_rewind so post-seal decode attention reads the newly sealed records of groups 1..3.
    const size_t q_elems = (size_t) s.n_head * (size_t) s.head_dim;
    const size_t scr_f = (size_t) qsa_decode_attn_scratch_floats(cap, s);
    std::vector<float> h_q(q_elems);
    for (float& v : h_q) v = dist(rng);
    ck(cudaMalloc(&d_q, q_elems * sizeof(float)), "d_q");
    ck(cudaMalloc(&d_scr, scr_f * sizeof(float)), "d_scr");
    ck(cudaMalloc(&d_og, q_elems * sizeof(float)), "d_og");
    ck(cudaMalloc(&d_or, q_elems * sizeof(float)), "d_or");
    if (!cuda_ok || !ck(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_q")) {
        cleanup_all(); return false;
    }
    float max_attn = 0.0f;
    std::vector<float> og(q_elems), oref(q_elems);
    for (int b = 0; b < 4; ++b) {
        const int64_t sealed_end = (int64_t) (seal_g_exp[b] + 1) * KVARN_GROUP;
        int32_t h_st[kStepCount] = {};
        h_st[kStepWidth] = (int32_t) sealed_end;
        ck(cudaMemcpy(d_init_step, h_st, sizeof(h_st), cudaMemcpyHostToDevice), "memcpy decode step");
        kv_kvarn_rewind(grp_sb[b].d_meta, sealed_end, nullptr);
        kv_kvarn_rewind(ref_sb[b].d_meta, sealed_end, nullptr);
        kv_stream_resolve_kvarn(grp_sb[b].map, grp_sb[b].vram_hp, grp_sb[b].host_hp, d_init_ids, d_init_step, 1, cap, s, nullptr);
        kv_stream_resolve_kvarn(ref_sb[b].map, ref_sb[b].vram_hp, ref_sb[b].host_hp, d_init_ids, d_init_step, 1, cap, s, nullptr);
        qsa_decode_attn_batch(d_q, grp_sb[b].pools, d_init_ids, d_init_step, cap, s, d_scr, d_og, 1, nullptr);
        qsa_decode_attn_batch(d_q, ref_sb[b].pools, d_init_ids, d_init_step, cap, s, d_scr, d_or, 1, nullptr);
        ck(cudaDeviceSynchronize(), "decode sync");
        ck(cudaMemcpy(og.data(), d_og, q_elems * sizeof(float), cudaMemcpyDeviceToHost), "memcpy og");
        ck(cudaMemcpy(oref.data(), d_or, q_elems * sizeof(float), cudaMemcpyDeviceToHost), "memcpy oref");
        for (size_t i = 0; i < q_elems; ++i) acc_abs_diff(max_attn, og[i], oref[i]);
    }

    std::printf("  [grouped_seal k%dv%d bit-exact] gm=%d host=%d vram=%d stg=%d tags=%d valid=%d nz=%d attn=%.3g\n",
                k_bits, v_bits, gm_eq ? 1 : 0, host_eq ? 1 : 0, vram_eq ? 1 : 0, stg_eq ? 1 : 0,
                tags_eq ? 1 : 0, tags_valid ? 1 : 0, sealed_nonzero ? 1 : 0, max_attn);

    cleanup_all();
    return cuda_ok && gm_eq && host_eq && vram_eq && stg_eq && tags_eq && tags_valid && sealed_nonzero && max_attn == 0.0f;
}

}  // namespace

int main() {
    std::mt19937 rng(20261215);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Verify Strata fwht256_inplace_cuda vs BeeLlama CPU 256-pt Hadamard (with realistic channel outliers)
    const size_t n_elems = (size_t) kG * kNKV * kHD;
    std::vector<float> raw(n_elems);
    for (int t = 0; t < kG; ++t)
        for (int h = 0; h < kNKV; ++h)
            for (int d = 0; d < kHD; ++d) {
                float scale = (d % 37 == 0) ? 12.0f : ((t % 19 == 0) ? 4.0f : 1.0f);
                raw[((size_t) t * kNKV + h) * kHD + d] = dist(rng) * scale;
            }

    std::vector<float> cpu_rot = raw;
    for (int r = 0; r < kG * kNKV; ++r) beellama_cpu_hadamard_256(cpu_rot.data() + (size_t) r * kHD);

    float* d_rot = nullptr;
    cudaMalloc(&d_rot, n_elems * sizeof(float));
    cudaMemcpy(d_rot, raw.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice);
    strata::kernels::fwht256_inplace_cuda(d_rot, (int64_t) kG * kNKV, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> gpu_rot(n_elems);
    cudaMemcpy(gpu_rot.data(), d_rot, n_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_rot);

    float wht_max = 0.0f;
    for (size_t i = 0; i < n_elems; ++i) acc_abs_diff(wht_max, cpu_rot[i], gpu_rot[i]);
    std::printf("  [FWHT256] max_abs_err=%.3g\n", wht_max);
    bool all_ok = (wht_max < 1e-4f);
    if (!all_ok) std::fprintf(stderr, "FAIL: FWHT256 mismatch\n");

    // 2. Verify K and V quantize/dequantize parity against faithful BeeLlama CPU reference
    bool raw_ok = true;
    raw_ok &= check_raw_parity("outlier", false, 5, cpu_rot);
    raw_ok &= check_raw_parity("outlier", false, 6, cpu_rot);
    raw_ok &= check_raw_parity("outlier", true,  5, cpu_rot);
    raw_ok &= check_raw_parity("outlier", true,  4, cpu_rot);
    raw_ok &= check_raw_parity("outlier", true,  6, cpu_rot);

    // 3. Large per-row offset tile (exercises BeeLlama identity candidate and centered variance)
    std::vector<float> offset_tile = cpu_rot;
    for (int t = 0; t < kG; ++t)
        for (int h = 0; h < kNKV; ++h)
            for (int d = 0; d < kHD; ++d)
                offset_tile[((size_t) t * kNKV + h) * kHD + d] += 32.0f * (float) ((d % 7) - 3);
    raw_ok &= check_raw_parity("offset", false, 5, offset_tile);
    raw_ok &= check_raw_parity("offset", false, 6, offset_tile);
    raw_ok &= check_raw_parity("offset", true,  5, offset_tile);
    raw_ok &= check_raw_parity("offset", true,  6, offset_tile);
    if (!raw_ok) {
        std::fprintf(stderr, "FAIL: KVarN quantize/dequantize parity (continuing remaining checks)\n");
        all_ok = false;
    }

    auto run_all_modes = [&](bool (*fn)(int, int), const char* fail_msg) {
        bool ok = true;
        ok &= fn(5, 5);
        ok &= fn(6, 5);
        ok &= fn(5, 6);
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", fail_msg);
            all_ok = false;
        }
    };
    // 4. End-to-end stage, seal, B1 cross-boundary rollback, and 128-aligned rewind (k5v5, k6v5, k5v6)
    run_all_modes(check_stage_seal_rollback_rewind, "KVarN stage/seal/rollback/rewind");
    // 5. End-to-end --kv-resident streaming (kv_mode=1) vs resident (kv_mode=0) decode-attention parity
    run_all_modes(check_streamed_resident_parity, "KVarN streamed vs resident parity");
    // 6. One-launch multi-group batch seal bit-exactness at K5/V5, K6/V5 and K5/V6
    run_all_modes(check_batch_seal_bit_exact, "KVarN batch seal bit-exactness");
    // 6b. F3: Bit-exact single-round FP32->FP16 decode check across all codes 0..63 (4/5/6-bit K and V)
    if (!check_prompt_decode_bit_exact()) {
        std::fprintf(stderr, "FAIL: KVarN prompt decode bit-exact check (F3)\n");
        all_ok = false;
    }
    // 7. Fast tensor-core prompt attention (v3 on G==8, slim mode 6 on G!=8) vs decode-attention parity
    run_all_modes(check_prompt_attn_parity, "KVarN prompt_attn vs decode_attn parity");
    // 8. Batched multi-slot decode + grouped streamed resolve + per-slot rollback vs solo
    run_all_modes(check_batched_slots_parity, "KVarN batched multi-slot parity");
    // 8b. S1: Grouped multi-slot boundary-completing/crossing seal + pos<0 bit-exact vs per-slot steps
    run_all_modes(check_grouped_append_seal_parity, "KVarN grouped append/seal boundary parity (S1)");
    // 9. pre75 kv_mode=4 decode attention (single, slots, slots64, rows) bit-exact vs plain
    run_all_modes(check_pre75_kvarn_parity, "KVarN pre75 decode attention parity");
    if (!all_ok) return 1;
    std::printf("PASS: kv_kvarn_parity\n");
    return 0;
}
