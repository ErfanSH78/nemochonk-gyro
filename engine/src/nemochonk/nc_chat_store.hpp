// engine/src/nemochonk/nc_chat_store.hpp - RAM + SSD parked-chat store for NemoChonk (CUDA-free C++20 header).
#pragma once

#include "nc_slot_router.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  include <wmmintrin.h>
#  ifdef _MSC_VER
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace strata::nemochonk {

static constexpr int      kNcChatGroupRows           = 128;
static constexpr int      kNcChatMinTokens           = 2048;
static constexpr int      kNcChatMinSsdDelta         = 4096;
static constexpr int      kNcChatMinSegRows          = 4096;
static constexpr int      kNcChatShutdownSec         = 15;
static constexpr size_t   kNcChatMaxWriterQueueBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB
static constexpr uint32_t kNcChatFormatVersion       = 2;
static constexpr int      kNcChatHeadSysEnd          = 18;
static constexpr int      kNcChatHeadAvailToolsEnd   = 6;
static constexpr int      kNcChatHeadInst            = 3;

// Position right after the system prompt and tools, where a checkpoint lets other chats share them (0 = none).
inline int nc_head_split_pos(const int* ids, int prompt_len, int reused,
                             int id_sys_end, int id_avail_tools_end, int id_inst,
                             int checkpoint_every, int min_head = 2048) {
    if (!ids || prompt_len < 3) return 0;
    int head = 0;
    for (int i = 0; i < prompt_len; ++i) {
        const int tok = ids[i];
        if (id_inst >= 0 && tok == id_inst) break;
        if ((id_sys_end >= 0 && tok == id_sys_end) ||
            (id_avail_tools_end >= 0 && tok == id_avail_tools_end)) {
            head = i + 1;
        }
    }
    if (head < min_head || head <= reused || head >= prompt_len) return 0;
    if (checkpoint_every > 0) {
        const int prev_mult = (head / checkpoint_every) * checkpoint_every;
        if (prev_mult > 0 && head - prev_mult <= 1024) return 0;
    }
    return head;
}

inline bool nc_is_head_marker_token(int tok,
                                    int id_sys_end = kNcChatHeadSysEnd,
                                    int id_avail_tools_end = kNcChatHeadAvailToolsEnd) {
    return (id_sys_end >= 0 && tok == id_sys_end) ||
           (id_avail_tools_end >= 0 && tok == id_avail_tools_end);
}

inline int nc_first_inst_pos(const std::vector<int>& tokens, int id_inst = kNcChatHeadInst) {
    if (id_inst < 0) return (int)tokens.size();
    for (int i = 0; i < (int)tokens.size(); ++i) {
        if (tokens[(size_t)i] == id_inst) return i;
    }
    return (int)tokens.size();
}

struct NcGdpLayerSnap {
    std::vector<uint8_t> q_conv;
    std::vector<uint8_t> k_conv;
    std::vector<uint8_t> v_conv;
    std::vector<uint8_t> ssm;
};

struct NcCheckpointData {
    int pos = 0;
    int mtp_pos = 0;
    std::vector<int> tokens;
    std::vector<int> mtp_tokens;
    std::vector<NcGdpLayerSnap> gdp;
    std::vector<uint16_t> saved_last_h;

    size_t byte_size() const {
        size_t b = tokens.size() * sizeof(int) + mtp_tokens.size() * sizeof(int) +
                   saved_last_h.size() * sizeof(uint16_t);
        for (const auto& g : gdp) {
            b += g.q_conv.size() + g.k_conv.size() + g.v_conv.size() + g.ssm.size();
        }
        return b;
    }
};

struct NcDsaLayerSegment {
    std::vector<uint8_t> k_codes;
    std::vector<uint8_t> v_codes;
    std::vector<uint8_t> tok_meta;  // KVarN only
    std::vector<uint8_t> idx_k;
    std::vector<uint8_t> grp_meta;  // KVarN only
};

struct NcKvSegmentData {
    bool is_mtp = false;
    int row_begin = 0;  // multiple of 128
    int row_end = 0;    // multiple of 128, > row_begin
    std::vector<NcDsaLayerSegment> layers;

    size_t byte_size() const {
        size_t b = 0;
        for (const auto& l : layers) {
            b += l.k_codes.size() + l.v_codes.size() + l.tok_meta.size() +
                 l.idx_k.size() + l.grp_meta.size();
        }
        return b;
    }
};

struct NcDsaLayerTail {
    std::vector<uint8_t> k_rows;   // non-KVarN tail rows [tail_begin, pos)
    std::vector<uint8_t> v_rows;   // non-KVarN tail rows [tail_begin, pos)
    std::vector<uint8_t> idx_k;    // [tail_begin, pos); KVarN-5 index: its full 128-row groups only
    std::vector<uint8_t> idx_stage; // KVarN-5 index: 3 * 128 * 128 * 2 bytes
    std::vector<int32_t> idx_meta;  // KVarN-5 index: 4 ints
    std::vector<uint8_t> k_stage;  // KVarN: 4 * 128 * head_dim * 2 bytes
    std::vector<uint8_t> v_stage;  // KVarN: 4 * 128 * head_dim * 2 bytes
    std::vector<int32_t> meta;     // KVarN: 4 ints
};

struct NcKvTailData {
    int trunk_tail_begin = 0;  // multiple of 128
    int trunk_pos = 0;
    int mtp_tail_begin = 0;    // multiple of 128
    int mtp_pos = 0;
    std::vector<NcDsaLayerTail> dsa_layers;
    bool has_mtp = false;
    NcDsaLayerTail mtp_layer;

    size_t byte_size() const {
        size_t b = 0;
        auto add = [&](const NcDsaLayerTail& l) {
            b += l.k_rows.size() + l.v_rows.size() + l.idx_k.size() +
                 l.k_stage.size() + l.v_stage.size() + l.meta.size() * sizeof(int32_t) +
                 l.idx_stage.size() + l.idx_meta.size() * sizeof(int32_t);
        };
        for (const auto& l : dsa_layers) add(l);
        if (has_mtp) add(mtp_layer);
        return b;
    }
};

struct NcSlotSegRef {
    uint64_t part_id = 0;
    int row_begin = 0;
    int row_end = 0;
};

struct NcExportedCheckpoint {
    uint64_t part_id = 0;
    int pos = 0;
    int mtp_pos = 0;
    uint64_t created_seq = 0;
    std::shared_ptr<const NcCheckpointData> data;
};

struct NcSlotRestorePlan {
    uint64_t chat_id = 0;
    int target_pos = 0;
    int target_mtp_pos = 0;
    bool has_mtp = false;
    bool is_live_end = false;
    std::vector<std::shared_ptr<const NcKvSegmentData>> trunk_segs;
    std::vector<int> trunk_seg_ends;
    std::vector<std::shared_ptr<const NcKvSegmentData>> mtp_segs;
    std::vector<int> mtp_seg_ends;
    std::shared_ptr<const NcKvTailData> tail;
    std::shared_ptr<const NcCheckpointData> target_ckpt;
    std::vector<NcExportedCheckpoint> checkpoints;
    // Segments that lie below floor(target_pos / 128) * 128 for slot reuse tracking:
    int saved_trunk_rows = 0;
    std::vector<NcSlotSegRef> saved_trunk_segs;
    int saved_mtp_rows = 0;
    std::vector<NcSlotSegRef> saved_mtp_segs;
};

// Select index of checkpoint to drop when a slot's checkpoint list is full.
// Drops the candidate whose removal leaves the smallest hole pos[i+1] - pos[i-1] (pos[-1] = 0).
// Never drops: the first multiple of checkpoint_every (when > 0), and the two newest (largest seq).
inline int nc_select_checkpoint_to_drop(const std::vector<int>& positions,
                                        const std::vector<uint64_t>& seqs,
                                        int checkpoint_every,
                                        int protected_idx = -1) {
    const int n = (int)positions.size();
    if (n <= 2) return -1;
    int newest1 = -1, newest2 = -1;
    for (int i = 0; i < n; ++i) {
        if (i == protected_idx) continue;
        if (newest1 < 0 || seqs[(size_t)i] > seqs[(size_t)newest1]) {
            newest2 = newest1;
            newest1 = i;
        } else if (newest2 < 0 || seqs[(size_t)i] > seqs[(size_t)newest2]) {
            newest2 = i;
        }
    }
    std::vector<int> order((size_t)n);
    for (int i = 0; i < n; ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (positions[(size_t)a] != positions[(size_t)b]) return positions[(size_t)a] < positions[(size_t)b];
        return seqs[(size_t)a] < seqs[(size_t)b];
    });

    int best_idx = -1;
    int64_t best_hole = INT64_MAX;
    uint64_t best_seq = UINT64_MAX;
    for (int k = 0; k < n; ++k) {
        const int idx = order[(size_t)k];
        if (idx == newest1 || idx == newest2) continue;
        if (idx == protected_idx) continue;
        if (checkpoint_every > 0 && positions[(size_t)idx] == checkpoint_every) continue;
        const int64_t prev_p = (k > 0) ? (int64_t)positions[(size_t)order[(size_t)(k - 1)]] : 0LL;
        const int64_t hole = (k + 1 < n)
            ? ((int64_t)positions[(size_t)order[(size_t)(k + 1)]] - prev_p)
            : ((int64_t)positions[(size_t)idx] - prev_p);
        if (best_idx < 0 || hole < best_hole ||
            (hole == best_hole && seqs[(size_t)idx] < best_seq)) {
            best_idx = idx;
            best_hole = hole;
            best_seq = seqs[(size_t)idx];
        }
    }
    if (best_idx < 0 && protected_idx >= 0 && n >= 4 &&
        newest2 >= 0 && newest2 != protected_idx &&
        !(checkpoint_every > 0 && positions[(size_t)newest2] == checkpoint_every)) {
        best_idx = newest2;
    }
    return best_idx;
}

inline int nc_round_up_128(int n) {
    if (n <= 0) return 0;
    return ((n + kNcChatGroupRows - 1) / kNcChatGroupRows) * kNcChatGroupRows;
}

namespace chat_store_detail {

struct Crc64Tables {
    uint64_t t[8][256];
};

constexpr Crc64Tables make_crc64_tables() {
    Crc64Tables tbl{};
    for (uint64_t i = 0; i < 256; ++i) {
        uint64_t c = i;
        for (int j = 0; j < 8; ++j) {
            c = (c & 1ULL) ? (0xC96C5795D7870F42ULL ^ (c >> 1)) : (c >> 1);
        }
        tbl.t[0][i] = c;
    }
    for (int k = 1; k < 8; ++k) {
        for (uint64_t i = 0; i < 256; ++i) {
            const uint64_t prev = tbl.t[k - 1][i];
            tbl.t[k][i] = tbl.t[0][prev & 0xFFu] ^ (prev >> 8);
        }
    }
    return tbl;
}

inline constexpr Crc64Tables kCrc64Tables = make_crc64_tables();

inline uint64_t crc64_ecma_table_update(uint64_t crc, const uint8_t* data, size_t len) {
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w = 0;
        std::memcpy(&w, data + i, 8);
        crc ^= w;
        crc = kCrc64Tables.t[7][ crc        & 0xFFu] ^
              kCrc64Tables.t[6][(crc >>  8) & 0xFFu] ^
              kCrc64Tables.t[5][(crc >> 16) & 0xFFu] ^
              kCrc64Tables.t[4][(crc >> 24) & 0xFFu] ^
              kCrc64Tables.t[3][(crc >> 32) & 0xFFu] ^
              kCrc64Tables.t[2][(crc >> 40) & 0xFFu] ^
              kCrc64Tables.t[1][(crc >> 48) & 0xFFu] ^
              kCrc64Tables.t[0][(crc >> 56) & 0xFFu];
        i += 8;
    }
    while (i < len) {
        crc = kCrc64Tables.t[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        ++i;
    }
    return crc;
}

inline uint64_t crc64_ecma_table(const uint8_t* data, size_t len) {
    return crc64_ecma_table_update(0xFFFFFFFFFFFFFFFFULL, data, len) ^ 0xFFFFFFFFFFFFFFFFULL;
}

#if defined(__x86_64__) || defined(_M_X64)
inline bool cpu_has_pclmulqdq() {
    static const bool has = []() -> bool {
#ifdef _MSC_VER
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 1);
        return (regs[2] & (1 << 1)) != 0;
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        return (ecx & (1u << 1)) != 0;
#endif
    }();
    return has;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("pclmul")))
#endif
inline uint64_t crc64_ecma_pclmul_update(uint64_t crc, const uint8_t* data, size_t len) {
    if (len < 64) {
        return crc64_ecma_table_update(crc, data, len);
    }
    // Reflected CRC-64-ECMA-182 (poly 0xC96C5795D7870F42) folding constants:
    // 512-bit fold: bitrev64(x^575 mod P), bitrev64(x^511 mod P).
    // 128-bit fold: bitrev64(x^191 mod P), bitrev64(x^127 mod P).
    const __m128i k512 = _mm_set_epi64x((long long)0x081f6054a7842df4ULL,
                                        (long long)0x6ae3efbb9dd441f3ULL);
    const __m128i k128 = _mm_set_epi64x((long long)0xdabe95afc7875f40ULL,
                                        (long long)0xe05dd497ca393ae4ULL);

    __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48));
    x0 = _mm_xor_si128(x0, _mm_set_epi64x(0, (long long)crc));

    size_t off = 64;
    while (off + 64 <= len) {
        __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + off + 0));
        __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + off + 16));
        __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + off + 32));
        __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + off + 48));

        __m128i t0 = _mm_clmulepi64_si128(x0, k512, 0x00);
        __m128i t1 = _mm_clmulepi64_si128(x1, k512, 0x00);
        __m128i t2 = _mm_clmulepi64_si128(x2, k512, 0x00);
        __m128i t3 = _mm_clmulepi64_si128(x3, k512, 0x00);

        x0 = _mm_xor_si128(_mm_xor_si128(t0, _mm_clmulepi64_si128(x0, k512, 0x11)), y0);
        x1 = _mm_xor_si128(_mm_xor_si128(t1, _mm_clmulepi64_si128(x1, k512, 0x11)), y1);
        x2 = _mm_xor_si128(_mm_xor_si128(t2, _mm_clmulepi64_si128(x2, k512, 0x11)), y2);
        x3 = _mm_xor_si128(_mm_xor_si128(t3, _mm_clmulepi64_si128(x3, k512, 0x11)), y3);
        off += 64;
    }

    x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x0, k128, 0x00),
                                     _mm_clmulepi64_si128(x0, k128, 0x11)), x1);
    x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x1, k128, 0x00),
                                     _mm_clmulepi64_si128(x1, k128, 0x11)), x2);
    x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x2, k128, 0x00),
                                     _mm_clmulepi64_si128(x2, k128, 0x11)), x3);

    while (off + 16 <= len) {
        __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + off));
        x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, k128, 0x00),
                                         _mm_clmulepi64_si128(x3, k128, 0x11)), y);
        off += 16;
    }

    alignas(16) uint8_t rem[16];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(rem), x3);
    uint64_t out = crc64_ecma_table_update(0ULL, rem, 16);
    if (off < len) {
        out = crc64_ecma_table_update(out, data + off, len - off);
    }
    return out;
}
#endif

inline uint64_t crc64_ecma_update(uint64_t crc, const uint8_t* data, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    if (len >= 64 && cpu_has_pclmulqdq()) {
        return crc64_ecma_pclmul_update(crc, data, len);
    }
#endif
    return crc64_ecma_table_update(crc, data, len);
}

inline uint64_t crc64_ecma(const uint8_t* data, size_t len) {
    return crc64_ecma_update(0xFFFFFFFFFFFFFFFFULL, data, len) ^ 0xFFFFFFFFFFFFFFFFULL;
}

inline std::string hex_u64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)v);
    return std::string(buf);
}

inline std::string hash_fingerprint_hex(const std::string& s) {
    auto fnv = [](const std::string& in, uint64_t seed) -> uint64_t {
        uint64_t h = seed;
        for (unsigned char c : in) {
            h ^= (uint64_t)c;
            h *= 1099511628211ULL;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return h;
    };
    const uint64_t h1 = fnv(s, 14695981039346656037ULL);
    const uint64_t h2 = fnv(s, 0x9e3779b97f4a7c15ULL);
    return hex_u64(h1) + hex_u64(h2);
}

inline void append_path_stat_to_fp(std::string& out, const char* tag, const std::string& path) {
    namespace fs = std::filesystem;
    out += tag;
    out.push_back('=');
    if (path.empty()) {
        out += "none;";
        return;
    }
    std::error_code ec;
    fs::path p(path);
    if (fs::is_directory(p, ec)) {
        std::vector<std::pair<std::string, fs::path>> files;
        for (fs::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
            const auto& entry = *it;
            std::error_code rec;
            if (!entry.is_regular_file(rec) || rec) continue;
            std::string name = entry.path().filename().string();
            const bool relevant =
                (name == "params.json") ||
                (name.size() >= 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0) ||
                (name.size() >= 5 && name.compare(name.size() - 5, 5, ".gguf") == 0);
            if (relevant) files.push_back({name, entry.path()});
        }
        std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& kv : files) {
            const uint64_t sz = (uint64_t)fs::file_size(kv.second, ec);
            const auto wt = fs::last_write_time(kv.second, ec);
            const int64_t mt = ec ? 0LL : (int64_t)wt.time_since_epoch().count();
            out += kv.first + ":" + std::to_string(sz) + ":" + std::to_string(mt) + ",";
        }
    } else if (fs::is_regular_file(p, ec)) {
        const uint64_t sz = (uint64_t)fs::file_size(p, ec);
        const auto wt = fs::last_write_time(p, ec);
        const int64_t mt = ec ? 0LL : (int64_t)wt.time_since_epoch().count();
        out += p.filename().string() + ":" + std::to_string(sz) + ":" + std::to_string(mt);
    } else {
        out += "missing";
    }
    out.push_back(';');
}

struct BinWriter {
    std::vector<uint8_t> buf;

    void write_bytes(const void* p, size_t n) {
        if (n == 0) return;
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    void write_u8(uint8_t v)   { write_bytes(&v, 1); }
    void write_i32(int32_t v)  { write_bytes(&v, 4); }
    void write_u32(uint32_t v) { write_bytes(&v, 4); }
    void write_u64(uint64_t v) { write_bytes(&v, 8); }

    void write_u8_vec(const std::vector<uint8_t>& v) {
        write_u64((uint64_t)v.size());
        if (!v.empty()) write_bytes(v.data(), v.size());
    }
    void write_i32_vec(const std::vector<int>& v) {
        write_u64((uint64_t)v.size());
        if (!v.empty()) write_bytes(v.data(), v.size() * sizeof(int32_t));
    }
    void write_i32_vec_raw(const std::vector<int32_t>& v) {
        write_u64((uint64_t)v.size());
        if (!v.empty()) write_bytes(v.data(), v.size() * sizeof(int32_t));
    }
    void write_u16_vec(const std::vector<uint16_t>& v) {
        write_u64((uint64_t)v.size());
        if (!v.empty()) write_bytes(v.data(), v.size() * sizeof(uint16_t));
    }
};

struct BinReader {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    size_t pos = 0;

    bool read_bytes(void* dst, size_t n) {
        if (n > len - pos) return false;
        if (n > 0) std::memcpy(dst, ptr + pos, n);
        pos += n;
        return true;
    }
    bool read_u8(uint8_t& v)   { return read_bytes(&v, 1); }
    bool read_i32(int32_t& v)  { return read_bytes(&v, 4); }
    bool read_u32(uint32_t& v) { return read_bytes(&v, 4); }
    bool read_u64(uint64_t& v) { return read_bytes(&v, 8); }

    bool read_u8_vec(std::vector<uint8_t>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > len - pos) return false;
        const size_t sz = (size_t)n;
        v.assign(ptr + pos, ptr + pos + sz);
        pos += sz;
        return true;
    }
    bool read_i32_vec(std::vector<int>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > (len - pos) / sizeof(int32_t)) return false;
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n * sizeof(int32_t));
    }
    bool read_i32_vec_raw(std::vector<int32_t>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > (len - pos) / sizeof(int32_t)) return false;
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n * sizeof(int32_t));
    }
    bool read_u16_vec(std::vector<uint16_t>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > (len - pos) / sizeof(uint16_t)) return false;
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n * sizeof(uint16_t));
    }
    bool at_end() const { return pos == len; }
};

struct FileHeader32 {
    char     magic[8];
    uint32_t version;
    uint32_t kind;
    uint64_t payload_size;
    uint64_t checksum64;
};
static_assert(sizeof(FileHeader32) == 32, "FileHeader32 must be 32 bytes");

inline bool atomic_rename_file(const std::filesystem::path& tmp, const std::filesystem::path& dst) {
#ifdef _WIN32
    return ::MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    return !ec;
#endif
}

inline bool write_framed_file(const std::filesystem::path& dst,
                              const char magic[8], uint32_t kind,
                              const std::vector<uint8_t>& payload,
                              size_t& out_file_bytes) {
    namespace fs = std::filesystem;
    fs::path tmp = dst;
    tmp += ".nctmp";
    FileHeader32 hdr{};
    std::memcpy(hdr.magic, magic, 8);
    hdr.version = kNcChatFormatVersion;
    hdr.kind = kind;
    hdr.payload_size = (uint64_t)payload.size();
    hdr.checksum64 = crc64_ecma(payload.data(), payload.size());

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!payload.empty()) {
            ofs.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
        }
        ofs.flush();
        if (!ofs.good()) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return false;
        }
    }
    if (!atomic_rename_file(tmp, dst)) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    out_file_bytes = sizeof(hdr) + payload.size();
    return true;
}

inline std::FILE* open_file_rb(const std::filesystem::path& src) {
#ifdef _WIN32
    return ::_wfopen(src.wstring().c_str(), L"rb");
#else
    return std::fopen(src.c_str(), "rb");
#endif
}

struct StreamBinReader {
    std::FILE* fp = nullptr;
    size_t remaining = 0;
    uint64_t crc = 0xFFFFFFFFFFFFFFFFULL;

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining) return false;
        if (n == 0) return true;
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < n) {
            const size_t r = std::fread(out + got, 1, n - got, fp);
            if (r == 0) return false;
            got += r;
        }
        remaining -= n;
        crc = crc64_ecma_update(crc, out, n);
        return true;
    }
    bool read_u8(uint8_t& v)   { return read_bytes(&v, 1); }
    bool read_i32(int32_t& v)  { return read_bytes(&v, 4); }
    bool read_u32(uint32_t& v) { return read_bytes(&v, 4); }
    bool read_u64(uint64_t& v) { return read_bytes(&v, 8); }

    bool read_u8_vec(std::vector<uint8_t>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > remaining) return false;
        if (n == 0) { v.clear(); return true; }
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n);
    }
    bool read_i32_vec(std::vector<int>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > remaining / sizeof(int32_t)) return false;
        if (n == 0) { v.clear(); return true; }
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n * sizeof(int32_t));
    }
    bool read_i32_vec_raw(std::vector<int32_t>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > remaining / sizeof(int32_t)) return false;
        if (n == 0) { v.clear(); return true; }
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n * sizeof(int32_t));
    }
    bool read_u16_vec(std::vector<uint16_t>& v) {
        uint64_t n = 0;
        if (!read_u64(n) || n > remaining / sizeof(uint16_t)) return false;
        if (n == 0) { v.clear(); return true; }
        v.resize((size_t)n);
        return read_bytes(v.data(), (size_t)n * sizeof(uint16_t));
    }
    bool at_end() const { return remaining == 0; }
    uint64_t finish_crc() const { return crc ^ 0xFFFFFFFFFFFFFFFFULL; }
};

template <typename Fn>
inline bool read_framed_file_stream(const std::filesystem::path& src,
                                    const char expected_magic[8], uint32_t expected_kind,
                                    Fn&& parse_fn) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const uint64_t fsz = fs::file_size(src, ec);
    if (ec || fsz < sizeof(FileHeader32)) return false;

    std::FILE* fp = open_file_rb(src);
    if (!fp) return false;
    struct FileCloser {
        std::FILE* f;
        ~FileCloser() { if (f) std::fclose(f); }
    } closer{fp};
    (void)std::setvbuf(fp, nullptr, _IONBF, 0);

    FileHeader32 hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    if (std::memcmp(hdr.magic, expected_magic, 8) != 0) return false;
    if (hdr.version != kNcChatFormatVersion) return false;
    if (expected_kind != 0 && hdr.kind != expected_kind) return false;
    if (hdr.payload_size != fsz - sizeof(FileHeader32)) return false;

    StreamBinReader r{fp, (size_t)hdr.payload_size, 0xFFFFFFFFFFFFFFFFULL};
    if (!parse_fn(r)) return false;
    return r.at_end() && r.finish_crc() == hdr.checksum64;
}

inline bool read_framed_file(const std::filesystem::path& src,
                             const char expected_magic[8], uint32_t expected_kind,
                             std::vector<uint8_t>& out_payload,
                             size_t* out_file_bytes = nullptr) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const uint64_t fsz = fs::file_size(src, ec);
    if (ec || fsz < sizeof(FileHeader32)) return false;

    std::FILE* fp = open_file_rb(src);
    if (!fp) return false;
    struct FileCloser {
        std::FILE* f;
        ~FileCloser() { if (f) std::fclose(f); }
    } closer{fp};
    (void)std::setvbuf(fp, nullptr, _IONBF, 0);

    FileHeader32 hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    if (std::memcmp(hdr.magic, expected_magic, 8) != 0) return false;
    if (hdr.version != kNcChatFormatVersion) return false;
    if (expected_kind != 0 && hdr.kind != expected_kind) return false;
    if (hdr.payload_size != fsz - sizeof(FileHeader32)) return false;

    const size_t n = (size_t)hdr.payload_size;
    std::unique_ptr<uint8_t[]> raw;
    if (n > 0) {
        raw.reset(new (std::nothrow) uint8_t[n]);
        if (!raw) return false;
        size_t got = 0;
        while (got < n) {
            const size_t r = std::fread(raw.get() + got, 1, n - got, fp);
            if (r == 0) return false;
            got += r;
        }
    }
    const uint64_t got_crc = crc64_ecma(raw.get(), n);
    if (got_crc != hdr.checksum64) return false;
    try {
        out_payload.assign(raw.get(), raw.get() + n);
    } catch (...) {
        out_payload.clear();
        return false;
    }
    if (out_file_bytes) *out_file_bytes = (size_t)fsz;
    return true;
}

inline std::vector<uint8_t> serialize_segment(const NcKvSegmentData& seg) {
    BinWriter w;
    w.buf.reserve(13u + seg.layers.size() * 40u + seg.byte_size());
    w.write_u8(seg.is_mtp ? 1u : 0u);
    w.write_i32(seg.row_begin);
    w.write_i32(seg.row_end);
    w.write_u32((uint32_t)seg.layers.size());
    for (const auto& l : seg.layers) {
        w.write_u8_vec(l.k_codes);
        w.write_u8_vec(l.v_codes);
        w.write_u8_vec(l.tok_meta);
        w.write_u8_vec(l.idx_k);
        w.write_u8_vec(l.grp_meta);
    }
    return std::move(w.buf);
}

template <typename Reader>
inline bool deserialize_segment_from(Reader& r, NcKvSegmentData& out) {
    uint8_t is_mtp = 0;
    uint32_t n_layers = 0;
    if (!r.read_u8(is_mtp) || !r.read_i32(out.row_begin) || !r.read_i32(out.row_end) || !r.read_u32(n_layers)) {
        return false;
    }
    if (out.row_begin < 0 || out.row_end <= out.row_begin ||
        (out.row_begin % kNcChatGroupRows) != 0 || (out.row_end % kNcChatGroupRows) != 0 ||
        n_layers > 256) {
        return false;
    }
    out.is_mtp = (is_mtp != 0);
    out.layers.resize(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        auto& l = out.layers[i];
        if (!r.read_u8_vec(l.k_codes) || !r.read_u8_vec(l.v_codes) ||
            !r.read_u8_vec(l.tok_meta) || !r.read_u8_vec(l.idx_k) || !r.read_u8_vec(l.grp_meta)) {
            return false;
        }
    }
    return r.at_end();
}

inline bool deserialize_segment(const std::vector<uint8_t>& bytes, NcKvSegmentData& out) {
    BinReader r{bytes.data(), bytes.size(), 0};
    return deserialize_segment_from(r, out);
}

inline std::vector<uint8_t> serialize_checkpoint(const NcCheckpointData& cp) {
    BinWriter w;
    w.buf.reserve(36u + cp.gdp.size() * 32u + cp.byte_size());
    w.write_i32(cp.pos);
    w.write_i32(cp.mtp_pos);
    w.write_i32_vec(cp.tokens);
    w.write_i32_vec(cp.mtp_tokens);
    w.write_u32((uint32_t)cp.gdp.size());
    for (const auto& g : cp.gdp) {
        w.write_u8_vec(g.q_conv);
        w.write_u8_vec(g.k_conv);
        w.write_u8_vec(g.v_conv);
        w.write_u8_vec(g.ssm);
    }
    w.write_u16_vec(cp.saved_last_h);
    return std::move(w.buf);
}

template <typename Reader>
inline bool deserialize_checkpoint_from(Reader& r, NcCheckpointData& out) {
    uint32_t n_gdp = 0;
    if (!r.read_i32(out.pos) || !r.read_i32(out.mtp_pos) ||
        !r.read_i32_vec(out.tokens) || !r.read_i32_vec(out.mtp_tokens) || !r.read_u32(n_gdp)) {
        return false;
    }
    if (out.pos <= 0 || (int)out.tokens.size() != out.pos || out.mtp_pos < 0 ||
        (int)out.mtp_tokens.size() != out.mtp_pos || n_gdp > 256) {
        return false;
    }
    out.gdp.resize(n_gdp);
    for (uint32_t i = 0; i < n_gdp; ++i) {
        auto& g = out.gdp[i];
        if (!r.read_u8_vec(g.q_conv) || !r.read_u8_vec(g.k_conv) ||
            !r.read_u8_vec(g.v_conv) || !r.read_u8_vec(g.ssm)) {
            return false;
        }
    }
    if (!r.read_u16_vec(out.saved_last_h)) return false;
    return r.at_end();
}

inline bool deserialize_checkpoint(const std::vector<uint8_t>& bytes, NcCheckpointData& out) {
    BinReader r{bytes.data(), bytes.size(), 0};
    return deserialize_checkpoint_from(r, out);
}

inline std::vector<uint8_t> serialize_tail(const NcKvTailData& t) {
    BinWriter w;
    w.buf.reserve(21u + (t.dsa_layers.size() + (t.has_mtp ? 1u : 0u)) * 64u + t.byte_size());
    w.write_i32(t.trunk_tail_begin);
    w.write_i32(t.trunk_pos);
    w.write_i32(t.mtp_tail_begin);
    w.write_i32(t.mtp_pos);
    w.write_u32((uint32_t)t.dsa_layers.size());
    auto write_layer = [&](const NcDsaLayerTail& l) {
        w.write_u8_vec(l.k_rows);
        w.write_u8_vec(l.v_rows);
        w.write_u8_vec(l.idx_k);
        w.write_u8_vec(l.k_stage);
        w.write_u8_vec(l.v_stage);
        w.write_i32_vec_raw(l.meta);
        w.write_u8_vec(l.idx_stage);
        w.write_i32_vec_raw(l.idx_meta);
    };
    for (const auto& l : t.dsa_layers) write_layer(l);
    w.write_u8(t.has_mtp ? 1u : 0u);
    if (t.has_mtp) write_layer(t.mtp_layer);
    return std::move(w.buf);
}

template <typename Reader>
inline bool deserialize_tail_from(Reader& r, NcKvTailData& out) {
    uint32_t n_dsa = 0;
    if (!r.read_i32(out.trunk_tail_begin) || !r.read_i32(out.trunk_pos) ||
        !r.read_i32(out.mtp_tail_begin) || !r.read_i32(out.mtp_pos) || !r.read_u32(n_dsa)) {
        return false;
    }
    if (out.trunk_tail_begin < 0 || out.trunk_pos < out.trunk_tail_begin ||
        (out.trunk_tail_begin % kNcChatGroupRows) != 0 ||
        out.mtp_tail_begin < 0 || out.mtp_pos < out.mtp_tail_begin ||
        (out.mtp_tail_begin % kNcChatGroupRows) != 0 || n_dsa > 256) {
        return false;
    }
    auto read_layer = [&](NcDsaLayerTail& l) -> bool {
        return r.read_u8_vec(l.k_rows) && r.read_u8_vec(l.v_rows) &&
               r.read_u8_vec(l.idx_k) && r.read_u8_vec(l.k_stage) &&
               r.read_u8_vec(l.v_stage) && r.read_i32_vec_raw(l.meta) &&
               r.read_u8_vec(l.idx_stage) && r.read_i32_vec_raw(l.idx_meta);
    };
    out.dsa_layers.resize(n_dsa);
    for (uint32_t i = 0; i < n_dsa; ++i) {
        if (!read_layer(out.dsa_layers[i])) return false;
    }
    uint8_t has_mtp = 0;
    if (!r.read_u8(has_mtp)) return false;
    out.has_mtp = (has_mtp != 0);
    if (out.has_mtp) {
        if (!read_layer(out.mtp_layer)) return false;
    }
    return r.at_end();
}

inline bool deserialize_tail(const std::vector<uint8_t>& bytes, NcKvTailData& out) {
    BinReader r{bytes.data(), bytes.size(), 0};
    return deserialize_tail_from(r, out);
}

}  // namespace chat_store_detail

struct NcChatStoreConfig {
    std::string chat_dir;
    std::string fingerprint;
    uint64_t ram_budget_bytes = 0;
    uint64_t ssd_budget_bytes = 65536ULL * 1024ULL * 1024ULL;
    int checkpoint_every = 28672;
    int min_tokens = kNcChatMinTokens;
    int min_ssd_delta = kNcChatMinSsdDelta;
    int min_seg_rows = kNcChatMinSegRows;
    bool quiet = false;
    int64_t debug_write_delay_ms = 0;  // test hook for shutdown deadline / concurrency tests
};

struct NcChatSaveInput {
    uint64_t parent_chat_id = 0;
    int cur_pos = 0;
    int mtp_pos = 0;
    std::vector<int> tokens;
    std::vector<int> mtp_tokens;
    std::vector<NcSlotSegRef> reused_trunk_segs;
    std::shared_ptr<const NcKvSegmentData> new_trunk_seg;
    std::vector<NcSlotSegRef> reused_mtp_segs;
    std::shared_ptr<const NcKvSegmentData> new_mtp_seg;
    std::vector<NcExportedCheckpoint> checkpoints;
    std::shared_ptr<const NcKvTailData> tail;
    bool force_ssd = false;
    int64_t backpressure_timeout_ms = -1;  // <0 = unbounded wait, >=0 = max wait in ms
};

struct NcChatSaveResult {
    bool saved = false;
    uint64_t chat_id = 0;
    int saved_trunk_rows = 0;
    std::vector<NcSlotSegRef> trunk_segs;
    int saved_mtp_rows = 0;
    std::vector<NcSlotSegRef> mtp_segs;
    std::vector<std::pair<int, uint64_t>> ckpt_part_ids;
};

struct NcChatMatch {
    uint64_t chat_id = 0;
    uint64_t ckpt_part_id = 0;
    int matched_pos = 0;
    int matched_mtp_pos = 0;
    bool in_ram = false;
};

struct NcChatStoreStats {
    size_t ram_chats = 0;
    size_t ssd_chats = 0;
    size_t total_chats = 0;
    uint64_t ram_bytes = 0;
    uint64_t ssd_bytes = 0;
    uint64_t total_ssd_written_bytes = 0;
    size_t pending_writes = 0;
};

class NcChatStore {
public:
    NcChatStore() = default;
    ~NcChatStore() { shutdown(kNcChatShutdownSec * 1000LL); }

    NcChatStore(const NcChatStore&) = delete;
    NcChatStore& operator=(const NcChatStore&) = delete;

    bool init(const NcChatStoreConfig& cfg, std::string& err) {
        shutdown(kNcChatShutdownSec * 1000LL);
        cfg_ = cfg;
        enabled_ = (!cfg_.chat_dir.empty() || cfg_.ram_budget_bytes > 0);
        if (!enabled_) return true;

        ssd_active_ = false;
        if (!cfg_.chat_dir.empty()) {
            namespace fs = std::filesystem;
            const std::string fp_hex = cfg_.fingerprint.empty()
                ? "00000000000000000000000000000000"
                : cfg_.fingerprint;
            fp_dir_ = fs::path(cfg_.chat_dir) / ("fp_" + fp_hex);
            std::error_code ec;
            fs::create_directories(fp_dir_, ec);
            if (ec) {
                std::fprintf(stderr, "[nc-store] WARNING: cannot create %s (%s); running without SSD\n",
                             fp_dir_.string().c_str(), ec.message().c_str());
                std::fflush(stderr);
            } else if (!acquire_lock(fp_dir_ / "lock")) {
                std::fprintf(stderr, "[nc-store] WARNING: %s is locked by another process; running without SSD\n",
                             fp_dir_.string().c_str());
                std::fflush(stderr);
            } else {
                ssd_active_ = true;
                load_existing_ssd_state();
                writer_stop_ = false;
                abort_writes_.store(false, std::memory_order_release);
                writer_thread_ = std::thread([this]() { writer_loop(); });
            }
        }
        if (!ssd_active_ && cfg_.ram_budget_bytes == 0) {
            enabled_ = false;
            return true;
        }
        (void)err;
        return true;
    }

    bool enabled() const noexcept { return enabled_; }
    bool ssd_active() const noexcept { return ssd_active_; }
    const std::filesystem::path& fingerprint_dir() const noexcept { return fp_dir_; }

    // Cheap pre-check before exporting GPU state into a save input.
    bool would_save(const std::vector<int>& tokens, bool force_ssd) const {
        if (!enabled_) return false;
        const int cur_pos = (int)tokens.size();
        if (cur_pos < cfg_.min_tokens) return false;
        const bool ssd_only_mode = (cfg_.ram_budget_bytes == 0 && ssd_active_);
        if (!ssd_only_mode && !force_ssd) return true;
        if (!ssd_active_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int best_ssd_pos = best_ssd_prefix_pos_locked(tokens);
        return (cur_pos - best_ssd_pos) >= cfg_.min_ssd_delta;
    }

    // Compute which existing segments from a slot are still live in the store and where export must start.
    void plan_slot_export(const std::vector<NcSlotSegRef>& slot_segs,
                          int cur_complete_rows,
                          std::vector<NcSlotSegRef>& out_keep_segs,
                          int& out_export_from) const {
        std::lock_guard<std::mutex> lk(mu_);
        out_keep_segs.clear();
        int covered = 0;
        for (const auto& r : slot_segs) {
            if (r.row_begin != covered || r.row_end <= r.row_begin || r.row_end > cur_complete_rows) break;
            if (!part_available_locked(r.part_id)) break;
            out_keep_segs.push_back(r);
            covered = r.row_end;
        }
        // Replace a trailing short segment (< min_seg_rows) when new complete rows exist beyond it.
        if (!out_keep_segs.empty() && cur_complete_rows > covered) {
            const auto& back = out_keep_segs.back();
            if (back.row_end - back.row_begin < cfg_.min_seg_rows) {
                covered = back.row_begin;
                out_keep_segs.pop_back();
            }
        }
        out_export_from = covered;
    }

    bool has_exact_prefix_checkpoint(const std::vector<int>& tokens) const {
        if (!enabled_ || tokens.empty()) return false;
        const int target_len = (int)tokens.size();
        std::lock_guard<std::mutex> lk(mu_);
        auto check_ver = [&](const ChatVersion* v) -> bool {
            if (!v || (int)v->tokens.size() < target_len) return false;
            bool has_cp = false;
            for (const auto& cp : v->checkpoints) {
                if (cp.pos == target_len) { has_cp = true; break; }
            }
            if (!has_cp) return false;
            for (int i = 0; i < target_len; ++i) {
                if (!nc_token_eq(v->tokens[(size_t)i], tokens[(size_t)i])) return false;
            }
            return true;
        };
        for (const auto& kv : chats_) {
            const ChatEntry& c = kv.second;
            if (check_ver(c.ram.get()) || check_ver(c.pending.get()) || check_ver(c.ssd.get())) return true;
        }
        return false;
    }

    NcChatMatch find_best_match(const int* prompt, int prompt_len, bool mtp_loaded) const {
        NcChatMatch best;
        if (!enabled_ || !prompt || prompt_len <= 1) return best;
        const int max_match = prompt_len - 1;
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t best_lru = 0;
        auto consider = [&](const ChatEntry& c, const ChatVersion* v, bool v_in_ram) {
            if (!v || v->tail_part_id == 0) return;
            for (const auto& cp : v->checkpoints) {
                if (cp.pos <= 0 || cp.pos > max_match || cp.pos > (int)v->tokens.size()) continue;
                if (cp.pos < best.matched_pos) continue;
                if (cp.pos == best.matched_pos && (!v_in_ram || best.in_ram) && c.lru_counter <= best_lru) continue;
                if (mtp_loaded && (cp.mtp_pos < 0 || cp.mtp_pos > (int)v->mtp_tokens.size())) continue;
                if (!segments_cover_locked(v->trunk_segs, (cp.pos / kNcChatGroupRows) * kNcChatGroupRows)) continue;
                if (mtp_loaded && !segments_cover_locked(v->mtp_segs, (cp.mtp_pos / kNcChatGroupRows) * kNcChatGroupRows)) continue;
                if (!part_available_locked(cp.part_id) || !part_available_locked(v->tail_part_id)) continue;
                bool eq = true;
                for (int i = 0; i < cp.pos; ++i) {
                    if (!nc_token_eq(v->tokens[(size_t)i], prompt[i])) { eq = false; break; }
                }
                if (!eq) continue;
                best.chat_id = c.chat_id;
                best.ckpt_part_id = cp.part_id;
                best.matched_pos = cp.pos;
                best.matched_mtp_pos = cp.mtp_pos;
                best.in_ram = v_in_ram;
                best_lru = c.lru_counter;
            }
        };
        for (const auto& kv : chats_) {
            const ChatEntry& c = kv.second;
            consider(c, c.ram.get(), true);
            consider(c, c.pending.get(), true);
            consider(c, c.ssd.get(), false);
        }
        return best;
    }

    NcChatSaveResult save_chat(const NcChatSaveInput& in) {
        NcChatSaveResult res;
        if (!enabled_) return res;
        if (in.cur_pos < cfg_.min_tokens || (int)in.tokens.size() != in.cur_pos || !in.tail) return res;
        const auto t0 = std::chrono::steady_clock::now();

        std::unique_lock<std::mutex> lk(mu_);

        const bool ssd_only_mode = (cfg_.ram_budget_bytes == 0 && ssd_active_);
        const bool go_ssd = ssd_active_ && (ssd_only_mode || in.force_ssd);
        if (in.force_ssd && !ssd_active_) return res;

        // Check the 4,096-token SSD delta rule before creating any parts when going straight to SSD.
        if (go_ssd) {
            const int best_ssd_pos = best_ssd_prefix_pos_locked(in.tokens);
            if (in.cur_pos - best_ssd_pos < cfg_.min_ssd_delta) {
                return res;
            }
        }

        // Reject if any reused segment was evicted between plan_slot_export and save_chat.
        for (const auto& r : in.reused_trunk_segs) {
            if (!part_available_locked(r.part_id)) return res;
        }
        for (const auto& r : in.reused_mtp_segs) {
            if (!part_available_locked(r.part_id)) return res;
        }

        const uint64_t replace_id = find_chat_to_replace_locked(in.parent_chat_id, in.tokens);

        // Build segment lists (reused + optional new segment).
        int rows_new = 0;
        std::vector<NcSlotSegRef> trunk_segs = in.reused_trunk_segs;
        if (in.new_trunk_seg && in.new_trunk_seg->row_end > in.new_trunk_seg->row_begin) {
            auto p = create_part_locked(NcPartKind::Segment, in.new_trunk_seg->byte_size());
            p->seg = in.new_trunk_seg;
            p->in_ram = true;
            ram_used_bytes_ += p->ram_bytes;
            trunk_segs.push_back({p->id, in.new_trunk_seg->row_begin, in.new_trunk_seg->row_end});
            rows_new += (in.new_trunk_seg->row_end - in.new_trunk_seg->row_begin);
        }

        std::vector<NcSlotSegRef> mtp_segs = in.reused_mtp_segs;
        if (in.new_mtp_seg && in.new_mtp_seg->row_end > in.new_mtp_seg->row_begin) {
            auto p = create_part_locked(NcPartKind::Segment, in.new_mtp_seg->byte_size());
            p->seg = in.new_mtp_seg;
            p->in_ram = true;
            ram_used_bytes_ += p->ram_bytes;
            mtp_segs.push_back({p->id, in.new_mtp_seg->row_begin, in.new_mtp_seg->row_end});
        }

        // Register / reuse checkpoints.
        int ckpt_new = 0;
        std::vector<ChatCkptRef> ckpts;
        ckpts.reserve(in.checkpoints.size());
        for (const auto& ec : in.checkpoints) {
            if (!ec.data || ec.pos <= 0) continue;
            uint64_t pid = 0;
            if (ec.part_id != 0 && part_available_locked(ec.part_id)) {
                pid = ec.part_id;
            } else {
                pid = find_existing_ckpt_part_locked(ec.pos, ec.data->tokens, ec.mtp_pos, ec.data->mtp_tokens);
            }
            if (pid == 0) {
                auto p = create_part_locked(NcPartKind::Checkpoint, ec.data->byte_size());
                p->ckpt = ec.data;
                p->in_ram = true;
                ram_used_bytes_ += p->ram_bytes;
                pid = p->id;
                ++ckpt_new;
            }
            ckpts.push_back({pid, ec.pos, ec.mtp_pos, ec.created_seq});
            res.ckpt_part_ids.push_back({ec.pos, pid});
        }

        // Create tail part (always written anew).
        auto tail_p = create_part_locked(NcPartKind::Tail, in.tail->byte_size());
        tail_p->tail = in.tail;
        tail_p->in_ram = true;
        ram_used_bytes_ += tail_p->ram_bytes;

        auto ver = std::make_shared<ChatVersion>();
        ver->pos = in.cur_pos;
        ver->mtp_pos = in.mtp_pos;
        ver->tokens = in.tokens;
        ver->mtp_tokens = in.mtp_tokens;
        ver->trunk_segs = trunk_segs;
        ver->mtp_segs = mtp_segs;
        ver->checkpoints = std::move(ckpts);
        ver->tail_part_id = tail_p->id;
        ver->part_ids = collect_version_part_ids(*ver);

        const uint64_t cid = (replace_id != 0) ? replace_id : next_chat_id_++;
        ChatEntry& ce = chats_[cid];
        ce.chat_id = cid;
        ce.lru_counter = ++lru_counter_;

        size_t chat_bytes = 0;
        for (uint64_t pid : ver->part_ids) {
            auto pit = parts_.find(pid);
            if (pit != parts_.end()) chat_bytes += std::max(pit->second->ram_bytes, pit->second->disk_bytes);
        }

        if (go_ssd) {
            const bool enqueued = enqueue_ssd_write_locked(
                lk, cid, ver, /*no_backpressure=*/false, in.backpressure_timeout_ms);
            auto cit = chats_.find(cid);
            if (enqueued) {
                if (cit != chats_.end()) {
                    set_ram_version_locked(cit->second, nullptr);
                }
                release_unreferenced_parts_locked();
            } else {
                if (cit != chats_.end() && !cit->second.ram && !cit->second.pending && !cit->second.ssd) {
                    chats_.erase(cit);
                }
                release_unreferenced_parts_locked();
                return res;
            }
        } else {
            set_ram_version_locked(ce, ver);
            release_unreferenced_parts_locked();
            enforce_ram_budget_locked(lk, cid);
            if (chats_.find(cid) == chats_.end()) return res;  // larger than the whole RAM budget, no SSD copy
        }

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (!cfg_.quiet) {
            std::fprintf(stderr,
                         "[nc-store] save chat=%llu len=%d rows_new=%d ckpt_new=%d size=%.2f MiB time=%.1f ms ssd_total=%.2f MiB\n",
                         (unsigned long long)cid, in.cur_pos, rows_new, ckpt_new,
                         (double)chat_bytes / (1024.0 * 1024.0), ms,
                         (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
            std::fflush(stderr);
        }

        res.saved = true;
        res.chat_id = cid;
        res.saved_trunk_rows = trunk_segs.empty() ? 0 : trunk_segs.back().row_end;
        res.trunk_segs = std::move(trunk_segs);
        res.saved_mtp_rows = mtp_segs.empty() ? 0 : mtp_segs.back().row_end;
        res.mtp_segs = std::move(mtp_segs);
        return res;
    }

    bool load_restore_plan(uint64_t chat_id, uint64_t ckpt_part_id, bool mtp_loaded,
                           NcSlotRestorePlan& out, std::string& err) {
        out = NcSlotRestorePlan{};
        if (!enabled_) { err = "chat store disabled"; return false; }
        const auto t0 = std::chrono::steady_clock::now();

        std::shared_ptr<const ChatVersion> ver;
        std::vector<NcSlotSegRef> need_trunk_refs;
        std::vector<NcSlotSegRef> need_mtp_refs;
        std::vector<ChatCkptRef> all_ckpt_refs;
        std::vector<std::shared_ptr<const NcKvSegmentData>> pre_trunk;
        std::vector<std::shared_ptr<const NcKvSegmentData>> pre_mtp;
        std::shared_ptr<const NcKvTailData> pre_tail;
        std::shared_ptr<const NcCheckpointData> pre_target_ckpt;
        std::vector<std::shared_ptr<const NcCheckpointData>> pre_all_ckpts;
        struct DiskLoadTask {
            enum class Slot { TrunkSeg, MtpSeg, Tail, TargetCkpt, AuxCkpt } slot;
            size_t index = 0;
            std::filesystem::path path;
        };
        std::vector<DiskLoadTask> disk_tasks;
        int target_pos = 0;
        int target_mtp_pos = 0;
        bool is_live_end = false;
        struct Pin {
            NcChatStore* store;
            std::shared_ptr<const ChatVersion> ver;
            ~Pin() {
                if (!ver) return;
                std::lock_guard<std::mutex> lk(store->mu_);
                store->ref_version_pending_locked(ver, -1);
                store->release_unreferenced_parts_locked();
            }
        } pin{this, nullptr};

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = chats_.find(chat_id);
            if (it == chats_.end()) { err = "chat not found"; return false; }
            ChatEntry& c = it->second;

            auto pick_ver = [&](const std::shared_ptr<const ChatVersion>& cand) -> bool {
                if (!cand) return false;
                for (const auto& cp : cand->checkpoints) {
                    if (cp.part_id == ckpt_part_id && cp.pos > 0) {
                        ver = cand;
                        target_pos = cp.pos;
                        target_mtp_pos = cp.mtp_pos;
                        return true;
                    }
                }
                return false;
            };
            if (!pick_ver(c.ram) && !pick_ver(c.pending) && !pick_ver(c.ssd)) {
                err = "checkpoint not found";
                return false;
            }
            c.lru_counter = ++lru_counter_;
            ref_version_pending_locked(ver, +1);  // the writer may evict this chat while its files are read
            pin.ver = ver;
            is_live_end = (target_pos == ver->pos && (!mtp_loaded || target_mtp_pos == ver->mtp_pos));

            auto queue_if_on_ssd = [&](uint64_t pid, NcPartKind kind, DiskLoadTask::Slot slot, size_t idx) {
                if (!ssd_active_) return;
                auto pit = parts_.find(pid);
                if (pit != parts_.end() && pit->second->on_ssd) {
                    disk_tasks.push_back({slot, idx, part_path(pid, kind)});
                }
            };

            const int trunk_need_end = is_live_end
                ? ((target_pos / kNcChatGroupRows) * kNcChatGroupRows)
                : nc_round_up_128(target_pos);
            for (const auto& r : ver->trunk_segs) {
                if (r.row_begin < trunk_need_end) {
                    const size_t idx = need_trunk_refs.size();
                    need_trunk_refs.push_back(r);
                    auto pit = parts_.find(r.part_id);
                    auto seg = (pit != parts_.end()) ? pit->second->seg : nullptr;
                    pre_trunk.push_back(seg);
                    if (!seg) queue_if_on_ssd(r.part_id, NcPartKind::Segment, DiskLoadTask::Slot::TrunkSeg, idx);
                }
            }
            if (mtp_loaded) {
                const int mtp_need_end = is_live_end
                    ? ((target_mtp_pos / kNcChatGroupRows) * kNcChatGroupRows)
                    : nc_round_up_128(target_mtp_pos);
                for (const auto& r : ver->mtp_segs) {
                    if (r.row_begin < mtp_need_end) {
                        const size_t idx = need_mtp_refs.size();
                        need_mtp_refs.push_back(r);
                        auto pit = parts_.find(r.part_id);
                        auto seg = (pit != parts_.end()) ? pit->second->seg : nullptr;
                        pre_mtp.push_back(seg);
                        if (!seg) queue_if_on_ssd(r.part_id, NcPartKind::Segment, DiskLoadTask::Slot::MtpSeg, idx);
                    }
                }
            }
            {
                auto pit = parts_.find(ckpt_part_id);
                if (pit != parts_.end()) pre_target_ckpt = pit->second->ckpt;
                if (!pre_target_ckpt) {
                    queue_if_on_ssd(ckpt_part_id, NcPartKind::Checkpoint, DiskLoadTask::Slot::TargetCkpt, 0);
                }
            }
            for (const auto& cp : ver->checkpoints) {
                if (cp.pos <= target_pos && (!mtp_loaded || cp.mtp_pos <= target_mtp_pos)) {
                    const size_t idx = all_ckpt_refs.size();
                    all_ckpt_refs.push_back(cp);
                    auto pit = parts_.find(cp.part_id);
                    auto ck = (pit != parts_.end()) ? pit->second->ckpt : nullptr;
                    pre_all_ckpts.push_back(ck);
                    if (cp.part_id != ckpt_part_id && !ck) {
                        queue_if_on_ssd(cp.part_id, NcPartKind::Checkpoint, DiskLoadTask::Slot::AuxCkpt, idx);
                    }
                }
            }
            {
                auto pit = parts_.find(ver->tail_part_id);
                if (pit != parts_.end()) pre_tail = pit->second->tail;
                if (!pre_tail) {
                    queue_if_on_ssd(ver->tail_part_id, NcPartKind::Tail, DiskLoadTask::Slot::Tail, 0);
                }
            }
        }

        // Load all missing SSD parts in parallel without touching any NcChatStore state.
        if (!disk_tasks.empty()) {
            const size_t hw = std::max<size_t>(1u, (size_t)std::thread::hardware_concurrency());
            const size_t n_threads = std::min<size_t>({disk_tasks.size(), hw, 4u});
            std::atomic<size_t> next_task{0};
            auto worker = [&]() {
                for (;;) {
                    const size_t ti = next_task.fetch_add(1u, std::memory_order_relaxed);
                    if (ti >= disk_tasks.size()) break;
                    const auto& task = disk_tasks[ti];
                    switch (task.slot) {
                        case DiskLoadTask::Slot::TrunkSeg:
                            pre_trunk[task.index] = load_segment_from_path(task.path);
                            break;
                        case DiskLoadTask::Slot::MtpSeg:
                            pre_mtp[task.index] = load_segment_from_path(task.path);
                            break;
                        case DiskLoadTask::Slot::Tail:
                            pre_tail = load_tail_from_path(task.path);
                            break;
                        case DiskLoadTask::Slot::TargetCkpt:
                            pre_target_ckpt = load_ckpt_from_path(task.path);
                            break;
                        case DiskLoadTask::Slot::AuxCkpt:
                            pre_all_ckpts[task.index] = load_ckpt_from_path(task.path);
                            break;
                    }
                }
            };
            if (n_threads <= 1u) {
                worker();
            } else {
                std::vector<std::thread> workers;
                workers.reserve(n_threads - 1u);
                struct ThreadJoiner {
                    std::vector<std::thread>& w;
                    ~ThreadJoiner() {
                        for (auto& th : w) {
                            if (th.joinable()) th.join();
                        }
                    }
                } joiner{workers};
                for (size_t i = 1u; i < n_threads; ++i) {
                    workers.emplace_back(worker);
                }
                worker();
            }
        }

        size_t total_bytes = 0;
        auto fail_and_drop = [&](const std::string& reason) -> bool {
            err = reason;
            drop_chat(chat_id, reason.c_str());
            return false;
        };

        out.chat_id = chat_id;
        out.target_pos = target_pos;
        out.target_mtp_pos = mtp_loaded ? target_mtp_pos : 0;
        out.has_mtp = mtp_loaded;
        out.is_live_end = is_live_end;

        const int trunk_complete = (target_pos / kNcChatGroupRows) * kNcChatGroupRows;
        for (size_t i = 0; i < need_trunk_refs.size(); ++i) {
            const auto& r = need_trunk_refs[i];
            const auto& seg = pre_trunk[i];
            if (!seg || seg->is_mtp || seg->row_begin != r.row_begin ||
                r.row_end <= r.row_begin || seg->row_end < r.row_end) {
                return fail_and_drop("corrupt or missing trunk segment " + std::to_string(r.part_id));
            }
            total_bytes += seg->byte_size();
            out.trunk_segs.push_back(seg);
            out.trunk_seg_ends.push_back(r.row_end);
            if (r.row_begin < trunk_complete) {
                const int keep_end = std::min(r.row_end, trunk_complete);
                out.saved_trunk_segs.push_back({r.part_id, r.row_begin, keep_end});
                out.saved_trunk_rows = keep_end;
            }
        }
        if (mtp_loaded) {
            const int mtp_complete = (target_mtp_pos / kNcChatGroupRows) * kNcChatGroupRows;
            for (size_t i = 0; i < need_mtp_refs.size(); ++i) {
                const auto& r = need_mtp_refs[i];
                const auto& seg = pre_mtp[i];
                if (!seg || !seg->is_mtp || seg->row_begin != r.row_begin ||
                    r.row_end <= r.row_begin || seg->row_end < r.row_end) {
                    return fail_and_drop("corrupt or missing mtp segment " + std::to_string(r.part_id));
                }
                total_bytes += seg->byte_size();
                out.mtp_segs.push_back(seg);
                out.mtp_seg_ends.push_back(r.row_end);
                if (r.row_begin < mtp_complete) {
                    const int keep_end = std::min(r.row_end, mtp_complete);
                    out.saved_mtp_segs.push_back({r.part_id, r.row_begin, keep_end});
                    out.saved_mtp_rows = keep_end;
                }
            }
        }

        out.tail = pre_tail;
        if (!out.tail || out.tail->trunk_pos != ver->pos || (mtp_loaded && out.tail->mtp_pos != ver->mtp_pos)) {
            return fail_and_drop("corrupt or missing tail " + std::to_string(ver->tail_part_id));
        }
        total_bytes += out.tail->byte_size();

        out.target_ckpt = pre_target_ckpt;
        if (!out.target_ckpt || out.target_ckpt->pos != target_pos) {
            return fail_and_drop("corrupt or missing checkpoint " + std::to_string(ckpt_part_id));
        }
        total_bytes += out.target_ckpt->byte_size();

        for (size_t i = 0; i < all_ckpt_refs.size(); ++i) {
            const auto& cp = all_ckpt_refs[i];
            auto d = (cp.part_id == ckpt_part_id) ? out.target_ckpt : pre_all_ckpts[i];
            if (!d) continue;  // auxiliary checkpoint missing is non-fatal
            out.checkpoints.push_back({cp.part_id, cp.pos, cp.mtp_pos, cp.created_seq, std::move(d)});
        }

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (!cfg_.quiet) {
            std::fprintf(stderr,
                         "[nc-store] restore chat=%llu len=%d target=%d rows_new=0 ckpt_new=0 size=%.2f MiB time=%.1f ms ssd_total=%.2f MiB\n",
                         (unsigned long long)chat_id, ver->pos, target_pos,
                         (double)total_bytes / (1024.0 * 1024.0), ms,
                         (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
            std::fflush(stderr);
        }
        return true;
    }

    void drop_chat(uint64_t chat_id, const char* reason = "drop") {
        std::lock_guard<std::mutex> lk(mu_);
        drop_chat_locked(chat_id, reason);
    }

    // Flush all RAM chats that qualify for SSD (most recent first) and wait up to `timeout_ms`.
    // Returns number of write jobs that did NOT finish before the deadline.
    size_t shutdown(int64_t timeout_ms = kNcChatShutdownSec * 1000LL) {
        size_t unwritten = 0;
        if (ssd_active_) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            {
                std::unique_lock<std::mutex> lk(mu_);
                std::vector<uint64_t> ram_ids;
                for (const auto& kv : chats_) {
                    if (kv.second.ram) ram_ids.push_back(kv.first);
                }
                std::sort(ram_ids.begin(), ram_ids.end(), [&](uint64_t a, uint64_t b) {
                    return chats_.at(a).lru_counter > chats_.at(b).lru_counter;
                });
                for (uint64_t cid : ram_ids) {
                    auto it = chats_.find(cid);
                    if (it == chats_.end() || !it->second.ram) continue;
                    auto vram = it->second.ram;
                    const int best_ssd = best_ssd_prefix_pos_locked(vram->tokens);
                    if (vram->pos - best_ssd >= cfg_.min_ssd_delta) {
                        enqueue_ssd_write_locked(lk, cid, vram, /*no_backpressure=*/true);
                    }
                }
                cv_writer_done_.wait_until(lk, deadline, [&]() {
                    return write_queue_.empty() && !writer_busy_;
                });
                if (!write_queue_.empty() || writer_busy_) {
                    unwritten = write_queue_.size() + (writer_busy_ ? 1u : 0u);
                    abort_writes_.store(true, std::memory_order_release);
                    const size_t unwritten_bytes = queued_write_bytes_;
                    if (!cfg_.quiet) {
                        std::fprintf(stderr,
                                     "[nc-store] shutdown deadline reached: %zu writes (%.2f MiB) not written to SSD\n",
                                     unwritten, (double)unwritten_bytes / (1024.0 * 1024.0));
                        std::fflush(stderr);
                    }
                }
                writer_stop_ = true;
            }
            cv_writer_.notify_all();
            if (writer_thread_.joinable()) writer_thread_.join();
            release_lock();
            ssd_active_ = false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            chats_.clear();
            parts_.clear();
            write_queue_.clear();
            active_job_chat_id_ = 0;
            active_job_cancel_.reset();
            ram_used_bytes_ = 0;
            ssd_used_bytes_ = 0;
            queued_write_bytes_ = 0;
        }
        enabled_ = false;
        return unwritten;
    }

    // Wait for all currently queued SSD writes to finish (for deterministic tests).
    void wait_for_writes() {
        if (!ssd_active_) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_writer_done_.wait(lk, [&]() { return write_queue_.empty() && !writer_busy_; });
    }

    NcChatStoreStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        NcChatStoreStats s;
        for (const auto& kv : chats_) {
            if (kv.second.ram) ++s.ram_chats;
            if (kv.second.ssd) ++s.ssd_chats;
        }
        s.total_chats = chats_.size();
        s.ram_bytes = ram_used_bytes_;
        s.ssd_bytes = ssd_used_bytes_;
        s.total_ssd_written_bytes = total_ssd_written_bytes_.load(std::memory_order_relaxed);
        s.pending_writes = write_queue_.size() + (writer_busy_ ? 1u : 0u);
        return s;
    }

private:
    enum class NcPartKind : uint8_t {
        Segment    = 1,
        Checkpoint = 2,
        Tail       = 3,
    };

    struct StorePart {
        uint64_t id = 0;
        NcPartKind kind = NcPartKind::Segment;
        size_t ram_bytes = 0;
        size_t disk_bytes = 0;
        int ram_refs = 0;
        int pending_refs = 0;
        int ssd_refs = 0;
        bool in_ram = false;
        bool on_ssd = false;
        std::shared_ptr<const NcKvSegmentData> seg;
        std::shared_ptr<const NcCheckpointData> ckpt;
        std::shared_ptr<const NcKvTailData> tail;
    };

    struct ChatCkptRef {
        uint64_t part_id = 0;
        int pos = 0;
        int mtp_pos = 0;
        uint64_t created_seq = 0;
    };

    struct ChatVersion {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<NcSlotSegRef> trunk_segs;
        std::vector<NcSlotSegRef> mtp_segs;
        std::vector<ChatCkptRef> checkpoints;
        uint64_t tail_part_id = 0;
        std::vector<uint64_t> part_ids;
    };

    struct ChatEntry {
        uint64_t chat_id = 0;
        uint64_t lru_counter = 0;
        std::shared_ptr<const ChatVersion> ram;
        std::shared_ptr<const ChatVersion> pending;
        uint64_t pending_job_id = 0;
        std::shared_ptr<const ChatVersion> ssd;

        const ChatVersion* latest() const {
            if (ram) return ram.get();
            if (pending) return pending.get();
            return ssd.get();
        }
    };

    struct WritePartTask {
        uint64_t part_id = 0;
        NcPartKind kind = NcPartKind::Segment;
        std::shared_ptr<const NcKvSegmentData> seg;
        std::shared_ptr<const NcCheckpointData> ckpt;
        std::shared_ptr<const NcKvTailData> tail;
    };

    struct WriteJob {
        uint64_t job_id = 0;
        uint64_t chat_id = 0;
        std::shared_ptr<const ChatVersion> version;
        std::shared_ptr<std::atomic<bool>> cancelled;
        int rows_new = 0;
        int ckpt_new = 0;
        std::vector<WritePartTask> parts;
        std::vector<uint8_t> manifest_payload;
        size_t queued_bytes = 0;
    };

    std::filesystem::path part_path(uint64_t id, NcPartKind kind) const {
        const char* pfx = (kind == NcPartKind::Segment) ? "seg_" :
                          (kind == NcPartKind::Checkpoint) ? "ckpt_" : "tail_";
        return fp_dir_ / (std::string(pfx) + chat_store_detail::hex_u64(id) + ".ncpart");
    }

    std::filesystem::path manifest_path(uint64_t chat_id) const {
        return fp_dir_ / ("chat_" + chat_store_detail::hex_u64(chat_id) + ".ncchat");
    }

    bool acquire_lock(const std::filesystem::path& lock_path) {
#ifdef _WIN32
        HANDLE h = ::CreateFileW(lock_path.wstring().c_str(),
                                 GENERIC_READ | GENERIC_WRITE,
                                 0,
                                 nullptr,
                                 OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL,
                                 nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        lock_handle_ = h;
        return true;
#else
        int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd < 0) return false;
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            return false;
        }
        lock_fd_ = fd;
        return true;
#endif
    }

    void release_lock() {
#ifdef _WIN32
        if (lock_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(lock_handle_);
            lock_handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (lock_fd_ >= 0) {
            ::flock(lock_fd_, LOCK_UN);
            ::close(lock_fd_);
            lock_fd_ = -1;
        }
#endif
    }

    std::shared_ptr<StorePart> create_part_locked(NcPartKind kind, size_t ram_bytes) {
        auto p = std::make_shared<StorePart>();
        p->id = next_part_id_++;
        p->kind = kind;
        p->ram_bytes = ram_bytes;
        parts_[p->id] = p;
        return p;
    }

    static std::vector<uint64_t> collect_version_part_ids(const ChatVersion& v) {
        std::unordered_set<uint64_t> uniq;
        for (const auto& r : v.trunk_segs) if (r.part_id != 0) uniq.insert(r.part_id);
        for (const auto& r : v.mtp_segs) if (r.part_id != 0) uniq.insert(r.part_id);
        for (const auto& cp : v.checkpoints) if (cp.part_id != 0) uniq.insert(cp.part_id);
        if (v.tail_part_id != 0) uniq.insert(v.tail_part_id);
        return std::vector<uint64_t>(uniq.begin(), uniq.end());
    }

    void ref_version_ram_locked(const std::shared_ptr<const ChatVersion>& v, int delta) {
        if (!v) return;
        for (uint64_t pid : v->part_ids) {
            auto it = parts_.find(pid);
            if (it != parts_.end()) it->second->ram_refs = std::max(0, it->second->ram_refs + delta);
        }
    }

    void ref_version_pending_locked(const std::shared_ptr<const ChatVersion>& v, int delta) {
        if (!v) return;
        for (uint64_t pid : v->part_ids) {
            auto it = parts_.find(pid);
            if (it != parts_.end()) it->second->pending_refs = std::max(0, it->second->pending_refs + delta);
        }
    }

    void ref_version_ssd_locked(const std::shared_ptr<const ChatVersion>& v, int delta) {
        if (!v) return;
        for (uint64_t pid : v->part_ids) {
            auto it = parts_.find(pid);
            if (it != parts_.end()) it->second->ssd_refs = std::max(0, it->second->ssd_refs + delta);
        }
    }

    void set_ram_version_locked(ChatEntry& ce, std::shared_ptr<const ChatVersion> v) {
        ref_version_ram_locked(v, +1);
        ref_version_ram_locked(ce.ram, -1);
        ce.ram = std::move(v);
    }

    void set_ssd_version_locked(ChatEntry& ce, std::shared_ptr<const ChatVersion> v) {
        ref_version_ssd_locked(v, +1);
        ref_version_ssd_locked(ce.ssd, -1);
        ce.ssd = std::move(v);
    }

    uint64_t ram_live_bytes_locked() const {
        uint64_t b = 0;
        for (const auto& kv : parts_) {
            const auto& p = kv.second;
            if (p->in_ram && p->ram_refs > 0) b += p->ram_bytes;
        }
        return b;
    }

    void release_unreferenced_parts_locked() {
        for (auto it = parts_.begin(); it != parts_.end(); ) {
            auto& p = it->second;
            if (p->in_ram && p->ram_refs == 0 && p->pending_refs == 0) {
                if (ram_used_bytes_ >= p->ram_bytes) ram_used_bytes_ -= p->ram_bytes;
                else ram_used_bytes_ = 0;
                p->in_ram = false;
                p->ram_bytes = 0;
                p->seg.reset();
                p->ckpt.reset();
                p->tail.reset();
            }
            if (p->on_ssd && p->ssd_refs == 0 && p->pending_refs == 0 && (p->in_ram || p->ram_refs == 0)) {
                std::error_code ec;
                std::filesystem::remove(part_path(p->id, p->kind), ec);
                if (ssd_used_bytes_ >= p->disk_bytes) ssd_used_bytes_ -= p->disk_bytes;
                else ssd_used_bytes_ = 0;
                p->on_ssd = false;
                p->disk_bytes = 0;
            }
            if (!p->in_ram && !p->on_ssd && p->ram_refs == 0 && p->pending_refs == 0 && p->ssd_refs == 0) {
                it = parts_.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool part_available_locked(uint64_t pid) const {
        auto it = parts_.find(pid);
        if (it == parts_.end()) return false;
        const auto& p = it->second;
        return p->in_ram || p->on_ssd;
    }

    bool segments_cover_locked(const std::vector<NcSlotSegRef>& segs, int need_rows) const {
        if (need_rows <= 0) return true;
        int covered = 0;
        for (const auto& r : segs) {
            if (r.row_begin != covered || r.row_end <= r.row_begin) return false;
            if (!part_available_locked(r.part_id)) return false;
            covered = r.row_end;
            if (covered >= need_rows) return true;
        }
        return covered >= need_rows;
    }

    uint64_t find_existing_ckpt_part_locked(int pos, const std::vector<int>& toks,
                                            int mtp_pos, const std::vector<int>& mtp_toks) const {
        auto check_ver = [&](const ChatVersion* v) -> uint64_t {
            if (!v || (int)v->tokens.size() < pos) return 0;
            for (const auto& cp : v->checkpoints) {
                if (cp.pos != pos || cp.mtp_pos != mtp_pos) continue;
                if (!part_available_locked(cp.part_id)) continue;
                bool eq = true;
                for (int i = 0; i < pos; ++i) {
                    if (!nc_token_eq(v->tokens[(size_t)i], toks[(size_t)i])) { eq = false; break; }
                }
                if (!eq) continue;
                if (mtp_pos > 0) {
                    if ((int)v->mtp_tokens.size() < mtp_pos || (int)mtp_toks.size() < mtp_pos) continue;
                    bool meq = true;
                    for (int i = 0; i < mtp_pos; ++i) {
                        if (!nc_token_eq(v->mtp_tokens[(size_t)i], mtp_toks[(size_t)i])) { meq = false; break; }
                    }
                    if (!meq) continue;
                }
                return cp.part_id;
            }
            return 0;
        };
        for (const auto& kv : chats_) {
            const ChatEntry& c = kv.second;
            if (uint64_t pid = check_ver(c.ram.get())) return pid;
            if (uint64_t pid = check_ver(c.pending.get())) return pid;
            if (uint64_t pid = check_ver(c.ssd.get())) return pid;
        }
        return 0;
    }

    uint64_t find_chat_to_replace_locked(uint64_t parent_chat_id, const std::vector<int>& new_toks) const {
        const int new_len = (int)new_toks.size();
        const int new_first_inst = NcSlotRouter::first_inst_end(new_toks.data(), new_len);

        auto matches = [&](const ChatVersion* v) -> bool {
            if (!v) return false;
            if (new_len >= v->pos && v->pos > 0) {
                bool all_eq = true;
                for (int i = 0; i < v->pos; ++i) {
                    if (!nc_token_eq(v->tokens[(size_t)i], new_toks[(size_t)i])) { all_eq = false; break; }
                }
                if (all_eq) return true;
            }
            const int c_first_inst = NcSlotRouter::first_inst_end(v->tokens.data(), (int)v->tokens.size());
            if (new_first_inst > 0 || c_first_inst > 0) {
                NcSlotRecord rec;
                rec.pos = v->pos;
                rec.tokens = v->tokens;
                rec.turn_end = NcSlotRouter::last_prompt_turn_end(v->tokens.data(), (int)v->tokens.size());
                return NcSlotRouter::is_same_chat(rec, new_toks.data(), new_len);
            }
            return false;
        };

        if (parent_chat_id != 0) {
            auto it = chats_.find(parent_chat_id);
            if (it != chats_.end() && matches(it->second.latest())) return parent_chat_id;
        }
        uint64_t best_id = 0;
        int best_agree = -1;
        uint64_t best_lru = 0;
        for (const auto& kv : chats_) {
            const ChatEntry& c = kv.second;
            const ChatVersion* v = c.latest();
            if (!matches(v)) continue;
            const int agr = NcSlotRouter::agreement(v->tokens, new_toks.data(), new_len);
            if (best_id == 0 || agr > best_agree || (agr == best_agree && c.lru_counter > best_lru)) {
                best_id = c.chat_id;
                best_agree = agr;
                best_lru = c.lru_counter;
            }
        }
        return best_id;
    }

    int best_ssd_prefix_pos_locked(const std::vector<int>& toks) const {
        const int len = (int)toks.size();
        int best = 0;
        auto consider = [&](const ChatVersion* v) {
            if (!v) return;
            for (const auto& cp : v->checkpoints) {
                if (cp.pos <= best || cp.pos > len || cp.pos > (int)v->tokens.size()) continue;
                bool eq = true;
                for (int i = 0; i < cp.pos; ++i) {
                    if (!nc_token_eq(v->tokens[(size_t)i], toks[(size_t)i])) { eq = false; break; }
                }
                if (eq) best = cp.pos;
            }
        };
        for (const auto& kv : chats_) {
            consider(kv.second.ssd.get());
            consider(kv.second.pending.get());
        }
        return best;
    }

    std::vector<ChatCkptRef> filter_ssd_checkpoints(const std::vector<ChatCkptRef>& all,
                                                    const std::vector<int>* tokens = nullptr) const {
        int head_idx = -1;
        int head_pos = -1;
        if (tokens) {
            const int min_pos = std::max(1, cfg_.min_tokens);
            const int inst_limit = nc_first_inst_pos(*tokens);
            for (int i = 0; i < (int)all.size(); ++i) {
                const auto& cp = all[(size_t)i];
                if (cp.pos >= min_pos && cp.pos <= inst_limit &&
                    nc_is_head_marker_token((*tokens)[(size_t)(cp.pos - 1)])) {
                    if (head_idx < 0 || cp.pos > head_pos ||
                        (cp.pos == head_pos && cp.created_seq > all[(size_t)head_idx].created_seq)) {
                        head_idx = i;
                        head_pos = cp.pos;
                    }
                }
            }
        }
        std::vector<ChatCkptRef> keep;
        std::vector<ChatCkptRef> others;
        for (int i = 0; i < (int)all.size(); ++i) {
            const auto& cp = all[(size_t)i];
            if (i == head_idx || (cfg_.checkpoint_every > 0 && (cp.pos % cfg_.checkpoint_every) == 0)) {
                keep.push_back(cp);
            } else {
                others.push_back(cp);
            }
        }
        std::sort(others.begin(), others.end(), [](const ChatCkptRef& a, const ChatCkptRef& b) {
            if (a.created_seq != b.created_seq) return a.created_seq > b.created_seq;
            return a.pos > b.pos;
        });
        for (size_t i = 0; i < others.size() && i < 2u; ++i) {
            keep.push_back(others[i]);
        }
        std::sort(keep.begin(), keep.end(), [](const ChatCkptRef& a, const ChatCkptRef& b) {
            return a.pos < b.pos;
        });
        return keep;
    }

    static std::vector<uint8_t> serialize_manifest(uint64_t chat_id, uint64_t lru_counter, const ChatVersion& v) {
        chat_store_detail::BinWriter w;
        w.write_u64(chat_id);
        w.write_u64(lru_counter);
        w.write_i32(v.pos);
        w.write_i32(v.mtp_pos);
        w.write_i32_vec(v.tokens);
        w.write_i32_vec(v.mtp_tokens);
        w.write_u32((uint32_t)v.trunk_segs.size());
        for (const auto& r : v.trunk_segs) {
            w.write_u64(r.part_id);
            w.write_i32(r.row_begin);
            w.write_i32(r.row_end);
        }
        w.write_u32((uint32_t)v.mtp_segs.size());
        for (const auto& r : v.mtp_segs) {
            w.write_u64(r.part_id);
            w.write_i32(r.row_begin);
            w.write_i32(r.row_end);
        }
        w.write_u32((uint32_t)v.checkpoints.size());
        for (const auto& cp : v.checkpoints) {
            w.write_u64(cp.part_id);
            w.write_i32(cp.pos);
            w.write_i32(cp.mtp_pos);
            w.write_u64(cp.created_seq);
        }
        w.write_u64(v.tail_part_id);
        return std::move(w.buf);
    }

    static bool deserialize_manifest(const std::vector<uint8_t>& bytes,
                                     uint64_t& out_chat_id, uint64_t& out_lru, ChatVersion& out) {
        chat_store_detail::BinReader r{bytes.data(), bytes.size(), 0};
        if (!r.read_u64(out_chat_id) || !r.read_u64(out_lru) ||
            !r.read_i32(out.pos) || !r.read_i32(out.mtp_pos) ||
            !r.read_i32_vec(out.tokens) || !r.read_i32_vec(out.mtp_tokens)) {
            return false;
        }
        if (out.pos <= 0 || (int)out.tokens.size() != out.pos || out.mtp_pos < 0 ||
            (int)out.mtp_tokens.size() != out.mtp_pos) {
            return false;
        }
        uint32_t n_tseg = 0, n_mseg = 0, n_cp = 0;
        if (!r.read_u32(n_tseg) || n_tseg > 4096) return false;
        out.trunk_segs.resize(n_tseg);
        for (uint32_t i = 0; i < n_tseg; ++i) {
            if (!r.read_u64(out.trunk_segs[i].part_id) ||
                !r.read_i32(out.trunk_segs[i].row_begin) ||
                !r.read_i32(out.trunk_segs[i].row_end)) return false;
            if (out.trunk_segs[i].row_begin < 0 || out.trunk_segs[i].row_end <= out.trunk_segs[i].row_begin ||
                (out.trunk_segs[i].row_begin % kNcChatGroupRows) != 0 ||
                (out.trunk_segs[i].row_end % kNcChatGroupRows) != 0) return false;
        }
        if (!r.read_u32(n_mseg) || n_mseg > 4096) return false;
        out.mtp_segs.resize(n_mseg);
        for (uint32_t i = 0; i < n_mseg; ++i) {
            if (!r.read_u64(out.mtp_segs[i].part_id) ||
                !r.read_i32(out.mtp_segs[i].row_begin) ||
                !r.read_i32(out.mtp_segs[i].row_end)) return false;
            if (out.mtp_segs[i].row_begin < 0 || out.mtp_segs[i].row_end <= out.mtp_segs[i].row_begin ||
                (out.mtp_segs[i].row_begin % kNcChatGroupRows) != 0 ||
                (out.mtp_segs[i].row_end % kNcChatGroupRows) != 0) return false;
        }
        if (!r.read_u32(n_cp) || n_cp > 1024) return false;
        out.checkpoints.resize(n_cp);
        for (uint32_t i = 0; i < n_cp; ++i) {
            if (!r.read_u64(out.checkpoints[i].part_id) ||
                !r.read_i32(out.checkpoints[i].pos) ||
                !r.read_i32(out.checkpoints[i].mtp_pos) ||
                !r.read_u64(out.checkpoints[i].created_seq)) return false;
        }
        if (!r.read_u64(out.tail_part_id)) return false;
        out.part_ids = collect_version_part_ids(out);
        return r.at_end();
    }

    bool enqueue_ssd_write_locked(std::unique_lock<std::mutex>& lk,
                                  uint64_t chat_id,
                                  const std::shared_ptr<const ChatVersion>& src_ver,
                                  bool no_backpressure = false,
                                  int64_t backpressure_timeout_ms = -1) {
        if (!ssd_active_ || !src_ver) return false;

        auto ssd_ver = std::make_shared<ChatVersion>();
        ssd_ver->pos = src_ver->pos;
        ssd_ver->mtp_pos = src_ver->mtp_pos;
        ssd_ver->tokens = src_ver->tokens;
        ssd_ver->mtp_tokens = src_ver->mtp_tokens;
        ssd_ver->trunk_segs = src_ver->trunk_segs;
        ssd_ver->mtp_segs = src_ver->mtp_segs;
        ssd_ver->checkpoints = filter_ssd_checkpoints(src_ver->checkpoints, &src_ver->tokens);
        ssd_ver->tail_part_id = src_ver->tail_part_id;
        ssd_ver->part_ids = collect_version_part_ids(*ssd_ver);

        // Pin parts before any wait so newly created parts cannot be released while mu_ is unlocked.
        ref_version_pending_locked(ssd_ver, +1);

        if (!no_backpressure && queued_write_bytes_ > kNcChatMaxWriterQueueBytes) {
            if (!cfg_.quiet) {
                std::fprintf(stderr, "[nc-store] writer queue %.2f MiB > 2048 MiB, scheduler waiting\n",
                             (double)queued_write_bytes_ / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
            auto pred = [&]() {
                return queued_write_bytes_ <= kNcChatMaxWriterQueueBytes || writer_stop_;
            };
            bool ready = true;
            if (backpressure_timeout_ms >= 0) {
                ready = cv_writer_space_.wait_for(
                    lk, std::chrono::milliseconds(backpressure_timeout_ms), pred);
            } else {
                cv_writer_space_.wait(lk, pred);
            }
            if (writer_stop_ || !ready) {
                ref_version_pending_locked(ssd_ver, -1);
                release_unreferenced_parts_locked();
                return false;
            }
        }

        auto cit = chats_.find(chat_id);
        if (cit == chats_.end()) {
            ChatEntry& restored = chats_[chat_id];
            restored.chat_id = chat_id;
            restored.lru_counter = ++lru_counter_;
            cit = chats_.find(chat_id);
        }

        // Supersede any not-yet-started queued writes for this chat.
        for (auto& qj : write_queue_) {
            if (qj.chat_id == chat_id) {
                qj.cancelled->store(true, std::memory_order_release);
            }
        }

        WriteJob job;
        job.job_id = ++next_job_id_;
        job.chat_id = chat_id;
        job.version = ssd_ver;
        job.cancelled = std::make_shared<std::atomic<bool>>(false);
        job.manifest_payload = serialize_manifest(chat_id, cit->second.lru_counter, *ssd_ver);

        for (uint64_t pid : ssd_ver->part_ids) {
            auto pit = parts_.find(pid);
            if (pit == parts_.end()) continue;
            auto& p = pit->second;
            if (!p->on_ssd) {
                WritePartTask t;
                t.part_id = p->id;
                t.kind = p->kind;
                t.seg = p->seg;
                t.ckpt = p->ckpt;
                t.tail = p->tail;
                if (p->kind == NcPartKind::Segment && p->seg && !p->seg->is_mtp) {
                    job.rows_new += (p->seg->row_end - p->seg->row_begin);
                } else if (p->kind == NcPartKind::Checkpoint) {
                    job.ckpt_new += 1;
                }
                job.queued_bytes += p->ram_bytes;
                job.parts.push_back(std::move(t));
            }
        }
        job.queued_bytes += job.manifest_payload.size();
        queued_write_bytes_ += job.queued_bytes;
        cit->second.pending = ssd_ver;
        cit->second.pending_job_id = job.job_id;
        write_queue_.push_back(std::move(job));
        cv_writer_.notify_one();
        return true;
    }

    void enforce_ram_budget_locked(std::unique_lock<std::mutex>& lk, uint64_t protect_cid) {
        while (ram_live_bytes_locked() > cfg_.ram_budget_bytes) {
            uint64_t victim = 0;
            uint64_t best_lru = UINT64_MAX;
            for (const auto& kv : chats_) {
                const ChatEntry& c = kv.second;
                if (!c.ram) continue;
                if (c.chat_id == protect_cid) continue;
                if (victim == 0 || c.lru_counter < best_lru) {
                    victim = c.chat_id;
                    best_lru = c.lru_counter;
                }
            }
            if (victim == 0) {
                auto pit = chats_.find(protect_cid);
                if (pit != chats_.end() && pit->second.ram) {
                    victim = protect_cid;
                } else {
                    break;
                }
            }
            auto it = chats_.find(victim);
            if (it == chats_.end() || !it->second.ram) break;
            auto vram = it->second.ram;
            const auto t0 = std::chrono::steady_clock::now();
            const int vlen = vram->pos;

            if (ssd_active_) {
                const int best_ssd = best_ssd_prefix_pos_locked(vram->tokens);
                if (vram->pos - best_ssd >= cfg_.min_ssd_delta) {
                    if (enqueue_ssd_write_locked(lk, victim, vram)) {
                        auto it2 = chats_.find(victim);
                        if (it2 != chats_.end() && it2->second.ram == vram) {
                            set_ram_version_locked(it2->second, nullptr);
                        }
                        release_unreferenced_parts_locked();
                        const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        if (!cfg_.quiet) {
                            std::fprintf(stderr,
                                         "[nc-store] spill chat=%llu len=%d rows_new=0 ckpt_new=0 size=%.2f MiB time=%.1f ms ssd_total=%.2f MiB\n",
                                         (unsigned long long)victim, vlen,
                                         (double)ram_used_bytes_ / (1024.0 * 1024.0), ms,
                                         (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
                            std::fflush(stderr);
                        }
                        continue;
                    }
                    it = chats_.find(victim);
                    if (it == chats_.end() || !it->second.ram) continue;
                }
            }

            set_ram_version_locked(it->second, nullptr);
            const bool keep_other = (it->second.ssd != nullptr || it->second.pending != nullptr);
            if (!keep_other) {
                chats_.erase(it);
            }
            release_unreferenced_parts_locked();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (!cfg_.quiet) {
                std::fprintf(stderr,
                             "[nc-store] drop chat=%llu len=%d rows_new=0 ckpt_new=0 size=0.00 MiB time=%.1f ms ssd_total=%.2f MiB (%s)\n",
                             (unsigned long long)victim, vlen, ms,
                             (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                             keep_other ? "ram_evict_kept_ssd" : "ram_evict");
                std::fflush(stderr);
            }
        }
    }

    void enforce_ssd_budget_locked(uint64_t protect_cid) {
        if (!ssd_active_) return;
        while (ssd_used_bytes_ > cfg_.ssd_budget_bytes) {
            uint64_t victim = 0;
            uint64_t best_lru = UINT64_MAX;
            for (const auto& kv : chats_) {
                const ChatEntry& c = kv.second;
                if (!c.ssd) continue;
                if (c.chat_id == protect_cid) continue;
                if (victim == 0 || c.lru_counter < best_lru) {
                    victim = c.chat_id;
                    best_lru = c.lru_counter;
                }
            }
            if (victim == 0) break;
            auto it = chats_.find(victim);
            if (it == chats_.end() || !it->second.ssd) break;
            ChatEntry& vc = it->second;
            const int vlen = vc.ssd->pos;
            const uint64_t before_b = ssd_used_bytes_;
            std::error_code ec;
            std::filesystem::remove(manifest_path(vc.chat_id), ec);
            set_ssd_version_locked(vc, nullptr);
            if (!vc.ram && !vc.pending) {
                chats_.erase(it);
            }
            release_unreferenced_parts_locked();
            const uint64_t freed = (before_b > ssd_used_bytes_) ? (before_b - ssd_used_bytes_) : 0;
            if (!cfg_.quiet) {
                std::fprintf(stderr,
                             "[nc-store] drop chat=%llu len=%d rows_new=0 ckpt_new=0 size=%.2f MiB time=0.0 ms ssd_total=%.2f MiB (ssd_evict)\n",
                             (unsigned long long)victim, vlen, (double)freed / (1024.0 * 1024.0),
                             (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
        }
    }

    void drop_chat_locked(uint64_t chat_id, const char* reason) {
        auto it = chats_.find(chat_id);
        if (it == chats_.end()) return;
        ChatEntry& c = it->second;
        const int clen = c.latest() ? c.latest()->pos : 0;
        for (auto& qj : write_queue_) {
            if (qj.chat_id == chat_id) qj.cancelled->store(true, std::memory_order_release);
        }
        if (active_job_chat_id_ == chat_id && active_job_cancel_) {
            active_job_cancel_->store(true, std::memory_order_release);
        }
        set_ram_version_locked(c, nullptr);
        c.pending.reset();
        c.pending_job_id = 0;
        if (c.ssd && ssd_active_) {
            std::error_code ec;
            std::filesystem::remove(manifest_path(c.chat_id), ec);
            set_ssd_version_locked(c, nullptr);
        }
        chats_.erase(it);
        release_unreferenced_parts_locked();
        if (!cfg_.quiet) {
            std::fprintf(stderr,
                         "[nc-store] drop chat=%llu len=%d rows_new=0 ckpt_new=0 size=0.00 MiB time=0.0 ms ssd_total=%.2f MiB (%s)\n",
                         (unsigned long long)chat_id, clen,
                         (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                         reason ? reason : "drop");
            std::fflush(stderr);
        }
    }

    void writer_loop() {
        static const char kPartMagic[8] = {'N', 'C', 'P', 'A', 'R', 'T', '0', '1'};
        static const char kChatMagic[8] = {'N', 'C', 'C', 'H', 'A', 'T', '0', '1'};
        for (;;) {
            WriteJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_writer_.wait(lk, [&]() { return !write_queue_.empty() || writer_stop_; });
                if (abort_writes_.load(std::memory_order_acquire) || (writer_stop_ && write_queue_.empty())) break;
                job = std::move(write_queue_.front());
                write_queue_.pop_front();
                writer_busy_ = true;
                active_job_chat_id_ = job.chat_id;
                active_job_cancel_ = job.cancelled;
            }

            const auto t0 = std::chrono::steady_clock::now();
            bool ok = !abort_writes_.load(std::memory_order_acquire) &&
                      !job.cancelled->load(std::memory_order_acquire);
            bool manifest_written = false;
            std::vector<std::pair<uint64_t, size_t>> written_parts;
            size_t bytes_written_now = 0;

            try {
                for (const auto& pt : job.parts) {
                    if (!ok) break;
                    bool already_on_ssd = false;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (abort_writes_.load(std::memory_order_acquire) ||
                            job.cancelled->load(std::memory_order_acquire)) {
                            ok = false;
                        } else {
                            auto pit = parts_.find(pt.part_id);
                            if (pit != parts_.end() && pit->second->on_ssd) already_on_ssd = true;
                        }
                    }
                    if (!ok) break;
                    if (already_on_ssd) continue;
                    if (cfg_.debug_write_delay_ms > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.debug_write_delay_ms));
                    }
                    if (abort_writes_.load(std::memory_order_acquire) ||
                        job.cancelled->load(std::memory_order_acquire)) {
                        ok = false;
                        break;
                    }
                    std::vector<uint8_t> payload;
                    if (pt.kind == NcPartKind::Segment && pt.seg) {
                        payload = chat_store_detail::serialize_segment(*pt.seg);
                    } else if (pt.kind == NcPartKind::Checkpoint && pt.ckpt) {
                        payload = chat_store_detail::serialize_checkpoint(*pt.ckpt);
                    } else if (pt.kind == NcPartKind::Tail && pt.tail) {
                        payload = chat_store_detail::serialize_tail(*pt.tail);
                    } else {
                        ok = false;
                        break;
                    }
                    size_t fbytes = 0;
                    if (!chat_store_detail::write_framed_file(part_path(pt.part_id, pt.kind),
                                                              kPartMagic, (uint32_t)pt.kind, payload, fbytes)) {
                        ok = false;
                        break;
                    }
                    written_parts.push_back({pt.part_id, fbytes});
                    bytes_written_now += fbytes;
                }

                if (ok && !abort_writes_.load(std::memory_order_acquire) &&
                    !job.cancelled->load(std::memory_order_acquire)) {
                    size_t mf_bytes = 0;
                    if (!chat_store_detail::write_framed_file(manifest_path(job.chat_id),
                                                              kChatMagic, 0, job.manifest_payload, mf_bytes)) {
                        ok = false;
                    } else {
                        manifest_written = true;
                        bytes_written_now += mf_bytes;
                    }
                }
            } catch (...) {
                ok = false;
            }

            total_ssd_written_bytes_.fetch_add(bytes_written_now, std::memory_order_relaxed);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();

            bool committed = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (const auto& wp : written_parts) {
                    auto pit = parts_.find(wp.first);
                    if (pit != parts_.end() && !pit->second->on_ssd) {
                        pit->second->on_ssd = true;
                        pit->second->disk_bytes = wp.second;
                        ssd_used_bytes_ += wp.second;
                    }
                }

                if (ok && manifest_written &&
                    !job.cancelled->load(std::memory_order_acquire)) {
                    auto cit = chats_.find(job.chat_id);
                    if (cit != chats_.end()) {
                        set_ssd_version_locked(cit->second, job.version);
                        if (cit->second.pending_job_id == job.job_id) {
                            cit->second.pending.reset();
                            cit->second.pending_job_id = 0;
                        }
                        committed = true;
                    }
                }
                if (!committed) {
                    auto cit = chats_.find(job.chat_id);
                    if (cit != chats_.end() && cit->second.pending_job_id == job.job_id) {
                        cit->second.pending.reset();
                        cit->second.pending_job_id = 0;
                        if (!cit->second.ram && !cit->second.ssd) {
                            chats_.erase(cit);
                        }
                    }
                    if (manifest_written) {
                        std::error_code ec;
                        std::filesystem::remove(manifest_path(job.chat_id), ec);
                    }
                }

                ref_version_pending_locked(job.version, -1);
                if (committed) {
                    enforce_ssd_budget_locked(job.chat_id);
                }
                release_unreferenced_parts_locked();
                if (queued_write_bytes_ >= job.queued_bytes) queued_write_bytes_ -= job.queued_bytes;
                else queued_write_bytes_ = 0;
                active_job_chat_id_ = 0;
                active_job_cancel_.reset();
                writer_busy_ = false;
            }
            cv_writer_space_.notify_all();
            cv_writer_done_.notify_all();

            if (committed && !cfg_.quiet) {
                std::fprintf(stderr,
                             "[nc-store] spill chat=%llu len=%d rows_new=%d ckpt_new=%d size=%.2f MiB time=%.1f ms ssd_total=%.2f MiB\n",
                             (unsigned long long)job.chat_id, job.version->pos, job.rows_new, job.ckpt_new,
                             (double)bytes_written_now / (1024.0 * 1024.0), ms,
                             (double)total_ssd_written_bytes_.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
        }
    }

    void load_existing_ssd_state() {
        namespace fs = std::filesystem;
        static const char kChatMagic[8] = {'N', 'C', 'C', 'H', 'A', 'T', '0', '1'};
        std::error_code ec;

        std::unordered_map<uint64_t, std::pair<NcPartKind, size_t>> disk_parts;
        std::vector<fs::path> manifest_files;
        for (fs::directory_iterator it(fp_dir_, ec), end; !ec && it != end; it.increment(ec)) {
            const auto& entry = *it;
            std::error_code rec;
            if (!entry.is_regular_file(rec) || rec) continue;
            const std::string name = entry.path().filename().string();
            if (name.size() > 6 && name.compare(name.size() - 6, 6, ".nctmp") == 0) {
                fs::remove(entry.path(), ec);
                continue;
            }
            if (name.size() > 7 && name.compare(name.size() - 7, 7, ".ncchat") == 0) {
                manifest_files.push_back(entry.path());
                continue;
            }
            if (name.size() > 7 && name.compare(name.size() - 7, 7, ".ncpart") == 0) {
                NcPartKind k = NcPartKind::Segment;
                size_t pfx_len = 0;
                if (name.rfind("seg_", 0) == 0) { k = NcPartKind::Segment; pfx_len = 4; }
                else if (name.rfind("ckpt_", 0) == 0) { k = NcPartKind::Checkpoint; pfx_len = 5; }
                else if (name.rfind("tail_", 0) == 0) { k = NcPartKind::Tail; pfx_len = 5; }
                else continue;
                const std::string hex_s = name.substr(pfx_len, name.size() - pfx_len - 7);
                if (hex_s.size() == 16) {
                    char* endp = nullptr;
                    const uint64_t pid = std::strtoull(hex_s.c_str(), &endp, 16);
                    if (endp && *endp == '\0' && pid != 0) {
                        const uint64_t fsz = fs::file_size(entry.path(), ec);
                        if (!ec) disk_parts[pid] = {k, (size_t)fsz};
                    }
                }
            }
        }

        std::unordered_set<uint64_t> referenced_parts;
        for (const auto& mp : manifest_files) {
            std::vector<uint8_t> payload;
            uint64_t cid = 0, lru = 0;
            auto ver = std::make_shared<ChatVersion>();
            bool ok = false;
            try {
                ok = chat_store_detail::read_framed_file(mp, kChatMagic, 0, payload) &&
                     deserialize_manifest(payload, cid, lru, *ver);
            } catch (...) {
                ok = false;
            }
            if (ok) {
                for (uint64_t pid : ver->part_ids) {
                    if (!disk_parts.count(pid)) { ok = false; break; }
                }
                if (ok) {
                    for (uint64_t pid : ver->part_ids) {
                        referenced_parts.insert(pid);
                        auto& p = parts_[pid];
                        if (!p) {
                            p = std::make_shared<StorePart>();
                            p->id = pid;
                            p->kind = disk_parts[pid].first;
                            p->disk_bytes = disk_parts[pid].second;
                            p->on_ssd = true;
                            ssd_used_bytes_ += p->disk_bytes;
                        }
                        if (pid >= next_part_id_) next_part_id_ = pid + 1;
                    }
                    ChatEntry& ce = chats_[cid];
                    ce.chat_id = cid;
                    ce.lru_counter = lru;
                    set_ssd_version_locked(ce, ver);
                    if (cid >= next_chat_id_) next_chat_id_ = cid + 1;
                    if (lru >= lru_counter_) lru_counter_ = lru;
                }
            }
            if (!ok) {
                fs::remove(mp, ec);
            }
        }

        for (const auto& kv : disk_parts) {
            if (!referenced_parts.count(kv.first)) {
                fs::remove(part_path(kv.first, kv.second.first), ec);
            }
        }

        enforce_ssd_budget_locked(0);  // the limit may be smaller than at the last start

        if (!cfg_.quiet) {
            std::fprintf(stderr, "[nc-store] loaded %zu chats (%.2f MiB on SSD, dir=%s)\n",
                         chats_.size(), (double)ssd_used_bytes_ / (1024.0 * 1024.0),
                         fp_dir_.string().c_str());
            std::fflush(stderr);
        }
    }

    static std::shared_ptr<const NcKvSegmentData> load_segment_from_path(const std::filesystem::path& path) {
        static const char kPartMagic[8] = {'N', 'C', 'P', 'A', 'R', 'T', '0', '1'};
        try {
            auto seg = std::make_shared<NcKvSegmentData>();
            const bool ok = chat_store_detail::read_framed_file_stream(
                path, kPartMagic, (uint32_t)NcPartKind::Segment,
                [&](chat_store_detail::StreamBinReader& r) {
                    return chat_store_detail::deserialize_segment_from(r, *seg);
                });
            return ok ? seg : nullptr;
        } catch (...) {
            return nullptr;
        }
    }

    static std::shared_ptr<const NcCheckpointData> load_ckpt_from_path(const std::filesystem::path& path) {
        static const char kPartMagic[8] = {'N', 'C', 'P', 'A', 'R', 'T', '0', '1'};
        try {
            auto cp = std::make_shared<NcCheckpointData>();
            const bool ok = chat_store_detail::read_framed_file_stream(
                path, kPartMagic, (uint32_t)NcPartKind::Checkpoint,
                [&](chat_store_detail::StreamBinReader& r) {
                    return chat_store_detail::deserialize_checkpoint_from(r, *cp);
                });
            return ok ? cp : nullptr;
        } catch (...) {
            return nullptr;
        }
    }

    static std::shared_ptr<const NcKvTailData> load_tail_from_path(const std::filesystem::path& path) {
        static const char kPartMagic[8] = {'N', 'C', 'P', 'A', 'R', 'T', '0', '1'};
        try {
            auto t = std::make_shared<NcKvTailData>();
            const bool ok = chat_store_detail::read_framed_file_stream(
                path, kPartMagic, (uint32_t)NcPartKind::Tail,
                [&](chat_store_detail::StreamBinReader& r) {
                    return chat_store_detail::deserialize_tail_from(r, *t);
                });
            return ok ? t : nullptr;
        } catch (...) {
            return nullptr;
        }
    }

    NcChatStoreConfig cfg_;
    bool enabled_ = false;
    bool ssd_active_ = false;
    std::filesystem::path fp_dir_;
#ifdef _WIN32
    HANDLE lock_handle_ = INVALID_HANDLE_VALUE;
#else
    int lock_fd_ = -1;
#endif

    mutable std::mutex mu_;
    std::condition_variable cv_writer_;
    std::condition_variable cv_writer_space_;
    std::condition_variable cv_writer_done_;
    std::thread writer_thread_;
    bool writer_stop_ = false;
    std::atomic<bool> abort_writes_{false};
    bool writer_busy_ = false;
    uint64_t active_job_chat_id_ = 0;
    std::shared_ptr<std::atomic<bool>> active_job_cancel_;

    uint64_t next_chat_id_ = 1;
    uint64_t next_part_id_ = 1;
    uint64_t next_job_id_ = 0;
    uint64_t lru_counter_ = 0;
    uint64_t ram_used_bytes_ = 0;
    uint64_t ssd_used_bytes_ = 0;
    size_t queued_write_bytes_ = 0;
    std::atomic<uint64_t> total_ssd_written_bytes_{0};

    std::unordered_map<uint64_t, std::shared_ptr<StorePart>> parts_;
    std::unordered_map<uint64_t, ChatEntry> chats_;
    std::deque<WriteJob> write_queue_;
};

}  // namespace strata::nemochonk
