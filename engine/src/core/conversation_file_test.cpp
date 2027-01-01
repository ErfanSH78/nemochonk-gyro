// CPU-only tests for the on-disk session format (include/strata/core/conversation_file.hpp).
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model.
#include "strata/core/conversation_file.hpp"
#include "strata/core/session_save_reclaim.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <new>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#if defined(__APPLE__) && defined(STRATA_Q4_LITE)
#include <fcntl.h>
#include <sys/mman.h>
#endif
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

ConversationBuffer pattern(size_t n, uint8_t seed) {
    ConversationBuffer b;
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
        return true;
    });
    return b;
}

std::vector<uint8_t> bytes_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

ConversationCheckpoint checkpoint(size_t tokens, uint8_t seed) {
    ConversationCheckpoint c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(1000 + i));
    c.imgs = {{3, 0x1234567890abcdefull ^ seed}};
    c.gdn = bytes_of(4099, seed);
    c.ple = bytes_of(77, seed + 1);
    c.tails = bytes_of(301, seed + 2);
    c.dead = bytes_of(64, seed + 3);
    c.block_pos = bytes_of(8, seed + 4);
    c.used = 42 + seed;
    return c;
}

SavedConversation sample() {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(100 + i);
    s.layer_lo = 0; s.layer_hi = 48;
    s.cvec = false;
    s.live = checkpoint(1000, 1);
    s.checkpoints.push_back(checkpoint(10, 2));
    s.checkpoints.push_back(checkpoint(500, 3));
    for (int layer = 0; layer < 3; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer; kv.cells = 1024; kv.heads = 2; kv.head_dim = 256;
        kv.page_size = 64; kv.pooled_rows = layer == 2 ? 0 : 9; kv.idx_dim = 128;
        // > 16 MiB so the buffer spans several segments
        kv.k = pattern(layer == 0 ? (17u << 20) + 5 : 4096, uint8_t(layer));
        kv.v = pattern(4096 + layer, uint8_t(layer + 10));
        kv.k_scale = pattern(layer == 1 ? 0 : 512, uint8_t(layer + 20));
        kv.v_scale = pattern(512, uint8_t(layer + 30));
        kv.pooled = pattern(layer == 2 ? 0 : 9 * 128 * 4, uint8_t(layer + 40));
        s.kv.push_back(std::move(kv));
    }
    return s;
}

// format v1 golden: the file the fixed sample() gives (size and session_hash64 of all bytes, seed 0)
constexpr size_t kGoldenSize = 17878535;
constexpr uint64_t kGoldenHash = 0x70f812b350360d09ull;

bool same_checkpoint(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails &&
           a.dead == b.dead && a.block_pos == b.block_pos && a.used == b.used && b.stage_parts.empty();
}

bool same(const SavedConversation& a, const SavedConversation& b) {
    if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi || a.cvec != b.cvec ||
        !same_checkpoint(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() || a.kv.size() != b.kv.size())
        return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!same_checkpoint(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i) {
        const auto& x = a.kv[i]; const auto& y = b.kv[i];
        if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
            x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim ||
            !(x.k == y.k) || !(x.v == y.v) || !(x.k_scale == y.k_scale) || !(x.v_scale == y.v_scale) ||
            !(x.pooled == y.pooled)) return false;
    }
    return true;
}

std::vector<char> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void spit(const fs::path& p, const std::vector<char>& d) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(d.data(), (std::streamsize) d.size());
}

// no temporary file (any leftover of a write) in the directory
bool no_temp(const fs::path& dir) {
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0 && n != "keep.bin.tmp") return false;
    }
    return true;
}

bool rejects(const fs::path& p, const SessionFileIdentity& id, const char* expect = nullptr,
             const SessionReadLimits& limits = {}) {
    SavedConversation out;
    size_t bytes = 0;
    std::string error;
    const bool ok = session_file_read(p.string(), id, out, bytes, error, limits);
    if (!ok && expect && error.find(expect) == std::string::npos) {
        std::fprintf(stderr, "  unexpected error text: %s (wanted %s)\n", error.c_str(), expect);
        return false;
    }
    return !ok && !error.empty();
}

// same() plus the later stage images, compared stage by stage
bool same_full(const SavedConversation& a, const SavedConversation& b) {
    if (!same(a, b)) return false;
    if (a.stage_images.size() != b.stage_images.size()) return false;
    for (size_t i = 0; i < a.stage_images.size(); ++i)
        if (!same(a.stage_images[i], b.stage_images[i])) return false;
    return true;
}

uint32_t file_version(const std::vector<char>& d) {
    uint32_t v = 0; std::memcpy(&v, d.data() + 8, 4); return v;
}

// a two-stage image: stage 0 is sample() (layers [0,48)), one later stage owns [48,96) with its own checkpoints/K/V
SavedConversation two_stage() {
    SavedConversation s = sample();
    SavedConversation st;
    for (size_t i = 0; i < st.geometry.size(); ++i) st.geometry[i] = int64_t(100 + i);   // same model geometry
    st.layer_lo = 48; st.layer_hi = 96;
    st.cvec = false;
    st.live = checkpoint(20, 7);
    st.checkpoints.push_back(checkpoint(5, 8));
    for (int layer = 0; layer < 2; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer; kv.cells = 512; kv.heads = 2; kv.head_dim = 256;
        kv.page_size = 64; kv.pooled_rows = 0; kv.idx_dim = 128;
        kv.k = pattern(1024, uint8_t(50 + layer));
        kv.v = pattern(1024 + layer, uint8_t(60 + layer));
        kv.k_scale = pattern(256, uint8_t(70 + layer));
        kv.v_scale = pattern(256, uint8_t(80 + layer));
        kv.pooled = pattern(0, 0);
        st.kv.push_back(std::move(kv));
    }
    s.stage_images.push_back(std::move(st));
    return s;
}
} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("strata-session-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0x1111222233334444ull, 0x5555666677778888ull};
    const SavedConversation original = sample();
    const fs::path good = dir / "good.bin";

    // round trip
    size_t written = 0;
    std::string error;
    check(session_file_write(good.string(), original, id, written, error), "write succeeds");
    check(error.empty(), "write leaves no error");

    // golden: format v1 is frozen. The fixed sample must give these exact bytes (little-endian header fields at
    // fixed offsets, and a fixed hash of the whole file); a format change must bump the version and this test.
    {
        const std::vector<char> g = slurp(good);
        auto u32 = [&](size_t o) { uint32_t v = 0; for (int i = 3; i >= 0; --i) v = v << 8 | uint8_t(g[o + i]); return v; };
        auto u64 = [&](size_t o) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = v << 8 | uint8_t(g[o + i]); return v; };
        check(g.size() >= 80 && std::memcmp(g.data(), "STRSESS\x01", 8) == 0, "golden: magic");
        check(u32(8) == 1 && u32(12) == 64, "golden: version 1, header 64 bytes (little-endian)");
        check(u64(16) == id.model && u64(24) == id.config, "golden: fingerprints at offsets 16 and 24");
        check(u64(32) == g.size() - 64 - 16, "golden: payload length at offset 32");
        check(u64(40) == 0 && u64(48) == 0, "golden: reserved fields are zero");
        check(std::memcmp(g.data() + g.size() - 8, "STRSEND\x01", 8) == 0, "golden: end marker");
        const uint64_t h = session_hash64(g.data(), g.size(), 0);
        const char* golden = std::getenv("STRATA_SESSION_GOLDEN_PRINT");
        if (golden) std::printf("golden size %zu hash %016llx\n", g.size(), (unsigned long long)h);
        check(g.size() == kGoldenSize && h == kGoldenHash, "golden: the fixed sample's file bytes are unchanged");
    }
    check(written == fs::file_size(good), "write reports the file size");
    check(no_temp(dir), "no temporary left behind");
    {
        SavedConversation back;
        size_t read = 0;
        check(session_file_read(good.string(), id, back, read, error), "read succeeds");
        check(read == written, "read reports the file size");
        check(same(original, back), "round trip is identical");
    }
    // writing twice produces the same bytes (deterministic format)
    {
        const fs::path again = dir / "again.bin";
        check(session_file_write(again.string(), original, id, written, error), "second write");
        check(slurp(again) == slurp(good), "format is deterministic");
    }
    // saving over an existing file replaces it (MoveFileExW on Windows, rename elsewhere)
    {
        const fs::path over = dir / "over.bin";
        spit(over, std::vector<char>(100, 'o'));
        check(session_file_write(over.string(), original, id, written, error), "write over an existing file");
        check(slurp(over) == slurp(good), "existing file replaced by the session");
        check(no_temp(dir), "no temporary left behind after replace");
    }
    // buffered I/O (the path taken where direct I/O is refused or unavailable) writes and reads the same bytes
    {
        const char* inherited = std::getenv("STRATA_SESSION_BUFFERED");
        const std::string kept = inherited ? inherited : "";
        set_env("STRATA_SESSION_BUFFERED", "1");
        const fs::path p = dir / "buffered.bin";
        check(session_file_write(p.string(), original, id, written, error), "buffered write");
        check(slurp(p) == slurp(good), "buffered write equals the default write");
        SavedConversation back;
        size_t read = 0;
        check(session_file_read(p.string(), id, back, read, error) && same(original, back), "buffered read");
        set_env("STRATA_SESSION_BUFFERED", inherited ? kept.c_str() : nullptr);   // the caller's choice again
    }

    const std::vector<char> image = slurp(good);
    // truncation at every structural boundary and in the middle
    for (size_t cut : {size_t(0), size_t(7), size_t(63), size_t(64), size_t(65), size_t(200), image.size() / 2,
                       image.size() - 17, image.size() - 16, image.size() - 8, image.size() - 1}) {
        const fs::path p = dir / "cut.bin";
        spit(p, std::vector<char>(image.begin(), image.begin() + (std::ptrdiff_t) cut));
        check(rejects(p, id), "truncated file rejected");
    }
    // trailing garbage
    {
        auto d = image; d.push_back('x');
        const fs::path p = dir / "tail.bin"; spit(p, d);
        check(rejects(p, id, "size"), "file with trailing bytes rejected");
    }
    // flipped payload byte (inside the big K buffer), flipped header byte, flipped trailer
    for (size_t at : {size_t(64 + 300), image.size() / 2, size_t(20), image.size() - 12, image.size() - 3}) {
        auto d = image; d[at] ^= 0x40;
        const fs::path p = dir / "flip.bin"; spit(p, d);
        check(rejects(p, id), "corrupted byte rejected");
    }
    // other model or other configuration
    check(rejects(good, {id.model ^ 1, id.config}, "model"), "different model fingerprint rejected");
    check(rejects(good, {id.model, id.config ^ 1}, "config"), "different configuration rejected");
    // wrong version: header field patched and header hash recomputed so only the version differs.
    // v1 and v3 are accepted; v2 (reserved for #2247's state codec) and v4+ are rejected.
    {
        auto d = image;
        uint32_t v = 4; std::memcpy(d.data() + 8, &v, 4);
        const uint64_t h = session_hash64(d.data(), 56, 0); std::memcpy(d.data() + 56, &h, 8);
        const fs::path p = dir / "ver.bin"; spit(p, d);
        check(rejects(p, id, "version"), "unknown version (4) rejected");
    }
    // v2 is reserved for #2247's state codec; this build rejects it explicitly (not a silent v1 misparse).
    {
        auto d = image;
        uint32_t v = 2; std::memcpy(d.data() + 8, &v, 4);
        const uint64_t h = session_hash64(d.data(), 56, 0); std::memcpy(d.data() + 56, &h, 8);
        const fs::path p = dir / "ver2.bin"; spit(p, d);
        check(rejects(p, id, "version"), "version 2 (state codec) rejected by this build");
    }
    // a corrupted element count with a recomputed payload hash must fail on bounds, not allocate
    {
        auto d = image;
        // payload starts at 64: geometry 18*8, layer_lo, layer_hi, cvec = 21*8 bytes, then live.ids count
        const size_t at = 64 + 21 * 8;
        uint64_t huge = 0x0fffffffffffffffull; std::memcpy(d.data() + at, &huge, 8);
        uint64_t payload = 0; std::memcpy(&payload, d.data() + 32, 8);
        const uint64_t h = session_hash64(d.data() + 64, payload, 0);
        std::memcpy(d.data() + 64 + payload, &h, 8);
        const fs::path p = dir / "count.bin"; spit(p, d);
        check(rejects(p, id, "count"), "oversized count rejected before allocation");
    }
    // missing file
    check(rejects(dir / "absent.bin", id), "missing file rejected");
    // a failed read leaves the destination untouched
    {
        SavedConversation keep = sample();
        size_t b = 0;
        check(!session_file_read((dir / "absent.bin").string(), id, keep, b, error), "missing read fails");
        check(same(keep, original), "failed read does not modify the destination");
    }
    // layer-split images are not written; no file appears
    {
        SavedConversation split = sample();
        split.live.stage_parts.push_back(checkpoint(1, 9));
        const fs::path p = dir / "split.bin";
        check(!session_file_write(p.string(), split, id, written, error), "layer-split image refused");
        check(!fs::exists(p) && no_temp(dir), "refused write leaves no file");
    }
    // the same refusal for a later stage's own checkpoints: put_checkpoint has no room for stage_parts, so a stage
    // image carrying them would round-trip silently truncated
    {
        SavedConversation split = two_stage();
        split.stage_images[0].checkpoints.back().stage_parts.push_back(checkpoint(1, 10));
        const fs::path p = dir / "stageparts.bin";
        check(!session_file_write(p.string(), split, id, written, error), "a stage image with checkpoint parts refused");
        check(error.find("layer-split state") != std::string::npos, "the refusal names the split-state guard");
        check(!fs::exists(p) && no_temp(dir), "refused stage-part write leaves no file");
    }
    // ... and for a later stage's live checkpoint, which the same writer cannot round-trip
    {
        SavedConversation split = two_stage();
        split.stage_images[0].live.stage_parts.push_back(checkpoint(1, 11));
        const fs::path p = dir / "stageparts_live.bin";
        check(!session_file_write(p.string(), split, id, written, error), "a stage image with live parts refused");
        check(error.find("layer-split state") != std::string::npos, "the refusal names the split-state guard");
        check(!fs::exists(p) && no_temp(dir), "refused live-part write leaves no file");
    }
    // a write into a missing directory fails cleanly
    check(!session_file_write((dir / "nope" / "x.bin").string(), original, id, written, error),
          "write into a missing directory fails");
    // the hash is position-sensitive and seed-sensitive
    {
        const char a[] = "abcdefghijklmnopqrstuvwxyz0123456789", b[] = "bacdefghijklmnopqrstuvwxyz0123456789";
        check(session_hash64(a, sizeof a, 0) != session_hash64(b, sizeof b, 0), "hash sees swapped bytes");
        check(session_hash64(a, sizeof a, 0) != session_hash64(a, sizeof a, 1), "hash sees the seed");
        SessionHasher h; h.update(a, 5); h.update(a + 5, sizeof a - 5);
        check(h.digest() == session_hash64(a, sizeof a, 0), "streaming hash equals one-shot hash");
    }
    // model fingerprint: changes with content at the head of a file and with the file list
    {
        const fs::path m1 = dir / "m1.bin", m2 = dir / "m2.bin";
        spit(m1, std::vector<char>(3u << 20, 'a'));
        spit(m2, std::vector<char>(100, 'b'));
        uint64_t f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0, f8 = 0;
        const std::vector<SessionModelFile> both = {{"a", m1.string()}, {"b", m2.string()}};
        check(session_model_fingerprint(both, f1, error), "fingerprint ok");
        const std::vector<SessionModelFile> subset = {{"a", m1.string()}};
        const std::vector<SessionModelFile> roles = {{"b", m1.string()}, {"a", m2.string()}};
        check(session_model_fingerprint(subset, f2, error), "fingerprint subset ok");
        check(session_model_fingerprint(roles, f5, error), "fingerprint roles ok");
        check(f1 != f5, "fingerprint follows the role each file plays");
        // a moved folder: same roles, same bytes, other paths
        const fs::path moved = dir / "moved";
        fs::create_directories(moved);
        fs::copy_file(m1, moved / "m1.bin"); fs::copy_file(m2, moved / "m2.bin");
        const std::vector<SessionModelFile> moved_list = {{"a", (moved / "m1.bin").string()}, {"b", (moved / "m2.bin").string()}};
        check(session_model_fingerprint(moved_list, f6, error) && f6 == f1, "fingerprint does not follow the folder");
        // an optional input that is absent is recorded, not an error; a present one changes the fingerprint
        const std::vector<SessionModelFile> absent = {{"a", m1.string()}, {"b", m2.string()}, {"c", (dir / "nothere").string(), true}};
        const std::vector<SessionModelFile> present = {{"a", m1.string()}, {"b", m2.string()}, {"c", m2.string(), true}};
        check(session_model_fingerprint(absent, f7, error), "absent optional input ok");
        check(session_model_fingerprint(present, f8, error) &&
              f7 != f8 && f7 != f1, "optional input presence enters the fingerprint");
        auto d = slurp(m1); d[10] = 'z'; spit(m1, d);
        check(session_model_fingerprint(both, f3, error), "fingerprint after edit ok");
        check(f1 != f2 && f1 != f3, "fingerprint follows files and content");
        check(!session_model_fingerprint({{"x", (dir / "absent").string()}}, f4, error), "fingerprint of a missing file fails");
    }

    // only the deepest checkpoint is worth a disk write: the next turn resumes from it
    {
        std::vector<ConversationCheckpoint> chain;
        check(session_checkpoints_to_save(chain).empty(), "no checkpoints, none saved");
        chain.push_back(checkpoint(10, 2));
        chain.push_back(checkpoint(700, 3));
        chain.push_back(checkpoint(500, 4));
        const auto kept = session_checkpoints_to_save(chain);
        check(kept.size() == 1 && same_checkpoint(kept[0], chain[1]), "deepest checkpoint kept, alone");
    }
    // K/V streamed from its owner (no host copy): the same bytes as writing the captured image
    {
        SavedConversation meta = original;
        meta.kv.clear();
        std::vector<SessionKvSource> sources;
        for (const auto& k : original.kv) {
            SessionKvSource s;
            s.format = k.format; s.cells = k.cells; s.heads = k.heads; s.head_dim = k.head_dim;
            s.page_size = k.page_size; s.pooled_rows = k.pooled_rows; s.idx_dim = k.idx_dim;
            const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (size_t i = 0; i < 5; ++i) s.sizes[i] = parts[i]->size();
            s.read = [parts](size_t part, size_t offset, void* dst, size_t n) {
                return parts[part]->read(dst, offset, n);
            };
            sources.push_back(std::move(s));
        }
        const fs::path p = dir / "streamed.bin";
        check(session_file_write(p.string(), meta, sources, id, written, error), "streamed write succeeds");
        check(slurp(p) == image, "streamed write equals the captured-image write");
        // a failing source leaves no file
        auto broken = sources;
        broken[1].read = [](size_t, size_t, void*, size_t) { return false; };
        const fs::path q = dir / "broken.bin";
        check(!session_file_write(q.string(), meta, broken, id, written, error), "failing source fails the write");
        check(!fs::exists(q) && no_temp(dir), "failed streamed write leaves no file");
        // K/V in the image and as sources at once is ambiguous: refused
        check(!session_file_write((dir / "both.bin").string(), original, sources, id, written, error),
              "image K/V plus sources refused");
    }

    // the configuration fingerprint: every field counts, doubles by their exact bits
    {
        SessionConfig c;
        c.engine_version = "0.1.38"; c.backend = "cuda"; c.kv = "int8"; c.max_context = 65536; c.kv_resident = 0;
        c.mtp_window = 4; c.rope.type = 0; c.rope.freq_base = 1e7; c.rope.factor = 1.0; c.rope.freq_scale = 1.0;
        c.rope.orig_ctx = 262144; c.rope.attn_factor = 1.0; c.rope.beta_fast = 32; c.rope.beta_slow = 1;
        c.switches = {{"STRATA_FAST_GDN", 0}};
        const uint64_t base = session_config_fingerprint(c);
        check(session_config_fingerprint(c) == base, "config fingerprint is deterministic");
        auto differs = [&](auto edit) { SessionConfig d = c; edit(d); return session_config_fingerprint(d) != base; };
        check(differs([](SessionConfig& d) { d.engine_version = "0.1.39"; }), "engine version enters the config");
        check(differs([](SessionConfig& d) { d.backend = "hip"; }), "backend enters the config");
        check(differs([](SessionConfig& d) { d.kv = "fp16"; }), "kv enters the config");
        check(differs([](SessionConfig& d) { d.max_context = 65537; }), "max context enters the config");
        check(differs([](SessionConfig& d) { d.kv_resident = 1; }), "kv residency enters the config");
        check(differs([](SessionConfig& d) { d.mtp_window = 0; }), "mtp window enters the config");
        check(differs([](SessionConfig& d) { d.kv_rot = true; }), "kv rotation enters the config");
        check(differs([](SessionConfig& d) { d.rope.factor = std::nextafter(1.0, 2.0); }),
              "a one-ulp rope change enters the config");
        check(differs([](SessionConfig& d) { d.rope.type = 2; }), "rope type enters the config");
        check(differs([](SessionConfig& d) { d.rope.beta_slow = 2; }), "rope beta enters the config");
        check(differs([](SessionConfig& d) { d.cvec = 7; }), "control vectors enter the config");
        check(differs([](SessionConfig& d) { d.switches[0].second = 1; }), "a switch value enters the config");
        check(differs([](SessionConfig& d) { d.switches.push_back({"X", 0}); }), "the switch list enters the config");
        // field boundaries: ("ab","c") and ("a","bc") hash differently
        SessionIdentityBuilder x(1), y(1);
        x.str("ab", "c"); y.str("a", "bc");
        check(x.digest() != y.digest(), "identity fields are length-delimited");
        SessionIdentityBuilder i(1), u(1);
        i.i64("n", 5); u.u64("n", 5);
        check(i.digest() != u.digest(), "identity fields are typed");
    }
    // bounds a read checks before it allocates, and the caller's admission
    {
        SessionReadLimits l;
        l.max_tokens = 999;   // the live state holds 1000
        check(rejects(good, id, "limit", l), "token count over the limit refused");
        l = {}; l.max_checkpoints = 1;
        check(rejects(good, id, "limit", l), "checkpoint count over the limit refused");
        l = {}; l.max_kv_layers = 2;
        check(rejects(good, id, "limit", l), "K/V layer count over the limit refused");
        l = {}; l.max_file_bytes = image.size() - 1;
        check(rejects(good, id, "limit", l), "file over the size limit refused");
        l = {};
        uint64_t asked = 0;
        l.admit = [&](uint64_t n, std::string& why) { asked = n; why = "no room for it"; return false; };
        check(rejects(good, id, "no room", l) && asked == session_read_peak_bytes(image.size()) &&
              asked > image.size(), "admission sees the parse's peak (more than the file) and can refuse");
        l = {};
        bool admitted = false;
        l.admit = [&](uint64_t, std::string&) { admitted = true; return true; };
        check(rejects(good, {id.model ^ 1, id.config}, "model", l) && !admitted,
              "admission is not asked for a foreign file");
        SavedConversation back;
        size_t n = 0;
        check(session_file_read(good.string(), id, back, n, error, l) && admitted && same(back, original),
              "admitted file reads");
    }
    // free-space reserve: an impossible reserve refuses the write and leaves the existing file untouched
    {
        const fs::path p = dir / "reserve.bin";
        spit(p, std::vector<char>(10, 'r'));
        SessionWriteOptions opt;
        opt.min_free_bytes = UINT64_MAX / 2;
        check(!session_file_write(p.string(), original, id, written, error, opt) &&
              error.find("disk space") != std::string::npos, "write over the free-space reserve refused");
        check(slurp(p) == std::vector<char>(10, 'r') && no_temp(dir), "refused write keeps the old file, no temporary");
        opt.min_free_bytes = 1;
        uint64_t calls = 0;
        opt.progress = [&](uint64_t, uint64_t) { ++calls; };
        check(session_file_write(p.string(), original, id, written, error, opt) && slurp(p) == image,
              "write with a small reserve succeeds");
    }
    // a failed write over an existing session keeps it, and touches no other file (a planted "<name>.tmp", the old
    // fixed temporary pattern included)
    {
        const fs::path p = dir / "keep.bin", planted = dir / "keep.bin.tmp";
        check(session_file_write(p.string(), original, id, written, error), "keep: first write");
        spit(planted, std::vector<char>(5, 'p'));
        SavedConversation meta = original;
        meta.kv.clear();
        std::vector<SessionKvSource> broken(1);
        broken[0].sizes = {100, 0, 0, 0, 0};
        broken[0].read = [](size_t, size_t, void*, size_t) { return false; };
        check(!session_file_write(p.string(), meta, broken, id, written, error), "keep: failing write fails");
        check(slurp(p) == image, "keep: the previous session survives a failed write");
        check(slurp(planted) == std::vector<char>(5, 'p') && no_temp(dir), "keep: no other file touched");
    }
    // R1: the input list carries every expert file the loader resolved, per (layer, role) - a GGUF that only
    // native_experts.txt names changes the fingerprint when it changes; one file in two roles is two entries
    {
        const fs::path g1 = dir / "ext-a.gguf", g2 = dir / "ext-b.gguf";
        spit(g1, std::vector<char>(4096, 'g'));
        spit(g2, std::vector<char>(4096, 'h'));
        SessionInputs in;
        in.native_shards = {g1.string()};
        in.experts = {{"expert blk.0.ffn_gate", g1.string()}, {"expert blk.0.ffn_up", g2.string()},
                      {"expert blk.0.ffn_down", g2.string()}};
        const auto list = session_model_inputs(in);
        check(list.size() == 4, "inputs: shard plus three expert roles, none merged");
        uint64_t a = 0, b = 0, c = 0;
        check(session_model_fingerprint(list, a, error), "inputs: fingerprint");
        auto d = slurp(g2); d[0] = 'X'; spit(g2, d);   // the expert-only file changes; the CLI shard does not
        check(session_model_fingerprint(list, b, error) && a != b, "inputs: an expert-only GGUF enters the fingerprint");
        SessionInputs swapped = in;
        std::swap(swapped.experts[0].second, swapped.experts[1].second);
        check(session_model_fingerprint(session_model_inputs(swapped), c, error) && c != b,
              "inputs: the role each expert file plays enters the fingerprint");
    }
    // spill fp: an --mtp directory holding only draft_vocab.bin (an rt dir) resolves to the sibling GGUF the Metal
    // loader opens, not to dense.bin it never has; a pack dir keeps its own files; a cleared drafter lists nothing
    {
        const fs::path mroot = dir / "mtp", mdir = mroot / "rt", gg = mroot / "mtp-q2_0.gguf";   // the live layout: <data>/mtp/rt + sibling GGUF
        fs::create_directories(mdir);
        spit(mdir / "draft_vocab.bin", std::vector<char>(512, 'v'));
        spit(gg, std::vector<char>(4096, 'q'));
        const auto rt_list = session_mtp_pack_files(mdir.string());
        bool has_gguf = false, has_vocab = false, has_dense = false;
        for (const auto& e : rt_list) {
            if (e.path == gg.string()) has_gguf = true;
            if (e.role == "mtp draft_vocab.bin") has_vocab = true;
            if (e.path.find("dense.bin") != std::string::npos) has_dense = true;
        }
        check(has_gguf && has_vocab && !has_dense, "spill fp: an rt dir resolves to the sibling GGUF, no dense.bin");
        uint64_t fa = 0, fb = 0, fc = 0;
        check(session_model_fingerprint(rt_list, fa, error), "spill fp: the rt dir fingerprints");
        check(session_model_fingerprint(session_mtp_pack_files(mdir.string()), fb, error) && fa == fb,
              "spill fp: the fingerprint is stable");
        auto d = slurp(gg); d[0] = 'X'; spit(gg, d);
        check(session_model_fingerprint(rt_list, fc, error) && fc != fa, "spill fp: the sibling GGUF enters the fingerprint");
        // a pack folder keeps what its loader opens; an empty one and a cleared drafter list nothing
        const fs::path pdir = dir / "mtp-pack";
        fs::create_directories(pdir);
        spit(pdir / "dense.txt", std::vector<char>(64, 't'));
        spit(pdir / "dense.bin", std::vector<char>(1024, 'd'));
        const auto pl = session_mtp_pack_files(pdir.string());
        check(pl.size() == 2 && pl[0].role == "mtp dense.txt" && pl[1].role == "mtp dense.bin",
              "spill fp: a pack dir lists its own files, no sibling GGUF");
        check(session_model_fingerprint(pl, fa, error), "spill fp: the pack dir fingerprints");
        const fs::path edir = dir / "mtp-empty";
        fs::create_directories(edir);
        check(session_mtp_pack_files(edir.string()).empty(), "spill fp: a folder with nothing opens nothing");
        check(session_mtp_pack_files("").empty(), "spill fp: a cleared drafter lists no entry");
        // an --mtp GGUF file is the drafter itself; --mtp-draft-vocab names the subset explicitly
        const auto gl = session_mtp_pack_files(gg.string());
        check(gl.size() == 2 && gl[0].role == "mtp gguf" && gl[0].path == gg.string() &&
              gl[1].role == "mtp draft_vocab.bin" && gl[1].path == (mdir / "draft_vocab.bin").string(),
              "spill fp: --mtp FILE is the GGUF, with the rt vocab beside it");
        const fs::path vf = dir / "vocab-given.bin";
        spit(vf, std::vector<char>(256, 'w'));
        const auto vl = session_mtp_pack_files(mdir.string(), vf.string());
        check(vl.size() == 2 && vl[0].role == "mtp draft_vocab" && vl[0].path == vf.string() &&
              vl[1].role == "mtp gguf" && vl[1].path == gg.string(),
              "spill fp: --mtp-draft-vocab replaces the dir's vocab");
        // STRATA_METAL_MTP_GGUF (passed through by generate.cpp) overrides the sibling path, as window.cpp does
        const auto el = session_mtp_pack_files(mdir.string(), "", gg.string());
        check(el.size() == 2 && el[0].role == "mtp gguf" && el[0].path == gg.string() &&
              el[1].role == "mtp draft_vocab.bin", "spill fp: the env override names the GGUF");
    }
    // R2: runtime limits bound every array before it is allocated, and the file size follows from them
    {
        auto exact = [&] {
            SessionReadLimits l;
            l.max_tokens = 1000; l.max_checkpoints = 2; l.max_kv_layers = 3;
            l.geometry = original.geometry;
            l.layer_range = std::make_pair(original.layer_lo, original.layer_hi);
            l.max_state_bytes = {4099, 77, 301, 64, 8};
            for (const auto& k : original.kv)
                l.max_kv_bytes.push_back({k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()});
            return l;
        };
        SavedConversation back;
        size_t n = 0;
        check(session_file_read(good.string(), id, back, n, error, exact()) && same(back, original),
              "limits: a file within the exact runtime limits reads");
        check(session_read_max_file_bytes(exact()) >= image.size() &&
              session_read_max_file_bytes(exact()) < UINT64_MAX, "limits: the runtime limits bound the file size");
        check(session_read_max_file_bytes(SessionReadLimits{}) == UINT64_MAX, "limits: open limits leave it open");
        auto l = exact(); l.max_state_bytes[0] = 4098;
        check(rejects(good, id, "limit", l), "limits: a GDN state over the runtime size refused");
        l = exact(); l.max_state_bytes[4] = 7;
        check(rejects(good, id, "limit", l), "limits: block_pos over the runtime size refused");
        l = exact(); l.max_kv_bytes[0][0] = original.kv[0].k.size() - 1;
        check(rejects(good, id, "limit", l), "limits: a K buffer over the runtime size refused");
        l = exact(); l.max_kv_bytes[2][1] = original.kv[2].v.size() - 1;
        check(rejects(good, id, "limit", l), "limits: the draft's V over the runtime size refused");
        l = exact(); (*l.geometry)[3] ^= 1;
        check(rejects(good, id, "geometry", l), "limits: another geometry refused before the state is read");
        l = exact(); l.layer_range = std::make_pair(int64_t(0), int64_t(24));
        check(rejects(good, id, "layer", l), "limits: another layer range refused");
        // a huge count in a state array with a recomputed hash: refused by the bound, nothing allocated
        auto d = image;
        // live: ids count (8) + 1000*4, imgs count (8) + 1*16, then the gdn byte count
        const size_t at = 64 + 21 * 8 + 8 + 1000 * 4 + 8 + 16;
        uint64_t was = 0; std::memcpy(&was, d.data() + at, 8);
        check(was == 4099, "limits: test offset finds the GDN count");
        uint64_t huge = 3ull << 30; std::memcpy(d.data() + at, &huge, 8);
        uint64_t payload = 0; std::memcpy(&payload, d.data() + 32, 8);
        const uint64_t h = session_hash64(d.data() + 64, payload, 0);
        std::memcpy(d.data() + 64 + payload, &h, 8);
        const fs::path p = dir / "bigstate.bin"; spit(p, d);
        check(rejects(p, id, nullptr, exact()), "limits: an oversized state count refused before allocation");
        // status kinds of a read
        SessionStatus st;
        check(!session_file_read(p.string(), id, back, n, error, exact(), &st) && st.error == SessionError::invalid,
              "status: a bad file is 'invalid'");
        l = exact();
        l.admit = [](uint64_t, std::string& why) { why = "no RAM"; return false; };
        check(!session_file_read(good.string(), id, back, n, error, l, &st) && st.error == SessionError::memory,
              "status: the RAM preflight is 'memory'");
    }
    // R3/R5: injected failures at each write step - kind, publication and the old file
    {
        const fs::path p = dir / "fault.bin";
        const std::vector<char> old(10, 'q');
        struct Case { const char* step; int err; SessionError kind; bool published; };
        for (const Case c : {Case{"write", ENOSPC, SessionError::storage, false},
#ifdef EDQUOT
                             Case{"write", EDQUOT, SessionError::storage, false},
#endif
                             Case{"write", EIO, SessionError::io, false},
                             Case{"file_flush", EIO, SessionError::io, false},
                             Case{"rename", EACCES, SessionError::io, false},
                             Case{"dir_flush", EIO, SessionError::io, true}}) {
            spit(p, old);
            SessionWriteOptions opt;
            const std::string want = c.step;
            const int code = c.err;
            opt.fault = [want, code](const char* step) { return want == step ? code : 0; };
            SessionStatus st;
            const bool ok = session_file_write(p.string(), original, id, written, error, opt, &st);
            check(!ok && st.error == c.kind, "fault: the failure has its kind");
            check(st.published == c.published, "fault: publication reported exactly");
            if (c.published) {
                check(slurp(p) == image && error.find("replaced") != std::string::npos,
                      "fault: after a published failure the new file is there and the error says so");
            } else {
                check(slurp(p) == old, "fault: a failure before the rename keeps the old file");
            }
            check(no_temp(dir), "fault: no temporary left behind");
        }
#ifndef _WIN32
        // a filesystem that cannot flush a folder: saved, and said
        spit(p, old);
        SessionWriteOptions opt;
        opt.fault = [](const char* step) { return std::string(step) == "dir_flush" ? EINVAL : 0; };
        SessionStatus st;
        check(session_file_write(p.string(), original, id, written, error, opt, &st) && st.dir_flush_unsupported &&
              slurp(p) == image, "fault: EINVAL on the folder flush is not a failure, and is reported");
#endif
        // the free-space preflight is 'storage'
        SessionWriteOptions big;
        big.min_free_bytes = UINT64_MAX / 2;
        SessionStatus st2;
        check(!session_file_write(p.string(), original, id, written, error, big, &st2) &&
              st2.error == SessionError::storage, "status: the free-space preflight is 'storage'");
        check(std::string(session_error_name(SessionError::storage)) == "storage" &&
              std::string(session_error_name(SessionError::memory)) == "memory" &&
              std::string(session_error_name(SessionError::invalid)) == "invalid" &&
              std::string(session_error_name(SessionError::io)) == "io", "status: protocol names");
    }
    // B: progress after every block, the last partial one included (a file below 16 MiB reports too), and the
    // blocking steps announced before they start
    {
        const fs::path p = dir / "progress.bin";
        std::vector<std::pair<uint64_t, uint64_t>> seen;
        std::vector<std::string> phases;
        SessionWriteOptions opt;
        opt.progress = [&](uint64_t d, uint64_t t) { seen.push_back({d, t}); };
        opt.phase = [&](const char* ph, uint64_t b) { phases.push_back(std::string(ph) + ":" + std::to_string(b)); };
        // a file below one block (the sample without its K/V layers) reports too: at the start and its one block
        SavedConversation small = original;
        small.kv.clear();
        check(session_file_write(p.string(), small, id, written, error, opt), "progress: small write");
        check(written > 0 && written < (16u << 20), "progress: the small file is below one block");
        check(seen.size() == 2 && seen[0] == std::make_pair(uint64_t(0), uint64_t(written)) &&
              seen[1] == std::make_pair(uint64_t(written), uint64_t(written)), "progress: start and the partial block");
        check(phases.size() == 2 && phases[0] == "flush:" + std::to_string(written) &&
              phases[1] == "publish:" + std::to_string(written), "progress: flush and publish announced, in order");
        opt.durable = false;
        phases.clear();
        check(session_file_write(p.string(), small, id, written, error, opt) && phases.size() == 1 &&
              phases[0].rfind("publish:", 0) == 0, "progress: no flush step announced without a flush");
        // a read reports every block, the first (the header's) included
        seen.clear();
        SessionReadLimits l;
        l.progress = [&](uint64_t d, uint64_t t) { seen.push_back({d, t}); };
        SavedConversation back;
        size_t n = 0;
        check(session_file_read(p.string(), id, back, n, error, l) && seen.size() == 1 &&
              seen[0] == std::make_pair(uint64_t(n), uint64_t(n)), "progress: a small read reports its one block");
        // the fixed sample: one full block and a partial one, both reported on write and on read
        seen.clear();
        opt.durable = true;
        check(session_file_write(p.string(), original, id, written, error, opt) && written > (16u << 20) &&
              written < (32u << 20), "progress: sample write");
        check(seen.size() == 3 && seen[1].first == (16u << 20) && seen[2].first == written,
              "progress: the sample's full block and its partial last block");
        seen.clear();
        check(session_file_read(p.string(), id, back, n, error, l) && seen.size() == 2 &&
              seen[0].first == (16u << 20) && seen[1].first == n, "progress: the sample's read reports both blocks");
        // a multi-block streamed write: 16 MiB blocks then the partial one, never more than a block apart
        SavedConversation meta = original;
        meta.kv.clear();
        std::vector<SessionKvSource> big(1);
        big[0].sizes = {(40u << 20) + 123, 0, 0, 0, 0};
        big[0].read = [](size_t, size_t, void* d, size_t c) { std::memset(d, 0x5a, c); return true; };
        seen.clear();
        opt.durable = true;
        check(session_file_write(p.string(), meta, big, id, written, error, opt), "progress: 40 MiB write");
        bool steps = seen.size() == 4 && seen.front().first == 0 && seen.back().first == written;
        for (size_t i = 1; i < seen.size(); ++i)
            steps = steps && seen[i].first > seen[i - 1].first && seen[i].first - seen[i - 1].first <= (16u << 20);
        check(steps, "progress: every block reported, at most 16 MiB apart, the last one at the end");
        // the allowance of a blocking step: bounded, growing with its size
        check(session_phase_limit_s(0) == 60 && session_phase_limit_s(1198691396) == 60 + (1198691396 >> 22) &&
              session_phase_limit_s(UINT64_MAX) == 3600, "phase limit: 60 s + 1 s per 4 MiB, at most an hour");
    }
    // A: the SAVE's RAM preflight comes BEFORE the checkpoint is copied
    {
        std::vector<ConversationCheckpoint> chain;
        chain.push_back(checkpoint(10, 2));
        chain.push_back(checkpoint(700, 3));
        chain.back().gdn.assign(8u << 20, 0x11);   // the deepest: an 8 MiB running state
        const auto before = chain;
        SessionSaveLive live;
        live.state_bytes = 5000; live.tokens = 1000; live.images = 1; live.kv_layers = 13;
        check(session_deepest_checkpoint(chain) == &chain[1], "save: deepest chosen by reference");
        {   // pin=N: the pinned checkpoint is the one kept, even when a deeper periodic one exists
            auto pinned_chain = chain;
            pinned_chain[0].pinned = true;
            check(session_deepest_checkpoint(pinned_chain) == &pinned_chain[0], "save: a pinned shared prefix beats a deeper checkpoint");
            check(session_deepest_checkpoint(chain) == &chain[1], "save: no pin, the deepest as before");
        }
        const uint64_t need = session_save_peak_bytes(&chain[1], live);
        check(need >= 2 * (uint64_t) chain[1].bytes() + 5000 + 4000 + (16u << 20) &&
              need <= 2 * (uint64_t) chain[1].bytes() + 5000 + 4000 + (18u << 20),
              "save: the peak counts two checkpoint copies, the live state, tokens and the buffer");
        SessionSaveLive huge = live;
        huge.state_bytes = UINT64_MAX;
        check(session_save_peak_bytes(&chain[1], huge) == UINT64_MAX, "save: the peak saturates");
        std::vector<ConversationCheckpoint> out(1);
        std::string why;
        uint64_t asked = 0;
        bool empty_when_asked = false;
        const auto refuse = [&](uint64_t n, std::string& w) { asked = n; empty_when_asked = out.empty(); w = "low RAM"; return false; };
        check(!session_save_checkpoints(chain, live, refuse, out, why) && why == "low RAM" && asked == need,
              "save: the preflight is asked for the peak and can refuse");
        check(empty_when_asked && out.empty(), "save: refused before any copy (nothing copied)");
        bool same_chain = chain.size() == before.size();
        for (size_t i = 0; same_chain && i < chain.size(); ++i) same_chain = same_checkpoint(chain[i], before[i]);
        check(same_chain, "save: a refusal leaves the live checkpoints untouched");
        const auto agree = [&](uint64_t, std::string&) { return true; };
        check(session_save_checkpoints(chain, live, agree, out, why) && out.size() == 1 &&
              same_checkpoint(out[0], chain[1]), "save: admitted, the deepest checkpoint is copied");
        check(session_save_checkpoints({}, live, agree, out, why) && out.empty(), "save: no checkpoints, none copied");
#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__) && !defined(STRATA_NO_RLIMIT_TEST)
        // under a real address-space limit that cannot hold one more copy: the refusal comes first, no bad_alloc;
        // and the same limit with an admitting preflight does fail at the copy (the test can see the difference)
        std::vector<ConversationCheckpoint> fat(1);
        fat[0].ids = {1, 2, 3};
        fat[0].gdn.assign(256u << 20, 0x22);
        const fs::path old_file = dir / "old-session.bin";
        spit(old_file, std::vector<char>(9, 'o'));
        std::fflush(nullptr);
        const pid_t pid = ::fork();
        if (pid == 0) {
            long pages = 0, rss = 0;
            if (FILE* f = std::fopen("/proc/self/statm", "r")) { if (std::fscanf(f, "%ld %ld", &pages, &rss) != 2) pages = 0; std::fclose(f); }
            struct rlimit rl {};
            rl.rlim_cur = rl.rlim_max = (rlim_t) pages * (rlim_t) ::sysconf(_SC_PAGESIZE) + (64u << 20);
            if (pages <= 0 || ::setrlimit(RLIMIT_AS, &rl) != 0) ::_exit(10);
            std::vector<ConversationCheckpoint> o2;
            std::string w;
            const auto low = [](uint64_t n, std::string& m) { m = "need " + std::to_string(n); return false; };
            bool refused = false;
            try { refused = !session_save_checkpoints(fat, live, low, o2, w) && o2.empty(); } catch (...) { ::_exit(11); }
            if (!refused) ::_exit(12);
            try { session_save_checkpoints(fat, live, agree, o2, w); } catch (const std::bad_alloc&) { ::_exit(0); }
            ::_exit(13);   // the copy fitted: the limit did not bite, the test proves nothing
        }
        int status = 0;
        check(pid > 0 && ::waitpid(pid, &status, 0) == pid, "save: low-memory child ran");
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "save: under a low address-space limit the preflight refuses before the copy (an admitted copy fails)");
        check(fat[0].gdn.size() == (256u << 20) && fat[0].gdn[12345] == 0x22 &&
              slurp(old_file) == std::vector<char>(9, 'o'), "save: live state and the old file intact");
#endif
    }
    // Opt-in pressure reclamation does not change the selected file bytes, even with pin=N.
    for (bool pin : {false, true}) {
        auto source = sample();
        source.checkpoints[0].pinned = pin;
        const auto live_before = source.live;
        auto expected = sample();
        expected.checkpoints = session_checkpoints_to_save(source.checkpoints);
        const fs::path before_path = dir / "reclaim-before.bin", after_path = dir / "reclaim-after.bin";
        check(session_file_write(before_path.string(), expected, id, written, error), "reclaim: baseline file written");
        ConversationCache parked(1u << 20, 4);
        SessionSaveLive sl; sl.state_bytes = source.live.bytes(); sl.tokens = source.live.ids.size();
        const auto freed = session_save_reclaim(source.checkpoints, parked, sl, 0,
                                                [] { return std::optional<uint64_t>(0); });
        check(freed.checkpoints == 1, "reclaim: a non-selected checkpoint released");
        check(same_checkpoint(source.live, live_before), "reclaim: live state remains intact");
        check(session_file_write(after_path.string(), source, id, written, error), "reclaim: file written after pressure");
        check(slurp(before_path) == slurp(after_path), "reclaim: file byte-identical to original selection");
        const auto old = slurp(after_path);
        SessionWriteOptions opt;
        opt.fault = [](const char* step) { return std::strcmp(step, "write") == 0 ? ENOSPC : 0; };
        SessionStatus status;
        check(!session_file_write(after_path.string(), source, id, written, error, opt, &status) &&
              status.error == SessionError::storage && !status.published, "reclaim: later write failure reported");
        check(slurp(after_path) == old && same_checkpoint(source.live, live_before) && no_temp(dir),
              "reclaim: later failure preserves old file and live state, no temporary left");
    }
    // R6: the folder the free-space query is asked about
    {
        check(session_free_space_dir("\\\\server\\share\\sessions\\chat.bin", true) == "\\\\server\\share\\sessions\\",
              "free space: UNC subfolder keeps its trailing backslash");
        check(session_free_space_dir("\\\\server\\share\\chat.bin", true) == "\\\\server\\share\\",
              "free space: UNC share root keeps its trailing backslash");
        check(session_free_space_dir("//server/share/s/chat.bin", true) == "\\\\server\\share\\s\\",
              "free space: forward slashes become backslashes");
        check(session_free_space_dir("C:\\chat.bin", true) == "C:\\", "free space: drive root");
        check(session_free_space_dir("C:chat.bin", true) == "C:\\", "free space: drive-relative name");
        check(session_free_space_dir("chat.bin", true).empty(), "free space: bare name is the current folder");
        check(session_free_space_dir("/a/b/chat.bin", false) == "/a/b", "free space: POSIX folder");
        check(session_free_space_dir("/chat.bin", false) == "/", "free space: POSIX root");
        check(session_free_space_dir("chat.bin", false) == ".", "free space: POSIX bare name");
    }
#ifndef _WIN32
    // what restore will not open: a symbolic link, a hard-linked file, a FIFO, a directory
    {
        const fs::path link = dir / "link.bin";
        fs::create_symlink(good, link);
        check(rejects(link, id, "symbolic link"), "a symbolic link is not followed");
        const fs::path hard = dir / "hard.bin";
        fs::create_hard_link(dir / "again.bin", hard);
        check(rejects(hard, id, "hard link"), "a hard-linked file is refused");
        fs::remove(hard);
        check(!rejects(dir / "again.bin", id), "the same file with one name again reads");
        const fs::path fifo = dir / "fifo.bin";
        check(::mkfifo(fifo.c_str(), 0600) == 0, "mkfifo");
        check(rejects(fifo, id, "regular"), "a FIFO is refused without blocking");
        check(rejects(dir / "moved", id, "regular"), "a directory is refused");
    }
    // saving over a symbolic link replaces the link, never writes through it; the new file is the owner's only
    {
        const fs::path target = dir / "target.bin", link = dir / "out-link.bin";
        spit(target, std::vector<char>(7, 't'));
        fs::create_symlink(target, link);
        check(session_file_write(link.string(), original, id, written, error), "write at a link name");
        check(!fs::is_symlink(link) && slurp(link) == image, "the link was replaced by the file");
        check(slurp(target) == std::vector<char>(7, 't'), "the link's target is untouched");
        struct stat st {};
        check(::stat(link.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "the session file is mode 0600");
    }
#if defined(__APPLE__) && defined(STRATA_Q4_LITE)
    // #11858: F_NOCACHE keeps macOS session spill payloads out of the unified buffer cache while
    // STRATA_SESSION_BUFFERED=1 uses ordinary buffered I/O.
    {
        auto resident_pages = [](const fs::path& p, size_t& total_pages) -> size_t {
            total_pages = 0;
            const int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) return 0;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return 0; }
            const long ps = ::sysconf(_SC_PAGESIZE);
            if (ps <= 0) { ::close(fd); return 0; }
            const size_t sz = (size_t) st.st_size;
            const size_t pages = (sz + (size_t) ps - 1) / (size_t) ps;
            void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (addr == MAP_FAILED) { ::close(fd); return 0; }
            std::vector<char> vec(pages, 0);
            size_t res = 0;
            if (::mincore(addr, sz, vec.data()) == 0) {
                total_pages = pages;
                for (size_t i = 0; i < pages; ++i)
                    if ((static_cast<unsigned char>(vec[i]) & 1u) != 0) ++res;
            }
            ::munmap(addr, sz);
            ::close(fd);
            return res;
        };
        const char* inherited = std::getenv("STRATA_SESSION_BUFFERED");
        const std::string kept = inherited ? inherited : "";

        set_env("STRATA_SESSION_BUFFERED", "1");
        const fs::path buf_path = dir / "cache-buffered.bin";
        check(session_file_write(buf_path.string(), original, id, written, error), "page cache: buffered write");
        size_t total_pages = 0;
        const size_t buf_res = resident_pages(buf_path, total_pages);

        set_env("STRATA_SESSION_BUFFERED", nullptr);
        const fs::path dir_path = dir / "cache-direct.bin";
        check(session_file_write(dir_path.string(), original, id, written, error), "page cache: default write");
        size_t dir_write_pages = 0;
        const size_t write_res = resident_pages(dir_path, dir_write_pages);

        SavedConversation back;
        size_t read_bytes = 0;
        check(session_file_read(dir_path.string(), id, back, read_bytes, error) && same(original, back),
              "page cache: default read");
        size_t dir_read_pages = 0;
        const size_t read_res = resident_pages(dir_path, dir_read_pages);

        set_env("STRATA_SESSION_BUFFERED", inherited ? kept.c_str() : nullptr);
        std::printf("mincore pages: buffered=%zu/%zu direct_write=%zu/%zu direct_read=%zu/%zu\n",
                    buf_res, total_pages, write_res, dir_write_pages, read_res, dir_read_pages);
        if (total_pages > 0 && dir_write_pages == total_pages && dir_read_pages == total_pages &&
            buf_res * 2 > total_pages) {
            check(write_res * 16 < total_pages, "page cache: macOS write stays out of unified buffer cache");
            check(read_res * 16 < total_pages, "page cache: macOS read stays out of unified buffer cache");
        }
    }
#endif
#endif

    // ---- multi-GPU stage format (v3) ----
    // a two-stage image writes as v3 and reads back identical, including the later stage
    {
        SavedConversation two = two_stage();
        const fs::path p = dir / "twostage.bin";
        check(session_file_write(p.string(), two, id, written, error), "two-stage image written");
        const auto d = slurp(p);
        check(file_version(d) == 3, "a split image is written as version 3 (never silently truncated to v1)");
        SavedConversation back; size_t n = 0; std::string err;
        check(session_file_read(p.string(), id, back, n, err) && back.stage_images.size() == 1 &&
              same_full(two, back), "two-stage round trip is identical");
    }
    // a v3 file truncated inside its stage section is rejected.  A plain truncation is caught by the file-size
    // check (the header still declares the full payload); a truncation whose header is made self-consistent with
    // the shorter file reaches the parser, which stops at the truncated stage section ("payload ends early").
    {
        const auto d = slurp(dir / "twostage.bin");
        const size_t V = d.size();
        // stage 0's payload is byte-identical to the v1 file's, so the stage section begins where the v1 trailer is
        const size_t stage0_end = image.size() - 16;
        check(stage0_end + 100 < V - 16, "the v3 file has a stage section to truncate");
        // plain truncations inside the stage section: rejected (the declared payload no longer matches the file)
        for (size_t cut : {stage0_end + 1, stage0_end + 8, stage0_end + 100, V - 1}) {
            const fs::path p = dir / "cutstage.bin";
            spit(p, std::vector<char>(d.begin(), d.begin() + (std::ptrdiff_t) cut));
            check(rejects(p, id), "v3 file truncated inside its stage section rejected");
        }
        // a truncation the size check accepts: rewrite the payload length and header hash so the declared payload
        // covers stage 0 only; the parser finishes stage 0 and stops reading the stage-count field, i.e. the
        // truncated-stage-section path, not the file-size guard.
        {
            const size_t cut = stage0_end + 16;   // declared payload = stage 0's payload exactly
            auto t = std::vector<char>(d.begin(), d.begin() + (std::ptrdiff_t) cut);
            const uint64_t payload = (uint64_t) cut - 64 - 16;   // kHeader + kTrailer, so the size check passes
            std::memcpy(t.data() + 32, &payload, 8);
            const uint64_t hh = session_hash64(t.data(), 56, 0);
            std::memcpy(t.data() + 56, &hh, 8);
            const fs::path p = dir / "cutstageparse.bin"; spit(p, t);
            SavedConversation back; size_t n = 0; std::string err;
            const bool ok = session_file_read(p.string(), id, back, n, err);
            check(!ok && !err.empty(), "v3 file truncated at its stage section is rejected");
            check(err.find("does not match the header") == std::string::npos,
                  "the truncated stage section reaches the parser, not the file-size guard");
            check(err.find("payload ends early") != std::string::npos,
                  "the truncated stage section reports 'payload ends early'");
        }
    }
    // a v1 file (no stage section) still reads, with stage_images empty and the version byte still 1
    {
        SavedConversation back; size_t n = 0; std::string err;
        check(session_file_read(good.string(), id, back, n, err) && back.stage_images.empty() && same(back, original),
              "a v1 file reads with no stage images");
        check(file_version(slurp(good)) == 1, "the single-GPU file is still version 1");
    }
    // reading a file with 2 later stages when the runtime allows only 1 is refused before allocation
    {
        SavedConversation three = two_stage();
        three.stage_images.push_back(three.stage_images[0]);   // a second later stage -> n_stages = 2
        const fs::path p = dir / "threestage.bin";
        check(session_file_write(p.string(), three, id, written, error), "three-stage image written");
        check(file_version(slurp(p)) == 3, "a multi-stage image is version 3");
        SessionReadLimits l; l.max_stages = 1;
        check(rejects(p, id, "count", l), "stage count over the runtime limit refused");
    }
    // a stage block whose layer range differs from the runtime's is refused before its state is read
    {
        SessionReadLimits l; l.max_stages = 2;
        SessionReadLimits::SessionStageLimits sl;
        sl.layer_range = std::make_pair(int64_t(0), int64_t(24));   // the file's later stage is [48,96)
        l.stage_limits.push_back(sl);
        check(rejects(dir / "twostage.bin", id, "layer", l), "a foreign stage layer range refused");
    }
    // a split image must be given K/V for every stage: a wrong-sized kv_stages list is refused (no silent truncation).
    // The image's own K/V is cleared so the refusal can only come from the stage-count consistency check.
    {
        SavedConversation meta = two_stage();   // stage 0 + 1 later stage -> needs 2 K/V stage lists
        meta.kv.clear();
        meta.stage_images[0].kv.clear();
        const std::vector<std::vector<SessionKvSource>> bad(1);   // only stage 0 given, the later stage's K/V would be dropped
        const fs::path p = dir / "badstages.bin";
        std::string err;
        check(!session_file_write(p.string(), meta, bad, id, written, err), "split image with the wrong K/V stage count refused");
        check(err.find("stage(s) but the image has") != std::string::npos, "the refusal names both stage counts");
        check(!fs::exists(p) && no_temp(dir), "refused split write leaves no file");
    }
    // fully-specified per-stage limits bound a v3 file, the read succeeds, and a tightened stage bound is refused
    {
        SavedConversation two = two_stage();
        const fs::path p = dir / "bounded.bin";
        check(session_file_write(p.string(), two, id, written, error), "bounded split written");
        const auto d = slurp(p);
        SessionReadLimits l;
        l.max_tokens = 1000; l.max_checkpoints = 2; l.max_kv_layers = 3;
        l.geometry = two.geometry;
        l.layer_range = std::make_pair(two.layer_lo, two.layer_hi);
        l.max_state_bytes = {two.live.gdn.size(), two.live.ple.size(), two.live.tails.size(), two.live.dead.size(), two.live.block_pos.size()};
        for (const auto& k : two.kv)
            l.max_kv_bytes.push_back({k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()});
        l.max_stages = 1;
        const SavedConversation& s0 = two.stage_images[0];
        SessionReadLimits::SessionStageLimits sl;
        sl.layer_range = std::make_pair(s0.layer_lo, s0.layer_hi);
        sl.max_state_bytes = {s0.live.gdn.size(), s0.live.ple.size(), s0.live.tails.size(), s0.live.dead.size(), s0.live.block_pos.size()};
        for (const auto& k : s0.kv)
            sl.max_kv_bytes.push_back({k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()});
        l.stage_limits.push_back(sl);
        check(session_read_max_file_bytes(l) >= d.size() && session_read_max_file_bytes(l) < UINT64_MAX,
              "limits: the per-stage limits bound the v3 file size");
        SavedConversation back; size_t n = 0; std::string err;
        check(session_file_read(p.string(), id, back, n, err, l) && same_full(two, back),
              "limits: a v3 file within the full per-stage limits reads");
        auto l2 = l; l2.stage_limits[0].max_state_bytes[0] = s0.live.gdn.size() - 1;
        check(rejects(p, id, "limit", l2), "limits: a later stage's GDN state over its bound refused");
        l2 = l; l2.stage_limits[0].max_kv_bytes[0][0] = s0.kv[0].k.size() - 1;
        check(rejects(p, id, "limit", l2), "limits: a later stage's K buffer over its bound refused");
    }

    // ---- Append segments, SessionKvSource, streamed on_kv_layer, and KVarN ----
    {
        auto make_paged = [](size_t tokens, int n_layers, int64_t page_size, int64_t heads, int64_t head_dim,
                             uint8_t state_seed) {
            SavedConversation s;
            for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(200 + i);
            s.layer_lo = 0; s.layer_hi = n_layers;
            s.cvec = true;
            s.live = checkpoint(tokens, state_seed);
            s.live.imgs = {{5, 0xaaaa111122223333ull}};
            if (tokens > 500) s.live.imgs.push_back({500, 0xbbbb444455556666ull});
            s.checkpoints.push_back(checkpoint(tokens > 100 ? tokens - 50 : tokens / 2, uint8_t(state_seed + 50)));
            const int64_t cells = ((int64_t(tokens) + page_size - 1) / page_size) * page_size;
            const int64_t pages = cells / page_size;
            const int64_t idx_block = 4, idx_dim = 128;
            const int64_t pooled_rows = tokens > 0 ? int64_t(tokens) / idx_block + 1 : 0;

            auto fill_paged = [&](ConversationBuffer& buf, int64_t row_bytes, uint8_t tag) {
                const size_t total = (size_t) (pages * heads * page_size * row_bytes);
                buf.resize(total);
                buf.visit(0, total, [&](uint8_t* p, size_t n, size_t at) {
                    for (size_t i = 0; i < n; ++i) {
                        const size_t pos = at + i;
                        const size_t byte_in_cell = pos % (size_t) row_bytes;
                        const size_t cell_idx_flat = pos / (size_t) row_bytes;
                        const size_t cell_in_page = cell_idx_flat % (size_t) page_size;
                        const size_t hp = cell_idx_flat / (size_t) page_size;
                        const size_t h = hp % (size_t) heads;
                        const size_t pg = hp / (size_t) heads;
                        const size_t tok = pg * (size_t) page_size + cell_in_page;
                        if (tok < tokens) {
                            p[i] = uint8_t((tok * 37u + h * 17u + byte_in_cell * 7u + tag) & 0xffu);
                        } else {
                            p[i] = uint8_t(0xEEu ^ tag);
                        }
                    }
                    return true;
                });
            };

            for (int L = 0; L < n_layers; ++L) {
                ConversationKv kv;
                const int kind = (L == n_layers - 1 && n_layers >= 4) ? 0 : (L % 3) + 1;
                kv.format = kind;
                kv.cells = cells; kv.heads = heads; kv.head_dim = head_dim;
                kv.page_size = page_size;
                kv.pooled_rows = kind == 0 ? 0 : pooled_rows;
                kv.idx_dim = idx_dim;   // real engine always sets idx_dim = g.idx_key_dim > 0 even for draft layers
                const uint8_t ltag = uint8_t(L * 19 + 3);
                if (kind == 1) {
                    fill_paged(kv.k, head_dim, ltag);
                    fill_paged(kv.v, head_dim, uint8_t(ltag + 1));
                    fill_paged(kv.k_scale, (head_dim / 64) * 2, uint8_t(ltag + 2));
                    fill_paged(kv.v_scale, (head_dim / 64) * 2, uint8_t(ltag + 3));
                } else if (kind == 2) {
                    const int64_t q4 = (head_dim / 32) * 18;
                    fill_paged(kv.k, q4, ltag);
                    fill_paged(kv.v, q4, uint8_t(ltag + 1));
                } else if (kind == 3) {
                    const int64_t q4 = (head_dim / 32) * 18;
                    fill_paged(kv.k, head_dim, ltag);
                    fill_paged(kv.v, q4, uint8_t(ltag + 1));
                    fill_paged(kv.k_scale, (head_dim / 64) * 2, uint8_t(ltag + 2));
                } else {
                    fill_paged(kv.k, head_dim * 2, ltag);
                    fill_paged(kv.v, head_dim * 2, uint8_t(ltag + 1));
                }
                if (kv.pooled_rows > 0) {
                    const size_t row_b = (size_t) idx_dim * 4;
                    const size_t total = (size_t) kv.pooled_rows * row_b;
                    kv.pooled.resize(total);
                    kv.pooled.visit(0, total, [&](uint8_t* p, size_t n, size_t at) {
                        for (size_t i = 0; i < n; ++i) {
                            const size_t pos = at + i;
                            const size_t row = pos / row_b;
                            const size_t col = pos % row_b;
                            const size_t salt = (row + 1 == (size_t) kv.pooled_rows) ? tokens : row * 53u;
                            p[i] = uint8_t((salt + col * 13u + ltag) & 0xffu);
                        }
                        return true;
                    });
                }
                s.kv.push_back(std::move(kv));
            }
            return s;
        };

        // Helper: wrap a SavedConversation's K/V as SessionKvSources and track every (layer, part, offset, len) read
        struct ReadSpan { size_t layer, part, offset, len; };
        auto make_sources_of = [](const SavedConversation& conv, std::vector<ReadSpan>& log) {
            std::vector<SessionKvSource> srcs(conv.kv.size());
            for (size_t L = 0; L < conv.kv.size(); ++L) {
                const auto& k = conv.kv[L];
                auto& s = srcs[L];
                s.format = k.format; s.cells = k.cells; s.heads = k.heads; s.head_dim = k.head_dim;
                s.page_size = k.page_size; s.pooled_rows = k.pooled_rows; s.idx_dim = k.idx_dim;
                s.sizes = {k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()};
                s.read = [&conv, &log, L](size_t part, size_t off, void* dst, size_t n) {
                    log.push_back({L, part, off, n});
                    const auto& kv = conv.kv[L];
                    const ConversationBuffer* parts[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
                    if (part >= 5 || off > parts[part]->size() || n > parts[part]->size() - off) return false;
                    uint8_t* out = static_cast<uint8_t*>(dst);
                    size_t copied = 0;
                    parts[part]->visit(off, n, [&](const uint8_t* p, size_t c, size_t) {
                        std::memcpy(out + copied, p, c);
                        copied += c;
                        return true;
                    });
                    return copied == n;
                };
                s.error = [] { return std::string("source read error"); };
            }
            return srcs;
        };

        // 1. Base + 3 appends (mid-page, same-page, exact-page-boundary, cross-page) byte-identical to full write
        const SavedConversation c0 = make_paged(1000, 4, 64, 2, 256, 1);
        const SavedConversation c1 = make_paged(1015, 4, 64, 2, 256, 2);
        const SavedConversation c2 = make_paged(1024, 4, 64, 2, 256, 3);
        const SavedConversation c3 = make_paged(1100, 4, 64, 2, 256, 4);

        const fs::path base_p = dir / "chain-base.session";
        const fs::path seg1_p = dir / "chain-base.seg1";
        const fs::path seg2_p = dir / "chain-base.seg2";
        const fs::path seg3_p = dir / "chain-base.seg3";
        const fs::path full_p = dir / "chain-full.session";
        SessionStatus st0, st1, st2, st3;
        size_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, bf = 0;
        check(session_file_write(base_p.string(), c0, id, b0, error, {}, &st0) && st0.payload_hash != 0, "chain: write base");
        std::vector<SessionKvPatchPlan> p1, p2, p3;
        check(session_segment_plan(c0.live.ids.size(), session_kv_meta_of(c0), c1, p1), "chain: plan seg1");
        check(session_segment_write(seg1_p.string(), c1, p1, id, st0.payload_hash, 1, c0.live.ids.size(), b1, error, {}, &st1), "chain: write seg1");
        check(b1 == session_segment_size(c1, p1), "chain: seg1 size matches exact sizing");
        check(session_segment_plan(c1.live.ids.size(), session_kv_meta_of(c1), c2, p2), "chain: plan seg2");
        check(session_segment_write(seg2_p.string(), c2, p2, id, st1.payload_hash, 2, c1.live.ids.size(), b2, error, {}, &st2), "chain: write seg2");
        check(session_segment_plan(c2.live.ids.size(), session_kv_meta_of(c2), c3, p3), "chain: plan seg3");
        // Verify draft layer (L=3, pooled_rows==0 && sizes[4]==0, idx_dim>0) at exact page boundary 1024 rewrites last page [960..1024)
        check(p3[3].patch_offsets[0] == (size_t) (960 * 2 * 256 * 2) &&
              p3[0].patch_offsets[0] == (size_t) (1024 * 2 * 256),
              "chain: draft layer (idx_dim > 0) refreshes final page at exact boundary while main layer keeps all 1024 cells");
        check(session_segment_write(seg3_p.string(), c3, p3, id, st2.payload_hash, 3, c2.live.ids.size(), b3, error, {}, &st3), "chain: write seg3");
        check(session_file_write(full_p.string(), c3, id, bf, error), "chain: write full final");

        SavedConversation from_chain, from_full;
        size_t rf = 0;
        SessionChainReadResult cres;
        check(session_file_read(full_p.string(), id, from_full, rf, error), "chain: read full");
        check(session_chain_read(base_p.string(), {seg1_p.string(), seg2_p.string(), seg3_p.string()},
                                 id, from_chain, error, {}, {}, &cres), "chain: read base+3 segments");
        check(cres.used_segments == 3 && cres.tail_hash == st3.payload_hash && cres.bytes == b0 + b1 + b2 + b3 &&
              cres.kv.size() == c3.kv.size(), "chain: read result accounts for base, 3 segments, and kv metadata");
        check(same(from_chain, from_full) && same(from_chain, c3),
              "chain: base+3 appends byte-identical to full write across INT8, Q4_0, K8V4, FP16, and pooled");
        const fs::path reser_p = dir / "chain-reser.session";
        size_t br = 0;
        check(session_file_write(reser_p.string(), from_chain, id, br, error) && slurp(reser_p) == slurp(full_p),
              "chain: re-serialized chain output is byte-for-byte identical to full file");

        // 2. SessionKvSource segment write: reads ONLY [patch_offset, new_size) from source, byte-identical to SavedConversation
        {
            const SavedConversation big0 = make_paged(10000, 4, 64, 2, 256, 10);
            const SavedConversation big1 = make_paged(10100, 4, 64, 2, 256, 11);   // +1% tokens
            std::vector<ReadSpan> reads;
            const auto srcs = make_sources_of(big1, reads);
            SavedConversation big1_meta = big1;
            big1_meta.kv.clear();
            std::vector<SessionKvPatchPlan> bp_mem, bp_src;
            check(session_segment_plan(big0.live.ids.size(), session_kv_meta_of(big0), big1, bp_mem) &&
                  session_segment_plan(big0.live.ids.size(), session_kv_meta_of(big0), big1.live.ids.size(), srcs, bp_src),
                  "src-seg: plans succeed");
            bool same_plans = bp_mem.size() == bp_src.size();
            for (size_t L = 0; same_plans && L < bp_mem.size(); ++L)
                same_plans = bp_mem[L].patch_offsets == bp_src[L].patch_offsets;
            check(same_plans && session_segment_size(big1, bp_mem) == session_segment_size(big1_meta, srcs, bp_src),
                  "src-seg: SessionKvSource plan and sizing match SavedConversation");

            const fs::path p_full = dir / "big-full.session", p_seg_mem = dir / "big-mem.seg1", p_seg_src = dir / "big-src.seg1";
            const fs::path p_base = dir / "big-base.session";
            size_t full_sz = 0, seg_mem_sz = 0, seg_src_sz = 0, base_sz = 0;
            SessionStatus base_st, src_st;
            check(session_file_write(p_base.string(), big0, id, base_sz, error, {}, &base_st) &&
                  session_file_write(p_full.string(), big1, id, full_sz, error) &&
                  session_segment_write(p_seg_mem.string(), big1, bp_mem, id, base_st.payload_hash, 1, big0.live.ids.size(), seg_mem_sz, error),
                  "src-seg: write base, full, and mem segment");
            reads.clear();
            check(session_segment_write(p_seg_src.string(), big1_meta, srcs, bp_src, id, base_st.payload_hash, 1,
                                        big0.live.ids.size(), seg_src_sz, error, {}, &src_st),
                  "src-seg: write source segment");
            check(seg_src_sz == seg_mem_sz && slurp(p_seg_src) == slurp(p_seg_mem),
                  "src-seg: source segment is byte-identical to memory segment");
            check(seg_src_sz * 20 < full_sz, "src-seg: 1% growth append writes < 5% of full file bytes");
            // Verify source.read NEVER touched bytes below patch_offsets[part] and read ONLY the delta!
            bool only_delta_read = !reads.empty();
            size_t total_src_read = 0, expected_delta_read = 0, total_full_kv = 0;
            for (const auto& sp : reads) {
                if (sp.offset < bp_src[sp.layer].patch_offsets[sp.part]) only_delta_read = false;
                total_src_read += sp.len;
            }
            for (size_t L = 0; L < srcs.size(); ++L)
                for (size_t p = 0; p < 5; ++p) {
                    total_full_kv += srcs[L].sizes[p];
                    expected_delta_read += srcs[L].sizes[p] - bp_src[L].patch_offsets[p];
                }
            check(only_delta_read && total_src_read == expected_delta_read && total_src_read * 20 < total_full_kv,
                  "src-seg: source.read never reads below patch_offset and transfers < 5% of K/V");
            SavedConversation back;
            check(session_chain_read(p_base.string(), {p_seg_src.string()}, id, back, error) && same(back, big1),
                  "src-seg: chain read-back is byte-identical to big1");
        }

        // 3. Streamed session_chain_read with limits.on_kv_layer: base + 3 segments, ~1-layer peak RAM, refusal, rollback, base damage
        {
            constexpr int kLayers = 16;
            const SavedConversation l0 = make_paged(1000, kLayers, 64, 4, 256, 21);
            const SavedConversation l1 = make_paged(1020, kLayers, 64, 4, 256, 22);
            const SavedConversation l2 = make_paged(1050, kLayers, 64, 4, 256, 23);
            const SavedConversation l3 = make_paged(1100, kLayers, 64, 4, 256, 24);
            const fs::path lb = dir / "layers.session";
            const fs::path ls1 = dir / "layers.seg1", ls2 = dir / "layers.seg2", ls3 = dir / "layers.seg3";
            SessionStatus lst0, lst1, lst2, lst3;
            size_t lb0 = 0, lb1 = 0, lb2 = 0, lb3 = 0;
            check(session_file_write(lb.string(), l0, id, lb0, error, {}, &lst0), "layers: write base");
            std::vector<SessionKvPatchPlan> lp1, lp2, lp3;
            check(session_segment_plan(l0.live.ids.size(), session_kv_meta_of(l0), l1, lp1) &&
                  session_segment_write(ls1.string(), l1, lp1, id, lst0.payload_hash, 1, l0.live.ids.size(), lb1, error, {}, &lst1), "layers: write seg1");
            check(session_segment_plan(l1.live.ids.size(), session_kv_meta_of(l1), l2, lp2) &&
                  session_segment_write(ls2.string(), l2, lp2, id, lst1.payload_hash, 2, l1.live.ids.size(), lb2, error, {}, &lst2), "layers: write seg2");
            check(session_segment_plan(l2.live.ids.size(), session_kv_meta_of(l2), l3, lp3) &&
                  session_segment_write(ls3.string(), l3, lp3, id, lst2.payload_hash, 3, l2.live.ids.size(), lb3, error, {}, &lst3), "layers: write seg3");

            size_t total_kv_bytes = 0, max_one_layer_bytes = 0;
            for (const auto& kv : l3.kv) {
                const size_t kb = kv.k.size() + kv.v.size() + kv.k_scale.size() + kv.v_scale.size() + kv.pooled.size();
                total_kv_bytes += kb;
                max_one_layer_bytes = std::max(max_one_layer_bytes, kb);
            }
            check(total_kv_bytes > (24u << 20) && max_one_layer_bytes < (6u << 20), "layers: total >> one layer");

            struct TestPoolOs final : SegmentPoolOs {
                void* reserve(size_t bytes) override { return std::malloc(bytes); }
                void unreserve(void* base, size_t) override { std::free(base); }
                bool commit(void*, size_t) override { return true; }
                bool populate(void*, size_t) override { return true; }
                void release(void*, size_t) override {}
            } test_os;
            SegmentPool pool(test_os, size_t(8) << 20);
            check(pool.active() && segment_pool_install(&pool), "stream-chain: install 8 MiB segment pool");

            size_t seen_count = 0, peak_live = 0;
            bool exact_stream = true;
            SessionReadLimits slim;
            slim.admit = [](uint64_t, std::string& w) { w = "whole-file admit should be skipped"; return false; };
            slim.on_kv_layer = [&](const SavedConversation& head, size_t L, ConversationKv& kv, std::string&) {
                peak_live = std::max(peak_live, pool.live_requested());
                const auto& want = l3.kv[L];
                exact_stream = exact_stream && L == seen_count && head.kv.size() == kLayers &&
                               same_checkpoint(head.live, l3.live) &&
                               kv.format == want.format && kv.cells == want.cells &&
                               kv.pooled_rows == want.pooled_rows &&
                               kv.k == want.k && kv.v == want.v &&
                               kv.k_scale == want.k_scale && kv.v_scale == want.v_scale && kv.pooled == want.pooled;
                ++seen_count;
                return true;
            };
            SavedConversation streamed_head;
            SessionChainReadResult sres;
            const bool sok = session_chain_read(lb.string(), {ls1.string(), ls2.string(), ls3.string()}, id,
                                                streamed_head, error, slim, {}, &sres);
            segment_pool_uninstall_for_test();
            check(sok && exact_stream && seen_count == kLayers && sres.used_segments == 3 && sres.kv.size() == kLayers,
                  "stream-chain: on_kv_layer receives all 16 assembled layers in order, skipping whole-file admit");
            check(streamed_head.kv.size() == kLayers && streamed_head.kv[0].bytes() == 0 && streamed_head.kv[15].bytes() == 0 &&
                  same_checkpoint(streamed_head.live, l3.live),
                  "stream-chain: returned image keeps head metadata and empty K/V layers");
            check(pool.hits() > 0 && pool.misses() == 0 && peak_live <= max_one_layer_bytes + (64u << 10) &&
                  peak_live < total_kv_bytes / 6,
                  "stream-chain: peak live K/V RAM stayed at about one layer through an 8 MiB pool");

            // Refusal in on_kv_layer stops immediately with SessionError::invalid and caller reason
            {
                std::vector<size_t> seen;
                SessionReadLimits rlim;
                rlim.on_kv_layer = [&](const SavedConversation&, size_t L, ConversationKv&, std::string& w) {
                    seen.push_back(L);
                    if (L == 2) { w = "gpu oom"; return false; }
                    return true;
                };
                SavedConversation untouched;
                SessionStatus rst;
                check(!session_chain_read(lb.string(), {ls1.string(), ls2.string(), ls3.string()}, id,
                                          untouched, error, rlim, {}, nullptr, &rst) &&
                      rst.error == SessionError::invalid && seen == std::vector<size_t>({0, 1, 2}) &&
                      error.find("gpu oom") != std::string::npos && untouched.live.ids.empty(),
                      "stream-chain: refused layer stops immediately with caller reason and leaves image untouched");
            }

            // Torn tail segment rolls back BEFORE on_kv_layer is ever invoked, delivering l2 cleanly once
            {
                const fs::path torn3 = dir / "layers-torn.seg3";
                const auto s3b = slurp(ls3);
                spit(torn3, std::vector<char>(s3b.begin(), s3b.begin() + (std::ptrdiff_t) (s3b.size() / 2)));
                size_t rb_seen = 0;
                bool rb_match = true;
                SessionReadLimits rblim;
                rblim.on_kv_layer = [&](const SavedConversation& head, size_t L, ConversationKv& kv, std::string&) {
                    const auto& want = l2.kv[L];
                    rb_match = rb_match && L == rb_seen && head.live.ids == l2.live.ids &&
                               kv.k == want.k && kv.v == want.v && kv.k_scale == want.k_scale &&
                               kv.v_scale == want.v_scale && kv.pooled == want.pooled;
                    ++rb_seen;
                    return true;
                };
                SavedConversation rb_head;
                SessionChainReadResult rbres;
                check(session_chain_read(lb.string(), {ls1.string(), ls2.string(), torn3.string()}, id,
                                         rb_head, error, rblim, SessionChainReadOptions{true}, &rbres) &&
                      rbres.used_segments == 2 && rb_seen == kLayers && rb_match && rb_head.live.ids == l2.live.ids,
                      "stream-chain: torn seg3 rolls back before on_kv_layer and streams l2 in one clean pass");
            }

            // Damaged base K/V payload: fails at Step 8 payload checksum after delivering layers
            {
                const fs::path dmg_base = dir / "layers-dmg.session";
                auto bb = slurp(lb);
                bb[bb.size() - 64] ^= 0x5a;   // flip inside last K/V layer of base (header & trailer hash untouched)
                spit(dmg_base, bb);
                size_t dmg_seen = 0;
                SessionReadLimits dlim;
                dlim.on_kv_layer = [&](const SavedConversation&, size_t, ConversationKv&, std::string&) {
                    ++dmg_seen;
                    return true;
                };
                SavedConversation dmg_head;
                check(!session_chain_read(dmg_base.string(), {ls1.string()}, id, dmg_head, error, dlim) &&
                      dmg_seen == kLayers && error.find("checksum") != std::string::npos,
                      "stream-chain: damaged base fails payload checksum after layers handed over");
            }
        }

        // 4. KVarN formats (kvarn5 = 4, kvarn65 = 388, kvarn56 = 6148): sealed 128-token groups, partial last group
        //    rewritten, kvarn_part3 (grp_meta + k_stage + v_stage + kvarn_meta[4]), SavedConversation & SessionKvSource
        {
            auto make_kvarn = [](size_t tokens, int fmt, int64_t page_size, int64_t heads, int64_t head_dim,
                                 uint8_t state_seed, bool include_draft) {
                SavedConversation s;
                for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(400 + i);
                s.layer_lo = 0; s.layer_hi = include_draft ? 3 : 2;
                s.cvec = false;
                s.live = checkpoint(tokens, state_seed);
                s.live.imgs = {{5, 0xaaaa111122223333ull}};
                s.checkpoints.push_back(checkpoint(tokens > 128 ? tokens - 64 : tokens / 2, uint8_t(state_seed + 30)));
                const int k_code = (fmt >> 6) & 0xf, v_code = (fmt >> 10) & 0xf;
                const int k_bits = k_code == 0 ? 5 : k_code;
                const int v_bits = v_code == 0 ? 5 : v_code;
                const int64_t slices = head_dim / 128;
                const int64_t k_row = heads * slices * ((128 * k_bits) / 8);
                const int64_t v_row = heads * slices * ((128 * v_bits) / 8);
                const int64_t tm_row = heads * slices * 8;
                const int64_t cells = ((int64_t(tokens) + page_size - 1) / page_size) * page_size;
                const int64_t whole_groups = int64_t(tokens) / 128;
                const int64_t n_groups = (int64_t(tokens) + 127) / 128;
                const int64_t idx_dim = 64, idx_block = 4;
                const int64_t pooled_rows = tokens > 0 ? int64_t(tokens) / idx_block + 1 : 0;

                const int n_layers = include_draft ? 3 : 2;
                for (int L = 0; L < n_layers; ++L) {
                    const bool is_draft = include_draft && L == n_layers - 1;
                    ConversationKv kv;
                    kv.format = fmt;
                    kv.cells = cells; kv.heads = heads; kv.head_dim = head_dim;
                    kv.page_size = page_size;
                    kv.pooled_rows = is_draft ? 0 : pooled_rows;
                    kv.idx_dim = idx_dim;   // real engine sets idx_dim > 0 even for KVarN draft layers
                    const uint8_t ltag = uint8_t(L * 23 + (fmt & 0xff));

                    // For groups < whole_groups (sealed): deterministic per-cell bytes (EXCEPT draft's final cell if exact-128!)
                    // For group >= whole_groups (unsealed partial group): salt depends on `tokens` so we PROVE partial group is rewritten!
                    auto fill_kvarn_part = [&](ConversationBuffer& buf, int64_t row_bytes, uint8_t ptag) {
                        const size_t total = (size_t) (cells * row_bytes);
                        buf.resize(total);
                        buf.visit(0, total, [&](uint8_t* p, size_t n, size_t at) {
                            for (size_t i = 0; i < n; ++i) {
                                const size_t pos = at + i;
                                const size_t cell = pos / (size_t) row_bytes;
                                const size_t b = pos % (size_t) row_bytes;
                                const size_t g = cell / 128;
                                const bool sealed = (int64_t) g < whole_groups &&
                                                    !(is_draft && cell + 1 == tokens);
                                const size_t salt = sealed ? (cell * 31u + 7u) : (cell * 31u + tokens * 13u + 1u);
                                p[i] = uint8_t((salt + b * 5u + ltag + ptag) & 0xffu);
                            }
                            return true;
                        });
                    };
                    fill_kvarn_part(kv.k, k_row, 1);
                    fill_kvarn_part(kv.v, v_row, 2);
                    fill_kvarn_part(kv.k_scale, tm_row, 3);

                    // Part 3 (v_scale = kvarn_part3): [kvarn_grp_meta (n_groups * grp_bytes), k_stage, v_stage, kvarn_meta[4]]
                    const size_t grp_bytes = (size_t) (heads * slices * 3 * 128 * 2);
                    const size_t stage_bytes = (size_t) (4 * 128 * heads * head_dim * 2);
                    const size_t p3_total = (size_t) n_groups * grp_bytes + 2 * stage_bytes + 16;
                    kv.v_scale.resize(p3_total);
                    kv.v_scale.visit(0, p3_total, [&](uint8_t* p, size_t n, size_t at) {
                        for (size_t i = 0; i < n; ++i) {
                            const size_t pos = at + i;
                            const size_t gm_end = (size_t) n_groups * grp_bytes;
                            if (pos < gm_end) {
                                const size_t g = pos / grp_bytes;
                                const size_t off = pos % grp_bytes;
                                const bool sealed_g = (int64_t) g < whole_groups &&
                                                      !(is_draft && (int64_t) (g + 1) * 128 == (int64_t) tokens);
                                const size_t salt = sealed_g ? (g * 71u + 3u) : (g * 71u + tokens * 19u);
                                p[i] = uint8_t((salt + off * 3u + ltag) & 0xffu);
                            } else {
                                // k_stage + v_stage + kvarn_meta[4]: changes with every token count
                                p[i] = uint8_t((tokens * 29u + (pos - gm_end) * 7u + ltag) & 0xffu);
                            }
                        }
                        return true;
                    });
                    if (kv.pooled_rows > 0) {
                        const size_t row_b = (size_t) idx_dim * 4;
                        const size_t total = (size_t) kv.pooled_rows * row_b;
                        kv.pooled.resize(total);
                        kv.pooled.visit(0, total, [&](uint8_t* p, size_t n, size_t at) {
                            for (size_t i = 0; i < n; ++i) {
                                const size_t pos = at + i;
                                const size_t row = pos / row_b;
                                const size_t col = pos % row_b;
                                const size_t salt = (row + 1 == (size_t) kv.pooled_rows) ? tokens : row * 47u;
                                p[i] = uint8_t((salt + col * 11u + ltag) & 0xffu);
                            }
                            return true;
                        });
                    }
                    s.kv.push_back(std::move(kv));
                }
                return s;
            };

            const int kvarn_fmts[3] = {4, 4 | (6 << 6), 4 | (6 << 10)};   // kvarn5, kvarn65, kvarn56
            for (int fi = 0; fi < 3; ++fi) {
                const int fmt = kvarn_fmts[fi];
                // Tokens: 100 (<128, group 0 unsealed) -> 256 (exact 2 groups, draft refreshes group 1!) -> 300 (mid group 2) -> 450 (crosses group 2 seal & grows kvarn_part3)
                const SavedConversation k0 = make_kvarn(100, fmt, 4, 2, 128, uint8_t(1 + fi * 10), true);
                const SavedConversation k1 = make_kvarn(256, fmt, 4, 2, 128, uint8_t(2 + fi * 10), true);
                const SavedConversation k2 = make_kvarn(300, fmt, 4, 2, 128, uint8_t(3 + fi * 10), true);
                const SavedConversation k3 = make_kvarn(450, fmt, 4, 2, 128, uint8_t(4 + fi * 10), true);

                std::vector<SessionKvPatchPlan> kp1, kp2, kp3;
                check(session_segment_plan(k0.live.ids.size(), session_kv_meta_of(k0), k1, kp1), "kvarn: plan 100->256");
                // At 100 tokens (< 128), whole_cells = 0 -> parts 0..3 all rewritten from offset 0
                check(kp1[0].patch_offsets[0] == 0 && kp1[0].patch_offsets[1] == 0 &&
                      kp1[0].patch_offsets[2] == 0 && kp1[0].patch_offsets[3] == 0,
                      "kvarn: <128 tokens rewrites parts 0..3 from offset 0");

                check(session_segment_plan(k1.live.ids.size(), session_kv_meta_of(k1), k2, kp2), "kvarn: plan 256->300");
                const size_t grp_bytes = (size_t) (2 * 1 * 3 * 128 * 2);
                // Main layer at 256 keeps 256 cells (2 sealed groups); draft layer at 256 keeps 128 cells (1 sealed group, refreshing cell 255!)
                check(kp2[0].patch_offsets[3] == 2 * grp_bytes && kp2[2].patch_offsets[3] == 1 * grp_bytes,
                      "kvarn: at exact 256 boundary main keeps 2 sealed groups and draft refreshes group 1");

                check(session_segment_plan(k2.live.ids.size(), session_kv_meta_of(k2), k3, kp3), "kvarn: plan 300->450");
                // At 300 tokens (mid group 2), BOTH main and draft keep 256 cells (2 sealed groups) and rewrite partial group 2 [256..384) + new group 3!
                check(kp3[0].patch_offsets[3] == 2 * grp_bytes && kp3[2].patch_offsets[3] == 2 * grp_bytes &&
                      kp3[0].patch_offsets[0] > 0 && kp3[0].patch_offsets[1] > 0 && kp3[0].patch_offsets[2] > 0,
                      "kvarn: mid-128-group keeps sealed groups 0..1 and rewrites partial group 2 + stage tail");

                const std::string pfx = "kvarn-" + std::to_string(fi);
                const fs::path kb = dir / (pfx + ".session");
                const fs::path ks1 = dir / (pfx + ".seg1"), ks2 = dir / (pfx + ".seg2"), ks3 = dir / (pfx + ".seg3");
                SessionStatus kst0, kst1, kst2, kst3;
                size_t kb0 = 0, kb1 = 0, kb2 = 0, kb3 = 0;
                check(session_file_write(kb.string(), k0, id, kb0, error, {}, &kst0) &&
                      session_segment_write(ks1.string(), k1, kp1, id, kst0.payload_hash, 1, k0.live.ids.size(), kb1, error, {}, &kst1) &&
                      session_segment_write(ks2.string(), k2, kp2, id, kst1.payload_hash, 2, k1.live.ids.size(), kb2, error, {}, &kst2),
                      "kvarn: write base + seg1 + seg2");
                // Write seg3 through SessionKvSource and verify it never reads sealed groups 0..1 or sealed grp_meta[0..1]!
                std::vector<ReadSpan> kreads;
                const auto k3_srcs = make_sources_of(k3, kreads);
                SavedConversation k3_meta = k3;
                k3_meta.kv.clear();
                check(session_segment_write(ks3.string(), k3_meta, k3_srcs, kp3, id, kst2.payload_hash, 3,
                                            k2.live.ids.size(), kb3, error, {}, &kst3),
                      "kvarn: write seg3 via SessionKvSource");
                bool kvarn_prefix_untouched = !kreads.empty();
                for (const auto& sp : kreads)
                    if (sp.offset < kp3[sp.layer].patch_offsets[sp.part]) kvarn_prefix_untouched = false;
                check(kvarn_prefix_untouched, "kvarn: SessionKvSource never reads sealed groups or sealed grp_meta");

                SavedConversation kback;
                check(session_chain_read(kb.string(), {ks1.string(), ks2.string(), ks3.string()}, id, kback, error) &&
                      same(kback, k3), "kvarn: base+3 segments read back byte-identical to full k3");
            }

            // S3 & N2: extreme page_size / token counts do not trigger std::lcm UB or unsigned wrap,
            // and next_tokens > b.cells is rejected cleanly
            {
                std::vector<SessionKvMeta> prev_m(1);
                prev_m[0].format = 4; prev_m[0].cells = INT64_MAX; prev_m[0].page_size = INT64_MAX;
                prev_m[0].heads = 2; prev_m[0].head_dim = 128; prev_m[0].idx_dim = 64;
                prev_m[0].sizes = {0, 0, 0, 1024, 0};
                std::vector<SessionKvSource> next_s(1);
                next_s[0].format = 4; next_s[0].cells = INT64_MAX; next_s[0].page_size = INT64_MAX;
                next_s[0].heads = 2; next_s[0].head_dim = 128; next_s[0].idx_dim = 64;
                next_s[0].sizes = {0, 0, 0, 1024, 0};
                std::vector<SessionKvPatchPlan> ep;
                check(session_segment_plan(uint64_t(INT64_MAX) - 1, prev_m, uint64_t(INT64_MAX), next_s, ep) &&
                      ep.size() == 1 && ep[0].patch_offsets[3] == 0,
                      "kvarn: extreme INT64_MAX page_size handled without std::lcm overflow");
                check(!session_segment_plan(uint64_t(INT64_MAX), prev_m, UINT64_MAX, next_s, ep),
                      "kvarn: next_tokens > b.cells is rejected cleanly");
            }
        }

        // 5. Torn/corrupt/mismatched segments, transient IO, progress, pooled edge cases, >16 MiB multi-block segment
        {
            const fs::path torn3 = dir / "torn.seg3";
            const auto seg3_bytes = slurp(seg3_p);
            spit(torn3, std::vector<char>(seg3_bytes.begin(), seg3_bytes.begin() + (std::ptrdiff_t) (seg3_bytes.size() / 2)));
            SavedConversation keep = c0;
            check(!session_chain_read(base_p.string(), {seg1_p.string(), seg2_p.string(), torn3.string()},
                                      id, keep, error, {}, SessionChainReadOptions{false}) && same(keep, c0),
                  "torn seg3 rejected in strict mode and leaves destination untouched");
            SavedConversation rolled;
            SessionChainReadResult rres;
            check(session_chain_read(base_p.string(), {seg1_p.string(), seg2_p.string(), torn3.string()},
                                     id, rolled, error, {}, SessionChainReadOptions{true}, &rres) &&
                  rres.used_segments == 2 && rres.tail_hash == st2.payload_hash && same(rolled, c2),
                  "torn seg3 rolls back cleanly to c2");

            auto bad3 = seg3_bytes;
            bad3[bad3.size() / 2] ^= 0x20;
            const fs::path flip3 = dir / "flip.seg3";
            spit(flip3, bad3);
            check(!session_chain_read(base_p.string(), {seg1_p.string(), seg2_p.string(), flip3.string()},
                                      id, keep, error, {}, SessionChainReadOptions{false}) &&
                  error.find("checksum") != std::string::npos, "flipped byte in seg3 fails checksum");
            check(session_chain_read(base_p.string(), {seg1_p.string(), seg2_p.string(), flip3.string()},
                                     id, rolled, error, {}, SessionChainReadOptions{true}, &rres) &&
                  rres.used_segments == 2 && same(rolled, c2), "flipped byte in seg3 rolls back to c2");

            // Missing segment sets not_found and rolls back to base
            SessionFileSummary msum;
            SessionStatus mst;
            const fs::path missing_seg = dir / "does-not-exist.seg1";
            check(!session_segment_inspect(missing_seg.string(), id, st0.payload_hash, 1, msum, error, {}, &mst) &&
                  mst.not_found, "missing segment sets SessionStatus::not_found");
            check(session_chain_read(base_p.string(), {missing_seg.string()}, id, rolled, error, {},
                                     SessionChainReadOptions{true}, &rres) &&
                  rres.used_segments == 0 && same(rolled, c0), "missing seg1 rolls back to base");

            // Transient IO error does NOT roll back
            bool lock_ready = false;
#ifdef _WIN32
            HANDLE hlock = CreateFileW(seg1_p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            lock_ready = hlock != INVALID_HANDLE_VALUE;
#else
            lock_ready = ::chmod(seg1_p.c_str(), 0) == 0 && ::geteuid() != 0;
#endif
            if (lock_ready) {
                SavedConversation io_out;
                SessionStatus iost;
                const bool iook = session_chain_read(base_p.string(), {seg1_p.string()}, id, io_out, error, {},
                                                     SessionChainReadOptions{true}, nullptr, &iost);
#ifdef _WIN32
                CloseHandle(hlock);
#else
                (void) ::chmod(seg1_p.c_str(), 0600);
#endif
                check(!iook && iost.error == SessionError::io && !iost.not_found,
                      "transient IO error on segment fails instead of rolling back");
            }

            // Aggregate progress fires monotonically across chained reads
            SessionReadLimits plim;
            std::vector<std::pair<uint64_t, uint64_t>> ticks;
            plim.progress = [&](uint64_t done, uint64_t total) { ticks.push_back({done, total}); };
            SavedConversation pback;
            SessionChainReadResult pres;
            check(session_chain_read(base_p.string(), {seg1_p.string(), seg2_p.string(), seg3_p.string()}, id,
                                     pback, error, plim, {}, &pres) && same(pback, c3),
                  "progress: chained read succeeds");
            bool mono = !ticks.empty() && ticks.back().first == ticks.back().second && ticks.back().second == pres.bytes;
            for (size_t i = 1; i < ticks.size(); ++i)
                if (ticks[i].first < ticks[i - 1].first || ticks[i].second != ticks[0].second) mono = false;
            check(mono, "progress: monotonic aggregate progress reaching exact chain byte total");

            // Segment write fault injection leaves no temp file
            SessionWriteOptions fopt;
            fopt.fault = [](const char* step) { return std::strcmp(step, "write") == 0 ? EIO : 0; };
            const fs::path fault_seg = dir / "fault.seg1";
            size_t bwp = 0;
            check(!session_segment_write(fault_seg.string(), c1, p1, id, st0.payload_hash, 1, c0.live.ids.size(), bwp, error, fopt) &&
                  !fs::exists(fault_seg) && no_temp(dir), "failed segment write leaves no file or temp");

            // Multi-block segment > 16 MiB kBlock
            SavedConversation big_base = make_paged(64, 1, 64, 2, 256, 30);
            SavedConversation big_ext = make_paged(64 + 17000, 1, 64, 2, 256, 31);
            std::vector<SessionKvPatchPlan> big_plan;
            check(session_segment_plan(big_base.live.ids.size(), session_kv_meta_of(big_base), big_ext, big_plan), "big-seg: plan");
            const fs::path big_b = dir / "bigseg.session", big_s = dir / "bigseg.seg1";
            SessionStatus bst0, bst1;
            size_t bb0 = 0, bb1 = 0;
            check(session_file_write(big_b.string(), big_base, id, bb0, error, {}, &bst0) &&
                  session_segment_write(big_s.string(), big_ext, big_plan, id, bst0.payload_hash, 1,
                                        big_base.live.ids.size(), bb1, error, {}, &bst1) && bb1 > (16u << 20),
                  "big-seg: segment > 16 MiB written across multiple FileSink blocks");
            SavedConversation big_back;
            check(session_chain_read(big_b.string(), {big_s.string()}, id, big_back, error) && same(big_back, big_ext),
                  "big-seg: multi-block segment reads back byte-identical");

            // S1: valid segment exceeding caller SessionReadLimits sets limit_exceeded and does NOT roll back
            {
                SavedConversation c1_2ckpt = c1;
                auto ck2 = c1_2ckpt.live;
                ck2.ids.pop_back();
                ck2.imgs.clear();
                c1_2ckpt.checkpoints.push_back(std::move(ck2));
                const fs::path ck_seg = dir / "two-ckpt.seg1";
                size_t ck_bw = 0;
                SessionStatus ck_wst;
                check(session_segment_write(ck_seg.string(), c1_2ckpt, p1, id, st0.payload_hash, 1,
                                            c0.live.ids.size(), ck_bw, error, {}, &ck_wst),
                      "limit-exceeded: write valid seg1 with 2 checkpoints");
                SessionReadLimits tight;
                tight.max_checkpoints = 1;
                SessionFileSummary lsum;
                SessionStatus list_st;
                check(!session_segment_inspect(ck_seg.string(), id, st0.payload_hash, 1, lsum, error, tight, &list_st) &&
                      list_st.error == SessionError::invalid && list_st.limit_exceeded,
                      "limit-exceeded: segment_inspect flags limit_exceeded");
                SavedConversation lout;
                SessionStatus lread_st;
                check(!session_chain_read(base_p.string(), {ck_seg.string()}, id, lout, error, tight,
                                          SessionChainReadOptions{true}, nullptr, &lread_st) &&
                      lread_st.error == SessionError::invalid && lread_st.limit_exceeded,
                      "limit-exceeded: allow_tail_rollback does NOT roll back valid segment exceeding max_checkpoints");
                tight.max_checkpoints = 4;
                check(session_chain_read(base_p.string(), {ck_seg.string()}, id, lout, error, tight) &&
                      same(lout, c1_2ckpt),
                      "limit-exceeded: chain still reads cleanly under higher max_checkpoints");
            }

            // S2 / N5: real Step 3 rollback_to_base() does NOT invoke limits.admit a second time when base need <= chain need
            {
                // Valid checksum, parent_hash == base.payload_hash, seq == 1, so Step 2 (segment_inspect_impl) and
                // Step 2b (limits.admit) succeed; Step 3 rejects base_tokens mismatch and calls rollback_to_base().
                const fs::path bad_bt_seg = dir / "bad-basetok.seg1";
                size_t bbw = 0;
                SessionStatus bbst;
                check(session_segment_write(bad_bt_seg.string(), c1, p1, id, st0.payload_hash, 1,
                                            c0.live.ids.size() + 1, bbw, error, {}, &bbst),
                      "rollback-to-base: write valid-checksum seg1 with mismatched base_tokens");
                SavedConversation strict_out;
                check(!session_chain_read(base_p.string(), {bad_bt_seg.string()}, id, strict_out, error, {},
                                          SessionChainReadOptions{false}) &&
                      error.find("does not extend base") != std::string::npos,
                      "rollback-to-base: strict mode fails in Step 3 (proving Step 2 inspect passed)");
                int admit_calls = 0;
                SessionReadLimits alim;
                alim.admit = [&](uint64_t, std::string&) { ++admit_calls; return true; };
                SavedConversation aout;
                SessionChainReadResult ares;
                check(session_chain_read(base_p.string(), {bad_bt_seg.string()}, id, aout, error, alim,
                                         SessionChainReadOptions{true}, &ares) &&
                      ares.used_segments == 0 && same(aout, c0) && admit_calls == 1,
                      "rollback-to-base: session_chain_read invokes limits.admit once across Step 3 rollback");
                int admit_calls_layers = 0;
                SessionReadLimits alim2;
                alim2.max_tokens = c1.live.ids.size();
                alim2.max_checkpoints = c1.checkpoints.size();
                alim2.max_state_bytes = {c1.live.gdn.size(), c1.live.ple.size(), c1.live.tails.size(),
                                         c1.live.dead.size(), c1.live.block_pos.size()};
                for (const auto& ck : c1.checkpoints) {
                    alim2.max_state_bytes[0] = std::max<uint64_t>(alim2.max_state_bytes[0], ck.gdn.size());
                    alim2.max_state_bytes[1] = std::max<uint64_t>(alim2.max_state_bytes[1], ck.ple.size());
                    alim2.max_state_bytes[2] = std::max<uint64_t>(alim2.max_state_bytes[2], ck.tails.size());
                    alim2.max_state_bytes[3] = std::max<uint64_t>(alim2.max_state_bytes[3], ck.dead.size());
                    alim2.max_state_bytes[4] = std::max<uint64_t>(alim2.max_state_bytes[4], ck.block_pos.size());
                }
                alim2.max_kv_layers = c1.kv.size();
                alim2.max_kv_bytes.resize(c1.kv.size());
                for (size_t L = 0; L < c1.kv.size(); ++L)
                    alim2.max_kv_bytes[L] = {c1.kv[L].k.size(), c1.kv[L].v.size(), c1.kv[L].k_scale.size(),
                                             c1.kv[L].v_scale.size(), c1.kv[L].pooled.size()};
                alim2.admit = [&](uint64_t, std::string&) { ++admit_calls_layers; return true; };
                SavedConversation lout;
                SessionChainReadResult lres;
                check(session_chain_read_layers(
                          base_p.string(), {bad_bt_seg.string()}, id,
                          [&](SavedConversation&& m, size_t n) { lout = std::move(m); lout.kv.resize(n); return true; },
                          [&](size_t L, ConversationKv&& kv) { lout.kv[L] = std::move(kv); return true; },
                          error, alim2, SessionChainReadOptions{true}, &lres) &&
                      lres.used_segments == 0 && same(lout, c0) && admit_calls_layers == 1,
                      "rollback-to-base: session_chain_read_layers invokes limits.admit once across Step 3 rollback");
            }

#ifdef STRATA_WITH_LOOP
            // B1 / N4: loop_key chain continuity, mismatch rejection/rollback, and used_segments == 0 propagation
            {
                const fs::path lb = dir / "loop.session";
                const fs::path ls1 = dir / "loop.seg1";
                const fs::path ls1_bad = dir / "loop-badkey.seg1";
                SavedConversation lc0 = c0;
                SavedConversation lc1 = c1;
                SavedConversation lc1_bad = c1;
                lc0.loop_key = 0x1111222233334444ull;
                lc1.loop_key = 0x1111222233334444ull;
                lc1_bad.loop_key = 0x5555666677778888ull;
                SessionStatus lst0, lst1, lst1b;
                size_t lbw0 = 0, lbw1 = 0, lbw1b = 0;
                check(session_file_write(lb.string(), lc0, id, lbw0, error, {}, &lst0) &&
                      session_segment_write(ls1.string(), lc1, p1, id, lst0.payload_hash, 1,
                                            lc0.live.ids.size(), lbw1, error, {}, &lst1) &&
                      session_segment_write(ls1_bad.string(), lc1_bad, p1, id, lst0.payload_hash, 1,
                                            lc0.live.ids.size(), lbw1b, error, {}, &lst1b),
                      "loop-key: write base + matching seg1 + mismatched seg1");
                SavedConversation lback;
                SessionChainReadResult lres;
                check(session_chain_read(lb.string(), {ls1.string()}, id, lback, error, {}, {}, &lres) &&
                      same(lback, lc1) && lres.used_segments == 1 && lres.loop_key == lc0.loop_key &&
                      lback.loop_key == lc0.loop_key,
                      "loop-key: matching base+seg1 round-trips and returns loop_key");
                SavedConversation l0_out;
                SessionChainReadResult lres0;
                check(session_chain_read_layers(
                          lb.string(), {}, id,
                          [&](SavedConversation&& m, size_t n) { l0_out = std::move(m); l0_out.kv.resize(n); return true; },
                          [&](size_t L, ConversationKv&& kv) { l0_out.kv[L] = std::move(kv); return true; },
                          error, {}, {}, &lres0) &&
                      lres0.used_segments == 0 && lres0.loop_key == lc0.loop_key && same(l0_out, lc0),
                      "loop-key: session_chain_read_layers with used_segments==0 returns base loop_key");
                SavedConversation lstrict;
                check(!session_chain_read(lb.string(), {ls1_bad.string()}, id, lstrict, error, {},
                                          SessionChainReadOptions{false}),
                      "loop-key: mismatched segment loop_key rejected in strict mode");
                SavedConversation lrb;
                SessionChainReadResult lrb_res;
                check(session_chain_read(lb.string(), {ls1_bad.string()}, id, lrb, error, {},
                                         SessionChainReadOptions{true}, &lrb_res) &&
                      lrb_res.used_segments == 0 && lrb_res.loop_key == lc0.loop_key && same(lrb, lc0),
                      "loop-key: mismatched segment loop_key rolls back cleanly to base");
            }
#endif

            // 6. Part 3: Checkpoint deduplication by reference across 6 appends, drops, mutated bytes,
            //    used-stamp updates, torn-tail rollback resolution, tampered refs, and v1 backwards compatibility.
            {
                // Realistic scaled shape: 2 MiB live state, 2 MiB per checkpoint, ~4 KiB/token K/V across 2 layers.
                constexpr size_t kCkptBytes = 2u << 20;
                auto make_ckpt = [&](size_t toks, uint8_t tag, uint64_t used_stamp, bool mutate_one = false) {
                    ConversationCheckpoint ck;
                    ck.ids.resize(toks);
                    for (size_t i = 0; i < toks; ++i) ck.ids[i] = int32_t(10000 + i);
                    ck.imgs = {{16, 0xABCD0000ull + tag}};
                    ck.gdn.resize(kCkptBytes);
                    for (size_t i = 0; i < ck.gdn.size(); ++i)
                        ck.gdn[i] = uint8_t((i * 131u + tag * 37u + toks) & 0xffu);
                    if (mutate_one) ck.gdn[ck.gdn.size() / 2] ^= 0x7Fu;
                    ck.ple.assign(4096, uint8_t(tag ^ 0x11u));
                    ck.tails.assign(1024, uint8_t(tag ^ 0x22u));
                    ck.dead.assign(256, uint8_t(tag ^ 0x33u));
                    ck.block_pos.assign(256, uint8_t(tag ^ 0x44u));
                    ck.used = used_stamp;
                    return ck;
                };
                auto make_state = [&](size_t toks, const std::vector<ConversationCheckpoint>& ckpts, uint8_t live_tag) {
                    SavedConversation s = make_paged(toks, 2, 64, 2, 128, live_tag);
                    s.live.ids.resize(toks);
                    for (size_t i = 0; i < toks; ++i) s.live.ids[i] = int32_t(10000 + i);
                    s.live.imgs = {{16, 0xABCD0000ull + 1}};
                    s.live.gdn.resize(kCkptBytes);
                    for (size_t i = 0; i < s.live.gdn.size(); ++i)
                        s.live.gdn[i] = uint8_t((i * 97u + live_tag * 53u) & 0xffu);
                    s.live.ple.assign(4096, uint8_t(live_tag));
                    s.checkpoints = ckpts;
                    return s;
                };

                // Build base (1 ckpt) + 6 appends, each adding 1 new checkpoint and keeping all previous ones
                // (also bumping an old checkpoint's `used` stamp on turn 3 to verify dedup still triggers).
                std::vector<SavedConversation> turns;
                std::vector<ConversationCheckpoint> chain_ckpts;
                chain_ckpts.push_back(make_ckpt(3840, 1, 10));
                turns.push_back(make_state(4096, chain_ckpts, 1));
                for (int t = 1; t <= 6; ++t) {
                    if (t == 3) chain_ckpts[0].used = 999;   // LRU stamp changed, payload identical -> still a 33-byte ref!
                    chain_ckpts.push_back(make_ckpt(4096 + size_t(t - 1) * 64, uint8_t(t + 1), uint64_t(10 + t)));
                    turns.push_back(make_state(4096 + size_t(t) * 64, chain_ckpts, uint8_t(t + 1)));
                }

                const fs::path p3_base = dir / "p3-dedup.session";
                SessionStatus p3_st0;
                size_t p3_base_b = 0;
                check(session_file_write(p3_base.string(), turns[0], id, p3_base_b, error, {}, &p3_st0),
                      "p3-file: write base with 1 checkpoint");
                SessionFileSummary base_sum;
                check(session_file_inspect(p3_base.string(), id, base_sum, error, true) &&
                      base_sum.checkpoint_meta.size() == 1 && base_sum.checkpoint_meta[0].source_seq == 0 &&
                      base_sum.checkpoint_meta[0].content_hash == session_checkpoint_hash(turns[0].checkpoints[0]),
                      "p3-file: base inspect computes exact checkpoint content_hash in O(1) RAM");

                std::vector<std::string> seg_paths;
                std::vector<size_t> seg_sizes;
                std::vector<uint64_t> seg_hashes;
                std::vector<ConversationCheckpoint> prev_stubs = turns[0].checkpoints;
                std::vector<SessionCheckpointMeta> prev_cmeta = base_sum.checkpoint_meta;
                std::vector<SessionKvMeta> prev_kv = base_sum.kv;
                uint64_t prev_h = p3_st0.payload_hash;
                uint64_t prev_tok = turns[0].live.ids.size();

                std::printf("ssdappend-part3 file_test (2 MiB live + 2 MiB/ckpt, 6 appends): base=%zu bytes\n", p3_base_b);
                for (int t = 1; t <= 6; ++t) {
                    std::vector<SessionKvPatchPlan> kp;
                    check(session_segment_plan(prev_tok, prev_kv, turns[t], kp), "p3-file: plan kv");
                    std::vector<SessionCheckpointMeta> cp;
                    session_checkpoint_plan(prev_stubs, prev_cmeta, (uint32_t) t, turns[t].checkpoints, cp);
                    size_t ref_count = 0, inline_count = 0;
                    for (const auto& m : cp) { if (m.is_ref) ++ref_count; else ++inline_count; }
                    check(ref_count == (size_t) t && inline_count == 1,
                          "p3-file: exactly previous checkpoints referenced and 1 new checkpoint inline");
                    const uint64_t pred_sz = session_segment_size(turns[t], kp, &cp);
                    const fs::path sp = dir / ("p3-dedup.seg" + std::to_string(t));
                    size_t sw = 0;
                    SessionStatus sst;
                    check(session_segment_write(sp.string(), turns[t], kp, id, prev_h, (uint32_t) t, prev_tok,
                                                sw, error, {}, &sst, &cp) && sw == pred_sz,
                          "p3-file: write deduplicated seg and match predicted size");
                    // Segment size must be ~ live (2 MiB) + 1 new checkpoint (2 MiB) + K/V delta (< 1 MiB) = < 5.5 MiB
                    // (without dedup, turn 6 with 7 checkpoints would be > 16 MiB!).
                    const uint64_t full_est = turns[t].bytes();
                    std::printf("  seg%d (%zu ckpts: %zu ref, %zu inline): %zu bytes (%.1f%% of full %llu bytes)\n",
                                t, turns[t].checkpoints.size(), ref_count, inline_count, sw,
                                100.0 * double(sw) / double(full_est), (unsigned long long) full_est);
                    check(sw > 2 * kCkptBytes && sw < 2 * kCkptBytes + (2u << 20),
                          "p3-file: segment size is live + 1 new checkpoint + K/V delta");
                    seg_paths.push_back(sp.string());
                    seg_sizes.push_back(sw);
                    seg_hashes.push_back(sst.payload_hash);
                    prev_stubs.clear();
                    for (const auto& c : turns[t].checkpoints) {
                        ConversationCheckpoint st; st.ids = c.ids; st.imgs = c.imgs; prev_stubs.push_back(std::move(st));
                    }
                    prev_cmeta = cp;
                    for (auto& m : prev_cmeta) m.is_ref = false;
                    prev_kv = session_kv_meta_of(turns[t]);
                    prev_h = sst.payload_hash;
                    prev_tok = turns[t].live.ids.size();
                }

                // Whole chain read + streamed on_kv_layer read + exact limits.admit preflight for base-ref checkpoints
                SavedConversation whole_back;
                SessionChainReadResult wres;
                uint64_t admitted_seen = 0;
                SessionReadLimits alim;
                alim.admit = [&](uint64_t need, std::string&) { admitted_seen = need; return true; };
                check(session_chain_read(p3_base.string(), seg_paths, id, whole_back, error, alim, {}, &wres) &&
                      wres.used_segments == 6 && wres.checkpoint_meta.size() == 7 && same(whole_back, turns[6]),
                      "p3-file: whole read of 6-append dedup chain is byte-identical (including updated used stamp)");
                // admit must include live (2 MiB) + all 7 resolved checkpoints (14 MiB) > 16 MiB!
                check(admitted_seen > 8 * kCkptBytes,
                      "p3-file: limits.admit counts resolved base + earlier-segment checkpoint bytes");

                SavedConversation stream_back;
                std::vector<ConversationKv> streamed_kv(turns[6].kv.size());
                size_t sl_count = 0;
                SessionReadLimits slim;
                slim.on_kv_layer = [&](const SavedConversation& h, size_t L, ConversationKv& kv, std::string&) {
                    if (L == 0) check(h.checkpoints.size() == 7 && h.checkpoints[0].used == 999,
                                      "p3-file: on_kv_layer sees all 7 resolved checkpoints on layer 0");
                    streamed_kv[L] = std::move(kv);
                    ++sl_count;
                    return true;
                };
                check(session_chain_read(p3_base.string(), seg_paths, id, stream_back, error, slim) &&
                      sl_count == turns[6].kv.size() && stream_back.kv.size() == turns[6].kv.size(),
                      "p3-file: streamed on_kv_layer read succeeds on 6-append dedup chain");
                stream_back.kv = std::move(streamed_kv);
                check(same(stream_back, turns[6]), "p3-file: streamed read is byte-identical to turns[6]");

                // Turn 7: DROP checkpoints 0 (from base) and 2 (from seg2), MUTATE bytes of checkpoint 1 under SAME token count!
                std::vector<ConversationCheckpoint> t7_ckpts;
                t7_ckpts.push_back(make_ckpt(4096, 2, 77, /*mutate_one=*/true));   // same token count & ids as seg1 ckpt, 1 byte flipped!
                t7_ckpts.push_back(chain_ckpts[4]);   // kept from seg4 -> ref
                t7_ckpts.push_back(chain_ckpts[6]);   // kept from seg6 -> ref
                SavedConversation turn7 = make_state(4096 + 7 * 64, t7_ckpts, 77);
                std::vector<SessionKvPatchPlan> kp7;
                check(session_segment_plan(prev_tok, prev_kv, turn7, kp7), "p3-file: plan turn7");
                std::vector<SessionCheckpointMeta> cp7;
                session_checkpoint_plan(prev_stubs, prev_cmeta, 7, turn7.checkpoints, cp7);
                check(!cp7[0].is_ref && cp7[1].is_ref && cp7[2].is_ref &&
                      cp7[1].source_seq == 4 && cp7[2].source_seq == 6,
                      "p3-file: mutated checkpoint under same token count written inline; dropped checkpoints omitted; others referenced");
                const fs::path sp7 = dir / "p3-dedup.seg7";
                size_t sw7 = 0;
                SessionStatus sst7;
                check(session_segment_write(sp7.string(), turn7, kp7, id, prev_h, 7, prev_tok, sw7, error, {}, &sst7, &cp7),
                      "p3-file: write seg7 (drop + mutate)");
                auto segs7 = seg_paths;
                segs7.push_back(sp7.string());
                SavedConversation back7;
                check(session_chain_read(p3_base.string(), segs7, id, back7, error) && same(back7, turn7),
                      "p3-file: drop + mutated-checkpoint chain reads back byte-identical");

                // Torn-tail rollback across references: truncate seg7 -> rolls back to turns[6] with all 7 refs intact!
                const fs::path torn7 = dir / "p3-dedup-torn.seg7";
                const auto s7_raw = slurp(sp7);
                spit(torn7, std::vector<char>(s7_raw.begin(), s7_raw.begin() + (std::ptrdiff_t) (s7_raw.size() / 2)));
                auto segs_torn = seg_paths;
                segs_torn.push_back(torn7.string());
                SavedConversation rb6;
                SessionChainReadResult rbres6;
                check(session_chain_read(p3_base.string(), segs_torn, id, rb6, error, {},
                                         SessionChainReadOptions{true}, &rbres6) &&
                      rbres6.used_segments == 6 && same(rb6, turns[6]),
                      "p3-file: torn seg7 rolls back to turns[6] resolving all base + seg1..seg5 refs");

                // Tampered base-checkpoint reference hash in seg7 -> rejected in strict mode, rolls back to turns[6]!
                std::vector<SessionCheckpointMeta> bad_cp = cp7;
                bad_cp[1].source_seq = 0;
                bad_cp[1].source_index = 0;
                bad_cp[1].token_count = turns[0].checkpoints[0].ids.size();
                bad_cp[1].content_hash ^= 0x12345678ull;   // bogus hash against base[0]!
                SavedConversation turn7_bad = turn7;
                turn7_bad.checkpoints[1] = turns[0].checkpoints[0];
                const fs::path sp7_badref = dir / "p3-dedup-badref.seg7";
                size_t sw7b = 0;
                check(session_segment_write(sp7_badref.string(), turn7_bad, kp7, id, prev_h, 7, prev_tok,
                                            sw7b, error, {}, nullptr, &bad_cp),
                      "p3-file: write seg7 with bogus base-ref content_hash");
                auto segs_badref = seg_paths;
                segs_badref.push_back(sp7_badref.string());
                SavedConversation bad_strict, bad_rb;
                SessionChainReadResult bad_rb_res;
                check(!session_chain_read(p3_base.string(), segs_badref, id, bad_strict, error, {},
                                          SessionChainReadOptions{false}),
                      "p3-file: tampered base-ref hash rejected in strict mode");
                check(session_chain_read(p3_base.string(), segs_badref, id, bad_rb, error, {},
                                         SessionChainReadOptions{true}, &bad_rb_res) &&
                      bad_rb_res.used_segments == 6 && same(bad_rb, turns[6]),
                      "p3-file: tampered base-ref hash rolls back cleanly to turns[6]");

                // ---- REVIEW EXTRA: tampered reference to a SEGMENT origin (not base), and a self reference ----
                for (int variant = 0; variant < 1; ++variant) {
                    std::vector<SessionCheckpointMeta> bad2 = cp7;
                    if (variant == 0) bad2[2].content_hash ^= 0x9abcdefull;   // ref into seg6, bogus hash
                    else bad2[2].source_seq = 7;                              // reference to itself
                    const fs::path sp7_b2 = dir / (variant == 0 ? "rx-badseghash.seg7" : "rx-selfref.seg7");
                    size_t sw7c = 0;
                    check(session_segment_write(sp7_b2.string(), turn7, kp7, id, prev_h, 7, prev_tok,
                                                sw7c, error, {}, nullptr, &bad2), (std::string("rx5: write bad-ref seg7 variant ") + std::to_string(variant) + ": " + error).c_str());
                    auto segs_b2 = seg_paths;
                    segs_b2.push_back(sp7_b2.string());
                    SavedConversation b2s, b2r;
                    SessionChainReadResult b2res;
                    check(!session_chain_read(p3_base.string(), segs_b2, id, b2s, error, {}, SessionChainReadOptions{false}),
                          "rx5: strict read rejects tampered segment ref");
                    check(session_chain_read(p3_base.string(), segs_b2, id, b2r, error, {},
                                             SessionChainReadOptions{true}, &b2res) &&
                          b2res.used_segments == 6 && same(b2r, turns[6]),
                          "rx5: rollback read drops the tampered segment and returns turns[6]");
                }

                // Backwards compatibility: write a genuine Part-2 v1 segment (version=1, no kind byte) and verify
                // it inspects, reads byte-identical, AND supports chaining a Part-3 v2 dedup segment on top of it!
                {
                    auto write_v1_seg = [&](const fs::path& outp, const SavedConversation& s,
                                            const std::vector<SessionKvPatchPlan>& pl, uint64_t phash,
                                            uint32_t seq, uint64_t btok, uint64_t& out_hash) {
                        std::vector<uint8_t> pay;
                        auto app = [&](const void* p, size_t n) {
                            const auto* b = static_cast<const uint8_t*>(p);
                            pay.insert(pay.end(), b, b + n);
                        };
                        auto u64 = [&](uint64_t v) { app(&v, 8); };
                        auto i64 = [&](int64_t v) { app(&v, 8); };
                        auto put_cp_v1 = [&](const ConversationCheckpoint& c) {
                            u64(c.ids.size());
                            if (!c.ids.empty()) app(c.ids.data(), c.ids.size() * 4);
                            u64(c.imgs.size());
                            for (const auto& k : c.imgs) { i64(k.start); u64(k.hash); }
                            auto vec8 = [&](const std::vector<uint8_t>& v) { u64(v.size()); if (!v.empty()) app(v.data(), v.size()); };
                            vec8(c.gdn); vec8(c.ple); vec8(c.tails); vec8(c.dead); vec8(c.block_pos);
                            u64(c.used);
                        };
                        for (int64_t gv : s.geometry) i64(gv);
                        i64(s.layer_lo); i64(s.layer_hi); u64(s.cvec ? 1 : 0); u64(btok);
                        put_cp_v1(s.live);
                        u64(s.checkpoints.size());
                        for (const auto& c : s.checkpoints) put_cp_v1(c);
                        u64(s.kv.size());
                        for (size_t L = 0; L < s.kv.size(); ++L) {
                            const auto& k = s.kv[L];
                            i64(k.format); i64(k.cells); i64(k.heads); i64(k.head_dim);
                            i64(k.page_size); i64(k.pooled_rows); i64(k.idx_dim);
                            const std::array<const ConversationBuffer*, 5> pts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
                            for (size_t p = 0; p < 5; ++p) {
                                const size_t sz = pts[p]->size(), off = pl[L].patch_offsets[p];
                                u64(sz); u64(off);
                                pts[p]->visit(off, sz - off, [&](const uint8_t* ptr, size_t len, size_t) {
                                    app(ptr, len);
                                    return true;
                                });
                            }
                        }
                        uint8_t hdr[64] = {};
                        std::memcpy(hdr, "STRSEGM\x01", 8);
                        const uint32_t ver = 1, hsz = 64, flg = 0;
                        const uint64_t plen = pay.size();
                        std::memcpy(hdr + 8, &ver, 4); std::memcpy(hdr + 12, &hsz, 4);
                        std::memcpy(hdr + 16, &id.model, 8); std::memcpy(hdr + 24, &id.config, 8);
                        std::memcpy(hdr + 32, &plen, 8); std::memcpy(hdr + 40, &phash, 8);
                        std::memcpy(hdr + 48, &seq, 4); std::memcpy(hdr + 52, &flg, 4);
                        const uint64_t hh = session_hash64(hdr, 56, 0);
                        std::memcpy(hdr + 56, &hh, 8);
                        out_hash = session_hash64(pay.data(), pay.size(), 0);
                        uint8_t tr[16] = {};
                        std::memcpy(tr, &out_hash, 8);
                        std::memcpy(tr + 8, "STRSEGE\x01", 8);
                        std::vector<char> full;
                        full.reserve(64 + pay.size() + 16);
                        full.insert(full.end(), (const char*) hdr, (const char*) hdr + 64);
                        full.insert(full.end(), (const char*) pay.data(), (const char*) pay.data() + pay.size());
                        full.insert(full.end(), (const char*) tr, (const char*) tr + 16);
                        spit(outp, full);
                    };

                    const fs::path v1_s1 = dir / "legacy-v1.seg1";
                    std::vector<SessionKvPatchPlan> v1p;
                    check(session_segment_plan(turns[0].live.ids.size(), base_sum.kv, turns[1], v1p), "v1-compat: plan seg1");
                    uint64_t v1_h = 0;
                    write_v1_seg(v1_s1, turns[1], v1p, p3_st0.payload_hash, 1, turns[0].live.ids.size(), v1_h);
                    SessionFileSummary v1_sum;
                    check(session_segment_inspect(v1_s1.string(), id, p3_st0.payload_hash, 1, v1_sum, error) &&
                          v1_sum.seg_version == 1 && v1_sum.checkpoint_meta.size() == 2 &&
                          !v1_sum.checkpoint_meta[0].is_ref && v1_sum.checkpoint_meta[0].source_seq == 1,
                          "v1-compat: Part-2 v1 segment inspects cleanly and computes checkpoint hashes");
                    SavedConversation v1_back;
                    check(session_chain_read(p3_base.string(), {v1_s1.string()}, id, v1_back, error) && same(v1_back, turns[1]),
                          "v1-compat: Part-2 v1 segment reads back byte-identical");

                    // Chain a Part-3 v2 dedup segment on top of the Part-2 v1 segment!
                    std::vector<SessionKvPatchPlan> v2p;
                    check(session_segment_plan(turns[1].live.ids.size(), v1_sum.kv, turns[2], v2p), "v1-compat: plan v2 seg2");
                    std::vector<SessionCheckpointMeta> v2cp;
                    session_checkpoint_plan(v1_sum.checkpoints, v1_sum.checkpoint_meta, 2, turns[2].checkpoints, v2cp);
                    check(v2cp[0].is_ref && v2cp[0].source_seq == 1 && v2cp[1].is_ref && v2cp[1].source_seq == 1 && !v2cp[2].is_ref,
                          "v1-compat: v2 seg2 references inline checkpoints from v1 seg1");
                    const fs::path v2_s2 = dir / "legacy-v1.seg2";
                    size_t v2_w = 0;
                    check(session_segment_write(v2_s2.string(), turns[2], v2p, id, v1_h, 2, turns[1].live.ids.size(),
                                                v2_w, error, {}, nullptr, &v2cp),
                          "v1-compat: write v2 seg2 on top of v1 seg1");
                    SavedConversation v12_back;
                    check(session_chain_read(p3_base.string(), {v1_s1.string(), v2_s2.string()}, id, v12_back, error) &&
                          same(v12_back, turns[2]),
                          "v1-compat: base + v1 seg1 + v2 seg2 reads back byte-identical");
                }
            }
        }
    }

    fs::remove_all(dir);
    std::printf("conversation_file_test: %d checks passed\n", checks);
    return 0;
}
