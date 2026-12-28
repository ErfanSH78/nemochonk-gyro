#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).
//
// Sharing (--conversation-spill-peer): the replicas of one model on one host each keep their own folder and read the
// others' as well.  A peer folder is opened without its lock, nothing in it is written, evicted or deleted, and its
// entries are listed read-only beside this process's own, so a conversation one replica parked is restored by any of
// them.  A peer's serial carries the folder's number in its high bits, so two folders never collide on a serial.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// The smallest SSD tier worth opening: under it the tier stays off ("the disk is full").
inline constexpr uint64_t kSpillMinCap = uint64_t(64) << 20;

/// The SSD tier's cap at start from `free_bytes`: `--conversation-spill-mib` (`flag_mib` > 0) or the default, above the floor.
inline uint64_t spill_start_cap(uint64_t free_bytes, int64_t flag_mib, uint64_t floor_bytes) {
    if (flag_mib > 0)
        return std::min<uint64_t>((uint64_t) flag_mib << 20, free_bytes > floor_bytes ? free_bytes - floor_bytes : 0);
    return spill_default_budget(free_bytes, floor_bytes);
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    /// Opens the stable folder of `persist_fp` under `root` for READING only: its owner keeps writing it, so no lock is taken,
    /// no folder is made and nothing is cleaned.  This is how the other replicas' tiers are read (--conversation-spill-peer).
    bool open_readonly(const std::filesystem::path& root, std::string& error, const uint64_t* persist_fp) {
        close();
        if (!persist_fp) { error = "a shared spill folder needs the model's fingerprint"; return false; }
        std::error_code ec;
        const std::filesystem::path pdir = root / spill_detail::persist_name(*persist_fp);
        if (std::filesystem::is_symlink(pdir, ec) || !std::filesystem::is_directory(pdir, ec)) {
            error = "spill folder " + pdir.string() + " is not there";
            return false;
        }
        root_ = root;
        dir_ = pdir;
        persistent_ = true;
        readonly_ = true;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        readonly_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool readonly() const { return readonly_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }
    /// the `seq`-th append segment (1-based) chained onto `base_file` (`conv-<id>.seg<seq>`)
    static std::filesystem::path seg_for(const std::filesystem::path& base_file, uint32_t seq) {
        std::filesystem::path p = base_file;
        p.replace_extension(".seg" + std::to_string(seq));
        return p;
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
    bool readonly_ = false;   // a peer's folder: opened to be read, never locked, cleaned or removed
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    static constexpr size_t kMaxChainSegments = 16;
    static constexpr uint64_t kMaxChainBytesRatioDenom = 1;   // total segment bytes <= base_bytes / 1 (= base_bytes)

    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;                              // every file of the entry (base + segments, or stage 0 + later stages)
        uint64_t stages = 0;                             // a layer split's later stages, each in its own file (stage_file)
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        bool peer = false;                               // parked by another replica: read-only here (never evicted, never deleted)
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints; // ids and images only

        SessionFileIdentity id{};
        std::array<int64_t, 18> geometry{};
        int64_t layer_lo = 0, layer_hi = 0;
        uint64_t base_bytes = 0;
        uint64_t base_hash = 0;
        uint64_t tail_hash = 0;
        uint64_t last_write_bytes = 0;                   // bytes written by the put() / put_sources() that produced this version
        std::string full_reason;                         // non-empty when put_with wrote a full file despite a same-conversation prefix on SSD
        std::vector<uint64_t> stage_bytes;               // layer split only: sizes of stage_file(file, 0..stages-1)
        std::vector<std::filesystem::path> segments;     // conv-<id>.seg1, .seg2, ... (single-stage chains only)
        std::vector<uint64_t> segment_bytes;
        std::vector<uint64_t> segment_hashes;
        std::vector<SessionCheckpointMeta> checkpoint_meta;   // origin & content_hash for each entry in `checkpoints`
        std::vector<SessionKvMeta> kv;                   // latest per-layer K/V layout metadata
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    /// `size` (persistent only): the cap from the on-disk bytes (session and index files) of the entries adopted from this
    /// tier's own folder (validated, before any peer is listed).  Those files already lower the disk's free space, so a cap
    /// taken from free space alone would shrink at every restart and drop valid entries.  A result under kSpillMinCap removes
    /// nothing and leaves the tier off (cap 0).  Without `size`, `cap` stands.  What exceeds the cap goes, oldest first.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr,
              const std::vector<std::filesystem::path>& peers = {}, const std::function<uint64_t(uint64_t)>& size = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        appending_bases_.clear();
        reader_pins_.clear();
        pinned_ = 0;
        peers_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist, ns_.dir(), false, 0, size ? &size : nullptr);
            if (adopted) *adopted = n;
        }
        if (ok && persist) {   // the other replicas' folders: read-only, listed beside our own entries
            peer_id_ = *persist;
            for (const auto& p : peers) peers_.push_back(Peer{p, nullptr});
            for (size_t k = 0; k < peers_.size(); ++k) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &persist->model)) {
                    std::fprintf(stderr, "strata serve: conversation cache: the shared spill folder %s is not read yet (%s)\n",
                                 peers_[k].path.string().c_str(), why.c_str());
                    continue;
                }
                peers_[k].ns = std::move(pn);
                adopt_locked(*persist, peers_[k].ns->dir(), true, peer_prefix(k));
            }
        }
        last_peer_scan_ = std::chrono::steady_clock::now();
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    /// how many other replicas' folders are being read
    size_t peer_folders() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& p : peers_) if (p.ns) ++n;
        return n;
    }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  When single-stage (`stage_images.empty()`) and `image`
    /// strictly extends a compatible unpinned entry on the SSD tier within chain caps, writes only a delta segment; otherwise
    /// writes a fresh full session file (and later stage files for a layer split, which falls back to full files).
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr,
             const SessionWriteOptions& options = {}) {
        return put_with(image, nullptr, (uint64_t) image.bytes(), id, error, serial_out, options);
    }
    /// --conversation-spill-direct: writes `meta` and its K/V `sources` (read from the device as the file is written, no RAM
    /// image).  When `meta` strictly extends a compatible unpinned SSD entry within chain caps, writes only a delta segment
    /// reading ONLY `[patch_offset, new_size)` from each source; otherwise writes a full session file.
    bool put_sources(const SavedConversation& meta, const std::vector<SessionKvSource>& sources, uint64_t estimate,
                     const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr,
                     const SessionWriteOptions& options = {}) {
        if (!meta.stage_images.empty()) { error = "a layer split's image is not written from its sources"; return false; }
        if (!meta.kv.empty()) { error = "K/V given both in the image and as sources"; return false; }
        return put_with(meta, &sources, estimate, id, error, serial_out, options);
    }
    /// --conversation-spill-direct: entry `serial` (and its whole chain) is kept while the outgoing conversation is written
    /// (no write evicts it, drops it as superseded, or appends onto it in place) until it is streamed back; 0 unpins.
    void pin(uint64_t serial) { std::lock_guard<std::mutex> lk(mu_); pinned_ = serial; }
    /// Tests only: when true, meta_write reports failure AFTER the rename has published the new .meta file (simulating
    /// a post-rename directory fsync error on POSIX).
    void set_meta_post_rename_fail_for_test(bool on) { std::lock_guard<std::mutex> lk(mu_); meta_post_rename_fail_ = on; }

private:
    bool put_with(const SavedConversation& image, const std::vector<SessionKvSource>* sources, uint64_t payload,
                  const SessionFileIdentity& id, std::string& error, uint64_t* serial_out,
                  const SessionWriteOptions& options) {
        const size_t stages = image.stage_images.size();
        std::string full_reason;
        // Hash each checkpoint once outside mu_ so append planning (and full-file commit) never hold mu_ while hashing
        // and never hash the same checkpoint twice.
        std::vector<uint64_t> ckpt_hashes;
        if (stages == 0 && !image.checkpoints.empty()) {
            ckpt_hashes.resize(image.checkpoints.size());
            for (size_t k = 0; k < image.checkpoints.size(); ++k)
                ckpt_hashes[k] = session_checkpoint_hash(image.checkpoints[k]);
        }

        // ---- Try the append-segment path first for single-stage entries when a compatible unpinned prefix chain exists ----
        if (stages == 0) {
            bool append_mode = false;
            uint64_t target_serial = 0, target_parent_hash = 0, target_base_tokens = 0, seg_need = 0;
            uint32_t target_seq = 0;
            std::filesystem::path target_base_file, seg_path;
            std::vector<SessionKvPatchPlan> plan;
            std::vector<SessionCheckpointMeta> ckpt_plan;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
                size_t best_i = SIZE_MAX;
                size_t best_tokens = 0;
                uint64_t best_seg_bytes = 0;
                std::vector<SessionKvPatchPlan> best_plan;
                std::vector<SessionCheckpointMeta> best_ckpt_plan;
                size_t best_refused_tokens = 0;
                int best_refused_rank = -1;   // prefer same-identity refusals (rank 1) over identity mismatches (rank 0)
                std::string best_refused_reason;
                auto note_refused = [&](size_t toks, std::string why) {
                    const int rank = why.rfind("identity", 0) == 0 ? 0 : 1;
                    if (rank > best_refused_rank || (rank == best_refused_rank && toks >= best_refused_tokens)) {
                        best_refused_rank = rank;
                        best_refused_tokens = toks;
                        best_refused_reason = std::move(why);
                    }
                };
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (entries_[i].peer || !same_conversation_tokens(entries_[i], image)) continue;   // (a peer's chain is never grown)
                    const size_t etoks = entries_[i].live.ids.size();
                    if (entries_[i].stages > 0) { note_refused(etoks, "stages (layer split uses full files)"); continue; }
                    if (pinned_locked(i)) { note_refused(etoks, "pinned (serial " + std::to_string(entries_[i].serial) + ")"); continue; }
                    if (is_appending_locked(entries_[i].file) || has_deferred_remove_locked(entries_[i].file)) {
                        note_refused(etoks, "appending");
                        continue;
                    }
                    std::vector<SessionKvPatchPlan> cand_plan;
                    std::vector<SessionCheckpointMeta> cand_ckpt_plan;
                    uint64_t cand_bytes = 0;
                    std::string why;
                    if (can_append_to(entries_[i], image, sources, id, ckpt_hashes, cand_plan, cand_ckpt_plan, cand_bytes, &why)) {
                        if (etoks > best_tokens) {
                            best_i = i;
                            best_tokens = etoks;
                            best_seg_bytes = cand_bytes;
                            best_plan = std::move(cand_plan);
                            best_ckpt_plan = std::move(cand_ckpt_plan);
                        }
                    } else if (!why.empty()) {
                        note_refused(etoks, std::move(why));
                    }
                }
                if (best_i != SIZE_MAX) {
                    const uint64_t target_bytes = entries_[best_i].bytes;
                    const uint64_t t_serial = entries_[best_i].serial;
                    if (best_seg_bytes <= budget_.cap && target_bytes <= budget_.cap - best_seg_bytes &&
                        budget_.reserved <= budget_.cap - best_seg_bytes - target_bytes) {
                        // Pre-allocate all paths and vector capacity before budget_.reserve so nothing between
                        // budget_.reserve and AppendGuard construction can throw std::bad_alloc.
                        std::filesystem::path pre_base = entries_[best_i].file;
                        std::filesystem::path pre_base_vec = pre_base;
                        const uint32_t pre_seq = (uint32_t) (entries_[best_i].segments.size() + 1);
                        std::filesystem::path pre_seg = SpillNamespace::seg_for(pre_base, pre_seq);
                        appending_bases_.reserve(appending_bases_.size() + 1);
                        bool reserved_seg = false;
                        while (!(reserved_seg = budget_.reserve(best_seg_bytes))) {
                            size_t victim = SIZE_MAX;
                            for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                                if (entries_[i].serial != t_serial && !pinned_locked(i) &&
                                    !is_appending_locked(entries_[i].file) && superseded_by(entries_[i], image))
                                    victim = i;
                            if (victim == SIZE_MAX) victim = lru_locked(t_serial);
                            if (victim == SIZE_MAX) break;
                            drop_locked(victim);
                        }
                        const size_t ti = index_locked(t_serial);
                        if (reserved_seg && ti != SIZE_MAX && !pinned_locked(ti) &&
                            entries_[ti].file == pre_base && entries_[ti].segments.size() + 1 == pre_seq) {
                            append_mode = true;
                            target_serial = t_serial;
                            target_base_file = std::move(pre_base);
                            target_parent_hash = entries_[ti].tail_hash;
                            target_base_tokens = entries_[ti].live.ids.size();
                            target_seq = pre_seq;
                            seg_path = std::move(pre_seg);
                            seg_need = best_seg_bytes;
                            plan = std::move(best_plan);
                            ckpt_plan = std::move(best_ckpt_plan);
                            appending_bases_.push_back(std::move(pre_base_vec));
                        } else {
                            if (reserved_seg) budget_.finish(best_seg_bytes, 0);
                            if (!reserved_seg) full_reason = "size (tier budget)";
                            else if (ti != SIZE_MAX && pinned_locked(ti)) full_reason = "pinned (serial " + std::to_string(t_serial) + ")";
                            else full_reason = "appending";
                        }
                    } else {
                        full_reason = "size (tier budget)";
                    }
                } else if (!best_refused_reason.empty()) {
                    full_reason = std::move(best_refused_reason);
                }
            }

            if (append_mode) {
                struct AppendGuard {
                    ConversationSpill* self;
                    const std::filesystem::path& base;
                    const std::filesystem::path& seg;
                    uint64_t reserved;
                    bool active = true;
                    bool seg_on_disk = false;
                    ~AppendGuard() noexcept {
                        if (!active) return;
                        try {
                            std::lock_guard<std::mutex> lk(self->mu_);
                            self->clear_appending_locked(base);
                            if (reserved) self->budget_.finish(reserved, 0);
                            if (seg_on_disk) self->remove_or_defer_locked(base, seg);
                        } catch (...) {
                            std::error_code ec;
                            std::filesystem::remove(seg, ec);
                        }
                    }
                } guard{this, target_base_file, seg_path, seg_need};

                size_t seg_written = 0;
                SessionStatus st;
                const bool ok = sources
                    ? session_segment_write(utf8_path(seg_path), image, *sources, plan, id, target_parent_hash,
                                            target_seq, target_base_tokens, seg_written, error, options, &st, &ckpt_plan)
                    : session_segment_write(utf8_path(seg_path), image, plan, id, target_parent_hash,
                                            target_seq, target_base_tokens, seg_written, error, options, &st, &ckpt_plan);
                if (!ok) {
                    if (st.published) {
                        std::error_code ec;
                        std::filesystem::remove(seg_path, ec);
                    }
                    return false;
                }
                guard.seg_on_disk = true;
                bool fell_back = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    const size_t ti = index_locked(target_serial);
                    if (ti == SIZE_MAX || pinned_locked(ti) ||
                        entries_[ti].segments.size() + 1 != target_seq ||
                        entries_[ti].tail_hash != target_parent_hash) {
                        // Target entry was concurrently removed, modified, or pinned: discard segment and fall back to full write.
                        full_reason = (ti != SIZE_MAX && pinned_locked(ti))
                                          ? ("pinned (serial " + std::to_string(target_serial) + ")")
                                          : "appending";
                        clear_appending_locked(target_base_file);
                        guard.active = false;
                        remove_or_defer_locked(target_base_file, seg_path);
                        budget_.finish(seg_need, 0);
                        fell_back = true;
                    } else {
                        // Build all allocations BEFORE mutating budget_ or entries_ (strong exception safety).
                        Entry updated = entries_[ti];
                        const uint64_t new_serial = next_serial_;
                        updated.serial = new_serial;
                        updated.bytes += seg_written;
                        updated.last_write_bytes = seg_written;
                        updated.full_reason.clear();
                        updated.tail_hash = st.payload_hash;
                        updated.segments.push_back(seg_path);
                        updated.segment_bytes.push_back(seg_written);
                        updated.segment_hashes.push_back(st.payload_hash);
                        updated.live = stub(image.live);
                        updated.checkpoints.clear();
                        updated.checkpoints.reserve(image.checkpoints.size());
                        for (const auto& c : image.checkpoints) updated.checkpoints.push_back(stub(c));
                        updated.checkpoint_meta = std::move(ckpt_plan);
                        for (auto& cm : updated.checkpoint_meta) cm.is_ref = false;   // resolved inline origins
                        updated.kv = sources ? session_kv_meta_of(*sources) : session_kv_meta_of(image);
                        updated.used = tick_ + 1;

                        bool meta_published = false;
                        const bool meta_ok = !ns_.persistent() ||
                            meta_write(updated.file, updated, id, &meta_published, meta_post_rename_fail_);
                        if (!meta_ok && !meta_published) {
                            clear_appending_locked(target_base_file);
                            guard.active = false;
                            remove_or_defer_locked(target_base_file, seg_path);
                            budget_.finish(seg_need, 0);
                            error = "the entry's index file could not be written";
                            return false;
                        }
                        // Non-throwing commit point: when meta_published is true, the on-disk .meta already
                        // references seg_path, so commit in-memory state and budget to match disk even if dir fsync failed.
                        ++next_serial_;
                        ++tick_;
                        clear_appending_locked(target_base_file);
                        guard.active = false;
                        budget_.finish(seg_need, seg_written);
                        entries_[ti] = std::move(updated);
                        for (size_t i = entries_.size(); i-- > 0;)
                            if (!pinned_locked(i) && entries_[i].serial != new_serial && superseded_by(entries_[i], image))
                                drop_locked(i);
                        while (budget_.over() && entries_.size() > 1) {
                            const size_t v = lru_locked();
                            if (v == SIZE_MAX || entries_[v].serial == new_serial) break;
                            drop_locked(v);
                        }
                        if (serial_out) *serial_out = new_serial;
                        if (!meta_ok) {
                            error = "the entry's index file was replaced, but flushing its directory failed";
                            return false;
                        }
                        return true;
                    }
                }
                if (!fell_back) return true;
            }
        }

        // ---- Full session file path (and layer-split full files) ----
        if (payload > UINT64_MAX - (uint64_t(1) << 20)) { error = "larger than the whole SSD tier"; return false; }
        const uint64_t need = payload + (uint64_t(1) << 20);   // the payload and the file's own tables
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (stages > 0 && full_reason.empty()) {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (same_conversation_tokens(entries_[i], image)) {
                        full_reason = "stages (layer split uses full files)";
                        break;
                    }
            }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                size_t victim = SIZE_MAX;   // an entry this one extends goes first (it would go anyway), then the least recently used
                for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                    if (!pinned_locked(i) && superseded_by(entries_[i], image)) victim = i;
                if (victim == SIZE_MAX) victim = lru_locked();
                if (victim == SIZE_MAX) { error = "no room in the SSD tier (the rest is pinned)"; return false; }
                drop_locked(victim);
            }
            try {
                serial = next_serial_++;
                f = ns_.file_for(serial);
            } catch (...) {
                budget_.finish(need, 0);
                throw;
            }
        }
        struct FullWriteGuard {
            ConversationSpill* self;
            const std::filesystem::path& file;
            size_t stages;
            uint64_t reserved;
            bool active = true;
            ~FullWriteGuard() noexcept {
                if (!active) return;
                try {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (reserved) self->budget_.finish(reserved, 0);
                } catch (...) {}
                remove_files(file, stages);
            }
        } full_guard{this, f, stages, need};

        size_t base_written = 0;
        size_t written = 0;
        SessionStatus st;
        bool ok = sources
            ? session_file_write(utf8_path(f), image, *sources, id, base_written, error, options, &st)
            : session_file_write(utf8_path(f), image, id, base_written, error, options, &st);
        written = base_written;
        std::vector<uint64_t> st_bytes;
        st_bytes.reserve(stages);
        for (size_t k = 0; ok && k < stages; ++k) {
            size_t w = 0;
            ok = session_file_write(utf8_path(stage_file(f, k)), image.stage_images[k], id, w, error, options);
            if (ok) {
                st_bytes.push_back(w);
                written += w;
            }
        }
        if (!ok) return false;   // full_guard releases need reservation and deletes any written files
        Entry e;
        e.serial = serial;
        e.file = f;
        e.bytes = written;
        e.stages = stages;
        e.base_bytes = base_written;
        e.base_hash = st.payload_hash;
        e.tail_hash = st.payload_hash;
        e.last_write_bytes = written;
        e.full_reason = std::move(full_reason);
        e.stage_bytes = std::move(st_bytes);
        e.id = id;
        e.geometry = image.geometry;
        e.layer_lo = image.layer_lo;
        e.layer_hi = image.layer_hi;
        e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
        e.loop_key = image.loop_key;
#endif
        e.live = stub(image.live);
        for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        if (stages == 0) {
            e.checkpoint_meta.resize(image.checkpoints.size());
            for (size_t k = 0; k < image.checkpoints.size(); ++k) {
                SessionCheckpointMeta cm;
                cm.is_ref = false;
                cm.source_seq = 0;
                cm.source_index = (uint32_t) k;
                cm.token_count = image.checkpoints[k].ids.size();
                cm.content_hash = ckpt_hashes[k];
                cm.state_bytes = session_checkpoint_state_bytes(image.checkpoints[k]);
                cm.used = image.checkpoints[k].used;
                e.checkpoint_meta[k] = cm;
            }
            e.kv = sources ? session_kv_meta_of(*sources) : session_kv_meta_of(image);
        }
        std::lock_guard<std::mutex> lk(mu_);
        entries_.reserve(entries_.size() + 1);   // allocate before publishing .meta so push_back cannot throw
        bool meta_published = false;
        const bool meta_ok = !ns_.persistent() || meta_write(f, e, id, &meta_published, meta_post_rename_fail_);
        if (!meta_ok && !meta_published) {
            error = "the entry's index file could not be written";
            return false;   // full_guard releases need reservation and deletes files
        }
        // Non-throwing commit point: when meta_published is true, conv-N.meta and the session files are already
        // published on disk, so commit them into entries_ and budget_ to match disk even if dir fsync failed.
        // Push before superseded_by (which allocates vector copies) so a bad_alloc there cannot orphan the entry.
        full_guard.active = false;
        budget_.finish(need, written);
        e.used = ++tick_;
        entries_.push_back(std::move(e));
        for (size_t i = entries_.size(); i-- > 0;)
            if (!pinned_locked(i) && entries_[i].serial != serial && superseded_by(entries_[i], image)) drop_locked(i);
        while (budget_.over() && entries_.size() > 1) {   // (a file larger than its estimate; never the entry just written)
            const size_t v = lru_locked();
            if (v == SIZE_MAX || entries_[v].serial == serial) break;
            drop_locked(v);
        }
        if (serial_out) *serial_out = serial;
        if (!meta_ok) {
            error = "the entry's index file was replaced, but flushing its directory failed";
            return false;
        }
        return true;
    }

public:

    /// Entry `serial` stands for a conversation in use that was not written again: it counts as just used (the LRU, and the
    /// adoption order after a restart).  False when it is gone, or when the tier is not persistent (a read erases the entry).
    bool touch(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX || !(entries_[i].peer || ns_.persistent())) return false;
        entries_[i].used = ++tick_;
        if (entries_[i].peer) return true;   // (nothing is touched in another replica's folder)
        std::error_code ec;
        std::filesystem::last_write_time(meta_path(entries_[i].file), std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                                                 , loop_key
#endif
                                                 );
        if (m.tokens == 0 && !peers_.empty() && peers_stale_locked()) {
            refresh_peers_locked();   // (a replica may have parked a conversation since the last look)
            m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                            , loop_key
#endif
                            );
        }
        return m;
    }

    /// Reads entry `serial` back into `out` (assembling its base + chained segments; a torn or damaged last segment is
    /// ignored and the entry reads back at its previous valid length).  Supports `limits.on_kv_layer` streamed reads for
    /// both single-file and chained entries, and multi-stage reads via `stage_limits`.  In non-persistent mode removes the
    /// entry and every file in its chain/split; in persistent mode leaves it in place (repairing any rolled-back tail
    /// segments on disk, and dropping the entry only on invalid/corrupt files or stage mismatch — never transient RAM/IO).
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, const std::vector<SessionReadLimits>& stage_limits = {}, bool* ram_short = nullptr) {
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        std::vector<std::filesystem::path> segs;
        size_t stages = 0;
        bool keep = false, peer = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            segs = entries_[i].segments;
            stages = (size_t) entries_[i].stages;
            peer = entries_[i].peer;
            keep = peer || ns_.persistent();
            if (keep) {   // kept: a restart finds it again; pinned until this read finishes so concurrent drops defer unlink
                entries_[i].used = ++tick_;
                pin_reader_locked(f);
            }
            if (keep && !peer) {   // (nothing is touched in another replica's folder)
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
            if (!keep) {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        struct ReaderGuard {
            ConversationSpill* self;
            std::filesystem::path base;
            bool active;
            void release() { if (active) { active = false; self->unpin_reader(base); } }
            ~ReaderGuard() { release(); }
        } rguard{this, f, keep};

        SavedConversation image;
        SessionChainReadResult res;
        SessionStatus st;
        const bool stage_mismatch = stages != stage_limits.size();
        bool ok = !stage_mismatch;
        bool caller_refused = false;
        SessionReadLimits eff_limits = limits;
        if (keep && limits.on_kv_layer) {
            eff_limits.on_kv_layer = [&](const SavedConversation& h, size_t layer, ConversationKv& kv, std::string& why) {
                const bool accepted = limits.on_kv_layer(h, layer, kv, why);
                if (!accepted) caller_refused = true;
                return accepted;
            };
        }
        if (stage_mismatch) {
            error = "saved with " + std::to_string(stages) + " later stages, this engine has " + std::to_string(stage_limits.size());
            st.error = SessionError::invalid;
        }
        if (ok) try {
            if (stages > 0 || segs.empty()) {
                size_t read = 0;
                ok = session_file_read(utf8_path(f), id, image, read, error, eff_limits, &st);
                res.bytes = read;
                res.tail_hash = st.payload_hash;
                for (size_t k = 0; ok && k < stages; ++k) {
                    SavedConversation part;
                    SessionStatus pst;
                    SessionReadLimits stage_eff = stage_limits[k];
                    if (keep && stage_limits[k].on_kv_layer) {
                        const auto& orig = stage_limits[k].on_kv_layer;
                        stage_eff.on_kv_layer = [&](const SavedConversation& h, size_t layer, ConversationKv& kv, std::string& why) {
                            const bool accepted = orig(h, layer, kv, why);
                            if (!accepted) caller_refused = true;
                            return accepted;
                        };
                    }
                    ok = session_file_read(utf8_path(stage_file(f, k)), id, part, read, error, stage_eff, &pst);
                    if (!ok) st = pst;
                    else image.stage_images.push_back(std::move(part));
                }
            } else {
                std::vector<std::string> seg_strs;
                seg_strs.reserve(segs.size());
                for (const auto& s : segs) seg_strs.push_back(utf8_path(s));
                ok = session_chain_read(utf8_path(f), seg_strs, id, image, error, eff_limits,
                                        SessionChainReadOptions{/*allow_tail_rollback=*/true}, &res, &st);
            }
        } catch (const std::bad_alloc&) {
            ok = false;
            st.error = SessionError::memory;
            error = "not enough RAM to read it";
        }
        rguard.release();
        const bool short_of_ram = !ok && st.error == SessionError::memory;
        if (ram_short) *ram_short = short_of_ram;
        if (!keep) {
            std::error_code ec;
            for (const auto& s : segs) std::filesystem::remove(s, ec);
            remove_files(f, stages);
        } else if (!ok) {
            // (a file that does not read back is not tried again; one refused for RAM is; a peer's entry is only forgotten)
            if (!caller_refused && !short_of_ram &&
                (peer || (!st.limit_exceeded && (stage_mismatch || st.error == SessionError::invalid))))
                drop_serial(serial);
        } else if (stages == 0 && res.used_segments < segs.size()) {
            std::vector<ConversationCheckpoint> ckpts;
            ckpts.reserve(image.checkpoints.size());
            for (const auto& c : image.checkpoints) ckpts.push_back(stub(c));
            std::vector<SessionKvMeta> kv_meta = !res.kv.empty() ? std::move(res.kv) : session_kv_meta_of(image);
            repair_rolled_back(serial, segs.size(), res.used_segments, res.tail_hash,
                               stub(image.live), std::move(ckpts), std::move(res.checkpoint_meta), std::move(kv_meta), id);
        }
        if (ok) out = std::move(image);
        return ok;
    }
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, bool* ram_short) {
        return take_serial(serial, id, limits, out, error, {}, ram_short);
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    /// Layer-by-layer read of single-stage entry `serial`: streams metadata via `on_meta`, then each complete K/V layer
    /// 0..N-1 in order via `on_layer` (assembling base + all valid segments per layer with peak RAM about one layer).
    bool take_layers_serial(
        uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits,
        const std::function<bool(SavedConversation&& meta, size_t layer_count)>& on_meta,
        const std::function<bool(size_t layer_index, ConversationKv&& kv)>& on_layer,
        std::string& error) {
        std::filesystem::path f;
        std::vector<std::filesystem::path> segs;
        size_t stages = 0;
        bool keep = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            if (entries_[i].stages > 0) { error = "layer-split entries cannot be read with take_layers_serial"; return false; }
            f = entries_[i].file;
            segs = entries_[i].segments;
            stages = (size_t) entries_[i].stages;
            keep = entries_[i].peer || ns_.persistent();
            if (keep) {
                entries_[i].used = ++tick_;
                pin_reader_locked(f);
            }
            if (keep && !entries_[i].peer) {
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
            if (!keep) {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        struct ReaderGuard {
            ConversationSpill* self;
            std::filesystem::path base;
            bool active;
            void release() { if (active) { active = false; self->unpin_reader(base); } }
            ~ReaderGuard() { release(); }
        } rguard{this, f, keep};

        std::vector<std::string> seg_strs;
        seg_strs.reserve(segs.size());
        for (const auto& s : segs) seg_strs.push_back(utf8_path(s));
        ConversationCheckpoint live_stub;
        std::vector<ConversationCheckpoint> ckpt_stubs;
        SessionChainReadResult res;
        SessionStatus st;
        bool cancelled = false;
        const bool ok = session_chain_read_layers(
            utf8_path(f), seg_strs, id,
            [&](SavedConversation&& meta, size_t layer_count) {
                if (keep && !segs.empty()) {
                    live_stub = stub(meta.live);
                    ckpt_stubs.clear();
                    ckpt_stubs.reserve(meta.checkpoints.size());
                    for (const auto& c : meta.checkpoints) ckpt_stubs.push_back(stub(c));
                }
                if (on_meta && !on_meta(std::move(meta), layer_count)) { cancelled = true; return false; }
                return true;
            },
            [&](size_t layer_idx, ConversationKv&& kv) {
                if (on_layer && !on_layer(layer_idx, std::move(kv))) { cancelled = true; return false; }
                return true;
            },
            error, limits, SessionChainReadOptions{/*allow_tail_rollback=*/true}, &res, &st);
        rguard.release();
        if (!keep) {
            std::error_code ec;
            for (const auto& s : segs) std::filesystem::remove(s, ec);
            remove_files(f, stages);
        } else if (!ok) {
            if (!cancelled && !st.limit_exceeded && st.error == SessionError::invalid) drop_serial(serial);
        } else if (res.used_segments < segs.size()) {
            repair_rolled_back(serial, segs.size(), res.used_segments, res.tail_hash,
                               std::move(live_stub), std::move(ckpt_stubs), std::move(res.checkpoint_meta), std::move(res.kv), id);
        }
        return ok;
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its whole chain or stage files; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the unpinned entries
    /// (base, segments/stage files, and index file) whose live tokens are a prefix of `image_live` (same steering and
    /// pictures) - they would never be read again.  Returns the token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0, const std::vector<ConversationCheckpoint>& checks = {}) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                                        const std::vector<ConversationCheckpoint>& checks = {}) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        if (entries_.empty()) return {};
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
#ifdef STRATA_WITH_LOOP
            if (!pinned_locked(i) && !(ns_.persistent() && same_live(entries_[i], ids, imgs, cvec, loop_key)) &&
                superseded_by(entries_[i], ids, imgs, cvec, loop_key, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#else
            if (!pinned_locked(i) && !(ns_.persistent() && same_live(entries_[i], ids, imgs, cvec)) &&
                superseded_by(entries_[i], ids, imgs, cvec, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#endif
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    /// Read-only, before a start: the on-disk bytes (session and index files) of the valid entries in the stable folder of
    /// `persist` under `root`, as open() would adopt them.  Nothing is removed or created but the folder's lock file; 0 when
    /// the folder is missing or another engine holds it (its files are not this tier's).
    static uint64_t retained_bytes(const std::filesystem::path& root, const SessionFileIdentity& persist) {
        namespace fs = std::filesystem;
        const fs::path dir = root / spill_detail::persist_name(persist.model);
        std::error_code ec;
        if (fs::is_symlink(dir, ec) || !fs::is_directory(dir, ec)) return 0;
        const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
        if (h == spill_detail::no_lock()) return 0;
        ConversationSpill probe;
        uint64_t b = 0;
        {
            std::lock_guard<std::mutex> lk(probe.mu_);
            probe.adopt_locked(persist, dir, true);   // the peer listing: validated the same way, nothing removed
            b = probe.disk_bytes_locked(true);
            probe.entries_.clear();
        }
        spill_detail::unlock(h);
        return b;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        pinned_ = 0;
        peers_.clear();
        ns_.close();
    }

private:
    static constexpr uint64_t kMaxStages = 64;   // an index file naming more later stages is not adopted
    uint64_t disk_bytes_locked(bool peers = false) const {   // the session and index files of the own (or peer) entries
        uint64_t b = 0;
        for (const auto& e : entries_) {
            if (e.peer != peers) continue;
            std::error_code ec;
            const uint64_t meta = std::filesystem::file_size(std::filesystem::path(e.file).replace_extension(".meta"), ec);
            b += e.bytes + (ec ? 0 : meta);
        }
        return b;
    }
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    static std::string utf8_path(const std::filesystem::path& p) {
        const auto u8 = p.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    }
    /// `conv-<serial>.session` / `.meta`: the serial in a file name (false for anything else)
    static bool serial_of(const std::filesystem::path& p, uint64_t& out) {
        const std::string n = utf8_path(p.stem());
        if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
        out = 0;
        for (size_t i = 5; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
        return true;
    }
    /// a peer folder's serials live above ours: folder k's serial s is `((k + 1) << 32) | s`
    static uint64_t peer_prefix(size_t k) { return (uint64_t)(k + 1) << 32; }
    bool peers_stale_locked() const {
        return std::chrono::steady_clock::now() - last_peer_scan_ >= std::chrono::milliseconds(2000);
    }
    /// Re-reads the peer folders (mu_ held, at most every two seconds on a miss): a folder that appeared is opened, the entries
    /// another replica parked since the last look are listed, and the ones whose file went are forgotten.  Nothing in a peer's
    /// folder is written, evicted or deleted.
    void refresh_peers_locked() {
        last_peer_scan_ = std::chrono::steady_clock::now();
        for (size_t k = 0; k < peers_.size(); ++k) {
            if (!peers_[k].ns) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &peer_id_.model)) continue;
                peers_[k].ns = std::move(pn);
            }
            const std::filesystem::path dir = peers_[k].ns->dir();
            const uint64_t prefix = peer_prefix(k);
            std::error_code ec;
            std::vector<uint64_t> there;
            for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->path().extension() != ".meta") continue;
                uint64_t serial = 0;
                if (serial_of(it->path(), serial)) there.push_back(prefix | serial);
            }
            for (size_t i = entries_.size(); i-- > 0;) {   // (the other replica evicted them)
                if (!entries_[i].peer || (entries_[i].serial >> 32) != (uint64_t)(k + 1)) continue;
                if (std::find(there.begin(), there.end(), entries_[i].serial) == there.end())
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
            adopt_locked(peer_id_, dir, true, prefix);   // (lists what is new; a listed serial is skipped)
        }
    }
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec) const {
#endif
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    /// later stage `k`'s file beside entry file `f` (conv-N.session -> conv-N-s<k+1>.session)
    static std::filesystem::path stage_file(const std::filesystem::path& f, size_t k) {
        return f.parent_path() / (utf8_path(f.stem()) + "-s" + std::to_string(k + 1) + ".session");
    }
    /// entry file `f` and its `stages` later stages' files (whichever exist)
    static void remove_files(const std::filesystem::path& f, size_t stages) {
        std::error_code ec;
        std::filesystem::remove(f, ec);
        for (size_t k = 0; k < stages; ++k) std::filesystem::remove(stage_file(f, k), ec);
    }
    /// the least recently used unpinned entry this process wrote (a peer's are never evicted here), excluding `exclude_serial` (SIZE_MAX: none); prefers entries not actively being appended to
    size_t lru_locked(uint64_t exclude_serial = 0) const {
        size_t best_idle = SIZE_MAX, best_any = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer || pinned_locked(i) || (exclude_serial != 0 && entries_[i].serial == exclude_serial)) continue;
            if (best_any == SIZE_MAX || entries_[i].used < entries_[best_any].used) best_any = i;
            if (!is_appending_locked(entries_[i].file) &&
                (best_idle == SIZE_MAX || entries_[i].used < entries_[best_idle].used))
                best_idle = i;
        }
        return best_idle != SIZE_MAX ? best_idle : best_any;
    }
    bool pinned_locked(size_t i) const { return pinned_ != 0 && entries_[i].serial == pinned_; }
    /// `e` holds the exact same live snapshot (same length, tokens, pictures, steering, and loop key): not extended (#11200).
    static bool same_live(const Entry& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& imgs, bool cvec
#ifdef STRATA_WITH_LOOP
                          , uint64_t loop_key
#endif
                          ) {
        return e.cvec == cvec
#ifdef STRATA_WITH_LOOP
               && e.loop_key == loop_key
#endif
               && e.live.ids == ids && e.live.imgs == imgs;
    }
    /// `e` is a prefix (equal or shorter) of `ids`, same steering and pictures: the newer snapshot serves every resume `e` could
    static bool superseded_by(const Entry& e, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                              uint64_t loop_key,
#endif
                              const std::vector<ConversationCheckpoint>& checks) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n != 0 && e.cvec == cvec && e.loop_key == loop_key &&
            conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || e.loop_key != loop_key || n > ids.size() ||
#else
        if (n != 0 && e.cvec == cvec && conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || n > ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        std::vector<ConversationImageKey> a = e.live.imgs, b;
        b.reserve(a.size());
        for (const auto& m : imgs)
            if (m.start < (int64_t) n) b.push_back(m);
        if (a.size() != b.size()) return false;
        auto cmp = [](const ConversationImageKey& x, const ConversationImageKey& y) {
            return x.start != y.start ? x.start < y.start : x.hash < y.hash;
        };
        std::sort(a.begin(), a.end(), cmp);
        std::sort(b.begin(), b.end(), cmp);
        return a == b;
    }
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.loop_key, image.checkpoints);
#else
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.checkpoints);
#endif
    }
    static bool same_conversation_tokens(const Entry& e, const SavedConversation& image) {
        const size_t n = e.live.ids.size();
        return n > 0 && n <= image.live.ids.size() &&
               std::equal(e.live.ids.begin(), e.live.ids.end(), image.live.ids.begin());
    }
    static std::string fmt_size(uint64_t b) {
        if (b >= (uint64_t(1) << 20)) return std::to_string(b >> 20) + " MiB";
        if (b >= 1024) return std::to_string(b >> 10) + " KiB";
        return std::to_string(b) + " B";
    }
    static bool can_append_to(const Entry& e, const SavedConversation& image,
                              const std::vector<SessionKvSource>* sources,
                              const SessionFileIdentity& id,
                              const std::vector<uint64_t>& ckpt_hashes,
                              std::vector<SessionKvPatchPlan>& plan,
                              std::vector<SessionCheckpointMeta>& ckpt_plan,
                              uint64_t& seg_bytes,
                              std::string* reason = nullptr) {
        auto refuse = [&](std::string r) { if (reason) *reason = std::move(r); return false; };
        if (e.stages > 0 || !image.stage_images.empty()) return refuse("stages (layer split uses full files)");
        if (e.id.model != id.model || e.id.config != id.config) return refuse("identity (model/config)");
        if (e.geometry != image.geometry || e.layer_lo != image.layer_lo || e.layer_hi != image.layer_hi)
            return refuse("identity (geometry/layers)");
        const size_t n = e.live.ids.size();
        if (n == 0 || !superseded_by(e, image)) return refuse("identity (cvec/loop/images)");
        for (const auto& k : e.live.imgs)
            if (k.start >= (int64_t) n) return refuse("identity (images)");
        if (image.live.ids.size() <= n) return refuse("limits (not longer: " + std::to_string(n) + " tokens)");
        if (e.segments.size() >= kMaxChainSegments)
            return refuse("limits (segments " + std::to_string(e.segments.size()) + "/" + std::to_string(kMaxChainSegments) + ")");
        if (e.base_bytes == 0 || e.kv.empty()) return refuse("limits (no base K/V metadata)");
        const bool planned = sources
            ? session_segment_plan(n, e.kv, image.live.ids.size(), *sources, plan)
            : session_segment_plan(n, e.kv, image, plan);
        if (!planned) return refuse("plan (K/V layout not appendable)");
        const uint32_t next_seq = (uint32_t) (e.segments.size() + 1);
        session_checkpoint_plan(e.checkpoints, e.checkpoint_meta, next_seq, image.checkpoints, ckpt_plan,
                                ckpt_hashes.size() == image.checkpoints.size() ? &ckpt_hashes : nullptr);
        seg_bytes = sources
            ? session_segment_size(image, *sources, plan, &ckpt_plan)
            : session_segment_size(image, plan, &ckpt_plan);
        if (seg_bytes == 0) return refuse("plan (segment size overflow)");
        uint64_t existing_seg_bytes = 0;
        for (uint64_t sb : e.segment_bytes) {
            if (sb > UINT64_MAX - existing_seg_bytes) return refuse("size (chain bytes overflow)");
            existing_seg_bytes += sb;
        }
        const uint64_t max_seg_total = e.base_bytes / kMaxChainBytesRatioDenom;
        if (seg_bytes > max_seg_total || existing_seg_bytes > max_seg_total - seg_bytes)
            return refuse("size (seg " + fmt_size(seg_bytes) + " + chain " + fmt_size(existing_seg_bytes) +
                          " > cap " + fmt_size(max_seg_total) + ")");
        return true;
    }
    void repair_rolled_back(uint64_t serial, size_t old_seg_count, size_t used_segments, uint64_t new_tail_hash,
                            ConversationCheckpoint&& new_live, std::vector<ConversationCheckpoint>&& new_ckpts,
                            std::vector<SessionCheckpointMeta>&& new_ckpt_meta,
                            std::vector<SessionKvMeta>&& new_kv, const SessionFileIdentity& id) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX || entries_[i].peer || entries_[i].segments.size() != old_seg_count || used_segments >= old_seg_count) return;
        Entry& e = entries_[i];
        uint64_t dropped_bytes = 0;
        for (size_t k = used_segments; k < e.segments.size(); ++k) {
            remove_or_defer_locked(e.file, e.segments[k]);
            dropped_bytes += e.segment_bytes[k];
        }
        e.segments.resize(used_segments);
        e.segment_bytes.resize(used_segments);
        e.segment_hashes.resize(used_segments);
        e.bytes -= dropped_bytes < e.bytes ? dropped_bytes : e.bytes;
        e.last_write_bytes = used_segments == 0 ? e.base_bytes : e.segment_bytes[used_segments - 1];
        budget_.drop(dropped_bytes);
        e.tail_hash = new_tail_hash;
        e.live = std::move(new_live);
        e.checkpoints = std::move(new_ckpts);
        e.checkpoint_meta = std::move(new_ckpt_meta);
        e.kv = std::move(new_kv);
        if (ns_.persistent()) (void) meta_write(e.file, e, id);   // keep valid rolled-back entry even if .meta write fails transiently
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching and append-planning need, so a restart adopts
    // the entry (its segment chain or layer-split files) without reading K/V.  Written via a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        if (!c.ids.empty()) b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id,
                           bool* published = nullptr, bool fail_after_rename = false) {
        if (published) *published = false;
        std::string b = "SPM4";
        put_pod(b, id.model); put_pod(b, id.config);
        put_pod(b, (uint8_t) e.cvec);
#ifdef STRATA_WITH_LOOP
        put_pod(b, e.loop_key);
#else
        put_pod(b, uint64_t(0));
#endif
        for (int64_t g : e.geometry) put_pod(b, g);
        put_pod(b, e.layer_lo); put_pod(b, e.layer_hi);
        put_pod(b, e.base_bytes); put_pod(b, e.base_hash);
        put_pod(b, e.stages);
        for (uint64_t k = 0; k < e.stages; ++k)
            put_pod(b, k < e.stage_bytes.size() ? e.stage_bytes[(size_t) k] : uint64_t(0));
        put_pod(b, (uint64_t) e.segments.size());
        for (size_t j = 0; j < e.segments.size(); ++j) {
            put_pod(b, (uint32_t) (j + 1));
            put_pod(b, e.segment_bytes[j]);
            put_pod(b, e.segment_hashes[j]);
        }
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        const bool have_cmeta = e.checkpoint_meta.size() == e.checkpoints.size();
        for (size_t k = 0; k < e.checkpoints.size(); ++k) {
            put_ckpt(b, e.checkpoints[k]);
            put_pod(b, uint8_t(have_cmeta ? 1 : 0));
            if (have_cmeta) {
                const auto& cm = e.checkpoint_meta[k];
                put_pod(b, cm.source_seq);
                put_pod(b, cm.source_index);
                put_pod(b, cm.content_hash);
                put_pod(b, cm.state_bytes);
            }
        }
        put_pod(b, (uint64_t) e.kv.size());
        for (const auto& m : e.kv) {
            put_pod(b, (int64_t) m.format);
            put_pod(b, m.cells); put_pod(b, m.heads); put_pod(b, m.head_dim);
            put_pod(b, m.page_size); put_pod(b, m.pooled_rows); put_pod(b, m.idx_dim);
            for (uint64_t s : m.sizes) put_pod(b, s);
        }
        const std::filesystem::path m = meta_path(f);
        std::filesystem::path t = m;
        t += ".tmp";
        {
#if defined(_WIN32)
            std::FILE* fp = _wfopen(t.wstring().c_str(), L"wb");
#else
            std::FILE* fp = std::fopen(t.c_str(), "wb");
#endif
            if (!fp) return false;
            bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size() && std::fflush(fp) == 0;
#if defined(_WIN32)
            ok = ok && _commit(_fileno(fp)) == 0;
#else
            ok = ok && ::fsync(::fileno(fp)) == 0;
#endif
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
#if defined(_WIN32)
        if (!MoveFileExW(t.wstring().c_str(), m.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            std::error_code ec;
            std::filesystem::remove(t, ec);
            return false;
        }
        if (published) *published = true;
        if (fail_after_rename) return false;
#else
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        if (published) *published = true;
        if (fail_after_rename) return false;
        const std::filesystem::path pdir = m.parent_path();
        const int dfd = ::open(pdir.empty() ? "." : pdir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd < 0) return false;
        const int fs_rc = ::fsync(dfd);
        const int fs_err = errno;
        ::close(dfd);
        if (fs_rc != 0 && fs_err != EINVAL) return false;
#endif
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || n > (r.b.size() - r.at) / sizeof(int32_t)) return false;
        c.ids.resize((size_t) n);
        if (n) {
            std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
            r.at += (size_t) n * sizeof(int32_t);
        }
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > (r.b.size() - r.at) / 16) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// Lists the entries a previous run left in the stable folder (mu_ held): a base session file (and any valid chained
    /// segments, or layer-split stage files) whose index file reads back and whose identity is `id` is adopted, oldest use
    /// (the index file's time) first.  A chain whose trailing segments are missing or damaged is adopted up to its last good
    /// segment (or dropped if the base itself is damaged); everything else in the folder is deleted.
    /// `peer`: `dir` is another replica's folder - nothing is written or deleted there, and each serial is prefixed with the
    /// folder's number so two folders may hold the same serial.
    size_t adopt_locked(const SessionFileIdentity& id, const std::filesystem::path& dir, bool peer = false, uint64_t prefix = 0,
                        const std::function<uint64_t(uint64_t)>* size = nullptr) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        auto is_non_missing_ec = [](const std::error_code& e) {
            return e && e != std::errc::no_such_file_or_directory && e != std::errc::not_a_directory;
        };
        auto same_kv_meta = [](const SessionKvMeta& a, const SessionKvMeta& b) {
            return a.format == b.format && a.cells == b.cells && a.heads == b.heads &&
                   a.head_dim == b.head_dim && a.page_size == b.page_size &&
                   a.pooled_rows == b.pooled_rows && a.idx_dim == b.idx_dim && a.sizes == b.sizes;
        };
        auto same_ckpt_stub = [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
            return a.ids == b.ids && a.imgs == b.imgs;
        };
        std::vector<fs::path> kept_files;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            bool good = serial_of(p, serial);
            bool preserve_files = false;
            Found f;
            if (good) {
                const bool sess_reg = fs::is_regular_file(sess, e2);
                if (is_non_missing_ec(e2)) { preserve_files = true; good = false; }
                else good = sess_reg;
            }
            if (good) {
                const bool meta_reg = fs::is_regular_file(p, e2);
                if (is_non_missing_ec(e2)) { preserve_files = true; good = false; }
                else good = meta_reg;
            }
            if (good) {
                f.t = fs::last_write_time(p, e2);
                if (e2) {
                    if (is_non_missing_ec(e2)) preserve_files = true;
                    good = false;
                }
            }
            if (good) {
                std::string b;
                errno = 0;
#if defined(_WIN32)
                SetLastError(0);
                std::FILE* fp = _wfopen(p.wstring().c_str(), L"rb");
                const DWORD open_win_err = fp ? 0 : GetLastError();
#else
                std::FILE* fp = std::fopen(p.c_str(), "rb");
#endif
                if (fp) {
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                    const bool read_err = std::ferror(fp) != 0;
                    std::fclose(fp);
                    if (read_err) { preserve_files = true; good = false; }
                    else if (b.size() > (size_t(1) << 28)) good = false;
                } else {
                    const int open_errno = errno;
#if defined(_WIN32)
                    const bool missing = open_errno == ENOENT || open_win_err == ERROR_FILE_NOT_FOUND ||
                                         open_win_err == ERROR_PATH_NOT_FOUND;
#else
                    const bool missing = open_errno == ENOENT || open_errno == ENOTDIR;
#endif
                    if (!missing) preserve_files = true;
                    good = false;
                }
                Rd r{b};
                const bool is_v4 = b.size() >= 4 && b.compare(0, 4, "SPM4") == 0;
                const bool is_v3 = b.size() >= 4 && b.compare(0, 4, "SPM3") == 0;
#ifdef STRATA_WITH_LOOP
                const bool is_v2 = b.size() >= 4 && b.compare(0, 4, "SPM2") == 0;
                const bool is_legacy = is_v2 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0);
#else
                const bool is_legacy = b.size() >= 4 && b.compare(0, 4, "SPM1") == 0;
#endif
                good = good && (is_v4 || is_v3 || is_legacy);
                if (good && is_legacy) {
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    f.e.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
                    f.e.loop_key = is_v2 ? r.pod<uint64_t>() : 0;
#endif
                    f.e.bytes = r.pod<uint64_t>();
                    good = !r.bad && model == id.model && config == id.config && get_ckpt(r, f.e.live, f.e.bytes);
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, f.e.bytes); if (good) f.e.checkpoints.push_back(std::move(c)); }
                    if (good && r.at + sizeof(uint64_t) == b.size()) f.e.stages = r.pod<uint64_t>();
                    good = good && !r.bad && r.at == b.size() && f.e.stages <= kMaxStages;
                    uint64_t on_disk = 0;
                    if (good) {
                        on_disk = fs::file_size(sess, e2);
                        if (is_non_missing_ec(e2)) { preserve_files = true; good = false; }
                        else good = !e2;
                    }
                    f.e.base_bytes = on_disk;
                    for (uint64_t k = 0; good && k < f.e.stages; ++k) {
                        const fs::path sf = stage_file(sess, (size_t) k);
                        const bool reg = fs::is_regular_file(sf, e2);
                        if (is_non_missing_ec(e2)) { preserve_files = true; good = false; break; }
                        good = reg;
                        if (good) {
                            const uint64_t ssz = fs::file_size(sf, e2);
                            if (is_non_missing_ec(e2)) { preserve_files = true; good = false; break; }
                            good = !e2;
                            if (good) { f.e.stage_bytes.push_back(ssz); on_disk += ssz; }
                        }
                    }
                    good = good && on_disk == f.e.bytes;
                    if (good) {
                        f.e.serial = serial;
                        f.e.file = sess;
                        f.e.last_write_bytes = f.e.bytes;
                        f.e.id = id;
                    }
                } else if (good && (is_v4 || is_v3)) {
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    f.e.cvec = r.pod<uint8_t>() != 0;
                    const uint64_t lk = r.pod<uint64_t>();
#ifdef STRATA_WITH_LOOP
                    f.e.loop_key = lk;
#else
                    (void) lk;
#endif
                    for (auto& g : f.e.geometry) g = r.pod<int64_t>();
                    f.e.layer_lo = r.pod<int64_t>();
                    f.e.layer_hi = r.pod<int64_t>();
                    f.e.base_bytes = r.pod<uint64_t>();
                    f.e.base_hash = r.pod<uint64_t>();
                    f.e.stages = r.pod<uint64_t>();
                    good = !r.bad && model == id.model && config == id.config && f.e.stages <= kMaxStages;
                    for (uint64_t k = 0; good && k < f.e.stages; ++k) {
                        f.e.stage_bytes.push_back(r.pod<uint64_t>());
                        good = !r.bad;
                    }
                    const uint64_t nseg = good ? r.pod<uint64_t>() : 0;
                    good = good && !r.bad && nseg <= kMaxChainSegments && (f.e.stages == 0 || nseg == 0);
                    std::vector<uint64_t> meta_seg_bytes, meta_seg_hashes;
                    for (uint64_t j = 0; good && j < nseg; ++j) {
                        const uint32_t seq = r.pod<uint32_t>();
                        const uint64_t sb = r.pod<uint64_t>();
                        const uint64_t sh = r.pod<uint64_t>();
                        good = !r.bad && seq == (uint32_t) (j + 1);
                        meta_seg_bytes.push_back(sb);
                        meta_seg_hashes.push_back(sh);
                    }
                    uint64_t total_expected = f.e.base_bytes;
                    for (uint64_t sb : f.e.stage_bytes) {
                        if (sb > UINT64_MAX - total_expected) { good = false; break; }
                        total_expected += sb;
                    }
                    for (uint64_t sb : meta_seg_bytes) {
                        if (sb > UINT64_MAX - total_expected) { good = false; break; }
                        total_expected += sb;
                    }
                    good = good && get_ckpt(r, f.e.live, total_expected);
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    bool all_cmeta = is_v4;
                    std::vector<SessionCheckpointMeta> parsed_cmeta;
                    for (uint64_t i = 0; good && i < nc; ++i) {
                        ConversationCheckpoint c;
                        good = get_ckpt(r, c, total_expected);
                        if (good && is_v4) {
                            const uint8_t has_m = r.pod<uint8_t>();
                            good = !r.bad && (has_m == 0 || has_m == 1);
                            if (good && has_m == 1) {
                                SessionCheckpointMeta cm;
                                cm.is_ref = false;
                                cm.source_seq = r.pod<uint32_t>();
                                cm.source_index = r.pod<uint32_t>();
                                cm.token_count = c.ids.size();
                                cm.content_hash = r.pod<uint64_t>();
                                cm.state_bytes = r.pod<uint64_t>();
                                good = !r.bad && cm.source_seq <= nseg;
                                if (good) parsed_cmeta.push_back(cm);
                            } else {
                                all_cmeta = false;
                            }
                        }
                        if (good) f.e.checkpoints.push_back(std::move(c));
                    }
                    if (good && all_cmeta && parsed_cmeta.size() == f.e.checkpoints.size())
                        f.e.checkpoint_meta = std::move(parsed_cmeta);
                    const uint64_t nkv = good ? r.pod<uint64_t>() : 0;
                    good = good && !r.bad && nkv <= (r.b.size() - r.at) / (12 * 8);
                    for (uint64_t L = 0; good && L < nkv; ++L) {
                        SessionKvMeta m;
                        const int64_t fmt = r.pod<int64_t>();
                        if (fmt < INT32_MIN || fmt > INT32_MAX) { good = false; break; }
                        m.format = (int) fmt;
                        m.cells = r.pod<int64_t>(); m.heads = r.pod<int64_t>(); m.head_dim = r.pod<int64_t>();
                        m.page_size = r.pod<int64_t>(); m.pooled_rows = r.pod<int64_t>(); m.idx_dim = r.pod<int64_t>();
                        for (auto& s : m.sizes) s = r.pod<uint64_t>();
                        good = !r.bad;
                        f.e.kv.push_back(m);
                    }
                    good = good && !r.bad && r.at == b.size();
                    if (good) {
                        SessionFileSummary base_peek;
                        SessionStatus bst;
                        std::string ierr;
                        const bool bok = session_file_inspect(utf8_path(sess), id, base_peek, ierr,
                                                              /*verify_payload=*/false, {}, &bst);
                        if (!bok) {
                            good = false;
                            if (!bst.not_found && bst.error != SessionError::invalid) preserve_files = true;
                        } else {
                            good = base_peek.file_bytes == f.e.base_bytes && base_peek.payload_hash == f.e.base_hash;
                        }
                    }
                    if (good && f.e.stages > 0) {
                        // Layer split entry: every stage file must exist with its recorded size.
                        uint64_t sum = f.e.base_bytes;
                        for (uint64_t k = 0; good && k < f.e.stages; ++k) {
                            const fs::path sf = stage_file(sess, (size_t) k);
                            const bool reg = fs::is_regular_file(sf, e2);
                            if (is_non_missing_ec(e2)) { preserve_files = true; good = false; break; }
                            good = reg;
                            if (good) {
                                const uint64_t ssz = fs::file_size(sf, e2);
                                if (is_non_missing_ec(e2)) { preserve_files = true; good = false; break; }
                                good = !e2 && ssz == f.e.stage_bytes[(size_t) k];
                                if (good) sum += ssz;
                            }
                        }
                        if (good) {
                            f.e.serial = serial;
                            f.e.file = sess;
                            f.e.id = id;
                            f.e.bytes = sum;
                            f.e.tail_hash = f.e.base_hash;
                            f.e.last_write_bytes = sum;
                        }
                    } else if (good) {
                        f.e.serial = serial;
                        f.e.file = sess;
                        f.e.id = id;
                        f.e.bytes = f.e.base_bytes;
                        f.e.tail_hash = f.e.base_hash;
                        f.e.last_write_bytes = f.e.base_bytes;
                        uint64_t prev_hash = f.e.base_hash;
                        size_t good_segs = 0;
                        std::vector<SessionFileSummary> seg_sums;
                        seg_sums.reserve((size_t) nseg);
                        for (size_t j = 0; j < (size_t) nseg; ++j) {
                            const fs::path sp = SpillNamespace::seg_for(sess, (uint32_t) (j + 1));
                            SessionFileSummary ssum;
                            SessionStatus sst;
                            std::string serr;
                            bool sok = session_segment_inspect(utf8_path(sp), id, prev_hash, (uint32_t) (j + 1),
                                                               ssum, serr, {}, &sst);
                            if (!sok) {
                                if (!sst.not_found && sst.error != SessionError::invalid) {
                                    good = false;
                                    preserve_files = true;
                                }
                                break;
                            }
                            sok = ssum.file_bytes == meta_seg_bytes[j] && ssum.payload_hash == meta_seg_hashes[j];
                            // Validate cross-segment checkpoint refs (source_seq in 1..j).
                            for (size_t k = 0; sok && k < ssum.checkpoint_meta.size(); ++k) {
                                auto& cm = ssum.checkpoint_meta[k];
                                if (!cm.is_ref) continue;
                                if (cm.source_seq > j) { sok = false; break; }
                                if (cm.source_seq >= 1) {
                                    const auto& src_list = seg_sums[(size_t) (cm.source_seq - 1)].checkpoint_meta;
                                    if (cm.source_index >= src_list.size() || src_list[cm.source_index].is_ref ||
                                        src_list[cm.source_index].token_count != cm.token_count ||
                                        src_list[cm.source_index].content_hash != cm.content_hash) {
                                        sok = false;
                                        break;
                                    }
                                    cm.state_bytes = src_list[cm.source_index].state_bytes;
                                }
                            }
                            if (sok && j == 0) {
                                sok = ssum.geometry == f.e.geometry && ssum.layer_lo == f.e.layer_lo &&
                                      ssum.layer_hi == f.e.layer_hi && ssum.cvec == f.e.cvec &&
#ifdef STRATA_WITH_LOOP
                                      ssum.loop_key == f.e.loop_key &&
#endif
                                      ssum.base_tokens < ssum.live.ids.size() &&
                                      ssum.live.ids.size() <= f.e.live.ids.size() &&
                                      ssum.kv.size() == f.e.kv.size();
                                for (size_t L = 0; sok && L < ssum.kv.size(); ++L) {
                                    const auto& a = ssum.kv[L];
                                    const auto& bm = f.e.kv[L];
                                    if (a.format != bm.format || a.heads != bm.heads || a.head_dim != bm.head_dim ||
                                        a.page_size != bm.page_size || a.idx_dim != bm.idx_dim ||
                                        a.cells > bm.cells || a.pooled_rows > bm.pooled_rows) {
                                        sok = false;
                                        break;
                                    }
                                    for (size_t q = 0; q < 5; ++q)
                                        if (a.sizes[q] > bm.sizes[q]) { sok = false; break; }
                                }
                            } else if (sok && j > 0) {
                                sok = session_summary_continues(seg_sums.back(), ssum, serr);
                            }
                            if (sok && j + 1 == (size_t) nseg) {
                                sok = same_ckpt_stub(ssum.live, f.e.live) &&
                                      ssum.checkpoint_meta.size() == f.e.checkpoints.size() &&
                                      ssum.kv.size() == f.e.kv.size();
                                const bool have_cmeta = f.e.checkpoint_meta.size() == f.e.checkpoints.size();
                                for (size_t i = 0; sok && i < ssum.checkpoint_meta.size(); ++i) {
                                    const auto& cm = ssum.checkpoint_meta[i];
                                    if (cm.is_ref) {
                                        sok = have_cmeta &&
                                              f.e.checkpoint_meta[i].source_seq == cm.source_seq &&
                                              f.e.checkpoint_meta[i].source_index == cm.source_index &&
                                              f.e.checkpoint_meta[i].content_hash == cm.content_hash &&
                                              f.e.checkpoints[i].ids.size() == cm.token_count;
                                    } else {
                                        sok = same_ckpt_stub(ssum.checkpoints[i], f.e.checkpoints[i]) &&
                                              (!have_cmeta || (f.e.checkpoint_meta[i].source_seq == cm.source_seq &&
                                                               f.e.checkpoint_meta[i].source_index == cm.source_index &&
                                                               f.e.checkpoint_meta[i].content_hash == cm.content_hash));
                                    }
                                }
                                for (size_t L = 0; sok && L < ssum.kv.size(); ++L)
                                    sok = same_kv_meta(ssum.kv[L], f.e.kv[L]);
                            }
                            if (!sok) break;
                            f.e.segments.push_back(sp);
                            f.e.segment_bytes.push_back(meta_seg_bytes[j]);
                            f.e.segment_hashes.push_back(meta_seg_hashes[j]);
                            f.e.bytes += meta_seg_bytes[j];
                            f.e.tail_hash = meta_seg_hashes[j];
                            f.e.last_write_bytes = meta_seg_bytes[j];
                            prev_hash = meta_seg_hashes[j];
                            seg_sums.push_back(std::move(ssum));
                            ++good_segs;
                        }
                        if (good && good_segs == (size_t) nseg && nseg > 0 && f.e.checkpoint_meta.empty()) {
                            // Legacy SPM3 with Part-2 v1 segments (all checkpoints inline in last segment): populate checkpoint_meta.
                            f.e.checkpoint_meta = seg_sums.back().checkpoint_meta;
                            for (auto& cm : f.e.checkpoint_meta) cm.is_ref = false;
                        }
                        if (good && good_segs < (size_t) nseg) {
                            bool have_base_full = false;
                            SessionFileSummary base_full;
                            auto load_base_full = [&]() -> bool {
                                if (have_base_full) return true;
                                SessionStatus bst;
                                std::string berr;
                                const bool bok = session_file_inspect(utf8_path(sess), id, base_full, berr,
                                                                      /*verify_payload=*/true, {}, &bst);
                                if (!bok) {
                                    good = false;
                                    if (!bst.not_found && bst.error != SessionError::invalid) preserve_files = true;
                                    return false;
                                }
                                if (base_full.payload_hash != f.e.base_hash) { good = false; return false; }
                                have_base_full = true;
                                return true;
                            };
                            while (good && good_segs > 0) {
                                const auto& last = seg_sums[good_segs - 1];
                                std::vector<ConversationCheckpoint> resolved_ckpts(last.checkpoint_meta.size());
                                std::vector<SessionCheckpointMeta> resolved_meta = last.checkpoint_meta;
                                bool refs_ok = true;
                                for (size_t k = 0; refs_ok && k < last.checkpoint_meta.size(); ++k) {
                                    const auto& cm = last.checkpoint_meta[k];
                                    if (!cm.is_ref) {
                                        resolved_ckpts[k] = last.checkpoints[k];
                                        resolved_meta[k].is_ref = false;
                                    } else if (cm.source_seq == 0) {
                                        if (!load_base_full()) { refs_ok = false; break; }
                                        if (cm.source_index >= base_full.checkpoint_meta.size() ||
                                            base_full.checkpoint_meta[cm.source_index].token_count != cm.token_count ||
                                            base_full.checkpoint_meta[cm.source_index].content_hash != cm.content_hash) {
                                            refs_ok = false;
                                            break;
                                        }
                                        resolved_ckpts[k] = base_full.checkpoints[cm.source_index];
                                        resolved_meta[k].is_ref = false;
                                        resolved_meta[k].state_bytes = base_full.checkpoint_meta[cm.source_index].state_bytes;
                                    } else {
                                        const auto& src = seg_sums[(size_t) (cm.source_seq - 1)];
                                        resolved_ckpts[k] = src.checkpoints[cm.source_index];
                                        resolved_meta[k].is_ref = false;
                                        resolved_meta[k].state_bytes = src.checkpoint_meta[cm.source_index].state_bytes;
                                    }
                                }
                                if (!good) break;
                                if (refs_ok) {
                                    f.e.live = last.live;
                                    f.e.checkpoints = std::move(resolved_ckpts);
                                    f.e.checkpoint_meta = std::move(resolved_meta);
                                    f.e.kv = last.kv;
                                    f.e.geometry = last.geometry;
                                    f.e.layer_lo = last.layer_lo;
                                    f.e.layer_hi = last.layer_hi;
                                    f.e.cvec = last.cvec;
#ifdef STRATA_WITH_LOOP
                                    f.e.loop_key = last.loop_key;
#endif
                                    break;
                                }
                                // Last segment's base checkpoint reference did not match base: roll back one segment.
                                --good_segs;
                                f.e.bytes -= f.e.segment_bytes.back();
                                f.e.segments.pop_back();
                                f.e.segment_bytes.pop_back();
                                f.e.segment_hashes.pop_back();
                                f.e.tail_hash = good_segs == 0 ? f.e.base_hash : f.e.segment_hashes.back();
                                f.e.last_write_bytes = good_segs == 0 ? f.e.base_bytes : f.e.segment_bytes.back();
                            }
                            if (good && good_segs == 0) {
                                if (load_base_full()) {
                                    f.e.live = std::move(base_full.live);
                                    f.e.checkpoints = std::move(base_full.checkpoints);
                                    f.e.checkpoint_meta = std::move(base_full.checkpoint_meta);
                                    f.e.kv = std::move(base_full.kv);
                                    f.e.geometry = base_full.geometry;
                                    f.e.layer_lo = base_full.layer_lo;
                                    f.e.layer_hi = base_full.layer_hi;
                                    f.e.cvec = base_full.cvec;
#ifdef STRATA_WITH_LOOP
                                    f.e.loop_key = base_full.loop_key;
#endif
                                }
                            }
                            if (good && !peer && !meta_write(sess, f.e, id)) {
                                good = false;
                                preserve_files = true;
                            }
                        }
                    }
                }
            }
            if (good) {
                kept_files.push_back(p);
                kept_files.push_back(sess);
                for (uint64_t k = 0; k < f.e.stages; ++k) kept_files.push_back(stage_file(sess, (size_t) k));
                for (const auto& sp : f.e.segments) kept_files.push_back(sp);
                found.push_back(std::move(f));
            } else if (preserve_files) {
                kept_files.push_back(p);
                kept_files.push_back(sess);
                const std::string stem = utf8_path(p.stem());
                const std::string seg_prefix = stem + ".seg";
                const std::string stage_prefix = stem + "-s";
                for (const auto& q : all) {
                    const std::string fn = utf8_path(q.filename());
                    if ((fn.size() > seg_prefix.size() && fn.compare(0, seg_prefix.size(), seg_prefix) == 0) ||
                        (fn.size() > stage_prefix.size() && fn.compare(0, stage_prefix.size(), stage_prefix) == 0 &&
                         q.extension() == ".session"))
                        kept_files.push_back(q);
                }
            } else if (!peer) {
                fs::remove(p, e2);
                fs::remove(sess, e2);
            }
        }
        if (!peer) for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session/.seg without index, damaged tail, leftover temp)
            if (p.filename() == ".lock") continue;
            if (std::find(kept_files.begin(), kept_files.end(), p) == kept_files.end()) {
                std::error_code e2;
                fs::remove_all(p, e2);
            }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.serial = prefix | f.e.serial;
            if (const size_t at = peer ? index_locked(f.e.serial) : SIZE_MAX; at != SIZE_MAX) {   // (listed by an earlier look)
                if (entries_[at].bytes != f.e.bytes) {   // its replica has grown or rewritten the chain since
                    f.e.peer = true;
                    f.e.used = entries_[at].used;
                    entries_[at] = std::move(f.e);
                }
                continue;
            }
            f.e.peer = peer;
            f.e.used = ++tick_;
            if (!peer) {
                if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
                budget_.used += f.e.bytes;
            }
            entries_.push_back(std::move(f.e));
        }
        if (size && !peer) {   // (this folder's own adopted entries only)
            budget_.cap = (*size)(disk_bytes_locked());
            if (budget_.cap < kSpillMinCap) { budget_.cap = 0; return entries_.size(); }   // under the minimum: nothing removed
        }
        while (budget_.over() && entries_.size() > 1) {   // (the cap is now smaller than what was kept)
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        return entries_.size();
    }
    bool is_appending_locked(const std::filesystem::path& base) const {
        return std::find(appending_bases_.begin(), appending_bases_.end(), base) != appending_bases_.end();
    }
    void clear_appending_locked(const std::filesystem::path& base) {
        const auto it = std::find(appending_bases_.begin(), appending_bases_.end(), base);
        if (it != appending_bases_.end()) appending_bases_.erase(it);
    }
    struct ReaderPin {
        std::filesystem::path base_file;
        size_t readers = 0;
        std::vector<std::filesystem::path> deferred_remove;
    };
    void pin_reader_locked(const std::filesystem::path& base) {
        for (auto& p : reader_pins_)
            if (p.base_file == base) { ++p.readers; return; }
        reader_pins_.push_back(ReaderPin{base, 1, {}});
    }
    void unpin_reader(const std::filesystem::path& base) {
        std::vector<std::filesystem::path> to_remove;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < reader_pins_.size(); ++i) {
                if (reader_pins_[i].base_file != base) continue;
                if (--reader_pins_[i].readers == 0) {
                    to_remove = std::move(reader_pins_[i].deferred_remove);
                    reader_pins_.erase(reader_pins_.begin() + (std::ptrdiff_t) i);
                }
                break;
            }
        }
        std::error_code ec;
        for (const auto& p : to_remove) std::filesystem::remove(p, ec);
    }
    bool has_deferred_remove_locked(const std::filesystem::path& base) const {
        for (const auto& p : reader_pins_)
            if (p.base_file == base && !p.deferred_remove.empty()) return true;
        return false;
    }
    void remove_or_defer_locked(const std::filesystem::path& base, const std::filesystem::path& path) {
        for (auto& p : reader_pins_) {
            if (p.base_file == base && p.readers > 0) {
                p.deferred_remove.push_back(path);
                return;
            }
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    void drop_locked(size_t i) {
        const Entry& e = entries_.at(i);
        if (e.peer) {   // another replica's file: only forgotten here, never deleted
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            return;
        }
        remove_or_defer_locked(e.file, meta_path(e.file));
        for (const auto& s : e.segments) remove_or_defer_locked(e.file, s);
        for (uint64_t k = 0; k < e.stages; ++k) remove_or_defer_locked(e.file, stage_file(e.file, (size_t) k));
        remove_or_defer_locked(e.file, e.file);
        budget_.drop(e.bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    /// another replica's SSD tier folder (read-only) and where it lives
    struct Peer { std::filesystem::path path; std::unique_ptr<SpillNamespace> ns; };
    std::vector<Peer> peers_;
    SessionFileIdentity peer_id_{};                     // the identity peer folders are read with
    std::chrono::steady_clock::time_point last_peer_scan_{};
    SpillBudget budget_;
    std::vector<Entry> entries_;
    std::vector<std::filesystem::path> appending_bases_;
    std::vector<ReaderPin> reader_pins_;
    uint64_t next_serial_ = 1, tick_ = 0;
    uint64_t pinned_ = 0;   // pin(): the entry a write neither evicts, drops as superseded, nor appends onto in place (0: none)
    bool meta_post_rename_fail_ = false;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    /// Waits until the queue is drained and no write is in flight, or `deadline` passes.
    /// Returns true only when idle before `deadline`.
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_until(lk, deadline, [&] { return (queue_.empty() && !busy_) || stop_; }) &&
               queue_.empty() && !busy_;
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// #9664: until a written image is ready to hand back (take_done) or nothing is left to write.  True: one is ready (already
    /// done ones count, so it returns at once); false: the writer is idle (or stopping) with none - waiting gives nothing back.
    bool wait_done() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !done_.empty() || (queue_.empty() && !busy_) || stop_; });
        return !done_.empty();
    }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

/// The SSD tier's start (generate.cpp and its test): the cap from `avail` free bytes (spill_start_cap), off under kSpillMinCap.
/// A persistent tier counts its own retained files as free space (they are disk it already has): the minimum is checked
/// with them read-only before anything is opened, and again on what open() adopted; under it nothing is removed and the
/// tier stays off.  Another replica's folder is never counted.  Returns the cap (0: off, `why` says why).
inline uint64_t spill_start(ConversationSpill& spill, const std::filesystem::path& root, uint64_t avail, int64_t flag_mib,
                            uint64_t floor_bytes, const SessionFileIdentity* persist, std::string& why,
                            size_t* cleaned = nullptr, size_t* adopted = nullptr) {
    const uint64_t cap = spill_start_cap(avail, flag_mib, floor_bytes);
    const uint64_t retained = persist ? ConversationSpill::retained_bytes(root, *persist) : 0;
    if (spill_start_cap(avail + retained, flag_mib, floor_bytes) < kSpillMinCap) {
        why = retained ? "the disk is full (also counting the " + std::to_string(retained >> 20) + " MiB the tier holds)"
                       : "the disk is full";
        return 0;
    }
    const std::function<uint64_t(uint64_t)> own = [&](uint64_t b) { return spill_start_cap(avail + b, flag_mib, floor_bytes); };
    if (!spill.open(root, cap, why, cleaned, persist, adopted, {}, persist ? own : std::function<uint64_t(uint64_t)>{})) return 0;
    const uint64_t got = spill.budget().cap;
    if (got < kSpillMinCap) {   // (a folder held by another engine, or files changed since the look: its files stay)
        spill.close();
        why = "the disk is full";
        return 0;
    }
    return got;
}

}  // namespace strata::core
