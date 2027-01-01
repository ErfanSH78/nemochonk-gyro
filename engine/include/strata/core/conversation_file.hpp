// On-disk persistence of a conversation's state (SavedConversation): one file holding the running state, the
// checkpoints the caller passes (the engine passes only the deepest one), every QSA layer's authoritative K/V and
// the draft layer's K/V.  Pure host code: no CUDA.  Formats v1 (no stage section) and v3 (a layer split) and the
// fail-closed read order are in docs/DETAILS.md (Session files).
//
// Both are little-endian, with fixed-width integers and IEEE-754 floats; a big-endian build is refused at
// compile time.  The hashes detect accidental corruption; they do not authenticate a file: restore trusted files only.
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// What the file is bound to: the model files it was computed with, and the engine settings that change what the
// saved bytes mean.  A read with any other identity is refused before the payload is parsed.
struct SessionFileIdentity {
    uint64_t model = 0, config = 0;
};

// Non-cryptographic 64-bit hash with xxHash64-style rounds (NOT the standard XXH64 stream): corruption and identity
// checks, not adversarial input.  Streaming and one-shot agree.
class SessionHasher {
public:
    explicit SessionHasher(uint64_t seed = 0);
    void update(const void* data, size_t n);
    uint64_t digest() const;
private:
    void block(const uint8_t* p);
    uint64_t lane_[4];
    uint8_t pending_[32];
    size_t npending_ = 0;
    uint64_t total_ = 0;
};
uint64_t session_hash64(const void* data, size_t n, uint64_t seed);

// Typed, length-delimited fields for an identity hash: each field is (tag, type, length, bytes), so two different
// field lists never give the same byte stream, and a double is hashed by its exact bits (no decimal rounding).
class SessionIdentityBuilder {
public:
    explicit SessionIdentityBuilder(uint64_t seed) : hash_(seed) {}
    void str(const std::string& tag, const std::string& value);
    void i64(const std::string& tag, int64_t value);
    void u64(const std::string& tag, uint64_t value);
    void f64(const std::string& tag, double value);
    void bytes(const std::string& tag, const void* data, size_t n);
    uint64_t digest() const { return hash_.digest(); }
private:
    void field(const std::string& tag, uint8_t type, const void* data, uint64_t n);
    SessionHasher hash_;
};

// The RESOLVED rope configuration (rope_scaling.hpp, after the CLI flags and the model file's keys met).  The cached
// K is post-RoPE, so a different rotation makes the saved K mean something else.
struct SessionRope {
    int64_t type = 0;
    double freq_base = 0, factor = 0, freq_scale = 0, orig_ctx = 0, ext_factor = 0, attn_factor = 0, beta_fast = 0,
           beta_slow = 0;
};

// Every engine setting that changes what the saved state means.  Sampling, seeds, draft tuning, the expert tier and
// the prompt-reading chunk are not here: they change what is computed next, not what the saved cells hold.
struct SessionConfig {
    std::string engine_version;     // a file is bound to one engine version
    std::string backend;            // "cuda" or "hip": no cross-backend restore
    std::string kv;                 // --kv
    int64_t max_context = 0, kv_resident = 0, mtp_window = 0;
    bool kv_rot = false;            // STRATA_KV_ROT
    SessionRope rope;
    // the control vectors as loaded: a digest of the tables the engine uploaded (every file's content x its exact
    // scale, summed), the mode, the layer range and the direction; 0 when none is loaded
    uint64_t cvec = 0;
    // the arithmetic switches that change the computed state (name, value), in a fixed order
    std::vector<std::pair<std::string, int64_t>> switches;
};
uint64_t session_config_fingerprint(const SessionConfig& config);

// One model input the engine loaded and the role it plays ("native shard 1", "expert blk.3.ffn_up", ...).  The role,
// not the path, enters the fingerprint, so a moved model folder still matches.  Every (role, file) pair counts: one
// file in two roles is two entries (its bytes are read once).  `optional`: a missing file is recorded as absent
// instead of failing (a pack without experts.bin).
struct SessionModelFile {
    std::string role, path;
    bool optional = false;
};
// Sampled fingerprint of the model inputs: role, size, first and last MiB of each entry, in the given order (a file
// listed under several roles is read once).  Paths are UTF-8 (wide APIs on Windows; invalid UTF-8 is refused).  An
// edit in the middle of a file that keeps its size is NOT detected: model files must not change while sessions saved
// with them are kept.  `beat` (optional) is called after each distinct file is read.
bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat = {});

// What the engine loaded, as its loaders resolved it (generate.cpp fills it).  `experts`: (role, file) of the expert
// source - the pack's experts.bin, or every expert tensor read from a GGUF in place, per layer and role, as
// native_experts.txt resolved it (ExpertSource::model_inputs).
struct SessionInputs {
    std::vector<std::string> native_shards, native_dense, native_head;
    std::string embedding, ple, pack, mtp;
    std::vector<std::pair<std::string, std::string>> experts;
};
// The fingerprint's list: every role with its file, none merged (a path in two roles is two entries).
std::vector<SessionModelFile> session_model_inputs(const SessionInputs& inputs);
// The drafter's files, exactly as their loaders resolved them (mtp.cpp, metal window.cpp) - never a pack layout the
// folder does not have.  `mtp` names a GGUF file: that GGUF.  It names a directory holding dense.bin or experts.bin:
// those with dense.txt.  A directory without either is an rt directory (tools/mtp_rt.py): the Metal engine reads the
// draft layer from the GGUF beside it - `mtp_gguf` if set (STRATA_METAL_MTP_GGUF), else <parent of mtp>/mtp-q2_0.gguf,
// the same path window.cpp opens.  A pack folder without any weights contributes no entry: nothing is opened for it,
// and a missing required file must not kill the fingerprint.  `draft_vocab` (--mtp-draft-vocab) when given; else
// <mtp>/draft_vocab.bin only when it exists (the draft head's token subset).  `mtp` empty (a cleared drafter, e.g.
// --draft dflash2 --draft-fallback none): no entry at all.
std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab = {},
                                                     const std::string& mtp_gguf = {});

// Why a session file operation failed, for the caller's answer (the server maps it to an HTTP status):
//   invalid   refused: not a session file, corrupt, another model or configuration, over this engine's limits, a
//             link, nothing to save (400; nothing changed)
//   storage   no room on the disk: the free-space preflight, or ENOSPC / EDQUOT / EFBIG (507)
//   memory    the RAM preflight refused it, or an allocation failed (503)
//   io        any other failure: permissions, read/write/flush/rename errors, a missing folder (500)
enum class SessionError { none, invalid, storage, memory, io };
const char* session_error_name(SessionError e);
struct SessionStatus {
    SessionError error = SessionError::none;
    // write: the new file has replaced `path` (the rename happened).  Together with a failure: the file's bytes are
    // complete and flushed, but the folder flush after the rename failed, so the new name may not survive a power loss
    bool published = false;
    // write (POSIX): this filesystem cannot flush a folder (fsync EINVAL); the save succeeded without that flush
    bool dir_flush_unsupported = false;
    // read / inspect: true when the open failed specifically because the path does not exist
    bool not_found = false;
    // read / inspect: true when rejected because a field or file size exceeded caller SessionReadLimits
    // (not file corruption: chained reads do not silently roll back or delete healthy segments on limit refusal)
    bool limit_exceeded = false;
    // payload checksum of a written or verified file (0 if not computed)
    uint64_t payload_hash = 0;
};

// Progress of a file transfer: (bytes done, bytes in the file).  A write reports once when its temporary file is
// created (0) and after every block it hands to the OS (16 MiB, or less for the last one: a small file reports too);
// a read reports after every block it reads (16 MiB, or what is left; the first one, which holds the header, too).
// Each report follows a completed transfer of at most 16 MiB: no step between two reports moves more.
using SessionProgress = std::function<void(uint64_t done, uint64_t total)>;
// A step that does not stream - one call that blocks until it is done, over far more than 16 MiB or on the OS's
// schedule (flushing the file, the rename and folder flush) - is announced before it starts, with the bytes it
// concerns.  The engine turns this into an explicit, bounded allowance (session_phase_limit_s) for its watchdog and
// for the server; when the allowance runs out the step is stuck.
using SessionPhase = std::function<void(const char* phase, uint64_t bytes)>;
// The longest a non-streaming step over `bytes` may take before both sides call it stuck: 60 s plus one second per
// 4 MiB (a slow disk or network folder at 4 MiB/s), at most an hour.  1.2 GB: 345 s.
int64_t session_phase_limit_s(uint64_t bytes);

// Optional knobs of a write.
struct SessionWriteOptions {
    // the free-space PREFLIGHT: refused when the disk has less than the new file plus this many bytes free before the
    // write starts.  Not a reservation: other writers can take the space afterwards.
    uint64_t min_free_bytes = 0;
    bool durable = true;            // flush the file before the rename and (POSIX) the folder after it
    SessionProgress progress;
    // "flush" (the file's flush, `bytes` = the file) and "publish" (rename and folder flush), before each starts
    SessionPhase phase;
    // tests: return an errno value to make a step fail ("write", "file_flush", "rename", "dir_flush"), 0 to go on
    std::function<int(const char* step)> fault;
#if defined(STRATA_Q4_LITE)
    // tests: replaces the free-space query of the preflight (false: the query failed)
    std::function<bool(const std::string& path, uint64_t& available)> free_space;
#endif
};

#if defined(STRATA_Q4_LITE)
// The preflight of `options.min_free_bytes` (0: no check, true): the disk holding `path` has `need` bytes plus the
// reserve free.  False (with `error`, and the reason in `*kind`) when it has not or cannot be read.  `*available`: what was read.
// `freed`: bytes the caller deletes before it writes, counted as free.
bool session_space_ok(const std::string& path, uint64_t need, const SessionWriteOptions& options, std::string& error,
                      SessionError* kind = nullptr, uint64_t* available = nullptr, uint64_t freed = 0);
#endif

// Writes a temporary file beside `path` (a unique hidden name, created exclusively: never an existing file or link;
// mode 0600 on POSIX), flushes it, renames it over `path` and, on POSIX, flushes the folder (Windows has no folder
// flush: the rename is MoveFileExW with MOVEFILE_WRITE_THROUGH).  A failure BEFORE the rename keeps an existing file
// at `path` and removes only this call's own temporary file.  A failure of the folder flush AFTER the rename returns
// false with `status->published`: the new file is at `path` (the old one is gone), its directory entry may not
// survive a power loss.  A filesystem that cannot flush a folder (EINVAL) is not a failure; `status` says so.
bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options = {},
                        SessionStatus* status = nullptr);

// One K/V layer read straight from where it lives (device or pinned host pool) into the file's staging buffer,
// without a full host copy first.  `read(part, offset, dst, n)` copies bytes [offset, offset+n) of part
// 0..4 = k, v, k_scale, v_scale, pooled; after a failed read `error()` (optional) says why.  The file bytes are
// identical to writing a captured ConversationKv.
struct SessionKvSource {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    std::array<size_t, 5> sizes{};
    std::function<bool(size_t part, size_t offset, void* dst, size_t n)> read;
    std::function<std::string()> error;
};
// `meta` carries everything but the K/V (meta.kv must be empty); `kv` supplies the layers in order.
bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

// A multi-GPU (format-v3) save: `meta.stage_images` holds the later stages, and `kv_stages` supplies the K/V for
// each stage in order - kv_stages[0] for stage 0, kv_stages[k+1] for meta.stage_images[k].  Its length must equal
// meta.stage_images.size() + 1; a mismatch is refused rather than silently truncating a stage.  Each meta.kv and
// meta.stage_images[k].kv must be empty (the K/V comes only from kv_stages).
bool session_file_write(const std::string& path, const SavedConversation& meta,
                        const std::vector<std::vector<SessionKvSource>>& kv_stages,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

// The checkpoints worth a disk write: the deepest one (the next turn's resume point when the live tail was
// rewritten).  Earlier checkpoints only serve edits further back and cost ~118 MB each at this geometry.
std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain);
// The same choice without a copy (nullptr for an empty chain).
const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain);

// What a SAVE copies into RAM besides what the engine already holds, for its RAM preflight.
struct SessionSaveLive {
    uint64_t state_bytes = 0;   // the live running state (gdn + ple + every owned QSA layer's tail, dead, block_pos)
    uint64_t tokens = 0, images = 0;
    uint64_t kv_layers = 0;     // K/V sources (owned QSA layers + the draft)
};
// The peak, with saturating arithmetic: two copies of the deepest checkpoint (the list handed to the capture and the
// one inside the captured image), the copied live state with its token and image lists, the K/V source directory,
// the 16 MiB write buffer and 1 MiB for the small vectors.
uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live);
// The SAVE's RAM PREFLIGHT, BEFORE anything is copied: `admit` is asked for session_save_peak_bytes; only when it
// agrees is the deepest checkpoint copied into `out`.  On a refusal nothing was allocated, `out` is empty, `chain`
// and the live state are untouched and no file was opened.  Not a reservation.
bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why);

// What a read checks before it allocates.  Every count is checked against the bytes left in the payload and against
// these limits BEFORE its array is allocated; the defaults accept whatever the payload can hold.  The engine sets all
// of them from its runtime (conversation_session_read_limits), and then the file size is bounded too.
struct SessionReadLimits {
    // Per-stage bounds for a format-v3 file's later stages (stage_images).  Stage 0 is bounded by the top-level
    // fields above; each later stage k (0-based into stage_limits) is bounded by its own block here.  A stage past
    // the end of the list is bounded by the payload only.
    struct SessionStageLimits {
        std::pair<int64_t, int64_t> layer_range{};   // this stage's [lo, hi): a file with another range is refused
        std::array<uint64_t, 5> max_state_bytes{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
        std::vector<std::array<uint64_t, 5>> max_kv_bytes;   // per K/V layer this stage owns (no draft for a later stage)
    };
    uint64_t max_file_bytes = UINT64_MAX;
    uint64_t max_tokens = UINT64_MAX;       // token and image counts of the live state and of each checkpoint
    uint64_t max_checkpoints = UINT64_MAX;
    uint64_t max_kv_layers = UINT64_MAX;
    uint64_t max_stages = UINT64_MAX;       // the number of later stages (stage_images) a v3 file may hold
    // the runtime's geometry and layer range: a file with others is refused before its state arrays are read
    std::optional<std::array<int64_t, 18>> geometry;
    std::optional<std::pair<int64_t, int64_t>> layer_range;
    // the most bytes of each running-state array (gdn, ple, tails, dead, block_pos), live and per checkpoint
    std::array<uint64_t, 5> max_state_bytes{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    // per K/V layer (the QSA layers, then the draft): the most bytes of each part (k, v, k_scale, v_scale, pooled).
    // A layer past the end of the list is bounded by the payload only.
    std::vector<std::array<uint64_t, 5>> max_kv_bytes;
    // per later stage (0-based): its layer range, running-state bounds and per-K/V-layer bounds.  A stage past the
    // end of the list is bounded by the payload only.
    std::vector<SessionStageLimits> stage_limits;
    // the RAM PREFLIGHT: asked once the header and identity match and before any payload allocation, with what the
    // parse holds at its peak (session_read_peak_bytes); false refuses the file.  Not a reservation.
    std::function<bool(uint64_t need_bytes, std::string& why)> admit;
    SessionProgress progress;
    // Streamed K/V (--conversation-spill-direct): called with each K/V layer as soon as it is parsed, and with what is
    // parsed before it (`head`: geometry, layer range, cvec, live state, checkpoints; head.kv.size() is the file's layer
    // count).  The layer's buffers are freed after the call, so the image never holds the whole K/V; the image read
    // gets empty K/V layers.  false (with `why`) stops the read.  The RAM preflight (admit) is not asked then: one
    // layer at a time is bounded by max_kv_bytes, the rest by max_state_bytes and max_checkpoints.  The payload hash is
    // checked after the last layer: a caller that put a layer somewhere has to undo it when the read then fails.
    std::function<bool(const SavedConversation& head, size_t layer, ConversationKv& kv, std::string& why)> on_kv_layer;
};
// The largest file these limits admit (UINT64_MAX when one of them is open); session_file_read applies it.
uint64_t session_read_max_file_bytes(const SessionReadLimits& limits);
// What the RAM preflight is asked for a file of `file_bytes`: the parsed image (about the payload), the 16 MiB read
// buffer, and the per-allocation overhead of its arrays (a page per 16 MiB segment plus the small vectors).
uint64_t session_read_peak_bytes(uint64_t file_bytes);
// Full validation (a regular file with one link, size, header, identity, bounded parse, payload hash) before `image`
// is replaced.  The file is opened without following a symbolic link (or a reparse point) at its name, and the checks
// are made on the opened handle.  On failure `image` is unchanged and `status->error` says what kind of failure.
bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits = {},
                       SessionStatus* status = nullptr);

// The folder the free-space preflight asks about for `path`, by the rules of Windows or of POSIX (exposed so both can
// be tested anywhere).  Windows: backslashes and a trailing backslash, as GetDiskFreeSpaceExW requires for a UNC
// folder (\\server\share\dir\) and gives a drive root (C:\); empty for a bare file name (the current folder).
std::string session_free_space_dir(const std::string& path, bool windows_rules);

// ---- Append segments and chained reads (base session file + delta segments) ----

// Per-layer K/V metadata (no buffers): what a segment writer uses to compute unchanged prefixes, and what an
// O(1)-RAM inspect reports.
struct SessionKvMeta {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    std::array<uint64_t, 5> sizes{};           // k, v, k_scale, v_scale, pooled
    std::array<uint64_t, 5> patch_offsets{};   // segment only: byte offset patched per part (0 for base files)
};

// Per-checkpoint identity and chain origin (no running-state buffers).  Used for checkpoint deduplication in
// segment v2 (referencing unchanged checkpoints stored in base or an earlier segment) and O(1)-RAM inspection.
struct SessionCheckpointMeta {
    bool is_ref = false;         // segment v2 inspect: true when stored as a reference rather than inline data
    uint32_t source_seq = 0;     // 0 = base file, 1..N = segment seq holding the inline checkpoint bytes
    uint32_t source_index = 0;   // 0-based index within source_seq's checkpoint array
    uint64_t token_count = 0;    // checkpoint.ids.size()
    uint64_t content_hash = 0;   // session_checkpoint_hash(checkpoint): XXH64 of (ids, imgs, gdn, ple, tails, dead, block_pos)
    uint64_t state_bytes = 0;    // total bytes of ids + imgs + 5 running-state vectors (0 when unresolved ref)
    uint64_t used = 0;           // checkpoint LRU stamp
};

// Lightweight summary of a base session file or segment file (no K/V buffers or running-state payloads).
struct SessionFileSummary {
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = false;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0;
#endif
    uint64_t payload_hash = 0;         // trailer payload checksum (parent_hash for the next segment)
    uint64_t parent_hash = 0;          // segment only: previous file's payload_hash (0 for a base file)
    uint32_t seq = 0;                  // 0 for a base file; 1, 2, ... for segments
    uint32_t seg_version = 0;          // 0 for a base file; 1 (Part-2 inline-only) or 2 (Part-3 checkpoint refs)
    uint64_t base_tokens = 0;          // segment only: live token count of the state this segment extends
    uint64_t file_bytes = 0;
    uint64_t state_bytes = 0;          // total bytes of live + inline checkpoint ids/imgs/state payloads
    uint64_t live_state_bytes = 0;     // bytes of live ids/imgs/state payloads alone
    ConversationCheckpoint live;       // ids and imgs only
    std::vector<ConversationCheckpoint> checkpoints;   // ids and imgs only (empty ids/imgs for unresolved v2 refs)
    std::vector<SessionCheckpointMeta> checkpoint_meta;
    std::vector<SessionKvMeta> kv;
};

// Per-layer, per-part byte offset where an append segment starts patching: bytes [0, patch_offsets[p]) come from
// the previous chain, and bytes [patch_offsets[p], new_size[p]) are written in this segment.
struct SessionKvPatchPlan {
    std::array<size_t, 5> patch_offsets{};
};

// Canonical 64-bit XXH64 hash of a checkpoint's content (ids, imgs, gdn, ple, tails, dead, block_pos — everything
// serialized except the LRU stamp `used`).  Matches the exact wire byte stream hashed during O(1)-RAM inspect.
uint64_t session_checkpoint_hash(const ConversationCheckpoint& c);
// In-memory payload byte count of a checkpoint (ids + imgs + 5 state vectors), matching inspect state_bytes.
uint64_t session_checkpoint_state_bytes(const ConversationCheckpoint& c);

// Plans checkpoint deduplication for `next_checkpoints` against the predecessor chain's `prev_checkpoints` (ids/imgs
// stubs) and `prev_meta` (origin + content_hash).  Uses precomputed `next_hashes` when supplied (must match
// `next_checkpoints.size()`), otherwise computes `session_checkpoint_hash` once per checkpoint.  Outputs `plan_out`
// (size == next_checkpoints.size()) with `is_ref = true` whenever a predecessor checkpoint has identical ids, imgs,
// and content_hash; otherwise `is_ref = false` with `source_seq = next_seq`, `source_index = k`.
void session_checkpoint_plan(const std::vector<ConversationCheckpoint>& prev_checkpoints,
                             const std::vector<SessionCheckpointMeta>& prev_meta,
                             uint32_t next_seq,
                             const std::vector<ConversationCheckpoint>& next_checkpoints,
                             std::vector<SessionCheckpointMeta>& plan_out,
                             const std::vector<uint64_t>* next_hashes = nullptr);

// Extracts per-layer K/V metadata from an in-memory conversation or a list of direct K/V sources.
std::vector<SessionKvMeta> session_kv_meta_of(const SavedConversation& image);
std::vector<SessionKvMeta> session_kv_meta_of(const std::vector<SessionKvSource>& sources);

// Computes patch offsets for extending a snapshot of `prev_tokens` and `prev_kv` to `next` (or `sources` of
// `next_tokens`).  Handles standard paged K/V formats, draft layers (rewriting the last cell when exact-aligned),
// and KVarN formats (sealed 128-token groups; the partly filled last group and stage tail are rewritten).
// Returns false when the target is not a compatible strictly-longer K/V extension (caller writes a full file instead).
bool session_segment_plan(uint64_t prev_tokens, const std::vector<SessionKvMeta>& prev_kv,
                          const SavedConversation& next, std::vector<SessionKvPatchPlan>& plan);
bool session_segment_plan(uint64_t prev_tokens, const std::vector<SessionKvMeta>& prev_kv,
                          uint64_t next_tokens, const std::vector<SessionKvSource>& sources,
                          std::vector<SessionKvPatchPlan>& plan);

// Exact on-disk byte size of the append segment session_segment_write would produce, or 0 if invalid/overflow.
// When `ckpt_plan` is supplied, checkpoints marked `is_ref` are counted as 33-byte references instead of full data.
uint64_t session_segment_size(const SavedConversation& image, const std::vector<SessionKvPatchPlan>& plan,
                              const std::vector<SessionCheckpointMeta>* ckpt_plan = nullptr);
uint64_t session_segment_size(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                              const std::vector<SessionKvPatchPlan>& plan,
                              const std::vector<SessionCheckpointMeta>* ckpt_plan = nullptr);

// Writes a delta segment file (v2) atomically (temporary file beside `path`, flush, rename; same guarantees as
// session_file_write).  `parent_hash` binds the segment to its predecessor's payload checksum; `seq` is 1-based.
// When `ckpt_plan` is supplied, checkpoints marked `is_ref` are written as compact references to their inline origin
// instead of rewriting their running-state payloads.
// The `SessionKvSource` overload reads ONLY bytes [patch_offsets[part], sizes[part]) from each source, never
// transferring the unchanged prefix from the GPU.
bool session_segment_write(const std::string& path, const SavedConversation& image,
                           const std::vector<SessionKvPatchPlan>& plan, const SessionFileIdentity& id,
                           uint64_t parent_hash, uint32_t seq, uint64_t base_tokens,
                           size_t& bytes, std::string& error,
                           const SessionWriteOptions& options = {}, SessionStatus* status = nullptr,
                           const std::vector<SessionCheckpointMeta>* ckpt_plan = nullptr);
bool session_segment_write(const std::string& path, const SavedConversation& meta,
                           const std::vector<SessionKvSource>& sources,
                           const std::vector<SessionKvPatchPlan>& plan, const SessionFileIdentity& id,
                           uint64_t parent_hash, uint32_t seq, uint64_t base_tokens,
                           size_t& bytes, std::string& error,
                           const SessionWriteOptions& options = {}, SessionStatus* status = nullptr,
                           const std::vector<SessionCheckpointMeta>* ckpt_plan = nullptr);

// Validates a base session file in O(1) RAM (no K/V buffers or state payloads allocated).
// When `verify_payload` is false, checks only header, identity, size, and trailer end marker/hash (80 bytes I/O;
// `live`, `checkpoints`, and `kv` are not populated).  When true, streams and hashes the whole payload and populates
// `summary` completely (including `checkpoint_meta` with `source_seq = 0`).
bool session_file_inspect(const std::string& path, const SessionFileIdentity& id, SessionFileSummary& summary,
                          std::string& error, bool verify_payload = true,
                          const SessionReadLimits& limits = {}, SessionStatus* status = nullptr);

// Validates a segment file (v1 or v2) in O(1) RAM (header, identity, `expected_parent_hash` when non-zero,
// `expected_seq` when non-zero, size, structure, limits, full payload checksum, end marker) and populates `summary`.
bool session_segment_inspect(const std::string& path, const SessionFileIdentity& id,
                             uint64_t expected_parent_hash, uint32_t expected_seq,
                             SessionFileSummary& summary, std::string& error,
                             const SessionReadLimits& limits = {}, SessionStatus* status = nullptr);

// Validates that segment summary `cur` is a compatible continuation of `prev` (matching geometry, layer range, cvec,
// loop_key, token/image prefix consistency, and non-shrinking K/V layout).
bool session_summary_continues(const SessionFileSummary& prev, const SessionFileSummary& cur, std::string& error);

struct SessionChainReadOptions {
    // When true, a missing, torn, or damaged segment stops chain playback at the previous valid segment (or the base
    // file if segment 1 is damaged) instead of failing the read.
    bool allow_tail_rollback = false;
};

struct SessionChainReadResult {
    size_t bytes = 0;            // total bytes read across base and all applied segments
    size_t used_segments = 0;    // count of segments applied (<= segment_paths.size())
    uint64_t tail_hash = 0;      // payload checksum of the last applied file
    std::vector<SessionKvMeta> kv;   // final per-layer K/V metadata (populated even when streamed via on_kv_layer)
    std::vector<SessionCheckpointMeta> checkpoint_meta;   // resolved origin/hash metadata for the final checkpoints
#ifdef STRATA_WITH_LOOP
    // Under STRATA_WITH_LOOP: final loop_key of the chain.  When used_segments == 0, format v1 stores loop_key at
    // the end of the base payload after all K/V layers, so callers of session_chain_read_layers should read loop_key
    // from this field after the call returns true.
    uint64_t loop_key = 0;
#endif
};

// Layer-by-layer read of a base session file plus zero or more chained segment files.
// Verifies all segments in O(1) RAM first (so a torn/damaged last segment is ignored before any callback runs when
// `chain_opt.allow_tail_rollback` is set), calls `on_meta(meta, layer_count)` with everything except K/V, then calls
// `on_layer(L, kv)` in order for L = 0 .. layer_count - 1 with each layer complete across base and all applied
// segments.  Peak RAM stays about one layer plus metadata and small I/O buffers.  Verifies the base file's full
// payload checksum and end marker before returning true.  If `on_meta` or `on_layer` returns false (caller
// cancellation), returns false with `status->error == SessionError::none`.
bool session_chain_read_layers(
    const std::string& base_path,
    const std::vector<std::string>& segment_paths,
    const SessionFileIdentity& id,
    const std::function<bool(SavedConversation&& meta, size_t layer_count)>& on_meta,
    const std::function<bool(size_t layer_index, ConversationKv&& kv)>& on_layer,
    std::string& error,
    const SessionReadLimits& limits = {},
    const SessionChainReadOptions& chain_opt = {},
    SessionChainReadResult* result = nullptr,
    SessionStatus* status = nullptr);

// Reads a base session file plus zero or more chained segments into `image`.
// When `limits.on_kv_layer` is set, assembles each layer from base + all valid segments and passes it to
// `limits.on_kv_layer` one layer at a time (skipping `limits.admit`, freeing each layer right after the callback,
// leaving `image.kv` as `layer_count` empty entries — matching session_file_read's streamed contract with peak RAM
// about one layer).  Otherwise collects all layers into `image.kv`.  On failure `image` is unchanged.
bool session_chain_read(
    const std::string& base_path,
    const std::vector<std::string>& segment_paths,
    const SessionFileIdentity& id,
    SavedConversation& image,
    std::string& error,
    const SessionReadLimits& limits = {},
    const SessionChainReadOptions& chain_opt = {},
    SessionChainReadResult* result = nullptr,
    SessionStatus* status = nullptr);

} // namespace strata::core
