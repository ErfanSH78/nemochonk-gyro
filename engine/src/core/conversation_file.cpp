#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif

// Session files (format v1, and v3 when a layer split is in use) store integers and floats as this machine holds
// them in memory; they are defined as little-endian with IEEE-754 floats, so a build where that is not the memory
// layout is refused rather than writing another format.
static_assert(std::endian::native == std::endian::little, "session files (v1/v3) are little-endian only");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "session files (v1/v3) need IEEE-754 floats");

namespace strata::core {
namespace {
constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
constexpr char kEnd[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x01'};
  constexpr char kSegMagic[8] = {'S', 'T', 'R', 'S', 'E', 'G', 'M', '\x01'};
  constexpr char kSegEnd[8] = {'S', 'T', 'R', 'S', 'E', 'G', 'E', '\x01'};
  constexpr uint32_t kVersion = 1, kSegVersionV1 = 1, kSegVersionV2 = 2;
  constexpr uint32_t kVersionStages = 3;   // a file that carries stage_images (a multi-GPU split); v2 is reserved for #2247's state codec
constexpr size_t kHeader = 64, kTrailer = 16;
constexpr size_t kCkptRefBytes = 1 + 4 + 4 + 8 + 8 + 8;   // kind(u8) + source_seq(u32) + source_index(u32) + token_count(u64) + content_hash(u64) + used(u64)

// Progress for a transfer: one report after every block that was handed to (or read from) the OS, whatever its size
// - the last, partial block included - so a small file reports too, and each report follows real movement.
class Ticker {
public:
    explicit Ticker(const SessionProgress& fn) : fn_(fn) {}
    void operator()(uint64_t done, uint64_t total) { if (fn_) fn_(done, total); }
private:
    SessionProgress fn_;
};

SessionError errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return SessionError::storage;
        case ENOMEM: return SessionError::memory;
        default: return SessionError::io;
    }
}

constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * P2, 31) * P1; }
uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ---- file I/O in aligned 16 MiB blocks.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20, kBaseChainBlock = 4u << 20;
#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block(size_t n = kBlock) { return Aligned(static_cast<uint8_t*>(_aligned_malloc(n, kAlign))); }
#else
struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block(size_t n = kBlock) { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, n))); }
#endif
size_t chain_buf_size(uint64_t file_bytes, size_t max_buf = 1u << 20) {
    const uint64_t cap = std::min<uint64_t>(file_bytes, max_buf);
    const size_t rounded = (size_t) ((cap + kAlign - 1) / kAlign * kAlign);
    return std::max<size_t>(kAlign * 16, std::min<size_t>(max_buf, rounded));
}

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    dir = cut == std::string::npos ? std::string() : path.substr(0, cut == 0 ? 1 : cut);
    leaf = cut == std::string::npos ? path : path.substr(cut + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size, bool sequential = true) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        const DWORD flags = FILE_FLAG_OPEN_REPARSE_POINT | (sequential ? FILE_FLAG_SEQUENTIAL_SCAN : 0u);
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD c_ = GetLastError();
            missing_ = c_ == ERROR_FILE_NOT_FOUND || c_ == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(c_);
            error_ = last_error(c_);
            return false;
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { refused_ = true; error_ = "a link or reparse point, not a file"; return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            return false;
        }
        if (info.nNumberOfLinks != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            wide(temp_name(leaf_), name);
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            if (GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        if (MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    ~Publisher() { if (own_) DeleteFileW(temp_.c_str()); }   // only the temporary file this call created
private:
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), readable by its owner only
    bool create_new(int dirfd, const std::string& name) {
        fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size, bool sequential = true) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
        if (fd_ < 0) {
            missing_ = errno == ENOENT || errno == ENOTDIR;
            refused_ = errno == ELOOP;
            kind_ = errno_kind(errno);
            error_ = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { refused_ = true; error_ = "not a regular file"; return false; }
        if (st.st_nlink != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        if (sequential) try_direct();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { missing_ = errno == ENOENT; kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { error_ = "not a regular file"; return false; }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    bool direct() const { return direct_; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) { kind_ = w < 0 ? errno_kind(errno) : SessionError::io; error_ = w < 0 ? std::strerror(errno) : "short write"; return false; }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        while (n) {
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { kind_ = r < 0 ? errno_kind(errno) : SessionError::io; error_ = r < 0 ? std::strerror(errno) : "file ends early"; return false; }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (::ftruncate(fd_, (off_t) n) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool sync() {
        if (::fsync(fd_) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
        fd_ = -1;
#if defined(__APPLE__) && defined(F_NOCACHE) && defined(STRATA_Q4_LITE)
        direct_ = nocache_ = false;
#endif
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
#if defined(__APPLE__) && defined(F_NOCACHE) && defined(STRATA_Q4_LITE)
        // #11858: F_NOCACHE keeps macOS session spill writes and reads out of the unified buffer cache
        // without direct-I/O alignment padding; STRATA_SESSION_BUFFERED=1 disables it.
        if (buffered_forced()) return;
        if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
            nocache_ = true;
            return;
        }
        if (O_DIRECT == 0) return;
#else
        if (O_DIRECT == 0 || buffered_forced()) return;
#endif
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }
    int fd_ = -1;
    bool direct_ = false, missing_ = false, refused_ = false;
#if defined(__APPLE__) && defined(F_NOCACHE) && defined(STRATA_Q4_LITE)
    bool nocache_ = false;
#endif
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            kind_ = errno_kind(errno);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(errno);
            return false;
        }
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (errno != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, SessionStatus& st, const std::function<int(const char*)>* fault) {
        int e = injected(fault, "rename");
        if (e || ::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            if (!e) e = errno;
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        st.published = true;   // the new file is at its name now: a failure below cannot bring the old one back
        if (!durable) return true;
        e = injected(fault, "dir_flush");
        if (!e && ::fsync(dirfd_) != 0) e = errno;
        if (e == EINVAL) { st.dir_flush_unsupported = true; return true; }   // this filesystem cannot flush a folder
        if (e) {
            error = std::string("flushing the directory: ") + std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        return true;
    }
    SessionError kind() const { return kind_; }
    ~Publisher() {
        if (own_) ::unlinkat(dirfd_, temp_.c_str(), 0);   // only the temporary file this call created
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    int dirfd_ = -1;
    std::string leaf_, temp_;
    bool own_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    if (::statvfs(session_free_space_dir(path, false).c_str(), &s) != 0) return false;
    out = (uint64_t) s.f_bavail * (uint64_t) s.f_frsize;
    return true;
}
#endif

class FileSink {
public:
    explicit FileSink(RawFile& f, size_t block_size = kBlock) : buf_(aligned_block(block_size)), f_(f), cap_(block_size) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) { room = cap_ - used_; return buf_.get() + used_; }
    bool commit(size_t n) { used_ += n; total_ += n; return used_ < cap_ || drain(); }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        if (fault_) { f_.close(); return false; }
        bool ok = true;
        if (used_ && write_fault) {
            fail_with(write_fault);
            ok = false;
        }
        const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
        if (ok) {
            std::memset(buf_.get() + used_, 0, padded - used_);
            ok = f_.write_all(buf_.get(), padded);
        }
        if (ok && used_ && progress) (*progress)(total_, expected);   // the last, partial block
        ok = ok && (padded == used_ || f_.truncate(total_));
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    uint64_t expected = 0;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
private:
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    size_t cap_ = kBlock;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

class FileSource {
public:
    explicit FileSource(RawFile& f, size_t block_size = kBlock) : buf_(aligned_block(block_size)), f_(f), cap_(block_size) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const { return buf_ ? f_.error() : std::string("out of memory for the read buffer"); }
    SessionError kind() const { return buf_ ? f_.kind() : SessionError::memory; }
    uint64_t total_read() const { return total_; }
    bool read(void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            std::memcpy(d, buf_.get() + at_, c);
            at_ += c; d += c; n -= c;
        }
        return true;
    }
    std::optional<Ticker> progress;
    uint64_t expected = 0;
private:
    bool fill() {
        at_ = have_ = 0;
        while (have_ < cap_) {
            const long long r = f_.read_some(buf_.get() + have_, cap_ - have_);
            if (r < 0) return false;
            if (r == 0) break;
            have_ += (size_t) r;
            if (f_.direct() && have_ % kAlign) break;   // short aligned read: end of file
        }
        const uint64_t before = total_;
        total_ += have_;
        if (progress && total_ > before) (*progress)(total_, expected);
        return have_ > 0;
    }
    Aligned buf_;
    RawFile& f_;
    size_t cap_ = kBlock;
    size_t at_ = 0, have_ = 0;
    uint64_t total_ = 0;
};

// ---- serialization: the same walk counts (f == nullptr) and writes
struct Out {
    FileSink* f = nullptr;
    SessionHasher* hash = nullptr;
    uint64_t n = 0;
    bool ok = true, overflow = false;
    void count(uint64_t c) {
        if (c > UINT64_MAX - n) { overflow = true; ok = false; return; }
        n += c;
    }
    void raw(const void* p, size_t c) {
        count(c);
        if (!f || !ok || !c) return;
        if (hash) hash->update(p, c);
        ok = f->write(p, c);
    }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    template<class T> void vec(const std::vector<T>& v) { u64(v.size()); raw(v.data(), v.size() * sizeof(T)); }
    void buffer(const ConversationBuffer& b) {
        u64(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) { raw(p, c); return ok; });
    }
    void buffer_slice(const ConversationBuffer& b, size_t offset, size_t len) {
        if (!len) return;
        if (!f) { count(len); return; }
        b.visit(offset, len, [&](const uint8_t* p, size_t c, size_t) { raw(p, c); return ok; });
    }
    // a K/V part slice [offset, offset + len) pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source_slice(const SessionKvSource& s, size_t part, size_t offset, size_t len) {
        if (!len) return;
        if (!f) { count(len); return; }
        for (size_t done = 0; done < len && ok;) {
            size_t room = 0;
            uint8_t* d = f->span(room);
            const size_t c = std::min(room, len - done);
            if (!s.read || !s.read(part, offset + done, d, c)) {
                ok = false;
                read_failed = true;
                if (s.error) read_error = s.error();
                return;
            }
            if (hash) hash->update(d, c);
            count(c);
            ok = ok && f->commit(c);
            done += c;
        }
    }
    // a K/V part pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source(const SessionKvSource& s, size_t part) {
        const size_t size = s.sizes[part];
        u64(size);
        source_slice(s, part, 0, size);
    }
    bool read_failed = false;
    std::string read_error;
};

void put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                   int64_t pooled_rows, int64_t idx_dim) {
    for (int64_t v : {int64_t(format), cells, heads, head_dim, page_size, pooled_rows, idx_dim}) o.i64(v);
}

void put_checkpoint(Out& o, const ConversationCheckpoint& c) {
    o.vec(c.ids);
    o.u64(c.imgs.size());
    for (const auto& k : c.imgs) { o.i64(k.start); o.u64(k.hash); }
    o.vec(ckpt_gdn(c)); o.vec(ckpt_ple(c)); o.vec(ckpt_tails(c)); o.vec(ckpt_dead(c)); o.vec(ckpt_block_pos(c));
    o.u64(c.used);
}

// One stage block: geometry, layer range, cvec, the live state, the checkpoint chain, and the K/V.  `sources`
// supplies this stage's K/V as streamed sources; when null the K/V is taken from s.kv (the captured image).
void put_stage(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources = nullptr) {
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_checkpoint(o, c);
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
#endif
    if (sources) {
        o.u64(sources->size());
        for (const auto& k : *sources) {
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t part = 0; part < 5; ++part) o.source(k, part);
        }
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
        return;
    }
    o.u64(s.kv.size());
    for (const auto& k : s.kv) {
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        o.buffer(k.k); o.buffer(k.v); o.buffer(k.k_scale); o.buffer(k.v_scale); o.buffer(k.pooled);
    }
#ifdef STRATA_WITH_LOOP
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
}

// The whole payload: stage 0, then - only when a split is present - the count of later stages and each stage block.
// `kv_stages` (optional) supplies the K/V per stage: kv_stages[0] for stage 0, kv_stages[k+1] for stage_images[k].
// With no stage_images this is byte-for-byte the format-v1 payload.
void put_payload(Out& o, const SavedConversation& s,
                 const std::vector<std::vector<SessionKvSource>>* kv_stages = nullptr) {
    put_stage(o, s, kv_stages ? &(*kv_stages)[0] : nullptr);
    if (s.stage_images.empty()) return;
    o.u64(s.stage_images.size());
    for (size_t k = 0; k < s.stage_images.size(); ++k)
        put_stage(o, s.stage_images[k], kv_stages ? &(*kv_stages)[k + 1] : nullptr);
}

// ---- parsing: every count is checked against the bytes left and the caller's limits before anything is allocated
struct In {
    FileSource* f;
    SessionHasher hash;
    uint64_t left;
    std::string& error;
    const SessionReadLimits& limits;
    SessionError kind = SessionError::invalid;
    bool limit_exceeded = false;
    size_t kv_layer = 0;
    SessionHasher* sub_hash = nullptr;
    // active stage's running-state and per-K/V-layer bounds; null means stage 0's (the top-level limits).  A later
    // stage sets these to its SessionStageLimits before reading its block.
    const std::array<uint64_t, 5>* state_bytes = nullptr;
    const std::vector<std::array<uint64_t, 5>>* kv_bytes = nullptr;
    bool fail(const std::string& m) { if (error.empty()) error = "session file: " + m; return false; }
    bool raw(void* p, size_t c) {
        if (c > left) return fail("payload ends early");
        if (c && !f->read(p, c)) { kind = f->kind(); return fail("read error: " + f->error()); }
        hash.update(p, c);
        if (sub_hash) sub_hash->update(p, c);
        left -= c;
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    // `elem`: the fewest file bytes one element takes; `limit`: the most elements the caller accepts
    bool count(uint64_t& n, size_t elem, uint64_t limit = UINT64_MAX) {
        if (!u64(n)) return false;
        if (elem && n > left / elem) return fail("element count exceeds the payload");
        if (n > limit) {
            limit_exceeded = true;
            return fail("element count " + std::to_string(n) + " exceeds this engine's limit " +
                        std::to_string(limit));
        }
        if (n > (uint64_t) std::numeric_limits<size_t>::max() / (elem ? elem : 1)) return fail("element count too large");
        return true;
    }
    template<class T> bool vec(std::vector<T>& v, uint64_t limit = UINT64_MAX) {
        uint64_t n = 0;
        if (!count(n, sizeof(T), limit)) return false;
        v.resize((size_t) n);
        return raw(v.data(), (size_t) n * sizeof(T));
    }
    bool buffer(ConversationBuffer& b, size_t part) {
        uint64_t n = 0;
        const auto& kvb = kv_bytes ? *kv_bytes : limits.max_kv_bytes;
        const uint64_t limit = kv_layer < kvb.size() ? kvb[kv_layer][part] : UINT64_MAX;
        if (!count(n, 1, limit)) return false;
        b = {};
#if defined(STRATA_Q4_LITE)
        // raw fills each segment before hashing it. A failed read discards the private image.
        b.resize_for_overwrite((size_t) n);
#else
        b.resize((size_t) n);
#endif
        return b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
    bool buffer_into(ConversationBuffer& b, size_t offset, size_t len) {
        if (!len) return true;
        return b.visit(offset, len, [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
    bool skip(uint64_t n) {
        if (n > left) return fail("payload ends early");
        uint8_t scratch[65536];
        while (n) {
            const size_t c = (size_t) std::min<uint64_t>(n, sizeof scratch);
            if (!raw(scratch, c)) return false;
            n -= c;
        }
        return true;
    }
};

bool get_checkpoint_stub(In& in, ConversationCheckpoint& c, uint64_t* state_bytes_acc = nullptr,
                         uint64_t* content_hash_out = nullptr) {
    SessionHasher ck_hash(0);
    SessionHasher* prev_sub = in.sub_hash;
    struct SubRestore { In& in; SessionHasher* prev; ~SubRestore() { in.sub_hash = prev; } } restore{in, prev_sub};
    if (content_hash_out) in.sub_hash = &ck_hash;
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens)) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    auto acc = [&](uint64_t v) {
        if (state_bytes_acc) *state_bytes_acc = *state_bytes_acc > UINT64_MAX - v ? UINT64_MAX : *state_bytes_acc + v;
    };
    acc((uint64_t) c.ids.size() * sizeof(int32_t));
    acc((uint64_t) c.imgs.size() * sizeof(ConversationImageKey));
    const auto& m = in.limits.max_state_bytes;
    for (size_t i = 0; i < 5; ++i) {
        uint64_t sz = 0;
        if (!in.count(sz, 1, m[i]) || !in.skip(sz)) return false;
        acc(sz);
    }
    in.sub_hash = prev_sub;   // hash covers everything except `used`
    if (content_hash_out) *content_hash_out = ck_hash.digest();
    return in.u64(c.used);
}

bool skip_checkpoint(In& in) {
    uint64_t n = 0;
    if (!in.count(n, sizeof(int32_t), in.limits.max_tokens) || !in.skip(n * sizeof(int32_t))) return false;
    if (!in.count(n, 16, in.limits.max_tokens) || !in.skip(n * 16)) return false;
    const auto& m = in.limits.max_state_bytes;
    for (size_t i = 0; i < 5; ++i) {
        uint64_t sz = 0;
        if (!in.count(sz, 1, m[i]) || !in.skip(sz)) return false;
    }
    uint64_t used = 0;
    return in.u64(used);
}

bool get_checkpoint(In& in, ConversationCheckpoint& c, uint64_t* content_hash_out = nullptr) {
    SessionHasher ck_hash(0);
    SessionHasher* prev_sub = in.sub_hash;
    struct SubRestore { In& in; SessionHasher* prev; ~SubRestore() { in.sub_hash = prev; } } restore{in, prev_sub};
    if (content_hash_out) in.sub_hash = &ck_hash;
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens)) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    const auto& m = in.state_bytes ? *in.state_bytes : in.limits.max_state_bytes;   // byte arrays: element and byte counts are the same
    c.shared_payload.reset();
    const bool ok = in.vec(c.gdn, m[0]) && in.vec(c.ple, m[1]) && in.vec(c.tails, m[2]) && in.vec(c.dead, m[3]) &&
                    in.vec(c.block_pos, m[4]);
    in.sub_hash = prev_sub;   // hash covers everything except `used`
    if (!ok) return false;
    if (content_hash_out) *content_hash_out = ck_hash.digest();
    return in.u64(c.used);
}

bool read_ckpt_ref(In& in, uint32_t cur_seq, SessionCheckpointMeta& out) {
    uint32_t sseq = 0, sidx = 0;
    uint64_t toks = 0, chash = 0, used = 0;
    if (!in.raw(&sseq, 4) || !in.raw(&sidx, 4) || !in.u64(toks) || !in.u64(chash) || !in.u64(used)) return false;
    if (sseq >= cur_seq) return in.fail("checkpoint reference source_seq out of range");
    if (toks > in.limits.max_tokens) {
        in.limit_exceeded = true;
        return in.fail("checkpoint reference token count exceeds limit");
    }
    out = {};
    out.is_ref = true;
    out.source_seq = sseq;
    out.source_index = sidx;
    out.token_count = toks;
    out.content_hash = chash;
    out.state_bytes = 0;
    out.used = used;
    return true;
}

// Reads one stage block.  The caller has set in.state_bytes / in.kv_bytes to this stage's bounds (null = stage 0's
// top-level limits).  `want_range` (if non-null) is this stage's expected [lo, hi); `kv_layers` bounds its K/V count.
bool get_stage(In& in, SavedConversation& s, const std::pair<int64_t, int64_t>* want_range, uint64_t kv_layers) {
    for (auto& g : s.geometry) if (!in.i64(g)) return false;
    // checked before any state array is read: a file of another geometry allocates nothing
    if (in.limits.geometry && *in.limits.geometry != s.geometry) {
        in.limit_exceeded = true;
        return in.fail("saved with another model geometry than this runtime's");
    }
    uint64_t cvec = 0;
    if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec)) return false;
    const std::pair<int64_t, int64_t>* range = want_range ? want_range : (in.limits.layer_range ? &*in.limits.layer_range : nullptr);
    if (range && (range->first != s.layer_lo || range->second != s.layer_hi)) {
        if (!want_range) in.limit_exceeded = true;
        return in.fail("saved with another layer range than this runtime's");
        return in.fail("saved with another layer range than this runtime's");
    }
    if (cvec > 1) return in.fail("invalid cvec flag");
    s.cvec = cvec == 1;
    if (!get_checkpoint(in, s.live)) return false;
    uint64_t n = 0;
    // a checkpoint carrying the conversation's ids and at least one image is at least 72 bytes (the same bound the
    // checkpoint count guard below uses); a K/V layer at least 7 + 5 = 96.  An empty checkpoint is 64, but a saved
    // stage always carries the conversation's ids, so 72 is the bound that holds for every file the writer produces.
    if (!in.count(n, 72, in.limits.max_checkpoints)) return false;
    s.checkpoints.resize((size_t) n);
    for (auto& c : s.checkpoints) if (!get_checkpoint(in, c)) return false;
    if (!in.count(n, 96, kv_layers)) return false;
    s.kv.resize((size_t) n);
    for (auto& k : s.kv) {
        in.kv_layer = (size_t) (&k - s.kv.data());
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(k.cells) || !in.i64(k.heads) || !in.i64(k.head_dim) ||
            !in.i64(k.page_size) || !in.i64(k.pooled_rows) || !in.i64(k.idx_dim)) return false;
        if (format < INT32_MIN || format > INT32_MAX) return in.fail("invalid K/V format");
        k.format = (int) format;
        if (!in.buffer(k.k, 0) || !in.buffer(k.v, 1) || !in.buffer(k.k_scale, 2) || !in.buffer(k.v_scale, 3) ||
            !in.buffer(k.pooled, 4)) return false;
        if (in.limits.on_kv_layer) {   // streamed: the layer goes to the caller now and its memory back at once
            std::string why;
            if (!in.limits.on_kv_layer(s, in.kv_layer, k, why))
                return in.fail("K/V layer " + std::to_string(in.kv_layer) + " refused: " + why);
            k = ConversationKv{};
        }
    }
#ifdef STRATA_WITH_LOOP
    s.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return false;
        if (magic != 0x4c4f4f504b455931ull) return in.fail("invalid trailing payload bytes");
        s.loop_key = lk;
    }
#endif
    return true;
}

bool get_payload(In& in, SavedConversation& s, uint32_t version) {
    // stage 0 is bounded by the top-level limits
    const auto* want0 = in.limits.layer_range ? &*in.limits.layer_range : nullptr;
    if (!get_stage(in, s, want0, in.limits.max_kv_layers)) return false;
    if (version < kVersionStages) return true;   // format v1: no stage section, stage_images stays empty
    uint64_t n = 0;
    // a stage block is at least 18*8 geometry + 3*8 range/cvec + a live checkpoint + 8 empty checkpoint list + 8
    // empty K/V list.  The live checkpoint is 64 bytes empty, +4 per id, +16 per image: a saved stage always carries
    // the conversation's ids, but its image list may be empty, so the true floor is below 256.  The 256 is a
    // conservative bound that over-counts such a block: it can refuse a file the writer produced, never admit a
    // short one (a real engine stage is far larger).
    if (!in.count(n, 256, in.limits.max_stages)) return false;
    s.stage_images.resize((size_t) n);
    for (size_t k = 0; k < (size_t) n; ++k) {
        const bool bounded = k < in.limits.stage_limits.size();
        const SessionReadLimits::SessionStageLimits* sl = bounded ? &in.limits.stage_limits[k] : nullptr;
        in.state_bytes = sl ? &sl->max_state_bytes : nullptr;
        in.kv_bytes = sl ? &sl->max_kv_bytes : nullptr;
        const uint64_t kv_layers = sl ? sl->max_kv_bytes.size() : UINT64_MAX;
        if (!get_stage(in, s.stage_images[k], sl ? &sl->layer_range : nullptr, kv_layers)) return false;
    }
    return true;
}

// put_checkpoint has no room for stage_parts, and a stage image is written by put_stage like stage 0, so a
// checkpoint carrying split parts anywhere in the payload - top level or in a later stage - cannot round-trip.
bool has_stage_parts(const SavedConversation& s) {
    if (!s.live.stage_parts.empty()) return true;
    for (const auto& c : s.checkpoints) if (!c.stage_parts.empty()) return true;
    for (const auto& st : s.stage_images) if (has_stage_parts(st)) return true;
    return false;
}

// header v1/v3, little-endian: magic[8] version:u32 header_size:u32 model:u64 config:u64 payload:u64 reserved:u64[2]
// header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
void header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload, uint32_t version) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, kMagic, 8);
    const uint32_t size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}
} // namespace

SessionHasher::SessionHasher(uint64_t seed)
    : lane_{seed + P1 + P2, seed + P2, seed, seed - P1}, pending_{} {}

void SessionHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + 8 * i));
}

void SessionHasher::update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (npending_) {
        const size_t take = std::min(n, sizeof pending_ - npending_);
        std::memcpy(pending_ + npending_, p, take);
        npending_ += take; p += take; n -= take;
        if (npending_ < sizeof pending_) return;
        block(pending_);
        npending_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    if (n) std::memcpy(pending_, p, n);
    npending_ = n;
}

uint64_t SessionHasher::digest() const {
    uint64_t h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
    for (uint64_t l : lane_) { h ^= round1(0, l); h = h * P1 + P4; }
    h += total_;
    size_t i = 0;
    for (; i + 8 <= npending_; i += 8) { h ^= round1(0, load64(pending_ + i)); h = rotl(h, 27) * P1 + P4; }
    for (; i < npending_; ++i) { h ^= pending_[i] * P5; h = rotl(h, 11) * P1; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

uint64_t session_hash64(const void* data, size_t n, uint64_t seed) {
    SessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) {
    const uint64_t tn = tag.size();
    hash_.update(&tn, 8);
    hash_.update(tag.data(), tag.size());
    hash_.update(&type, 1);
    hash_.update(&n, 8);
    if (n) hash_.update(data, (size_t) n);
}
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    field(tag, 'f', &bits, 8);
}
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

uint64_t session_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x434f4e4649473031ull);   // "CONFIG01"
    b.str("engine", c.engine_version);
    b.str("backend", c.backend);
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
    return b.digest();
}

const char* session_error_name(SessionError e) {
    switch (e) {
        case SessionError::none: return "none";
        case SessionError::invalid: return "invalid";
        case SessionError::storage: return "storage";
        case SessionError::memory: return "memory";
        case SessionError::io: return "io";
    }
    return "io";
}

std::string session_free_space_dir(const std::string& path, bool windows_rules) {
    if (!windows_rules) {
        const size_t cut = path.find_last_of('/');
        if (cut == std::string::npos) return ".";
        return path.substr(0, cut == 0 ? 1 : cut);
    }
    std::string p = path;
    for (char& c : p) if (c == '/') c = '\\';
    const size_t cut = p.find_last_of('\\');
    if (cut == std::string::npos) {
        // "C:chat.bin" (drive-relative): the drive root answers for the same volume
        if (p.size() >= 2 && p[1] == ':') return p.substr(0, 2) + "\\";
        return std::string();   // the current folder
    }
    return p.substr(0, cut + 1);   // with its trailing backslash: "\\server\share\dir\", "C:\"
}

std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) {
    std::vector<SessionModelFile> f;
    for (size_t i = 0; i < in.native_shards.size(); ++i) f.push_back({"native shard " + std::to_string(i), in.native_shards[i]});
    for (size_t i = 0; i < in.native_dense.size(); ++i) f.push_back({"native dense " + std::to_string(i), in.native_dense[i]});
    for (size_t i = 0; i < in.native_head.size(); ++i) f.push_back({"native head " + std::to_string(i), in.native_head[i]});
    if (!in.embedding.empty()) f.push_back({"embedding", in.embedding});
    if (!in.ple.empty()) f.push_back({"ple", in.ple});
    // the drafter's files come from session_mtp_pack_files below, resolved like the loaders resolve them;
    // nothing is listed here (a directory without dense.bin is an rt directory, not a missing pack file)
    if (!in.pack.empty()) f.push_back({"pack native_experts.txt", in.pack + "/native_experts.txt", true});
    for (const auto& [role, path] : in.experts) f.push_back({role, path});
    return f;
}

std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab,
                                                     const std::string& mtp_gguf) {
    std::vector<SessionModelFile> f;
    if (mtp.empty()) return f;   // no drafter loaded (--draft-fallback none clears --mtp): nothing to hash
    std::error_code ec;
    if (!draft_vocab.empty()) f.push_back({"mtp draft_vocab", draft_vocab});   // --mtp-draft-vocab FILE, always the given file
    if (std::filesystem::is_regular_file(mtp, ec)) {   // --mtp names the drafter's GGUF itself: that is the whole drafter.
        f.insert(f.begin(), {"mtp gguf", mtp});
        // its draft-head subset sits in the rt folder beside it (window.cpp reads <gguf dir>/rt/draft_vocab.bin)
        if (draft_vocab.empty()) {
            const std::string beside = (std::filesystem::path(mtp).parent_path() / "rt" / "draft_vocab.bin").string();
            if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
        }
        return f;
    }
    // a directory.  The CUDA/HIP loader (mtp.cpp) reads dense.txt + dense.bin + experts.bin from it; when those are
    // absent it is an rt directory (tools/mtp_rt.py, draft_vocab.bin only) and the Metal engine (window.cpp) opens the
    // GGUF beside it instead - STRATA_METAL_MTP_GGUF, else <parent>/mtp-q2_0.gguf.  Hash what is opened, nothing else.
    const bool pack_dir = std::filesystem::is_regular_file(mtp + "/dense.bin", ec) ||
                          std::filesystem::is_regular_file(mtp + "/experts.bin", ec);
    if (pack_dir) {
        f.push_back({"mtp dense.txt", mtp + "/dense.txt"});
        if (std::filesystem::is_regular_file(mtp + "/dense.bin", ec)) f.push_back({"mtp dense.bin", mtp + "/dense.bin"});
        if (std::filesystem::is_regular_file(mtp + "/experts.bin", ec)) f.push_back({"mtp experts.bin", mtp + "/experts.bin"});
        // the pack folder's own subset, when it has one
        if (draft_vocab.empty() && std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
            f.push_back({"mtp draft_vocab.bin", mtp + "/draft_vocab.bin"});
        return f;
    }
    if (mtp_gguf.empty() && !std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
        return f;   // neither a pack folder nor an rt folder: nothing is opened, and a name that resolves to no
                    // drafter must not kill the fingerprint either
    std::string gguf = mtp_gguf;
    if (gguf.empty()) {   // the same path window.cpp resolves: strip trailing slashes, cut at the last '/'
        std::string d = mtp;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
#if defined(_WIN32)
        const size_t w = d.rfind('\\');
        gguf = (w == std::string::npos ? std::string(".") : d.substr(0, w)) + "\\mtp-q2_0.gguf";
        if (s != std::string::npos && (w == std::string::npos || s > w))
            gguf = d.substr(0, s) + "/mtp-q2_0.gguf";
#else
        gguf = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
#endif
    }
    f.push_back({"mtp gguf", gguf});
    // an rt directory: window.cpp reads the draft head's subset from <gguf dir>/rt/draft_vocab.bin beside the
    // GGUF it opened (its own default when that is absent hashes as nothing); a --mtp-draft-vocab FILE above wins.
    if (draft_vocab.empty()) {
        const std::string beside = (std::filesystem::path(gguf).parent_path() / "rt" / "draft_vocab.bin").string();
        if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
    }
    return f;
}

bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat) {
    SessionIdentityBuilder h(0x5354524154414d44ull);
    std::vector<uint8_t> buf(1u << 20);
    // a file in several roles is read once; its sample enters the fingerprint under every role
    std::unordered_map<std::string, std::pair<bool, uint64_t>> seen;   // path -> (present, sample digest)
    h.u64("files", files.size());
    for (const auto& file : files) {
        auto it = seen.find(file.path);
        if (it == seen.end()) {
            RawFile f;
            uint64_t size = 0;
            std::pair<bool, uint64_t> d{false, 0};
            if (!f.open_model(file.path, size)) {
                if (!(file.optional && f.missing())) {
                    error = "session fingerprint: " + file.role + " " + file.path + ": " + f.error();
                    return false;
                }
            } else {
                SessionIdentityBuilder one(0x46494c4553414d50ull);   // "FILESAMP"
                one.u64("size", size);
                const uint64_t head = std::min<uint64_t>(size, buf.size());
                if (!f.read_at(0, buf.data(), (size_t) head)) {
                    error = "session fingerprint: reading " + file.path + ": " + f.error();
                    return false;
                }
                one.bytes("head", buf.data(), (size_t) head);
                if (size > buf.size()) {
                    const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
                    if (!f.read_at(size - tail, buf.data(), (size_t) tail)) {
                        error = "session fingerprint: reading " + file.path + ": " + f.error();
                        return false;
                    }
                    one.bytes("tail", buf.data(), (size_t) tail);
                }
                d = {true, one.digest()};
            }
            it = seen.emplace(file.path, d).first;
            if (beat) beat();
        }
        if (!it->second.first) {
            if (!file.optional) { error = "session fingerprint: " + file.role + " " + file.path + " is missing"; return false; }
            h.str("absent", file.role);
            continue;
        }
        h.str("role", file.role);
        h.u64("sample", it->second.second);
    }
    fingerprint = h.digest();
    return true;
}

namespace {
uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
} // namespace

uint64_t session_read_max_file_bytes(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open || l.max_kv_layers == open) return l.max_file_bytes;
    for (uint64_t b : l.max_state_bytes) if (b == open) return l.max_file_bytes;
    if (l.max_kv_bytes.size() < l.max_kv_layers) return l.max_file_bytes;
    // one checkpoint: ids (8 + 4 per token), images (8 + 16 per image), five state arrays (8 + bytes), used (8)
    uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
    for (uint64_t b : l.max_state_bytes) cp = sat_add(cp, sat_add(8, b));
    cp = sat_add(cp, 8);
    uint64_t n = kHeader + kTrailer + 18 * 8 + 3 * 8;             // geometry, layer range, cvec
    n = sat_add(n, cp);                                            // live
    n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, cp)));    // checkpoints
    n = sat_add(n, 8);
    for (uint64_t i = 0; i < l.max_kv_layers; ++i) {
        n = sat_add(n, 7 * 8);
        for (uint64_t b : l.max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(8, b));
    }
    // The stage section (format v3) is bounded only when the caller bounds it: max_stages closed and a complete,
    // closed SessionStageLimits for each stage.  Without them the bound covers a v1 file only; a v3 file read under
    // such limits is refused by the size check (fail closed) - the engine supplies stage_limits for a multi-GPU read.
    if (l.max_stages > 0 && l.max_stages != open && l.stage_limits.size() >= l.max_stages) {
        n = sat_add(n, 8);   // the stage count itself
        for (uint64_t k = 0; k < l.max_stages; ++k) {
            const auto& sl = l.stage_limits[(size_t) k];
            for (uint64_t b : sl.max_state_bytes) if (b == open) return l.max_file_bytes;
            uint64_t scp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));   // same token/image bound as stage 0
            for (uint64_t b : sl.max_state_bytes) scp = sat_add(scp, sat_add(8, b));
            scp = sat_add(scp, 8);
            n = sat_add(n, 18 * 8 + 3 * 8);                              // geometry, layer range, cvec
            n = sat_add(n, scp);                                         // live
            n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, scp))); // checkpoints
            n = sat_add(n, 8);                                           // K/V count
            for (const auto& kvb : sl.max_kv_bytes) {
                n = sat_add(n, 7 * 8);
                for (uint64_t b : kvb) n = sat_add(n, sat_add(8, b));
            }
        }
    }
    return std::min(n, l.max_file_bytes);
}

uint64_t session_read_peak_bytes(uint64_t file_bytes) {
    const uint64_t segments = file_bytes / kBlock + 1;
    // the parsed image (about the payload), the read buffer, a page per buffer segment, the small vectors
    return sat_add(sat_add(sat_add(file_bytes, kBlock), sat_mul(segments, 4096)), uint64_t(1) << 20);
}

namespace {
bool write_impl(const std::string& path, const SavedConversation& image,
                const std::vector<std::vector<SessionKvSource>>* kv_stages,
                const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;   // refusals before any disk access
    if (has_stage_parts(image)) { error = "session file: layer-split state cannot be saved"; return false; }
    // A split image must be given K/V for every stage (stage 0 plus each later stage), never fewer: a shorter list
    // would silently drop a stage's K/V.  This is the last line of defence against silent truncation.
    if (kv_stages && kv_stages->size() != image.stage_images.size() + 1) {
        error = "session file: K/V given for " + std::to_string(kv_stages->size()) + " stage(s) but the image has " +
                std::to_string(image.stage_images.size() + 1) + " (stage 0 plus " +
                std::to_string(image.stage_images.size()) + " later stage(s))";
        return false;
    }
    // K/V must come from one place per stage: the image or the sources, never both.
    if (kv_stages) {
        if (!image.kv.empty()) { error = "session file: K/V given both in the image and as sources"; return false; }
        for (const auto& si : image.stage_images)
            if (!si.kv.empty()) { error = "session file: K/V given both in the image and as sources"; return false; }
    }
    const uint32_t version = image.stage_images.empty() ? kVersion : kVersionStages;
    Out sizing;
    put_payload(sizing, image, kv_stages);
    if (sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
#if defined(STRATA_Q4_LITE)
    if (!session_space_ok(path, total, opt, error, &st.error)) return false;
    st.error = SessionError::io;
#else
    st.error = SessionError::io;
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(total >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) +
                    " MiB free)";
            return false;
        }
    }
#endif
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);   // the temporary file exists: the transfer starts
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    header_bytes(h, id, payload, version);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    if (ok) put_payload(out, image, kv_stages);
    ok = ok && out.ok && out.n == payload;
    uint64_t ph = 0;
    if (ok) {
        ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEnd, 8);
    }
    ok = f.finish(opt.durable) && ok;
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            st.payload_hash = ph;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    return false;   // Publisher removes this call's temporary file, and only that
}

bool write_guarded(const std::string& path, const SavedConversation& image,
                   const std::vector<std::vector<SessionKvSource>>* kv_stages,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                   SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = write_impl(path, image, kv_stages, id, bytes, error, opt, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}
} // namespace

#if defined(STRATA_Q4_LITE)
bool session_space_ok(const std::string& path, uint64_t need, const SessionWriteOptions& opt, std::string& error,
                      SessionError* kind, uint64_t* available, uint64_t freed) {
    if (!opt.min_free_bytes) return true;
    uint64_t avail = 0;
    if (!(opt.free_space ? opt.free_space(path, avail) : free_space(path, avail))) {
        if (kind) *kind = SessionError::io;
        error = "session file: cannot read the free disk space for " + path;
        return false;
    }
    if (available) *available = avail;
    if (avail + freed < need || avail + freed - need < opt.min_free_bytes) {
        if (kind) *kind = SessionError::storage;
        error = "session file: not enough disk space (" + std::to_string(need >> 20) + " MiB plus a reserve of " +
                std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) + " MiB free)";
        return false;
    }
    return true;
}
#endif

std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) {
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) {
    // A pinned shared prefix (pin=N) is the resume point the next queries want, so with one in the chain the file
    // keeps the deepest PINNED checkpoint, not a deeper periodic one a long private suffix made past it.  No pin:
    // the deepest, as before.
    const ConversationCheckpoint* deepest = nullptr;
    bool any_pinned = false;
    for (const auto& c : chain) any_pinned = any_pinned || c.pinned;
    for (const auto& c : chain)
        if ((!any_pinned || c.pinned) && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
    return deepest;
}

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    uint64_t n = sat_add(kBlock, uint64_t(1) << 20);                          // write buffer, small vectors
    if (deepest) n = sat_add(n, sat_mul(2, deepest->bytes()));                // the list and the image's copy
    n = sat_add(n, live.state_bytes);                                         // the live running state
    n = sat_add(n, sat_mul(live.tokens, sizeof(int32_t)));                    // its token list
    n = sat_add(n, sat_mul(live.images, sizeof(ConversationImageKey)));       // its images
    n = sat_add(n, sat_mul(live.kv_layers, sizeof(SessionKvSource) + 256));   // the K/V source directory
    return n;
}

bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why) {
    out.clear();
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (admit && !admit(session_save_peak_bytes(deepest, live), why)) return false;
    if (deepest) out.push_back(*deepest);
    return true;
}

int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    const std::vector<std::vector<SessionKvSource>> kv_stages{kv};   // a single stage: stage 0 only
    return write_guarded(path, meta, &kv_stages, id, bytes, error, options, status);
}

bool session_file_write(const std::string& path, const SavedConversation& meta,
                       const std::vector<std::vector<SessionKvSource>>& kv_stages,
                       const SessionFileIdentity& id, size_t& bytes, std::string& error,
                       const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, meta, &kv_stages, id, bytes, error, options, status);
}

bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, image, nullptr, id, bytes, error, options, status);
}

namespace {
bool read_impl(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
               size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;   // every refusal below, unless the step says otherwise
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        st.not_found = raw.missing();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size " + std::to_string(size) + " is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        st.limit_exceeded = size > max_size;
        error = "session file: size " + std::to_string(size) + " exceeds this engine's limit" +
                (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size));
        return false;
    }
    FileSource f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    // installed before the first block (the header's) is read: every block reports, the first one included
    if (limits.progress) f.progress.emplace(limits.progress);
    f.expected = size;
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != kVersion && version != kVersionStages) {
        // v2 is reserved for #2247's state codec; this build does not implement it.
        error = "session file: unsupported version " + std::to_string(version); return false;
    }
    if (hsize != kHeader || r0 || r1) { error = "session file: invalid header fields"; return false; }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (payload > size || size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    if (limits.admit && !limits.on_kv_layer) {   // (streamed: never the whole file in RAM)
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    SavedConversation parsed;
    In in{&f, SessionHasher(0), payload, error, limits};
    if (!get_payload(in, parsed, version)) { st.error = in.kind; st.limit_exceeded = in.limit_exceeded; return false; }
    if (in.left) { error = "session file: payload has " + std::to_string(in.left) + " unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    image = std::move(parsed);
    bytes = (size_t) size;
    st.error = SessionError::none;
    st.payload_hash = ph;
    return true;
}
} // namespace

bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = read_impl(path, id, image, bytes, error, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

// ---- Append segments and chained reads ----

std::vector<SessionKvMeta> session_kv_meta_of(const SavedConversation& image) {
    std::vector<SessionKvMeta> out;
    out.reserve(image.kv.size());
    for (const auto& k : image.kv) {
        SessionKvMeta m;
        m.format = k.format;
        m.cells = k.cells;
        m.heads = k.heads;
        m.head_dim = k.head_dim;
        m.page_size = k.page_size;
        m.pooled_rows = k.pooled_rows;
        m.idx_dim = k.idx_dim;
        m.sizes = {k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()};
        out.push_back(m);
    }
    return out;
}

std::vector<SessionKvMeta> session_kv_meta_of(const std::vector<SessionKvSource>& sources) {
    std::vector<SessionKvMeta> out;
    out.reserve(sources.size());
    for (const auto& s : sources) {
        SessionKvMeta m;
        m.format = s.format;
        m.cells = s.cells;
        m.heads = s.heads;
        m.head_dim = s.head_dim;
        m.page_size = s.page_size;
        m.pooled_rows = s.pooled_rows;
        m.idx_dim = s.idx_dim;
        m.sizes = {s.sizes[0], s.sizes[1], s.sizes[2], s.sizes[3], s.sizes[4]};
        out.push_back(m);
    }
    return out;
}

namespace {
bool is_kvarn_format(int format) { return (format & 0x3f) == 4; }

bool plan_kv_metas(uint64_t prev_tokens, const std::vector<SessionKvMeta>& prev_kv,
                   uint64_t next_tokens, const std::vector<SessionKvMeta>& next_kv,
                   std::vector<SessionKvPatchPlan>& plan) {
    plan.clear();
    if (prev_tokens == 0 || next_tokens <= prev_tokens) return false;
    if (prev_kv.empty() || prev_kv.size() != next_kv.size()) return false;
    std::vector<SessionKvPatchPlan> tmp(prev_kv.size());
    for (size_t L = 0; L < prev_kv.size(); ++L) {
        const SessionKvMeta& a = prev_kv[L];
        const SessionKvMeta& b = next_kv[L];
        if (a.format != b.format || a.heads != b.heads || a.head_dim != b.head_dim ||
            a.page_size != b.page_size || a.idx_dim != b.idx_dim) return false;
        if (a.cells < 0 || b.cells < a.cells || a.pooled_rows < 0 || b.pooled_rows < a.pooled_rows) return false;
        // Draft layer (no indexer): its final cell may not have been computed when an output cap ended the prior turn,
        // so refresh that cell's page/group (matching conversation_state.cpp).  In conversation_snapshot.cpp,
        // idx_dim is always g.idx_key_dim (> 0) even for the draft layer; only pooled_rows == 0 && sizes[4] == 0
        // distinguishes a draft layer from a main indexed layer.
        const bool is_draft = (a.pooled_rows == 0 && a.sizes[4] == 0);
        const uint64_t safe_tokens = is_draft && prev_tokens > 0 ? prev_tokens - 1 : prev_tokens;

        if (is_kvarn_format(a.format)) {
            constexpr uint64_t kKvarnGroup = 128;
            bool any_kv_part = false;
            for (size_t p = 0; p < 3; ++p)
                if (a.sizes[p] != 0 || b.sizes[p] != 0) any_kv_part = true;
            uint64_t whole_cells = 0;
            if (any_kv_part || a.sizes[3] != 0 || b.sizes[3] != 0) {
                if (a.page_size <= 0 || a.cells <= 0 || (a.cells % a.page_size) != 0 || (b.cells % b.page_size) != 0)
                    return false;
                if (prev_tokens > (uint64_t) a.cells || next_tokens > (uint64_t) b.cells) return false;
                const uint64_t ps = (uint64_t) a.page_size;
                const uint64_t q = ps / std::gcd<uint64_t>(kKvarnGroup, ps);
                whole_cells = (q > safe_tokens / kKvarnGroup)
                                  ? 0
                                  : (safe_tokens / (kKvarnGroup * q)) * (kKvarnGroup * q);
            }
            // Parts 0 (k_kvarn), 1 (v_kvarn), 2 (kvarn_tok_meta): paged cell arrays, immutable for sealed 128-token groups.
            for (size_t p = 0; p < 3; ++p) {
                if (a.sizes[p] == 0 && b.sizes[p] == 0) {
                    tmp[L].patch_offsets[p] = 0;
                    continue;
                }
                if (a.sizes[p] == 0 || b.sizes[p] < a.sizes[p]) return false;
                if ((a.sizes[p] % (uint64_t) a.cells) != 0 || (b.sizes[p] % (uint64_t) b.cells) != 0) return false;
                const uint64_t bpc = a.sizes[p] / (uint64_t) a.cells;
                if (b.sizes[p] / (uint64_t) b.cells != bpc) return false;
                const uint64_t keep = whole_cells * bpc;
                if (keep > a.sizes[p] || keep > b.sizes[p]) return false;
                tmp[L].patch_offsets[p] = (size_t) keep;
            }
            // Part 3 (v_scale = kvarn_part3): [kvarn_grp_meta (ceil(upto/128) groups), k_stage, v_stage, kvarn_meta[4]].
            // Sealed groups 0..whole_groups-1 of kvarn_grp_meta are immutable; any partial/new grp_meta plus both FP16
            // stage buffers and kvarn_meta[4] are rewritten.
            if (a.sizes[3] == 0 && b.sizes[3] == 0) {
                tmp[L].patch_offsets[3] = 0;
            } else {
                if (b.sizes[3] < a.sizes[3]) return false;
                uint64_t keep_p3 = 0;
                if (a.heads > 0 && a.head_dim > 0 && (a.head_dim % (int64_t) kKvarnGroup) == 0) {
                    const uint64_t slices = (uint64_t) a.head_dim / kKvarnGroup;
                    const uint64_t grp_bytes = sat_mul(sat_mul((uint64_t) a.heads, slices), 3ull * kKvarnGroup * 2ull);
                    const uint64_t stage_bytes =
                        sat_mul(sat_mul(4ull * kKvarnGroup, (uint64_t) a.heads), sat_mul((uint64_t) a.head_dim, 2ull));
                    const uint64_t prev_groups = (prev_tokens - 1) / kKvarnGroup + 1;
                    const uint64_t next_groups = (next_tokens - 1) / kKvarnGroup + 1;
                    const uint64_t tail_bytes = sat_add(sat_mul(2ull, stage_bytes), 16ull);
                    const uint64_t prev_p3 = sat_add(sat_mul(prev_groups, grp_bytes), tail_bytes);
                    const uint64_t next_p3 = sat_add(sat_mul(next_groups, grp_bytes), tail_bytes);
                    if (prev_p3 != UINT64_MAX && next_p3 != UINT64_MAX &&
                        a.sizes[3] == prev_p3 && b.sizes[3] == next_p3) {
                        const uint64_t whole_groups = whole_cells / kKvarnGroup;
                        const uint64_t cand = sat_mul(whole_groups, grp_bytes);
                        if (cand <= a.sizes[3] && cand <= b.sizes[3]) keep_p3 = cand;
                    }
                }
                tmp[L].patch_offsets[3] = (size_t) keep_p3;
            }
        } else {
            bool any_kv_part = false;
            for (size_t p = 0; p < 4; ++p)
                if (a.sizes[p] != 0 || b.sizes[p] != 0) any_kv_part = true;
            uint64_t whole_cells = 0;
            if (any_kv_part) {
                if (a.page_size <= 0 || a.cells <= 0 || (a.cells % a.page_size) != 0 || (b.cells % b.page_size) != 0)
                    return false;
                if (prev_tokens > (uint64_t) a.cells || next_tokens > (uint64_t) b.cells) return false;
                whole_cells = (safe_tokens / (uint64_t) a.page_size) * (uint64_t) a.page_size;
            }
            for (size_t p = 0; p < 4; ++p) {
                if (a.sizes[p] == 0 && b.sizes[p] == 0) {
                    tmp[L].patch_offsets[p] = 0;
                    continue;
                }
                if (a.sizes[p] == 0 || b.sizes[p] < a.sizes[p]) return false;
                if ((a.sizes[p] % (uint64_t) a.cells) != 0 || (b.sizes[p] % (uint64_t) b.cells) != 0) return false;
                const uint64_t bpc = a.sizes[p] / (uint64_t) a.cells;
                if (b.sizes[p] / (uint64_t) b.cells != bpc) return false;
                const uint64_t keep = whole_cells * bpc;
                if (keep > a.sizes[p] || keep > b.sizes[p]) return false;
                tmp[L].patch_offsets[p] = (size_t) keep;
            }
        }

        if (a.sizes[4] == 0 && b.sizes[4] == 0) {
            tmp[L].patch_offsets[4] = 0;
        } else if (a.sizes[4] == 0) {
            if (a.pooled_rows != 0 || b.pooled_rows <= 0) return false;
            tmp[L].patch_offsets[4] = 0;
        } else {
            if (a.pooled_rows <= 0 || b.pooled_rows < a.pooled_rows || b.sizes[4] < a.sizes[4]) return false;
            if ((a.sizes[4] % (uint64_t) a.pooled_rows) != 0 || (b.sizes[4] % (uint64_t) b.pooled_rows) != 0)
                return false;
            const uint64_t bpr = a.sizes[4] / (uint64_t) a.pooled_rows;
            if (b.sizes[4] / (uint64_t) b.pooled_rows != bpr) return false;
            const uint64_t keep_rows = (uint64_t) (a.pooled_rows - 1);
            const uint64_t keep = keep_rows * bpr;
            if (keep > a.sizes[4] || keep > b.sizes[4]) return false;
            tmp[L].patch_offsets[4] = (size_t) keep;
        }
    }
    plan = std::move(tmp);
    return true;
}
} // namespace

uint64_t session_checkpoint_hash(const ConversationCheckpoint& c) {
    SessionHasher h(0);
    auto u64 = [&](uint64_t v) { h.update(&v, 8); };
    auto i64 = [&](int64_t v) { h.update(&v, 8); };
    auto vec_u8 = [&](const std::vector<uint8_t>& v) {
        u64(v.size());
        if (!v.empty()) h.update(v.data(), v.size());
    };
    u64(c.ids.size());
    if (!c.ids.empty()) h.update(c.ids.data(), c.ids.size() * sizeof(int32_t));
    u64(c.imgs.size());
    for (const auto& k : c.imgs) { i64(k.start); u64(k.hash); }
    vec_u8(c.gdn);
    vec_u8(c.ple);
    vec_u8(c.tails);
    vec_u8(c.dead);
    vec_u8(c.block_pos);
    return h.digest();
}

uint64_t session_checkpoint_state_bytes(const ConversationCheckpoint& c) {
    uint64_t total = 0;
    total = sat_add(total, sat_mul((uint64_t) c.ids.size(), sizeof(int32_t)));
    total = sat_add(total, sat_mul((uint64_t) c.imgs.size(), sizeof(ConversationImageKey)));
    total = sat_add(total, (uint64_t) c.gdn.size());
    total = sat_add(total, (uint64_t) c.ple.size());
    total = sat_add(total, (uint64_t) c.tails.size());
    total = sat_add(total, (uint64_t) c.dead.size());
    total = sat_add(total, (uint64_t) c.block_pos.size());
    return total;
}

void session_checkpoint_plan(const std::vector<ConversationCheckpoint>& prev_checkpoints,
                             const std::vector<SessionCheckpointMeta>& prev_meta,
                             uint32_t next_seq,
                             const std::vector<ConversationCheckpoint>& next_checkpoints,
                             std::vector<SessionCheckpointMeta>& plan_out,
                             const std::vector<uint64_t>* next_hashes) {
    plan_out.clear();
    plan_out.resize(next_checkpoints.size());
    const size_t prev_n = std::min(prev_checkpoints.size(), prev_meta.size());
    for (size_t k = 0; k < next_checkpoints.size(); ++k) {
        const auto& c = next_checkpoints[k];
        const uint64_t h = (next_hashes && next_hashes->size() == next_checkpoints.size())
                               ? (*next_hashes)[k]
                               : session_checkpoint_hash(c);
        const uint64_t toks = (uint64_t) c.ids.size();
        const uint64_t sb = session_checkpoint_state_bytes(c);
        bool matched = false;
        for (size_t p = 0; p < prev_n; ++p) {
            const auto& pm = prev_meta[p];
            if (pm.source_seq < next_seq && pm.token_count == toks && pm.content_hash == h &&
                prev_checkpoints[p].ids == c.ids && prev_checkpoints[p].imgs == c.imgs) {
                SessionCheckpointMeta m;
                m.is_ref = true;
                m.source_seq = pm.source_seq;
                m.source_index = pm.source_index;
                m.token_count = toks;
                m.content_hash = h;
                m.state_bytes = pm.state_bytes ? pm.state_bytes : sb;
                m.used = c.used;
                plan_out[k] = m;
                matched = true;
                break;
            }
        }
        if (!matched) {
            SessionCheckpointMeta m;
            m.is_ref = false;
            m.source_seq = next_seq;
            m.source_index = (uint32_t) k;
            m.token_count = toks;
            m.content_hash = h;
            m.state_bytes = sb;
            m.used = c.used;
            plan_out[k] = m;
        }
    }
}

bool session_segment_plan(uint64_t prev_tokens, const std::vector<SessionKvMeta>& prev_kv,
                          const SavedConversation& next, std::vector<SessionKvPatchPlan>& plan) {
    return plan_kv_metas(prev_tokens, prev_kv, next.live.ids.size(), session_kv_meta_of(next), plan);
}

bool session_segment_plan(uint64_t prev_tokens, const std::vector<SessionKvMeta>& prev_kv,
                          uint64_t next_tokens, const std::vector<SessionKvSource>& sources,
                          std::vector<SessionKvPatchPlan>& plan) {
    return plan_kv_metas(prev_tokens, prev_kv, next_tokens, session_kv_meta_of(sources), plan);
}

namespace {
// Segment header v1/v2, little-endian (64 bytes):
//   magic[8]="STRSEGM\x01" version:u32(1|2) header_size:u32(64) model:u64 config:u64 payload:u64
//   parent_hash:u64 seq:u32 flags:u32(0) header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
// v1 (Part 2): every checkpoint inline.
// v2 (Part 3): each checkpoint starts with kind:u8 (0=inline full checkpoint, 1=33-byte ref to inline origin).
void segment_header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload,
                          uint64_t parent_hash, uint32_t seq) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, kSegMagic, 8);
    const uint32_t version = kSegVersionV2, size = kHeader, flags = 0;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    std::memcpy(h + 40, &parent_hash, 8);
    std::memcpy(h + 48, &seq, 4);
    std::memcpy(h + 52, &flags, 4);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}

void put_segment_payload(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources,
                         const std::vector<SessionKvPatchPlan>& plan, uint64_t base_tokens,
                         uint32_t seq, const std::vector<SessionCheckpointMeta>* ckpt_plan) {
    const size_t n_layers = sources ? sources->size() : s.kv.size();
    if ((sources && !s.kv.empty()) || plan.size() != n_layers) { o.ok = false; return; }
    if (ckpt_plan && ckpt_plan->size() != s.checkpoints.size()) { o.ok = false; return; }
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    o.u64(base_tokens);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (size_t k = 0; k < s.checkpoints.size() && o.ok; ++k) {
        const auto& c = s.checkpoints[k];
        if (ckpt_plan && (*ckpt_plan)[k].is_ref) {
            const auto& m = (*ckpt_plan)[k];
            if ((seq != 0 && m.source_seq >= seq) || m.token_count != c.ids.size()) { o.ok = false; return; }
            const uint8_t kind = 1;
            o.raw(&kind, 1);
            o.raw(&m.source_seq, 4);
            o.raw(&m.source_index, 4);
            o.u64(m.token_count);
            o.u64(m.content_hash);
            o.u64(c.used);
        } else {
            const uint8_t kind = 0;
            o.raw(&kind, 1);
            put_checkpoint(o, c);
        }
    }
    o.u64(n_layers);
    if (sources) {
        for (size_t L = 0; L < n_layers && o.ok; ++L) {
            const auto& k = (*sources)[L];
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t p = 0; p < 5 && o.ok; ++p) {
                const size_t sz = k.sizes[p];
                const size_t off = plan[L].patch_offsets[p];
                if (off > sz) { o.ok = false; return; }
                o.u64(sz);
                o.u64(off);
                o.source_slice(k, p, off, sz - off);
            }
        }
    } else {
        for (size_t L = 0; L < n_layers && o.ok; ++L) {
            const auto& k = s.kv[L];
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (size_t p = 0; p < 5 && o.ok; ++p) {
                const size_t sz = parts[p]->size();
                const size_t off = plan[L].patch_offsets[p];
                if (off > sz) { o.ok = false; return; }
                o.u64(sz);
                o.u64(off);
                o.buffer_slice(*parts[p], off, sz - off);
            }
        }
    }
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
}

bool segment_write_impl(const std::string& path, const SavedConversation& image,
                        const std::vector<SessionKvSource>* sources,
                        const std::vector<SessionKvPatchPlan>& plan, const SessionFileIdentity& id,
                        uint64_t parent_hash, uint32_t seq, uint64_t base_tokens,
                        size_t& bytes, std::string& error, const SessionWriteOptions& opt, SessionStatus& st,
                        const std::vector<SessionCheckpointMeta>* ckpt_plan) {
    st = {};
    st.error = SessionError::invalid;
    if (has_stage_parts(image)) { error = "session segment: layer-split state cannot be saved"; return false; }
    if (sources && !image.kv.empty()) { error = "session segment: K/V given both in the image and as sources"; return false; }
    if (seq == 0) { error = "session segment: sequence number must be >= 1"; return false; }
    const size_t n_layers = sources ? sources->size() : image.kv.size();
    if (plan.size() != n_layers) { error = "session segment: patch plan layer count mismatch"; return false; }
    if (ckpt_plan && ckpt_plan->size() != image.checkpoints.size()) {
        error = "session segment: checkpoint plan count mismatch";
        return false;
    }
    Out sizing;
    put_segment_payload(sizing, image, sources, plan, base_tokens, seq, ckpt_plan);
    if (!sizing.ok || sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session segment: invalid patch plan or state too large";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
    st.error = SessionError::io;
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session segment: cannot read free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session segment: not enough disk space";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session segment: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    const size_t sink_block = std::min<size_t>(
        kBlock, std::max<size_t>(kAlign, (size_t) ((std::min<uint64_t>(total, kBlock) + kAlign - 1) / kAlign * kAlign)));
    FileSink f(raw, sink_block);
    if (!f.ok()) { st.error = SessionError::memory; error = "session segment: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    segment_header_bytes(h, id, payload, parent_hash, seq);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    if (ok) put_segment_payload(out, image, sources, plan, base_tokens, seq, ckpt_plan);
    ok = ok && out.ok && out.n == payload;
    uint64_t ph = 0;
    if (ok) {
        ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kSegEnd, 8);
    }
    ok = f.finish(opt.durable) && ok;
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            st.payload_hash = ph;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session segment: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    return false;
}

bool parse_base_header(const uint8_t* h, uint64_t file_size, const SessionFileIdentity& id,
                       uint64_t& payload_out, std::string& error) {
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != kVersion) { error = "session file: unsupported version " + std::to_string(version); return false; }
    if (hsize != kHeader || r0 || r1) { error = "session file: invalid header fields"; return false; }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (payload > file_size || file_size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(file_size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    payload_out = payload;
    return true;
}

bool parse_seg_header(const uint8_t* h, uint64_t file_size, const SessionFileIdentity& id,
                      uint64_t expected_parent_hash, uint32_t expected_seq,
                      uint64_t& payload_out, uint64_t& parent_hash_out, uint32_t& seq_out,
                      uint32_t& version_out, std::string& error) {
    uint32_t version = 0, hsize = 0, seq = 0, flags = 0;
    uint64_t model = 0, config = 0, payload = 0, parent = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&parent, h + 40, 8); std::memcpy(&seq, h + 48, 4); std::memcpy(&flags, h + 52, 4);
    std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kSegMagic, 8) != 0) { error = "session segment: not a Strata segment file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session segment: header checksum mismatch"; return false; }
    if (version != kSegVersionV1 && version != kSegVersionV2) {
        error = "session segment: unsupported version " + std::to_string(version);
        return false;
    }
    if (hsize != kHeader || flags != 0 || seq == 0) { error = "session segment: invalid header fields"; return false; }
    if (model != id.model) { error = "session segment: model fingerprint differs"; return false; }
    if (config != id.config) { error = "session segment: config fingerprint differs"; return false; }
    if (expected_seq != 0 && seq != expected_seq) { error = "session segment: unexpected sequence number"; return false; }
    if (expected_parent_hash != 0 && parent != expected_parent_hash) { error = "session segment: parent checksum mismatch"; return false; }
    if (payload > file_size || file_size - kHeader - kTrailer != payload) {
        error = "session segment: size does not match the header";
        return false;
    }
    payload_out = payload;
    parent_hash_out = parent;
    seq_out = seq;
    version_out = version;
    return true;
}

uint64_t session_segment_max_file_bytes(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open || l.max_kv_layers == open) return l.max_file_bytes;
    for (uint64_t b : l.max_state_bytes) if (b == open) return l.max_file_bytes;
    if (l.max_kv_bytes.size() < l.max_kv_layers) return l.max_file_bytes;
    uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
    for (uint64_t b : l.max_state_bytes) cp = sat_add(cp, sat_add(8, b));
    cp = sat_add(cp, 8);
    // geometry(18*8) + layer_range+cvec(3*8) + base_tokens(8) + optional LOOPKEY1(16)
    uint64_t n = kHeader + kTrailer + 18 * 8 + 4 * 8 + 16;
    n = sat_add(n, cp);
    n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, sat_add(cp, 1))));   // +1 for v2 kind byte
    n = sat_add(n, 8);
    for (uint64_t i = 0; i < l.max_kv_layers; ++i) {
        n = sat_add(n, 7 * 8);
        for (uint64_t b : l.max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(16, b));   // new_sz + patch_offset + bytes
    }
    return std::min(n, l.max_file_bytes);
}

bool file_inspect_impl(const std::string& path, const SessionFileIdentity& id, SessionFileSummary& summary,
                       std::string& error, bool verify_payload, const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size, verify_payload)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        st.not_found = raw.missing();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        st.limit_exceeded = size > max_size;
        error = "session file: size exceeds this engine's limit";
        return false;
    }
    SessionFileSummary out;
    out.file_bytes = size;
    out.seq = 0;
    if (!verify_payload) {
        uint8_t h[kHeader], t[kTrailer];
        if (!raw.read_at(0, h, kHeader)) { st.error = raw.kind(); error = "session file: header read error: " + raw.error(); return false; }
        uint64_t payload = 0;
        if (!parse_base_header(h, size, id, payload, error)) return false;
        if (!raw.read_at(size - kTrailer, t, kTrailer)) { st.error = raw.kind(); error = "session file: trailer read error: " + raw.error(); return false; }
        uint64_t ph = 0;
        std::memcpy(&ph, t, 8);
        if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
        out.payload_hash = ph;
        summary = std::move(out);
        st.error = SessionError::none;
        st.payload_hash = ph;
        return true;
    }
    FileSource f(raw, chain_buf_size(size));
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    uint64_t payload = 0;
    if (!parse_base_header(h, size, id, payload, error)) return false;
    In in{&f, SessionHasher(0), payload, error, limits};
    auto fail_in = [&]() { st.error = in.kind; st.limit_exceeded = in.limit_exceeded; return false; };
    for (auto& g : out.geometry) if (!in.i64(g)) return fail_in();
    if (limits.geometry && *limits.geometry != out.geometry) { st.limit_exceeded = true; error = "session file: geometry differs"; return false; }
    uint64_t cvec = 0;
    if (!in.i64(out.layer_lo) || !in.i64(out.layer_hi) || !in.u64(cvec)) return fail_in();
    if (limits.layer_range &&
        (limits.layer_range->first != out.layer_lo || limits.layer_range->second != out.layer_hi)) {
        st.limit_exceeded = true;
        error = "session file: layer range differs";
        return false;
    }
    if (cvec > 1) { error = "session file: invalid cvec flag"; return false; }
    out.cvec = cvec == 1;
    if (!get_checkpoint_stub(in, out.live, &out.live_state_bytes)) return fail_in();
    out.state_bytes = out.live_state_bytes;
    uint64_t nc = 0;
    if (!in.count(nc, 64, limits.max_checkpoints)) return fail_in();
    out.checkpoints.resize((size_t) nc);
    out.checkpoint_meta.resize((size_t) nc);
    for (size_t k = 0; k < out.checkpoints.size(); ++k) {
        uint64_t ck_bytes = 0, ck_hash = 0;
        if (!get_checkpoint_stub(in, out.checkpoints[k], &ck_bytes, &ck_hash)) return fail_in();
        out.state_bytes = sat_add(out.state_bytes, ck_bytes);
        SessionCheckpointMeta cm;
        cm.is_ref = false;
        cm.source_seq = 0;
        cm.source_index = (uint32_t) k;
        cm.token_count = out.checkpoints[k].ids.size();
        cm.content_hash = ck_hash;
        cm.state_bytes = ck_bytes;
        cm.used = out.checkpoints[k].used;
        out.checkpoint_meta[k] = cm;
    }
    uint64_t nkv = 0;
    if (!in.count(nkv, 96, limits.max_kv_layers)) return fail_in();
    out.kv.resize((size_t) nkv);
    for (size_t L = 0; L < out.kv.size(); ++L) {
        in.kv_layer = L;
        auto& m = out.kv[L];
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(m.cells) || !in.i64(m.heads) || !in.i64(m.head_dim) ||
            !in.i64(m.page_size) || !in.i64(m.pooled_rows) || !in.i64(m.idx_dim)) return fail_in();
        if (format < INT32_MIN || format > INT32_MAX) { error = "session file: invalid K/V format"; return false; }
        m.format = (int) format;
        for (size_t p = 0; p < 5; ++p) {
            uint64_t sz = 0;
            const uint64_t lim = L < limits.max_kv_bytes.size() ? limits.max_kv_bytes[L][p] : UINT64_MAX;
            if (!in.count(sz, 1, lim) || !in.skip(sz)) return fail_in();
            m.sizes[p] = sz;
        }
    }
#ifdef STRATA_WITH_LOOP
    out.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return fail_in();
        if (magic != 0x4c4f4f504b455931ull) { error = "session file: invalid trailing payload bytes"; return false; }
        out.loop_key = lk;
    }
#endif
    if (in.left) { error = "session file: payload has unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    out.payload_hash = ph;
    summary = std::move(out);
    st.error = SessionError::none;
    st.payload_hash = ph;
    return true;
}

bool segment_inspect_impl(const std::string& path, const SessionFileIdentity& id,
                          uint64_t expected_parent_hash, uint32_t expected_seq,
                          SessionFileSummary& summary, std::string& error,
                          const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size, true)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        st.not_found = raw.missing();
        error = "session segment: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session segment: size is below the minimum"; return false; }
    const uint64_t max_seg_size = session_segment_max_file_bytes(limits);
    if (size > max_seg_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        st.limit_exceeded = size > max_seg_size;
        error = "session segment: size exceeds limit";
        return false;
    }
    FileSource f(raw, chain_buf_size(size));
    if (!f.ok()) { st.error = SessionError::memory; error = "session segment: " + f.error(); return false; }
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session segment: header read error: " + f.error(); return false; }
    uint64_t payload = 0, parent_hash = 0;
    uint32_t seq = 0, seg_ver = 0;
    if (!parse_seg_header(h, size, id, expected_parent_hash, expected_seq, payload, parent_hash, seq, seg_ver, error))
        return false;
    SessionFileSummary out;
    out.file_bytes = size;
    out.parent_hash = parent_hash;
    out.seq = seq;
    out.seg_version = seg_ver;
    In in{&f, SessionHasher(0), payload, error, limits};
    auto fail_in = [&]() { st.error = in.kind; st.limit_exceeded = in.limit_exceeded; return false; };
    for (auto& g : out.geometry) if (!in.i64(g)) return fail_in();
    if (limits.geometry && *limits.geometry != out.geometry) { st.limit_exceeded = true; error = "session segment: geometry differs"; return false; }
    uint64_t cvec = 0;
    if (!in.i64(out.layer_lo) || !in.i64(out.layer_hi) || !in.u64(cvec) || !in.u64(out.base_tokens)) return fail_in();
    if (limits.layer_range &&
        (limits.layer_range->first != out.layer_lo || limits.layer_range->second != out.layer_hi)) {
        st.limit_exceeded = true;
        error = "session segment: layer range differs";
        return false;
    }
    if (cvec > 1) { error = "session segment: invalid cvec flag"; return false; }
    out.cvec = cvec == 1;
    if (!get_checkpoint_stub(in, out.live, &out.live_state_bytes)) return fail_in();
    out.state_bytes = out.live_state_bytes;
    if (out.live.ids.size() < out.base_tokens) { error = "session segment: live token count smaller than base_tokens"; return false; }
    uint64_t nc = 0;
    const size_t min_cp_elem = seg_ver == kSegVersionV1 ? 64 : kCkptRefBytes;
    if (!in.count(nc, min_cp_elem, limits.max_checkpoints)) return fail_in();
    out.checkpoints.resize((size_t) nc);
    out.checkpoint_meta.resize((size_t) nc);
    for (size_t k = 0; k < out.checkpoints.size(); ++k) {
        bool is_ref = false;
        if (seg_ver == kSegVersionV2) {
            uint8_t kind = 0;
            if (!in.raw(&kind, 1)) return fail_in();
            if (kind == 1) is_ref = true;
            else if (kind != 0) { error = "session segment: invalid checkpoint entry kind"; return false; }
        }
        if (is_ref) {
            if (!read_ckpt_ref(in, seq, out.checkpoint_meta[k])) return fail_in();
        } else {
            uint64_t ck_bytes = 0, ck_hash = 0;
            if (!get_checkpoint_stub(in, out.checkpoints[k], &ck_bytes, &ck_hash)) return fail_in();
            out.state_bytes = sat_add(out.state_bytes, ck_bytes);
            SessionCheckpointMeta cm;
            cm.is_ref = false;
            cm.source_seq = seq;
            cm.source_index = (uint32_t) k;
            cm.token_count = out.checkpoints[k].ids.size();
            cm.content_hash = ck_hash;
            cm.state_bytes = ck_bytes;
            cm.used = out.checkpoints[k].used;
            out.checkpoint_meta[k] = cm;
        }
    }
    uint64_t nkv = 0;
    if (!in.count(nkv, 136, limits.max_kv_layers)) return fail_in();
    out.kv.resize((size_t) nkv);
    for (size_t L = 0; L < out.kv.size(); ++L) {
        in.kv_layer = L;
        auto& m = out.kv[L];
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(m.cells) || !in.i64(m.heads) || !in.i64(m.head_dim) ||
            !in.i64(m.page_size) || !in.i64(m.pooled_rows) || !in.i64(m.idx_dim)) return fail_in();
        if (format < INT32_MIN || format > INT32_MAX) { error = "session segment: invalid K/V format"; return false; }
        m.format = (int) format;
        for (size_t p = 0; p < 5; ++p) {
            uint64_t new_sz = 0, off = 0;
            const uint64_t lim = L < limits.max_kv_bytes.size() ? limits.max_kv_bytes[L][p] : UINT64_MAX;
            if (!in.u64(new_sz) || !in.u64(off)) return fail_in();
            if (new_sz > lim || new_sz > (uint64_t) std::numeric_limits<size_t>::max()) {
                st.limit_exceeded = new_sz > lim;
                error = "session segment: K/V part size exceeds limit";
                return false;
            }
            if (off > new_sz) { error = "session segment: patch offset exceeds part size"; return false; }
            const uint64_t patch_len = new_sz - off;
            if (!in.skip(patch_len)) return fail_in();
            m.sizes[p] = new_sz;
            m.patch_offsets[p] = off;
        }
    }
#ifdef STRATA_WITH_LOOP
    out.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return fail_in();
        if (magic != 0x4c4f4f504b455931ull) { error = "session segment: invalid trailing payload bytes"; return false; }
        out.loop_key = lk;
    }
#endif
    if (in.left) { error = "session segment: payload has unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session segment: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session segment: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kSegEnd, 8) != 0) { error = "session segment: bad end marker"; return false; }
    out.payload_hash = ph;
    summary = std::move(out);
    st.error = SessionError::none;
    st.payload_hash = ph;
    return true;
}

bool imgs_prefix_consistent(const std::vector<ConversationImageKey>& prev,
                            const std::vector<ConversationImageKey>& cur,
                            size_t prev_tokens) {
    for (const auto& k : prev)
        if (k.start >= (int64_t) prev_tokens) return false;
    std::vector<ConversationImageKey> a = prev, b;
    b.reserve(prev.size());
    for (const auto& m : cur)
        if (m.start < (int64_t) prev_tokens) b.push_back(m);
    if (a.size() != b.size()) return false;
    auto cmp = [](const ConversationImageKey& x, const ConversationImageKey& y) {
        return x.start != y.start ? x.start < y.start : x.hash < y.hash;
    };
    std::sort(a.begin(), a.end(), cmp);
    std::sort(b.begin(), b.end(), cmp);
    return a == b;
}

bool seg_continues_prev(const SessionFileSummary& prev, const SessionFileSummary& cur, std::string& error) {
    if (cur.geometry != prev.geometry || cur.layer_lo != prev.layer_lo || cur.layer_hi != prev.layer_hi ||
        cur.cvec != prev.cvec) {
        error = "session segment: metadata does not match predecessor";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    if (cur.loop_key != prev.loop_key) { error = "session segment: loop_key does not match predecessor"; return false; }
#endif
    if (cur.base_tokens != prev.live.ids.size() || cur.live.ids.size() < prev.live.ids.size() ||
        !std::equal(prev.live.ids.begin(), prev.live.ids.end(), cur.live.ids.begin()) ||
        !imgs_prefix_consistent(prev.live.imgs, cur.live.imgs, prev.live.ids.size())) {
        error = "session segment: tokens or images do not extend predecessor";
        return false;
    }
    if (cur.kv.size() != prev.kv.size()) { error = "session segment: K/V layer count differs"; return false; }
    for (size_t L = 0; L < cur.kv.size(); ++L) {
        const auto& a = prev.kv[L];
        const auto& b = cur.kv[L];
        if (a.format != b.format || a.heads != b.heads || a.head_dim != b.head_dim ||
            a.page_size != b.page_size || a.idx_dim != b.idx_dim || b.cells < a.cells ||
            b.pooled_rows < a.pooled_rows) {
            error = "session segment: K/V layer layout mismatch";
            return false;
        }
        for (size_t p = 0; p < 5; ++p)
            if (b.sizes[p] < a.sizes[p] || b.patch_offsets[p] > a.sizes[p] || b.patch_offsets[p] > b.sizes[p]) {
                error = "session segment: K/V part shrank or invalid patch offset";
                return false;
            }
    }
    return true;
}

bool peek_base_checkpoints(RawFile& raw, uint64_t payload_end, const SessionReadLimits& limits,
                           std::vector<uint64_t>& tokens_out, std::vector<uint64_t>& bytes_out,
                           std::string& error, SessionStatus& st) {
    tokens_out.clear();
    bytes_out.clear();
    auto read_u64 = [&](uint64_t& pos, uint64_t& v) -> bool {
        if (payload_end - pos < 8) { error = "session file: truncated checkpoint header"; return false; }
        uint8_t buf[8];
        if (!raw.read_at(pos, buf, 8)) {
            st.error = raw.kind();
            error = "session file: checkpoint header read error: " + raw.error();
            return false;
        }
        std::memcpy(&v, buf, 8);
        pos += 8;
        return true;
    };
    auto peek_one = [&](uint64_t& pos, uint64_t& toks, uint64_t& sb) -> bool {
        uint64_t ids_n = 0, imgs_n = 0;
        if (!read_u64(pos, ids_n)) return false;
        if (ids_n > (payload_end - pos) / sizeof(int32_t)) { error = "session file: element count exceeds payload"; return false; }
        if (ids_n > limits.max_tokens) { st.limit_exceeded = true; error = "session file: token count exceeds limit"; return false; }
        pos += ids_n * sizeof(int32_t);
        if (!read_u64(pos, imgs_n)) return false;
        if (imgs_n > (payload_end - pos) / 16) { error = "session file: element count exceeds payload"; return false; }
        if (imgs_n > limits.max_tokens) { st.limit_exceeded = true; error = "session file: image count exceeds limit"; return false; }
        pos += imgs_n * 16;
        uint64_t total = sat_add(sat_mul(ids_n, sizeof(int32_t)), sat_mul(imgs_n, sizeof(ConversationImageKey)));
        for (size_t i = 0; i < 5; ++i) {
            uint64_t sz = 0;
            if (!read_u64(pos, sz)) return false;
            if (sz > payload_end - pos) { error = "session file: state vector exceeds payload"; return false; }
            if (sz > limits.max_state_bytes[i]) { st.limit_exceeded = true; error = "session file: state vector exceeds limit"; return false; }
            pos += sz;
            total = sat_add(total, sz);
        }
        if (payload_end - pos < 8) { error = "session file: truncated checkpoint used stamp"; return false; }
        pos += 8;   // skip `used`
        toks = ids_n;
        sb = total;
        return true;
    };
    uint64_t pos = kHeader + 18 * 8 + 3 * 8;   // geometry[18] + layer_lo + layer_hi + cvec
    if (pos > payload_end) { error = "session file: payload ends early"; return false; }
    uint64_t live_toks = 0, live_sb = 0;
    if (!peek_one(pos, live_toks, live_sb)) return false;
    uint64_t nc = 0;
    if (!read_u64(pos, nc)) return false;
    if (nc > (payload_end - pos) / 64) { error = "session file: checkpoint count exceeds payload"; return false; }
    if (nc > limits.max_checkpoints) { st.limit_exceeded = true; error = "session file: checkpoint count exceeds limit"; return false; }
    tokens_out.resize((size_t) nc);
    bytes_out.resize((size_t) nc);
    for (uint64_t i = 0; i < nc; ++i)
        if (!peek_one(pos, tokens_out[(size_t) i], bytes_out[(size_t) i])) return false;
    return true;
}

bool chain_read_layers_impl(
    const std::string& base_path,
    const std::vector<std::string>& segment_paths,
    const SessionFileIdentity& id,
    const std::function<bool(SavedConversation&& meta, size_t layer_count)>& on_meta,
    const std::function<bool(size_t layer_index, ConversationKv&& kv)>& on_layer,
    std::string& error,
    const SessionReadLimits& limits,
    const SessionChainReadOptions& chain_opt,
    bool whole_admit,
    SessionChainReadResult& res,
    SessionStatus& st,
    uint64_t already_admitted = 0) {
    error.clear();
    res = {};
    st = {};
    st.error = SessionError::invalid;
    if (segment_paths.size() >= (size_t) UINT32_MAX) {
        error = "session file: too many chained segments";
        return false;
    }

    // Step 1: peek base header and trailer (80 bytes I/O) to obtain base_payload_hash for segment linkage.
    SessionFileSummary base_peek;
    if (!file_inspect_impl(base_path, id, base_peek, error, /*verify_payload=*/false, limits, st)) return false;
    st = {};
    st.error = SessionError::invalid;

    // Step 2: verify every segment in O(1) RAM before delivering any metadata or layer 0.
    // Only keep lightweight per-segment briefs plus `first_seg` (needed in Step 3) and `prev_seg` (for continuity/admit).
    struct SegBrief {
        uint64_t file_bytes = 0;
        uint64_t payload_hash = 0;
        uint32_t seg_version = 0;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        std::vector<SessionCheckpointMeta> checkpoint_meta;
    };
    std::vector<SegBrief> seg_briefs;
    seg_briefs.reserve(segment_paths.size());
    SessionFileSummary first_seg, prev_seg;
    size_t first_kv_count = 0;
    uint64_t prev_hash = base_peek.payload_hash;
    for (size_t j = 0; j < segment_paths.size(); ++j) {
        SessionFileSummary ssum;
        std::string serr;
        SessionStatus sst;
        bool sok = segment_inspect_impl(segment_paths[j], id, prev_hash, (uint32_t) (j + 1), ssum, serr, limits, sst);
        if (sok && j > 0) {
            sok = seg_continues_prev(prev_seg, ssum, serr);
            if (!sok) sst.error = SessionError::invalid;
        }
        // Validate every checkpoint reference pointing to an earlier segment (source_seq in 1..j).
        for (size_t k = 0; sok && k < ssum.checkpoint_meta.size(); ++k) {
            auto& cm = ssum.checkpoint_meta[k];
            if (!cm.is_ref) continue;
            if (cm.source_seq > j) {
                sok = false;
                sst.error = SessionError::invalid;
                serr = "session segment: checkpoint reference source_seq out of range";
                break;
            }
            if (cm.source_seq >= 1) {
                const auto& src_list = seg_briefs[(size_t) (cm.source_seq - 1)].checkpoint_meta;
                if (cm.source_index >= src_list.size() || src_list[cm.source_index].is_ref ||
                    src_list[cm.source_index].token_count != cm.token_count ||
                    src_list[cm.source_index].content_hash != cm.content_hash) {
                    sok = false;
                    sst.error = SessionError::invalid;
                    serr = "session segment: checkpoint reference does not match inline origin";
                    break;
                }
                cm.state_bytes = src_list[cm.source_index].state_bytes;
            }
        }
        if (!sok) {
            // Never silently roll back a valid segment merely because caller SessionReadLimits were tighter than it.
            const bool can_rollback = (sst.error == SessionError::invalid && !sst.limit_exceeded) || sst.not_found;
            if (chain_opt.allow_tail_rollback && can_rollback) break;
            error = serr;
            st = sst;
            return false;
        }
        prev_hash = ssum.payload_hash;
        SegBrief brief;
        brief.file_bytes = ssum.file_bytes;
        brief.payload_hash = ssum.payload_hash;
        brief.seg_version = ssum.seg_version;
#ifdef STRATA_WITH_LOOP
        brief.loop_key = ssum.loop_key;
#endif
        brief.checkpoint_meta = ssum.checkpoint_meta;
        seg_briefs.push_back(std::move(brief));
        if (j == 0) {
            first_seg.geometry = ssum.geometry;
            first_seg.layer_lo = ssum.layer_lo;
            first_seg.layer_hi = ssum.layer_hi;
            first_seg.cvec = ssum.cvec;
            first_seg.base_tokens = ssum.base_tokens;
            first_seg.live = ssum.live;
            first_seg.kv = ssum.kv;
            first_kv_count = ssum.kv.size();
        }
        prev_seg = std::move(ssum);
    }
    const size_t used = seg_briefs.size();

    // Step 2a: if the final segment references any base checkpoint (source_seq == 0), peek base checkpoint sizes and
    // token counts in O(nc) header seeks (zero payload I/O) for exact RAM preflight and early range validation.
    if (used > 0) {
        bool has_base_ref = false;
        for (const auto& cm : prev_seg.checkpoint_meta)
            if (cm.is_ref && cm.source_seq == 0) { has_base_ref = true; break; }
        if (has_base_ref) {
            RawFile ck_peek_raw;
            uint64_t ck_sz = 0;
            if (!ck_peek_raw.open_session(base_path, ck_sz, false)) {
                st.error = ck_peek_raw.refused() ? SessionError::invalid : ck_peek_raw.kind();
                st.not_found = ck_peek_raw.missing();
                error = "session file: " + base_path + ": " + ck_peek_raw.error();
                return false;
            }
            if (ck_sz != base_peek.file_bytes) {
                error = "session file: base file size changed during read";
                return false;
            }
            std::vector<uint64_t> base_ck_toks, base_ck_bytes;
            if (!peek_base_checkpoints(ck_peek_raw, base_peek.file_bytes - kTrailer, limits,
                                       base_ck_toks, base_ck_bytes, error, st))
                return false;
            ck_peek_raw.close();
            for (auto& cm : prev_seg.checkpoint_meta) {
                if (!cm.is_ref || cm.source_seq != 0) continue;
                if (cm.source_index >= base_ck_toks.size() || base_ck_toks[cm.source_index] != cm.token_count) {
                    if (chain_opt.allow_tail_rollback) {
                        std::vector<std::string> shorter(segment_paths.begin(), segment_paths.begin() + (used - 1));
                        return chain_read_layers_impl(base_path, shorter, id, on_meta, on_layer, error, limits,
                                                      chain_opt, whole_admit, res, st, already_admitted);
                    }
                    error = "session segment: base checkpoint reference out of range or token count mismatch";
                    return false;
                }
                cm.state_bytes = base_ck_bytes[cm.source_index];
            }
        }
        // Compute exact resolved state_bytes for Step 2b RAM admission (live + all final checkpoints, inline or ref).
        uint64_t total_sb = prev_seg.live_state_bytes;
        for (const auto& cm : prev_seg.checkpoint_meta) total_sb = sat_add(total_sb, cm.state_bytes);
        prev_seg.state_bytes = total_sb;
    }

    // Step 2b: RAM admission preflight BEFORE any payload allocation (live, checkpoints, or K/V).
    uint64_t admitted_bytes = already_admitted;
    if (limits.admit) {
        uint64_t io_need = chain_buf_size(base_peek.file_bytes, kBaseChainBlock);
        for (size_t j = 0; j < used; ++j)
            io_need = sat_add(io_need, chain_buf_size(seg_briefs[j].file_bytes));
        uint64_t need = 0;
        if (used > 0) {
            uint64_t kv_need = 0;
            for (const auto& m : prev_seg.kv) {
                uint64_t lbytes = 0;
                for (uint64_t s : m.sizes) lbytes = sat_add(lbytes, s);
                kv_need = whole_admit ? sat_add(kv_need, lbytes) : std::max(kv_need, lbytes);
            }
            need = sat_add(sat_add(prev_seg.state_bytes, kv_need), sat_add(io_need, uint64_t(1) << 20));
        } else if (whole_admit) {
            need = sat_add(base_peek.file_bytes, sat_add(io_need, uint64_t(1) << 20));
        } else {
            uint64_t payload_need = base_peek.file_bytes;
            bool state_bounded = limits.max_checkpoints != UINT64_MAX && limits.max_tokens != UINT64_MAX;
            uint64_t one_cp = sat_mul(limits.max_tokens, 4 + 16);
            for (uint64_t b : limits.max_state_bytes) {
                if (b == UINT64_MAX) { state_bounded = false; break; }
                one_cp = sat_add(one_cp, b);
            }
            if (state_bounded && limits.max_kv_layers != UINT64_MAX &&
                limits.max_kv_bytes.size() >= limits.max_kv_layers && limits.max_kv_layers > 0) {
                uint64_t max_l = 0;
                bool kv_bounded = true;
                for (size_t L = 0; L < (size_t) limits.max_kv_layers; ++L) {
                    uint64_t lbytes = 0;
                    for (uint64_t b : limits.max_kv_bytes[L]) {
                        if (b == UINT64_MAX) { kv_bounded = false; break; }
                        lbytes = sat_add(lbytes, b);
                    }
                    if (!kv_bounded) break;
                    max_l = std::max(max_l, lbytes);
                }
                if (kv_bounded) {
                    const uint64_t meta_cap = sat_add(one_cp, sat_mul(limits.max_checkpoints, one_cp));
                    payload_need = std::min(payload_need, sat_add(meta_cap, max_l));
                }
            }
            need = sat_add(payload_need, sat_add(io_need, uint64_t(1) << 20));
        }
        if (need > admitted_bytes) {
            std::string why;
            if (!limits.admit(need, why)) {
                st.error = SessionError::memory;
                error = "session file: " + why;
                return false;
            }
            admitted_bytes = need;
        }
    }
    std::vector<SessionCheckpointMeta> final_ckpts = used > 0 ? std::move(prev_seg.checkpoint_meta) : std::vector<SessionCheckpointMeta>{};
    std::vector<bool> resolved(final_ckpts.size(), false);
    prev_seg = {};   // release last segment's summary vectors before payload allocations

    // Aggregate progress state declared BEFORE FileSource objects so its lifetime strictly exceeds their callbacks.
    std::vector<uint64_t> prog_done(1 + used, 0);
    uint64_t prog_sum = 0;
    uint64_t prog_total = base_peek.file_bytes;
    for (size_t j = 0; j < used; ++j) prog_total = sat_add(prog_total, seg_briefs[j].file_bytes);

    // Step 3: open base file for sequential streaming and read up to kv_count (right before Layer 0).
    RawFile base_raw;
    uint64_t base_size = 0;
    if (!base_raw.open_session(base_path, base_size, true)) {
        st.error = base_raw.refused() ? SessionError::invalid : base_raw.kind();
        st.not_found = base_raw.missing();
        error = "session file: " + base_path + ": " + base_raw.error();
        return false;
    }
    if (base_size != base_peek.file_bytes) {
        error = "session file: base file size changed during read";
        return false;
    }
    FileSource base_src(base_raw, chain_buf_size(base_size, kBaseChainBlock));
    if (!base_src.ok()) { st.error = SessionError::memory; error = "session file: " + base_src.error(); return false; }
    uint8_t bh[kHeader];
    if (!base_src.read(bh, kHeader)) { st.error = base_src.kind(); error = "session file: header read error: " + base_src.error(); return false; }
    uint64_t base_payload = 0;
    if (!parse_base_header(bh, base_size, id, base_payload, error)) return false;

    In base_in{&base_src, SessionHasher(0), base_payload, error, limits};
    auto fail_base_in = [&]() { st.error = base_in.kind; st.limit_exceeded = base_in.limit_exceeded; return false; };
    SavedConversation meta;
    for (auto& g : meta.geometry) if (!base_in.i64(g)) return fail_base_in();
    if (limits.geometry && *limits.geometry != meta.geometry) {
        st.limit_exceeded = true;
        error = "session file: saved with another model geometry than this runtime's";
        return false;
    }
    uint64_t cvec = 0;
    if (!base_in.i64(meta.layer_lo) || !base_in.i64(meta.layer_hi) || !base_in.u64(cvec)) return fail_base_in();
    if (limits.layer_range &&
        (limits.layer_range->first != meta.layer_lo || limits.layer_range->second != meta.layer_hi)) {
        st.limit_exceeded = true;
        error = "session file: saved with another layer range than this runtime's";
        return false;
    }
    if (cvec > 1) { error = "session file: invalid cvec flag"; return false; }
    meta.cvec = cvec == 1;

    auto rollback_to_base = [&]() {
        base_raw.close();
        first_seg = {};
        return chain_read_layers_impl(base_path, {}, id, on_meta, on_layer, error, limits, chain_opt,
                                      whole_admit, res, st, admitted_bytes);
    };
    auto rollback_tail = [&]() {
        base_raw.close();
        first_seg = {};
        std::vector<std::string> shorter(segment_paths.begin(), segment_paths.begin() + (used - 1));
        return chain_read_layers_impl(base_path, shorter, id, on_meta, on_layer, error, limits, chain_opt,
                                      whole_admit, res, st, admitted_bytes);
    };

    if (used == 0) {
        if (!get_checkpoint(base_in, meta.live)) return fail_base_in();
        uint64_t nc = 0;
        if (!base_in.count(nc, 64, limits.max_checkpoints)) return fail_base_in();
        meta.checkpoints.resize((size_t) nc);
        final_ckpts.resize((size_t) nc);
        for (size_t k = 0; k < meta.checkpoints.size(); ++k) {
            uint64_t ck_hash = 0;
            if (!get_checkpoint(base_in, meta.checkpoints[k], &ck_hash)) return fail_base_in();
            SessionCheckpointMeta cm;
            cm.is_ref = false;
            cm.source_seq = 0;
            cm.source_index = (uint32_t) k;
            cm.token_count = meta.checkpoints[k].ids.size();
            cm.content_hash = ck_hash;
            cm.state_bytes = session_checkpoint_state_bytes(meta.checkpoints[k]);
            cm.used = meta.checkpoints[k].used;
            final_ckpts[k] = cm;
        }
    } else {
        // Segments replace live and checkpoints; verify base compatibility, load any base checkpoints referenced by
        // the final segment directly into meta.checkpoints, and skip all other base state payloads in O(1) RAM.
        const bool hdr_match =
            meta.geometry == first_seg.geometry && meta.layer_lo == first_seg.layer_lo &&
            meta.layer_hi == first_seg.layer_hi && meta.cvec == first_seg.cvec;
        if (!hdr_match) {
            if (chain_opt.allow_tail_rollback) return rollback_to_base();
            error = "session segment: metadata does not match base";
            return false;
        }
        ConversationCheckpoint base_live_stub;
        if (!get_checkpoint_stub(base_in, base_live_stub)) return fail_base_in();
        if (base_live_stub.ids.size() != first_seg.base_tokens ||
            !std::equal(base_live_stub.ids.begin(), base_live_stub.ids.end(), first_seg.live.ids.begin()) ||
            !imgs_prefix_consistent(base_live_stub.imgs, first_seg.live.imgs, base_live_stub.ids.size())) {
            if (chain_opt.allow_tail_rollback) return rollback_to_base();
            error = "session segment: segment 1 does not extend base tokens or images";
            return false;
        }
        uint64_t nc = 0;
        if (!base_in.count(nc, 64, limits.max_checkpoints)) return fail_base_in();
        meta.checkpoints.resize(final_ckpts.size());
        for (uint64_t idx = 0; idx < nc; ++idx) {
            size_t first_dest = SIZE_MAX;
            for (size_t d = 0; d < final_ckpts.size(); ++d)
                if (final_ckpts[d].is_ref && final_ckpts[d].source_seq == 0 && final_ckpts[d].source_index == idx) {
                    first_dest = d;
                    break;
                }
            if (first_dest == SIZE_MAX) {
                if (!skip_checkpoint(base_in)) return fail_base_in();
            } else {
                uint64_t ck_hash = 0;
                if (!get_checkpoint(base_in, meta.checkpoints[first_dest], &ck_hash)) return fail_base_in();
                if (meta.checkpoints[first_dest].ids.size() != final_ckpts[first_dest].token_count ||
                    ck_hash != final_ckpts[first_dest].content_hash) {
                    if (chain_opt.allow_tail_rollback) return rollback_tail();
                    error = "session segment: referenced base checkpoint hash mismatch";
                    return false;
                }
                meta.checkpoints[first_dest].used = final_ckpts[first_dest].used;
                resolved[first_dest] = true;
                for (size_t d = first_dest + 1; d < final_ckpts.size(); ++d) {
                    if (final_ckpts[d].is_ref && final_ckpts[d].source_seq == 0 && final_ckpts[d].source_index == idx) {
                        if (meta.checkpoints[first_dest].ids.size() != final_ckpts[d].token_count ||
                            ck_hash != final_ckpts[d].content_hash) {
                            if (chain_opt.allow_tail_rollback) return rollback_tail();
                            error = "session segment: referenced base checkpoint hash mismatch";
                            return false;
                        }
                        meta.checkpoints[d] = meta.checkpoints[first_dest];
                        meta.checkpoints[d].used = final_ckpts[d].used;
                        resolved[d] = true;
                    }
                }
            }
        }
        for (size_t d = 0; d < final_ckpts.size(); ++d) {
            if (final_ckpts[d].is_ref && final_ckpts[d].source_seq == 0 && !resolved[d]) {
                if (chain_opt.allow_tail_rollback) return rollback_tail();
                error = "session segment: referenced base checkpoint index missing";
                return false;
            }
        }
    }

    uint64_t kv_count = 0;
    if (!base_in.count(kv_count, 96, limits.max_kv_layers)) return fail_base_in();
    if (used > 0) {
        if (kv_count != first_kv_count) {
            if (chain_opt.allow_tail_rollback) return rollback_to_base();
            error = "session segment: K/V layer count does not match base";
            return false;
        }
        // Pre-validate seg1's per-layer K/V layout, patch offsets, and exact base loop_key BEFORE on_meta
        // using O(kv_count) header seeks (no payload I/O, no false positives).
        RawFile kv_peek_raw;
        uint64_t peek_sz = 0;
        if (!kv_peek_raw.open_session(base_path, peek_sz, false)) {
            st.error = kv_peek_raw.refused() ? SessionError::invalid : kv_peek_raw.kind();
            st.not_found = kv_peek_raw.missing();
            error = "session file: " + base_path + ": " + kv_peek_raw.error();
            return false;
        }
        if (peek_sz != base_size) {
            error = "session file: base file size changed during read";
            return false;
        }
        uint64_t pos = kHeader + (base_payload - base_in.left);
        const uint64_t payload_end = kHeader + base_payload;
        for (size_t L = 0; L < (size_t) kv_count; ++L) {
            if (payload_end - pos < 56) { error = "session file: truncated K/V header"; return false; }
            uint8_t khb[56];
            if (!kv_peek_raw.read_at(pos, khb, 56)) {
                st.error = kv_peek_raw.kind();
                error = "session file: K/V header read error: " + kv_peek_raw.error();
                return false;
            }
            pos += 56;
            int64_t kh[7];
            std::memcpy(kh, khb, 56);
            if (kh[0] < INT32_MIN || kh[0] > INT32_MAX) { error = "session file: invalid K/V format"; return false; }
            const auto& sm = first_seg.kv[L];
            bool seg1_ok = (int) kh[0] == sm.format && kh[2] == sm.heads && kh[3] == sm.head_dim &&
                           kh[4] == sm.page_size && kh[6] == sm.idx_dim &&
                           sm.cells >= kh[1] && sm.pooled_rows >= kh[5];
            for (size_t p = 0; p < 5; ++p) {
                if (payload_end - pos < 8) { error = "session file: truncated K/V part size"; return false; }
                uint8_t szb[8];
                if (!kv_peek_raw.read_at(pos, szb, 8)) {
                    st.error = kv_peek_raw.kind();
                    error = "session file: K/V size read error: " + kv_peek_raw.error();
                    return false;
                }
                pos += 8;
                uint64_t bsz = 0;
                std::memcpy(&bsz, szb, 8);
                const uint64_t lim = L < limits.max_kv_bytes.size() ? limits.max_kv_bytes[L][p] : UINT64_MAX;
                if (bsz > lim || bsz > payload_end - pos) {
                    st.limit_exceeded = bsz > lim;
                    error = "session file: K/V part size exceeds payload or limit";
                    return false;
                }
                seg1_ok = seg1_ok && sm.sizes[p] >= bsz && sm.patch_offsets[p] <= bsz && sm.patch_offsets[p] <= sm.sizes[p];
                pos += bsz;
            }
            if (!seg1_ok) {
                kv_peek_raw.close();
                if (chain_opt.allow_tail_rollback) return rollback_to_base();
                error = "session segment: K/V layer metadata or patch offset does not match base";
                return false;
            }
        }
        const uint64_t rem = payload_end - pos;
#ifdef STRATA_WITH_LOOP
        uint64_t exact_base_lk = 0;
        if (rem == 16) {
            uint8_t lkbuf[16];
            if (!kv_peek_raw.read_at(pos, lkbuf, 16)) {
                st.error = kv_peek_raw.kind();
                error = "session file: trailing field read error: " + kv_peek_raw.error();
                return false;
            }
            uint64_t magic = 0, lk = 0;
            std::memcpy(&magic, lkbuf, 8);
            std::memcpy(&lk, lkbuf + 8, 8);
            if (magic != 0x4c4f4f504b455931ull) { error = "session file: invalid trailing payload bytes"; return false; }
            exact_base_lk = lk;
        } else if (rem != 0) {
            error = "session file: payload has unparsed bytes";
            return false;
        }
        if (exact_base_lk != seg_briefs[0].loop_key) {
            kv_peek_raw.close();
            if (chain_opt.allow_tail_rollback) return rollback_to_base();
            error = "session segment: loop_key does not match base";
            return false;
        }
#else
        if (rem != 0) { error = "session file: payload has unparsed bytes"; return false; }
#endif
    }
    first_seg = {};   // no summary token vectors remain alive during payload streaming

    auto wire_progress = [&](FileSource& src, size_t slot) {
        if (!limits.progress) return;
        src.expected = prog_total;
        const uint64_t already = src.total_read();
        if (already > 0) {
            prog_done[slot] = already;
            prog_sum = sat_add(prog_sum, already);
            limits.progress(std::min(prog_sum, prog_total), prog_total);
        }
        src.progress.emplace(SessionProgress([&limits, &prog_done, &prog_sum, prog_total, slot](uint64_t done, uint64_t) {
            if (done > prog_done[slot]) {
                prog_sum = sat_add(prog_sum, done - prog_done[slot]);
                prog_done[slot] = done;
                limits.progress(std::min(prog_sum, prog_total), prog_total);
            }
        }));
    };
    wire_progress(base_src, 0);

    // Step 4: open each verified segment and position its reader right before Layer 0.
    // The last segment's live and checkpoints populate `meta`; earlier segments' state payloads are skipped.
    std::vector<std::unique_ptr<RawFile>> seg_raws;
    std::vector<std::unique_ptr<FileSource>> seg_srcs;
    std::vector<std::unique_ptr<In>> seg_ins;
    seg_raws.reserve(used);
    seg_srcs.reserve(used);
    seg_ins.reserve(used);
    uint64_t total_file_bytes = base_size;

    for (size_t j = 0; j < used; ++j) {
        auto rf = std::make_unique<RawFile>();
        uint64_t ssz = 0;
        if (!rf->open_session(segment_paths[j], ssz, true)) {
            st.error = rf->refused() ? SessionError::invalid : rf->kind();
            st.not_found = rf->missing();
            error = "session segment: " + segment_paths[j] + ": " + rf->error();
            return false;
        }
        if (ssz != seg_briefs[j].file_bytes) {
            error = "session segment: segment file size changed during read";
            return false;
        }
        auto fs = std::make_unique<FileSource>(*rf, chain_buf_size(ssz));
        if (!fs->ok()) { st.error = SessionError::memory; error = "session segment: " + fs->error(); return false; }
        wire_progress(*fs, 1 + j);
        total_file_bytes = sat_add(total_file_bytes, ssz);
        uint8_t sh[kHeader];
        if (!fs->read(sh, kHeader)) { st.error = fs->kind(); error = "session segment: header read error: " + fs->error(); return false; }
        uint64_t spayload = 0, sparent = 0;
        uint32_t sseq = 0, sver = 0;
        const uint64_t exp_parent = j == 0 ? base_peek.payload_hash : seg_briefs[j - 1].payload_hash;
        if (!parse_seg_header(sh, ssz, id, exp_parent, (uint32_t) (j + 1), spayload, sparent, sseq, sver, error))
            return false;
        if (sver != seg_briefs[j].seg_version) {
            error = "session segment: segment version changed during read";
            return false;
        }
        const size_t min_cp_elem = sver == kSegVersionV1 ? 64 : kCkptRefBytes;
        auto sin = std::make_unique<In>(In{fs.get(), SessionHasher(0), spayload, error, limits});
        auto fail_sin = [&]() { st.error = sin->kind; st.limit_exceeded = sin->limit_exceeded; return false; };
        std::array<int64_t, 18> sg{};
        for (auto& g : sg) if (!sin->i64(g)) return fail_sin();
        int64_t slo = 0, shi = 0;
        uint64_t scvec = 0, sbt = 0;
        if (!sin->i64(slo) || !sin->i64(shi) || !sin->u64(scvec) || !sin->u64(sbt)) return fail_sin();
        if (j + 1 == used) {
            if (!get_checkpoint(*sin, meta.live)) return fail_sin();
            uint64_t nc = 0;
            if (!sin->count(nc, min_cp_elem, limits.max_checkpoints)) return fail_sin();
            if (nc != final_ckpts.size()) {
                error = "session segment: checkpoint count changed during read";
                return false;
            }
            for (size_t k = 0; k < (size_t) nc; ++k) {
                bool is_ref = false;
                if (sver == kSegVersionV2) {
                    uint8_t kind = 0;
                    if (!sin->raw(&kind, 1)) return fail_sin();
                    if (kind == 1) is_ref = true;
                    else if (kind != 0) { error = "session segment: invalid checkpoint entry kind"; return false; }
                }
                if (is_ref) {
                    SessionCheckpointMeta rmeta;
                    if (!read_ckpt_ref(*sin, sseq, rmeta)) return fail_sin();
                    if (!resolved[k] || rmeta.source_seq != final_ckpts[k].source_seq ||
                        rmeta.source_index != final_ckpts[k].source_index ||
                        rmeta.token_count != final_ckpts[k].token_count ||
                        rmeta.content_hash != final_ckpts[k].content_hash) {
                        error = "session segment: unresolved or mismatched checkpoint reference";
                        return false;
                    }
                    meta.checkpoints[k].used = rmeta.used;
                } else {
                    uint64_t ck_hash = 0;
                    if (!get_checkpoint(*sin, meta.checkpoints[k], &ck_hash)) return fail_sin();
                    if (meta.checkpoints[k].ids.size() != final_ckpts[k].token_count ||
                        ck_hash != final_ckpts[k].content_hash) {
                        error = "session segment: inline checkpoint changed during read";
                        return false;
                    }
                    resolved[k] = true;
                }
            }
            for (size_t k = 0; k < resolved.size(); ++k)
                if (!resolved[k]) { error = "session segment: unresolved checkpoint"; return false; }
#ifdef STRATA_WITH_LOOP
            meta.loop_key = seg_briefs[j].loop_key;
#endif
        } else {
            if (!skip_checkpoint(*sin)) return fail_sin();
            uint64_t nc = 0;
            if (!sin->count(nc, min_cp_elem, limits.max_checkpoints)) return fail_sin();
            for (uint64_t idx = 0; idx < nc; ++idx) {
                bool is_ref = false;
                if (sver == kSegVersionV2) {
                    uint8_t kind = 0;
                    if (!sin->raw(&kind, 1)) return fail_sin();
                    if (kind == 1) is_ref = true;
                    else if (kind != 0) { error = "session segment: invalid checkpoint entry kind"; return false; }
                }
                if (is_ref) {
                    SessionCheckpointMeta dummy;
                    if (!read_ckpt_ref(*sin, sseq, dummy)) return fail_sin();
                    continue;
                }
                size_t first_dest = SIZE_MAX;
                for (size_t d = 0; d < final_ckpts.size(); ++d)
                    if (final_ckpts[d].is_ref && final_ckpts[d].source_seq == sseq && final_ckpts[d].source_index == idx) {
                        first_dest = d;
                        break;
                    }
                if (first_dest == SIZE_MAX) {
                    if (!skip_checkpoint(*sin)) return fail_sin();
                } else {
                    uint64_t ck_hash = 0;
                    if (!get_checkpoint(*sin, meta.checkpoints[first_dest], &ck_hash)) return fail_sin();
                    if (meta.checkpoints[first_dest].ids.size() != final_ckpts[first_dest].token_count ||
                        ck_hash != final_ckpts[first_dest].content_hash) {
                        error = "session segment: referenced checkpoint hash mismatch during read";
                        return false;
                    }
                    meta.checkpoints[first_dest].used = final_ckpts[first_dest].used;
                    resolved[first_dest] = true;
                    for (size_t d = first_dest + 1; d < final_ckpts.size(); ++d) {
                        if (final_ckpts[d].is_ref && final_ckpts[d].source_seq == sseq && final_ckpts[d].source_index == idx) {
                            if (meta.checkpoints[first_dest].ids.size() != final_ckpts[d].token_count ||
                                ck_hash != final_ckpts[d].content_hash) {
                                error = "session segment: referenced checkpoint hash mismatch during read";
                                return false;
                            }
                            meta.checkpoints[d] = meta.checkpoints[first_dest];
                            meta.checkpoints[d].used = final_ckpts[d].used;
                            resolved[d] = true;
                        }
                    }
                }
            }
        }
        uint64_t snkv = 0;
        if (!sin->count(snkv, 136, limits.max_kv_layers) || snkv != kv_count) {
            st.error = sin->kind;
            st.limit_exceeded = sin->limit_exceeded;
            if (error.empty()) error = "session segment: K/V layer count mismatch";
            return false;
        }
        seg_raws.push_back(std::move(rf));
        seg_srcs.push_back(std::move(fs));
        seg_ins.push_back(std::move(sin));
    }

    // Step 5: deliver metadata before streaming layers.
    if (on_meta && !on_meta(std::move(meta), (size_t) kv_count)) {
        st.error = SessionError::none;
        if (error.empty()) error = "session file: read cancelled by caller";
        return false;
    }

    // Step 7: stream one complete layer at a time across base + all valid segments.
    res.kv.clear();
    res.kv.reserve((size_t) kv_count);
    std::vector<uint64_t> seg_sz(used), seg_off(used);
    for (size_t L = 0; L < kv_count; ++L) {
        base_in.kv_layer = L;
        ConversationKv layer_kv;
        int64_t bf = 0, bc = 0, bhds = 0, bhd = 0, bps = 0, bpr = 0, bid = 0;
        if (!base_in.i64(bf) || !base_in.i64(bc) || !base_in.i64(bhds) || !base_in.i64(bhd) ||
            !base_in.i64(bps) || !base_in.i64(bpr) || !base_in.i64(bid)) { st.error = base_in.kind; return false; }
        if (bf < INT32_MIN || bf > INT32_MAX) { error = "session file: invalid K/V format"; return false; }
        layer_kv.format = (int) bf;
        layer_kv.cells = bc;
        layer_kv.heads = bhds;
        layer_kv.head_dim = bhd;
        layer_kv.page_size = bps;
        layer_kv.pooled_rows = bpr;
        layer_kv.idx_dim = bid;

        int64_t prev_cells = bc, prev_pooled = bpr;
        for (size_t j = 0; j < used; ++j) {
            seg_ins[j]->kv_layer = L;
            int64_t sf = 0, sc = 0, shds = 0, shd = 0, sps = 0, spr = 0, sid = 0;
            if (!seg_ins[j]->i64(sf) || !seg_ins[j]->i64(sc) || !seg_ins[j]->i64(shds) || !seg_ins[j]->i64(shd) ||
                !seg_ins[j]->i64(sps) || !seg_ins[j]->i64(spr) || !seg_ins[j]->i64(sid)) {
                st.error = seg_ins[j]->kind; return false;
            }
            if (sf != bf || shds != bhds || shd != bhd || sps != bps || sid != bid ||
                sc < prev_cells || spr < prev_pooled) {
                error = "session segment: K/V layer metadata does not match base";
                return false;
            }
            prev_cells = sc;
            prev_pooled = spr;
            if (j + 1 == used) {
                layer_kv.cells = sc;
                layer_kv.pooled_rows = spr;
            }
        }

        const std::array<ConversationBuffer*, 5> dst = {
            &layer_kv.k, &layer_kv.v, &layer_kv.k_scale, &layer_kv.v_scale, &layer_kv.pooled};
        SessionKvMeta lm;
        lm.format = layer_kv.format;
        lm.cells = layer_kv.cells;
        lm.heads = layer_kv.heads;
        lm.head_dim = layer_kv.head_dim;
        lm.page_size = layer_kv.page_size;
        lm.pooled_rows = layer_kv.pooled_rows;
        lm.idx_dim = layer_kv.idx_dim;
        for (size_t p = 0; p < 5; ++p) {
            const uint64_t lim = L < limits.max_kv_bytes.size() ? limits.max_kv_bytes[L][p] : UINT64_MAX;
            uint64_t base_part_sz = 0;
            if (!base_in.count(base_part_sz, 1, lim)) return fail_base_in();
            uint64_t prev_part_sz = base_part_sz;
            for (size_t j = 0; j < used; ++j) {
                if (!seg_ins[j]->u64(seg_sz[j]) || !seg_ins[j]->u64(seg_off[j])) {
                    st.error = seg_ins[j]->kind;
                    st.limit_exceeded = seg_ins[j]->limit_exceeded;
                    return false;
                }
                if (seg_sz[j] > lim || seg_sz[j] > (uint64_t) std::numeric_limits<size_t>::max()) {
                    st.limit_exceeded = seg_sz[j] > lim;
                    error = "session segment: K/V part size exceeds limit";
                    return false;
                }
                if (seg_sz[j] < prev_part_sz || seg_off[j] > prev_part_sz || seg_off[j] > seg_sz[j]) {
                    error = "session segment: invalid K/V patch range";
                    return false;
                }
                prev_part_sz = seg_sz[j];
            }
            const uint64_t final_sz = used > 0 ? seg_sz[used - 1] : base_part_sz;
            lm.sizes[p] = final_sz;
            dst[p]->resize_for_overwrite((size_t) final_sz);
            if (!base_in.buffer_into(*dst[p], 0, (size_t) base_part_sz)) { st.error = base_in.kind; return false; }
            for (size_t j = 0; j < used; ++j) {
                const size_t plen = (size_t) (seg_sz[j] - seg_off[j]);
                if (!seg_ins[j]->buffer_into(*dst[p], (size_t) seg_off[j], plen)) {
                    st.error = seg_ins[j]->kind; return false;
                }
            }
        }
        res.kv.push_back(lm);

        if (on_layer && !on_layer(L, std::move(layer_kv))) {
            st.error = SessionError::none;
            if (error.empty()) error = "session file: read cancelled by caller";
            return false;
        }
    }

    // Step 8: verify trailing fields, payload checksums, and end markers for base and every opened segment.
    uint64_t base_loop_key = 0;
#ifdef STRATA_WITH_LOOP
    if (base_in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!base_in.u64(magic) || !base_in.u64(lk)) { st.error = base_in.kind; return false; }
        if (magic != 0x4c4f4f504b455931ull) { error = "session file: invalid trailing payload bytes"; return false; }
        base_loop_key = lk;
    }
#endif
    if (base_in.left) { error = "session file: payload has unparsed bytes"; return false; }
    uint8_t bt[kTrailer];
    if (!base_src.read(bt, kTrailer)) { st.error = base_src.kind(); error = "session file: trailer read error: " + base_src.error(); return false; }
    uint64_t bph = 0;
    std::memcpy(&bph, bt, 8);
    if (bph != base_in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(bt + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    if (bph != base_peek.payload_hash) { error = "session file: base file changed during read"; return false; }

    for (size_t j = 0; j < used; ++j) {
#ifdef STRATA_WITH_LOOP
        uint64_t slk = 0;
        if (seg_ins[j]->left == 16) {
            uint64_t magic = 0;
            if (!seg_ins[j]->u64(magic) || !seg_ins[j]->u64(slk)) { st.error = seg_ins[j]->kind; return false; }
            if (magic != 0x4c4f4f504b455931ull) { error = "session segment: invalid trailing payload bytes"; return false; }
        }
        if (slk != base_loop_key) { error = "session segment: loop_key does not match base"; return false; }
#endif
        if (seg_ins[j]->left) { error = "session segment: payload has unparsed bytes"; return false; }
        uint8_t st_buf[kTrailer];
        if (!seg_srcs[j]->read(st_buf, kTrailer)) {
            st.error = seg_srcs[j]->kind();
            error = "session segment: trailer read error: " + seg_srcs[j]->error();
            return false;
        }
        uint64_t sph = 0;
        std::memcpy(&sph, st_buf, 8);
        if (sph != seg_ins[j]->hash.digest() || sph != seg_briefs[j].payload_hash) {
            error = "session segment: payload checksum mismatch";
            return false;
        }
        if (std::memcmp(st_buf + 8, kSegEnd, 8) != 0) { error = "session segment: bad end marker"; return false; }
    }

    res.bytes = (size_t) total_file_bytes;
    res.used_segments = used;
    res.tail_hash = used > 0 ? seg_briefs[used - 1].payload_hash : bph;
    res.checkpoint_meta = std::move(final_ckpts);
    for (auto& cm : res.checkpoint_meta) cm.is_ref = false;   // resolved origin metadata
#ifdef STRATA_WITH_LOOP
    res.loop_key = used > 0 ? seg_briefs[used - 1].loop_key : base_loop_key;
#endif
    st.error = SessionError::none;
    st.payload_hash = res.tail_hash;
    return true;
}
} // namespace

bool session_summary_continues(const SessionFileSummary& prev, const SessionFileSummary& cur, std::string& error) {
    return seg_continues_prev(prev, cur, error);
}

uint64_t session_segment_size(const SavedConversation& image, const std::vector<SessionKvPatchPlan>& plan,
                              const std::vector<SessionCheckpointMeta>* ckpt_plan) {
    if (has_stage_parts(image) || plan.size() != image.kv.size()) return 0;
    Out sizing;
    put_segment_payload(sizing, image, nullptr, plan, 0, 0, ckpt_plan);
    if (!sizing.ok || sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer) return 0;
    return kHeader + sizing.n + kTrailer;
}

uint64_t session_segment_size(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                              const std::vector<SessionKvPatchPlan>& plan,
                              const std::vector<SessionCheckpointMeta>* ckpt_plan) {
    if (has_stage_parts(meta) || !meta.kv.empty() || plan.size() != sources.size()) return 0;
    Out sizing;
    put_segment_payload(sizing, meta, &sources, plan, 0, 0, ckpt_plan);
    if (!sizing.ok || sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer) return 0;
    return kHeader + sizing.n + kTrailer;
}

bool session_segment_write(const std::string& path, const SavedConversation& image,
                           const std::vector<SessionKvPatchPlan>& plan, const SessionFileIdentity& id,
                           uint64_t parent_hash, uint32_t seq, uint64_t base_tokens,
                           size_t& bytes, std::string& error,
                           const SessionWriteOptions& options, SessionStatus* status,
                           const std::vector<SessionCheckpointMeta>* ckpt_plan) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = segment_write_impl(path, image, nullptr, plan, id, parent_hash, seq, base_tokens, bytes, error, options, st, ckpt_plan);
    } catch (const std::bad_alloc&) {
        error = "session segment: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

bool session_segment_write(const std::string& path, const SavedConversation& meta,
                           const std::vector<SessionKvSource>& sources,
                           const std::vector<SessionKvPatchPlan>& plan, const SessionFileIdentity& id,
                           uint64_t parent_hash, uint32_t seq, uint64_t base_tokens,
                           size_t& bytes, std::string& error,
                           const SessionWriteOptions& options, SessionStatus* status,
                           const std::vector<SessionCheckpointMeta>* ckpt_plan) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = segment_write_impl(path, meta, &sources, plan, id, parent_hash, seq, base_tokens, bytes, error, options, st, ckpt_plan);
    } catch (const std::bad_alloc&) {
        error = "session segment: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

bool session_file_inspect(const std::string& path, const SessionFileIdentity& id, SessionFileSummary& summary,
                          std::string& error, bool verify_payload,
                          const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = file_inspect_impl(path, id, summary, error, verify_payload, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while inspecting " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

bool session_segment_inspect(const std::string& path, const SessionFileIdentity& id,
                             uint64_t expected_parent_hash, uint32_t expected_seq,
                             SessionFileSummary& summary, std::string& error,
                             const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = segment_inspect_impl(path, id, expected_parent_hash, expected_seq, summary, error, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session segment: out of memory while inspecting " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

bool session_chain_read_layers(
    const std::string& base_path,
    const std::vector<std::string>& segment_paths,
    const SessionFileIdentity& id,
    const std::function<bool(SavedConversation&& meta, size_t layer_count)>& on_meta,
    const std::function<bool(size_t layer_index, ConversationKv&& kv)>& on_layer,
    std::string& error,
    const SessionReadLimits& limits,
    const SessionChainReadOptions& chain_opt,
    SessionChainReadResult* result,
    SessionStatus* status) {
    SessionChainReadResult res;
    SessionStatus st;
    bool ok = false;
    try {
        ok = chain_read_layers_impl(base_path, segment_paths, id, on_meta, on_layer, error, limits, chain_opt,
                                    /*whole_admit=*/false, res, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading chain " + base_path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (result && ok) *result = res;
    if (status) *status = st;
    return ok;
}

bool session_chain_read(
    const std::string& base_path,
    const std::vector<std::string>& segment_paths,
    const SessionFileIdentity& id,
    SavedConversation& image,
    std::string& error,
    const SessionReadLimits& limits,
    const SessionChainReadOptions& chain_opt,
    SessionChainReadResult* result,
    SessionStatus* status) {
    SessionChainReadResult res;
    SessionStatus st;
    bool ok = false;
    try {
        SavedConversation parsed;
        const bool streamed = static_cast<bool>(limits.on_kv_layer);
        bool refused_layer = false;
        std::string refused_err;
        SessionReadLimits inner_limits = limits;
        if (streamed) inner_limits.admit = nullptr;   // streamed: never the whole file in RAM (matches session_file_read)
        ok = chain_read_layers_impl(
            base_path, segment_paths, id,
            [&](SavedConversation&& meta, size_t layer_count) {
                parsed = std::move(meta);
                parsed.kv.clear();
                if (streamed) parsed.kv.resize(layer_count);   // matches session_file_read: head.kv.size() == layer_count
                else parsed.kv.reserve(layer_count);
                return true;
            },
            [&](size_t layer_idx, ConversationKv&& kv) {
                if (streamed) {
                    std::string why;
                    if (!limits.on_kv_layer(parsed, layer_idx, kv, why)) {
                        refused_layer = true;
                        refused_err = "session file: K/V layer " + std::to_string(layer_idx) + " refused: " + why;
                        return false;
                    }
                    return true;   // kv buffers are freed immediately on return
                }
                parsed.kv.push_back(std::move(kv));
                return true;
            },
            error, inner_limits, chain_opt, /*whole_admit=*/!streamed, res, st);
        if (refused_layer) {
            error = std::move(refused_err);
            st.error = SessionError::invalid;
            ok = false;
        }
        if (ok) {
#ifdef STRATA_WITH_LOOP
            parsed.loop_key = res.loop_key;
#endif
            image = std::move(parsed);
        }
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading chain " + base_path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (result && ok) *result = res;
    if (status) *status = st;
    return ok;
}

} // namespace strata::core
