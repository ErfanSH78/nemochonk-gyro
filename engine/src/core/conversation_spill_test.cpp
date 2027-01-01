// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#if defined(STRATA_Q4_LITE)
#include "strata/core/conversation_memory.hpp"
#endif
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <stdexcept>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <random>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>

// the live limits: at most 16 segments, together at most the size of the base file
static_assert(strata::core::ConversationSpill::kMaxChainSegments == 16 &&
              strata::core::ConversationSpill::kMaxChainBytesRatioDenom == 1);
#endif

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
constexpr uint64_t GiB = uint64_t(1) << 30;
void touch(const fs::path& p) { std::ofstream(p) << "x"; }
}  // namespace

int main() {
    // the budget: min(32 GiB, 25% of the free space), never into the floor
    check(spill_default_budget(400 * GiB, 4 * GiB) == 32 * GiB, "400 GiB free: 32 GiB");
    check(spill_default_budget(40 * GiB, 4 * GiB) == 10 * GiB, "40 GiB free: a quarter, 10 GiB");
    check(spill_default_budget(5 * GiB, 4 * GiB) == 1 * GiB, "5 GiB free, floor 4: the 1 GiB above the floor");
    check(spill_default_budget(4 * GiB, 4 * GiB) == 0 && spill_default_budget(3 * GiB, 4 * GiB) == 0, "at or under the floor: none");
    SpillBudget b{10 * GiB, 0, 0};
    check(b.reserve(6 * GiB) && !b.reserve(5 * GiB) && b.reserve(4 * GiB), "reservations count until the writes end");
    b.finish(6 * GiB, 5 * GiB);
    check(b.used == 5 * GiB && b.reserved == 4 * GiB && !b.over(), "a write ends: its reservation goes, its bytes stay");
    b.finish(4 * GiB, 0);
    check(b.used == 5 * GiB && b.reserved == 0, "a failed write leaves nothing");
    check(!b.reserve(6 * GiB) && b.reserve(5 * GiB), "the cap includes what is written");
    b.finish(5 * GiB, 6 * GiB);
    check(b.over(), "a file larger than its reservation shows as over the cap");
    b.drop(6 * GiB);
    check(!b.over() && b.used == 5 * GiB, "a dropped entry gives its bytes back");
    check(!SpillBudget{0, 0, 0}.reserve(1), "no budget: nothing");

    // the names a clean may touch
    check(spill_detail::is_namespace_name("123-0123456789abcdef"), "pid-16 hex");
    for (const char* n : {"123-0123456789ABCDEF", "123-0123456789abcde", "-0123456789abcdef", "12a-0123456789abcdef",
                          "notes", "123-0123456789abcdef0", "123_0123456789abcdef"})
        check(!spill_detail::is_namespace_name(n), n);

    // the folders: two live engines on one root keep each other's folder; a dead one's goes; nothing else is touched
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(std::random_device{}()));
    {   // restart sizing through spill_start (the start generate.cpp runs): a persistent tier's own files lower the disk's
        // free space; its next start counts them back, so a tier that filled the disk to its floor keeps every entry, and
        // the 64 MiB minimum is judged with them.  Simulated disk: free space is what the tier's files leave of `disk`.
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {tag, tag + 1};
            s.live.gdn.assign(8 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        const fs::path sroot = fs::temp_directory_path() / ("strata-spill-start-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{5, 6};
        constexpr uint64_t MiB = uint64_t(1) << 20, disk = 400 * MiB;
        uint64_t others = 0;   // what other programs take of the disk
        auto on_disk = [&] {
            uint64_t b = 0; std::error_code e2;
            for (auto it = fs::recursive_directory_iterator(sroot, e2); !e2 && it != fs::recursive_directory_iterator(); it.increment(e2))
                if (it->is_regular_file(e2)) b += it->file_size(e2);
            return b;
        };
        auto metas = [&] {
            size_t n = 0; std::error_code e2;
            for (auto it = fs::recursive_directory_iterator(sroot, e2); !e2 && it != fs::recursive_directory_iterator(); it.increment(e2))
                n += it->path().extension() == ".meta";
            return n;
        };
        auto avail = [&] { return disk - on_disk() - others; };
        std::string e, why;
        // a first run fills the tier; returns what it kept
        auto fill = [&](int64_t flag, uint64_t floor, int n) {
            fs::remove_all(sroot, ec);
            others = 0;
            ConversationSpill s;
            const uint64_t cap = spill_start(s, sroot, avail(), flag, floor, &id, why);
            for (int i = 0; cap && i < n; ++i) s.put(img(10 * (i + 1)), id, e);
            return std::make_pair(cap, s.size());
        };
        auto restart = [&](int64_t flag, uint64_t floor, size_t* adopted, uint64_t* cap) {
            ConversationSpill s;
            size_t cleaned = 0;
            *adopted = 0;
            *cap = spill_start(s, sroot, avail(), flag, floor, &id, why, &cleaned, adopted);
            return s.enabled();
        };
        size_t adopted = 0;
        uint64_t cap = 0;
        {   // fixture D: explicit flag, the reopened cap from free space alone falls under the minimum
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            check(cap1 == 100 * MiB && kept >= 9, "start: explicit flag, first run fills the tier");
            check(spill_start_cap(avail(), 100, 290 * MiB) < kSpillMinCap, "start: from free space alone the restart is under the minimum");
            for (int run = 0; run < 3; ++run)
                check(restart(100, 290 * MiB, &adopted, &cap) && adopted == kept && cap == cap1, "start: D, every restart keeps all and the cap");
            others = 30 * MiB;   // another program takes space: the oldest go, the floor holds
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted < kept && cap < cap1 && on_disk() + others + 290 * MiB <= disk + MiB,
                  "start: space taken by others: the oldest go, the floor holds");
            const size_t left = metas();
            others = 120 * MiB;  // genuinely under the minimum even with the tier's own files: off, nothing removed
            check(!restart(100, 290 * MiB, &adopted, &cap) && cap == 0 && metas() == left && adopted == 0,
                  "start: genuinely full: the tier stays off and keeps its files");
            others = 0;
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted == left, "start: space back: the kept files are adopted");
        }
        {   // fixture F: the flag above free - floor, the tier fills to the floor
            const auto [cap1, kept] = fill(1000, 290 * MiB, 16);
            check(cap1 == 110 * MiB && kept >= 10, "start: flag above free space, first run fills to the floor");
            check(restart(1000, 290 * MiB, &adopted, &cap) && adopted == kept && cap == cap1, "start: F, the restart keeps all");
        }
        {   // the automatic size (a quarter of free space), filled to its cap
            const auto [cap1, kept] = fill(-1, 0, 16);
            check(cap1 == 100 * MiB && kept >= 9, "start: default size, first run fills the tier");
            check(spill_start_cap(avail(), -1, 0) < kept * 8 * MiB, "start: from free space alone the default would drop entries");
            check(restart(-1, 0, &adopted, &cap) && adopted == kept && cap + MiB >= cap1, "start: default, the restart keeps all");
        }
        {   // a leftover in the folder is not the tier's: not credited, removed by the start
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, &id, why) > 0, "start: open to find the folder");
            const fs::path dir = s.dir();
            s.close();
            const uint64_t own = ConversationSpill::retained_bytes(sroot, id);
            { std::ofstream(dir / "conv-999.session.tmp") << std::string(4 << 20, 'x'); }
            check(ConversationSpill::retained_bytes(sroot, id) == own && own > kept * 8 * MiB, "start: a leftover is not counted");
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted == kept && !fs::exists(dir / "conv-999.session.tmp"),
                  "start: the leftover is removed, every entry kept");
            (void) cap1;
        }
        {   // the folder held by another engine: its files are not credited; under the minimum, nothing of it is touched
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            const fs::path dir = sroot / spill_detail::persist_name(id.model);
            const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
            check(h != spill_detail::no_lock() && ConversationSpill::retained_bytes(sroot, id) == 0, "start: a held folder counts nothing");
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, &id, why) == 0 && !s.enabled() && metas() == kept,
                  "start: held folder and a full disk: off, its files untouched");
            spill_detail::unlock(h);
            (void) cap1;
        }
        {   // a per-process tier (no persist): sizing as before, from free space alone
            fs::remove_all(sroot, ec);
            others = 0;
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, nullptr, why) == 100 * MiB && !s.persistent(), "start: per-process, the flag");
            s.close();
            others = 300 * MiB;
            ConversationSpill t;
            check(spill_start(t, sroot, avail(), 100, 290 * MiB, nullptr, why) == 0 && why == "the disk is full", "start: per-process, full disk: off");
        }
        fs::remove_all(sroot, ec);
    }
    {   // --conversation-spill-persist: a stable folder per model fingerprint; entries survive a restart, LRU at the cap, a grown conversation replaces its prefix
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);
            s.cvec = true;
            return s;
        };
        const fs::path proot = fs::temp_directory_path() / ("strata-spill-persist-" + std::to_string(std::random_device{}()));
        fs::remove_all(proot, ec);
        const SessionFileIdentity A{0xa1, 5}, B{0xb2, 5}, A2{0xa1, 6};
        const uint64_t cap = uint64_t(5) << 20;   // three entries (about 1 MiB each, 2 MiB reserved per write)
        std::string e;
        size_t cleaned = 0, adopted = 99;
        {   // run 0: another model leaves an entry
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && s.persistent() && adopted == 0, "persist: a first run on a new root");
            check(s.put(img({90, 91}, 1), B, e) && s.size() == 1, "persist: model B's entry");
        }
        check(fs::exists(proot / spill_detail::persist_name(B.model)), "persist: the stable folder outlives the run");
        {   // run 1: model A
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && s.persistent() && adopted == 0 && cleaned == 1, "persist: model A's start removes B's folder");
            check(!fs::exists(proot / spill_detail::persist_name(B.model)) && s.dir().filename() == spill_detail::persist_name(A.model), "persist: B's folder gone, A's is fp-<hex>");
            check(s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({10, 11}, 8), A, e) && s.put(img({20, 21}, 9), A, e) && s.size() == 3, "persist: three entries written");
            ConversationSpill other;   // a second live engine of the same model: falls back to its own per-process folder
            check(other.open(proot, cap, e, nullptr, &A, &adopted) && !other.persistent() && adopted == 0 && other.dir() != s.dir(), "persist: a second engine of the model gets its own folder");
            other.close();
        }
        {   // run 2: a restart, same fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && adopted == 3 && s.size() == 3 && s.bytes() > 0, "restart: the three entries are adopted");
            auto m = s.best(std::vector<int32_t>{1, 2, 3, 4, 9}, {}, true);
            check(m.tokens == 4 && m.live, "restart: found by token prefix");
            SavedConversation back;
            {   // a read refused for RAM (limits.admit says no) leaves the entry in place: it reads back once RAM allows
                SessionReadLimits tight;
                tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                bool ram_short = false;
                std::string e3;
                check(!s.take_serial(m.serial, A, tight, back, e3, &ram_short) && ram_short && back.live.ids.empty(),
                      "RAM refusal: no read, reported as short of RAM");
                check(s.size() == 3 && s.find(m.serial), "RAM refusal: the entry stays");
            }
            check(s.take_serial(m.serial, A, {}, back, e) && back.live.ids == std::vector<int32_t>({1, 2, 3, 4}) &&
                  back.live.gdn == std::vector<uint8_t>(1 << 20, 7), "restart: read back byte for byte");
            check(s.size() == 3 && s.find(m.serial), "a read leaves the entry in place");
            // least recently USED goes at the cap: {10,11} was written after {1,2,3,4} but the read made {1,2,3,4} the freshest
            check(s.put(img({30, 31}, 4), A, e) && s.size() == 3, "LRU: a fourth at the cap");
            check(s.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "LRU: the least recently used ({10,11}) went");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true).tokens == 4 && s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 &&
                  s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2, "LRU: the read one and the others stay");
            // supersede: the same conversation grown replaces its prefix; an entry that is no prefix is never removed for it
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            check(s.put(img({1, 2, 3, 4, 5, 6}, 6), A, e) && s.size() == 3 && !fs::exists(oldf) && !s.find(old.serial), "supersede: P+Q replaces P");
            check(s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 && s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2,
                  "supersede: entries that are no prefix stay");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 0}, {}, true).tokens == 6, "supersede: the grown one serves the resume");
        }
        {   // a snapshot parked in RAM that extends a spilled one deletes it (file, index file, entry) at once; a restart finds the newest
            ConversationSpill s;
            std::string e2;
            size_t ad = 0;
            check(s.open(proot, cap, e2, nullptr, &A, &ad), "drop: open");
            while (s.size() > 0) s.drop(0);
            check(s.put(img({1, 2, 3}, 1), A, e2) && s.put(img({50, 51}, 2), A, e2) && s.size() == 2, "drop: two spilled");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            const fs::path oldm = fs::path(oldf).replace_extension(".meta");
            check(fs::exists(oldf) && fs::exists(oldm), "drop: the files are there");
            check(s.drop_superseded({1, 2}, {}, true).empty() && s.drop_superseded({1, 2, 3, 4}, {}, false).empty() && s.size() == 2,
                  "drop: a shorter or a differently steered image supersedes nothing");
            // #11200: an equal-length snapshot is not extended and must keep its persistent SSD copy intact
            check(s.drop_superseded({1, 2, 3}, {}, true).empty() && s.size() == 2 && fs::exists(oldf) && fs::exists(oldm),
                  "drop: an equal-length identical snapshot is kept on SSD (#11200)");
            // put() still deduplicates equal-length snapshots written to SSD directly
            check(s.put(img({50, 51}, 9), A, e2) && s.size() == 2, "put: equal-length SSD write replaces prior SSD copy");
            const auto gone = s.drop_superseded({1, 2, 3, 4, 5}, {}, true);
            check(gone == std::vector<size_t>({3}) && s.size() == 1 && !fs::exists(oldf) && !fs::exists(oldm) && !s.find(old.serial),
                  "drop: the superseded spill is deleted with its index file and entry");
            check(s.put(img({1, 2, 3, 4, 5, 6}, 3), A, e2) && s.size() == 2, "drop: the newest is spilled later");
        }
        {   // restart adoption: only the newest snapshot of the conversation is found
            ConversationSpill s;
            size_t ad = 0;
            check(s.open(proot, cap, e, nullptr, &A, &ad) && ad == 2 && s.size() == 2, "adopt: two entries after the drop");
            bool short_one = false;
            for (size_t k = 0; k < s.size(); ++k) if (s.entry(k).live.ids.size() == 3) short_one = true;
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, true).tokens == 6 && !short_one, "adopt: the newest serves the conversation");
        }
        {   // #6833: two agents on one engine for a long time: the folder never passes the cap, and an appending conversation keeps one entry
            ConversationSpill s;
            std::string e3;
            size_t ad = 0;
            check(s.open(proot, cap, e3, nullptr, &A, &ad), "churn: open");
            while (s.size() > 0) s.drop(0);
            auto files_on_disk = [&]() {
                size_t n = 0;
                std::error_code fec;
                for (const auto& f : fs::directory_iterator(s.dir(), fec))
                    if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
                return n;
            };
            bool within_cap = true, files_bounded = true;
            uint64_t peak = 0;
            size_t most_files = 0;
            std::vector<int32_t> x = {1, 2, 3}, y = {500, 501, 502};
            for (int turn = 0; turn < 40; ++turn) {   // agent X and agent Y, each appending a turn, parked one whole snapshot per turn
                x.push_back(10 + turn);
                (void) s.drop_superseded(x, {}, true);
                SavedConversation sx = img(x, 1);
                within_cap = within_cap && s.put(std::move(sx), A, e3);
                y.push_back(600 + turn);
                (void) s.drop_superseded(y, {}, true);
                SavedConversation sy = img(y, 2);
                within_cap = within_cap && s.put(std::move(sy), A, e3);
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
                files_bounded = files_bounded && s.bytes() <= cap;
            }
            check(within_cap && files_bounded && peak <= cap, "churn: 80 parked snapshots of two appending agents never pass the cap");
            check(s.size() == 2 && files_on_disk() == 4, "churn: one entry (file and index file) per conversation is left");
            check(most_files <= 6, "churn: the folder never holds more than the cap's three entries");
            std::vector<int32_t> px = x, py = y;   // (the next turn's prompt: the parked tokens and one more)
            px.push_back(-1);
            py.push_back(-1);
            check(s.best(px, {}, true).tokens == (int64_t) x.size() && s.best(py, {}, true).tokens == (int64_t) y.size(),
                  "churn: each agent's resume finds its newest snapshot");
            // many unrelated conversations (the evictions of a busy engine): the oldest-used go at the cap, their files with them
            for (int c = 0; c < 40; ++c) {
                SavedConversation sc = img({7000 + c, 7001 + c, 7002 + c}, 3);
                check(s.put(std::move(sc), A, e3), "churn: an unrelated conversation spills");
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
            }
            check(peak <= cap && s.size() <= 3 && files_on_disk() <= 6, "churn: forty unrelated conversations: the LRU tier stays under the cap");
        }
        {   // the same model, other settings: the files are not this run's
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A2, &adopted) && adopted == 0 && s.size() == 0, "restart: another config fingerprint adopts nothing");
        }
        {   // restart: another model fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && adopted == 0 && s.size() == 0 && cleaned == 1, "restart: another model fingerprint deletes the entries");
            check(!fs::exists(proot / spill_detail::persist_name(A.model)), "restart: the old folder is gone");
        }
        {   // a damaged index file: that entry is dropped, the others are adopted
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && s.put(img({1, 2}, 1), A, e) && s.put(img({3, 4}, 1), A, e), "damage: two entries");
            const fs::path f0 = s.entry(0).file;
            s.close();
            fs::resize_file(fs::path(f0).replace_extension(".meta"), 9, ec);
            ConversationSpill t;
            check(t.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(f0), "damage: a cut index file drops its entry");
        }
        fs::remove_all(proot, ec);
    }
    fs::remove_all(root, ec);
    {
        SpillNamespace a, b2;
        std::string err;
        check(a.open(root, err) && a.is_open() && fs::is_directory(a.dir()), "the first engine's folder");
        touch(a.file_for(7));
        const fs::path dead = root / "4242-0123456789abcdef";
        fs::create_directories(dead);
        touch(dead / "conv-1.session");                               // a crashed engine's file, no lock file left
        const fs::path dead2 = root / "4243-fedcba9876543210";
        fs::create_directories(dead2);
        touch(dead2 / ".lock");                                       // a crashed engine's lock file, nobody holds it
        fs::create_directories(root / "keepme");
        touch(root / "keepme" / "conv-1.session");
        touch(root / "notes.txt");
        size_t cleaned = 99;
        check(b2.open(root, err, &cleaned), "a second engine on the same root");
        check(cleaned == 2 && !fs::exists(dead) && !fs::exists(dead2), "the two dead folders went");
        check(fs::exists(a.file_for(7)), "the first engine's live folder and file stay");
        check(fs::exists(root / "keepme" / "conv-1.session") && fs::exists(root / "notes.txt"), "nothing else under the root is touched");
        check(a.dir() != b2.dir() && a.file_for(7) != b2.file_for(7), "each engine writes its own files");
#if !defined(_WIN32)
        const fs::path outside = fs::temp_directory_path() / ("strata-spill-outside-" + std::to_string(std::random_device{}()));
        fs::create_directories(outside);
        touch(outside / "keep.txt");
        fs::create_directory_symlink(outside, root / "4244-0123456789abcdef", ec);
        check(!ec && SpillNamespace::clean_dead(root) == 0 && fs::exists(outside / "keep.txt"), "a link named like a folder is never followed");
        fs::remove(root / "4244-0123456789abcdef", ec);
        fs::remove_all(outside, ec);
#endif
        const fs::path adir = a.dir();
        a.close();
        check(!fs::exists(adir) && fs::exists(b2.dir()), "an orderly end removes its own folder only");
    }
    check(fs::exists(root) && !fs::exists(root / "4242-0123456789abcdef"), "both engines ended");
    std::string err;
    check(!SpillNamespace().open(root / "notes.txt" / "sub", err) && !err.empty(), "a root that cannot be a folder is refused with a reason");

    {   // an agent conversation (its reply re-rendered by the client): the parked newer snapshot deletes the spilled older one
        auto agent = [](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> ckpts) {
            SavedConversation s;
            s.live.ids = std::move(ids);
            s.live.gdn.assign(1 << 20, 3);
            s.cvec = true;
            for (auto& k : ckpts) { ConversationCheckpoint c; c.ids = std::move(k); c.gdn.assign(4096, 4); s.checkpoints.push_back(std::move(c)); }
            return s;
        };
        std::vector<int32_t> root, body, old_tail, new_tail;
        for (int32_t i = 1; i <= 40; ++i) root.push_back(i);
        for (int32_t i = 100; i < 180; ++i) body.push_back(i);
        for (int32_t i = 500; i < 520; ++i) old_tail.push_back(i);
        for (int32_t i = 600; i < 630; ++i) new_tail.push_back(i);
        auto join = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const auto mid = join(root, std::vector<int32_t>(body.begin(), body.begin() + 40));
        const fs::path d = fs::temp_directory_path() / ("strata-spill-agent-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{31, 41};
        std::string er;
        ConversationSpill sp;
        check(sp.open(d, uint64_t(64) << 20, er), "agent: the tier opens");
        const auto older = join(join(root, body), old_tail);
        check(sp.put(agent(older, {root, mid, join(join(root, body), std::vector<int32_t>(old_tail.begin(), old_tail.begin() + 10))}), id, er) &&
              sp.size() == 1, "agent: the older snapshot is spilled");
        const auto next = join(join(join(root, body), new_tail), std::vector<int32_t>{700, 701});
        const ConversationCheckpoint kroot = [&] { ConversationCheckpoint c; c.ids = root; return c; }();
        const ConversationCheckpoint kmid = [&] { ConversationCheckpoint c; c.ids = mid; return c; }();
#ifdef STRATA_WITH_LOOP
#define SPILL_CHAIN(...) 0, __VA_ARGS__
#else
#define SPILL_CHAIN(...) __VA_ARGS__
#endif
        check(sp.drop_superseded(next, {}, true).empty() && sp.size() == 1, "agent: without the chain nothing is known");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot})).empty() && sp.size() == 1, "agent: a chain without the checkpoint keeps it");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: the chain holds the deepest checkpoint the new prompt extends: deleted");
        // non-persistent scratch tier: equal-length identical snapshot is still dropped to reclaim SSD space
        check(sp.put(agent(older, {root, mid}), id, er) && sp.size() == 1, "agent: re-spill on non-persistent tier");
        check(sp.drop_superseded(older, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: non-persistent tier drops equal-length copy when parked in RAM");
        // #11200: persistent tier keeps an equal-length identical snapshot (even with checkpoints),
        // while still dropping an equal-length rewritten-tail snapshot whose final IDs changed
        {
            const fs::path dp = fs::temp_directory_path() / ("strata-spill-agent-persist-" + std::to_string(std::random_device{}()));
            size_t adp = 0;
            ConversationSpill spp;
            check(spp.open(dp, uint64_t(64) << 20, er, nullptr, &id, &adp), "agent-persist: tier opens");
            check(spp.put(agent(older, {root, mid}), id, er) && spp.size() == 1, "agent-persist: spilled");
            check(spp.drop_superseded(older, {}, true, SPILL_CHAIN({kroot, kmid})).empty() && spp.size() == 1,
                  "agent-persist: equal-length identical snapshot with checkpoints is kept (#11200)");
            auto same_len_rewritten = older;
            for (size_t k = same_len_rewritten.size() - old_tail.size(); k < same_len_rewritten.size(); ++k)
                same_len_rewritten[k] += 1000;
            check(same_len_rewritten.size() == older.size() &&
                  spp.drop_superseded(same_len_rewritten, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) &&
                  spp.size() == 0,
                  "agent-persist: equal-length rewritten-tail snapshot is still dropped (#11200)");
            spp.close();
            std::error_code ecp;
            fs::remove_all(dp, ecp);
        }
        std::error_code ec2;
        fs::remove_all(d, ec2);
    }
    // the entries: written as session files, the oldest go first, matched like the RAM cache, read back exactly
    {
        auto img = [](std::vector<int32_t> ids, uint8_t fill, std::vector<int32_t> ckpt = {}) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);                  // 1 MiB of running state
            s.cvec = true;
            if (!ckpt.empty()) { ConversationCheckpoint c; c.ids = ckpt; c.gdn.assign(4096, (uint8_t) (fill + 1)); s.checkpoints.push_back(c); }
            return s;
        };
        const SessionFileIdentity id{11, 22};
        ConversationSpill sp;
        // room for two entries of ~2 MiB each (1 MiB payload + the 1 MiB margin per write)
        check(sp.open(root, (uint64_t(7) << 19), err) && sp.enabled(), "the tier opens");
        check(sp.put(img({1, 2, 3, 4}, 7, {1, 2}), id, err) && sp.put(img({5, 6, 7}, 9), id, err) && sp.size() == 2, "two entries written");
        const fs::path first = sp.entry(0).file;
        check(fs::exists(first) && fs::exists(sp.entry(1).file), "their files exist");
        check(sp.bytes() == sp.entry(0).bytes + sp.entry(1).bytes && sp.budget().reserved == 0, "the budget counts what is written");
        check(sp.put(img({8, 9}, 3), id, err) && sp.size() == 2 && !fs::exists(first), "a third pushes out the oldest, its file deleted");
        auto m = sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, true);
        check(m.tokens == 3 && m.live && sp.entry(m.index).live.ids == std::vector<int32_t>({5, 6, 7}), "a prompt finds the entry it continues");
        check(sp.best(std::vector<int32_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a dropped entry is not found");
        check(sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, false).tokens == 0, "other steering: not found");
        SavedConversation back;
        const fs::path taken = sp.entry(m.index).file;
        check(sp.take(m.index, id, {}, back, err) && back.live.ids == std::vector<int32_t>({5, 6, 7}) &&
              back.live.gdn == std::vector<uint8_t>(1 << 20, 9), "taken back byte for byte");
        check(sp.size() == 1 && !fs::exists(taken) && sp.bytes() == sp.entry(0).bytes, "a taken entry leaves the tier");
        // a checkpoint match
        check(sp.put(img({20, 21, 22, 23}, 5, {20, 21}), id, err), "an entry with a checkpoint");
        auto mc = sp.best(std::vector<int32_t>{20, 21, 99}, {}, true);
        check(mc.tokens == 2 && !mc.live, "a prompt that shares only the checkpoint finds it");
        // another model's identity: refused, the entry goes, out unchanged
        SavedConversation keep = img({1}, 1);
        check(!sp.take(mc.index, SessionFileIdentity{11, 23}, {}, keep, err) && keep.live.ids == std::vector<int32_t>({1}), "another identity: refused");
        check(sp.size() == 1, "the refused entry is gone");
        // a cut file: refused by the bounded read
        {
            const fs::path f = sp.entry(0).file;
            fs::resize_file(f, fs::file_size(f) / 2, ec);
            SavedConversation x;
            check(!ec && !sp.take(0, id, {}, x, err) && sp.size() == 0 && !fs::exists(f), "a cut file is refused and removed");
        }
        // larger than the whole tier: refused, nothing written
        ConversationSpill small;
        std::string e2;
        check(small.open(root, 1 << 20, e2) && !small.put(img({1, 2}, 4), id, e2) && !e2.empty(), "an image larger than the tier is refused");
        size_t files = 0;
        for (auto& x : fs::directory_iterator(small.dir())) if (x.path().filename() != ".lock") ++files;
        check(files == 0, "nothing of a refused put is left on the disk");
        small.close();
        // #879: clear() drops every entry and its file, the tier stays open
        check(sp.put(img({30, 31}, 2), id, err) && sp.put(img({40, 41}, 2), id, err) && sp.size() == 2, "two more entries");
        const fs::path c0 = sp.entry(0).file, c1 = sp.entry(1).file;
        check(sp.clear() == 2 && sp.size() == 0 && sp.bytes() == 0 && !fs::exists(c0) && !fs::exists(c1), "clear() drops them and their files");
        check(sp.drop_superseded({30, 31, 32}, {}, true).empty(), "drop_superseded on an empty tier returns empty");
        check(sp.enabled() && fs::is_directory(sp.dir()) && sp.put(img({50}, 1), id, err) && sp.size() == 1, "the tier stays open after clear()");
        sp.close();
    }
    {   // the cost rule, with l620's measured speeds (a 236 MB image written in 120 ms, read back in 220 ms; 5 prompt tokens per ms)
        SpillCost c;
        check(c.reread_tokens_per_ms == 2.0 && c.round_trip_ms(2000000) == 4.0, "the defaults: 2 tokens per ms, 1 GB/s each way");
        constexpr uint64_t bytes = 250000000;
        check(c.round_trip_ms(bytes) == 500.0 && c.threshold_ms(bytes) == 625.0, "the spill threshold includes the margin");
        check(!c.worth(1100, bytes) && !c.worth(1250, bytes) && c.worth(1252, bytes),
              "a 550 ms reread exceeds the raw round trip but only a reread above 625 ms warrants a spill");
        for (int i = 0; i < 40; ++i) {
            c.saw_prompt(8000, 1600.0);
            c.saw_write(236000000, 120.0);
            c.saw_read(236000000, 220.0);
        }
        check(c.reread_tokens_per_ms > 4.99 && c.reread_tokens_per_ms < 5.01, "the prompt speed converges to the measured one");
        check(c.round_trip_ms(236000000) > 339.0 && c.round_trip_ms(236000000) < 341.0, "the round trip converges to 120 + 220 ms");
        check(!c.worth(51, 236000000), "a 51-token conversation is not worth the disk (re-read about 10 ms of tokens)");
        check(!c.worth(2000, 264000000), "a 2K one is not either here (400 ms against about 1.25 x 380 ms)");
        check(c.worth(8000, 350000000), "an 8K one is (1600 ms against about 1.25 x 504 ms)");
        const SpillCost before = c;
        c.saw_prompt(100, 1.0);       // fewer than kMinTokens: a request's fixed costs, not the prompt speed
        c.saw_prompt(4000, 0.0);      // no time: ignored
        c.saw_write(0, 5.0);          // nothing written: ignored
        c.saw_read(1000, -1.0);       // a clock that went back: ignored
        check(c.reread_tokens_per_ms == before.reread_tokens_per_ms && c.write_bytes_per_ms == before.write_bytes_per_ms &&
              c.read_bytes_per_ms == before.read_bytes_per_ms, "samples that say nothing about the speeds are ignored");
        SpillCost slow;   // a card that reads prompts at 1 token per ms: the same 2K conversation is worth spilling
        for (int i = 0; i < 40; ++i) { slow.saw_prompt(2000, 2000.0); slow.saw_write(264000000, 130.0); slow.saw_read(264000000, 250.0); }
        check(slow.worth(2000, 264000000), "on a slower card a 2K conversation is worth the disk");
        check(!c.worth(0, 1) && !slow.worth(0, 1), "an empty conversation never is");
    }
    {   // 2c: the background writer
        using namespace std::chrono_literals;
        struct Gate {   // holds the writer inside a write until opened
            std::mutex mu; std::condition_variable cv; bool open = false; int entered = 0;
            void enter() { std::unique_lock<std::mutex> lk(mu); ++entered; cv.notify_all(); cv.wait(lk, [&] { return open; }); }
            void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            void wait_entered(int n) { std::unique_lock<std::mutex> lk(mu); cv.wait_for(lk, 5s, [&] { return entered >= n; }); }
        };
        Gate gate;
        std::vector<int> order;
        std::mutex order_mu;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t {
                gate.enter();
                std::lock_guard<std::mutex> lk(order_mu);
                order.push_back(v);
                return v == 3 ? 0 : (uint64_t) v * 10;   // item 3: a failed write
            });
            w.push(1);
            gate.wait_entered(1);
            w.push(2);   // one waits behind the one in flight
            std::atomic<bool> third_in{false};
            std::thread t([&] { w.push(3); third_in = true; });
            std::this_thread::sleep_for(150ms);
            check(!third_in.load(), "a third push waits while one is in flight and one is queued");
            int held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 2 && !w.idle(), "the queued one and the one in flight are held");
            gate.release();
            t.join();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s), "wait_idle_until returns true once drained");
            check(third_in.load() && w.idle(), "the queue drains");
            held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 3, "the idle writer still holds all three completions, including the failed write");
            auto done = w.take_done();
            held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 0, "take_done transfers the held images to the caller");
            check(done.size() == 3 && done[0].item == 1 && done[0].serial == 10 && done[1].item == 2 && done[1].serial == 20 &&
                  done[2].item == 3 && done[2].serial == 0, "written in order, each handed back with its serial (0: failed)");
            check(order == std::vector<int>({1, 2, 3}) && w.take_done().empty(), "handed back once");
        }
        Gate g2;
        std::vector<int> written;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { g2.enter(); written.push_back(v); return 1; });
            w.push(7);
            g2.wait_entered(1);
            w.push(8);
            auto queued = w.take_queued();
            check(queued.size() == 1 && queued[0] == 8, "take_queued gives the queued one back unwritten");
            w.push(9);   // and the writer takes more after it
            g2.release();
        }   // the destructor: 7 finishes, 9 is not written (queued at the end)
        check(written == std::vector<int>({7}) || written == std::vector<int>({7, 9}),
              "the destructor finishes the write in flight and does not hang");
        {   // #9664: wait_done returns once one image is written, not when the writer is idle
            Gate g3, g4;
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { (v == 1 ? g3 : g4).enter(); return 1; });
            check(!w.wait_done(), "wait_done on an idle writer with nothing written: false at once");
            w.push(1);
            g3.wait_entered(1);
            w.push(2);
            std::atomic<bool> got{false};
            std::thread t([&] { got = w.wait_done(); });
            std::this_thread::sleep_for(100ms);
            check(!got.load(), "wait_done waits while the first is being written");
            g3.release();
            g4.wait_entered(1);   // the first is done, the second is in flight
            t.join();
            check(got.load() && !w.idle() && w.take_done().size() == 1, "wait_done returns with the first written, the second in flight");
            g4.release();
            check(w.wait_done() && w.take_done().size() == 1, "and again for the second");
            check(!w.wait_done(), "then nothing is left to wait for");
        }
        {   // wait_idle_until returns false when a write is still active past the deadline, then true after release
            Gate g5;
            BackgroundWriter<int> w([&](const int&) -> uint64_t { g5.enter(); return 1; });
            w.push(42);
            g5.wait_entered(1);
            check(!w.wait_idle_until(std::chrono::steady_clock::now() + 50ms), "wait_idle_until times out while busy");
            g5.release();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s) && w.idle(), "wait_idle_until succeeds once idle");
        }
        // a SavedConversation through the real SSD tier, while the serve thread matches and takes by serial
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            return s;
        };
        const SessionFileIdentity id{31, 41};
        ConversationSpill sp;
        std::string err;
        check(sp.open(root, uint64_t(64) << 20, err), "a tier for the writer");
        {
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& s) -> uint64_t {
                uint64_t serial = 0;
                std::string e;
                return sp.put(s, id, e, &serial) ? serial : 0;
            });
            for (int k = 0; k < 6; ++k) w.push(img({k, k + 1, k + 2}, (uint8_t) k));
            for (int k = 0; k < 200; ++k) {   // the serve thread matching while the writer puts
                const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
                if (m.tokens > 0) (void) sp.find(m.serial);   // (may be gone or not yet listed: it must only not crash or race)
            }
            w.wait_idle();
            auto done = w.take_done();
            check(done.size() == 6 && sp.size() == 6, "six written, six listed");
            const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
            check(m.tokens == 3, "the entry a prompt continues is found");
            const auto e = sp.find(m.serial);
            check(e && e->live.ids == std::vector<int32_t>({2, 3, 4}), "found by its serial");
            SavedConversation back;
            // Q4-73 (#8357): default temporary tier also keeps entry + file intact when RAM refuses the read
            {
                SessionReadLimits tight;
                tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                bool ram_short = false;
                std::string te;
                check(!sp.take_serial(m.serial, id, tight, back, te, &ram_short) && ram_short && back.live.ids.empty(),
                      "temporary tier RAM refusal: no read, reported as short of RAM");
                check(sp.find(m.serial).has_value() && sp.size() == 6, "temporary tier RAM refusal: entry stays");
            }
            check(sp.take_serial(m.serial, id, {}, back, err) && back.live.gdn == std::vector<uint8_t>(1 << 18, 2) &&
                  !sp.find(m.serial) && sp.size() == 5, "taken by its serial, byte for byte; it leaves the list");
            check(!sp.take_serial(m.serial, id, {}, back, err) && !sp.drop_serial(m.serial), "a gone serial: nothing");
            check(sp.drop_serial(done[0].serial) && sp.size() == 4, "dropped by its serial");
            // a written image still in RAM: the prefix it gives, by the RAM cache's rule
            const auto p = conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7, 1}, {}, true);
            check(p.first == 3 && p.second, "a held image's live prefix");
            check(conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7}, {}, false).first == 0, "other steering: none");
        }
        sp.close();
    }
    {   // a layer split: each later stage in a file of its own beside stage 0's, read back under its own limits
        auto split = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            s.layer_lo = 0; s.layer_hi = 20;
            SavedConversation part;
            part.live.ids = ids;
            part.live.gdn.assign(1 << 17, (uint8_t) (fill + 1));
            part.cvec = true;
            part.layer_lo = 20; part.layer_hi = 40;
            s.stage_images.push_back(std::move(part));
            return s;
        };
        const SessionFileIdentity id{31, 32};
        const fs::path sroot = fs::temp_directory_path() / ("strata-spill-split-" + std::to_string(std::random_device{}()));
        fs::remove_all(sroot, ec);
        std::string e;
        {
            ConversationSpill sp;
            check(sp.open(sroot, uint64_t(64) << 20, e), "split: tier open");
            fs::create_directories(sp.dir() / "conv-1-s1.session");   // stage 1's name taken: its write fails
            uint64_t serial = 0;
            check(!sp.put(split({1, 2, 3}, 4), id, e, &serial) && sp.size() == 0 && !fs::exists(sp.dir() / "conv-1.session") &&
                  sp.bytes() == 0, "split: a failed stage write leaves no entry and no stage-0 file");
            fs::remove(sp.dir() / "conv-1-s1.session", ec);
            check(sp.put(split({1, 2, 3}, 4), id, e, &serial) && sp.size() == 1, "split: written");
            const auto en = sp.find(serial);
            const fs::path f0 = en->file, f1 = en->file.parent_path() / (en->file.stem().string() + "-s1.session");
            check(en->stages == 1 && fs::exists(f1) && en->bytes == fs::file_size(f0) + fs::file_size(f1) && sp.bytes() == en->bytes,
                  "split: stage file beside stage 0's, both counted");
            SavedConversation back;
            const std::vector<SessionReadLimits> one(1);
            check(!sp.take_serial(serial, id, {}, back, e) && sp.size() == 0 && !fs::exists(f0) && !fs::exists(f1),
                  "split: read without the stage's limits is refused, the entry and both files go");
            check(sp.put(split({1, 2, 3}, 4), id, e, &serial), "split: written again");
            check(sp.take_serial(serial, id, {}, back, e, one) && back.live.gdn == std::vector<uint8_t>(1 << 18, 4) &&
                  back.stage_images.size() == 1 && back.stage_images[0].live.gdn == std::vector<uint8_t>(1 << 17, 5) &&
                  back.stage_images[0].layer_lo == 20 && back.stage_images[0].layer_hi == 40 && sp.size() == 0,
                  "split: both stages back byte for byte");
            check(sp.put(split({7, 8}, 1), id, e, &serial), "split: a third write");
            const auto en3 = sp.find(serial);
            const fs::path g1 = en3->file.parent_path() / (en3->file.stem().string() + "-s1.session");
            check(sp.drop_serial(serial) && !fs::exists(en3->file) && !fs::exists(g1) && sp.bytes() == 0, "split: a drop deletes every file");
            sp.close();
        }
        {   // --conversation-spill-persist: a split entry is adopted after a restart only with its stage file
            ConversationSpill sp;
            size_t adopted = 99;
            check(sp.open(sroot, uint64_t(64) << 20, e, nullptr, &id, &adopted) && adopted == 0, "split persist: open");
            uint64_t s1 = 0, s2 = 0;
            check(sp.put(split({1, 2}, 2), id, e, &s1) && sp.put(split({5, 6}, 3), id, e, &s2), "split persist: two entries");
            const fs::path a0 = sp.find(s1)->file, b0 = sp.find(s2)->file;
            const fs::path b1 = b0.parent_path() / (b0.stem().string() + "-s1.session");
            sp.close();
            fs::remove(b1, ec);   // the second loses its stage file
            ConversationSpill t;
            check(t.open(sroot, uint64_t(64) << 20, e, nullptr, &id, &adopted) && adopted == 1 && t.size() == 1 && !fs::exists(b0),
                  "split persist: the whole entry is adopted, the one missing a stage is deleted");
            const auto m = t.best(std::vector<int32_t>{1, 2, 9}, {}, true);
            SavedConversation back;
            check(m.tokens == 2 && t.find(m.serial)->stages == 1 &&
                  t.take_serial(m.serial, id, {}, back, e, std::vector<SessionReadLimits>(1)) && back.stage_images.size() == 1 &&
                  back.stage_images[0].live.gdn == std::vector<uint8_t>(1 << 17, 3) && fs::exists(a0),
                  "split persist: read back after the restart, kept on disk");
            t.close();
        }
        fs::remove_all(sroot, ec);
    }
    {   // --conversation-spill-direct: an entry written from K/V sources (no RAM image), streamed back one layer at a time
        const SessionFileIdentity id{31, 32};
        ConversationSpill sp;
        std::string e;
        check(sp.open(root / "direct", uint64_t(64) << 20, e), "direct: the tier opens");
        auto byte_of = [](size_t j, size_t part, size_t i) { return (uint8_t) (j * 31 + part * 7 + i * 13 + (i >> 11)); };
        std::vector<SessionKvSource> src(2);
        for (size_t j = 0; j < src.size(); ++j) {
            src[j].format = 1; src[j].cells = 5; src[j].heads = 2; src[j].head_dim = 4; src[j].page_size = 16;
            src[j].sizes = {size_t(1) << 20, size_t(1) << 20, 4096, 4096, 0};
            src[j].read = [j, byte_of](size_t part, size_t off, void* dst, size_t n) {
                for (size_t i = 0; i < n; ++i) static_cast<uint8_t*>(dst)[i] = byte_of(j, part, off + i);
                return true;
            };
            src[j].error = [] { return std::string(); };
        }
        SavedConversation meta;
        meta.live.ids = {1, 2, 3, 4, 5};
        meta.live.gdn.assign(4096, 6);
        const uint64_t estimate = 2 * ((uint64_t(2) << 20) + 8192) + 4096;
        SavedConversation older;   // an earlier copy of the same conversation: the new one extends it
        older.live.ids = {1, 2, 3};
        older.live.gdn.assign(4096, 1);
        uint64_t serial = 0;
        check(sp.put(older, id, e) && sp.size() == 1, "direct: an earlier copy on the SSD");
        check(sp.put_sources(meta, src, estimate, id, e, &serial) && sp.size() == 1 && sp.find(serial) && sp.budget().reserved == 0,
              "direct: written from its sources; the copy it extends is gone once it is written");
        std::vector<size_t> seen;
        bool same = true;
        size_t head_layers = 0;
        SessionReadLimits lim;
        lim.admit = [](uint64_t, std::string& w) { w = "the whole file was asked for"; return false; };
        lim.on_kv_layer = [&](const SavedConversation& head, size_t j, ConversationKv& kv, std::string&) {
            seen.push_back(j);
            head_layers = head.kv.size();
            same = same && head.live.ids == meta.live.ids && head.live.gdn == meta.live.gdn && kv.cells == 5 &&
                   kv.k.size() == (size_t(1) << 20) && kv.v_scale.size() == 4096 && kv.pooled.size() == 0;
            const ConversationBuffer* parts[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
            for (size_t part = 0; part < 5; ++part)
                parts[part]->visit(0, parts[part]->size(), [&](const uint8_t* d, size_t c, size_t at) {
                    for (size_t i = 0; i < c; ++i) if (d[i] != byte_of(j, part, at + i)) { same = false; return false; }
                    return true;
                });
            return true;
        };
        SavedConversation back;
        check(sp.take_serial(serial, id, lim, back, e), "direct: streamed back, without the whole-file RAM check");
        check(seen == std::vector<size_t>({0, 1}) && head_layers == 2 && same, "direct: each layer handed over whole, byte for byte, in order");
        check(back.live.ids == meta.live.ids && back.live.gdn == meta.live.gdn && back.kv.size() == 2 && back.kv[0].bytes() == 0 &&
              back.kv[1].bytes() == 0, "direct: the image read keeps the head, not the K/V");
        // a layer the caller refuses stops the read
        check(sp.put_sources(meta, src, estimate, id, e, &serial), "direct: written again");
        seen.clear();
        lim.on_kv_layer = [&](const SavedConversation&, size_t j, ConversationKv&, std::string& w) {
            seen.push_back(j);
            if (j == 0) { w = "no room"; return false; }
            return true;
        };
        e.clear();
        check(!sp.take_serial(serial, id, lim, back, e) && seen == std::vector<size_t>({0}) && e.find("no room") != std::string::npos,
              "direct: a refused layer stops the read, with the caller's reason");
        // a damaged file: every layer was handed over before the payload hash failed (the caller undoes what it wrote)
        check(sp.put_sources(meta, src, estimate, id, e, &serial), "direct: written a third time");
        {
            const fs::path f = sp.find(serial)->file;
            std::fstream io(f, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp((std::streamoff) fs::file_size(f) - 16 - 9000);   // inside the last layer's K/V
            char c = 0;
            io.seekg(io.tellp());
            io.read(&c, 1);
            c = (char) (c ^ 0x5a);
            io.seekp((std::streamoff) fs::file_size(f) - 16 - 9000);
            io.write(&c, 1);
        }
        seen.clear();
        lim.on_kv_layer = [&](const SavedConversation&, size_t j, ConversationKv&, std::string&) { seen.push_back(j); return true; };
        e.clear();
        check(!sp.take_serial(serial, id, lim, back, e) && seen == std::vector<size_t>({0, 1}) && e.find("checksum") != std::string::npos,
              "direct: a damaged file fails at the hash, after its layers were handed over");
        sp.close();
    }
    {   // touch(): a park skipped because the tier covers the conversation keeps that entry in the tier (12-22)
        const SessionFileIdentity id{41, 42};
        auto im = [](std::vector<int32_t> ids) { SavedConversation s; s.live.ids = ids; s.live.gdn.assign(1 << 20, 3); return s; };
        std::string e;
        uint64_t a = 0, b = 0, c = 0;
        ConversationSpill sp;
        check(sp.open(root / "touch", uint64_t(7) << 19, e, nullptr, &id) && sp.put(im({1, 2}), id, e, &a) &&
              sp.put(im({3, 4}), id, e, &b) && sp.touch(a) && !sp.touch(9999), "touch: the oldest entry counts as just used");
        check(sp.put(im({5, 6}), id, e, &c) && sp.find(a) && !sp.find(b) && sp.find(c), "touch: the next write evicts the other entry");
        sp.close();
        ConversationSpill np;
        check(np.open(root / "touch-np", uint64_t(7) << 19, e) && np.put(im({1, 2}), id, e, &a) && !np.touch(a),
              "touch: refused in a tier whose reads erase the entry");
    }
    {   // pin(): the entry a request will stream back survives the outgoing conversation's write (review F1)
        const SessionFileIdentity id{41, 42};
        auto im = [](std::vector<int32_t> ids) { SavedConversation s; s.live.ids = ids; s.live.gdn.assign(1 << 20, 3); return s; };
        ConversationSpill sp;
        std::string e;
        uint64_t a = 0, b = 0, c = 0;
        // room for two ~1 MiB entries, not three (a write reserves its payload plus 1 MiB; written entries count their bytes)
        check(sp.open(root / "pin", uint64_t(7) << 19, e) && sp.put(im({1, 2}), id, e, &a) && sp.put(im({3, 4}), id, e, &b) &&
              sp.size() == 2, "pin: a full tier of two");
        sp.pin(a);   // the oldest, the one an eviction would take
        check(sp.put(im({5, 6}), id, e, &c) && sp.find(a) && !sp.find(b) && sp.find(c), "pin: the next write evicts the other entry, not the pinned one");
        sp.pin(c);
        uint64_t d = 0;
        check(sp.put(im({5, 6, 7}), id, e, &d) && sp.find(c) && sp.find(d), "pin: a write that extends the pinned entry leaves it in place");
        sp.pin(0);
        uint64_t f = 0;
        check(sp.put(im({5, 6, 7, 8}), id, e, &f) && !sp.find(d) && sp.find(f), "pin: unpinned, superseding works again");
        sp.pin(a);
        sp.pin(0);
        check(sp.size() <= 2 && sp.budget().reserved == 0, "pin: the budget stays whole");
        sp.close();
    }

    // ---- Append-only delta segments (put, put_sources, streamed on_kv_layer, pinned chain, KVarN, persistence) ----
    {
        auto same_ckpt = [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
            return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple &&
                   a.tails == b.tails && a.dead == b.dead && a.block_pos == b.block_pos && a.used == b.used;
        };
        auto same_conv = [&](const SavedConversation& a, const SavedConversation& b) {
            if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi ||
                a.cvec != b.cvec || !same_ckpt(a.live, b.live) ||
#ifdef STRATA_WITH_LOOP
                a.loop_key != b.loop_key ||
#endif
                a.checkpoints.size() != b.checkpoints.size() || a.kv.size() != b.kv.size()) return false;
            for (size_t i = 0; i < a.checkpoints.size(); ++i)
                if (!same_ckpt(a.checkpoints[i], b.checkpoints[i])) return false;
            for (size_t i = 0; i < a.kv.size(); ++i) {
                const auto& x = a.kv[i]; const auto& y = b.kv[i];
                if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
                    x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim ||
                    !(x.k == y.k) || !(x.v == y.v) || !(x.k_scale == y.k_scale) || !(x.v_scale == y.v_scale) ||
                    !(x.pooled == y.pooled)) return false;
            }
            return true;
        };
        auto make_kv_conv = [](size_t tokens, int32_t id_base, uint8_t state_seed, int n_layers = 4,
                               std::vector<ConversationImageKey> imgs = {{2, 0xabcdef1234567890ull}}) {
            SavedConversation s;
            for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(300 + i);
            s.layer_lo = 0; s.layer_hi = n_layers;
            s.cvec = true;
            s.live.ids.resize(tokens);
            for (size_t i = 0; i < tokens; ++i) s.live.ids[i] = id_base + (int32_t) i;
            s.live.imgs = std::move(imgs);
            s.live.gdn.assign(4096, state_seed);
            s.live.ple.assign(128, uint8_t(state_seed + 1));
            s.live.tails.assign(256, uint8_t(state_seed + 2));
            s.live.dead.assign(64, uint8_t(state_seed + 3));
            s.live.block_pos.assign(8, uint8_t(state_seed + 4));
            s.live.used = 100 + state_seed;
            ConversationCheckpoint ck;
            const size_t ck_tok = tokens > 32 ? tokens - 32 : tokens / 2;
            ck.ids.assign(s.live.ids.begin(), s.live.ids.begin() + (std::ptrdiff_t) ck_tok);
            for (const auto& m : s.live.imgs) if (m.start < (int64_t) ck_tok) ck.imgs.push_back(m);
            ck.gdn.assign(1024, uint8_t(state_seed + 9));
            ck.used = 50 + state_seed;
            s.checkpoints.push_back(std::move(ck));

            const int64_t page_size = 64, heads = 2, head_dim = 256, idx_block = 4, idx_dim = 128;
            const int64_t cells = ((int64_t(tokens) + page_size - 1) / page_size) * page_size;
            const int64_t pages = cells / page_size;
            const int64_t pooled_rows = tokens > 0 ? int64_t(tokens) / idx_block + 1 : 0;

            auto fill_paged = [&](ConversationBuffer& buf, int64_t row_bytes, uint8_t tag) {
                const size_t total = (size_t) (pages * heads * page_size * row_bytes);
                buf.resize(total);
                buf.visit(0, total, [&](uint8_t* p, size_t n, size_t at) {
                    for (size_t i = 0; i < n; ++i) {
                        const size_t pos = at + i;
                        const size_t b = pos % (size_t) row_bytes;
                        const size_t flat = pos / (size_t) row_bytes;
                        const size_t c = flat % (size_t) page_size;
                        const size_t hp = flat / (size_t) page_size;
                        const size_t h = hp % (size_t) heads;
                        const size_t pg = hp / (size_t) heads;
                        const size_t tok = pg * (size_t) page_size + c;
                        p[i] = tok < tokens
                            ? uint8_t((tok * 29u + h * 11u + b * 5u + (uint32_t) id_base + tag) & 0xffu)
                            : uint8_t(0xDDu ^ tag);
                    }
                    return true;
                });
            };

            for (int L = 0; L < n_layers; ++L) {
                ConversationKv kv;
                const int kind = (L == n_layers - 1 && n_layers >= 4) ? 0 : (L % 3) + 1;
                kv.format = kind; kv.cells = cells; kv.heads = heads; kv.head_dim = head_dim;
                kv.page_size = page_size; kv.pooled_rows = kind == 0 ? 0 : pooled_rows; kv.idx_dim = idx_dim;
                const uint8_t ltag = uint8_t(L * 13 + 7);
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
                            const size_t salt = (row + 1 == (size_t) kv.pooled_rows) ? tokens : row * 41u;
                            p[i] = uint8_t((salt + col * 7u + (uint32_t) id_base + ltag) & 0xffu);
                        }
                        return true;
                    });
                }
                s.kv.push_back(std::move(kv));
            }
            return s;
        };
        auto make_kvarn_conv = [](size_t tokens, int32_t id_base, int fmt, uint8_t state_seed) {
            SavedConversation s;
            for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(350 + i);
            s.layer_lo = 0; s.layer_hi = 2;
            s.cvec = true;
            s.live.ids.resize(tokens);
            for (size_t i = 0; i < tokens; ++i) s.live.ids[i] = id_base + (int32_t) i;
            s.live.gdn.assign(4096, state_seed);
            const int k_code = (fmt >> 6) & 0xf, v_code = (fmt >> 10) & 0xf;
            const int k_bits = k_code == 0 ? 5 : k_code;
            const int v_bits = v_code == 0 ? 5 : v_code;
            const int64_t page_size = 4, heads = 2, head_dim = 128, slices = 1, idx_dim = 64, idx_block = 4;
            const int64_t cells = ((int64_t(tokens) + page_size - 1) / page_size) * page_size;
            const int64_t whole_groups = int64_t(tokens) / 128;
            const int64_t n_groups = (int64_t(tokens) + 127) / 128;
            const int64_t pooled_rows = tokens > 0 ? int64_t(tokens) / idx_block + 1 : 0;
            const size_t grp_bytes = (size_t) (heads * slices * 3 * 128 * 2);
            const size_t stage_bytes = (size_t) (4 * 128 * heads * head_dim * 2);
            for (int L = 0; L < 2; ++L) {
                ConversationKv kv;
                kv.format = fmt; kv.cells = cells; kv.heads = heads; kv.head_dim = head_dim;
                kv.page_size = page_size; kv.pooled_rows = pooled_rows; kv.idx_dim = idx_dim;
                const uint8_t ltag = uint8_t(L * 19 + 5);
                auto fill_kp = [&](ConversationBuffer& buf, int64_t row_bytes, uint8_t ptag) {
                    const size_t total = (size_t) (cells * row_bytes);
                    buf.resize(total);
                    buf.visit(0, total, [&](uint8_t* p, size_t n, size_t at) {
                        for (size_t i = 0; i < n; ++i) {
                            const size_t pos = at + i;
                            const size_t cell = pos / (size_t) row_bytes;
                            const size_t b = pos % (size_t) row_bytes;
                            const bool sealed = (int64_t) (cell / 128) < whole_groups;
                            const size_t salt = sealed ? (cell * 23u + 3u) : (cell * 23u + tokens * 11u);
                            p[i] = uint8_t((salt + b * 7u + ltag + ptag) & 0xffu);
                        }
                        return true;
                    });
                };
                fill_kp(kv.k, heads * slices * ((128 * k_bits) / 8), 1);
                fill_kp(kv.v, heads * slices * ((128 * v_bits) / 8), 2);
                fill_kp(kv.k_scale, heads * slices * 8, 3);
                const size_t p3_total = (size_t) n_groups * grp_bytes + 2 * stage_bytes + 16;
                kv.v_scale.resize(p3_total);
                kv.v_scale.visit(0, p3_total, [&](uint8_t* p, size_t n, size_t at) {
                    for (size_t i = 0; i < n; ++i) {
                        const size_t pos = at + i;
                        const size_t gm_end = (size_t) n_groups * grp_bytes;
                        if (pos < gm_end) {
                            const size_t g = pos / grp_bytes;
                            const size_t off = pos % grp_bytes;
                            const bool sealed = (int64_t) g < whole_groups;
                            const size_t salt = sealed ? (g * 59u + 1u) : (g * 59u + tokens * 17u);
                            p[i] = uint8_t((salt + off * 3u + ltag) & 0xffu);
                        } else {
                            p[i] = uint8_t((tokens * 31u + (pos - gm_end) * 5u + ltag) & 0xffu);
                        }
                    }
                    return true;
                });
                const size_t row_b = (size_t) idx_dim * 4;
                kv.pooled.resize((size_t) pooled_rows * row_b);
                kv.pooled.visit(0, kv.pooled.size(), [&](uint8_t* p, size_t n, size_t at) {
                    for (size_t i = 0; i < n; ++i) {
                        const size_t pos = at + i;
                        const size_t row = pos / row_b, col = pos % row_b;
                        const size_t salt = (row + 1 == (size_t) pooled_rows) ? tokens : row * 37u;
                        p[i] = uint8_t((salt + col * 9u + ltag) & 0xffu);
                    }
                    return true;
                });
                s.kv.push_back(std::move(kv));
            }
            return s;
        };
        struct SrcSpan { size_t layer, part, offset, len; };
        auto wrap_sources = [](const SavedConversation& conv, std::vector<SrcSpan>& log) {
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
                s.error = [] { return std::string("source error"); };
            }
            return srcs;
        };
        auto strip_kv = [](const SavedConversation& c) { SavedConversation m = c; m.kv.clear(); return m; };
        auto dir_file_count = [](const fs::path& d) {
            size_t n = 0;
            std::error_code fec;
            for (const auto& f : fs::directory_iterator(d, fec))
                if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
            return n;
        };

        const fs::path aroot = fs::temp_directory_path() / ("strata-local-append-" + std::to_string(std::random_device{}()));
        fs::remove_all(aroot, ec);
        const SessionFileIdentity A{0x55a1, 0x77b2};

        // 1. Direct park (put_sources) appends: reads ONLY [patch_offset, new_size) from sources, streams back via on_kv_layer
        {
            ConversationSpill sp;
            std::string e;
            check(sp.open(aroot, uint64_t(256) << 20, e), "direct-append: open");
            const SavedConversation c0 = make_kv_conv(10000, 1000, 1);
            const SavedConversation c1 = make_kv_conv(10100, 1000, 2);   // +1% tokens
            const SavedConversation c2 = make_kv_conv(10200, 1000, 3);   // +1% tokens
            std::vector<SrcSpan> log0, log1, log2;
            const auto src0 = wrap_sources(c0, log0);
            const auto src1 = wrap_sources(c1, log1);
            const auto src2 = wrap_sources(c2, log2);
            uint64_t s0 = 0, s1 = 0, s2 = 0;
            check(sp.put_sources(strip_kv(c0), src0, c0.bytes(), A, e, &s0) && sp.size() == 1, "direct-append: base put_sources");
            const auto e0 = sp.find(s0);
            check(e0 && e0->segments.empty() && e0->bytes == e0->base_bytes, "direct-append: base is full file");

            std::vector<SessionKvPatchPlan> exp_p1;
            check(session_segment_plan(c0.live.ids.size(), session_kv_meta_of(c0), c1.live.ids.size(), src1, exp_p1), "direct-append: plan1");
            check(sp.put_sources(strip_kv(c1), src1, c1.bytes(), A, e, &s1) && sp.size() == 1 && !sp.find(s0),
                  "direct-append: 1st extension appends in place");
            const auto e1 = sp.find(s1);
            check(e1 && e1->segments.size() == 1 && e1->file == e0->file && e1->last_write_bytes * 20 < e0->base_bytes,
                  "direct-append: 1% direct park writes < 5% of base bytes");
            size_t total_src1_read = 0, total_c1_kv = 0;
            bool never_read_prefix = !log1.empty();
            for (const auto& spn : log1) {
                if (spn.offset < exp_p1[spn.layer].patch_offsets[spn.part]) never_read_prefix = false;
                total_src1_read += spn.len;
            }
            for (const auto& s : src1) for (size_t p = 0; p < 5; ++p) total_c1_kv += s.sizes[p];
            std::printf("ssdappend-port direct 1%% growth: base=%llu bytes, delta=%llu bytes (%.2f%%), gpu_read=%zu / %zu bytes (%.2f%%)\n",
                        (unsigned long long) e0->base_bytes, (unsigned long long) e1->last_write_bytes,
                        100.0 * (double) e1->last_write_bytes / (double) e0->base_bytes,
                        total_src1_read, total_c1_kv, 100.0 * (double) total_src1_read / (double) total_c1_kv);
            check(never_read_prefix && total_src1_read * 20 < total_c1_kv,
                  "direct-append: put_sources never reads prefix pages from GPU source (< 5% K/V read)");

            check(sp.put_sources(strip_kv(c2), src2, c2.bytes(), A, e, &s2) && sp.size() == 1, "direct-append: 2nd extension");
            const auto e2 = sp.find(s2);
            check(e2 && e2->segments.size() == 2 && dir_file_count(sp.dir()) == 3, "direct-append: base + 2 segments on disk");

            // Stream the direct-parked chain back via take_serial + limits.on_kv_layer
            size_t seen_l = 0;
            bool stream_ok = true;
            SessionReadLimits lim;
            lim.admit = [](uint64_t, std::string& w) { w = "should skip admit when streaming"; return false; };
            lim.on_kv_layer = [&](const SavedConversation& head, size_t L, ConversationKv& kv, std::string&) {
                const auto& want = c2.kv[L];
                stream_ok = stream_ok && L == seen_l && head.kv.size() == c2.kv.size() &&
                            same_ckpt(head.live, c2.live) &&
                            kv.format == want.format && kv.cells == want.cells && kv.pooled_rows == want.pooled_rows &&
                            kv.k == want.k && kv.v == want.v && kv.k_scale == want.k_scale &&
                            kv.v_scale == want.v_scale && kv.pooled == want.pooled;
                ++seen_l;
                return true;
            };
            SavedConversation head_out;
            check(sp.take_serial(s2, A, lim, head_out, e) && stream_ok && seen_l == c2.kv.size() &&
                  head_out.kv.size() == c2.kv.size() && head_out.kv[0].bytes() == 0 && same_ckpt(head_out.live, c2.live),
                  "direct-append: take_serial streams assembled chain layer-by-layer with exact bytes");
            check(sp.size() == 0 && sp.bytes() == 0 && dir_file_count(sp.dir()) == 0,
                  "direct-append: non-persistent streamed take removes base and all segments");
            sp.close();
        }

        // 2. Direct park (put_sources) across ALL KVarN formats (kvarn5=4, kvarn65=388, kvarn56=6148) + streamed read-back
        {
            const int kvarn_fmts[3] = {4, 4 | (6 << 6), 4 | (6 << 10)};
            for (int fi = 0; fi < 3; ++fi) {
                ConversationSpill sp;
                std::string e;
                check(sp.open(aroot, uint64_t(128) << 20, e), "kvarn-direct: open");
                const int fmt = kvarn_fmts[fi];
                // 12000 tokens (~10 MiB base) -> 12100 tokens: crosses 12032 seal boundary; delta (~1.2 MiB incl. stage) < base/4
                const SavedConversation k0 = make_kvarn_conv(12000, 1500 + fi * 100, fmt, uint8_t(1 + fi * 4));
                const SavedConversation k1 = make_kvarn_conv(12100, 1500 + fi * 100, fmt, uint8_t(2 + fi * 4));
                std::vector<SrcSpan> kl0, kl1;
                const auto ks0 = wrap_sources(k0, kl0);
                const auto ks1 = wrap_sources(k1, kl1);
                uint64_t s0 = 0, s1 = 0;
                check(sp.put_sources(strip_kv(k0), ks0, k0.bytes(), A, e, &s0), "kvarn-direct: base");
                std::vector<SessionKvPatchPlan> kp1;
                check(session_segment_plan(k0.live.ids.size(), session_kv_meta_of(k0), k1.live.ids.size(), ks1, kp1), "kvarn-direct: plan");
                check(sp.put_sources(strip_kv(k1), ks1, k1.bytes(), A, e, &s1), "kvarn-direct: append seg1");
                const auto e1 = sp.find(s1);
                check(e1 && e1->segments.size() == 1 && e1->last_write_bytes < e1->base_bytes / 4,
                      "kvarn-direct: KVarN direct park appended a small delta segment");
                bool kvarn_no_prefix = !kl1.empty();
                for (const auto& spn : kl1)
                    if (spn.offset < kp1[spn.layer].patch_offsets[spn.part]) kvarn_no_prefix = false;
                check(kvarn_no_prefix, "kvarn-direct: sealed 128-token groups and sealed grp_meta were never read from GPU source");
                size_t got = 0;
                bool ok_l = true;
                SessionReadLimits lim;
                lim.on_kv_layer = [&](const SavedConversation& h, size_t L, ConversationKv& kv, std::string&) {
                    const auto& w = k1.kv[L];
                    ok_l = ok_l && L == got && h.live.ids == k1.live.ids && kv.k == w.k && kv.v == w.v &&
                           kv.k_scale == w.k_scale && kv.v_scale == w.v_scale && kv.pooled == w.pooled;
                    ++got;
                    return true;
                };
                SavedConversation hout;
                check(sp.take_serial(s1, A, lim, hout, e) && ok_l && got == k1.kv.size(),
                      "kvarn-direct: KVarN chain streams back byte-for-byte via on_kv_layer");
                sp.close();
            }
        }

        // 3. Pinned chain survives a park: eviction pressure, supersede/extend (put & put_sources), drop_superseded
        {
            const SavedConversation a0 = make_kv_conv(2000, 2000, 1);
            const SavedConversation a1 = make_kv_conv(2020, 2000, 2);
            const SavedConversation a2 = make_kv_conv(2040, 2000, 3);
            const SavedConversation a3 = make_kv_conv(2060, 2000, 4);
            const SavedConversation b0 = make_kv_conv(2000, 3000, 5);
            const SavedConversation c0 = make_kv_conv(2000, 4000, 6);
            // Budget holds two conversations + small segments, NOT three
            const uint64_t cap = (uint64_t) a0.bytes() * 2 + (uint64_t(4) << 20);
            ConversationSpill sp;
            std::string e;
            check(sp.open(aroot, cap, e), "pin-chain: open");
            uint64_t sa = 0, sb = 0, sc = 0;
            check(sp.put(a0, A, e) && sp.put(a1, A, e) && sp.put(a2, A, e, &sa), "pin-chain: build 2-seg chain A");
            check(sp.put(b0, A, e, &sb) && sp.size() == 2, "pin-chain: add B");
            const auto ea_before = sp.find(sa);
            check(ea_before && ea_before->segments.size() == 2, "pin-chain: A has 2 segments");

            // Pin the older chain A; parking C must evict B and keep A's base + both segments intact!
            sp.pin(sa);
            check(sp.put(c0, A, e, &sc) && sp.find(sa) && !sp.find(sb) && sp.find(sc),
                  "pin-chain: parking C evicts unpinned B, keeping pinned chain A");
            check(fs::exists(ea_before->file) && fs::exists(ea_before->segments[0]) && fs::exists(ea_before->segments[1]),
                  "pin-chain: base and every segment of pinned chain A remain on disk");

            // Parking an extension of pinned chain A via put_sources must NOT modify/append-in-place or drop pinned A!
            std::vector<SrcSpan> a3_log;
            const auto a3_src = wrap_sources(a3, a3_log);
            uint64_t sa3 = 0;
            check(sp.put_sources(strip_kv(a3), a3_src, a3.bytes(), A, e, &sa3) &&
                  sp.find(sa) && sp.find(sa3) && !sp.find(sc),
                  "pin-chain: extending pinned chain A via put_sources leaves pinned A untouched and evicts C");
            // drop_superseded must skip pinned chain A while still dropping unpinned sa3
            const auto ds = sp.drop_superseded(a3.live.ids, a3.live.imgs, a3.cvec);
            check(ds == std::vector<size_t>({a3.live.ids.size()}) && sp.find(sa).has_value() && !sp.find(sa3).has_value(),
                  "pin-chain: drop_superseded skips pinned chain A");

            // Stream pinned chain A back intact, then unpin
            SavedConversation back_a;
            check(sp.take_serial(sa, A, {}, back_a, e) && same_conv(back_a, a2),
                  "pin-chain: pinned chain A reads back byte-identical to a2");
            sp.pin(0);
            check(sp.budget().reserved == 0, "pin-chain: budget reservation clean");
            sp.close();
        }

        // 4. Persistent streamed read (on_kv_layer) + torn-tail rollback repairs entry in place (preserving kv meta for next append!)
        {
            const fs::path proot = aroot / "persist-stream-rb";
            fs::remove_all(proot, ec);
            const SavedConversation p0 = make_kv_conv(2000, 5000, 1);
            const SavedConversation p1 = make_kv_conv(2020, 5000, 2);
            const SavedConversation p2 = make_kv_conv(2040, 5000, 3);
            const SavedConversation p3 = make_kv_conv(2060, 5000, 4);
            ConversationSpill sp;
            std::string e;
            size_t ad = 0;
            uint64_t s2 = 0;
            check(sp.open(proot, uint64_t(128) << 20, e, nullptr, &A, &ad) && sp.persistent(), "stream-rb: open persistent");
            check(sp.put(p0, A, e) && sp.put(p1, A, e) && sp.put(p2, A, e, &s2), "stream-rb: base + 2 segs");
            const auto e2 = sp.find(s2);
            check(e2 && e2->segments.size() == 2, "stream-rb: 2 segments");
            // Truncate seg2 on disk
            fs::resize_file(e2->segments[1], 100, ec);
            size_t got_l = 0;
            bool ok_rb = true;
            SessionReadLimits lim;
            lim.on_kv_layer = [&](const SavedConversation& h, size_t L, ConversationKv& kv, std::string&) {
                const auto& w = p1.kv[L];
                ok_rb = ok_rb && L == got_l && h.live.ids == p1.live.ids && kv.k == w.k && kv.v == w.v &&
                        kv.k_scale == w.k_scale && kv.v_scale == w.v_scale && kv.pooled == w.pooled;
                ++got_l;
                return true;
            };
            SavedConversation head_rb;
            check(sp.take_serial(s2, A, lim, head_rb, e) && ok_rb && got_l == p1.kv.size(),
                  "stream-rb: take_serial with on_kv_layer rolls back torn seg2 before callbacks and streams p1");
            const auto rep = sp.find(s2);
            check(rep && rep->segments.size() == 1 && !fs::exists(e2->segments[1]) &&
                  rep->kv.size() == p1.kv.size() && rep->kv[0].sizes[0] == p1.kv[0].k.size(),
                  "stream-rb: repaired entry preserves accurate non-zero kv metadata after streamed rollback");
            // Subsequent put_sources cleanly appends a new seg2 onto the repaired entry!
            std::vector<SrcSpan> p3_log;
            const auto p3_src = wrap_sources(p3, p3_log);
            uint64_t s3 = 0;
            check(sp.put_sources(strip_kv(p3), p3_src, p3.bytes(), A, e, &s3), "stream-rb: put_sources extends repaired chain");
            const auto e3 = sp.find(s3);
            check(e3 && e3->file == e2->file && e3->segments.size() == 2, "stream-rb: new seg2 chained onto repaired entry");
            SavedConversation final_back;
            check(sp.take_serial(s3, A, {}, final_back, e) && same_conv(final_back, p3),
                  "stream-rb: chain extended after streamed rollback reads back exact p3");

            // S1: persistent take_serial with limits.on_kv_layer returning false must NOT delete the healthy chain
            {
                const uint64_t bytes_before = sp.bytes();
                SessionReadLimits ref_lim;
                ref_lim.on_kv_layer = [](const SavedConversation&, size_t L, ConversationKv&, std::string& w) {
                    if (L == 1) { w = "transient GPU OOM"; return false; }
                    return true;
                };
                SavedConversation dummy;
                check(!sp.take_serial(s3, A, ref_lim, dummy, e) && e.find("transient GPU OOM") != std::string::npos,
                      "stream-rb: caller refusal in on_kv_layer fails take_serial with caller reason");
                check(sp.size() == 1 && sp.find(s3).has_value() && sp.bytes() == bytes_before,
                      "stream-rb: persistent chain survives caller on_kv_layer refusal intact");
                SavedConversation after_ref;
                check(sp.take_serial(s3, A, {}, after_ref, e) && same_conv(after_ref, p3),
                      "stream-rb: persistent chain still reads back byte-identical after caller refusal");
            }

            // S2: meta_write failure AFTER rename (meta_published == true) keeps in-memory entries_ and budget_
            // synchronized with disk on both full-file and append paths, so subsequent appends use seq + 1 cleanly
            {
                const fs::path froot = aroot / "meta-post-rename";
                fs::remove_all(froot, ec);
                ConversationSpill spm;
                size_t mad = 0;
                uint64_t mf0 = 0, mf1 = 0, mf2 = 0;
                check(spm.open(froot, uint64_t(128) << 20, e, nullptr, &A, &mad) && spm.persistent(),
                      "meta-pub: open persistent");
                spm.set_meta_post_rename_fail_for_test(true);
                // Full-file path: rename publishes conv-1.meta then simulated dir fsync fails
                check(!spm.put(p0, A, e, &mf0) && e.find("directory") != std::string::npos,
                      "meta-pub: full put reports post-rename directory flush error");
                check(spm.size() == 1 && spm.find(mf0).has_value() && spm.budget().reserved == 0 &&
                      spm.bytes() == spm.find(mf0)->bytes,
                      "meta-pub: full put kept in-memory entry and budget synced with published .meta");
                // Append path: rename publishes conv-1.meta referencing seg1 then simulated dir fsync fails
                check(!spm.put(p1, A, e, &mf1) && e.find("directory") != std::string::npos,
                      "meta-pub: append put reports post-rename directory flush error");
                const auto e_mf1 = spm.find(mf1);
                check(spm.size() == 1 && e_mf1.has_value() && e_mf1->segments.size() == 1 &&
                      spm.budget().reserved == 0 && spm.bytes() == e_mf1->bytes,
                      "meta-pub: append put committed seg1 in memory and budget to match published .meta");
                // Clear fault and append p2: must chain as seg2 (NOT overwrite seg1!) and read back exact p2
                spm.set_meta_post_rename_fail_for_test(false);
                check(spm.put(p2, A, e, &mf2) && spm.find(mf2)->segments.size() == 2 &&
                      spm.find(mf2)->file == e_mf1->file,
                      "meta-pub: subsequent append chains cleanly as seg2 without overwriting seg1");
                SavedConversation mback;
                check(spm.take_serial(mf2, A, {}, mback, e) && same_conv(mback, p2),
                      "meta-pub: chain reads back byte-identical p2");
                spm.close();
            }
            sp.close();
        }

        // 5. Chain limits (kMaxChainSegments = 8 and byte ratio base/4), background writer append, multi-stage fallback
        {
            ConversationSpill sp;
            std::string e;
            check(sp.open(aroot, uint64_t(256) << 20, e), "limits: open");
            // Segment count limit = 8
            size_t tok = 12000;
            uint64_t cur = 0;
            check(sp.put(make_kv_conv(tok, 6000, 1), A, e, &cur), "limits: base");
            const fs::path base0 = sp.find(cur)->file;
            for (int k = 1; k <= (int) ConversationSpill::kMaxChainSegments; ++k) {
                tok += 10;
                check(sp.put(make_kv_conv(tok, 6000, uint8_t(k + 1)), A, e, &cur) &&
                      sp.find(cur)->file == base0 && sp.find(cur)->segments.size() == (size_t) k,
                      "limits: chained within segment cap");
            }
            tok += 10;
            const SavedConversation ninth = make_kv_conv(tok, 6000, 99);
            check(sp.put(ninth, A, e, &cur), "limits: append past the cap triggers full rewrite");
            const auto rew = sp.find(cur);
            check(rew && rew->segments.empty() && rew->file != base0 && !fs::exists(base0) &&
                  dir_file_count(sp.dir()) == 1, "limits: append past the cap deleted old 9-file chain");
            SavedConversation back;
            check(sp.take_serial(cur, A, {}, back, e) && same_conv(back, ninth), "limits: full rewrite exact");

            // Byte ratio limit = base/1 (100% of base_bytes)
            check(sp.put(make_kv_conv(2000, 7000, 1), A, e, &cur), "ratio: base");
            const fs::path rbase = sp.find(cur)->file;
            const uint64_t rbase_bytes = sp.find(cur)->base_bytes;
            size_t rtok = 2000;
            bool rewrote_on_size = false;
            for (int step = 1; step <= 16; ++step) {
                rtok += 400;   // ~20% growth per step -> hits 100% base_bytes cap before 16 segments
                check(sp.put(make_kv_conv(rtok, 7000, uint8_t(step + 1)), A, e, &cur), "ratio: step put");
                const auto en = sp.find(cur);
                if (en->segments.empty()) {
                    rewrote_on_size = en->file != rbase && !fs::exists(rbase) &&
                                      en->full_reason.rfind("size", 0) == 0;
                    break;
                }
                uint64_t seg_sum = 0;
                for (uint64_t sb : en->segment_bytes) seg_sum += sb;
                check(seg_sum <= rbase_bytes, "ratio: cumulative segment bytes stay within base_bytes cap");
            }
            check(rewrote_on_size, "ratio: >100% triggers full rewrite with size full_reason");
            sp.clear();

            // Background writer eviction appends onto existing SSD prefix
            const SavedConversation bw0 = make_kv_conv(2000, 7500, 1);
            const SavedConversation bw1 = make_kv_conv(2040, 7500, 2);
            check(sp.put(bw0, A, e, &cur), "bw-append: seed base on SSD");
            const fs::path bw_base = sp.find(cur)->file;
            {
                BackgroundWriter<SavedConversation> w([&](const SavedConversation& img) -> uint64_t {
                    uint64_t sr = 0; std::string we;
                    return sp.put(img, A, we, &sr) ? sr : 0;
                });
                w.push(SavedConversation(bw1));
                w.wait_idle();
                auto done = w.take_done();
                check(done.size() == 1 && done[0].serial != 0, "bw-append: background writer wrote extension");
                const auto en = sp.find(done[0].serial);
                check(en && en->file == bw_base && en->segments.size() == 1,
                      "bw-append: background writer appended delta segment onto existing SSD base");
                SavedConversation bwb;
                check(sp.take_serial(done[0].serial, A, {}, bwb, e) && same_conv(bwb, bw1),
                      "bw-append: background-appended chain reads back exact");
            }

            // Multi-stage layer split falls back to full files (never chains)
            auto make_split_kv = [&](size_t t, uint8_t seed) {
                SavedConversation s = make_kv_conv(t, 8000, seed, 2);
                SavedConversation st1 = make_kv_conv(t, 8000, uint8_t(seed + 10), 2);
                st1.layer_lo = 2; st1.layer_hi = 4;
                s.stage_images.push_back(std::move(st1));
                return s;
            };
            uint64_t ms0 = 0, ms1 = 0;
            check(sp.put(make_split_kv(2000, 1), A, e, &ms0) && sp.find(ms0)->stages == 1 && sp.find(ms0)->segments.empty(),
                  "split-fallback: first multi-stage put");
            const fs::path ms0_file = sp.find(ms0)->file;
            check(sp.put(make_split_kv(2040, 2), A, e, &ms1) && sp.size() == 1 && sp.find(ms1)->stages == 1 &&
                  sp.find(ms1)->segments.empty() && sp.find(ms1)->file != ms0_file && !fs::exists(ms0_file),
                  "split-fallback: extending multi-stage falls back to full write and deletes old stage files");
            sp.close();
        }

        // 6. Persistent SPM3 adoption across restart, damaged tail rollback, transient IO preservation, non-ASCII UTF-8 path
        {
            const fs::path proot = aroot / fs::path(u8"persist-caf\u00e9");
            fs::remove_all(proot, ec);
            const uint64_t pcap = uint64_t(128) << 20;
            const SavedConversation p0 = make_kv_conv(2000, 9000, 1);
            const SavedConversation p1 = make_kv_conv(2020, 9000, 2);
            const SavedConversation p2 = make_kv_conv(2040, 9000, 3);
            const SavedConversation p3 = make_kv_conv(2060, 9000, 4);
            fs::path pdir, pbase;
            std::vector<fs::path> psegs;
            uint64_t total_b = 0;
            {
                ConversationSpill sp;
                std::string e; size_t ad = 0; uint64_t s2 = 0;
                check(sp.open(proot, pcap, e, nullptr, &A, &ad) && sp.persistent() && ad == 0, "persist: run 1");
                check(sp.put(p0, A, e) && sp.put(p1, A, e) && sp.put(p2, A, e, &s2), "persist: base + 2 segs");
                const auto e2 = sp.find(s2);
                pdir = sp.dir(); pbase = e2->file; psegs = e2->segments; total_b = sp.bytes();
            }
            {
                ConversationSpill sp;
                std::string e; size_t ad = 0; uint64_t s3 = 0;
                check(sp.open(proot, pcap, e, nullptr, &A, &ad) && ad == 1 && sp.bytes() == total_b &&
                      sp.entry(0).segments.size() == 2, "persist: run 2 adopts chain under UTF-8 path");
                check(sp.put(p3, A, e, &s3) && sp.find(s3)->file == pbase && sp.find(s3)->segments.size() == 3,
                      "persist: seg3 chained after restart");
                psegs = sp.find(s3)->segments;
                touch(SpillNamespace::seg_for(pbase, 4));   // orphan uncommitted seg4
            }
            // Corrupt payload byte in seg3 before run 3
            {
                std::fstream f(psegs[2], std::ios::in | std::ios::out | std::ios::binary);
                f.seekg((std::streamoff) (fs::file_size(psegs[2]) / 2));
                char ch = 0; f.read(&ch, 1); ch ^= 0x55;
                f.seekp((std::streamoff) (fs::file_size(psegs[2]) / 2));
                f.write(&ch, 1);
            }
            {
                ConversationSpill sp;
                std::string e; size_t ad = 0;
                check(sp.open(proot, pcap, e, nullptr, &A, &ad) && ad == 1 && sp.entry(0).segments.size() == 2 &&
                      !fs::exists(psegs[2]) && !fs::exists(SpillNamespace::seg_for(pbase, 4)),
                      "persist: run 3 rolls back damaged seg3 and removes orphan seg4");
                SavedConversation back;
                check(sp.take_serial(sp.entry(0).serial, A, {}, back, e) && same_conv(back, p2),
                      "persist: rolled-back chain reads back exact p2");
            }
            // Transient IO lock on seg2 preserves all files across adopt_locked
            bool locked = false;
#if defined(_WIN32)
            HANDLE hlock = CreateFileW(psegs[1].wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            locked = hlock != INVALID_HANDLE_VALUE;
#else
            locked = ::chmod(psegs[1].c_str(), 0) == 0 && ::geteuid() != 0;
#endif
            if (locked) {
                ConversationSpill sp;
                std::string e; size_t ad = 99;
                check(sp.open(proot, pcap, e, nullptr, &A, &ad) && ad == 0 &&
                      fs::exists(pbase) && fs::exists(psegs[0]) && fs::exists(psegs[1]),
                      "persist: transient IO lock preserves chain files in adopt_locked");
                sp.close();
#if defined(_WIN32)
                CloseHandle(hlock);
#else
                (void) ::chmod(psegs[1].c_str(), 0600);
#endif
                ConversationSpill sp2;
                check(sp2.open(proot, pcap, e, nullptr, &A, &ad) && ad == 1 && sp2.entry(0).segments.size() == 2,
                      "persist: chain recovers intact once transient IO lock clears");
                sp2.close();
            }
        }

        // 7. Concurrent put_sources appends + concurrent persistent streamed (on_kv_layer) readers + eviction
        {
            const fs::path croot = aroot / "conc-direct";
            fs::remove_all(croot, ec);
            const SavedConversation p0 = make_kv_conv(2000, 15000, 1);
            const SavedConversation p1 = make_kv_conv(2030, 15000, 2);
            const SavedConversation p2 = make_kv_conv(2060, 15000, 3);
            const SavedConversation p3 = make_kv_conv(2090, 15000, 4);
            const SavedConversation p4 = make_kv_conv(2120, 15000, 5);
            // Cap fits p0 + its 4 delta segments (~1.25x base), but NOT p0 + an evictor (~2x base),
            // so evictors are guaranteed to evict p even while the concurrent reader keeps refreshing p's LRU tick.
            const uint64_t cap = (uint64_t) p0.bytes() + (uint64_t) p0.bytes() / 2 + (uint64_t(1) << 20);
            ConversationSpill sp;
            std::string e; size_t ad = 0; uint64_t s_cur = 0;
            check(sp.open(croot, cap, e, nullptr, &A, &ad) && sp.persistent(), "conc-direct: open");
            std::vector<SrcSpan> l0;
            const auto src0 = wrap_sources(p0, l0);
            check(sp.put_sources(strip_kv(p0), src0, p0.bytes(), A, e, &s_cur), "conc-direct: seed base via put_sources");
            const fs::path tbase = sp.find(s_cur)->file;
            std::atomic<uint64_t> active_serial{s_cur};
            std::vector<SavedConversation> evictors;
            for (int k = 0; k < 5; ++k) evictors.push_back(make_kv_conv(2000, 20000 + k * 1000, uint8_t(10 + k)));
            std::atomic<bool> start_writer{false}, writer_done{false};
            std::atomic<int> read_ok{0}, read_gone{0}, read_bad{0}, appends_ok{0};
            std::thread reader([&] {
                for (int r = 0; r < 300; ++r) {
                    if (r == 1) start_writer.store(true, std::memory_order_release);
                    const uint64_t sr = active_serial.load(std::memory_order_acquire);
                    std::string re;
                    SavedConversation hout;
                    size_t gl = 0;
                    const SavedConversation* want_ref = nullptr;
                    bool match = true;
                    SessionReadLimits lim;
                    lim.on_kv_layer = [&](const SavedConversation& h, size_t L, ConversationKv& kv, std::string&) {
                        if (L == 0) {
                            if (h.live.ids == p0.live.ids) want_ref = &p0;
                            else if (h.live.ids == p1.live.ids) want_ref = &p1;
                            else if (h.live.ids == p2.live.ids) want_ref = &p2;
                            else if (h.live.ids == p3.live.ids) want_ref = &p3;
                            else if (h.live.ids == p4.live.ids) want_ref = &p4;
                            else { match = false; return true; }
                        }
                        if (!want_ref) { match = false; return true; }
                        const auto& w = want_ref->kv[L];
                        match = match && L == gl && kv.k == w.k && kv.v == w.v &&
                                kv.k_scale == w.k_scale && kv.v_scale == w.v_scale && kv.pooled == w.pooled;
                        ++gl;
                        return true;
                    };
                    if (sp.take_serial(sr, A, lim, hout, re)) {
                        if (match && want_ref && gl == want_ref->kv.size()) read_ok.fetch_add(1);
                        else read_bad.fetch_add(1);
                    } else if (re == "no such SSD entry") {
                        read_gone.fetch_add(1);
                        if (writer_done.load(std::memory_order_acquire)) break;
                    } else {
                        read_bad.fetch_add(1);
                    }
                    if (read_gone.load() > 0 && writer_done.load(std::memory_order_acquire)) break;
                }
            });
            std::thread writer([&] {
                while (!start_writer.load(std::memory_order_acquire)) std::this_thread::yield();
                std::string we;
                const SavedConversation* exts[4] = {&p1, &p2, &p3, &p4};
                for (const SavedConversation* ex : exts) {
                    std::vector<SrcSpan> wlog;
                    const auto wsrc = wrap_sources(*ex, wlog);
                    uint64_t ns = 0;
                    if (sp.put_sources(strip_kv(*ex), wsrc, ex->bytes(), A, we, &ns)) {
                        active_serial.store(ns, std::memory_order_release);
                        appends_ok.fetch_add(1);
                    }
                }
                for (const auto& ev : evictors) {
                    std::vector<SrcSpan> elog;
                    const auto esrc = wrap_sources(ev, elog);
                    (void) sp.put_sources(strip_kv(ev), esrc, ev.bytes(), A, we);
                }
                writer_done.store(true, std::memory_order_release);
            });
            reader.join();
            writer.join();
            const uint64_t final_sr = active_serial.load(std::memory_order_acquire);
            if (read_gone.load() == 0) {
                SavedConversation probe; std::string pe;
                if (!sp.take_serial(final_sr, A, {}, probe, pe) && pe == "no such SSD entry") read_gone.fetch_add(1);
            }
            check(appends_ok.load() == 4 && read_bad.load() == 0 && read_ok.load() > 0 && read_gone.load() > 0 &&
                  sp.budget().reserved == 0,
                  "conc-direct: concurrent put_sources appends and streamed readers never hit ENOENT or corruption");
            check(!fs::exists(tbase) && !fs::exists(SpillNamespace::seg_for(tbase, 1)) &&
                  !fs::exists(SpillNamespace::seg_for(tbase, 4)),
                  "conc-direct: deferred unlink removed evicted chain once streamed readers exited");
            sp.close();
        }

        // H. S1: valid persistent tail segment exceeding caller SessionReadLimits is NOT rolled back or deleted
        {
            const fs::path ldir = aroot / "limit-persist";
            fs::remove_all(ldir, ec);
            ConversationSpill sp;
            size_t ad = 0;
            check(sp.open(ldir, uint64_t(256) << 20, err, nullptr, &A, &ad) && sp.persistent(), "limit-persist: open");
            const SavedConversation b0 = make_kv_conv(2000, 9000, 70);
            SavedConversation b1 = make_kv_conv(2020, 9000, 71);
            auto extra_ck = b1.live;
            extra_ck.ids.pop_back();
            extra_ck.imgs.clear();
            b1.checkpoints.push_back(std::move(extra_ck));
            uint64_t s0 = 0, s1 = 0;
            std::vector<SrcSpan> l0, l1;
            const auto src0 = wrap_sources(b0, l0);
            const auto src1 = wrap_sources(b1, l1);
            check(sp.put_sources(strip_kv(b0), src0, b0.bytes(), A, err, &s0) &&
                  sp.put_sources(strip_kv(b1), src1, b1.bytes(), A, err, &s1),
                  "limit-persist: put base (1 ckpt) + seg1 (2 ckpts)");
            const auto e1 = sp.find(s1);
            check(e1.has_value() && e1->segments.size() == 1 && e1->checkpoints.size() == 2,
                  "limit-persist: seg1 has 2 checkpoints");
            const fs::path seg1_p = e1->segments[0];

            SessionReadLimits tight;
            tight.max_checkpoints = 1;
            SavedConversation out;
            check(!sp.take_serial(s1, A, tight, out, err), "limit-persist: tight max_checkpoints fails take_serial");
            check(fs::exists(seg1_p), "limit-persist: healthy seg1 NOT deleted on limit_exceeded");
            const auto after_tight = sp.find(s1);
            check(after_tight.has_value() && after_tight->segments.size() == 1 && after_tight->checkpoints.size() == 2,
                  "limit-persist: entry NOT rolled back or dropped on limit_exceeded");

            SessionReadLimits ok_lim;
            ok_lim.max_checkpoints = 4;
            check(sp.take_serial(s1, A, ok_lim, out, err) && same_conv(out, b1),
                  "limit-persist: full chain still reads intact with sufficient max_checkpoints");
            sp.close();
        }

        // I. S3: used_segments == 0 (torn/corrupt seg1) in both live streamed take_serial and reopen adopt_locked
        {
            const fs::path zdir = aroot / "zero-seg-rb";
            fs::remove_all(zdir, ec);
            const SavedConversation z0 = make_kv_conv(2000, 9000, 80);
            const SavedConversation z1 = make_kv_conv(2020, 9000, 81);
            const SavedConversation z2 = make_kv_conv(2040, 9000, 82);
            fs::path zseg1;

            // (a) Live take_serial(..., on_kv_layer) rolls back torn seg1 -> base (used_segments == 0) and repairs
            {
                ConversationSpill sp;
                size_t ad = 0;
                check(sp.open(zdir, uint64_t(256) << 20, err, nullptr, &A, &ad) && sp.persistent(), "zero-rb-live: open");
                uint64_t s0 = 0, s1 = 0;
                std::vector<SrcSpan> l0, l1;
                const auto src0 = wrap_sources(z0, l0);
                const auto src1 = wrap_sources(z1, l1);
                check(sp.put_sources(strip_kv(z0), src0, z0.bytes(), A, err, &s0) &&
                      sp.put_sources(strip_kv(z1), src1, z1.bytes(), A, err, &s1),
                      "zero-rb-live: write base + seg1");
                const auto e1 = sp.find(s1);
                check(e1.has_value() && e1->segments.size() == 1, "zero-rb-live: seg1 appended");
                const fs::path seg1_p = e1->segments[0];
                fs::resize_file(seg1_p, fs::file_size(seg1_p) / 2);

                SavedConversation shdr;
                std::vector<ConversationKv> got(z0.kv.size());
                size_t got_n = 0;
                SessionReadLimits slim;
                slim.on_kv_layer = [&](const SavedConversation&, size_t L, ConversationKv& kv, std::string&) {
                    got[L] = std::move(kv);
                    ++got_n;
                    return true;
                };
                check(sp.take_serial(s1, A, slim, shdr, err) && got_n == z0.kv.size(),
                      "zero-rb-live: streamed take_serial recovers base when seg1 is torn");
                shdr.kv = std::move(got);
                check(same_conv(shdr, z0), "zero-rb-live: streamed output matches exact base z0");
                const auto rep = sp.find(s1);
                check(rep.has_value() && rep->segments.empty() && rep->last_write_bytes == rep->base_bytes &&
                      rep->live.ids == z0.live.ids && rep->kv.size() == z0.kv.size() && !fs::exists(seg1_p),
                      "zero-rb-live: repair_rolled_back(0) clears segments, deletes torn seg1, restores base metadata");

                // Follow-up put_sources extending z0 cleanly writes a new seg1
                uint64_t s2 = 0;
                std::vector<SrcSpan> l2;
                const auto src2 = wrap_sources(z2, l2);
                check(sp.put_sources(strip_kv(z2), src2, z2.bytes(), A, err, &s2),
                      "zero-rb-live: follow-up put_sources appends new seg1 after base rollback");
                const auto e2 = sp.find(s2);
                check(e2.has_value() && e2->segments.size() == 1 && fs::exists(e2->segments[0]),
                      "zero-rb-live: new seg1 created on disk");
                zseg1 = e2->segments[0];
                SavedConversation back2;
                check(sp.take_serial(s2, A, {}, back2, err) && same_conv(back2, z2),
                      "zero-rb-live: base + new seg1 reads back byte-identical to z2");
                sp.close();
            }

            // (b) Reopen persistent spill with corrupt seg1 -> adopt_locked hits good_segs == 0, sweeps seg1, keeps base
            {
                check(fs::exists(zseg1), "zero-rb-adopt: seg1 present before corruption");
                fs::resize_file(zseg1, fs::file_size(zseg1) / 2);

                ConversationSpill sp2;
                size_t ad2 = 0;
                check(sp2.open(zdir, uint64_t(256) << 20, err, nullptr, &A, &ad2) && ad2 == 1, "zero-rb-adopt: reopen");
                check(!fs::exists(zseg1), "zero-rb-adopt: corrupt seg1 swept on adopt");
                check(sp2.size() == 1 && sp2.entry(0).segments.empty() &&
                      sp2.entry(0).last_write_bytes == sp2.entry(0).base_bytes &&
                      sp2.entry(0).live.ids == z0.live.ids,
                      "zero-rb-adopt: adopted base with empty segments and base metadata");
                SavedConversation back0;
                check(sp2.take_serial(sp2.entry(0).serial, A, {}, back0, err) && same_conv(back0, z0),
                      "zero-rb-adopt: reads back exact base z0");
                sp2.close();

                // Second reopen confirms .meta was rewritten cleanly without seg1
                ConversationSpill sp3;
                size_t ad3 = 0;
                check(sp3.open(zdir, uint64_t(256) << 20, err, nullptr, &A, &ad3) && ad3 == 1, "zero-rb-adopt: second reopen");
                check(sp3.size() == 1 && sp3.entry(0).segments.empty() && sp3.entry(0).live.ids == z0.live.ids,
                      "zero-rb-adopt: rewritten .meta persists base-only state cleanly");
                sp3.close();
            }
        }

        // J. S3: persistent multi-stage take_serial preserves entry when stage_limits[k].on_kv_layer refuses
        {
            const fs::path msdir = aroot / "stage-refuse-persist";
            fs::remove_all(msdir, ec);
            ConversationSpill sp;
            size_t ad = 0;
            check(sp.open(msdir, uint64_t(256) << 20, err, nullptr, &A, &ad) && sp.persistent(), "stage-refuse: open");
            SavedConversation ms = make_kv_conv(2000, 9000, 90);
            ms.stage_images.push_back(make_kv_conv(2000, 9000, 91));
            uint64_t s_ms = 0;
            check(sp.put(ms, A, err, &s_ms), "stage-refuse: put multi-stage entry");
            const auto em = sp.find(s_ms);
            check(em.has_value() && em->stages == 1, "stage-refuse: stored with 1 later stage");
            SessionReadLimits lim0;
            std::vector<SessionReadLimits> slim(1);
            slim[0].on_kv_layer = [](const SavedConversation&, size_t, ConversationKv&, std::string& w) {
                w = "caller cancelled stage 1";
                return false;
            };
            SavedConversation out;
            check(!sp.take_serial(s_ms, A, lim0, out, err, slim), "stage-refuse: stage 1 refusal returns false");
            check(sp.find(s_ms).has_value() && fs::exists(em->file),
                  "stage-refuse: persistent multi-stage entry NOT deleted on stage_limits[k].on_kv_layer refusal");
            std::vector<SessionReadLimits> ok_slim(1);
            check(sp.take_serial(s_ms, A, lim0, out, err, ok_slim) && out.stage_images.size() == 1 &&
                  same_conv(out, ms), "stage-refuse: entry still reads intact after stage 1 refusal");
            sp.close();
        }

        // K. N4: ConversationSpill::take_layers_serial on a persistent chained entry (read, cancel, torn-tail rollback)
        {
            const fs::path tldir = aroot / "take-layers";
            fs::remove_all(tldir, ec);
            ConversationSpill sp;
            size_t ad = 0;
            check(sp.open(tldir, uint64_t(256) << 20, err, nullptr, &A, &ad) && sp.persistent(), "take-layers: open");
            const SavedConversation t0 = make_kv_conv(2000, 9500, 100);
            const SavedConversation t1 = make_kv_conv(2020, 9500, 101);
            const SavedConversation t2 = make_kv_conv(2040, 9500, 102);
            uint64_t s0 = 0, s1 = 0, s2 = 0;
            check(sp.put(t0, A, err, &s0) && sp.put(t1, A, err, &s1) && sp.put(t2, A, err, &s2),
                  "take-layers: put base + 2 segs");
            const auto e2 = sp.find(s2);
            check(e2.has_value() && e2->segments.size() == 2, "take-layers: 2 segments chained");

            // Normal layer-by-layer read of full chain
            SavedConversation full_out;
            size_t got_l = 0;
            check(sp.take_layers_serial(
                      s2, A, {},
                      [&](SavedConversation&& m, size_t n) { full_out = std::move(m); full_out.kv.resize(n); return true; },
                      [&](size_t L, ConversationKv&& kv) { full_out.kv[L] = std::move(kv); ++got_l; return true; },
                      err) && got_l == t2.kv.size() && same_conv(full_out, t2),
                  "take-layers: full chain reads back byte-identical");

            // Caller cancellation in on_layer preserves persistent entry
            check(!sp.take_layers_serial(
                      s2, A, {},
                      [](SavedConversation&&, size_t) { return true; },
                      [](size_t, ConversationKv&&) { return false; },
                      err) && sp.find(s2).has_value() && sp.find(s2)->segments.size() == 2,
                  "take-layers: caller cancellation preserves persistent entry");

            // Truncate seg2 -> take_layers_serial rolls back to t1 and repairs persistent entry
            const fs::path seg2_p = e2->segments[1];
            fs::resize_file(seg2_p, fs::file_size(seg2_p) / 2);
            SavedConversation rb_out;
            size_t rb_l = 0;
            check(sp.take_layers_serial(
                      s2, A, {},
                      [&](SavedConversation&& m, size_t n) { rb_out = std::move(m); rb_out.kv.resize(n); return true; },
                      [&](size_t L, ConversationKv&& kv) { rb_out.kv[L] = std::move(kv); ++rb_l; return true; },
                      err) && rb_l == t1.kv.size() && same_conv(rb_out, t1),
                  "take-layers: torn seg2 rolls back cleanly to t1");
            const auto rep = sp.find(s2);
            check(rep.has_value() && rep->segments.size() == 1 && !fs::exists(seg2_p) && rep->live.ids == t1.live.ids,
                  "take-layers: torn seg2 deleted and entry metadata repaired to t1");
            sp.close();
        }

        // L. Part 3: 6-append checkpoint dedup (put_sources + streamed read), drop, mutated bytes, torn-tail rollback,
        //    persistent restart adoption (SPM4), and full_reason logging for every refusal category.
        {
            const fs::path p3dir = aroot / "part3-ckpt-dedup";
            fs::remove_all(p3dir, ec);
            constexpr size_t kCkptState = 2u << 20;   // 2 MiB live state and 2 MiB per checkpoint (scaled 1/32 of 64 MiB)
            auto make_heavy_ckpt = [&](size_t toks, uint8_t tag, uint64_t used_stamp, bool flip_byte = false) {
                ConversationCheckpoint c;
                c.ids.resize(toks);
                for (size_t i = 0; i < toks; ++i) c.ids[i] = int32_t(50000 + i);
                c.imgs = {{8, 0xCC000000ull + tag}};
                c.gdn.resize(kCkptState);
                for (size_t i = 0; i < c.gdn.size(); ++i) c.gdn[i] = uint8_t((i * 73u + tag * 41u + toks) & 0xffu);
                if (flip_byte) c.gdn[c.gdn.size() / 3] ^= 0x5Au;
                c.ple.assign(4096, uint8_t(tag + 1));
                c.tails.assign(1024, uint8_t(tag + 2));
                c.dead.assign(256, uint8_t(tag + 3));
                c.block_pos.assign(256, uint8_t(tag + 4));
                c.used = used_stamp;
                return c;
            };
            auto make_heavy_conv = [&](size_t toks, const std::vector<ConversationCheckpoint>& cks, uint8_t live_tag) {
                SavedConversation s = make_kv_conv(toks, 50000, live_tag, 4);
                s.live.imgs = {{8, 0xCC000001ull}};
                s.live.gdn.resize(kCkptState);
                for (size_t i = 0; i < s.live.gdn.size(); ++i) s.live.gdn[i] = uint8_t((i * 89u + live_tag * 29u) & 0xffu);
                s.live.ple.assign(4096, uint8_t(live_tag));
                s.checkpoints = cks;
                return s;
            };

            std::vector<ConversationCheckpoint> cks;
            cks.push_back(make_heavy_ckpt(10000, 1, 100));
            std::vector<SavedConversation> turns;
            turns.push_back(make_heavy_conv(12000, cks, 1));
            for (int t = 1; t <= 6; ++t) {
                if (t == 2) cks[0].used = 500;   // LRU stamp bumped; bytes identical -> still deduplicated
                cks.push_back(make_heavy_ckpt(12000 + size_t(t - 1) * 128, uint8_t(t + 1), uint64_t(100 + t)));
                turns.push_back(make_heavy_conv(12000 + size_t(t) * 128, cks, uint8_t(t + 1)));
            }

            uint64_t ser = 0;
            fs::path p3_base;
            {
                ConversationSpill sp;
                size_t ad = 0;
                check(sp.open(p3dir, uint64_t(512) << 20, err, nullptr, &A, &ad) && sp.persistent(), "p3-spill: open");
                std::vector<SrcSpan> l0;
                const auto src0 = wrap_sources(turns[0], l0);
                check(sp.put_sources(strip_kv(turns[0]), src0, turns[0].bytes(), A, err, &ser), "p3-spill: base via put_sources");
                const auto e0 = sp.find(ser);
                check(e0.has_value() && e0->segments.empty() && e0->full_reason.empty(), "p3-spill: base written cleanly");
                p3_base = e0->file;
                const uint64_t base_b = e0->base_bytes;
                std::printf("ssdappend-part3 spill_test (2 MiB live + 2 MiB/ckpt, 6 direct appends): base=%llu bytes\n",
                            (unsigned long long) base_b);

                for (int t = 1; t <= 6; ++t) {
                    std::vector<SrcSpan> lt;
                    const auto srct = wrap_sources(turns[t], lt);
                    check(sp.put_sources(strip_kv(turns[t]), srct, turns[t].bytes(), A, err, &ser),
                          "p3-spill: direct append turn");
                    const auto et = sp.find(ser);
                    check(et.has_value() && et->file == p3_base && et->segments.size() == (size_t) t &&
                          et->full_reason.empty() && et->checkpoint_meta.size() == turns[t].checkpoints.size(),
                          "p3-spill: appended onto same chain with checkpoint_meta populated");
                    const uint64_t seg_b = et->last_write_bytes;
                    const uint64_t full_b = turns[t].bytes();
                    std::printf("  turn %d (%zu ckpts): seg=%llu bytes (%.1f%% of full %llu bytes)\n",
                                t, turns[t].checkpoints.size(), (unsigned long long) seg_b,
                                100.0 * double(seg_b) / double(full_b), (unsigned long long) full_b);
                    // Each segment should be ~2 MiB live + 2 MiB 1 new ckpt + small K/V delta (< 6 MiB),
                    // NOT 2 MiB + (t+1)*2 MiB!
                    check(seg_b > 2 * kCkptState && seg_b < 2 * kCkptState + (3u << 20),
                          "p3-spill: segment size is ~live + 1 new checkpoint + K/V delta");
                }

                // Whole and streamed (on_kv_layer) reads of 6-append chain must be byte-identical
                SavedConversation wb;
                check(sp.take_serial(ser, A, {}, wb, err) && same_conv(wb, turns[6]),
                      "p3-spill: whole take_serial of 6-append dedup chain byte-identical");
                SavedConversation sb;
                std::vector<ConversationKv> skv(turns[6].kv.size());
                size_t sn = 0;
                SessionReadLimits slim;
                slim.on_kv_layer = [&](const SavedConversation&, size_t L, ConversationKv& kv, std::string&) {
                    skv[L] = std::move(kv); ++sn; return true;
                };
                check(sp.take_serial(ser, A, slim, sb, err) && sn == turns[6].kv.size(),
                      "p3-spill: streamed take_serial succeeds");
                sb.kv = std::move(skv);
                check(same_conv(sb, turns[6]), "p3-spill: streamed take_serial byte-identical");

                // Turn 7: DROP old checkpoints (0 and 3) + MUTATE checkpoint 1 under same token count
                std::vector<ConversationCheckpoint> t7_cks;
                t7_cks.push_back(make_heavy_ckpt(12000, 2, 200, /*flip_byte=*/true));   // same ids, mutated payload -> inline
                t7_cks.push_back(cks[4]);   // kept from seg4 -> ref
                t7_cks.push_back(cks[6]);   // kept from seg6 -> ref
                const SavedConversation turn7 = make_heavy_conv(12000 + 7 * 128, t7_cks, 70);
                std::vector<SrcSpan> l7;
                const auto src7 = wrap_sources(turn7, l7);
                check(sp.put_sources(strip_kv(turn7), src7, turn7.bytes(), A, err, &ser), "p3-spill: turn 7 (drop + mutate)");
                const auto e7 = sp.find(ser);
                check(e7.has_value() && e7->file == p3_base && e7->segments.size() == 7 &&
                      e7->last_write_bytes > 2 * kCkptState && e7->last_write_bytes < 2 * kCkptState + (3u << 20),
                      "p3-spill: turn 7 wrote only live + 1 mutated checkpoint + K/V delta");
                SavedConversation back7;
                check(sp.take_serial(ser, A, {}, back7, err) && same_conv(back7, turn7),
                      "p3-spill: turn 7 (drop + mutated bytes) reads back byte-identical");
                sp.close();
            }

            // Persistent restart adoption (SPM4) + torn seg7 rollback resolving all 7 refs from base + seg1..seg6!
            {
                const fs::path seg7_p = SpillNamespace::seg_for(p3_base, 7);
                check(fs::exists(seg7_p), "p3-adopt: seg7 present");
                fs::resize_file(seg7_p, fs::file_size(seg7_p) / 2);   // tear seg7!

                ConversationSpill sp2;
                size_t ad2 = 0;
                check(sp2.open(p3dir, uint64_t(512) << 20, err, nullptr, &A, &ad2) && ad2 == 1,
                      "p3-adopt: reopen adopts chain after torn seg7");
                check(!fs::exists(seg7_p) && sp2.entry(0).segments.size() == 6 &&
                      sp2.entry(0).checkpoints.size() == 7 && sp2.entry(0).checkpoint_meta.size() == 7,
                      "p3-adopt: rolled back torn seg7, swept file, restored all 7 checkpoints & checkpoint_meta");
                SavedConversation back6;
                check(sp2.take_serial(sp2.entry(0).serial, A, {}, back6, err) && same_conv(back6, turns[6]),
                      "p3-adopt: rolled-back chain reads back byte-identical turns[6]");

                // After restart adoption, a new turn 7 with 0 new checkpoints (only keeping all 7 existing) appends as ~live + K/V (~2 MiB)!
                const SavedConversation turn7_norew = make_heavy_conv(12000 + 7 * 128, cks, 71);
                uint64_t ser7b = 0;
                std::vector<SrcSpan> l7b;
                const auto src7b = wrap_sources(turn7_norew, l7b);
                check(sp2.put_sources(strip_kv(turn7_norew), src7b, turn7_norew.bytes(), A, err, &ser7b),
                      "p3-adopt: post-restart append with 0 new checkpoints");
                const auto e7b = sp2.find(ser7b);
                check(e7b.has_value() && e7b->segments.size() == 7 &&
                      e7b->last_write_bytes > kCkptState && e7b->last_write_bytes < kCkptState + (2u << 20),
                      "p3-adopt: post-restart append deduplicated ALL 7 checkpoints (size ~live + K/V only!)");
                std::printf("  post-restart 0-new-ckpt turn (%zu ckpts all ref): seg=%llu bytes (%.1f%% of full %llu bytes)\n",
                            turn7_norew.checkpoints.size(), (unsigned long long) e7b->last_write_bytes,
                            100.0 * double(e7b->last_write_bytes) / double(turn7_norew.bytes()),
                            (unsigned long long) turn7_norew.bytes());
                SavedConversation back7b;
                check(sp2.take_serial(ser7b, A, {}, back7b, err) && same_conv(back7b, turn7_norew),
                      "p3-adopt: post-restart append reads back byte-identical");
                sp2.close();
            }


            // ---- REVIEW EXTRA (not in the author's tests) ----
            {   // X1: a CLEAN restart (no torn tail) adopts all 7 segments incl. refs; then append 8th, restart again
                const SavedConversation turn7_n = make_heavy_conv(12000 + 7 * 128, cks, 71);
                ConversationSpill sp3;
                size_t ad3 = 0;
                check(sp3.open(p3dir, uint64_t(512) << 20, err, nullptr, &A, &ad3) && ad3 == 1, "rx1: reopen");
                const auto en3 = sp3.entry(0);
                check(en3.segments.size() == 7 && en3.checkpoints.size() == 7 && en3.checkpoint_meta.size() == 7,
                      "rx1: clean adoption keeps all 7 segments and full checkpoint_meta");
                bool flat = true;
                for (const auto& cm : en3.checkpoint_meta) flat = flat && !cm.is_ref && cm.source_seq <= 7;
                check(flat, "rx1: checkpoint_meta flattened");
                SavedConversation r3;
#ifdef _WIN32
                IO_COUNTERS io0{}, io1{};
                GetProcessIoCounters(GetCurrentProcess(), &io0);
#endif
                check(sp3.take_serial(en3.serial, A, {}, r3, err) && same_conv(r3, turn7_n), "rx1: whole read after clean adoption");
#ifdef _WIN32
                GetProcessIoCounters(GetCurrentProcess(), &io1);
                uint64_t chain_total = en3.base_bytes;
                for (uint64_t sb : en3.segment_bytes) chain_total += sb;
                const uint64_t rd = io1.ReadTransferCount - io0.ReadTransferCount;
                std::printf("  rx6: whole read of 7-seg chain: file bytes (base+segs)=%llu, bytes requested from OS=%llu (x%.2f of chain; base=%llu segs=%llu)\n",
                            (unsigned long long) chain_total, (unsigned long long) rd, double(rd) / double(chain_total),
                            (unsigned long long) en3.base_bytes, (unsigned long long) (chain_total - en3.base_bytes));
#endif
                // turn 8: keep 7 ckpts + 1 new
                std::vector<ConversationCheckpoint> c8 = cks;
                c8.push_back(make_heavy_ckpt(13000, 9, 900));
                const SavedConversation turn8 = make_heavy_conv(12000 + 8 * 128, c8, 72);
                uint64_t s8 = 0;
                std::vector<SrcSpan> l8;
                const auto src8 = wrap_sources(turn8, l8);
                check(sp3.put_sources(strip_kv(turn8), src8, turn8.bytes(), A, err, &s8), "rx1: append turn 8");
                const auto e8 = sp3.find(s8);
                check(e8 && e8->segments.size() == 8 && e8->last_write_bytes < 2 * kCkptState + (3u << 20), "rx1: seg8 small (7 refs + 1 inline)");
                // streamed read
                SavedConversation sb8; std::vector<ConversationKv> skv8(turn8.kv.size());
                SessionReadLimits lim8;
                lim8.on_kv_layer = [&](const SavedConversation&, size_t L, ConversationKv& kv, std::string&) { skv8[L] = std::move(kv); return true; };
                check(sp3.take_serial(s8, A, lim8, sb8, err), "rx1: streamed read of 8-seg chain");
                sb8.kv = std::move(skv8);
                check(same_conv(sb8, turn8), "rx1: streamed 8-seg byte-identical");
                // X2: tear seg 8 while the entry is live; a streamed read must roll back to 7 and repair the entry
                const fs::path seg8_p = SpillNamespace::seg_for(e8->file, 8);
                fs::resize_file(seg8_p, fs::file_size(seg8_p) / 2);
                SavedConversation sb7; std::vector<ConversationKv> skv7(turn7_n.kv.size());
                size_t nmeta = 0;
                SessionReadLimits lim7;
                lim7.on_kv_layer = [&](const SavedConversation&, size_t L, ConversationKv& kv, std::string&) { if (L < skv7.size()) skv7[L] = std::move(kv); return true; };
                const bool r8 = sp3.take_serial(s8, A, lim7, sb7, err);
                std::printf("  rx2: streamed read after live tear of seg8: ok=%d err='%s'\n", (int) r8, err.c_str());
                (void) nmeta;
                if (r8) {
                    sb7.kv = std::move(skv7);
                    check(same_conv(sb7, turn7_n), "rx2: rolled back to 7 segs, byte-identical to turn 7");
                }
                const auto after = sp3.find(s8);
                std::printf("  rx2: entry after: %s segs=%zu\n", after ? "present" : "gone", after ? after->segments.size() : size_t(0));
                if (after) {
                    bool meta_same = after->checkpoint_meta.size() == en3.checkpoint_meta.size();
                    for (size_t i = 0; meta_same && i < en3.checkpoint_meta.size(); ++i) {
                        const auto& a = after->checkpoint_meta[i]; const auto& b = en3.checkpoint_meta[i];
                        meta_same = a.source_seq == b.source_seq && a.source_index == b.source_index &&
                                    a.content_hash == b.content_hash && a.token_count == b.token_count;
                    }
                    check(after->segments.size() == 7 && after->checkpoints.size() == 7 && meta_same,
                          "rx2: repair_rolled_back restores checkpoint_meta of the 7-segment chain");
                }
                // X3: damage the BASE inside checkpoint 0 (referenced by many segments)
                sp3.close();
            }
            {   // X3: flip a byte inside base checkpoint 0 (all segments ref it): the chain must not return bad bytes
                ConversationSpill sp4;
                size_t ad4 = 0;
                check(sp4.open(p3dir, uint64_t(512) << 20, err, nullptr, &A, &ad4), "rx3: reopen");
                if (sp4.size() == 1) {
                    const auto e4 = sp4.entry(0);
                    std::printf("  rx3: entry segs=%zu base_bytes=%llu\n", e4.segments.size(), (unsigned long long) e4.base_bytes);
                    {
                        std::fstream io(e4.file, std::ios::in | std::ios::out | std::ios::binary);
                        io.seekp((std::streamoff) (3u << 20));
                        char c = 0; io.seekg((std::streamoff) (3u << 20)); io.read(&c, 1); c ^= 0x40;
                        io.seekp((std::streamoff) (3u << 20)); io.write(&c, 1);
                    }
                    SavedConversation bad; size_t layers = 0;
                    SessionReadLimits limx;
                    limx.on_kv_layer = [&](const SavedConversation&, size_t, ConversationKv&, std::string&) { ++layers; return true; };
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool rb = sp4.take_serial(e4.serial, A, limx, bad, err);
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("  rx3: damaged base ckpt: streamed ok=%d layers_delivered=%zu time=%.3f s err='%s'\n", (int) rb, layers, sec, err.c_str());
                    check(!rb, "rx3: damaged base must fail");
                }
                sp4.close();
            }

            {   // X4: the SAME checkpoint twice in one conversation (two refs to one origin, different used stamps)
                const fs::path ddir = aroot / "part3-dup";
                fs::remove_all(ddir, ec);
                ConversationSpill spd;
                size_t add = 0;
                check(spd.open(ddir, uint64_t(512) << 20, err, nullptr, &A, &add), "rx4: open");
                std::vector<ConversationCheckpoint> d0 = {make_heavy_ckpt(10000, 1, 100)};
                std::vector<SavedConversation> dt;
                dt.push_back(make_heavy_conv(12000, d0, 1));
                // turn 1: the base checkpoint twice (two refs to base index 0, used stamps 100 and 777)
                std::vector<ConversationCheckpoint> d1 = {d0[0], d0[0]};
                d1[1].used = 777;
                dt.push_back(make_heavy_conv(12128, d1, 2));
                // turn 2: a new checkpoint X twice, both inline in seg2 (used 5 and 6)
                std::vector<ConversationCheckpoint> d2 = {make_heavy_ckpt(12000, 5, 5), make_heavy_ckpt(12000, 5, 6), d0[0]};
                dt.push_back(make_heavy_conv(12256, d2, 3));
                // turn 3: X twice again + base ckpt twice: refs to seg2 (non-final) x2 and base x2
                std::vector<ConversationCheckpoint> d3 = {d2[0], d2[1], d0[0], d0[0]};
                d3[1].used = 31; d3[3].used = 32;
                dt.push_back(make_heavy_conv(12384, d3, 4));
                uint64_t sd = 0;
                for (size_t t = 0; t < dt.size(); ++t) {
                    std::vector<SrcSpan> ld;
                    const auto srcd = wrap_sources(dt[t], ld);
                    check(spd.put_sources(strip_kv(dt[t]), srcd, dt[t].bytes(), A, err, &sd), "rx4: put turn");
                    const auto ed = spd.find(sd);
                    std::printf("  rx4: turn %zu segs=%zu last_write=%llu full_reason='%s'\n", t, ed ? ed->segments.size() : 0,
                                ed ? (unsigned long long) ed->last_write_bytes : 0ull, ed ? ed->full_reason.c_str() : "");
                    SavedConversation wd;
                    check(spd.take_serial(sd, A, {}, wd, err) && same_conv(wd, dt[t]), "rx4: whole read byte-identical (duplicate refs)");
                    SavedConversation sdd; std::vector<ConversationKv> skvd(dt[t].kv.size());
                    SessionReadLimits limd;
                    limd.on_kv_layer = [&](const SavedConversation&, size_t L, ConversationKv& kv, std::string&) { skvd[L] = std::move(kv); return true; };
                    check(spd.take_serial(sd, A, limd, sdd, err), "rx4: streamed read ok");
                    sdd.kv = std::move(skvd);
                    check(same_conv(sdd, dt[t]), "rx4: streamed read byte-identical (duplicate refs)");
                }
                spd.close();
            }
            // Full-write refusal reason checks: limits (equal length & 16 segs), identity, pinned, plan, size, stages
            {
                ConversationSpill sp;
                check(sp.open(aroot / "full-reasons", uint64_t(256) << 20, err), "reasons: open");
                const SavedConversation r0 = make_kv_conv(2000, 60000, 1);
                uint64_t rs = 0;
                check(sp.put(r0, A, err, &rs) && sp.find(rs)->full_reason.empty(),
                      "reasons: brand-new conversation has empty full_reason");
                // Same token count -> limits (not longer)
                check(sp.put(r0, A, err, &rs) && sp.find(rs)->full_reason.rfind("limits", 0) == 0,
                      "reasons: equal token count sets limits full_reason");
                // Pinned -> pinned
                sp.pin(rs);
                uint64_t rs_pin = 0;
                check(sp.put(make_kv_conv(2020, 60000, 2), A, err, &rs_pin) &&
                      sp.find(rs_pin)->full_reason.rfind("pinned", 0) == 0,
                      "reasons: pinned prefix sets pinned full_reason");
                sp.pin(0);
                // Different cvec -> identity
                SavedConversation r_cvec = make_kv_conv(2040, 60000, 3);
                r_cvec.cvec = !r0.cvec;
                uint64_t rs_id = 0;
                check(sp.put(r_cvec, A, err, &rs_id) && sp.find(rs_id)->full_reason.rfind("identity", 0) == 0,
                      "reasons: cvec mismatch sets identity full_reason");
                // Incompatible K/V heads -> plan
                SavedConversation r_plan = make_kv_conv(2060, 60000, 4);
                r_plan.kv[0].heads += 1;
                uint64_t rs_pl = 0;
                check(sp.put(r_plan, A, err, &rs_pl) && sp.find(rs_pl)->full_reason.rfind("plan", 0) == 0,
                      "reasons: incompatible K/V layout sets plan full_reason");
                // Layer split -> stages
                SavedConversation r_st = make_kv_conv(2080, 60000, 5);
                r_st.stage_images.push_back(make_kv_conv(2080, 60000, 6));
                uint64_t rs_st = 0;
                check(sp.put(r_st, A, err, &rs_st) && sp.find(rs_st)->full_reason.rfind("stages", 0) == 0,
                      "reasons: layer split sets stages full_reason");
                sp.close();
            }
        }
        fs::remove_all(aroot, ec);
    }

    {   // #11116: SSD spill write and read forward SessionWriteOptions / SessionReadLimits progress and phase callbacks
        SavedConversation big;
        big.live.ids = {10, 20, 30, 40};
        big.live.gdn.assign(1 << 20, 0x5a);
        big.cvec = true;
        const SessionFileIdentity id{77, 88};
        ConversationSpill sp;
        std::string perr;
        check(sp.open(root, uint64_t(64) << 20, perr), "progress: open tier");
        int w_prog = 0, w_phase = 0, r_prog = 0;
        uint64_t w_last_done = 0, r_last_done = 0;
        SessionWriteOptions wopts;
        wopts.progress = [&](uint64_t done, uint64_t) { ++w_prog; w_last_done = done; };
        wopts.phase = [&](const char*, uint64_t) { ++w_phase; };
        uint64_t serial = 0;
        check(sp.put(big, id, perr, &serial, wopts) && serial != 0, "progress: put succeeds");
        check(w_prog >= 2 && w_last_done >= (1u << 20), "progress: put fires progress callbacks");
        check(w_phase >= 1, "progress: put fires phase callbacks (flush/publish)");
        SessionReadLimits rlim;
        rlim.progress = [&](uint64_t done, uint64_t) { ++r_prog; r_last_done = done; };
        SavedConversation back;
        check(sp.take_serial(serial, id, rlim, back, perr) && back.live.gdn == big.live.gdn, "progress: take_serial succeeds");
        check(r_prog >= 1 && r_last_done >= (1u << 20), "progress: take_serial fires progress callbacks");
        sp.close();
    }
#if defined(STRATA_Q4_LITE)
    {   // --session-min-free-mib on every write.  Simulated disk: free space is what the tier's files leave of `disk`.
        constexpr uint64_t MiB = uint64_t(1) << 20, floor = 4096 * MiB;
        const fs::path froot = fs::temp_directory_path() / ("strata-spill-floor-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{61, 62};
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {tag, tag + 1};
            s.live.gdn.assign(1 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        std::string e;
        ConversationSpill sp;
        check(sp.open(froot, 5 * MiB, e, nullptr, &id) && sp.persistent(), "floor: a persistent tier for three entries");
        const fs::path dir = sp.dir();
        auto on_disk = [&] {
            uint64_t b = 0; std::error_code e2;
            for (const auto& f : fs::directory_iterator(dir, e2)) if (f.is_regular_file(e2)) b += f.file_size(e2);
            return b;
        };
        uint64_t disk = floor + 100 * MiB;
        SessionWriteOptions wo;
        wo.min_free_bytes = floor;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = disk - on_disk(); return true; };
        SessionError kind = SessionError::io;
        check(session_space_ok("x", 100 * MiB, wo, e) && !session_space_ok("x", 100 * MiB + 1, wo, e, &kind) && kind == SessionError::storage,
              "floor: exactly the minimum left passes, a byte less does not");
        for (int32_t k = 1; k <= 3; ++k) check(sp.put(img(10 * k), id, e, nullptr, wo, &kind) && kind == SessionError::none, "floor: room: written");
        disk = floor + on_disk() - 2 * MiB;
        const uint64_t before = on_disk();
        check(!sp.put(img(40), id, e, nullptr, wo, &kind) && kind == SessionError::storage, "floor: a write that would pass the minimum is refused");
        check(e == "not enough disk space (2 MiB with the writes in flight plus a reserve of 4096 MiB needed, 4094 MiB free and " + std::to_string(sp.bytes() >> 20) +
              " MiB in entries that could go)", "floor: the refusal names the write's size, not what is missing");
        check(sp.size() == 3 && on_disk() == before && sp.budget().reserved == 0, "floor: the refused write evicted nothing and left no file");
        disk = floor + on_disk() + 3 * MiB / 2;
        check(sp.put(img(40), id, e, nullptr, wo, &kind) && sp.size() == 3 && disk - on_disk() >= floor, "floor: a full tier still takes a write it makes room for");
        check(sp.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "floor: ...by its least recently used entry");
        disk = floor + on_disk() - MiB / 2;
        check(sp.put(img(45), id, e, nullptr, wo, &kind) && sp.size() == 1 && disk - on_disk() >= floor,
              "floor: under the minimum the tier makes room with its own entries");
        disk = floor + on_disk() - MiB;
        check(session_space_ok("x", MiB, wo, e, nullptr, nullptr, 2 * MiB) && !session_space_ok("x", MiB + 1, wo, e, nullptr, nullptr, 2 * MiB),
              "floor: ...exactly enough with what is freed passes, a byte less does not");
        while (sp.size() > 0) sp.drop(0);
        disk = floor + 5 * MiB / 2;
        SessionWriteOptions outer = wo;
        bool tried = false, second = true;
        outer.progress = [&](uint64_t, uint64_t) {
            if (tried) return;
            tried = true;
            std::string e2;
            second = sp.put(img(60), id, e2, nullptr, wo);
        };
        check(sp.put(img(50), id, e, nullptr, outer) && tried && !second, "floor: a write in flight counts");
        SessionWriteOptions beat = wo;
        int beats = 0, phases = 0;
        beat.progress = [&](uint64_t, uint64_t) { ++beats; };
        beat.phase = [&](const char*, uint64_t) { ++phases; };
        disk = floor + on_disk();
        check(!sp.put(img(80), id, e, nullptr, beat, &kind) && kind == SessionError::storage && beats == 0 && phases == 0 && sp.size() == 1,
              "floor: with callbacks set the minimum still refuses, before the file is begun");
        disk = floor + on_disk() + 5 * MiB / 2;
        check(sp.put(img(80), id, e, nullptr, beat, &kind) && beats > 0 && phases > 0, "floor: ...and an accepted write reports to them");
        while (sp.size() > 0) sp.drop(0);
        SessionWriteOptions exact = wo;
        uint64_t room = floor + img(90).bytes() + MiB;
        exact.free_space = [&](const std::string&, uint64_t& out) { out = room; return true; };
        check(!sp.put(img(90), id, e, nullptr, exact, &kind) && kind == SessionError::storage, "floor: the index file counts");
        room += 4096;
        check(sp.put(img(90), id, e, nullptr, exact, &kind) && sp.size() == 1, "floor: ...with room for it: written");
        int asked = 0;
        exact.free_space = [&](const std::string&, uint64_t& out) { out = asked++ == 0 ? 2 * floor : floor; return true; };
        const uint64_t held = on_disk();
        check(!sp.put(img(91), id, e, nullptr, exact, &kind) && kind == SessionError::storage && asked == 2 && on_disk() == held && sp.budget().reserved == 0,
              "floor: the file write checks once more");
        disk = 0;
        wo.free_space = [](const std::string&, uint64_t&) { return false; };
        check(!sp.put(img(70), id, e, nullptr, wo, &kind) && kind == SessionError::io, "floor: free space unknown: refused");
        wo.min_free_bytes = 0;
        check(sp.put(img(70), id, e, nullptr, wo, &kind), "floor: 0 is no check");
        sp.close();
        fs::remove_all(froot, ec);
    }
    {   // the same with the disk's real free space
        constexpr uint64_t MiB = uint64_t(1) << 20;
        const fs::path nroot = fs::temp_directory_path() / ("strata-spill-native-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{71, 72};
        SavedConversation old, longer;
        old.live.ids = {1, 2, 3};
        for (uint64_t i = 0; i < MiB; ++i) old.live.gdn.push_back((uint8_t) (i * 31 >> 3));
        old.cvec = true;
        longer = old;
        longer.live.ids.push_back(4);
        std::string e;
        std::error_code e2;
        auto avail = [&] { const fs::space_info i = fs::space(nroot, e2); return e2 ? 0 : (uint64_t) i.available; };
        ConversationSpill sp;
        check(sp.open(nroot, 5 * MiB / 2, e, nullptr, &id) && sp.persistent() && sp.put(old, id, e), "native: a persistent tier with room for one entry");
        const uint64_t start = avail();
        SessionWriteOptions wo;
        wo.min_free_bytes = start > 128 * MiB ? start - 32 * MiB : 0;
        if (wo.min_free_bytes) {
            std::vector<char> block(MiB);
            std::mt19937 rng(1);
            for (char& c : block) c = (char) rng();
            std::ofstream fill(nroot / "fill", std::ios::binary);
            for (int i = 0; i < 64; ++i) fill.write(block.data(), (std::streamsize) block.size());
        }
        auto under = [&] { return avail() + 16 * MiB < wo.min_free_bytes; };
        SessionError kind = SessionError::none;
        const bool before = under(), refused = !sp.put(longer, id, e, nullptr, wo, &kind), after = under();
        const uint64_t reserved = sp.budget().reserved;
        sp.close();
        fs::remove(nroot / "fill", e2);
        if (before && after) {
            size_t adopted = 0;
            SavedConversation back;
            check(refused && kind == SessionError::storage && reserved == 0, "native: under the minimum: refused");
            check(sp.open(nroot, 5 * MiB / 2, e, nullptr, &id, &adopted) && adopted == 1 && sp.take(0, id, {}, back, e) &&
                  back.live.ids == old.live.ids && back.live.gdn == old.live.gdn, "native: after a restart the old entry is read back in full");
            sp.close();
        } else std::printf("native: too little disk space here, or it did not fall as expected: refusal not tested\n");
        fs::remove_all(nroot, ec);
    }
    {   // the idle writer on a tier smaller than the parked set
        constexpr uint64_t MiB = uint64_t(1) << 20;
        const fs::path groot = fs::temp_directory_path() / ("strata-spill-guard-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{51, 52};
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {1000 + tag, 7};
            s.live.gdn.assign(1 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        auto key = [](const SavedConversation& s) { return (uint64_t) s.live.ids[0] * 1000003ull + s.live.ids.size(); };
        std::vector<SavedConversation> parked;
        for (int32_t k = 0; k < 12; ++k) parked.push_back(img(k));
        SavedConversation live = img(100);
        std::string e;
        ConversationSpill sp;
        check(sp.open(groot, 17 * MiB / 2, e, nullptr, &id), "idle: a tier for 7 of 12");
        SpillWriteGuard g([&](uint64_t serial) { return sp.holds(serial); });
        uint64_t avail = UINT64_MAX / 2;
        SessionWriteOptions wo;
        wo.min_free_bytes = 1;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = avail; return true; };
        std::vector<int> writes(parked.size(), 0);
        int live_writes = 0;
        auto write = [&](const SavedConversation& s, uint64_t keep) {
            uint64_t serial = 0;
            SessionError kind = SessionError::none;
            if (sp.put(s, id, e, &serial, wo, &kind, keep)) { g.written(key(s), serial); return true; }
            g.refused(key(s), kind);
            return false;
        };
        auto idle_period = [&] {
            g.next_period();
            int n = 0;
            for (bool more = true; more && n < 100;) {
                more = false;
                if (!g.skip(key(live), true) && write(live, 0)) { ++live_writes; ++n; more = true; continue; }
                for (size_t i = 0; i < parked.size() && !more; ++i)
                    if (!g.skip(key(parked[i])) && write(parked[i], g.held(key(live), true))) { ++writes[i]; ++n; more = true; }
            }
            return n;
        };
        check(idle_period() == 13 && live_writes == 1 && std::count(writes.begin(), writes.end(), 1) == 12, "idle: one pass writes each once");
        check(sp.size() == 7 && g.held(key(live), true) != 0, "idle: the live conversation is among the 7 the tier keeps");
        check(idle_period() == 0 && idle_period() == 0, "idle: then quiet");
        check(sp.drop_superseded(live.live.ids, {}, true).empty() && g.held(key(live)) != 0, "idle: parked unchanged, it is still on the tier");
        parked[2].live.ids.push_back(9);
        check(idle_period() == 1 && writes[2] == 2, "idle: a conversation that changed is written again");
        sp.drop_serial(g.held(key(live), true));
        check(idle_period() == 1 && live_writes == 2, "idle: the live conversation is written back");
        parked[5].live.ids.push_back(9);
        avail = 0;
        check(idle_period() == 0, "idle: no disk space: not written");
        avail = UINT64_MAX / 2;
        check(g.skip(key(parked[5])), "idle: not tried again in the same period");
        check(idle_period() == 1 && writes[5] == 2, "idle: written in the next period, once there is space");
        parked[6].live.ids.push_back(9);
        parked[6].live.gdn.assign(16 << 20, 1);
        check(idle_period() == 0 && !sp.put(parked[6], id, e, nullptr, wo) && sp.size() > 0, "idle: larger than the tier: refused");
        g.next_period();
        check(g.skip(key(parked[6])), "idle: ...and not tried again in that state");
        {
            ConversationSpill one;
            uint64_t kept = 0;
            SessionError kind = SessionError::io;
            check(one.open(groot / "one", 5 * MiB / 2, e) && one.put(live, id, e, &kept), "keep: a tier for one entry");
            check(!one.put(parked[0], id, e, nullptr, {}, &kind, kept) && kind == SessionError::none && one.find(kept), "keep: never evicted for this write");
            check(one.put(parked[0], id, e) && !one.find(kept), "keep: without it the entry goes, as before");
        }
        {
            ConversationSpill t;
            uint64_t live_sn = 0;
            check(t.open(groot / "trim", 5 * MiB, e, nullptr, &id) && t.put(img(200), id, e, &live_sn) && t.put(img(201), id, e), "trim: two entries");
            SavedConversation grows = img(202);
            SessionWriteOptions grow;
            grow.min_free_bytes = 1;
            grow.free_space = [&](const std::string&, uint64_t& out) { grows.live.gdn.resize(3 * MiB); out = avail; return true; };
            check(t.put(grows, id, e, nullptr, grow, nullptr, live_sn) && t.size() == 2 && t.holds(live_sn) && !t.budget().over(), "trim: the kept entry stays");
        }
        g.clear();
        check(!g.skip(key(parked[6])), "idle: clear() forgets everything");
        sp.close();
        fs::remove_all(groot, ec);
    }
    {   // a grown conversation: its older copies, in RAM and on the tier, go only once the new snapshot is safe
        constexpr uint64_t MiB = uint64_t(1) << 20;
        const fs::path croot = fs::temp_directory_path() / ("strata-spill-commit-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{71, 72};
        auto img = [](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> ckpts) {
            SavedConversation s;
            s.live.ids = std::move(ids);
            s.live.gdn.assign(1 << 20, 1);
            s.cvec = true;
            for (auto& k : ckpts) { ConversationCheckpoint c; c.ids = std::move(k); s.checkpoints.push_back(std::move(c)); }
            return s;
        };
        std::string e;
        ConversationSpill sp;
        check(sp.open(croot, 64 * MiB, e, nullptr, &id), "commit: a persistent tier");
        ConversationCache cache(64 * MiB, 2);
        const SavedConversation older = img({1, 2, 3, 20, 900}, {{1, 2, 3}, {1, 2, 3, 20}});
        const SavedConversation grown = img({1, 2, 3, 20, 30, 901}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
        const std::vector<int32_t> prompt = {1, 2, 3, 20, 900, 5}, other = {500, 501, 5};
        const uint64_t need = grown.bytes(), theirs = older.bytes();
        check(sp.put(older, id, e) && cache.put(SavedConversation(older)) && cache.put(img({500, 501}, {})) && cache.size() == 2,
              "commit: the older copy in RAM and on the tier, another conversation in RAM");
        const uint64_t first = cache.serial_at(0);
        SessionWriteOptions wo;
        uint64_t ram = UINT64_MAX / 2;
        bool takes = false;
        sp.tier_disk_probe = [](uint64_t& out) { out = UINT64_MAX / 2; return true; };
        size_t aside = 0, made_way = 0;
        auto save = [&](bool to_disk) {
            SupersededCopies copies(cache);
            copies.take(grown.live.ids, grown.live.imgs, grown.checkpoints, grown.cvec);
            aside = copies.size();
            made_way = 0;
            if (!to_disk && !cache.make_room(need)) return false;
            const EvictForRam r = evict_for_ram([&] { return conversation_memory_admit(copies.without(ram), need, 0); },
                [&] { return copies.without(ram); },
                [&]() -> size_t { const size_t b = to_disk ? 0 : cache.oldest_evictable_bytes(); if (b && cache.evict_oldest()) ram += b; return b; }, 2);
            if (!r.fits || !copies.make_way(ram, need, [&] { return !to_disk || (takes && sp.can_put(sp.states(grown), need, e)); }, &made_way)) return false;
            if (to_disk && !sp.put(grown, id, e, nullptr, wo)) return false;
            if (!to_disk && !cache.put(SavedConversation(grown))) return false;
            copies.release();
            return true;
        };
        auto kept = [&] {
            return aside == 1 && cache.size() == 2 && cache.serial_at(0) == first && cache.best(prompt, {}, true).tokens == 5 &&
                   sp.size() == 1 && sp.best(prompt, {}, true).tokens == 5;
        };
        ram = need - 1;
        check(!save(true) && kept() && made_way == 0, "commit: RAM short beside the older copy, the tier does not take it: it stays");
        takes = true;
        ram = need - theirs - 1;
        check(!save(true) && kept(), "commit: RAM short even without it: it stays");
        ram = UINT64_MAX / 2;
        wo.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
        check(!save(true) && kept(), "commit: a write that fails at its last step keeps both");
        wo.fault = {};
        ram = need - 1;
        check(save(true) && made_way == 1 && cache.size() == 1 && cache.best(other, {}, true).tokens == 2,
              "commit: RAM short beside the older copy, the tier takes it: it makes way, the snapshot is written");
        check(sp.size() == 1 && sp.best(std::vector<int32_t>{1, 2, 3, 20, 30, 901, 5}, {}, true).tokens == 6, "commit: the tier holds the grown one");
        for (const bool tight : {false, true}) {
            ConversationCache c2(64 * MiB, 2);
            std::swap(cache, c2);
            check(cache.put(SavedConversation(older)) && cache.put(img({500, 501}, {})), "commit: a full cache");
            ram = tight ? need - 1 : UINT64_MAX / 2;
            check(save(false) && made_way == (tight ? 1 : 0) && cache.evictions() == 0 && cache.size() == 2 && cache.best(other, {}, true).tokens == 2 &&
                  cache.best(prompt, {}, true).tokens == 4, "commit: a park RAM takes replaces the older copy and evicts nothing, as before");
        }
        {
            ConversationSpill one;
            check(one.open(croot / "one", 5 * MiB / 2, e, nullptr, &id) && one.put(older, id, e), "replace: a tier for one");
            wo.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            check(!one.put(grown, id, e, nullptr, wo) && one.best(prompt, {}, true).tokens == 5 && one.budget().reserved == 0,
                  "replace: a failed write leaves the older entry");
            one.close();
            {
                ConversationSpill next;
                size_t adopted = 0;
                SavedConversation back;
                check(next.open(croot / "one", 5 * MiB / 2, e, nullptr, &id, &adopted) && adopted == 1 && next.take(0, id, {}, back, e) &&
                          back.live.ids == older.live.ids && back.live.gdn == older.live.gdn && back.checkpoints.size() == older.checkpoints.size(),
                      "replace: after a failed write the reopened tier reads the older entry back in full");
            }
            check(one.open(croot / "one", 5 * MiB / 2, e, nullptr, &id) && one.size() == 1, "replace: again");
            wo.fault = {};
            bool there = false;
            wo.progress = [&](uint64_t, uint64_t) { there = one.best(prompt, {}, true).tokens == 5; };
            check(one.put(grown, id, e, nullptr, wo) && there && one.size() == 1 && one.best(prompt, {}, true).tokens == 4 && !one.budget().over(),
                  "replace: it is there until the grown one is, then goes");
            std::vector<int32_t> big(1 << 19, 9);
            std::copy_n(grown.live.ids.begin(), 6, big.begin());
            const SavedConversation large = img(std::move(big), {{1, 2, 3, 20, 30, 901}});
            check(!one.can_put(one.states(large), large.bytes(), e) && !one.put(large, id, e) && one.size() == 1, "replace: larger than the tier: refused, it stays");
            wo.progress = [](uint64_t, uint64_t) { throw 1; };
            const SavedConversation more = img({1, 2, 3, 20, 30, 901, 7}, {{1, 2, 3, 20, 30}});
            bool threw = false;
            try { (void) one.put(more, id, e, nullptr, wo); } catch (int) { threw = true; }
            check(threw && one.size() == 1 && !one.entry(0).leaving && one.budget().reserved == 0, "replace: an exception leaves nothing promised");
            wo.progress = {};
        }
        {
            ConversationSpill tmp;
            check(tmp.open(croot / "tmp", 5 * MiB / 2, e) && !tmp.persistent() && tmp.put(older, id, e), "temporary: a tier for one");
            bool there = false, past = false;
            SessionWriteOptions w;
            w.progress = [&](uint64_t, uint64_t) { there = tmp.best(prompt, {}, true).tokens == 5; past = tmp.budget().over(); };
            w.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            check(!tmp.put(grown, id, e, nullptr, w) && there && past && tmp.size() == 1 && tmp.budget().reserved == 0 && !tmp.budget().over(),
                  "temporary: a failed write leaves the older entry, and the tier is under its cap again");
            SavedConversation back;
            check(tmp.take(0, id, {}, back, e) && back.live.ids == older.live.ids && back.live.gdn == older.live.gdn &&
                      back.checkpoints.size() == older.checkpoints.size() && tmp.put(older, id, e), "temporary: it reads back in full");
            w.fault = {};
            there = past = false;
            check(tmp.put(grown, id, e, nullptr, w) && there && past && tmp.size() == 1 && !tmp.budget().over() && tmp.take(0, id, {}, back, e) &&
                      back.live.ids == grown.live.ids, "temporary: past its cap only for the write, then the grown one alone");
        }
        {
            const fs::path at = croot / "disk";
            ConversationSpill t;
            check(t.open(at, 64 * MiB, e, nullptr, &id) && t.put(img({500, 1}, {}), id, e) && t.put(older, id, e), "disk: another entry and the older copy");
            const SavedConversation twin = img({1, 2, 3, 20, 30, 902}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
            const uint64_t file = need + MiB, tables = 4096;
            uint64_t room = 0;
            bool readable = true, there = false;
            t.tier_disk_probe = [&](uint64_t& out) { out = room; return readable; };
            SessionWriteOptions w;
            w.progress = [&](uint64_t, uint64_t) { there = t.best(prompt, {}, true).tokens == 5; };
            auto again = [&] {
                for (size_t k = t.size(); k-- > 0;) if (t.entry(k).live.ids[0] == 1) t.drop(k);
                return t.put(older, id, e) && t.size() == 2;
            };
            room = file + tables;
            w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            check(!t.put(grown, id, e, nullptr, w) && t.size() == 2 && t.best(prompt, {}, true).tokens == 5 && t.budget().reserved == 0,
                  "disk: it fills after the question: the write fails, the older one stays");
            w.fault = {};
            check(t.put(grown, id, e, nullptr, w) && there && t.size() == 2, "disk: room for both: it stays until the write is done");
            check(again(), "disk: again");
            room = file;
            check(t.put(grown, id, e, nullptr, w) && !there && t.size() == 2 && t.best(prompt, {}, true).tokens == 4,
                  "disk: room for one: the older one goes first, no other entry, and the write succeeds");
            check(again(), "disk: again");
            room = file;
            w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            check(!t.put(grown, id, e, nullptr, w) && t.size() == 1 && t.best(prompt, {}, true).tokens == 0 && t.budget().reserved == 0,
                  "disk: it went first and the write fails: both are gone, as before");
            for (const bool known : {true, false}) {
                readable = known;
                room = 0;
                check(again(), "disk: again");
                there = false;
                check(t.can_put(t.states(grown), need, e) && !t.put(grown, id, e, nullptr, w) && there && t.size() == 2 &&
                          t.best(prompt, {}, true).tokens == 5 && t.budget().reserved == 0,
                      "disk: too little even without it, or free space unknown: a failed write leaves the older one");
                w.fault = {};
                check(t.put(grown, id, e, nullptr, w) && there && t.size() == 2 && t.best(prompt, {}, true).tokens == 4,
                      "disk: ...and never a refusal: a write that succeeds replaces it");
                w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            }
            readable = true;
            for (size_t k = t.size(); k-- > 0;) if (t.entry(k).live.ids[0] == 1) t.drop(k);
            check(t.put(older, id, e) && t.put(img({700, 1}, {}), id, e) && t.size() == 3, "disk: the older copy and one more");
            bool nested = false, both = false, first_gone = false, kept_older = false;
            SessionWriteOptions in, in2;
            in.progress = [&](uint64_t, uint64_t) { first_gone = t.best(std::vector<int32_t>{700, 1, 5}, {}, true).tokens == 0; };
            in2.progress = [&](uint64_t, uint64_t) { kept_older = t.best(prompt, {}, true).tokens == 5; };
            w.fault = {};
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                room = 2 * file - MiB / 2;
                std::string e2;
                both = t.put(img({700, 1, 2}, {}), id, e2, nullptr, in) && first_gone && t.best(prompt, {}, true).tokens == 5;
                both = both && t.put(twin, id, e2, nullptr, in2) && kept_older && t.size() == 3;
            };
            room = UINT64_MAX / 2;
            const bool ok = t.put(grown, id, e, nullptr, w);
            check(ok && nested && both, "disk: a write under way counts, and what it replaces is not sent first by another");
            t.close();
        }
        {
            ConversationSpill t;
            check(t.open(croot / "marks", 11 * MiB / 2, e, nullptr, &id) && t.put(img({500, 1}, {}), id, e) && t.put(older, id, e), "marks: another entry and the older copy");
            t.tier_disk_probe = [](uint64_t& out) { out = UINT64_MAX / 2; return true; };
            const SavedConversation twin = img({1, 2, 3, 20, 30, 902}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
            auto none = [&] { for (size_t k = 0; k < t.size(); ++k) if (t.entry(k).leaving) return false; return t.budget().reserved == 0; };
            const std::vector<int32_t> rest = {500, 1, 5};
            bool nested = false, inner = false;
            SessionWriteOptions w, bad;
            bad.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                std::string e2;
                inner = !t.put(twin, id, e2, nullptr, bad) && t.best(prompt, {}, true).tokens == 5;
                inner = inner && t.put(img({700, 1}, {}), id, e2) && t.best(rest, {}, true).tokens == 2 && t.size() == 3;
            };
            check(t.put(grown, id, e, nullptr, w) && inner && t.size() == 3 && t.best(rest, {}, true).tokens == 2 && none(),
                  "marks: a second write that fails leaves the first one's mark: no other entry goes");
            for (size_t k = t.size(); k-- > 0;) if (t.entry(k).live.ids[0] != 500) t.drop(k);
            check(t.put(older, id, e) && t.size() == 2, "marks: again");
            nested = false;
            w.fault = bad.fault;
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                std::string e2;
                inner = t.put(img({700, 1}, {}), id, e2);
            };
            check(!t.put(grown, id, e, nullptr, w) && inner && t.size() == 3 && t.best(prompt, {}, true).tokens == 5 && none(),
                  "marks: a write that replaces nothing marks nothing, and one that fails takes its marks back");
            t.close();
        }
        sp.close();
        fs::remove_all(croot, ec);
    }
    {   // Q4-73 (#8357 / #12412 / #9521): put_sources streams K/V without a host copy and guard() shields restore victims
        auto pattern = [](size_t n, uint8_t seed) {
            ConversationBuffer b;
            b.resize(n);
            b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
                for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
                return true;
            });
            return b;
        };
        SavedConversation full;
        for (size_t i = 0; i < full.geometry.size(); ++i) full.geometry[i] = int64_t(100 + i);
        full.layer_lo = 0; full.layer_hi = 48;
        full.cvec = true;
        full.live.ids = {7, 8, 9, 10, 11};
        full.live.gdn.assign(1 << 16, 3);
        ConversationCheckpoint ck;
        ck.ids = {7, 8, 9};
        ck.gdn.assign(1 << 16, 4);
        full.checkpoints.push_back(ck);
        for (int layer = 0; layer < 2; ++layer) {
            ConversationKv kv;
            kv.format = 2; kv.cells = 1024; kv.heads = 2; kv.head_dim = 256; kv.page_size = 64; kv.pooled_rows = 0; kv.idx_dim = 128;
            kv.k = pattern(layer == 0 ? (17u << 20) + 5 : 4096, uint8_t(layer));
            kv.v = pattern(4096 + layer, uint8_t(layer + 10));
            kv.k_scale = pattern(512, uint8_t(layer + 20));
            kv.v_scale = pattern(512, uint8_t(layer + 30));
            full.kv.push_back(std::move(kv));
        }
        SavedConversation meta = full;
        meta.kv.clear();
        std::vector<SessionKvSource> sources;
        for (const auto& k : full.kv) {
            SessionKvSource s;
            s.format = k.format; s.cells = k.cells; s.heads = k.heads; s.head_dim = k.head_dim;
            s.page_size = k.page_size; s.pooled_rows = k.pooled_rows; s.idx_dim = k.idx_dim;
            const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (size_t i = 0; i < 5; ++i) s.sizes[i] = parts[i]->size();
            s.read = [parts](size_t part, size_t offset, void* dst, size_t n) { return parts[part]->read(dst, offset, n); };
            sources.push_back(std::move(s));
        }
        const fs::path sroot = fs::temp_directory_path() / ("strata-spill-stream-" + std::to_string(std::random_device{}()));
        fs::remove_all(sroot, ec);
        const SessionFileIdentity id{0x5a, 3};
        std::string err;
        ConversationSpill sp;
        check(sp.open(sroot, uint64_t(256) << 20, err), "stream: open");
        uint64_t s1 = 0, s2 = 0;
        check(!sp.put_sources(full, sources, id, err, &s1), "stream: meta that still carries K/V is refused");
        check(sp.put_sources(meta, sources, id, err, &s1) && s1 != 0 && sp.size() == 1, "stream: written from the sources");
        const auto m = sp.best(std::vector<int32_t>{7, 8, 9, 10, 11, 12}, {}, true);
        check(m.tokens == 5 && m.live && m.serial == s1, "stream: found by its live tokens");
        check(sp.best(std::vector<int32_t>{7, 8, 9, 99}, {}, true).tokens == 3, "stream: its checkpoint is listed too");
        const uint64_t streamed_bytes = sp.find(s1)->bytes;
        SavedConversation back;
        check(sp.take_serial(s1, id, {}, back, err), "stream: read back");
        bool same_kv = back.kv.size() == full.kv.size();
        for (size_t l = 0; same_kv && l < full.kv.size(); ++l) {
            const auto& a = full.kv[l]; const auto& b2 = back.kv[l];
            same_kv = a.k.size() == b2.k.size() && a.v.size() == b2.v.size() && a.cells == b2.cells;
            std::vector<uint8_t> x(a.k.size()), y(b2.k.size());
            same_kv = same_kv && a.k.read(x.data(), 0, x.size()) && b2.k.read(y.data(), 0, y.size()) && x == y;
        }
        check(same_kv && back.live.ids == full.live.ids && back.live.gdn == full.live.gdn &&
              back.checkpoints.size() == 1 && back.checkpoints[0].ids == ck.ids, "stream: byte for byte what was streamed");
        check(sp.put(full, id, err, &s2) && sp.find(s2)->bytes == streamed_bytes, "stream: same file size as put()");
        auto broken = sources;
        broken[1].read = [](size_t, size_t, void*, size_t) { return false; };
        const size_t before = sp.size();
        check(!sp.put_sources(meta, broken, id, err) && sp.size() == before, "stream: a failing source lists nothing");
        auto throwing = sources;
        throwing[0].read = [](size_t, size_t, void*, size_t) -> bool { throw std::runtime_error("source gone"); };
        const uint64_t used_before = sp.bytes();
        bool threw = false;
        try { (void) sp.put_sources(meta, throwing, id, err); } catch (const std::runtime_error&) { threw = true; }
        check(threw && sp.budget().reserved == 0 && sp.bytes() == used_before && sp.size() == before,
              "stream: a throw rolls the reservation and the file back");
        sp.close();
        fs::remove_all(sroot, ec);

        auto image = [](int32_t first) {
            SavedConversation s;
            s.live.ids = {first, first + 1, first + 2};
            s.live.gdn.assign(size_t(6) << 20, uint8_t(first));
            s.cvec = true;
            return s;
        };
        const fs::path gr2 = fs::temp_directory_path() / ("strata-spill-rguard-" + std::to_string(std::random_device{}()));
        fs::remove_all(gr2, ec);
        ConversationSpill spg;
        check(spg.open(gr2, uint64_t(16) << 20, err), "rguard: open");
        uint64_t g1 = 0, g2 = 0, g3 = 0;
        check(spg.put(image(10), id, err, &g1) && spg.put(image(20), id, err, &g2) && spg.size() == 2, "rguard: two entries");
        spg.guard(g1);
        check(spg.put(image(30), id, err, &g3) && spg.find(g1) && !spg.find(g2) && spg.find(g3), "rguard: other entry evicted");
        spg.guard(0);
        spg.close();
        fs::remove_all(gr2, ec);
    }
#endif
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
