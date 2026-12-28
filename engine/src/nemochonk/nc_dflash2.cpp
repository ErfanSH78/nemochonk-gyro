// See nc_dflash2.hpp.
#include "nc_dflash2.hpp"

#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk {

using strata::core::Dflash2Batch;
using strata::core::Dflash2Drafter;

bool nc_dflash2_info(const std::string& pack, NcDflash2Info& out, std::string& err) {
    std::FILE* f = std::fopen(pack.c_str(), "rb");
    if (!f) { err = "dflash2: cannot open " + pack; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t h[3];
    if (std::fread(h, 4, 3, f) != 3 || std::memcmp(h, "DF2P", 4) != 0 || h[1] != 1 || h[2] > (1u << 24)) { err = "dflash2: " + pack + " is not a drafter pack"; return false; }
    std::string idx(h[2], ' ');
    if (std::fread(idx.data(), 1, h[2], f) != h[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    out = {};
    long long mask_off = -1, end = 0;
    for (size_t i = 0; i < idx.size();) {
        const size_t j = idx.find('\n', i);
        if (j == std::string::npos) break;
        const std::string ln = idx.substr(i, j - i);
        i = j + 1;
        char a[256], b[64];
        long long r, c, o, n;
        if (std::sscanf(ln.c_str(), "cfg hidden %d", &out.hidden) == 1) continue;
        if (std::sscanf(ln.c_str(), "cfg taps %255s", a) == 1) {
            for (const char* q = a; *q;) { out.taps.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
        } else if (std::sscanf(ln.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &r, &c, &o, &n) == 6) {
            end = std::max(end, o + n);
            if (std::string(a) == "mask_embedding.weight" && std::string(b) == "f32" && n == (long long) out.hidden * 4) mask_off = 12 + (long long) h[2] + o;
        }
    }
    if (out.hidden <= 0 || out.taps.size() < 2 || mask_off < 0) { err = "dflash2: " + pack + " was not made by tools/nemochonk_dflash2_pack.py"; return false; }
    out.file_bytes = (uint64_t) end;
    out.mask_row.resize((size_t) out.hidden);
#if defined(_WIN32)
    const int sk = _fseeki64(f, mask_off, SEEK_SET);
#else
    const int sk = fseeko(f, (off_t) mask_off, SEEK_SET);
#endif
    if (sk != 0 || std::fread(out.mask_row.data(), 4, out.mask_row.size(), f) != out.mask_row.size()) { err = "dflash2: the pack is cut short"; return false; }
    return true;
}

struct NcDflash2::Impl {
    int device = -1;
    int max_drafts = kPipeDrafts;
    size_t hidden = 0;
    std::vector<std::unique_ptr<Dflash2Drafter>> slots;  // slots[0] is the parent; slots[1..] share its weights
    std::unique_ptr<Dflash2Batch> batch;
    std::function<void(int, float*)> embed;
    std::vector<int> taps;       // blocks only
    float* anchor = nullptr;              // pinned host [n_slots][H]
    float* batch_host_anchors = nullptr;  // pinned host [n_slots][H]
    float* stage = nullptr;          // block embeddings of the chats that draft alone: [n_slots][kRows][H]
    int stage_slot = 0;              // whose rows the embedding callback copies (the callback runs while a graph is captured)
    float* stage_batch = nullptr;    // batched block embeddings: [n_slots][block_rows][H]
    float* stage_anchors = nullptr;  // batched anchor embeddings: [n_slots][H]
    int batch_n = 0;
    int batch_block_rows = 1 + kPipeDrafts;
    int batch_call = 0;
    std::vector<uint8_t> pending;    // [n_slots] 1 while draft_launch() is in flight (protects the slot's anchor/stage/landing)
    uint8_t* head = nullptr;
    uint64_t extra = 0;
    struct Card {                // back to the caller's card on return
        int prev = 0;
        explicit Card(int dev) { cudaGetDevice(&prev); cudaSetDevice(dev); }
        ~Card() { cudaSetDevice(prev); }
    };
    Dflash2Drafter* slot_ptr(int s) const {
        if (slots.empty()) return nullptr;
        const int idx = (s >= 0 && s < (int)slots.size()) ? s : 0;
        return slots[(size_t)idx].get();
    }
    int slot_index(int s) const { return (s >= 0 && s < (int)slots.size()) ? s : 0; }
    void drain_pending(int s) {
        if (device < 0 || s < 0 || s >= (int)pending.size() || !pending[(size_t)s]) return;
        Card on(device);
        pending[(size_t)s] = 0;
        if (Dflash2Drafter* d = slot_ptr(s)) {
            std::string ignored;
            int32_t t[Dflash2Drafter::kDrafts];
            float p[Dflash2Drafter::kDrafts];
            if (!d->draft_finish(t, p, ignored)) cudaStreamSynchronize(d->stream());
        }
    }
    void drain_pending() { for (int s = 0; s < (int)pending.size(); ++s) drain_pending(s); }
    ~Impl() {
        drain_pending();
        if (device >= 0) {
            Card on(device);
            batch.reset();
            for (size_t i = slots.size(); i > 0; --i) slots[i - 1].reset();
            slots.clear();
            if (stage) cudaFree(stage);
            if (stage_batch) cudaFree(stage_batch);
            if (stage_anchors) cudaFree(stage_anchors);
            if (head) cudaFree(head);
        }
        if (anchor) { cudaFreeHost(anchor); anchor = nullptr; }
        if (batch_host_anchors) { cudaFreeHost(batch_host_anchors); batch_host_anchors = nullptr; }
    }
};

NcDflash2::NcDflash2() : p_(new Impl) {}
NcDflash2::~NcDflash2() = default;

bool NcDflash2::load(const std::string& pack, int device, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
                     std::function<void(int, float*)> embed, std::string& err, int n_slots, int max_drafts) {
    Impl& I = *p_;
    I.drain_pending();
    NcDflash2Info info;
    if (!nc_dflash2_info(pack, info, err)) return false;
#ifdef _WIN32
    _putenv_s("STRATA_DF2_RING_LOG", "0");
    _putenv_s("STRATA_DF2_ATTN_MODE", "causal");
#else
    ::setenv("STRATA_DF2_RING_LOG", "0", 1);        // a chat that comes back starts the drafter over: it needs only the last few rows
    ::setenv("STRATA_DF2_ATTN_MODE", "causal", 1);  // this drafter was trained with causal attention inside its block
#endif
    I.device = device;
    I.max_drafts = (max_drafts >= 1 && max_drafts <= kPipeDrafts) ? max_drafts : kPipeDrafts;
    I.batch_block_rows = 1 + I.max_drafts;
    Impl::Card on(device);
    I.embed = std::move(embed);
    const int ns = std::max(1, n_slots);
    I.slots.clear();
    I.slots.reserve((size_t)ns);
    I.pending.assign((size_t)ns, 0);
    I.stage_slot = 0;
    I.slots.emplace_back(new Dflash2Drafter);
    Dflash2Drafter* parent = I.slots[0].get();
    if (!parent->load(pack, device, err)) return false;
    const size_t H = (size_t) info.hidden, head_bytes = vocab.size() * row_bytes, stage_bytes = (size_t) ns * kRows * H * 4;
    I.hidden = H;
    std::vector<float> rows((size_t) ns * kRows * H);
    for (int r = 0; r < ns * kRows; ++r) std::memcpy(rows.data() + (size_t) r * H, info.mask_row.data(), H * 4);
    if (cudaMalloc((void**) &I.head, head_bytes) != cudaSuccess || cudaMalloc((void**) &I.stage, stage_bytes) != cudaSuccess ||
        cudaMemcpy(I.head, head_rows, head_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(I.stage, rows.data(), stage_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2: the draft head does not fit on the card";
        return false;
    }
    I.extra = head_bytes + stage_bytes;
    const bool want_batch = ns > 1 && max_drafts != 0;
    if (want_batch) {
        const size_t sb_bytes = (size_t) ns * (size_t) I.batch_block_rows * H * 4;
        const size_t sa_bytes = (size_t) ns * H * 4;
        std::vector<float> brows((size_t) ns * (size_t) I.batch_block_rows * H);
        for (int s = 0; s < ns * I.batch_block_rows; ++s) {
            std::memcpy(brows.data() + (size_t) s * H, info.mask_row.data(), H * 4);
        }
        if (cudaMalloc((void**) &I.stage_batch, sb_bytes) != cudaSuccess ||
            cudaMalloc((void**) &I.stage_anchors, sa_bytes) != cudaSuccess ||
            cudaMemcpy(I.stage_batch, brows.data(), sb_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: batched staging buffers do not fit on the card";
            return false;
        }
        I.extra += sb_bytes + sa_bytes;
        if (I.batch_host_anchors) { cudaFreeHost(I.batch_host_anchors); I.batch_host_anchors = nullptr; }
        if (cudaMallocHost((void**) &I.batch_host_anchors, sa_bytes) != cudaSuccess) {
            err = "dflash2: pinned batched anchor buffer alloc failed";
            return false;
        }
        std::memset(I.batch_host_anchors, 0, sa_bytes);
    }
    if (I.anchor) { cudaFreeHost(I.anchor); I.anchor = nullptr; }
    if (cudaMallocHost((void**) &I.anchor, (size_t) ns * H * 4) != cudaSuccess) {
        err = "dflash2: pinned anchor buffer alloc failed";
        return false;
    }
    std::memset(I.anchor, 0, (size_t) ns * H * 4);
    I.taps.assign(info.taps.begin(), info.taps.end() - 1);
    Impl* ip = &I;
    auto embed_cb = [ip, H](const int32_t*, int n, float* out, cudaStream_t cs) {
        if (ip->batch_n <= 0) {
            cudaMemcpyAsync(out, ip->stage + (size_t) ip->stage_slot * kRows * H, (size_t) n * H * 4, cudaMemcpyDeviceToDevice, cs);
            return;
        }
        if (n == ip->batch_n) {
            cudaMemcpyAsync(out, ip->stage_anchors, (size_t) n * H * 4, cudaMemcpyDeviceToDevice, cs);
        } else if (n == ip->batch_n * ip->batch_block_rows) {
            cudaMemcpyAsync(out, ip->stage_batch, (size_t) n * H * 4, cudaMemcpyDeviceToDevice, cs);
        } else if (n <= ip->batch_block_rows && ip->batch_call < ip->batch_n) {
            const float* src = ip->stage_batch + (size_t) ip->batch_call * (size_t) ip->batch_block_rows * H;
            ip->batch_call++;
            cudaMemcpyAsync(out, src, (size_t) n * H * 4, cudaMemcpyDeviceToDevice, cs);
        } else {
            cudaMemcpyAsync(out, ip->stage_batch, (size_t) n * H * 4, cudaMemcpyDeviceToDevice, cs);
        }
    };
    if (!parent->bind_raw(embed_cb, I.head, head_type, (int64_t) vocab.size(), vocab, err)) return false;
    parent->set_max_drafts(kDrafts);
    if (!parent->prepare(parent->landing(), err)) return false;

    for (int s = 1; s < ns; ++s) {
        std::unique_ptr<Dflash2Drafter> cl(new Dflash2Drafter);
        if (!cl->clone_alloc(*parent, err) || !cl->clone_bind(*parent, err)) return false;
        cl->set_max_drafts(kDrafts);
        I.stage_slot = s;
        if (!cl->prepare(cl->landing(), err)) return false;
        I.slots.push_back(std::move(cl));
    }
    if (want_batch) {
        std::vector<Dflash2Drafter*> raw_slots;
        raw_slots.reserve((size_t) ns);
        for (auto& sp : I.slots) raw_slots.push_back(sp.get());
        I.batch.reset(new Dflash2Batch);
        if (!I.batch->init(*parent, raw_slots, I.max_drafts, err)) return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

int NcDflash2::num_slots() const { return (int) p_->slots.size(); }
const std::vector<int>& NcDflash2::tap_blocks() const { return p_->taps; }
int NcDflash2::n_taps() const { return (int) p_->taps.size() + 1; }
uint64_t NcDflash2::vram_bytes() const {
    uint64_t total = p_->extra;
    for (const auto& sp : p_->slots) {
        if (sp) total += sp->vram_bytes();
    }
    if (p_->batch) total += p_->batch->vram_bytes();
    return total;
}
float* NcDflash2::landing(int slot) const {
    Dflash2Drafter* d = p_->slot_ptr(slot);
    return d ? d->landing() : nullptr;
}
void* NcDflash2::stream(int slot) const {
    Dflash2Drafter* d = p_->slot_ptr(slot);
    return d ? static_cast<void*>(d->stream()) : nullptr;
}
void NcDflash2::reset(int slot) {
    p_->drain_pending(p_->slot_index(slot));
    Impl::Card on(p_->device);
    if (Dflash2Drafter* d = p_->slot_ptr(slot)) d->reset();
}

bool NcDflash2::context(int n, int64_t pos0, std::string& err, int slot) {
    p_->drain_pending(p_->slot_index(slot));
    Impl::Card on(p_->device);
    Dflash2Drafter* d = p_->slot_ptr(slot);
    if (!d) { err = "dflash2: no slot drafter"; return false; }
    p_->stage_slot = p_->slot_index(slot);
    return d->context(d->landing(), n, pos0, err);
}

bool NcDflash2::draft_launch(int n, int64_t pos0, int anchor, std::string& err, int slot) {
    Impl& I = *p_;
    Dflash2Drafter* d = I.slot_ptr(slot);
    if (!d) { err = "dflash2: no slot drafter"; return false; }
    const int si = I.slot_index(slot);
    if (I.pending[(size_t) si]) {
        err = "dflash2: draft_launch called while this chat's launch is pending";
        return false;
    }
    Impl::Card on(I.device);
    I.stage_slot = si;
    float* host = I.anchor + (size_t) si * I.hidden;
    I.embed(anchor, host);
    if (cudaMemcpyAsync(I.stage + (size_t) si * kRows * I.hidden, host, I.hidden * 4, cudaMemcpyHostToDevice, d->stream()) != cudaSuccess) {
        err = "dflash2: the last token's embedding";
        return false;
    }
    if (!d->draft_launch(d->landing(), n, pos0, anchor, err)) {
        cudaStreamSynchronize(d->stream());
        return false;
    }
    I.pending[(size_t) si] = 1;
    return true;
}

bool NcDflash2::draft_finish(int32_t* drafts, float* probs, std::string& err, int slot) {
    Impl& I = *p_;
    Impl::Card on(I.device);
    Dflash2Drafter* d = I.slot_ptr(slot);
    if (!d) { err = "dflash2: no slot drafter"; return false; }
    I.pending[(size_t) I.slot_index(slot)] = 0;
    int32_t t[Dflash2Drafter::kDrafts];
    float p[Dflash2Drafter::kDrafts];
    if (!d->draft_finish(t, p, err)) {
        cudaStreamSynchronize(d->stream());
        return false;
    }
    if (drafts) std::memcpy(drafts, t, sizeof(int32_t) * kDrafts);
    if (probs) std::memcpy(probs, p, sizeof(float) * kDrafts);
    return true;
}

bool NcDflash2::draft(int n, int64_t pos0, int anchor, int32_t* drafts, float* probs, std::string& err, int slot) {
    if (!draft_launch(n, pos0, anchor, err, slot)) return false;
    return draft_finish(drafts, probs, err, slot);
}

bool NcDflash2::draft_batch(const int* which, int n, const float* const* taps, const int* n_new,
                            const int64_t* pos0, const int32_t* anchor, int32_t* drafts, float* probs, std::string& err) {
    Impl& I = *p_;
    I.drain_pending();
    if (n <= 0) return true;
    if (!I.batch || n > (int) I.slots.size()) {
        err = "dflash2: batched drafter not initialized for n=" + std::to_string(n);
        return false;
    }
    Impl::Card on(I.device);
    const size_t H = I.hidden;
    cudaStream_t st = I.slots[0]->stream();
    for (int i = 0; i < n; ++i) {
        I.embed(anchor[i], I.batch_host_anchors + (size_t) i * H);
    }
    const size_t row_bytes = H * 4;
    if (cudaMemcpyAsync(I.stage_anchors, I.batch_host_anchors, (size_t) n * row_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpy2DAsync(I.stage_batch, (size_t) I.batch_block_rows * row_bytes,
                          I.stage_anchors, row_bytes, row_bytes, (size_t) n, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        err = "dflash2: batched anchor embedding upload failed";
        return false;
    }
    I.batch_n = n;
    I.batch_call = 0;
    std::vector<int32_t> tmp_d((size_t) n * (size_t) I.max_drafts, 0);
    std::vector<float> tmp_p((size_t) n * (size_t) I.max_drafts, 0.f);
    const bool ok = I.batch->draft(which, n, taps, n_new, pos0, anchor, tmp_d.data(), tmp_p.data(), err, st);  // on the anchors' stream, so it reads them after the upload
    I.batch_n = 0;
    if (!ok) return false;
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < kPipeDrafts; ++k) {
            drafts[(size_t) i * kPipeDrafts + k] = (k < I.max_drafts) ? tmp_d[(size_t) i * (size_t) I.max_drafts + k] : 0;
            probs[(size_t) i * kPipeDrafts + k]  = (k < I.max_drafts) ? tmp_p[(size_t) i * (size_t) I.max_drafts + k] : 0.f;
        }
    }
    return true;
}

}  // namespace strata::nemochonk
