// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tier_.get(); }

bool Mistral5Model::experts_off() const { return experts_ && experts_->off_card(); }

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    const int dev = split_ ? load_dev_ : device_;   // (Lapilli, V100 split) the card that runs the block
    if (dev != device_ && cudaSetDevice(dev) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    const cudaError_t ce = cudaMalloc(&p, bytes);
    if (dev != device_) cudaSetDevice(device_);
    if (ce != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer && req.gpus.mode != program::GpuMode::Split)
        return fail("a second card runs in --gpu-mode peer or split only");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // (Lapilli, V100 split) gpu-mode split: the cut first (SplitHooks); the parts load on their cards below
    split_ = req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1;
    if (split_) {
        sreq_ = &req;
        if (!split_open(req.gpus, err)) return fail(err);
        sreq_ = nullptr;
        load_dev_ = device_;
    }

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    if (!mx8("output", V, E, reads, file, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_ = small("readout", kStreams, reads, file, err)))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        load_dev_ = split_ && (int) i >= split_at_ ? second_ : device_;   // (Lapilli, V100 split) the block's card
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    load_dev_ = device_;
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the card's spare
    uint64_t vision_room = 0;
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
        vision_room = vis_.region_bytes();
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vision_room / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    const uint64_t need = session_bytes(g, want, kv_, mtp_) + vision_room;
    reserve_mib_ = reserve.mib;
    const int ex_layers = (int) pack_.experts.size() - (mtp_ ? 0 : 1);   // the MTP layer's experts load with the MTP block
    uint64_t ex0 = 0, ex1 = 0;
    if (split_) {   // (Lapilli, V100 split) every expert of a layer lives on the card that runs its block
        uint64_t slot = 0;
        for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
        for (int l = 0; l < ex_layers; ++l)
            (moe_dev_[(size_t) l] == 0 ? ex0 : ex1) += (uint64_t) g.n_expert * slot;
        split_experts_[0] = ex0;
        split_experts_[1] = ex1;
    }
    if (need + ex0 + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error, core::refuse_settings(split_
                                                            ? "--max-context " + std::to_string(want) + " and card 0's experts need " +
                                                                  std::to_string((need + ex0) >> 20) + " MiB, " +
                                                                  std::to_string(free_b >> 20) + " MiB free; lower --max-context"
                                                            : "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                                                  " MiB, " + std::to_string(free_b >> 20) +
                                                                  " MiB available; lower --max-context or use --kv int8")};
    ctx_ = want;
    if (split_) {
        if (!load_split_experts(reads, file, err)) return fail(err);
    } else if (!open_tier(req, need, free_b, reads, err)) return fail(err);
    if (split_) {
        const std::string mtp_note = mtp_ ? (", MTP drafts " + std::to_string(drafts_)) : std::string();
        basalt::log::info("basalt mistral5", "split: layers 0..%d on CUDA%d, %d..%d on CUDA%d; experts (MXFP4) %.2f GiB on CUDA%d, "
                          "%.2f GiB on CUDA%d (%d layers); dense %.2f GiB; embedding %.2f GiB in %s; context %lld, %s KV%s",
                          split_at_ - 1, device_, split_at_, (int) g.blocks.size() - 1, second_, (double) ex0 / (double) kGiB,
                          device_, (double) ex1 / (double) kGiB, second_, ex_layers, (double) weight_bytes_ / (double) kGiB,
                          (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                          kv_ == KvFmt::Fp8 ? "fp8" : "int8", mtp_note.c_str());
        return {};
    }
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Fp8 ? "fp8" : "int8", mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads,
                              std::string& err) {
    (void) free_b;
    const Geometry& g = pack_.geo;
    uint64_t slot = 0;
    for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) kMoePairs * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    // (Lapilli, V100) a second card takes a whole window's pairs; a prompt chunk's share goes in slices of
    // PeerExperts::capacity() / k rows (the tier's Meta holds 1024 entries: 102 rows of 10 experts)
    core::PeerExperts::set_capacity(std::max<int64_t>((int64_t) kRows * g.n_used, 1024));
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = res.homes = res.beside_homes = need;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!split_ && (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, err))))
        return {model::Status::Error, "mistral5: " + err};
    (void) req;
    auto s = make_session(*this, err);
    if (!s) return {model::Status::Error, "mistral5: " + err};
    sessions.push_back(std::move(s));
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    return {};
}

// ---- (Lapilli, V100 split) gpu-mode split: the layers cut between the cards, every expert of a layer on the card that
// runs it, the head, the MTP block and every session state on the main card (docs/architecture/multi-gpu.md, SplitHooks).

std::string Mistral5Model::gpu_report(int card) const {
    if (split_) return split_report((size_t) card);
    return peer() ? peer()->peer_report((size_t) card) : std::string();
}

model::SplitSpec Mistral5Model::split_spec(const model::GpuCards& c) const {
    const model::LoadRequest& req = *sreq_;
    const Geometry& g = pack_.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    const bool mtp = g.mtp_layers > 0 && req.spec >= 2;
    const KvFmt kv = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const int64_t E = g.n_embd;
    uint64_t slot = 0;
    for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    const auto mx = [&](int64_t rows, int64_t K) { return mx8_bytes(rows, K); };
    const auto bf = [&](int64_t rows, int64_t K) { return (uint64_t) rows * K * 2; };
    model::SplitSpec s;
    for (const Block& b : g.blocks) {
        uint64_t bytes = 0;
        if (b.kind == Kind::Mlp) {
            bytes = mx(g.n_ff, E) + mx(E, g.n_ff);
        } else if (b.kind == Kind::Gdp) {
            const GdpShape& gs = g.gdp;
            bytes = mx(gs.conv_cols() + gs.out_cols(), E) + mx(E, gs.out_cols()) + bf((int64_t) gs.heads * (1 + gs.n), E) +
                    2 * (uint64_t) gs.heads * kGdpV * kGdpK * 4 + (uint64_t) (gs.conv - 1) * gs.conv_cols() * 4 +
                    3 * (uint64_t) kRows * gs.conv_cols() * 4;
        } else {
            const int64_t qd = (int64_t) g.n_head * g.head_dim;
            const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
            bytes = mx(qd + 2 * g.head_dim, E) + mx(E, qd) + mx((int64_t) g.idx_heads * g.idx_dim, E) + bf(kw_rows, E) +
                    (uint64_t) want * (kv_row_bytes(kv) + kIdxRowBytes);
        }
        if (b.moe >= 0)
            bytes += bf(g.n_expert, E) + bf(g.n_latent, E) + bf(E, g.n_latent) + (uint64_t) g.n_expert * slot;
        s.layer.push_back(bytes);
    }
    uint64_t fixed0 = mx(g.n_vocab, E) + session_bytes(g, want, kv, mtp) + (1ull << 30);
    if (mtp) {
        const int64_t qd = (int64_t) g.n_head * g.head_dim;
        fixed0 += mx(E, 2 * E) + mx(qd + 2 * g.head_dim, E) + mx(E, qd) +
                  bf(((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16, E) +
                  (uint64_t) want * (kv_row_bytes(KvFmt::Bf16) + kIdxRowBytes) + bf(g.n_expert, E) + bf(g.n_latent, E) +
                  bf(E, g.n_latent) + (uint64_t) g.n_expert * slot;
    }
    // the second card holds its own Work and state set beside its layers (the head, the MTP block and the drafts stay on
    // the main card)
    s.fixed = {fixed0, (1ull << 29) + session_bytes(g, want, kv, false)};
    for (const model::GpuCards::Card& card : c.cards) s.room.push_back(card.free);
    return s;
}

bool Mistral5Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    split_at_ = cut.first[1];
    second_ = devices[1];
    if (second_ == device_) {
        err = "gpu-mode split: mistral5 does not run a part on the main card (--diag-gpu-same)";
        return false;
    }
    int can = 0;
    cudaDeviceCanAccessPeer(&can, device_, second_);
    if (!can) {
        err = "gpu-mode split: CUDA" + std::to_string(device_) + " and CUDA" + std::to_string(second_) + " have no peer access";
        return false;
    }
    cudaDeviceEnablePeerAccess(second_, 0);   // (Lapilli, V100 split) both ways before any kernel of the cut
    cudaGetLastError();
    cudaSetDevice(second_);
    cudaDeviceEnablePeerAccess(device_, 0);
    cudaGetLastError();
    cudaSetDevice(device_);
    // per expert layer, the card that runs its block; the MTP layer's experts follow the head (the main card)
    moe_dev_.assign(pack_.experts.size(), device_);
    // (lead fix) compare the BLOCK index with the cut; Block::layer is the 72-sublayer pattern index, not the block index
    for (size_t bi = 0; bi < pack_.geo.blocks.size(); ++bi) {
        const Block& b = pack_.geo.blocks[bi];
        if (b.moe >= 0) moe_dev_[(size_t) b.moe] = (int) bi < split_at_ ? device_ : second_;
    }
    if (pack_.geo.mtp_layers > 0 && !moe_dev_.empty()) moe_dev_.back() = device_;
    basalt::log::info("basalt mistral5", "layer split: blocks 0..%d on CUDA%d, %d..%d on CUDA%d (cut %d of %d)", split_at_ - 1,
                      device_, split_at_, (int) pack_.geo.blocks.size() - 1, second_, split_at_, (int) pack_.geo.blocks.size());
    return true;
}

std::string Mistral5Model::split_part(size_t card) const {
    char buf[128];
    std::snprintf(buf, sizeof buf, "experts (%.1f GiB)%s", (double) split_experts_[card] / (double) kGiB,
                  card == 0 ? ", head, MTP, states" : "");
    return buf;
}

bool Mistral5Model::load_split_experts(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const int ex_layers = (int) pack_.experts.size() - (mtp_ ? 0 : 1);   // the MTP layer's experts load with the MTP block
    s_tab_.assign((size_t) ex_layers, nullptr);
    int n0 = 0, n1 = 0;
    for (int l = 0; l < ex_layers; ++l) (moe_dev_[(size_t) l] == device_ ? n0 : n1) += 1;
    {
        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        cudaSetDevice(device_);
        basalt::core::gpu_mem_info(&f0, &t0);
        cudaSetDevice(second_);
        basalt::core::gpu_mem_info(&f1, &t1);
        cudaSetDevice(device_);
        basalt::log::info("basalt mistral5", "split: before the experts CUDA%d %.2f/%.2f GiB free, CUDA%d %.2f/%.2f GiB free; %d layers (%d + %d) "
                          "of %d experts", device_, (double) f0 / (double) kGiB, (double) t0 / (double) kGiB, second_,
                          (double) f1 / (double) kGiB, (double) t1 / (double) kGiB, ex_layers, n0, n1, g.n_expert);
    }
    for (int l = 0; l < ex_layers; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const int dev = moe_dev_[(size_t) l];
        std::vector<unsigned long long> tab((size_t) g.n_expert);
        // one allocation for the layer's 512 blobs: a 3.19 MiB cudaMalloc each rounds up to 4 MiB on V100 (~0.4 GiB a layer
        // wasted, which cost the drafting arms their fit at the cut-21 balance)
        const uint64_t slot = (el.blob_bytes + 255) / 256 * 256;
        cudaSetDevice(dev);
        uint8_t* base = nullptr;
        if (cudaMalloc((void**) &base, (size_t) g.n_expert * slot) != cudaSuccess) {
            cudaGetLastError();
            size_t f = 0, t = 0;
            basalt::core::gpu_mem_info(&f, &t);
            cudaSetDevice(device_);
            err = "gpu-mode split: out of device memory for the experts of layer " + std::to_string(l) + " on CUDA" +
                  std::to_string(dev) + " (" + std::to_string(f >> 20) + " MiB free of " + std::to_string(t >> 20) + " MiB)";
            return false;
        }
        dev_.push_back(base);
        for (int e = 0; e < g.n_expert; ++e) {
            void* p = base + (size_t) e * slot;
            tab[(size_t) e] = (unsigned long long) p;
            core::LoadItem it;
            it.file = file;
            it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
            it.bytes = el.blob_bytes;
            it.dev = p;
            it.device = dev;
            reads.add(it);
        }
        unsigned long long* dt = nullptr;
        if (cudaMalloc((void**) &dt, tab.size() * 8) != cudaSuccess ||
            cudaMemcpy(dt, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(device_);
            err = "gpu-mode split: cannot write the expert table of layer " + std::to_string(l);
            return false;
        }
        dev_.push_back(dt);
        s_tab_[(size_t) l] = dt;
    }
    cudaSetDevice(device_);
    // the second card keeps room for its kernels and the driver: refuse when its part left less than the reserve
    size_t free_b = 0, total_b = 0;
    cudaSetDevice(second_);
    basalt::core::gpu_mem_info(&free_b, &total_b);
    cudaSetDevice(device_);
    if (free_b < (uint64_t) reserve_mib_ * kMiB + (512ull << 20)) {
        err = "gpu-mode split: CUDA" + std::to_string(second_) + " has " + std::to_string(free_b >> 20) +
              " MiB left for its kernels; lower --max-context";
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
