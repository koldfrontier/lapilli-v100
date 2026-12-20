// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch
constexpr int kQ8K = 32;                   // a q8_1 block's values
constexpr size_t kQ8Block = 36;            // its bytes: {d, s, 32 int8}
constexpr int kQuantRows = 320;            // native_quantize_q8_1's most rows a call

// The q8_1 rows of an expert product (native_quantize_q8_1's layout: [row][block] of 36-byte blocks).
size_t q8_1_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / kQ8K) * kQ8Block; }

// Quantizes rows [rows][cols] fp32 (cols a multiple of 32) into q8_1 rows: the native quantizer takes at most 320 rows a
// call (native_mmvq's limit), so the rows go in groups of that many. The layout: row r's block b at (r * cols/32 + b)*36.
void quantize_q8_1_rows(const float* x, void* xq, int64_t cols, int rows, cudaStream_t st) {
    const int64_t rb = (cols / kQ8K) * (int64_t) kQ8Block;
    for (int r0 = 0; r0 < rows; r0 += kQuantRows) {
        const int n = (int) std::min<int64_t>(kQuantRows, rows - r0);
        bk::native_quantize_q8_1(x + (size_t) r0 * (size_t) cols, (uint8_t*) xq + (size_t) r0 * (size_t) rb, (int) cols, n, st);
    }
}

// Whether cuBLAS on this card runs a BF16 GEMM (sm_80 and up; Volta refuses it): one small case on the legacy stream.
bool cublas_takes_bf16(cublasHandle_t h) {
    uint16_t* a = nullptr;
    float* c = nullptr;
    bool ok = cudaMalloc((void**) &a, 64 * 64 * 2) == cudaSuccess && cudaMalloc((void**) &c, 64 * 64 * 4) == cudaSuccess;
    if (ok) {
        cudaMemsetAsync(a, 0, 64 * 64 * 2, 0);
        cublasSetStream(h, 0);
        const float one = 1.0f, zero = 0.0f;
        const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &one, a, CUDA_R_16BF, 64, a, CUDA_R_16BF,
                                              64, &zero, c, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        ok = e == CUBLAS_STATUS_SUCCESS && cudaDeviceSynchronize() == cudaSuccess;
        if (e != CUBLAS_STATUS_SUCCESS) cudaGetLastError();
        if (const char* f = std::getenv("BASALT_M5N_PROMPT_BF16_F32"); ok && f && *f && *f != '0') ok = false;
    }
    if (!ok) cudaGetLastError();
    if (a) cudaFree(a);
    if (c) cudaFree(c);
    return ok;
}

}  // namespace

PromptPath::PromptPath(Mistral5Model& m, Session& s) : m_(m), s_(s), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : tev_a_) cudaEventDestroy(e);
    for (cudaEvent_t e : tev_b_) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    bf16_f32_ = !cublas_takes_bf16(h);
    basalt::log::info("basalt mistral5", "prompt path: MXFP8 products on the V100 kernel (E4M3 x q8_1 values as fp16, fp32), "
                      "experts on native_expert_grouped, BF16 on %s", bf16_f32_ ? "bf16w_gemm_v70 (cuBLAS BF16 refused)" : "cuBLAS");
    if (const char* t = std::getenv("BASALT_M5N_PROMPT_TIMING"); t && *t && *t != '0') {
        timing_ = true;
        tev_cat_.assign((size_t) 2048, 0);
        for (int i = 0; i < 2048; ++i) {
            cudaEvent_t a = nullptr, b = nullptr;
            if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) {
                timing_ = false;
                break;
            }
            tev_a_.push_back(a);
            tev_b_.push_back(b);
        }
    }
    return true;
}

void PromptPath::tick(int cat, cudaStream_t st, bool start) {
    if (!timing_ || tevn_ >= (int) tev_a_.size()) return;
    if (start) {
        tev_cat_[(size_t) tevn_] = cat;
        cudaEventRecord(tev_a_[(size_t) tevn_], st);
    } else {
        cudaEventRecord(tev_b_[(size_t) tevn_], st);
        ++tevn_;
    }
}

void PromptPath::flush_timing(cudaStream_t st) {
    if (!timing_) return;
    cudaStreamSynchronize(st);
    for (int i = 0; i < tevn_; ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, tev_a_[(size_t) i], tev_b_[(size_t) i]) == cudaSuccess) tsum_[tev_cat_[(size_t) i]] += ms;
    }
    tevn_ = 0;
    basalt::log::info("basalt mistral5", "prompt timing (ms): mx8 quantize %.1f, mx8 gemm %.1f, bf16 %.1f, experts quantize %.1f, "
                      "experts sort %.1f, experts grouped %.1f, peer share wall %.1f", tsum_[0], tsum_[1], tsum_[2], tsum_[3], tsum_[4],
                      tsum_[5], tsum_[6]);
    for (double& v : tsum_) v = 0;
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::work_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const int64_t R = rows, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t PK = std::min<int64_t>(R, req_rows_ > 0 ? req_rows_ : R) * g.n_used;   // the pairs a chunk may have
    const int64_t SP = peer_ ? (int64_t) peer_slice_ * g.n_used : 0;                     // the pairs a slice has
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, m_.context(), nullptr, &sum);
    sum += (uint64_t) R * (uint64_t) wide * 2;   // the mx8 products' fp16 input rows
    sum += bk::moe_sort_scratch((int) P, g.n_expert);
    sum += (uint64_t) (g.n_expert + 1) * 4;
    sum += 3 * (uint64_t) P * 4;
    sum += 4;
    sum += q8_1_bytes(R, LT);
    {
        bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, F);
        bk::native_expert_gateless(L, g.clamp);
        sum += bk::native_expert_scratch_bytes(L, peer_ ? SP : PK);
    }
    sum += (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    if (peer_) {   // the peer share's tables, plans and slice buffers
        sum += (uint64_t) g.n_moe * g.n_expert * sizeof(unsigned long long);
        sum += (uint64_t) g.n_expert * sizeof(unsigned long long);
        sum += (uint64_t) (g.n_expert + 2) * 4 + 4 + 2 * (uint64_t) SP * 4;
        sum += (uint64_t) SP * (uint64_t) LT * 4 + (uint64_t) SP * 4;
    }
    sum += (uint64_t) R * g.n_embd * 2;
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

bool PromptPath::alloc_all(std::string& err) {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    const int64_t ncap = std::min<int64_t>(rows_, req_rows_ > 0 ? req_rows_ : rows_);
    const int64_t PK = ncap * g.n_used;
    const int64_t SP = peer_ ? (int64_t) peer_slice_ * g.n_used : 0;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xf_ = a((size_t) R * (size_t) wide * 2);
    sort_scr_ = a(bk::moe_sort_scratch((int) P, g.n_expert));
    bounds_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    tok_ = (int32_t*) a((size_t) P * 4), dst_ = (int32_t*) a((size_t) P * 4), exp_ = (int32_t*) a((size_t) P * 4);
    ng_ = (int32_t*) a(4);
    xq_lat_ = a(q8_1_bytes(R, LT));
    {
        bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, F);
        bk::native_expert_gateless(L, g.clamp);
        ex_scr_ = a(bk::native_expert_scratch_bytes(L, peer_ ? SP : PK));
    }
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    if (peer_) {
        mtab_ = (unsigned long long*) a((size_t) g.n_moe * g.n_expert * sizeof(unsigned long long));
        m_ptr_ = (unsigned long long*) a((size_t) g.n_expert * sizeof(unsigned long long));
        m_start_ = (int32_t*) a((size_t) (g.n_expert + 2) * 4);
        m_ng_ = (int32_t*) a(4);
        m_dst_ = (int32_t*) a((size_t) SP * 4);
        m_tok_ = (int32_t*) a((size_t) SP * 4);
        peer_rows_ = (float*) a((size_t) SP * (size_t) LT * 4);
        kind_dev_ = (int32_t*) a((size_t) SP * 4);
    }
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        cudaGetLastError();
        free_all();
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    const int32_t ng = g.n_expert;
    cudaMemcpyAsync(ng_, &ng, 4, cudaMemcpyHostToDevice, copy_);
    if (peer_) {   // the peer's host buffers: the slice's latents and choices, the entry kinds, its rows
        const bool hok = cudaHostAlloc((void**) &h_lat_, (size_t) ncap * LT * 4, cudaHostAllocDefault) == cudaSuccess &&
                         cudaHostAlloc((void**) &h_ids_, (size_t) PK * 4, cudaHostAllocDefault) == cudaSuccess &&
                         cudaHostAlloc((void**) &h_kind_, (size_t) PK * 4, cudaHostAllocDefault) == cudaSuccess &&
                         cudaHostAlloc((void**) &h_rows_, (size_t) PK * LT * 4, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
        if (!hok) {
            cudaGetLastError();
            free_all();
            err = "cannot pin the prompt's host rows for the second card";
            return false;
        }
    }
    if (cudaStreamSynchronize(copy_) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert group count";
        return false;
    }
    return true;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    if (h_lat_) { cudaFreeHost(h_lat_); h_lat_ = nullptr; }
    if (h_ids_) { cudaFreeHost(h_ids_); h_ids_ = nullptr; }
    if (h_kind_) { cudaFreeHost(h_kind_); h_kind_ = nullptr; }
    if (h_rows_) { cudaFreeHost(h_rows_); h_rows_ = nullptr; }
    mtab_ = nullptr;
    m_ptr_ = nullptr;
    m_start_ = nullptr;
    m_ng_ = nullptr;
    m_dst_ = nullptr;
    m_tok_ = nullptr;
    peer_rows_ = nullptr;
    kind_dev_ = nullptr;
    *w_ = Work{};
}

bool PromptPath::begin(cudaStream_t st, int rows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) {
        fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
        req_rows_ = std::max(rows, 1);
    }
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    peer_ = tier != nullptr && tier->peer() != nullptr;
    peer_slice_ = peer_ ? std::max(1, (int) (core::PeerExperts::capacity() / g.n_used)) : 0;
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    // an expert off the main card that has a host blob (the RAM tier or the file) is copied into the staging two layers
    // ahead; one on a second card (no host blob) is computed there (peer mode) or read across the link
    const auto staged_in = [&](int l) {
        int n = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source s = tier->locate(l, e);
            if (!s.dev && tier->host_blob(l, e)) ++n;
        }
        return n;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) most = std::max(most, staged_in(l));
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    for (int round = 0;; ++round) {
        const uint64_t need = own + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes slots from every layer, so the staging grows by about two slots for each one a layer gives up
        const uint64_t short_b = need - avail, ask = need + short_b / 4 + 2 * short_b / (uint64_t) NL;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(ask);
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            tier->reclaim(err, true);
            tier->grow();
            m_.experts()->prompt_begin(st, err);
            err = "no room on the card for the prompt path (" + std::to_string(short_b >> 20) + " MiB short)";
            return false;
        }
        tier->settle();
        most = most_off();
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (!alloc_all(err)) return false;
    stage_n_ = most;
    if (most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        if (cudaMalloc((void**) &staging_, bytes) != cudaSuccess || cudaMemset(staging_, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            staging_ = nullptr;
            free_all();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE);
    std::vector<unsigned long long> mtab_h(peer_ ? (size_t) NL * NE : 0, 0ull);
    sel_h_.assign(peer_ ? (size_t) NL * NE : 0, 0);
    int on_peer = 0;
    for (int l = 0; l < NL; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                const uint8_t* host = tier->host_blob(l, e);
                if (host) {
                    dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                    ram_[(size_t) l].push_back({k++, host, m_.pack().experts[(size_t) l].blob_bytes});
                } else if (src.peer) {
                    dev = src.peer;
                    ++on_peer;
                    if (peer_) sel_h_[(size_t) l * NE + e] = 1;
                } else {
                    err = "mistral5 prompt: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    free_all();
                    return false;
                }
            }
            up[(size_t) l * NE + e] = dev;
            if (peer_) mtab_h[(size_t) l * NE + e] = (unsigned long long) (src.dev ? src.dev : (tier->host_blob(l, e) ? dev : nullptr));
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (peer_) cudaMemcpyAsync((void*) mtab_, mtab_h.data(), mtab_h.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    basalt::log::info("basalt mistral5", "prompt path: buffers for %d rows, %llu MiB, %d experts a layer staged from the "
                      "host, %d on the peer card (peer share: %s), %llu MiB of staging", rows_,
                      (unsigned long long) (work_bytes(rows_) >> 20), most, on_peer,
                      peer_ ? ("computed there, slices of " + std::to_string(peer_slice_) + " rows").c_str() : "read across the link",
                      (unsigned long long) (2 * (uint64_t) most * slot >> 20));
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    flush_timing(st);
    free_all();
    core::ExpertTier* tier = m_.tier();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    return m_.experts()->prompt_begin(st, err) && cudaStreamSynchronize(st) == cudaSuccess;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    tick(0, st, true);
    mx8_quant_f16_v70(x, xf_, (int) m.K, rows, st);   // the decode path's q8_1 bits, each value q * d as fp16
    tick(0, st, false);
    tick(1, st, true);
    mx8_gemm_v70(m.w, xf_, y, (int) m.K, (int) m.rows, rows, st);   // (Lapilli, V100) E4M3 x fp16 q8_1 values, fp32 sums
    tick(1, st, false);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    tick(2, st, true);
    if (bf16_f32_) {   // (Lapilli, V100) no cuBLAS BF16 on Volta: the fp32 kernel over the BF16 weights
        bf16w_gemm_v70(w, x, y, (int) K, (int) n_out, rows, (int) ld_y, st);
        tick(2, st, false);
        return;
    }
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
    tick(2, st, false);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, F);
    bk::native_expert_gateless(L, g.clamp);
    tick(3, st, true);
    quantize_q8_1_rows(lat, xq_lat_, LT, rows, st);
    tick(3, st, false);
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    if (!peer_) {
        // one card: every expert in the table, the chunk's pairs grouped by expert
        tick(4, st, true);
        bk::moe_sort(ids, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
        tick(4, st, false);
        tick(5, st, true);
        bk::native_expert_grouped(L, (const unsigned long long*) (up_ptrs_ + (size_t) l * NE), bounds_, ng_, dst_, tok_, NE, P, xq_lat_,
                                  ex_scr_, out, st);
        tick(5, st, false);
    } else {
        // (Lapilli, V100 peer) the main card's experts on moe_plan + native_expert_grouped per slice, the peer card's
        // through PeerExperts::launch_layout: it computes them from the same latent rows, and its rows land in h_rows_
        cudaMemcpyAsync(h_ids_, ids, (size_t) P * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_lat_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the peer share's rows did not come back");
        {
            const uint8_t* sel = sel_h_.data() + (size_t) l * NE;
            for (int64_t i = 0; i < P; ++i) {
                const int32_t e = h_ids_[i];
                h_kind_[i] = (e >= 0 && e < NE && sel[e]) ? 2 : 0;
            }
        }
        const int sr = peer_slice_;
        const size_t xrb = (size_t) (LT / 32) * kQ8Block;
        for (int r0 = 0; r0 < rows; r0 += sr) {   // the main card's pairs
            const int n = std::min(sr, rows - r0);
            const int Pn = n * k;
            bk::moe_plan(ids + (size_t) r0 * k, n, k, NE, mtab_ + (size_t) l * NE, m_ptr_, m_start_, m_ng_, m_dst_, m_tok_, st);
            tick(5, st, true);
            bk::native_expert_grouped(L, m_ptr_, m_start_, m_ng_, m_dst_, m_tok_, std::min<int64_t>(Pn, NE), Pn,
                                      (const uint8_t*) xq_lat_ + (size_t) r0 * xrb, ex_scr_, out + (size_t) r0 * k * LT, st);
            tick(5, st, false);
        }
        if (staging_) {
            cudaEventRecord(done_[l & 1], st);
            if (l + 2 < g.n_moe) issue(l + 2);
        }
        core::PeerExperts* peer = m_.tier()->peer_for(l);
        if (!peer) throw std::runtime_error("mistral5 prompt: no second card holds this layer's experts");
        const auto t0 = std::chrono::steady_clock::now();
        for (int r0 = 0; r0 < rows; r0 += sr) {   // the second card's pairs
            const int n = std::min(sr, rows - r0);
            const int Pn = n * k;
            std::string perr;
            if (!peer->launch_layout(l, L, h_lat_ + (size_t) r0 * LT, h_ids_ + (size_t) r0 * k, n, k, h_kind_ + (size_t) r0 * k, perr,
                                     h_rows_ + (size_t) r0 * k * LT) ||
                !peer->finish(h_rows_ + (size_t) r0 * k * LT, perr))
                throw std::runtime_error("mistral5 prompt: the peer's share: " + perr);
            cudaMemcpyAsync(peer_rows_, h_rows_ + (size_t) r0 * k * LT, (size_t) Pn * LT * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(kind_dev_, h_kind_ + (size_t) r0 * k, (size_t) Pn * 4, cudaMemcpyHostToDevice, st);
            peer_merge_rows_v70(out + (size_t) r0 * k * LT, peer_rows_, kind_dev_, Pn, LT, st);
        }
        tsum_[6] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (staging_ && !peer_) {   // the buffer is free for the layer after the next
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
