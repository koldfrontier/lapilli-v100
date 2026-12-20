// src/models/mistral5/prompt.hpp - a Mistral 5 session's prompt path: a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). (Lapilli, V100) the MXFP8 products run on the
// V100 kernels (mx8_gemm_v70: E4M3 codes x q8_1 activations in fp32, the decode path's arithmetic), the BF16 ones on
// cuBLAS when it takes BF16 or on bf16w_gemm_v70 otherwise, and the routed experts' MXFP4 blobs on native_expert_grouped
// (the gateless relu2 layout decode runs): the card's from the tier, experts on a second card read across peer access,
// and those in the RAM tier copied into a staging two layers ahead. The path's buffers and the staging are borrowed from
// the tier's copies while prompts are read (ExpertTier::lend) and given back when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

class Session;
struct Work;

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;

    PromptPath(Mistral5Model& m, Session& s);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    bool begin(cudaStream_t st, int rows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T (MXFP8 codes x q8_1 rows, fp32 sums on the V100 kernels).
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on cuBLAS or the V100 kernel.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The routed experts of MoE layer `l`: latent rows `lat` [rows][n_latent], choices `ids` [rows][k] into `out`
    /// [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);

private:
    void issue(int l);
    bool alloc_all(std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;
    // (Lapilli, V100) per-product timings with BASALT_M5N_PROMPT_TIMING: cuda events around the products' launches,
    // elapsed at end() and logged as one line (categories: 0 mx8 quantize, 1 mx8 gemm, 2 bf16, 3 experts quantize,
    // 4 experts sort, 5 experts grouped)
    void tick(int cat, cudaStream_t st, bool start);
    void flush_timing(cudaStream_t st);

    Mistral5Model& m_;
    Session& s_;
    std::unique_ptr<Work> w_;
    bool bf16_f32_ = false;             // cuBLAS refused BF16 (Volta): the prompt's BF16 products on bf16w_gemm_v70
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int req_rows_ = 0;                  // the read's rows at the open (the pairs a chunk may have)
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    void* xf_ = nullptr;                             // fp16 rows (q * d of the q8_1 blocks) of an mx8 product's input
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows (cuBLAS)
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    void* sort_scr_ = nullptr;
    int32_t *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr;   // moe_sort's plan (one card)
    int32_t* ng_ = nullptr;                          // device: the expert groups (n_expert)
    void *xq_lat_ = nullptr, *ex_scr_ = nullptr;     // the experts' latent rows; native_expert_grouped's scratch
    // the experts: [n_moe][n_expert] blob addresses (the card's, the peer card's, or the staging); and the staging of
    // the two layers' experts copied from the RAM tier
    const void** up_ptrs_ = nullptr;
    // (Lapilli, V100 peer) the prompt's experts on a second card: the card's own pairs go through moe_plan and
    // native_expert_grouped per slice, the peer's through PeerExperts::launch_layout (the second card computes them, its
    // rows land in h_rows_ and are merged into the chunk's rows).  mtab_ is the main card's expert table (0 where the
    // peer's), sel_h_ the host flag of the peer's experts ([n_moe][n_expert]).
    bool peer_ = false;
    int peer_slice_ = 0;                             // rows a slice of the peer's share takes
    unsigned long long* mtab_ = nullptr;             // device [n_moe][n_expert]
    std::vector<uint8_t> sel_h_;
    unsigned long long* m_ptr_ = nullptr;            // device [n_expert] moe_plan's blobs
    int32_t *m_start_ = nullptr, *m_ng_ = nullptr, *m_dst_ = nullptr, *m_tok_ = nullptr;
    float* peer_rows_ = nullptr;                     // device [slice_pairs][n_latent] the peer's rows
    int32_t* kind_dev_ = nullptr;                    // device [slice_pairs]
    float* h_lat_ = nullptr;                         // pinned host [ncap][n_latent]
    int32_t* h_ids_ = nullptr;                       // pinned host [pairs]
    int32_t* h_kind_ = nullptr;                      // pinned host [pairs]
    float* h_rows_ = nullptr;                        // pinned mapped host [pairs][n_latent]
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    bool timing_ = false;
    std::vector<cudaEvent_t> tev_a_, tev_b_;
    std::vector<int> tev_cat_;
    int tevn_ = 0;
    double tsum_[8] = {};
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
};

}  // namespace basalt::models::mistral5
