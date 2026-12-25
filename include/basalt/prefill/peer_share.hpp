// include/basalt/prefill/peer_share.hpp - multi-GPU: a second card's share of a prompt chunk's routed experts.
//
// Once a layer the main card writes the layer's activations in the products' format into mapped host memory (one small
// kernel; the rest of its part is copies). The second card stages each group of experts (copies of their blobs from its
// own slots or from pinned host memory over its own link, or the caller's own staging), runs each launch's products and
// sends the result rows back, which the main card lays into one contiguous block of the caller's rows. Every call is
// asynchronous: the main card's own experts run while the second card works, and only `join` makes a main stream wait.
// Model-agnostic: the formats, the blobs, the staging and the step between the two products come from the caller.
#pragma once

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill {

class PeerShare {
public:
    static constexpr int kMaxBufs = 3;       ///< the most buffer sets

    struct Dims {
        int64_t n_embd = 0, n_ff = 0;   ///< a routed expert's [2 n_ff, n_embd] gate/up and [n_embd, n_ff] down
        size_t group_bytes = 0;        ///< a staged group's buffer
        size_t act_bytes = 0;          ///< a layer's activations in q8_1, for max_tokens tokens
        int max_tokens = 0;            ///< tokens of the longest chunk
        int64_t max_rows = 0;          ///< rows a layer may send: the chunk's tokens times the routed experts per token
        int n_expert = 0;              ///< experts per layer
        int launch_experts = 6;        ///< experts staged together, the most one launch covers
        int64_t launch_rows = 1024;    ///< rows of one launch; a group with more takes several
        int stage_bufs = kMaxBufs;     ///< groups staged at once (1 to 3)
        int bufs = kMaxBufs;           ///< launches in flight (2 or 3)
        /// The second card sends, per layer, one row per token - the sum of its rows of that token, each
        /// times its Expert::w, in a fixed order - into `dst` (n_tokens rows) instead of its rows
        bool combine = false;
        /// With `combine`, the sums cross as FP16 rows with a power of two per row (half the bytes)
        bool sums16 = false;
        /// (Lapilli) With `combine`, the sums cross in 10 bits a value (kernels::rows_to_b10: 0.66 of the FP16 rows' bytes,
        /// half a step of error where the products' own activations have 4), before `sums16`
        bool sums10 = false;
        /// With `combine`, a launch's rows summed in one kernel (CSR by token) instead of one per expert
        bool acc_fused = false;
        /// (Lapilli) With `sums16` or `sums10`, and `acc_fused`, a run may have up to `pieces` times max_tokens tokens: it goes in
        /// pieces of at most max_tokens (the first and the last shorter), one after the other through the same buffers, a
        /// piece's activations crossing while the one before is computed and its sums leaving while the next one is. Each
        /// expert's `tok` must rise. 1: none
        int pieces = 1;
        /// (Lapilli, V100) every layer runs with Layer::v70: no staging and no buffers of the MMQ products
        bool v70 = false;
    };
    /// Device bytes on the second card, and pinned host bytes, `open` takes.
    static uint64_t peer_bytes(const Dims& d);
    static uint64_t host_bytes(const Dims& d);

    PeerShare();
    ~PeerShare();
    PeerShare(const PeerShare&) = delete;
    PeerShare& operator=(const PeerShare&) = delete;

    bool open(int main_device, int peer_device, const Dims& d, std::string& err);

    /// One launch as the caller's steps see it (second card).
    struct Launch {
        const uint8_t* stage = nullptr;           ///< the group's staged buffer
        int q0 = 0, n = 0;                        ///< the launch's first expert in the group, and how many
        const int32_t* tok = nullptr;             ///< device: the token of each of the launch's rows
        const int32_t* bounds = nullptr;          ///< device: n + 1 row bounds, relative to the launch's first row
        const int32_t* bounds_host = nullptr;     ///< (Lapilli) the same bounds on the host, for Dims::combine's sums
        int64_t rows = 0, max_rows = 0;           ///< its rows, and the most one expert has
        const void* act = nullptr;                ///< the layer's activations (mapped host memory)
        const std::pair<const uint8_t*, bool>* blobs = nullptr;   ///< (Lapilli) its experts' blobs, for Layer::v70
        int n_tokens = 0;
        float* out = nullptr;                     ///< rows x n_embd results
    };
    /// One layer's formats and steps. The MMQ products read expert q of a launch's group at stage + q gu_stride (gate/up)
    /// and stage + down_off + q d_stride (down).  A layer whose up rows have their own type (`up_type` >= 0, not
    /// gu_type) runs a gate product and an up product, the up rows at `up_at` in each gate/up slot.
    struct Layer {
        int gu_type = -1, d_type = -1;
        int up_type = -1;
        size_t up_at = 0;
        size_t blob_bytes = 0, stride = 0;        ///< staging by copies: blob i of a group at stage + i stride
        size_t gu_stride = 0, down_off = 0, d_stride = 0;
        /// Second card: a group's blobs into its staged buffer; empty: copies of blob_bytes each.
        std::function<void(const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* stage, void* stream)> stage;
        /// The step between the MMQ products: gu [rows][2 n_ff] -> h [rows][n_ff].
        std::function<void(const float* gu, float* h, const Launch& l, void* stream)> act;
        /// (Lapilli, V100) two V100s, and experts whose formats have Volta's own kernels (moe_v70.hpp): the second card reads
        /// their matrices where they lie (gate at the blob, up and down at these offsets) and computes what the main card
        /// would, from the same q8_1 rows (v70::kActType). `stage` and `act` are not called.
        bool v70 = false;
        size_t v70_up = 0, v70_down = 0;
        size_t v70_factors = 0;   ///< where the blob holds its {gate, up, down} fp32 factors (0: it has none)
    };
    /// An expert (or a piece of one) the second card computes: its blob on the second card, or in pinned portable host
    /// memory; its row i reads row tok[i] of x (it may have none). `group`: it starts a new group, and so a new launch.
    struct Expert {
        const uint8_t* blob = nullptr;
        bool on_peer = false;
        const int32_t* tok = nullptr;
        const float* w = nullptr;   ///< with Dims::combine, each row's weight (as tok)
        int n = 0;
        bool group = false;
    };
    /// Starts staging the first groups of the next `run`, whose experts (in that order) are known before its routing:
    /// their copies go on while the main card reads the layer's attention. `run` then takes the same experts, in order.
    void prepare(const Layer& L, const std::vector<Expert>& experts);
    /// Starts one layer: x [n_tokens][n_embd] (main card) is ready on `main_stream` (null: it is ready, and `dst` free); the
    /// experts' rows, in order, land in the consecutive rows of `dst` (main card, n_embd floats a row). False only on a bad
    /// argument.
    bool run(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst, void* main_stream,
             std::string& err);
    /// `stream` (main card) waits for the rows of the last `run`. The host waits only until the second card's calls are
    /// issued (a thread of its own issues them). False when one of them failed.
    bool join(void* stream, std::string& err);
    /// The share was opened with Dims::combine
    bool combines() const;
    /// The most tokens a `run` takes: Dims::max_tokens, or that times Dims::pieces
    int longest_run() const;
    /// `stream` (main card) waits until the last `run`'s activations have left for the host (its copies
    /// first in the copy engine)
    void wait_activations(void* stream) const;
    /// The next `run`'s activations x [n_tokens][n_embd] (main card, ready on `main_stream`), sent now, before
    /// the routing: quantized for `gu_type` into the mapped host buffer and copied to the second card as soon as they are.
    /// `run` then takes them as they are (the same bytes) when its x, n_tokens and type match. False: not sent.
    /// (Lapilli) Of a long run (Dims::pieces), the first two pieces leave now.
    bool send_activations(int gu_type, const float* x, int n_tokens, void* main_stream);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
    bool run_pieces(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst,
                    void* main_stream, std::string& err);
};

/// Multiply-adds an SM retires per cycle in the MMQ expert products (measured on the architecture Basalt targets): with
/// a card's SM count and clock it prices that card's rows.
constexpr double kMmqMacsPerSmCycle = 128;

/// The split of one layer's experts between the cards that the bus and the products price lowest, counted from the
/// layer's routing: each card's time is the longer of its link's bytes and its products' rows, at the given rates. The
/// main card's link reads ahead across layers, so `lead` seconds of its bytes (the layer's work before its routing) are
/// already in when the routing is known; the second card's start then.
struct ShareRates {
    double link0 = 0, link1 = 0;   ///< host-to-device bytes per second of the main card's and the second card's links
    double rows0 = 0, rows1 = 0;   ///< (token, slot) rows per second each card's products run for this layer's formats
    double sm_hz0 = 0;             ///< the main card's SMs x clock, which prices its work before the routing
};
/// One layer's rates from two cards' links and clocks and the geometry: `link0`/`link1` and the main card's
/// `sm_hz0` pass through; each card's products run `sm_hz * kMmqMacsPerSmCycle / (3.0 * n_embd * n_ff)` rows (a row of a
/// layer's products is three matrices of `n_embd x n_ff` multiply-adds).
inline ShareRates share_rates(double link0, double sm_hz0, double link1, double sm_hz1, int64_t n_embd, int64_t n_ff) {
    ShareRates r;
    r.link0 = link0;
    r.link1 = link1;
    r.sm_hz0 = sm_hz0;
    const double macs = 3.0 * (double) n_embd * (double) n_ff;
    r.rows0 = sm_hz0 * kMmqMacsPerSmCycle / macs;
    r.rows1 = sm_hz1 * kMmqMacsPerSmCycle / macs;
    return r;
}
/// `ram_rows[i]`: the rows of the i-th expert from pinned host memory that the second card may take, in the order it
/// takes them; `main_rows`, `main_bytes`: the rows and bus bytes the main card has anyway; `peer_rows`: the rows of the
/// second card's own experts. `blob`: an expert's bytes; `in_row`, `out_row`: the bytes of one row crossing to the second
/// card and back (the second card's link carries both, the main card's the way back); `lead`: the main card's head start.
/// `peer_blob`: the bytes of one expert the second card pays itself; negative means `blob`.
struct SharePlan {
    int take = 0;               ///< the winning `k` (rows taken from the front of `ram_rows`)
    double best_seconds = 0;    ///< the minimum of the layer's time over all `k`
    double none_seconds = 0;    ///< the `k = N` corner's time (the only no-arena future)
};
inline SharePlan peer_plan(const ShareRates& r, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes,
                           int64_t peer_rows, double blob, double in_row, double out_row, double lead = 0,
                           double peer_blob = -1.0, int combined_tokens = 0) {
    // Non-positive rates: nothing is taken and no `t` is computed, so every field is 0 - including `none_seconds`,
    // which would be the `k = N` corner's time had the loop run.
    if (r.link0 <= 0 || r.link1 <= 0 || r.rows0 <= 0 || r.rows1 <= 0) return {0, 0, 0};
    int64_t all = 0;
    for (int64_t n : ram_rows) all += n;
    const size_t N = ram_rows.size();
    int best = 0;
    double best_t = 0;
    double none_t = 0;
    int64_t taken = 0;
    for (size_t k = 0; k <= N; ++k) {
        if (k > 0) taken += ram_rows[k - 1];
        const int64_t p_rows = peer_rows + taken, m_rows = main_rows + (all - taken);
        // Combined Hy4 sends the whole chunk's quantized activations and one sum per token
        // when the peer has work. Only the products scale with assignments. As in the
        // original model, omit small routing tables and price the main link on return.
        const double wire_rows = combined_tokens > 0 ? (p_rows > 0 ? combined_tokens : 0) : (double) p_rows;
        const double m_bytes = main_bytes + (double) (N - k) * blob + wire_rows * out_row;
        const double p_bytes = (double) k * (peer_blob < 0.0 ? blob : peer_blob) + wire_rows * (in_row + out_row);
        const double t = std::max(std::max(m_bytes / r.link0 - lead, (double) m_rows / r.rows0),
                                  std::max(p_bytes / r.link1, (double) p_rows / r.rows1));
        if (k == 0 || t < best_t) {
            best_t = t;
            best = (int) k;
        }
        if (k == N) none_t = t;
    }
    return {best, best_t, none_t};
}

/// The winning `k` of `peer_plan` - the second card's share of the layer's RAM experts, from the front.
inline int peer_take(const ShareRates& r, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes,
                     int64_t peer_rows, double blob, double in_row, double out_row, double lead = 0, double peer_blob = -1.0) {
    return peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead, peer_blob).take;
}

}  // namespace basalt::prefill
