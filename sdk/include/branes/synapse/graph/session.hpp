#pragma once
/// @file session.hpp
/// @brief Executes a planned graph in one preallocated arena.
///
/// A session plans its graph and allocates the arena and the graph's states
/// (KV caches) once, at construction. run() then walks the nodes in order (a
/// topological order, by I1) and dispatches each to its kernel, with every
/// tensor at its planned offset. In host memory, run() performs no
/// allocation and cannot throw: the property that lets an inference step sit
/// inside a real-time loop. (On a GPU, see below.)
///
///   session s{g};                       // plan + two allocations
///   copy(x, s.tensor(in));              // write the inputs
///   s.run({token, pos});                // one token; no allocation
///   s.run(batch{tokens, pos});          // up to max_batch tokens (prefill)
///   s.run_rows(n);                      // n rows of a graph that embeds nothing (an encoder)
///   read(s.tensor(out));                // read the outputs
///
/// Memory spaces
/// -------------
/// The arena and the states live in the session's memory space, one of
/// MTL5's (#101): memory_space::host, the default, or a backend's
/// shared<R>, pinned<R> or device<R>. A host-accessible space (host, shared,
/// pinned) runs as above, the host kernels reading the arena in place. A
/// device space's arena is not host memory: write() copies an input in and
/// read() copies an output out, once each. write() and read() work in every
/// space.
///
/// GPU nodes
/// ---------
/// When the space belongs to a linked MTL5 backend (SYNAPSE_WITH_CUDA, HIP,
/// METAL or VULKAN; `gpu` below), run() runs each node MTL5 has a GPU
/// operation for on the GPU, over the arena in place, and the others on the
/// host (graph/gpu.hpp lists which; #100). Each GPU operation waits for its
/// work, so a host node reads what the GPU wrote. In device memory every
/// node must run on the GPU: construction throws std::invalid_argument
/// otherwise. Without a backend, a device session cannot run().
///
/// A GPU session's run() can throw what MTL5's backend throws on a GPU error
/// (std::runtime_error), and the GPU runtime may allocate; construction
/// copies the GPU nodes' weights into the space, so it allocates for them.
/// GPU results match the host's within each weight format's tolerance, not
/// bit for bit (graph/gpu.hpp).
///
/// The arena's host address is looked up once, at construction, so run()
/// never asks a runtime that may throw. A device loss therefore ends the
/// session: as MTL5 says of every pointer into a backend's memory, one taken
/// before the loss must not be used after it, so destroy the session and
/// build a new one once the runtime is available again.
///
///   session<memory_space::shared<runtime::cuda>> s{g};   // arena in managed memory
///   s.write(in, x);  s.run({token, pos});  s.read(out, y);
///
/// Model
/// -----
///   session
///     graph_  : const compute_graph* [non-owning; must outlive the session]
///     plan_   : memory_plan
///     arena_  : block [owned], plan_.arena_bytes bytes in Space, aligned to plan_alignment
///     states_ : block [owned], every state of *graph_ in Space, each at
///               state_offset_[s], aligned to plan_alignment; zeroed at construction
///
/// Invariants
/// ----------
///   S1: plan_ satisfies P1-P3 for *graph_
///   S2: arena_ holds at least plan_.arena_bytes bytes, aligned to plan_alignment
///   S3: states_ holds every state's bytes at its offset, disjoint and aligned
///
/// Inputs must be written before every run: once an input's last reader has
/// run, the planner may reuse its memory. Outputs stay valid until the next
/// run. A sequence is decoded by running positions 0, 1, 2, ... in order, one
/// token or a batch at a time: attention at position p reads the cache rows
/// earlier runs (and earlier tokens of the same batch) wrote. A run of n
/// tokens uses the first n rows of each batched tensor (n / row_div below a
/// pixel_shuffle); by G1 and the order of the per-row kernels, its results
/// equal running the tokens one by one, except across a self_attention or
/// pixel_shuffle, which mix rows, so graphs with a pixel_shuffle accept only
/// full runs (I9).

#include <branes/synapse/graph/gpu.hpp>
#include <branes/synapse/graph/graph.hpp>
#include <branes/synapse/graph/planner.hpp>
#include <branes/synapse/kernels/attention.hpp>
#include <branes/synapse/kernels/elementwise.hpp>
#include <branes/synapse/kernels/gemm.hpp>

#include <mtl/detail/thread_pool.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/version.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <utility>
#include <variant>
#include <vector>

// The memory spaces' allocation (memory_space::shared, device and pinned
// allocate<T>) arrived in MTL5 5.28.0; checked here as well as in
// cmake/deps.cmake, as kernels/dot.hpp does for its own requirement.
static_assert(MTL5_VERSION_MAJOR > 5 || (MTL5_VERSION_MAJOR == 5 && MTL5_VERSION_MINOR >= 28),
              "synapse's session requires MTL5 >= 5.28.0 (memory spaces that allocate)");

namespace branes::synapse::graph {

/// What a run decodes: the token fed to embed nodes and its position in the
/// sequence (read by rope and attention nodes).
struct step {
    std::uint32_t token = 0;
    std::uint32_t pos = 0;
};

/// A run of tokens.size() consecutive tokens, the first at position pos.
/// Graphs without embed nodes ignore the token values but still process
/// tokens.size() rows of their inputs.
struct batch {
    std::span<const std::uint32_t> tokens;
    std::uint32_t pos = 0;
};

template <typename Space = mtl::memory_space::host>
class session {
    static_assert(mtl::MemorySpace<Space>, "session: Space must be one of MTL5's memory spaces");
    static_assert(mtl::AllocatingMemorySpace<Space, std::byte>,
                  "session: the arena is allocated, so Space needs an allocator (a device memory kind "
                  "has one only where its runtime provides that kind)");

public:
    using memory_space = Space;
    /// Whether the host may touch the arena: the host kernels then run in place.
    static constexpr bool host_accessible = Space::host_accessible;
    /// Whether run() runs nodes on a GPU: Space is a linked MTL5 backend's memory.
    static constexpr bool gpu = detail::gpu_space_v<Space>;
    /// Whether run() is available: the host can run the nodes in place, or the GPU runs them.
    static constexpr bool runnable = host_accessible || gpu;

    /// Plans g and allocates the arena and the states, and for a GPU
    /// session copies the GPU nodes' weights into the space.  Post: S1, S2, S3.
    /// Throws std::invalid_argument for a GPU session in device memory whose
    /// graph has a node with no GPU operation.
    ///
    /// threads: how many of MTL5's process-wide pool threads a run may use
    /// (the pool's size is MTL5_NUM_THREADS, read once). 1, the default,
    /// never touches the pool; 0 means the whole pool. Results do not depend
    /// on it (D1).
    explicit session(const compute_graph& g, unsigned threads = 1)
        : graph_(&g), plan_(plan(g)), arena_(plan_.arena_bytes), state_offset_(state_offsets(g)),
          states_(state_offset_.back()), threads_(team_size(threads)) {
        assert(plan_is_valid(g, plan_));  // S1
        reset();
        if constexpr (gpu) {
            gpu_ = detail::prepare_gpu<Space>(g, host_accessible);
        }
    }
    /// The session keeps a pointer to its graph: a temporary would dangle.
    session(const compute_graph&&, unsigned = 1) = delete;

    session(const session&) = delete;
    session& operator=(const session&) = delete;
    session(session&&) noexcept = default;
    session& operator=(session&&) noexcept = default;

    /// The float storage of tensor t: rows(t) rows of size floats; a run of
    /// n tokens uses the first n rows of a batched tensor.
    ///   Pre: t is a non-scratch tensor of the graph.
    std::span<float> tensor(tensor_id t) noexcept
        requires host_accessible
    {
        assert(t < graph_->tensors().size() && graph_->tensors()[t].role != tensor_role::scratch);  // Pre
        return {reinterpret_cast<float*>(arena_.host() + plan_.offset[t]), graph_->rows(t) * graph_->tensors()[t].size};
    }

    /// Copy x into the first x.size() floats of tensor t, in any space: a
    /// copy to the device for a device space.
    ///   Pre: t is a non-scratch tensor; x.size() <= rows(t) * size.
    void write(tensor_id t, std::span<const float> x) noexcept(host_accessible) {
        assert(fits(t, x.size()));  // Pre
        if constexpr (host_accessible) {
            // memmove: x may be part of the arena itself, even of tensor t.
            if (!x.empty()) {
                std::memmove(tensor(t).data(), x.data(), x.size_bytes());
            }
        } else {
            mtl::detail::copy_between_spaces<mtl::memory_space::host, Space, std::byte>(
                reinterpret_cast<const std::byte*>(x.data()), arena_.at(plan_.offset[t]), x.size_bytes());
        }
    }

    /// Copy the first y.size() floats of tensor t into y, in any space.
    ///   Pre: t is a non-scratch tensor; y.size() <= rows(t) * size.
    void read(tensor_id t, std::span<float> y) const noexcept(host_accessible) {
        assert(fits(t, y.size()));  // Pre
        if constexpr (host_accessible) {
            // memmove: y may be part of the arena itself, even of tensor t.
            if (!y.empty()) {
                std::memmove(y.data(), arena_.host() + plan_.offset[t], y.size_bytes());
            }
        } else {
            mtl::detail::copy_between_spaces<Space, mtl::memory_space::host, std::byte>(
                arena_.at(plan_.offset[t]), reinterpret_cast<std::byte*>(y.data()), y.size_bytes());
        }
    }

    /// Whether node i runs on the GPU (always false unless gpu).
    ///   Pre: i < the graph's node count.
    bool on_gpu(std::size_t i) const noexcept {
        assert(i < graph_->nodes().size());  // Pre
        if constexpr (gpu) {
            return gpu_[i].on_gpu;
        } else {
            return false;
        }
    }

    const memory_plan& memory() const noexcept {
        return plan_;
    }

    /// Threads a run uses (1 to the pool's size).
    unsigned threads() const noexcept {
        return threads_;
    }

    /// Bytes held by the graph's states (the KV cache).
    std::size_t state_bytes() const noexcept {
        return state_offset_.back();
    }

    /// Zero every state, as before the first run of a new sequence. In a
    /// device space, by copies from a block of host zeros.
    void reset() noexcept(host_accessible) {
        if constexpr (host_accessible) {
            std::memset(states_.host(), 0, state_offset_.back());
        } else {
            static constexpr std::size_t chunk = 64 * 1024;
            static const std::vector<std::byte> zeros(chunk);
            for (std::size_t i = 0; i < state_offset_.back(); i += chunk) {
                mtl::detail::copy_between_spaces<mtl::memory_space::host, Space, std::byte>(
                    zeros.data(), states_.at(i), std::min(chunk, state_offset_.back() - i));
            }
        }
    }

    /// Execute every node in order for one token.  Same as run(batch) with
    /// a single token.
    [[nodiscard]] bool run(step s = {}) noexcept(!gpu)
        requires runnable
    {
        return run(batch{std::span<const std::uint32_t>(&s.token, 1), s.pos});
    }

    /// Execute every node in order for the tokens of b.  Returns false, and
    /// runs nothing, unless 1 <= n <= max_batch() (n == max_batch() if
    /// full_batch_only(), I9), pos + n <= position_limit() and every token <
    /// token_limit() (n = b.tokens.size()).
    ///   Pre: the inputs' first n rows have been written; positions
    ///   0..b.pos-1 of the current sequence have been run.
    [[nodiscard]] bool run(batch b) noexcept(!gpu)
        requires runnable
    {
        const std::size_t n = b.tokens.size();
        if (!accepts(n, b.pos)) {
            return false;
        }
        for (std::uint32_t t : b.tokens) {
            if (t >= graph_->token_limit()) {
                return false;
            }
        }
        batch_ = b;
        execute_all(n);
        return true;
    }

    /// Execute every node in order for n rows at position 0, for a graph that
    /// embeds nothing (an image encoder, whose rows are patches). Returns
    /// false, and runs nothing, if the graph embeds, or unless 1 <= n <=
    /// max_batch() (n == max_batch() if full_batch_only()) and n <=
    /// position_limit().
    ///   Pre: the inputs' first n rows have been written.
    [[nodiscard]] bool run_rows(std::size_t n) noexcept(!gpu)
        requires runnable
    {
        if (graph_->embeds() || !accepts(n, 0)) {
            return false;
        }
        batch_ = batch{{}, 0};
        execute_all(n);
        return true;
    }

private:
    bool fits(tensor_id t, std::size_t floats) const noexcept {
        return t < graph_->tensors().size() && graph_->tensors()[t].role != tensor_role::scratch &&
               floats <= graph_->rows(t) * graph_->tensors()[t].size;
    }

    bool accepts(std::size_t n, std::uint32_t pos) const noexcept {
        return n != 0 && n <= graph_->max_batch() && (!graph_->full_batch_only() || n == graph_->max_batch()) &&
               std::size_t{pos} + n <= graph_->position_limit();
    }

    void execute_all(std::size_t n) noexcept(!gpu) {
        n_ = n;
        const std::span<const node> nodes = graph_->nodes();
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if constexpr (gpu) {
                if (gpu_[i].on_gpu) {
                    std::visit([this, &g = gpu_[i]](const auto& op) { this->execute_gpu(op, g); }, nodes[i]);
                    continue;
                }
            }
            // A device session's nodes all run on the GPU (prepare_gpu).
            if constexpr (host_accessible) {
                std::visit([this](const auto& op) { this->execute(op); }, nodes[i]);
            }
        }
    }

    using handles = mtl::detail::handle_traits<Space, std::byte>;

    /// Bytes owned in Space, freed by the space. Its handle may not be a
    /// pointer (a Metal or Vulkan buffer); at(i) names byte i, and host()
    /// the first byte's address in a host-accessible space. That address is
    /// looked up once, at construction: a runtime's lookup may throw (Vulkan's
    /// after a device loss), and run() must not, so it never asks again.
    class block {
    public:
        // At least one byte, so an empty plan still has storage.
        explicit block(std::size_t bytes)
            : bytes_(bytes > 0 ? bytes : 1), h_(Space::template allocate<std::byte>(bytes_)) {
            if constexpr (host_accessible) {
                try {
                    host_ = handles::address(h_);
                } catch (...) {
                    release();
                    throw;
                }
                assert(reinterpret_cast<std::uintptr_t>(host_) % plan_alignment == 0);  // S2
            }
        }
        block(const block&) = delete;
        block& operator=(const block&) = delete;
        block(block&& o) noexcept
            : bytes_(std::exchange(o.bytes_, 0)), h_(std::move(o.h_)), host_(std::exchange(o.host_, nullptr)) {}
        block& operator=(block&& o) noexcept {
            if (this != &o) {
                release();
                bytes_ = std::exchange(o.bytes_, 0);
                h_ = std::move(o.h_);
                host_ = std::exchange(o.host_, nullptr);
            }
            return *this;
        }
        ~block() {
            release();
        }

        typename handles::handle_type at(std::size_t i) const {
            return handles::offset(h_, i);
        }
        std::byte* host() const noexcept
            requires host_accessible
        {
            return host_;
        }

    private:
        void release() noexcept {
            if (bytes_ != 0) {  // 0: moved from, owns nothing
                Space::template deallocate<std::byte>(h_, bytes_);
                bytes_ = 0;
            }
        }
        std::size_t bytes_;
        typename handles::handle_type h_;
        std::byte* host_ = nullptr;  ///< the first byte's address, in a host-accessible space
    };

    /// Aligned offset of each state, followed by the total. I5 bounds the
    /// unaligned sum by max_graph_bytes; each state adds under plan_alignment
    /// of padding, far from wrapping.
    static std::vector<std::size_t> state_offsets(const compute_graph& g) {
        std::vector<std::size_t> offset;
        offset.reserve(g.states().size() + 1);
        std::size_t total = 0;
        for (const state_desc& desc : g.states()) {
            offset.push_back(total);
            total += detail::align_up(desc.bytes);
        }
        offset.push_back(total);
        return offset;
    }

    kernels::kv_layer cache(state_id c) noexcept {
        const state_desc& desc = graph_->states()[c];
        auto* k = reinterpret_cast<std::uint16_t*>(states_.host() + state_offset_[c]);
        return {k, k + desc.max_ctx * desc.n_kv_heads * desc.head_dim, desc.max_ctx, desc.n_kv_heads, desc.head_dim};
    }

    std::span<std::byte> bytes(tensor_id t) noexcept {
        return {arena_.host() + plan_.offset[t], graph_->tensors()[t].bytes};
    }

    /// Rows of t this run uses: n / row_div if batched, else 1.
    std::size_t rows(tensor_id t) const noexcept {
        const tensor_desc& desc = graph_->tensors()[t];
        return desc.batched ? n_ / desc.row_div : 1;
    }
    /// The rows of t this run uses.
    std::span<float> active(tensor_id t) noexcept {
        return tensor(t).first(rows(t) * graph_->tensors()[t].size);
    }
    /// Row i of t.
    std::span<float> row(tensor_id t, std::size_t i) noexcept {
        const std::size_t size = graph_->tensors()[t].size;
        return tensor(t).subspan(i * size, size);
    }

    static unsigned team_size(unsigned requested) {
        if (requested == 1) {
            return 1;
        }
        const unsigned pool = mtl::detail::thread_pool::instance().size();
        return requested == 0 ? pool : std::min(requested, pool);
    }

    /// Pieces per thread parallel() cuts its range into. The threads take
    /// pieces as they finish, so a slower core (an E-core, or a hyperthread
    /// sharing its core) takes fewer, rather than holding up the whole team.
    static constexpr std::size_t pieces_per_thread = 4;

    /// body(begin, end) over contiguous pieces of [0, n), each a multiple of
    /// `grain` long (but the last), on up to threads_ threads of MTL5's pool,
    /// which take the next piece as they finish one. Returns when every piece
    /// is done, which orders all of their writes before the caller's next
    /// read (P2). The pieces only partition the work: each output is produced
    /// by one body call whatever the split or the thread (D1).
    template <typename Body>
    void parallel(std::size_t n, std::size_t grain, Body&& body) noexcept {
        grain = std::max<std::size_t>(grain, 1);
        const std::size_t team = std::min<std::size_t>(threads_, n / grain);
        if (team <= 1) {
            body(std::size_t{0}, n);
            return;
        }
        const std::size_t pieces = std::min(n / grain, team * pieces_per_thread);
        const std::size_t step = ((n + pieces - 1) / pieces + grain - 1) / grain * grain;
        std::atomic<std::size_t> next{0};
        mtl::detail::thread_pool::instance().run(static_cast<unsigned>(team), [&](unsigned) {
            for (;;) {
                const std::size_t begin = next.fetch_add(1, std::memory_order_relaxed) * step;
                if (begin >= n) {
                    return;
                }
                body(begin, std::min(n, begin + step));
            }
        });
    }

    /// Weight rows per thread below which splitting a matmul does not pay.
    static constexpr std::size_t matmul_grain = 16;
    /// Activation rows per thread below which splitting their quantization does not pay.
    static constexpr std::size_t prepare_grain = 8;
    /// Rows per thread below which splitting an element-wise op does not pay.
    static constexpr std::size_t elementwise_grain = 8;

    void execute(const op_matmul& o) noexcept {
        const std::span<std::byte> scratch = bytes(o.scratch);
        const std::size_t n = rows(o.in);
        const std::span<float> y = active(o.out);
        visit_view(o.w, [&](const auto& w) {
            using S = typename std::decay_t<decltype(w)>::scheme_type;
            // Quantize the activations once, then split the weight rows.
            auto* const acts = kernels::gemm_activations<S>(w.num_cols(), n, scratch);
            parallel(n, prepare_grain, [&](std::size_t t0, std::size_t t1) {
                kernels::gemm_prepare_rows<S>(w.num_cols(), active(o.in), scratch, acts, t0, t1);
            });
            parallel(w.num_rows(), matmul_grain, [&](std::size_t r0, std::size_t r1) {
                kernels::gemm_rows(w, acts, n, y, r0, r1);
            });
        });
    }
    void execute(const op_add& o) noexcept {
        kernels::add(active(o.a), active(o.b), active(o.out));
    }
    void execute(const op_add_bias& o) noexcept {
        for (std::size_t i = 0; i < rows(o.in); ++i) {
            const std::span<const float> in = row(o.in, i);
            const std::span<float> out = row(o.out, i);
            visit_view(o.bias, [&](const auto& b) { kernels::add_bias(in, b, out); });
        }
    }
    void execute(const op_mul& o) noexcept {
        kernels::mul(active(o.a), active(o.b), active(o.out));
    }
    void execute(const op_silu& o) noexcept {
        kernels::silu(active(o.in), active(o.out));
    }
    void execute(const op_softmax& o) noexcept {
        for (std::size_t i = 0; i < rows(o.in); ++i) {
            kernels::softmax(row(o.in, i), row(o.out, i));
        }
    }
    void execute(const op_rms_norm& o) noexcept {
        for (std::size_t i = 0; i < rows(o.in); ++i) {
            const std::span<const float> in = row(o.in, i);
            const std::span<float> out = row(o.out, i);
            visit_view(o.gamma, [&](const auto& g) { kernels::rms_norm(in, g, o.eps, out); });
        }
    }
    void execute(const op_embed& o) noexcept {
        for (std::size_t i = 0; i < n_; ++i) {
            const std::span<float> out = row(o.out, i);
            visit_view(o.table, [&](const auto& t) { t.decode_row(batch_.tokens[i], out.data()); });
        }
    }
    void execute(const op_rope& o) noexcept {
        for (std::size_t i = 0; i < n_; ++i) {
            kernels::rope(
                row(o.in, i), row(o.out, i), o.head_dim, position(i), o.theta_scale, o.freq_factors, o.mode, o.scaling);
        }
    }
    void execute(const op_attn_temperature& o) noexcept {
        for (std::size_t i = 0; i < n_; ++i) {
            kernels::scale(row(o.in, i), kernels::attn_temperature(position(i), o.scale, o.floor_len), row(o.out, i));
        }
    }
    void execute(const op_attention& o) noexcept {
        // Append every token's K and V first: token i reads only rows up to
        // pos+i, so this is what running the tokens one by one would see.
        // Then the KV groups, each over all tokens with its own scratch slot.
        const kernels::kv_layer c = cache(o.cache);
        const std::size_t n = n_;
        for (std::size_t i = 0; i < n; ++i) {
            kernels::kv_append(row(o.k, i), row(o.v, i), c, position(i));
        }
        const std::span<std::byte> scratch = bytes(o.scratch);
        const std::span<float> scores{reinterpret_cast<float*>(scratch.data()), scratch.size() / sizeof(float)};
        const std::size_t slot = kernels::attention_group_floats(o.n_heads, c.n_kv_heads, c.head_dim, c.max_ctx);
        parallel(c.n_kv_heads, 1, [&](std::size_t g0, std::size_t g1) {
            for (std::size_t g = g0; g < g1; ++g) {
                for (std::size_t i = 0; i < n; ++i) {
                    kernels::attend_group(row(o.q, i),
                                          c,
                                          position(i),
                                          o.n_heads,
                                          o.scale,
                                          row(o.out, i),
                                          scores.subspan(g * slot, slot),
                                          g);
                }
            }
        });
    }
    void execute(const op_last_row& o) noexcept {
        const std::span<const float> last = row(o.in, n_ - 1);
        std::copy(last.begin(), last.end(), tensor(o.out).begin());
    }

    void execute(const op_layer_norm& o) noexcept {
        for (std::size_t i = 0; i < rows(o.in); ++i) {
            const std::span<const float> in = row(o.in, i);
            const std::span<float> out = row(o.out, i);
            visit_view(o.gamma, [&](const auto& g) {
                if (std::holds_alternative<std::monostate>(o.beta)) {
                    kernels::layer_norm(in, g, o.eps, out);
                } else {
                    visit_view(o.beta, [&](const auto& b) { kernels::layer_norm(in, g, b, o.eps, out); });
                }
            });
        }
    }
    void execute(const op_gelu& o) noexcept {
        const std::size_t size = graph_->tensors()[o.in].size;
        const std::span<const float> in = active(o.in);
        const std::span<float> out = active(o.out);
        parallel(rows(o.in), elementwise_grain, [&](std::size_t r0, std::size_t r1) {
            kernels::gelu(in.subspan(r0 * size, (r1 - r0) * size), out.subspan(r0 * size, (r1 - r0) * size));
        });
    }
    void execute(const op_add_rows& o) noexcept {
        for (std::size_t i = 0; i < n_; ++i) {
            const std::span<const float> in = row(o.in, i);
            const std::span<float> out = row(o.out, i);
            visit_view(o.table, [&](const auto& t) { t.decode_row(i, out.data()); });
            kernels::add(in, out, out);
        }
    }
    void execute(const op_self_attention& o) noexcept {
        const std::size_t size = graph_->tensors()[o.q].size;
        const std::size_t per_head = size / o.n_heads;
        const std::span<std::byte> scratch = bytes(o.scratch);
        const std::span<float> all{reinterpret_cast<float*>(scratch.data()), scratch.size() / sizeof(float)};
        // Every head's K transposed, then one slot of scores per work unit.
        const std::size_t head_keys = per_head * kernels::self_attention_key_stride(n_);
        const std::span<float> kt = all.first(o.n_heads * head_keys);
        const std::span<float> scores = all.subspan(kt.size());
        const std::size_t slot = kernels::self_attention_score_floats(n_);
        parallel(o.n_heads, 1, [&](std::size_t h0, std::size_t h1) {
            for (std::size_t h = h0; h < h1; ++h) {
                kernels::self_attention_keys(active(o.k), n_, size, per_head, h, kt.subspan(h * head_keys, head_keys));
            }
        });
        // Work units are (head, block of queries), blocks whole query tiles
        // where they can be; a unit's scores live in its slot. Every row's
        // result is independent of the split (D1).
        const std::size_t blocks = self_attention_query_blocks;
        const std::size_t tile = kernels::self_attention_query_tile;
        const std::size_t per_block = ((n_ + blocks - 1) / blocks + tile - 1) / tile * tile;
        parallel(o.n_heads * blocks, 1, [&](std::size_t u0, std::size_t u1) {
            for (std::size_t u = u0; u < u1; ++u) {
                const std::size_t h = u / blocks;
                const std::size_t i0 = std::min(n_, (u % blocks) * per_block);
                const std::size_t i1 = std::min(n_, i0 + per_block);
                kernels::self_attend_head(active(o.q),
                                          kt.subspan(h * head_keys, head_keys),
                                          active(o.v),
                                          n_,
                                          size,
                                          per_head,
                                          h,
                                          i0,
                                          i1,
                                          o.scale,
                                          active(o.out),
                                          scores.subspan(u * slot, slot));
            }
        });
    }
    void execute(const op_pixel_shuffle& o) noexcept {
        kernels::pixel_shuffle(
            active(o.in), graph_->tensors()[o.in].size, o.grid_w, n_ / o.grid_w, o.scale, active(o.out));
    }

    // -- GPU nodes (#100) -----------------------------------------------
    // Each wraps the arena in MTL5 matrices over its handles (no allocation)
    // and calls MTL5, which runs the operation on the backend and waits for
    // it. prepare_gpu marks only the kinds below as GPU nodes.

    template <typename Op>
    void execute_gpu(const Op&, const detail::gpu_node<Space>&) noexcept {
        assert(false && "execute_gpu: a host-only node");
    }

#if BRANES_SYNAPSE_HAS_GPU
    using row_view = detail::gpu_matrix<Space, mtl::tag::row_major>;
    using col_view = detail::gpu_matrix<Space, mtl::tag::col_major>;
    using gpu_vec = detail::gpu_vector<Space>;
    using float_handles = mtl::detail::handle_traits<Space, float>;

    /// The handle of float i of tensor t.
    typename float_handles::handle_type float_handle(tensor_id t, std::size_t i = 0) const {
        return float_handles::offset(detail::retype<Space, float, std::byte>(arena_.at(plan_.offset[t])), i);
    }
    /// The rows of t this run uses, as a row-major rows(t) x size matrix.
    row_view rows_of(tensor_id t) const {
        return row_view(rows(t), graph_->tensors()[t].size, float_handle(t));
    }
    /// The same floats as the column-major size x rows(t) matrix (its transpose).
    col_view cols_of(tensor_id t) const {
        return col_view(graph_->tensors()[t].size, rows(t), float_handle(t));
    }
    /// The rows of `from` this run uses, copied into `to`; nothing if the
    /// planner put them at one offset (an in-place node), which a buffer copy
    /// must not be asked to do.
    void copy_rows(tensor_id from, tensor_id to) {
        if (plan_.offset[from] != plan_.offset[to]) {
            mtl::detail::copy_between_spaces<Space, Space, std::byte>(arena_.at(plan_.offset[from]),
                                                                      arena_.at(plan_.offset[to]),
                                                                      rows(from) * graph_->tensors()[from].size *
                                                                          sizeof(float));
        }
    }

    void execute_gpu(const op_matmul& o, const detail::gpu_node<Space>& g) {
        // out (n x m, row-major) = in (n x k) W^T, which is Y = W X for the
        // column-major X = in^T (k x n) and Y = out^T (m x n).
        const col_view x = cols_of(o.in);
        col_view y = cols_of(o.out);
        std::visit(
            [&](const auto& w) {
                using W = std::decay_t<decltype(w)>;
                if constexpr (std::is_same_v<W, row_view>) {
                    static_assert(mtl::interface::device::gemm_dispatches_v<void, W, col_view, col_view>,
                                  "an f32 matmul must run on the GPU");
                    mtl::mult(w, x, y);
                } else if constexpr (!std::is_same_v<W, std::monostate>) {
                    static_assert(mtl::interface::device::block_gemm_dispatches_v<W, col_view, col_view>,
                                  "a block-quantized matmul must run on the GPU");
                    mtl::mult(w, x, y);
                }
            },
            g.w);
    }
    void execute_gpu(const op_add& o, const detail::gpu_node<Space>&) {
        static_assert(mtl::interface::device::epilogue_dispatches_v<row_view, void, row_view>,
                      "add must run on the GPU");
        // out = first + second, with first the operand out already is, if
        // either, so the copy into out overwrites no operand.
        const tensor_id first = plan_.offset[o.out] == plan_.offset[o.b] ? o.b : o.a;
        const tensor_id second = first == o.a ? o.b : o.a;
        copy_rows(first, o.out);
        row_view out = rows_of(o.out);
        mtl::residual_add(out, rows_of(second));
    }
    void execute_gpu(const op_add_bias& o, const detail::gpu_node<Space>& g) {
        static_assert(mtl::interface::device::epilogue_dispatches_v<row_view, gpu_vec, void>,
                      "add_bias must run on the GPU");
        copy_rows(o.in, o.out);
        row_view out = rows_of(o.out);
        mtl::bias_add(out, g.first);
    }
    void execute_gpu(const op_silu& o, const detail::gpu_node<Space>&) {
        static_assert(mtl::interface::device::epilogue_dispatches_v<row_view, void, void>, "silu must run on the GPU");
        copy_rows(o.in, o.out);
        row_view out = rows_of(o.out);
        mtl::silu(out);
    }
    void execute_gpu(const op_gelu& o, const detail::gpu_node<Space>&) {
        static_assert(mtl::interface::device::epilogue_dispatches_v<row_view, void, void>, "gelu must run on the GPU");
        copy_rows(o.in, o.out);
        row_view out = rows_of(o.out);
        mtl::gelu(out, mtl::gelu_approximation::tanh);
    }
    void execute_gpu(const op_softmax& o, const detail::gpu_node<Space>&) {
        static_assert(mtl::interface::device::row_softmax_dispatches_v<row_view, row_view>,
                      "softmax must run on the GPU");
        row_view out = rows_of(o.out);
        mtl::row_softmax(rows_of(o.in), out);
    }
    void execute_gpu(const op_rms_norm& o, const detail::gpu_node<Space>& g) {
        static_assert(mtl::interface::device::row_norm_dispatches_v<row_view, gpu_vec, gpu_vec, row_view>,
                      "rms_norm must run on the GPU");
        row_view out = rows_of(o.out);
        mtl::row_rms_norm(rows_of(o.in), g.first, out, o.eps);
    }
    void execute_gpu(const op_layer_norm& o, const detail::gpu_node<Space>& g) {
        static_assert(mtl::interface::device::row_norm_dispatches_v<row_view, gpu_vec, gpu_vec, row_view>,
                      "layer_norm must run on the GPU");
        row_view out = rows_of(o.out);
        mtl::row_layer_norm(rows_of(o.in), g.first, g.second, out, o.eps);
    }
    void execute_gpu(const op_last_row& o, const detail::gpu_node<Space>&) {
        const std::size_t size = graph_->tensors()[o.in].size;
        mtl::detail::copy_between_spaces<Space, Space, std::byte>(
            arena_.at(plan_.offset[o.in] + (n_ - 1) * size * sizeof(float)),
            arena_.at(plan_.offset[o.out]),
            size * sizeof(float));
    }
#endif  // BRANES_SYNAPSE_HAS_GPU

    std::uint32_t position(std::size_t i) const noexcept {
        return batch_.pos + static_cast<std::uint32_t>(i);  // < position_limit, checked by run()
    }

    const compute_graph* graph_;
    memory_plan plan_;
    block arena_;
    std::vector<std::size_t> state_offset_;
    block states_;
    unsigned threads_ = 1;
    batch batch_{};
    std::size_t n_ = 0;  ///< rows of the current run
    /// Per node: whether it runs on the GPU, and its weights there. Empty
    /// unless gpu.
    std::vector<detail::gpu_node<Space>> gpu_;
};

}  // namespace branes::synapse::graph
