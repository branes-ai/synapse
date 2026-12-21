#pragma once
/// @file gpu.hpp
/// @brief The nodes a session runs on a GPU, through MTL5's device backends (#100).
///
/// A session whose memory space belongs to a linked MTL5 backend (CUDA, HIP,
/// Metal or Vulkan, through SYNAPSE_WITH_<BACKEND>) runs each node that MTL5
/// has a GPU operation for on the GPU, over the arena in place, and every
/// other node on the host:
///
///   GPU   matmul with f32, Q8_0, Q4_K or Q6_K weights (mtl::mult), add
///         (residual_add), add_bias (bias_add), silu, gelu, softmax
///         (row_softmax), rms_norm (row_rms_norm), layer_norm
///         (row_layer_norm), last_row (a copy)
///   host  every other node: embed, rope, attention and its temperature, mul,
///         add_rows, self_attention, pixel_shuffle, and a matmul whose
///         weights are in a format MTL5's kernels do not decode (F16, BF16,
///         Q4_0, Q5_0)
///
/// The GPU nodes' weights, biases and norm scales are copied into the space
/// once, at construction; a bias or scale in any format is decoded to float
/// there. Each of MTL5's GPU operations waits for its work before it
/// returns, so a host node that follows reads what the GPU wrote: in shared
/// memory, the host never touches memory a kernel is still using.
///
/// Numerics: a GPU matmul multiplies the decoded weights by the float
/// activations, where the host kernels first quantize the activations (to
/// Q8_0 or Q8_K, as ggml does), and the GPU's GELU is the float tanh form,
/// where the host's goes through binary16 as ggml's does. GPU results so
/// match the host's within each format's tolerance, not bit for bit.
///
/// Each GPU node checks at compile time that MTL5 dispatches its operation
/// to the backend (the *_dispatches_v predicates), so none falls back to
/// MTL5's host loop over device memory without notice.

#include <branes/synapse/graph/graph.hpp>

#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/vec/dense_vector.hpp>

#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#if defined(MTL5_HAS_CUDA) || defined(MTL5_HAS_HIP) || defined(MTL5_HAS_METAL) || defined(MTL5_HAS_VULKAN)
#define BRANES_SYNAPSE_HAS_GPU 1
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/block_matrix_view.hpp>
#include <mtl/mat/ggml_schemes.hpp>
#include <mtl/operation/block_mult.hpp>
#include <mtl/operation/epilogue.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/row_norm.hpp>
#include <mtl/operation/row_softmax.hpp>
#else
#define BRANES_SYNAPSE_HAS_GPU 0
#endif

namespace branes::synapse::graph::detail {

/// A float matrix in Space, of the given orientation.
template <typename Space, typename Orientation>
using gpu_matrix = mtl::mat::dense2D<float,
                                     mtl::mat::parameters<Orientation,
                                                          mtl::detail::c_index,
                                                          mtl::mat::non_fixed::dimensions,
                                                          mtl::tag::on_heap,
                                                          std::size_t,
                                                          Space>>;
/// A float vector in Space.
template <typename Space>
using gpu_vector = mtl::vec::dense_vector<
    float,
    mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap, std::size_t, Space>>;

template <typename Space>
concept device_reachable = requires { Space::device_accessible; } && static_cast<bool>(Space::device_accessible);

/// Whether a session in Space runs nodes on a GPU: Space is device memory of
/// a linked backend, which MTL5 dispatches a float gemm to.
template <typename Space>
inline constexpr bool gpu_space_v = [] {
#if BRANES_SYNAPSE_HAS_GPU
    if constexpr (device_reachable<Space>) {
        using row = gpu_matrix<Space, mtl::tag::row_major>;
        using col = gpu_matrix<Space, mtl::tag::col_major>;
        return mtl::interface::device::gemm_dispatches_v<void, row, col, col>;
    } else {
        return false;
    }
#else
    return false;
#endif
}();

#if BRANES_SYNAPSE_HAS_GPU

/// The handle of the same storage as h, for elements of type U. A pointer is
/// cast; a buffer handle (Metal, Vulkan) keeps its buffer and byte offset.
template <typename Space, typename U, typename T>
typename mtl::detail::handle_traits<Space, U>::handle_type
retype(typename mtl::detail::handle_traits<Space, T>::handle_type h) noexcept {
    using HU = typename mtl::detail::handle_traits<Space, U>::handle_type;
    if constexpr (std::is_pointer_v<HU>) {
        return reinterpret_cast<HU>(h);
    } else {
        return HU{h.object, h.offset};
    }
}

/// MTL5's scheme for the same GGML blocks as synapse's scheme T, or void
/// where MTL5's kernels do not decode T.
template <tensor_type T>
struct mtl_scheme {
    using type = void;
};
template <>
struct mtl_scheme<tensor_type::q8_0> {
    using type = mtl::ggml::q8_0;
};
template <>
struct mtl_scheme<tensor_type::q4_k> {
    using type = mtl::ggml::q4_k;
};
template <>
struct mtl_scheme<tensor_type::q6_k> {
    using type = mtl::ggml::q6_k;
};

/// The weights of a GPU matmul, in Space: f32 as a row-major matrix, the
/// GGML formats as MTL5 block matrices over a copy of their bytes.
template <typename Space>
using gpu_weights = std::variant<std::monostate,
                                 gpu_matrix<Space, mtl::tag::row_major>,
                                 mtl::mat::block_matrix<mtl::ggml::q8_0, Space>,
                                 mtl::mat::block_matrix<mtl::ggml::q4_k, Space>,
                                 mtl::mat::block_matrix<mtl::ggml::q6_k, Space>>;

/// What a node keeps in Space to run on the GPU.
template <typename Space>
struct gpu_node {
    bool on_gpu = false;
    gpu_weights<Space> w;      ///< matmul
    gpu_vector<Space> first;   ///< add_bias: the bias; rms_norm and layer_norm: gamma
    gpu_vector<Space> second;  ///< layer_norm: beta (zeros when the node has none)
};

/// m's weights in Space, or monostate if MTL5 cannot multiply its format on the GPU.
template <typename Space>
gpu_weights<Space> upload_weights(const matrix_ref& m) {
    gpu_weights<Space> out;
    visit_view(m, [&](const auto& w) {
        using S = typename std::decay_t<decltype(w)>::scheme_type;
        using M = typename mtl_scheme<S::type>::type;
        const std::size_t r = w.num_rows();
        const std::size_t c = w.num_cols();
        if constexpr (S::type == tensor_type::f32) {
            mtl::mat::dense2D<float> h(r, c);
            for (std::size_t i = 0; i < r; ++i) {
                w.decode_row(i, &h(i, 0));
            }
            auto& d = out.template emplace<gpu_matrix<Space, mtl::tag::row_major>>(r, c);
            mtl::copy(h, d);
        } else if constexpr (!std::is_void_v<M>) {
            static_assert(M::block_size == S::block_size && M::block_bytes == S::block_bytes,
                          "synapse's and MTL5's GGML blocks must have one layout");
            out.template emplace<mtl::mat::block_matrix<M, Space>>(mtl::mat::block_matrix_view<M>(r, c, w.bytes()));
        }
    });
    return out;
}

/// Row 0 of m (a 1 x size bias or scale), decoded to float, in Space.
template <typename Space>
gpu_vector<Space> upload_row(const matrix_ref& m) {
    const std::size_t n = cols(m);
    mtl::vec::dense_vector<float> h(n);
    if (n != 0) {
        visit_view(m, [&](const auto& v) { v.decode_row(0, &h[0]); });
    }
    gpu_vector<Space> d(n);
    mtl::copy(h, d);
    return d;
}

/// n zeros in Space.
template <typename Space>
gpu_vector<Space> upload_zeros(std::size_t n) {
    mtl::vec::dense_vector<float> h(n, 0.0f);
    gpu_vector<Space> d(n);
    mtl::copy(h, d);
    return d;
}

/// The node's name, for an error message.
inline const char* node_name(const node& nd) noexcept {
    static constexpr const char* names[] = {"matmul",
                                            "add",
                                            "add_bias",
                                            "mul",
                                            "silu",
                                            "softmax",
                                            "rms_norm",
                                            "embed",
                                            "rope",
                                            "attn_temperature",
                                            "attention",
                                            "last_row",
                                            "layer_norm",
                                            "gelu",
                                            "add_rows",
                                            "self_attention",
                                            "pixel_shuffle"};
    static_assert(std::size(names) == std::variant_size_v<node>, "a name for every node kind");
    return names[nd.index()];
}

/// What each node of g keeps in Space to run on the GPU, and whether it does.
/// A session whose arena the host cannot reach (device memory) must run every
/// node on the GPU: it throws std::invalid_argument, naming the first node
/// that has no GPU operation.
template <typename Space>
std::vector<gpu_node<Space>> prepare_gpu(const compute_graph& g, bool host_accessible) {
    std::vector<gpu_node<Space>> out(g.nodes().size());
    for (std::size_t i = 0; i < g.nodes().size(); ++i) {
        gpu_node<Space>& gn = out[i];
        std::visit(
            [&](const auto& o) {
                using O = std::decay_t<decltype(o)>;
                if constexpr (std::is_same_v<O, op_matmul>) {
                    gn.w = upload_weights<Space>(o.w);
                    gn.on_gpu = !std::holds_alternative<std::monostate>(gn.w);
                } else if constexpr (std::is_same_v<O, op_add_bias>) {
                    gn.first = upload_row<Space>(o.bias);
                    gn.on_gpu = true;
                } else if constexpr (std::is_same_v<O, op_rms_norm>) {
                    gn.first = upload_row<Space>(o.gamma);
                    gn.on_gpu = true;
                } else if constexpr (std::is_same_v<O, op_layer_norm>) {
                    gn.first = upload_row<Space>(o.gamma);
                    gn.second = std::holds_alternative<std::monostate>(o.beta) ? upload_zeros<Space>(cols(o.gamma))
                                                                               : upload_row<Space>(o.beta);
                    gn.on_gpu = true;
                } else {
                    gn.on_gpu = std::is_same_v<O, op_add> || std::is_same_v<O, op_silu> || std::is_same_v<O, op_gelu> ||
                                std::is_same_v<O, op_softmax> || std::is_same_v<O, op_last_row>;
                }
            },
            g.nodes()[i]);
        if (!gn.on_gpu && !host_accessible) {
            throw std::invalid_argument(std::string("session: node ") + std::to_string(i) + " (" +
                                        node_name(g.nodes()[i]) +
                                        ") has no GPU operation, and a device-memory session runs every node on "
                                        "the GPU; use shared memory, where it runs on the host");
        }
    }
    return out;
}

#else

/// Without a GPU backend no node runs on a GPU.
template <typename Space>
struct gpu_node {
    bool on_gpu = false;
};

template <typename Space>
std::vector<gpu_node<Space>> prepare_gpu(const compute_graph&, bool) {
    return {};
}

#endif  // BRANES_SYNAPSE_HAS_GPU

}  // namespace branes::synapse::graph::detail
