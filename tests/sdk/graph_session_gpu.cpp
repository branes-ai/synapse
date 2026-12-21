// A session's nodes on a GPU (#100), through the MTL5 backend the build links
// (SYNAPSE_WITH_CUDA, HIP, METAL or VULKAN). Without one, only the
// compile-time checks run. With one, the tests skip when the runtime finds
// no GPU, unless SYNAPSE_REQUIRE_GPU is set, as on the machines that test it.
//
//   - Every node kind MTL5 has a GPU operation for runs there, in shared and
//     in device memory, and its results match a host session's within the
//     tolerance of the arithmetic (graph/gpu.hpp: the GPU multiplies float
//     activations, the host quantized ones, and the host's GELU rounds
//     through binary16).
//   - A graph with host-only nodes (mul, embed, rope, attention, a Q4_0
//     matmul) runs in shared memory with those nodes on the host, and decodes
//     a sequence, prefilled and then token by token, as a host session does.
//   - A device session refuses a graph with a host-only node.

#include <branes/synapse/graph/session.hpp>
#include <branes/synapse/models/clip.hpp>

#include "../support/emulated_runtime.hpp"
#include "../support/random_weights.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace branes::synapse;
using namespace branes::synapse::graph;
using synapse_test::random_matrix;
using synapse_test::tensor_type;

// No GPU without a backend, nor in a space no backend owns.
static_assert(!session<>::gpu && session<>::runnable);
static_assert(!session<synapse_test::emulated_shared>::gpu && session<synapse_test::emulated_shared>::runnable);
static_assert(!session<synapse_test::emulated_device>::gpu && !session<synapse_test::emulated_device>::runnable);

TEST_CASE("graph_session_gpu: without a backend's memory, every node runs on the host", "[graph][session][gpu]") {
    std::mt19937 rng{20261225};
    const random_matrix<tensor_type::f32> gamma{1, 32, rng, 0.5f, 1.5f};
    const random_matrix<tensor_type::q8_0> w{32, 32, rng};
    graph_builder b;
    const tensor_id x = b.input(32);
    b.output(b.silu(b.matmul(w.view(), b.rms_norm(x, gamma.view(), 1e-5f))));
    auto g = std::move(b).finalize();
    REQUIRE(g);
    const session host{*g};
    const session<synapse_test::emulated_shared> shared{*g};
    for (std::size_t i = 0; i < g->nodes().size(); ++i) {
        CHECK_FALSE(host.on_gpu(i));
        CHECK_FALSE(shared.on_gpu(i));
    }
}

#if BRANES_SYNAPSE_HAS_GPU

namespace {

#if defined(MTL5_HAS_CUDA)
using rt = mtl::runtime::cuda;
#elif defined(MTL5_HAS_HIP)
using rt = mtl::runtime::hip;
#elif defined(MTL5_HAS_METAL)
using rt = mtl::runtime::metal;
#else
using rt = mtl::runtime::vulkan;
#endif
using shared = mtl::memory_space::shared<rt>;
using device = mtl::memory_space::device<rt>;

static_assert(session<shared>::gpu && session<shared>::runnable && session<shared>::host_accessible);
static_assert(session<device>::gpu && session<device>::runnable && !session<device>::host_accessible);
// A GPU run can throw what the backend throws; a host run cannot.
static_assert(!noexcept(std::declval<session<shared>&>().run()));
static_assert(noexcept(std::declval<session<>&>().run()));
// So is a model's run through it: CLIP's encode does not terminate on a GPU error.
template <typename S>
constexpr bool encode_noexcept = noexcept(models::encode(std::declval<S&>(),
                                                         std::declval<const models::clip_model&>(),
                                                         std::span<const float>{},
                                                         std::span<float>{}));
static_assert(!encode_noexcept<session<shared>>);
static_assert(encode_noexcept<session<>>);

bool gpu_present() {
    if (rt::available()) {
        return true;
    }
    REQUIRE(std::getenv("SYNAPSE_REQUIRE_GPU") == nullptr);  // the GPU must be there
    return false;
}

constexpr std::size_t d = 256;   // the K formats' 256-column blocks
constexpr std::size_t ff = 512;
constexpr std::size_t max_batch = 4;
constexpr float eps = 1e-5f;

std::vector<float> input(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(n);
    for (auto& v : x) {
        v = normal(rng);
    }
    return x;
}

/// ||a - b|| / ||b||, with b non-zero.
double relative_error(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double e = double{a[i]} - double{b[i]};
        num += e * e;
        den += double{b[i]} * double{b[i]};
    }
    REQUIRE(den > 0.0);
    return std::sqrt(num / den);
}

/// The first n rows of tensor t of a session in any space.
template <typename S>
std::vector<float> out_rows(const S& s, const compute_graph& g, tensor_id t, std::size_t n) {
    std::vector<float> y(n * g.tensors()[t].size);
    s.read(t, y);
    return y;
}

// Every node kind that runs on the GPU, with f32 weights.
struct gpu_kinds {
    std::mt19937 rng{20261222};
    random_matrix<tensor_type::f32> gamma{1, d, rng, 0.5f, 1.5f};
    random_matrix<tensor_type::f32> w_up{ff, d, rng, -0.06f, 0.06f};
    random_matrix<tensor_type::f32> bias{1, ff, rng, -0.5f, 0.5f};
    random_matrix<tensor_type::f32> gamma_ff{1, ff, rng, 0.5f, 1.5f};
    random_matrix<tensor_type::f32> beta_ff{1, ff, rng, -0.5f, 0.5f};
    random_matrix<tensor_type::f32> w_down{d, ff, rng, -0.04f, 0.04f};
    tensor_id x{}, out{}, last{};
    compute_graph g{build()};

    compute_graph build() {
        graph_builder b(max_batch);
        x = b.input(d);
        const tensor_id h = b.rms_norm(x, gamma.view(), eps);
        const tensor_id u = b.add_bias(b.matmul(w_up.view(), h), bias.view());
        const tensor_id p = b.add(b.gelu(u), b.silu(u));
        const tensor_id q = b.layer_norm(b.softmax(p), gamma_ff.view(), beta_ff.view(), eps);
        const tensor_id r = b.layer_norm(q, gamma_ff.view(), matrix_ref{}, eps);
        out = b.add(x, b.matmul(w_down.view(), r));
        last = b.last_row(out);
        b.output(out);
        b.output(last);
        auto built = std::move(b).finalize();
        REQUIRE(built);
        return std::move(*built);
    }
};

// The quantized matmuls on the GPU, between host-only nodes: a Q4_0 matmul
// and an element-wise mul, which MTL5 has no GPU operation for.
struct hybrid_ffn {
    std::mt19937 rng{20261223};
    random_matrix<tensor_type::f32> gamma{1, d, rng, 0.5f, 1.5f};
    random_matrix<tensor_type::q4_k> w_gate{ff, d, rng, 1e-4f, 1e-3f};
    random_matrix<tensor_type::q6_k> w_up{ff, d, rng, 1e-3f, 5e-3f};
    random_matrix<tensor_type::q8_0> w_down{d, ff, rng, 1e-3f, 5e-3f};
    random_matrix<tensor_type::q4_0> w_out{d, d, rng, 1e-3f, 5e-3f};
    tensor_id x{}, out{};
    compute_graph g{build()};

    compute_graph build() {
        graph_builder b(max_batch);
        x = b.input(d);
        const tensor_id h = b.rms_norm(x, gamma.view(), eps);
        const tensor_id act = b.mul(b.silu(b.matmul(w_gate.view(), h)), b.matmul(w_up.view(), h));
        out = b.matmul(w_out.view(), b.add(x, b.matmul(w_down.view(), act)));
        b.output(out);
        auto built = std::move(b).finalize();
        REQUIRE(built);
        return std::move(*built);
    }
};

// A decoder layer: embedding, RoPE and attention over a KV cache on the
// host, the projections and the norm on the GPU.
// With f32 weights (decoder<f32, f32, f32>) the host multiplies float
// activations as the GPU does, so the two agree to float rounding; with the
// GGML formats they differ by the host's activation quantization.
template <tensor_type Q, tensor_type K, tensor_type V>
struct decoder {
    static constexpr std::size_t vocab = 100, heads = 4, head_dim = 64, ctx = 16;
    /// Scales for a format: the block scales of a GGML format, the values of f32.
    static constexpr float lo(tensor_type t, float q) {
        return t == tensor_type::f32 ? -0.06f : q;
    }
    static constexpr float hi(tensor_type t, float q) {
        return t == tensor_type::f32 ? 0.06f : q;
    }
    std::mt19937 rng{20261224};
    random_matrix<Q> table{vocab, d, rng, lo(Q, 1e-3f), hi(Q, 2e-2f)};
    random_matrix<tensor_type::f32> gamma{1, d, rng, 0.5f, 1.5f};
    random_matrix<Q> wq{d, d, rng, lo(Q, 1e-3f), hi(Q, 5e-3f)};
    random_matrix<K> wk{d, d, rng, lo(K, 1e-4f), hi(K, 1e-3f)};
    random_matrix<V> wv{d, d, rng, lo(V, 1e-3f), hi(V, 5e-3f)};
    random_matrix<tensor_type::f32> wo{d, d, rng, -0.06f, 0.06f};
    random_matrix<Q> head{vocab, d, rng, lo(Q, 1e-3f), hi(Q, 5e-3f)};
    tensor_id logits{};
    compute_graph g{build()};

    compute_graph build() {
        graph_builder b(max_batch);
        const tensor_id x = b.embed(table.view());
        const tensor_id h = b.rms_norm(x, gamma.view(), eps);
        const tensor_id q = b.rope(b.matmul(wq.view(), h), head_dim, 10000.0f);
        const tensor_id k = b.rope(b.matmul(wk.view(), h), head_dim, 10000.0f);
        const tensor_id v = b.matmul(wv.view(), h);
        const tensor_id a = b.attention(q, k, v, b.kv_cache(ctx, heads, head_dim), heads, 0.125f);
        const tensor_id y = b.add(x, b.matmul(wo.view(), a));
        logits = b.matmul(head.view(), b.last_row(y));
        b.output(logits);
        auto built = std::move(b).finalize();
        REQUIRE(built);
        return std::move(*built);
    }
};

/// The nodes of s that run on the GPU.
template <typename S>
std::size_t gpu_count(const S& s, const compute_graph& g) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < g.nodes().size(); ++i) {
        n += s.on_gpu(i) ? 1 : 0;
    }
    return n;
}

}  // namespace

TEST_CASE("graph_session_gpu: every GPU node kind matches the host, in shared and device memory",
          "[graph][session][gpu]") {
    if (!gpu_present()) {
        SKIP(rt::name << ": no GPU");
    }
    const gpu_kinds k;
    session host{k.g};
    session<shared> sh{k.g};
    session<device> dev{k.g};
    CHECK(gpu_count(sh, k.g) == k.g.nodes().size());
    CHECK(gpu_count(dev, k.g) == k.g.nodes().size());

    for (const std::size_t n : {std::size_t{1}, std::size_t{3}, max_batch}) {
        DYNAMIC_SECTION(n << " rows") {
            const auto x = input(n * d, static_cast<unsigned>(n));
            host.write(k.x, x);
            sh.write(k.x, x);
            dev.write(k.x, x);
            REQUIRE(host.run_rows(n));
            REQUIRE(sh.run_rows(n));
            REQUIRE(dev.run_rows(n));
            const auto want = out_rows(host, k.g, k.out, n);
            // GELU through binary16 on the host, in float on the GPU.
            CHECK(relative_error(out_rows(sh, k.g, k.out, n), want) < 2e-3);
            CHECK(relative_error(out_rows(dev, k.g, k.out, n), want) < 2e-3);
            const auto want_last = out_rows(host, k.g, k.last, 1);
            CHECK(relative_error(out_rows(sh, k.g, k.last, 1), want_last) < 2e-3);
            CHECK(relative_error(out_rows(dev, k.g, k.last, 1), want_last) < 2e-3);
        }
    }
}

// out = W x for one format, against the weights decoded on the host and
// multiplied in double: the GPU must decode every block as the host does.
template <tensor_type T>
void check_matmul_format(float lo, float hi) {
    std::mt19937 rng{20261226};
    const random_matrix<T> w{ff, d, rng, lo, hi};
    graph_builder b(max_batch);
    const tensor_id x = b.input(d);
    const tensor_id out = b.matmul(w.view(), x);
    b.output(out);
    auto g = std::move(b).finalize();
    REQUIRE(g);
    session<shared> sh{*g};
    session<device> dev{*g};
    REQUIRE(sh.on_gpu(0));
    REQUIRE(dev.on_gpu(0));

    const auto in = input(max_batch * d, 20);
    sh.write(x, in);
    dev.write(x, in);
    REQUIRE(sh.run_rows(max_batch));
    REQUIRE(dev.run_rows(max_batch));
    std::vector<float> want(max_batch * ff);
    std::vector<float> row(d);
    for (std::size_t i = 0; i < ff; ++i) {
        w.view().decode_row(i, row.data());
        for (std::size_t t = 0; t < max_batch; ++t) {
            double acc = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                acc += double{row[j]} * double{in[t * d + j]};
            }
            want[t * ff + i] = static_cast<float>(acc);
        }
    }
    CHECK(relative_error(out_rows(sh, *g, out, max_batch), want) < 1e-5);
    CHECK(relative_error(out_rows(dev, *g, out, max_batch), want) < 1e-5);
}

TEST_CASE("graph_session_gpu: a GPU matmul decodes each weight format exactly", "[graph][session][gpu]") {
    if (!gpu_present()) {
        SKIP(rt::name << ": no GPU");
    }
    SECTION("f32") {
        check_matmul_format<tensor_type::f32>(-0.06f, 0.06f);
    }
    SECTION("Q8_0") {
        check_matmul_format<tensor_type::q8_0>(1e-3f, 5e-3f);
    }
    SECTION("Q4_K") {
        check_matmul_format<tensor_type::q4_k>(1e-4f, 1e-3f);
    }
    SECTION("Q6_K") {
        check_matmul_format<tensor_type::q6_k>(1e-3f, 5e-3f);
    }
}

TEST_CASE("graph_session_gpu: quantized matmuls run on the GPU between host-only nodes",
          "[graph][session][gpu]") {
    if (!gpu_present()) {
        SKIP(rt::name << ": no GPU");
    }
    const hybrid_ffn f;
    session host{f.g};
    session<shared> sh{f.g};
    // rms_norm, the Q4_K, Q6_K and Q8_0 matmuls, silu and add; mul and the
    // Q4_0 matmul stay on the host.
    CHECK(gpu_count(sh, f.g) == f.g.nodes().size() - 2);

    for (const std::size_t n : {std::size_t{1}, max_batch}) {
        DYNAMIC_SECTION(n << " rows") {
            const auto x = input(n * d, 10 + static_cast<unsigned>(n));
            host.write(f.x, x);
            sh.write(f.x, x);
            REQUIRE(host.run_rows(n));
            REQUIRE(sh.run_rows(n));
            // The host quantizes the activations to Q8; the GPU keeps them float.
            CHECK(relative_error(out_rows(sh, f.g, f.out, n), out_rows(host, f.g, f.out, n)) < 3e-2);
        }
    }
}

template <typename M>
void check_decoder(double tolerance) {
    const M m;
    session host{m.g};
    session<shared> sh{m.g};
    CHECK(gpu_count(sh, m.g) > 0);
    CHECK(gpu_count(sh, m.g) < m.g.nodes().size());

    const std::vector<std::uint32_t> prompt{3, 14, 15};
    for (int sequence = 0; sequence < 2; ++sequence) {
        host.reset();
        sh.reset();
        REQUIRE(host.run(batch{prompt, 0}));
        REQUIRE(sh.run(batch{prompt, 0}));
        const double prefill = relative_error(out_rows(sh, m.g, m.logits, 1), out_rows(host, m.g, m.logits, 1));
        UNSCOPED_INFO("prefill " << prefill);
        CHECK(prefill < tolerance);
        for (std::uint32_t pos = 3; pos < 8; ++pos) {
            const step s{(pos * 7) % 100, pos};
            REQUIRE(host.run(s));
            REQUIRE(sh.run(s));
            const double e = relative_error(out_rows(sh, m.g, m.logits, 1), out_rows(host, m.g, m.logits, 1));
            UNSCOPED_INFO("pos " << pos << ": " << e);
            CHECK(e < tolerance);
        }
    }
}

TEST_CASE("graph_session_gpu: a decoder layer prefills and decodes as the host does, across a reset",
          "[graph][session][gpu]") {
    if (!gpu_present()) {
        SKIP(rt::name << ": no GPU");
    }
    SECTION("f32 weights: float rounding only") {
        check_decoder<decoder<tensor_type::f32, tensor_type::f32, tensor_type::f32>>(1e-4);
    }
    SECTION("GGML weights") {
        // The host quantizes each matmul's activations (Q8_0, Q8_K), the GPU
        // does not, and the GPU decodes the weights exactly (the test above):
        // 1.0% to 3.7% on lavapipe over these steps, through five matmuls and
        // the attention.
        check_decoder<decoder<tensor_type::q8_0, tensor_type::q4_k, tensor_type::q6_k>>(6e-2);
    }
}

TEST_CASE("graph_session_gpu: a device session refuses a graph with a host-only node", "[graph][session][gpu]") {
    if (!gpu_present()) {
        SKIP(rt::name << ": no GPU");
    }
    const hybrid_ffn f;
    CHECK_THROWS_AS(session<device>{f.g}, std::invalid_argument);
    const decoder<tensor_type::q8_0, tensor_type::q4_k, tensor_type::q6_k> m;
    CHECK_THROWS_AS(session<device>{m.g}, std::invalid_argument);
}

#endif  // BRANES_SYNAPSE_HAS_GPU
