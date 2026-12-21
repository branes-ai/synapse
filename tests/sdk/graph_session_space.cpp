// The session's arena and states in a backend's memory (#101): shared memory,
// which the host kernels read in place, and device memory, which inputs reach
// and outputs leave by copies. Both run on an emulated runtime (its "device"
// memory is host memory underneath), so they need no GPU.
//
//   - A shared session's results equal a host session's, bit for bit, on a
//     feed-forward graph and on attention over a KV cache, across a reset.
//   - A device session moves each input and output by exactly one copy of
//     its bytes, and reset() zeroes the states the junk-filled allocation left.
//   - A device session has no run(): its nodes need the device kernels (#100).
//   - Each allocation is freed once, also after a move.

#include <branes/synapse/graph/session.hpp>

#include "../support/emulated_runtime.hpp"
#include "../support/random_weights.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using namespace branes::synapse;
using namespace branes::synapse::graph;
using synapse_test::emulated;
using synapse_test::emulated_device;
using synapse_test::emulated_shared;
using synapse_test::random_matrix;
using synapse_test::tensor_type;

namespace {

constexpr std::size_t d = 256;
constexpr std::size_t ff = 512;
constexpr float eps = 1e-5f;

struct ffn_weights {
    std::mt19937 rng{20261221};
    random_matrix<tensor_type::f32> g{1, d, rng, 0.5f, 1.5f};
    random_matrix<tensor_type::q4_k> w_gate{ff, d, rng, 1e-4f, 1e-3f};
    random_matrix<tensor_type::q8_0> w_down{d, ff, rng, 1e-3f, 5e-3f};
};

struct ffn_graph {
    compute_graph g;
    tensor_id x, out;
};

ffn_graph build_ffn(const ffn_weights& w) {
    graph_builder b;
    const tensor_id x = b.input(d);
    const tensor_id h = b.rms_norm(x, w.g.view(), eps);
    const tensor_id act = b.silu(b.matmul(w.w_gate.view(), h));
    const tensor_id out = b.add(x, b.matmul(w.w_down.view(), act));
    b.output(out);
    auto g = std::move(b).finalize();
    REQUIRE(g);
    return {std::move(*g), x, out};
}

// Embedding, RoPE and attention over a KV cache: the states a session keeps.
struct attention_weights {
    std::mt19937 rng{20261222};
    random_matrix<tensor_type::q8_0> table{100, 64, rng};
};

ffn_graph build_attention(const attention_weights& w) {
    graph_builder b;
    const tensor_id x = b.embed(w.table.view());
    const tensor_id q = b.rope(x, 16, 10000.0f);
    const tensor_id k = b.rope(b.silu(x), 16, 10000.0f);
    const tensor_id v = b.silu(x);
    const tensor_id out = b.attention(q, k, v, b.kv_cache(32, 4, 16), 4, 0.25f);
    b.output(out);
    auto g = std::move(b).finalize();
    REQUIRE(g);
    return {std::move(*g), 0, out};
}

std::vector<float> input(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(n);
    for (auto& v : x) {
        v = normal(rng);
    }
    return x;
}

bool bit_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](float p, float q) {
               return std::bit_cast<std::uint32_t>(p) == std::bit_cast<std::uint32_t>(q);
           });
}

}  // namespace

// The device session has no run(); the host and shared ones do.
template <typename S>
concept runnable = requires(S& s) { s.run(); };
static_assert(runnable<session<>>);
static_assert(runnable<session<emulated_shared>>);
static_assert(!runnable<session<emulated_device>>);
static_assert(session<>::host_accessible && session<emulated_shared>::host_accessible);
static_assert(!session<emulated_device>::host_accessible);
// In every space, the session keeps a pointer to its graph: no temporaries.
static_assert(!std::is_constructible_v<session<emulated_shared>, compute_graph&&>);
static_assert(!std::is_constructible_v<session<emulated_device>, compute_graph&&>);

TEST_CASE("graph_session_space: a shared session equals a host session bit for bit", "[graph][session][space]") {
    const ffn_weights w;
    const auto fg = build_ffn(w);
    const auto x = input(d, 1);

    session host{fg.g};
    host.write(fg.x, x);
    REQUIRE(host.run());

    emulated::reset();
    session<emulated_shared> shared{fg.g};
    CHECK(emulated::shared_allocs.size() == 2);  // the arena and the states
    shared.write(fg.x, x);
    REQUIRE(shared.run());

    CHECK(bit_equal(shared.tensor(fg.out), host.tensor(fg.out)));
    std::vector<float> y(d);
    shared.read(fg.out, y);
    CHECK(bit_equal(y, host.tensor(fg.out)));
    CHECK(emulated::copies == 0);  // the host touches shared memory in place
}

TEST_CASE("graph_session_space: attention over a shared KV cache equals the host's, across a reset",
          "[graph][session][space]") {
    const attention_weights aw;
    const auto ag = build_attention(aw);
    emulated::reset();
    session host{ag.g};
    session<emulated_shared> shared{ag.g};
    REQUIRE(host.state_bytes() > 0);
    // The cache started as junk; reset() at construction zeroed it.
    const auto& states = emulated::shared_allocs.at(1);
    const auto* bytes = static_cast<const unsigned char*>(states.p);
    CHECK(std::all_of(bytes, bytes + shared.state_bytes(), [](unsigned char c) { return c == 0; }));

    for (int sequence = 0; sequence < 2; ++sequence) {
        for (std::uint32_t pos = 0; pos < 5; ++pos) {
            const step s{static_cast<std::uint32_t>((7 * pos + 3) % 100), pos};
            REQUIRE(host.run(s));
            REQUIRE(shared.run(s));
            CHECK(bit_equal(shared.tensor(ag.out), host.tensor(ag.out)));
        }
        host.reset();
        shared.reset();
    }
}

TEST_CASE("graph_session_space: read and write take spans that overlap the tensor", "[graph][session][space]") {
    const ffn_weights w;
    const auto fg = build_ffn(w);
    const auto x = input(d, 3);
    session s{fg.g};
    s.write(fg.x, x);
    s.write(fg.x, s.tensor(fg.x));  // onto itself
    CHECK(bit_equal(s.tensor(fg.x), x));
    // The first three floats, read one float further on: a forward copy
    // would read what it has just written.
    s.read(fg.x, s.tensor(fg.x).subspan(1, 3));
    const std::span<const float> t = s.tensor(fg.x);
    CHECK(bit_equal(t.subspan(1, 3), std::span<const float>(x).first(3)));
    CHECK(bit_equal(t.subspan(4), std::span<const float>(x).subspan(4)));
    s.read(fg.x, {});  // empty spans copy nothing
    s.write(fg.x, {});
}

TEST_CASE("graph_session_space: a device session moves inputs and outputs by one copy each",
          "[graph][session][space]") {
    const ffn_weights w;
    const auto fg = build_ffn(w);
    emulated::reset();
    session<emulated_device> dev{fg.g};
    REQUIRE(emulated::device_allocs.size() == 2);
    const std::size_t after_construction = emulated::copies;
    const std::size_t bytes_before = emulated::bytes_copied;

    const auto x = input(d, 2);
    dev.write(fg.x, x);
    CHECK(emulated::copies == after_construction + 1);
    std::vector<float> back(d);
    dev.read(fg.x, back);
    CHECK(emulated::copies == after_construction + 2);
    CHECK(emulated::bytes_copied - bytes_before == 2 * d * sizeof(float));  // exactly the tensor, twice
    CHECK(bit_equal(back, x));

    // The bytes landed at the tensor's planned offset in the arena.
    const auto* arena = static_cast<const std::byte*>(emulated::device_allocs.at(0).p);
    const auto* at = reinterpret_cast<const float*>(arena + dev.memory().offset[fg.x]);
    CHECK(bit_equal(std::span<const float>(at, d), x));

    // A partial write touches only its floats.
    const std::vector<float> two{1.0f, 2.0f};
    dev.write(fg.x, two);
    dev.read(fg.x, back);
    CHECK(back[0] == 1.0f);
    CHECK(back[1] == 2.0f);
    CHECK(std::bit_cast<std::uint32_t>(back[2]) == std::bit_cast<std::uint32_t>(x[2]));
}

TEST_CASE("graph_session_space: a device session's reset zeroes its states", "[graph][session][space]") {
    const attention_weights aw;
    const auto ag = build_attention(aw);
    emulated::reset();
    session<emulated_device> dev{ag.g};
    REQUIRE(emulated::device_allocs.size() == 2);
    auto* states = static_cast<unsigned char*>(emulated::device_allocs.at(1).p);
    const std::size_t n = dev.state_bytes();
    REQUIRE(n > 0);
    // Zeroed at construction, from junk.
    CHECK(std::all_of(states, states + n, [](unsigned char c) { return c == 0; }));

    std::fill(states, states + n, emulated::junk);  // as a device run would leave them
    const std::size_t copied = emulated::bytes_copied;
    dev.reset();
    CHECK(std::all_of(states, states + n, [](unsigned char c) { return c == 0; }));
    CHECK(emulated::bytes_copied - copied == n);
}

TEST_CASE("graph_session_space: each allocation is freed once, also after a move", "[graph][session][space]") {
    const ffn_weights w;
    const auto fg = build_ffn(w);
    emulated::reset();
    {
        session<emulated_device> a{fg.g};
        session<emulated_device> b{std::move(a)};
        session<emulated_device> c{fg.g};
        c = std::move(b);  // c's own two blocks are freed here
        CHECK(emulated::frees == 2);
    }
    CHECK(emulated::device_allocs.size() == 4);
    CHECK(emulated::frees == 4);
}
