#pragma once
// A test runtime for MTL5's device memory kinds, after MTL5's own
// tests/unit/detail/emulated_runtime.hpp. Hosted CI runners have no GPU, so a
// session's memory spaces are tested against a runtime whose "device" memory
// is host memory underneath. memory_space::device<emulated> still declares no
// host access, so every compile-time rule applies as on a real device; the
// tests read device memory only through the allocations recorded here, never
// through the session.
//
// Device and shared allocations are filled with a junk byte, not zeroed, so
// a test sees whether the session initializes what it relies on.

#include <mtl/memory/memory_space.hpp>

#include <cstddef>
#include <cstring>
#include <vector>

namespace synapse_test {

struct emulated {
    static constexpr const char* name = "emulated";
    template <typename T>
    static constexpr bool supports = true;

    static constexpr unsigned char junk = 0xA5;

    struct allocation {
        void* p;
        std::size_t bytes;
    };
    static inline std::vector<allocation> device_allocs, shared_allocs;
    static inline std::size_t copies = 0, bytes_copied = 0, frees = 0;

    static void reset() {
        device_allocs.clear();
        shared_allocs.clear();
        copies = bytes_copied = frees = 0;
    }

    static void copy_bytes(void* dst, const void* src, std::size_t bytes) {
        ++copies;
        bytes_copied += bytes;
        std::memcpy(dst, src, bytes);
    }

    template <typename T>
    [[nodiscard]] static T* allocate_device(std::size_t n) {
        T* p = mtl::memory_space::host::allocate<T>(n);
        std::memset(static_cast<void*>(p), junk, n * sizeof(T));
        device_allocs.push_back({p, n * sizeof(T)});
        return p;
    }
    template <typename T>
    static void deallocate_device(T* p, std::size_t n) noexcept {
        ++frees;
        mtl::memory_space::host::deallocate<T>(p, n);
    }
    template <typename T>
    [[nodiscard]] static T* allocate_shared(std::size_t n) {
        T* p = mtl::memory_space::host::allocate<T>(n);
        std::memset(static_cast<void*>(p), junk, n * sizeof(T));
        shared_allocs.push_back({p, n * sizeof(T)});
        return p;
    }
    template <typename T>
    static void deallocate_shared(T* p, std::size_t n) noexcept {
        ++frees;
        mtl::memory_space::host::deallocate<T>(p, n);
    }
};

using emulated_device = mtl::memory_space::device<emulated>;
using emulated_shared = mtl::memory_space::shared<emulated>;

}  // namespace synapse_test
