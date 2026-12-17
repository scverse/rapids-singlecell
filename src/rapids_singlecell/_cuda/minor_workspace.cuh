#pragma once

#include <atomic>

// Each module has one small device workspace. The lease lasts through
// stream synchronization. Larger or concurrent requests use the caller's
// allocator and run exactly the same kernels.
namespace {
std::atomic_flag minor_in_use = ATOMIC_FLAG_INIT;

template <class T>
struct MinorWorkspace {
    RmmScratchPool pool;
    T* data;
    bool shared = false;
    template <size_t N>
    MinorWorkspace(const T (&storage)[N], size_t count, cudaStream_t stream)
        : pool(stream) {
        if (count <= N) {
            cuda_check(
                cudaGetSymbolAddress(reinterpret_cast<void**>(&data), storage),
                "locate minor workspace");
            shared = !minor_in_use.test_and_set();
        }
        if (!shared) data = pool.alloc<T>(count);
    }
    MinorWorkspace(const MinorWorkspace&) = delete;
    ~MinorWorkspace() {
        if (shared) minor_in_use.clear();
    }
};
}  // namespace
