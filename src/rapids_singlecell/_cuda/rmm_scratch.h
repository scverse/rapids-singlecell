#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// Shared device scratch backed by a Python-supplied (CuPy) allocator, injected
// at import via _set_scratch_allocator (see register_scratch_allocator). Keeps
// temporaries on the caller's current device resource (RMM pool / UVM aware)
// without linking librmm's per-release-versioned C++ ABI.
void* rmm_allocate(size_t bytes, std::optional<cudaStream_t> stream = {});
// rmm_allocate, but nullptr where the allocator raises MemoryError.
void* rmm_try_allocate(size_t bytes, std::optional<cudaStream_t> stream = {});
void rmm_deallocate(void* ptr, size_t bytes);

// Register the _set_scratch_allocator binding on a module (call from
// NB_MODULE).
namespace nanobind {
class module_;
}
void register_scratch_allocator(nanobind::module_& m);

// fraction * cudaMemGetInfo free; never trial-probe a pool.
// Probing ratchets RMM pools and can starve cudaStreamCreate.
size_t rmm_available_device_bytes(double fraction);

// Allocation pool for temporary CUDA buffers; frees everything on scope exit.
struct RmmScratchPool {
    // Omit the stream for CuPy's current stream. A null CUDA stream is an
    // explicit request for the legacy default, which may be different.
    RmmScratchPool() = default;
    explicit RmmScratchPool(cudaStream_t stream) : stream(stream) {
    }

    struct Allocation {
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    std::vector<Allocation> bufs;

    ~RmmScratchPool() {
        for (Allocation alloc : bufs) {
            if (!alloc.ptr) continue;
            rmm_deallocate(alloc.ptr, alloc.bytes);
        }
    }

    // Carve the following alloc() calls (256-byte aligned) out of one
    // allocation of about `bytes`: with a non-pooled allocator every
    // allocation is a cudaMalloc and a device-syncing cudaFree (~0.1 ms,
    // serialized across GPUs). What no longer fits allocates on its own.
    void reserve(size_t bytes) {
        arena_left = 0;
        bytes += ARENA_SLACK;
        arena = alloc<char>(bytes);
        arena_left = bytes;
    }

    // reserve(), or false (nothing allocated) if the allocator is out of
    // memory.
    bool try_reserve(size_t bytes) {
        arena_left = 0;
        bytes += ARENA_SLACK;
        void* ptr = rmm_try_allocate(bytes, stream);
        if (!ptr) return false;
        bufs.push_back({ptr, bytes});
        arena = static_cast<char*>(ptr);
        arena_left = bytes;
        return true;
    }

    template <typename T>
    T* alloc(size_t count) {
        size_t bytes = size_of<T>(count);
        if (bytes <= arena_left) {
            T* ptr = reinterpret_cast<T*>(arena);
            size_t step = std::min(arena_left, (bytes + 255) / 256 * 256);
            arena += step;
            arena_left -= step;
            return ptr;
        }
        void* ptr = rmm_allocate(bytes, stream);
        bufs.push_back({ptr, bytes});
        return static_cast<T*>(ptr);
    }

    // Arrays freed together, from one allocation: alloc_all(a, n_a, b, n_b,
    // ...) points T* a, b, ... at n_a, n_b, ... values, each 256-byte aligned
    // as by cudaMalloc.
    template <typename... Arrays>
    void alloc_all(Arrays&&... arrays) {
        char* base = alloc<char>(carve(nullptr, 0, arrays...));
        carve(base, 0, arrays...);
    }

   private:
    std::optional<cudaStream_t> stream;
    static constexpr size_t ARENA_SLACK =
        64 * 1024;  // carved arrays' alignment
    char* arena = nullptr;
    size_t arena_left = 0;

    template <typename T>
    static size_t size_of(size_t count) {
        if (count == 0) count = 1;
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::runtime_error("RMM scratch allocation size overflow");
        }
        return count * sizeof(T);
    }
    static size_t carve(char*, size_t end) {
        return end;
    }
    template <typename T, typename... Rest>
    static size_t carve(char* base, size_t end, T*& array, size_t count,
                        Rest&... rest) {
        end = (end + 255) / 256 * 256;
        if (base) array = reinterpret_cast<T*>(base + end);
        return carve(base, end + size_of<T>(count), rest...);
    }
};

// Single RAII RMM device buffer (frees on scope exit).
struct ScopedCudaBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit ScopedCudaBuffer(size_t requested_bytes) {
        bytes = requested_bytes == 0 ? 1 : requested_bytes;
        ptr = rmm_allocate(bytes);
    }

    ~ScopedCudaBuffer() {
        if (!ptr) return;
        rmm_deallocate(ptr, bytes);
    }

    void* data() {
        return ptr;
    }

    ScopedCudaBuffer(const ScopedCudaBuffer&) = delete;
    ScopedCudaBuffer& operator=(const ScopedCudaBuffer&) = delete;
};
