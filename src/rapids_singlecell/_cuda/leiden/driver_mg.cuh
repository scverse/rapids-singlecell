#pragma once

// rapids-singlecell's multi-GPU entry point (`leiden_mg`):
// - Persistent worker thread pool (1 thread per GPU) cached in MgResourcePool.
// - Dedicated compute / copy / aux streams, cached events, host-mapped pinned
//   mover-count polling slots, and lazy double-buffered async pinned staging
//   for non-P2P links (zero cudaStreamSynchronize).
// - PeerRingExchange: direct bidirectional P2P for P = 2, contention-free
//   Ring allgather / reduce-scatter+allgather + binomial tree bcast for P > 2
//   (no kMaxParts cap).
// - Optional runtime-loaded NcclExchange via dlopen("libnccl.so.2") with zero
//   hard link in CMakeLists.txt and graceful fallback to PeerRingExchange.

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "partition.cuh"

namespace leiden {

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// ============================================================================
// Persistent worker thread pool (1 thread per local partition, bound to GPU)
// ============================================================================
class PartThreadPool {
   public:
    explicit PartThreadPool(const std::vector<int>& devices) : dev_(devices) {
        const std::size_t n = dev_.size();
        if (n <= 1) return;
        workers_.reserve(n - 1);
        try {
            for (std::size_t i = 1; i < n; ++i) {
                workers_.emplace_back(
                    [this, i]() { worker_loop(static_cast<int>(i)); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~PartThreadPool() noexcept {
        stop();
    }

    void stop() noexcept {
        if (workers_.empty()) return;
        try {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_seq_cst);
                epoch_.fetch_add(1, std::memory_order_seq_cst);
            }
            cv_.notify_all();
            for (auto& t : workers_)
                if (t.joinable()) t.join();
            workers_.clear();
        } catch (...) {
            // Best-effort shutdown in noexcept context.
        }
    }

    void run(const std::function<void(int)>& fn) {
        const int n = static_cast<int>(dev_.size());
        if (n <= 0) return;
        if (n == 1) {
            fn(0);
            return;
        }
        fn_ = &fn;
        first_err_ = nullptr;
        pending_.store(n - 1, std::memory_order_release);
        const std::uint64_t next_epoch =
            epoch_.load(std::memory_order_relaxed) + 1;
        // Dekker seq_cst handshake: fast atomic wake (~0.5 us) for spinning
        // workers, guaranteed lock+notify if any worker is parked in cv_.
        epoch_.store(next_epoch, std::memory_order_seq_cst);
        if (parked_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        // Main thread runs rank 0 immediately!
        try {
            fn(0);
        } catch (const PeerFaultAbort&) {
            // Another rank already faulted and triggered abort; let its error
            // surface cleanly.
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!first_err_) first_err_ = std::current_exception();
        }
        // Wait for all workers to finish this epoch (spin with pause first so
        // we never surrender our OS timeslice on a 1-2 us async kernel launch).
        for (int spin = 0; pending_.load(std::memory_order_acquire) > 0;
             ++spin) {
            if (spin < 4096) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
        fn_ = nullptr;
        std::exception_ptr err = std::move(first_err_);
        first_err_ = nullptr;
        if (err) std::rethrow_exception(err);
    }

    PartThreadPool(const PartThreadPool&) = delete;
    PartThreadPool& operator=(const PartThreadPool&) = delete;

   private:
    void worker_loop(int idx) {
        cudaSetDevice(dev_[static_cast<std::size_t>(idx)]);
        std::uint64_t seen = 0;
        while (true) {
            // Brief spin (~150 us) with pause for ultra-low latency between
            // sub-rounds, then park on cv_ to avoid idle CPU burn between
            // calls.
            bool got_work = false;
            for (int spin = 0; spin < 8192; ++spin) {
                if (stop_.load(std::memory_order_acquire) ||
                    epoch_.load(std::memory_order_acquire) != seen) {
                    got_work = true;
                    break;
                }
                cpu_pause();
            }
            if (!got_work) {
                std::unique_lock<std::mutex> lk(mu_);
                parked_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_seq_cst) ||
                           epoch_.load(std::memory_order_seq_cst) != seen;
                });
                parked_.fetch_sub(1, std::memory_order_relaxed);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = epoch_.load(std::memory_order_acquire);
            try {
                (*fn_)(idx);
            } catch (const PeerFaultAbort&) {
                // Originating rank's error will surface via main_err /
                // first_err_.
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu_);
                if (!first_err_) first_err_ = std::current_exception();
            }
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::vector<int> dev_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex err_mu_;
    std::exception_ptr first_err_ = nullptr;
    const std::function<void(int)>* fn_ = nullptr;
    std::atomic<std::uint64_t> epoch_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> parked_{0};
    std::atomic<bool> stop_{false};
};

// ============================================================================
// Runtime dlopen("libnccl.so.2") loader (zero hard link in CMakeLists.txt)
// ============================================================================
struct NcclApi {
    using Comm = void*;
    static constexpr int kSuccess = 0;
    static constexpr int kUnhandledCudaError = 1;
    static constexpr int kSystemError = 2;
    static constexpr int kInProgress = 7;
    static constexpr int kSum = 0;
    static constexpr int kUint8 = 1;
    static constexpr int kUint32 = 3;
    static constexpr int kInt64 = 4;

    using FnCommInitAll = int (*)(Comm*, int, const int*);
    using FnCommDestroy = int (*)(Comm);
    using FnCommAbort = int (*)(Comm);
    using FnCommGetAsyncError = int (*)(Comm, int*);
    using FnGetErrorString = const char* (*)(int);
    using FnGetLastError = const char* (*)(Comm);
    using FnGroupStart = int (*)();
    using FnGroupEnd = int (*)();
    using FnAllReduce = int (*)(const void*, void*, std::size_t, int, int, Comm,
                                cudaStream_t);
    using FnAllGather = int (*)(const void*, void*, std::size_t, int, Comm,
                                cudaStream_t);
    using FnBroadcast = int (*)(const void*, void*, std::size_t, int, int, Comm,
                                cudaStream_t);
    using FnSend = int (*)(const void*, std::size_t, int, int, Comm,
                           cudaStream_t);
    using FnRecv = int (*)(void*, std::size_t, int, int, Comm, cudaStream_t);

    void* handle = nullptr;
    std::atomic<bool> loaded{false};
    FnCommInitAll comm_init_all = nullptr;
    FnCommDestroy comm_destroy = nullptr;
    FnCommAbort comm_abort = nullptr;
    FnCommGetAsyncError comm_get_async_error = nullptr;
    FnGetErrorString get_error_string = nullptr;
    FnGetLastError get_last_error = nullptr;
    FnGroupStart group_start = nullptr;
    FnGroupEnd group_end = nullptr;
    FnAllReduce all_reduce = nullptr;
    FnAllGather all_gather = nullptr;
    FnBroadcast broadcast = nullptr;
    FnSend send = nullptr;
    FnRecv recv = nullptr;

    static void set_hint_path(const std::string& path) {
        std::lock_guard<std::mutex> lk(hint_mutex());
        hint_path_storage() = path;
    }

    static std::string get_hint_path() {
        std::lock_guard<std::mutex> lk(hint_mutex());
        return hint_path_storage();
    }

    static NcclApi& instance() {
        static NcclApi api;
        api.try_load();
        return api;
    }

    void try_load() {
        if (loaded.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (loaded.load(std::memory_order_relaxed)) return;
        const std::string hint = get_hint_path();
        const char* candidates[2] = {
            "libnccl.so.2",
            hint.empty() ? nullptr : hint.c_str(),
        };
        for (const char* path : candidates) {
            if (!path) continue;
            void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            auto sym = [&](const char* name) -> void* {
                return dlsym(h, name);
            };
            auto c_init =
                reinterpret_cast<FnCommInitAll>(sym("ncclCommInitAll"));
            auto c_dest =
                reinterpret_cast<FnCommDestroy>(sym("ncclCommDestroy"));
            auto c_abort = reinterpret_cast<FnCommAbort>(sym("ncclCommAbort"));
            auto c_async = reinterpret_cast<FnCommGetAsyncError>(
                sym("ncclCommGetAsyncError"));
            auto c_err =
                reinterpret_cast<FnGetErrorString>(sym("ncclGetErrorString"));
            auto c_last =
                reinterpret_cast<FnGetLastError>(sym("ncclGetLastError"));
            auto c_gs = reinterpret_cast<FnGroupStart>(sym("ncclGroupStart"));
            auto c_ge = reinterpret_cast<FnGroupEnd>(sym("ncclGroupEnd"));
            auto c_ar = reinterpret_cast<FnAllReduce>(sym("ncclAllReduce"));
            auto c_ag = reinterpret_cast<FnAllGather>(sym("ncclAllGather"));
            auto c_bc = reinterpret_cast<FnBroadcast>(sym("ncclBroadcast"));
            auto c_sd = reinterpret_cast<FnSend>(sym("ncclSend"));
            auto c_rv = reinterpret_cast<FnRecv>(sym("ncclRecv"));
            if (c_init && c_dest && c_err && c_gs && c_ge && c_ar && c_ag &&
                c_bc && c_sd && c_rv) {
                handle = h;
                comm_init_all = c_init;
                comm_destroy = c_dest;
                comm_abort = c_abort;
                comm_get_async_error = c_async;
                get_error_string = c_err;
                get_last_error = c_last;
                group_start = c_gs;
                group_end = c_ge;
                all_reduce = c_ar;
                all_gather = c_ag;
                broadcast = c_bc;
                send = c_sd;
                recv = c_rv;
                loaded.store(true, std::memory_order_release);
                return;
            }
            dlclose(h);
        }
    }

    static bool is_ascii_alpha(unsigned char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }

    static bool contains_icase(const char* hay, const char* needle,
                               bool word_boundary = false) noexcept {
        if (!hay || !needle || !needle[0]) return false;
        for (const char* p = hay; *p; ++p) {
            if (word_boundary && p != hay &&
                is_ascii_alpha(static_cast<unsigned char>(*(p - 1)))) {
                continue;
            }
            const char* a = p;
            const char* b = needle;
            while (*a && *b) {
                unsigned char ca = static_cast<unsigned char>(*a);
                unsigned char cb = static_cast<unsigned char>(*b);
                if (ca >= 'A' && ca <= 'Z')
                    ca = static_cast<unsigned char>(ca - 'A' + 'a');
                if (cb >= 'A' && cb <= 'Z')
                    cb = static_cast<unsigned char>(cb - 'A' + 'a');
                if (ca != cb) break;
                ++a;
                ++b;
            }
            if (!*b) {
                if (!word_boundary || !*a ||
                    !is_ascii_alpha(static_cast<unsigned char>(*a))) {
                    return true;
                }
            }
        }
        return false;
    }

    static bool msg_indicates_oom(const char* msg) noexcept {
        if (!msg || !msg[0]) return false;
        return contains_icase(msg, "out of memory") ||
               contains_icase(msg, "cudaerrormemoryallocation") ||
               contains_icase(msg, "memory allocation") ||
               contains_icase(msg, "allocation") ||
               contains_icase(msg, "failed to malloc") ||
               contains_icase(msg, "failed to allocate") ||
               contains_icase(msg, "failed to cuda malloc") ||
               contains_icase(msg, "failed to cuda host alloc") ||
               contains_icase(msg, "failed to cuda calloc") ||
               contains_icase(msg, "failed to calloc") ||
               contains_icase(msg, "failed to realloc") ||
               contains_icase(msg, "cuda host alloc") ||
               contains_icase(msg, "cuda calloc") ||
               contains_icase(msg, "failed to mmap") ||
               contains_icase(msg, "cannot allocate") ||
               contains_icase(msg, "enomem") ||
               contains_icase(msg, "oom", /*word_boundary=*/true);
    }

    bool detect_oom(const std::vector<int>* devs = nullptr,
                    const std::vector<Comm>* comms = nullptr,
                    std::string* last_err_out = nullptr) const noexcept {
        bool oom = false;
        const cudaError_t cur_err = cudaGetLastError();
        if (cur_err == cudaErrorMemoryAllocation) oom = true;
        if (devs && !devs->empty()) {
            RestoreDevice restore(/*strict=*/false);
            for (int d : *devs) {
                if (cudaSetDevice(d) == cudaSuccess &&
                    cudaGetLastError() == cudaErrorMemoryAllocation) {
                    oom = true;
                }
            }
        }
        if (get_last_error && comms) {
            for (Comm c : *comms) {
                if (!c) continue;
                const char* le = get_last_error(c);
                if (le && le[0]) {
                    if (last_err_out && last_err_out->empty()) {
                        try {
                            *last_err_out = le;
                        } catch (...) {
                        }
                    }
                    if (msg_indicates_oom(le)) oom = true;
                }
            }
        }
        if (get_last_error) {
            const char* le = get_last_error(nullptr);
            if (le && le[0]) {
                if (last_err_out && last_err_out->empty()) {
                    try {
                        *last_err_out = le;
                    } catch (...) {
                    }
                }
                if (msg_indicates_oom(le)) oom = true;
            }
        }
        return oom;
    }

    int wait_in_progress(
        const std::vector<Comm>& comms,
        const std::atomic<bool>* fault_flag = nullptr) const noexcept {
        if (!comm_get_async_error || comms.empty()) return kInProgress;
        for (int spin = 0;; ++spin) {
            if (fault_flag && fault_flag->load(std::memory_order_acquire))
                return kSystemError;
            bool pending = false;
            for (Comm c : comms) {
                if (!c) return kInProgress;
                int async_err = kSuccess;
                const int qres = comm_get_async_error(c, &async_err);
                if (qres != kSuccess) return qres;
                if (async_err == kInProgress) {
                    pending = true;
                } else if (async_err != kSuccess) {
                    return async_err;
                }
            }
            if (!pending) return kSuccess;
            if (spin < 64) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
    }

    [[noreturn]] void throw_error(int res, const char* what, bool oom,
                                  const std::string& detail = {}) const {
        const char* msg =
            get_error_string ? get_error_string(res) : "unknown NCCL error";
        if (!oom && (msg_indicates_oom(msg) ||
                     (!detail.empty() && msg_indicates_oom(detail.c_str())))) {
            oom = true;
        }
        std::string full = std::string(what) + ": " + msg;
        if (!detail.empty() && full.find(detail) == std::string::npos) {
            full += ": " + detail;
        }
        if (oom && full.find("out of memory") == std::string::npos)
            full += " (out of memory)";
        throw std::runtime_error(full);
    }

    void check(int res, const char* what,
               const std::vector<int>* devs = nullptr,
               const std::vector<Comm>* comms = nullptr,
               void (*abort_fn)(void*) noexcept = nullptr,
               void* abort_ctx = nullptr) const {
        if (res == kInProgress && comms && !comms->empty()) {
            res = wait_in_progress(*comms);
        }
        if (res != kSuccess) {
            std::string detail;
            const bool oom = detect_oom(devs, comms, &detail);
            if (abort_fn) abort_fn(abort_ctx);
            throw_error(res, what, oom, detail);
        }
    }

   private:
    static std::mutex& hint_mutex() {
        static std::mutex m;
        return m;
    }
    static std::string& hint_path_storage() {
        static std::string path;
        return path;
    }
    std::mutex mu_;
};

// ============================================================================
// Cached per-device-list multi-GPU resources (streams, events, poll, NCCL,
// pool)
// ============================================================================
struct PartResources {
    static constexpr std::size_t kStageChunk = std::size_t{4}
                                               << 20;  // 4 MiB x2
    std::vector<int> dev;
    std::vector<cudaStream_t> s;       // compute streams
    std::vector<cudaStream_t> copy_s;  // dedicated copy streams
    std::vector<cudaStream_t> aux_s;   // auxiliary overlap streams (Ap OR)
    std::vector<cudaEvent_t> ev;
    std::vector<cudaEvent_t> ev_copy;
    std::vector<cudaEvent_t> ev_aux;
    std::vector<cudaEvent_t> ev_aux_in;
    void* pinned = nullptr;
    PollSlot* h_poll = nullptr;
    std::vector<u64*> d_poll;
    u32 poll_gen = 0;

    // Lazy double-buffered async pinned staging per receiver (for !peer).
    void* stage_base = nullptr;
    std::vector<cudaEvent_t> ev_d2h;  // [2 * P]
    std::vector<cudaEvent_t> ev_h2d;  // [2 * P]

    // Lazy cached NCCL communicators (for distinct-device cliques, P >= 2).
    std::vector<NcclApi::Comm> nccl_comms;
    std::vector<std::size_t> nccl_vram;
    std::mutex nccl_mu;
    std::atomic<bool> peer_faulted{false};
    std::atomic<int> nccl_aborted_err{NcclApi::kSuccess};
    std::atomic<bool> nccl_aborted_oom{false};
    std::string nccl_aborted_detail;
    bool released = false;

    std::unique_ptr<PartThreadPool> pool;

    explicit PartResources(const std::vector<int>& devices) : dev(devices) {
        const std::size_t n = dev.size();
        s.assign(n, nullptr);
        copy_s.assign(n, nullptr);
        aux_s.assign(n, nullptr);
        ev.assign(n, nullptr);
        ev_copy.assign(n, nullptr);
        ev_aux.assign(n, nullptr);
        ev_aux_in.assign(n, nullptr);
        d_poll.assign(n, nullptr);
        try {
            for (std::size_t i = 0; i < n; ++i) {
                cuda_check(cudaSetDevice(dev[i]), "leiden: cudaSetDevice");
                cuda_check(
                    cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking),
                    "leiden: partition stream");
                cuda_check(cudaStreamCreateWithFlags(&copy_s[i],
                                                     cudaStreamNonBlocking),
                           "leiden: copy stream");
                cuda_check(
                    cudaStreamCreateWithFlags(&aux_s[i], cudaStreamNonBlocking),
                    "leiden: aux stream");
                cuda_check(
                    cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming),
                    "leiden: exchange event");
                cuda_check(cudaEventCreateWithFlags(&ev_copy[i],
                                                    cudaEventDisableTiming),
                           "leiden: copy event");
                cuda_check(cudaEventCreateWithFlags(&ev_aux[i],
                                                    cudaEventDisableTiming),
                           "leiden: aux event");
                cuda_check(cudaEventCreateWithFlags(&ev_aux_in[i],
                                                    cudaEventDisableTiming),
                           "leiden: aux_in event");
            }
            cuda_check(cudaMallocHost(&pinned, n * kPinnedBytes),
                       "leiden: pinned readback buffer");
            // Host-mapped pinned polling slots (graceful fallback if
            // unavailable).
            bool can_map = true;
            for (std::size_t i = 0; i < n; ++i) {
                int v = 0;
                if (cudaDeviceGetAttribute(&v, cudaDevAttrCanMapHostMemory,
                                           dev[i]) != cudaSuccess ||
                    v == 0) {
                    can_map = false;
                    break;
                }
            }
            if (can_map &&
                cudaHostAlloc(&h_poll, n * sizeof(PollSlot),
                              cudaHostAllocMapped | cudaHostAllocPortable) ==
                    cudaSuccess) {
                for (std::size_t i = 0; i < n; ++i) {
                    __atomic_store_n(&h_poll[i].value, 0ull, __ATOMIC_RELAXED);
                    cuda_check(cudaSetDevice(dev[i]), "leiden: cudaSetDevice");
                    u64* dp = nullptr;
                    if (cudaHostGetDevicePointer(
                            &dp, const_cast<u64*>(&h_poll[i].value), 0) ==
                        cudaSuccess) {
                        d_poll[i] = dp;
                    } else {
                        cudaGetLastError();
                        can_map = false;
                        break;
                    }
                }
                if (!can_map) {
                    cudaFreeHost(h_poll);
                    h_poll = nullptr;
                    d_poll.assign(n, nullptr);
                }
            } else {
                cudaGetLastError();
                h_poll = nullptr;
            }
            pool = std::make_unique<PartThreadPool>(dev);
        } catch (...) {
            release();
            throw;
        }
    }

    void ensure_stage() {
        if (stage_base) return;
        const std::size_t n = dev.size();
        cuda_check(cudaMallocHost(&stage_base, 2 * n * kStageChunk),
                   "leiden: exchange staging buffer");
        ev_d2h.assign(2 * n, nullptr);
        ev_h2d.assign(2 * n, nullptr);
        for (std::size_t i = 0; i < n; ++i) {
            cuda_check(cudaSetDevice(dev[i]), "leiden: cudaSetDevice");
            for (int sl = 0; sl < 2; ++sl) {
                cuda_check(cudaEventCreateWithFlags(&ev_d2h[2 * i + sl],
                                                    cudaEventDisableTiming),
                           "leiden: stage d2h event");
                cuda_check(cudaEventCreateWithFlags(&ev_h2d[2 * i + sl],
                                                    cudaEventDisableTiming),
                           "leiden: stage h2d event");
            }
        }
    }

    void* stage_buf(int dst, int slot) const {
        return static_cast<char*>(stage_base) +
               static_cast<std::size_t>(2 * dst + slot) * kStageChunk;
    }

    bool distinct_devices() const {
        std::set<int> uniq(dev.begin(), dev.end());
        return uniq.size() == dev.size();
    }

    bool has_multiple_physical_devices() const {
        for (std::size_t i = 1; i < dev.size(); ++i)
            if (dev[i] != dev[0]) return true;
        return false;
    }

    bool has_nccl() noexcept {
        std::lock_guard<std::mutex> lk(nccl_mu);
        return !nccl_comms.empty();
    }

    bool ensure_nccl(bool required = false) {
        std::lock_guard<std::mutex> lk(nccl_mu);
        if (!nccl_comms.empty()) return true;
        if (dev.size() < 2 || !distinct_devices()) return false;
        NcclApi& api = NcclApi::instance();
        if (!api.loaded.load(std::memory_order_acquire)) {
            if (required) {
                throw std::runtime_error(
                    "leiden_mg: RSC_LEIDEN_MG_BACKEND=nccl requested, but "
                    "libnccl.so.2 could not be loaded");
            }
            return false;
        }
        std::vector<NcclApi::Comm> comms(dev.size(), nullptr);
        std::vector<std::size_t> free_before(dev.size(), 0);
        nccl_vram.assign(dev.size(), 0);
        int res = NcclApi::kSuccess;
        {
            RestoreDevice restore(/*strict=*/false);
            for (std::size_t i = 0; i < dev.size(); ++i) {
                std::size_t fb = 0, tb = 0;
                if (cudaSetDevice(dev[i]) == cudaSuccess &&
                    cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                    free_before[i] = fb;
                }
            }
            res = api.comm_init_all(comms.data(), static_cast<int>(dev.size()),
                                    dev.data());
            if (res == NcclApi::kInProgress) {
                res = api.wait_in_progress(comms);
            }
        }
        if (res != NcclApi::kSuccess) {
            std::string detail;
            const bool oom = api.detect_oom(&dev, &comms, &detail);
            {
                RestoreDevice restore(/*strict=*/false);
                for (std::size_t i = 0; i < comms.size(); ++i) {
                    if (comms[i]) {
                        cudaSetDevice(dev[i]);
                        if (api.comm_abort) {
                            api.comm_abort(comms[i]);
                        } else if (api.comm_destroy) {
                            api.comm_destroy(comms[i]);
                        }
                        comms[i] = nullptr;
                    }
                }
            }
            comms.clear();
            nccl_vram.clear();
            if (required) {
                api.throw_error(res, "leiden_mg: ncclCommInitAll", oom, detail);
            }
            cudaGetLastError();
            return false;
        }
        // Adopt communicators immediately via noexcept move (zero throwing
        // allocations after ncclCommInitAll succeeds).
        nccl_comms = std::move(comms);
        peer_faulted.store(false, std::memory_order_release);
        nccl_aborted_err.store(NcclApi::kSuccess, std::memory_order_relaxed);
        nccl_aborted_oom.store(false, std::memory_order_relaxed);
        nccl_aborted_detail.clear();
        {
            RestoreDevice restore(/*strict=*/false);
            for (std::size_t i = 0; i < dev.size(); ++i) {
                std::size_t fa = 0, tb = 0;
                if (cudaSetDevice(dev[i]) == cudaSuccess &&
                    cudaMemGetInfo(&fa, &tb) == cudaSuccess &&
                    free_before[i] > fa) {
                    nccl_vram[i] = free_before[i] - fa;
                }
            }
        }
        return true;
    }

    int poll_nccl_async_error_locked() noexcept {
        if (nccl_comms.empty()) return NcclApi::kSuccess;
        NcclApi& api = NcclApi::instance();
        if (!api.loaded.load(std::memory_order_acquire) ||
            !api.comm_get_async_error) {
            return NcclApi::kSuccess;
        }
        for (std::size_t i = 0; i < nccl_comms.size(); ++i) {
            if (!nccl_comms[i]) continue;
            int async_err = NcclApi::kSuccess;
            const int qres =
                api.comm_get_async_error(nccl_comms[i], &async_err);
            if (qres != NcclApi::kSuccess) return qres;
            if (async_err != NcclApi::kSuccess &&
                async_err != NcclApi::kInProgress) {
                return async_err;
            }
        }
        return NcclApi::kSuccess;
    }

    bool abort_nccl_locked() noexcept {
        bool all_aborted = true;
        if (!nccl_comms.empty()) {
            RestoreDevice restore(/*strict=*/false);
            NcclApi& api = NcclApi::instance();
            if (api.loaded.load(std::memory_order_acquire)) {
                for (std::size_t i = 0; i < nccl_comms.size(); ++i) {
                    if (nccl_comms[i]) {
                        cudaSetDevice(dev[i]);
                        if (api.comm_abort) {
                            if (api.comm_abort(nccl_comms[i]) !=
                                NcclApi::kSuccess)
                                all_aborted = false;
                        } else {
                            all_aborted = false;
                            if (api.comm_destroy)
                                api.comm_destroy(nccl_comms[i]);
                        }
                        nccl_comms[i] = nullptr;
                    }
                }
            } else {
                all_aborted = false;
            }
            nccl_comms.clear();
            nccl_vram.clear();
        }
        return all_aborted;
    }

    bool abort_nccl() noexcept {
        std::lock_guard<std::mutex> lk(nccl_mu);
        return abort_nccl_locked();
    }

    void abort_on_peer_fault() noexcept {
        peer_faulted.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(nccl_mu);
        (void)abort_nccl_locked();
    }

    std::vector<NcclApi::Comm> snapshot_nccl_comms() {
        std::lock_guard<std::mutex> lk(nccl_mu);
        return nccl_comms;
    }

    void destroy_nccl() noexcept {
        std::lock_guard<std::mutex> lk(nccl_mu);
        if (nccl_comms.empty()) return;
        RestoreDevice restore(/*strict=*/false);
        NcclApi& api = NcclApi::instance();
        if (api.loaded.load(std::memory_order_acquire) && api.comm_destroy) {
            for (std::size_t i = 0; i < nccl_comms.size(); ++i) {
                if (nccl_comms[i]) {
                    cudaSetDevice(dev[i]);
                    api.comm_destroy(nccl_comms[i]);
                    nccl_comms[i] = nullptr;
                }
            }
        }
        nccl_comms.clear();
        nccl_vram.clear();
    }

    // Thread-safe async error check: inspects CUDA + ncclGetLastError BEFORE
    // abort_nccl() destroys communicators so OOM causes are never lost.
    bool check_and_abort_nccl(int* err_out = nullptr, bool* oom_out = nullptr,
                              std::string* detail_out = nullptr) noexcept {
        std::lock_guard<std::mutex> lk(nccl_mu);
        const int prev = nccl_aborted_err.load(std::memory_order_acquire);
        if (prev != NcclApi::kSuccess) {
            if (err_out) *err_out = prev;
            if (oom_out)
                *oom_out = nccl_aborted_oom.load(std::memory_order_acquire);
            if (detail_out) {
                try {
                    *detail_out = nccl_aborted_detail;
                } catch (...) {
                }
            }
            return true;
        }
        const int async_err = poll_nccl_async_error_locked();
        if (async_err == NcclApi::kSuccess) return false;
        std::string detail;
        const bool oom =
            NcclApi::instance().detect_oom(&dev, &nccl_comms, &detail);
        nccl_aborted_oom.store(oom, std::memory_order_relaxed);
        try {
            nccl_aborted_detail = detail;
        } catch (...) {
        }
        nccl_aborted_err.store(async_err, std::memory_order_release);
        (void)abort_nccl_locked();
        if (err_out) *err_out = async_err;
        if (oom_out) *oom_out = oom;
        if (detail_out) {
            try {
                *detail_out = detail;
            } catch (...) {
            }
        }
        return true;
    }

    cudaError_t synchronize(int* nccl_err_out = nullptr,
                            bool* oom_out = nullptr,
                            std::string* detail_out = nullptr) noexcept {
        if (nccl_err_out) *nccl_err_out = NcclApi::kSuccess;
        if (oom_out) *oom_out = false;
        if (detail_out) detail_out->clear();
        RestoreDevice restore(/*strict=*/false);
        cudaError_t first_err = cudaSuccess;
        auto record = [&](cudaError_t err) {
            if (first_err == cudaSuccess && err != cudaSuccess) first_err = err;
        };
        int observed_nccl_err = NcclApi::kSuccess;
        bool completed = false;
        if (has_nccl()) {
            NcclApi& api = NcclApi::instance();
            const bool can_poll = api.loaded.load(std::memory_order_acquire) &&
                                  api.comm_get_async_error != nullptr;
            if (can_poll) {
                for (int spin = 0;; ++spin) {
                    bool pending = false;
                    for (std::size_t i = 0; i < dev.size(); ++i) {
                        const cudaError_t dev_err = cudaSetDevice(dev[i]);
                        if (dev_err != cudaSuccess) {
                            record(dev_err);
                            continue;
                        }
                        auto query_st = [&](cudaStream_t st) {
                            if (!st) return;
                            const cudaError_t q = cudaStreamQuery(st);
                            if (q == cudaErrorNotReady) {
                                pending = true;
                            } else if (q != cudaSuccess) {
                                record(q);
                            }
                        };
                        query_st(s[i]);
                        query_st(copy_s[i]);
                        query_st(aux_s[i]);
                    }
                    int async_err = NcclApi::kSuccess;
                    bool async_oom = false;
                    std::string async_detail;
                    if (check_and_abort_nccl(&async_err, &async_oom,
                                             &async_detail)) {
                        observed_nccl_err = async_err;
                        if (nccl_err_out) *nccl_err_out = async_err;
                        if (oom_out) *oom_out = async_oom;
                        if (detail_out) {
                            try {
                                *detail_out = std::move(async_detail);
                            } catch (...) {
                            }
                        }
                        break;
                    }
                    if (!pending || first_err != cudaSuccess) {
                        if (!pending && first_err == cudaSuccess &&
                            observed_nccl_err == NcclApi::kSuccess) {
                            completed = true;
                        }
                        break;
                    }
                    if (spin < 64) {
                        cpu_relax();
                    } else {
                        std::this_thread::yield();
                    }
                }
                if (completed) return cudaSuccess;
            }
        }
        if (first_err != cudaSuccess && has_nccl()) {
            (void)abort_nccl();
        }
        for (std::size_t i = 0; i < dev.size(); ++i) {
            const cudaError_t dev_err = cudaSetDevice(dev[i]);
            record(dev_err);
            if (dev_err != cudaSuccess) {
                if (has_nccl()) (void)abort_nccl();
                continue;
            }
            auto sync_st = [&](cudaStream_t st) {
                if (!st) return;
                const cudaError_t err = cudaStreamSynchronize(st);
                if (err != cudaSuccess) {
                    record(err);
                    if (has_nccl()) (void)abort_nccl();
                }
            };
            sync_st(s[i]);
            sync_st(copy_s[i]);
            sync_st(aux_s[i]);
        }
        return first_err;
    }

    void abort_and_sync() noexcept {
        if (has_nccl()) (void)abort_nccl();
        (void)synchronize();
    }

    ~PartResources() noexcept {
        release(/*aborted=*/false);
    }

    void release(bool aborted = false) noexcept {
        if (released) return;
        released = true;
        RestoreDevice restore(/*strict=*/false);
        if (pool) {
            pool->stop();
            pool.reset();
        }
        if (aborted && has_nccl()) {
            // Abort NCCL communicators first so pending collectives unblock,
            // then drain all non-NCCL work on every stream before teardown.
            (void)abort_nccl();
        }
        int nccl_err = NcclApi::kSuccess;
        const cudaError_t sync_err = synchronize(&nccl_err);
        if (has_nccl()) {
            if (aborted || sync_err != cudaSuccess ||
                nccl_err != NcclApi::kSuccess) {
                (void)abort_nccl();
            } else {
                destroy_nccl();
            }
        }
        for (std::size_t i = 0; i < dev.size(); ++i) {
            cudaSetDevice(dev[i]);
            auto destroy_ev = [](cudaEvent_t& e) {
                if (e) {
                    cudaEventDestroy(e);
                    e = nullptr;
                }
            };
            auto destroy_st = [](cudaStream_t& st) {
                if (st) {
                    cudaStreamDestroy(st);
                    st = nullptr;
                }
            };
            destroy_ev(ev[i]);
            destroy_ev(ev_copy[i]);
            destroy_ev(ev_aux[i]);
            destroy_ev(ev_aux_in[i]);
            if (2 * i + 1 < ev_d2h.size()) {
                destroy_ev(ev_d2h[2 * i + 0]);
                destroy_ev(ev_d2h[2 * i + 1]);
            }
            if (2 * i + 1 < ev_h2d.size()) {
                destroy_ev(ev_h2d[2 * i + 0]);
                destroy_ev(ev_h2d[2 * i + 1]);
            }
            destroy_st(s[i]);
            destroy_st(copy_s[i]);
            destroy_st(aux_s[i]);
        }
        if (pinned) cudaFreeHost(pinned);
        pinned = nullptr;
        if (h_poll) cudaFreeHost(h_poll);
        h_poll = nullptr;
        d_poll.clear();
        if (stage_base) cudaFreeHost(stage_base);
        stage_base = nullptr;
        cudaGetLastError();
    }
    PartResources(const PartResources&) = delete;
    PartResources& operator=(const PartResources&) = delete;
};

// RAII guard balancing ncclGroupStart() / ncclGroupEnd() on every exit path,
// aborting communicators BEFORE throwing or unwinding outer GiantTempBlocks.
class NcclGroupGuard {
   public:
    NcclGroupGuard(const NcclApi& api, PartResources& res,
                   std::vector<NcclApi::Comm> comms)
        : api_(api), res_(res), comms_(std::move(comms)) {
        const int r = api_.group_start();
        if (r != NcclApi::kSuccess) {
            std::string detail;
            const bool oom = api_.detect_oom(&res_.dev, &comms_, &detail);
            res_.abort_on_peer_fault();
            api_.throw_error(r, "ncclGroupStart", oom, detail);
        }
        active_ = true;
    }

    const std::vector<NcclApi::Comm>& comms() const noexcept {
        return comms_;
    }

    void check(int res, const char* what) {
        if (res == NcclApi::kInProgress && !comms_.empty()) {
            res = api_.wait_in_progress(comms_, &res_.peer_faulted);
        }
        if (res != NcclApi::kSuccess) {
            std::string detail;
            const bool oom = api_.detect_oom(&res_.dev, &comms_, &detail);
            cancel_and_abort();
            api_.throw_error(res, what, oom, detail);
        }
    }

    void finish() {
        if (!active_) return;
        active_ = false;
        int res = api_.group_end();
        if (res == NcclApi::kInProgress && !comms_.empty()) {
            res = api_.wait_in_progress(comms_, &res_.peer_faulted);
        }
        if (res != NcclApi::kSuccess) {
            std::string detail;
            const bool oom = api_.detect_oom(&res_.dev, &comms_, &detail);
            res_.abort_on_peer_fault();
            api_.throw_error(res, "ncclGroupEnd", oom, detail);
        }
    }

    ~NcclGroupGuard() noexcept {
        if (active_) {
            cancel_and_abort();
        }
    }
    NcclGroupGuard(const NcclGroupGuard&) = delete;
    NcclGroupGuard& operator=(const NcclGroupGuard&) = delete;

   private:
    void cancel_and_abort() noexcept {
        active_ = false;
        // Poison any partial/asymmetric group so ncclGroupEnd() immediately
        // cancels and drains TLS ncclGroupCommHead without launching or
        // hanging, BEFORE ncclCommAbort() frees the communicator structs.
        if (!comms_.empty() && comms_[0] && api_.send) {
            (void)api_.send(nullptr, 1, NcclApi::kUint8, -1, comms_[0],
                            nullptr);
        }
        (void)api_.group_end();
        res_.abort_on_peer_fault();
    }

    const NcclApi& api_;
    PartResources& res_;
    std::vector<NcclApi::Comm> comms_;
    bool active_ = false;
};

// Thread-safe pool of cached PartResources keyed by device list. Heap-allocated
// so process teardown does not invoke CUDA runtime calls after driver shutdown;
// Python's atexit / RMM-reinit hook calls clear_mg_cache() cleanly instead.
class MgResourcePool {
   public:
    std::unique_ptr<PartResources> acquire(const std::vector<int>& devices) {
        std::vector<int> uniq = devices;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        std::unique_ptr<PartResources> r;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] {
                for (int d : uniq) {
                    if (active_devices_.count(d) != 0) return false;
                }
                return true;
            });
            std::size_t reserved = 0;
            try {
                for (; reserved < uniq.size(); ++reserved) {
                    active_devices_.insert(uniq[reserved]);
                }
                auto it = pool_.find(devices);
                if (it != pool_.end()) {
                    r = std::move(it->second);
                    pool_.erase(it);
                }
            } catch (...) {
                for (std::size_t k = 0; k < reserved; ++k) {
                    active_devices_.erase(uniq[k]);
                }
                lock.unlock();
                cv_.notify_all();
                throw;
            }
        }
        if (!r) {
            try {
                r = std::make_unique<PartResources>(devices);
            } catch (...) {
                finish_active(devices);
                throw;
            }
        }
        return r;
    }

    void release(std::unique_ptr<PartResources> r) noexcept {
        if (!r) return;
        std::unique_ptr<PartResources> overflow;
        const std::vector<int>* overflow_devs = nullptr;
        {
            std::lock_guard<std::mutex> lock(mu_);
            const PartResources* raw = r.get();
            try {
                if (pool_.size() < kMaxIdleResources) {
                    // Insert the key first so allocation failure cannot
                    // destroy GPU resources under the pool lock.
                    auto [it, inserted] = pool_.try_emplace(raw->dev);
                    if (inserted) it->second = std::move(r);
                }
                overflow = std::move(r);
            } catch (...) {
                // Allocation failure while returning to pool: drop the
                // resource outside the lock while keeping active_devices_
                // reserved until teardown finishes.
                overflow = std::move(r);
            }
            if (!overflow) {
                for (int d : raw->dev) active_devices_.erase(d);
            } else {
                overflow_devs = &overflow->dev;
            }
        }
        if (!overflow) {
            cv_.notify_all();
            return;
        }
        overflow->release(/*aborted=*/false);
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int d : *overflow_devs) active_devices_.erase(d);
        }
        overflow.reset();
        cv_.notify_all();
    }

    void finish_active(const std::vector<int>& devices) noexcept {
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int d : devices) active_devices_.erase(d);
        }
        cv_.notify_all();
    }

    std::size_t idle_count() {
        std::lock_guard<std::mutex> lock(mu_);
        return pool_.size();
    }

    bool has_device(int device) {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& kv : pool_) {
            if (device < 0 || std::find(kv.first.begin(), kv.first.end(),
                                        device) != kv.first.end()) {
                return true;
            }
        }
        return false;
    }

    std::size_t cached_bytes(int device) {
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t total = 0;
        for (const auto& kv : pool_) {
            const auto& r = kv.second;
            std::lock_guard<std::mutex> nlk(r->nccl_mu);
            for (std::size_t i = 0;
                 i < r->dev.size() && i < r->nccl_vram.size(); ++i) {
                if (device < 0 || r->dev[i] == device) {
                    total += r->nccl_vram[i];
                }
            }
        }
        return total;
    }

    // Evicts idle pooled entries touching `device` (or all if device < 0)
    // whose devices are not currently active, without blocking on unrelated
    // active cliques. Returns true if any pooled resource was evicted.
    bool clear_idle(int device = -1) {
        std::vector<std::unique_ptr<PartResources>> dead;
        std::vector<int> reserved;
        {
            std::lock_guard<std::mutex> lock(mu_);
            std::set<int> need;
            std::size_t n_dead = 0;
            for (const auto& kv : pool_) {
                if (device >= 0 && std::find(kv.first.begin(), kv.first.end(),
                                             device) == kv.first.end()) {
                    continue;
                }
                bool any_active = false;
                for (int d : kv.first) {
                    if (active_devices_.count(d) != 0) {
                        any_active = true;
                        break;
                    }
                }
                if (any_active) continue;
                need.insert(kv.first.begin(), kv.first.end());
                ++n_dead;
            }
            if (n_dead == 0) return false;
            reserved.assign(need.begin(), need.end());
            std::size_t k = 0;
            try {
                for (; k < reserved.size(); ++k) {
                    active_devices_.insert(reserved[k]);
                }
                dead.reserve(n_dead);
            } catch (...) {
                for (std::size_t j = 0; j < k; ++j)
                    active_devices_.erase(reserved[j]);
                throw;
            }
            for (auto it = pool_.begin(); it != pool_.end();) {
                if (device >= 0 && std::find(it->first.begin(), it->first.end(),
                                             device) == it->first.end()) {
                    ++it;
                    continue;
                }
                bool all_ours = true;
                for (int d : it->first) {
                    if (need.count(d) == 0) {
                        all_ours = false;
                        break;
                    }
                }
                if (all_ours) {
                    dead.push_back(std::move(it->second));
                    it = pool_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& r : dead) {
            if (r) r->release(/*aborted=*/false);
        }
        dead.clear();
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int d : reserved) active_devices_.erase(d);
        }
        cv_.notify_all();
        return true;
    }

    void clear(int device = -1) {
        std::vector<std::unique_ptr<PartResources>> dead;
        std::vector<int> reserved;
        {
            std::unique_lock<std::mutex> lock(mu_);
            auto collect_devices = [&]() {
                std::set<int> need;
                for (const auto& kv : pool_) {
                    if (device < 0 ||
                        std::find(kv.first.begin(), kv.first.end(), device) !=
                            kv.first.end()) {
                        need.insert(kv.first.begin(), kv.first.end());
                    }
                }
                return need;
            };
            std::set<int> need;
            cv_.wait(lock, [&] {
                need = collect_devices();
                for (int d : need) {
                    if (active_devices_.count(d) != 0) return false;
                }
                return true;
            });
            if (need.empty()) {
                if (device < 0) pool_.clear();
                return;
            }
            try {
                reserved.assign(need.begin(), need.end());
                std::size_t k = 0;
                try {
                    for (; k < reserved.size(); ++k) {
                        active_devices_.insert(reserved[k]);
                    }
                } catch (...) {
                    for (std::size_t j = 0; j < k; ++j)
                        active_devices_.erase(reserved[j]);
                    throw;
                }
                std::size_t n_dead = 0;
                for (const auto& kv : pool_) {
                    if (device < 0 ||
                        std::find(kv.first.begin(), kv.first.end(), device) !=
                            kv.first.end()) {
                        ++n_dead;
                    }
                }
                dead.reserve(n_dead);
            } catch (...) {
                for (int d : reserved) active_devices_.erase(d);
                lock.unlock();
                cv_.notify_all();
                throw;
            }
            if (device < 0) {
                for (auto& kv : pool_) {
                    dead.push_back(std::move(kv.second));
                }
                pool_.clear();
            } else {
                for (auto it = pool_.begin(); it != pool_.end();) {
                    if (std::find(it->first.begin(), it->first.end(), device) !=
                        it->first.end()) {
                        dead.push_back(std::move(it->second));
                        it = pool_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
        }
        for (auto& r : dead) {
            if (r) r->release(/*aborted=*/false);
        }
        dead.clear();
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int d : reserved) active_devices_.erase(d);
        }
        cv_.notify_all();
    }

   private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::set<int> active_devices_;
    // Device leases serialize overlapping tuples, so at most one resource
    // can be idle per key. Bound the total across all orders and subsets.
    static constexpr std::size_t kMaxIdleResources = 4;
    std::map<std::vector<int>, std::unique_ptr<PartResources>> pool_;
};

inline MgResourcePool& mg_resource_pool() {
    static auto* pool = new MgResourcePool();
    return *pool;
}

struct PartResourcesLease {
    std::vector<int> devices;
    std::unique_ptr<PartResources> ptr;
    bool healthy = false;
    bool active = true;
    explicit PartResourcesLease(const std::vector<int>& devs)
        : devices(devs), ptr(mg_resource_pool().acquire(devs)) {
    }
    void mark_healthy() noexcept {
        healthy = true;
    }
    void discard() noexcept {
        healthy = false;
        if (ptr) {
            ptr->release(/*aborted=*/true);
            ptr.reset();
        }
        if (active) {
            active = false;
            mg_resource_pool().finish_active(devices);
            devices.clear();
        }
    }
    ~PartResourcesLease() noexcept {
        if (ptr) {
            if (healthy) {
                active = false;
                devices.clear();
                mg_resource_pool().release(std::move(ptr));
            } else {
                ptr->release(/*aborted=*/true);
                ptr.reset();
            }
        }
        if (active) {
            active = false;
            mg_resource_pool().finish_active(devices);
            devices.clear();
        }
    }
    PartResources& operator*() const {
        return *ptr;
    }
    PartResources* operator->() const {
        return ptr.get();
    }
    PartResourcesLease(const PartResourcesLease&) = delete;
    PartResourcesLease& operator=(const PartResourcesLease&) = delete;
};

// ============================================================================
// PeerRingExchange: P = 2 direct bidirectional P2P, P > 2 contention-free Ring
// + binomial tree bcast, and double-buffered async pinned staging for !peer.
// ============================================================================
class PeerRingExchange final : public Exchange {
   public:
    PeerRingExchange(PartResources& res, bool peer)
        : res_(res),
          dev_(res.dev),
          s_(res.s),
          copy_s_(res.copy_s),
          aux_s_(res.aux_s),
          ev_(res.ev),
          ev_copy_(res.ev_copy),
          ev_aux_(res.ev_aux),
          ev_aux_in_(res.ev_aux_in),
          peer_(peer) {
        if (!peer_) res_.ensure_stage();
    }
    ~PeerRingExchange() override = default;
    PeerRingExchange(const PeerRingExchange&) = delete;
    PeerRingExchange& operator=(const PeerRingExchange&) = delete;

    int parts() const override {
        return static_cast<int>(dev_.size());
    }
    int n_local() const override {
        return parts();
    }
    int global(int i) const override {
        return i;
    }
    const char* backend_name() const override {
        return peer_ ? "peer" : "host";
    }
    void parallel_for(const std::function<void(int)>& fn) override {
        res_.pool->run(fn);
    }
    bool supports_aux_overlap() const override {
        // Overlap Ap OR on aux_s concurrently with mover exchange on copy_s
        // when peer copies are enabled (zero contention on host stage buffers).
        return peer_ && parts() >= 2;
    }
    void record_compute_to_aux() override {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(ev_aux_in_[i], s_[i]),
                       "leiden: record aux_in");
        }
        for (int i = 0; i < P; ++i) {
            set(i);
            for (int j = 0; j < P; ++j)
                cuda_check(cudaStreamWaitEvent(aux_s_[i], ev_aux_in_[j], 0),
                           "leiden: aux wait compute");
        }
    }
    void wait_aux_on_compute() override {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(ev_aux_[i], aux_s_[i]),
                       "leiden: record aux_done");
        }
        for (int i = 0; i < P; ++i) {
            set(i);
            for (int j = 0; j < P; ++j)
                cuda_check(cudaStreamWaitEvent(s_[i], ev_aux_[j], 0),
                           "leiden: compute wait aux");
        }
    }

    void allgather_slices(void* const* bufs, int elem,
                          const i64* bounds) override {
        const int P = parts();
        if (P <= 1) return;
        if (P == 2) {
            begin_all();
            const i64 b0 = bounds[0] * elem;
            const i64 n0 = (bounds[1] - bounds[0]) * elem;
            const i64 b1 = bounds[1] * elem;
            const i64 n1 = (bounds[2] - bounds[1]) * elem;
            copy_async(0, at(bufs[0], b1), 1, at(bufs[1], b1), n1, copy_s_);
            copy_async(1, at(bufs[1], b0), 0, at(bufs[0], b0), n0, copy_s_);
            end_all();
            return;
        }
        // P > 2: contention-free Ring AllGather in P - 1 steps.
        begin_ring();
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int q = (d - step - 1 + 2 * P) % P;
                const i64 lo = bounds[q] * elem;
                const i64 len = (bounds[q + 1] - bounds[q]) * elem;
                copy_async(d, at(bufs[d], lo), prev, at(bufs[prev], lo), len,
                           copy_s_);
            }
            if (step + 1 < P - 1) ring_step_sync();
        }
        end_ring();
    }

    void allgather_slices2(void* const* bufs1, int elem1, void* const* bufs2,
                           int elem2, const i64* bounds) override {
        const int P = parts();
        if (P <= 1) return;
        if (P == 2) {
            begin_all();
            for (int d = 0; d < 2; ++d) {
                const int q = 1 - d;
                const i64 lo1 = bounds[q] * elem1;
                const i64 n1 = (bounds[q + 1] - bounds[q]) * elem1;
                const i64 lo2 = bounds[q] * elem2;
                const i64 n2 = (bounds[q + 1] - bounds[q]) * elem2;
                copy_async(d, at(bufs1[d], lo1), q, at(bufs1[q], lo1), n1,
                           copy_s_);
                copy_async(d, at(bufs2[d], lo2), q, at(bufs2[q], lo2), n2,
                           copy_s_);
            }
            end_all();
            return;
        }
        // P > 2: both arrays travel together in P - 1 ring steps.
        begin_ring();
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int q = (d - step - 1 + 2 * P) % P;
                const i64 lo1 = bounds[q] * elem1;
                const i64 n1 = (bounds[q + 1] - bounds[q]) * elem1;
                const i64 lo2 = bounds[q] * elem2;
                const i64 n2 = (bounds[q + 1] - bounds[q]) * elem2;
                copy_async(d, at(bufs1[d], lo1), prev, at(bufs1[prev], lo1), n1,
                           copy_s_);
                copy_async(d, at(bufs2[d], lo2), prev, at(bufs2[prev], lo2), n2,
                           copy_s_);
            }
            if (step + 1 < P - 1) ring_step_sync();
        }
        end_ring();
    }

    void allgatherv(const void* const* send, void* const* recv, int elem,
                    const i64* counts) override {
        const int P = parts();
        std::vector<i64> displ(static_cast<std::size_t>(P) + 1, 0);
        for (int q = 0; q < P; ++q)
            displ[static_cast<std::size_t>(q + 1)] =
                displ[static_cast<std::size_t>(q)] + counts[q];
        if (P == 1) {
            if (counts[0] > 0 && recv[0] != send[0]) {
                set(0);
                cuda_check(cudaMemcpyAsync(recv[0], send[0], counts[0] * elem,
                                           cudaMemcpyDeviceToDevice, s_[0]),
                           "leiden: self allgatherv");
            }
            return;
        }
        if (P == 2) {
            begin_all();
            for (int d = 0; d < 2; ++d) {
                if (counts[d] > 0) {
                    void* dst = at(recv[d], displ[d] * elem);
                    if (dst != send[d]) {
                        set(d);
                        cuda_check(cudaMemcpyAsync(
                                       dst, send[d], counts[d] * elem,
                                       cudaMemcpyDeviceToDevice, copy_s_[d]),
                                   "leiden: self allgatherv");
                    }
                }
                const int q = 1 - d;
                if (counts[q] > 0) {
                    copy_async(d, at(recv[d], displ[q] * elem), q, send[q],
                               counts[q] * elem, copy_s_);
                }
            }
            end_all();
            return;
        }
        // P > 2: local copy into own slot, then P - 1 ring steps.
        begin_ring();
        for (int d = 0; d < P; ++d) {
            if (counts[d] > 0) {
                void* dst = at(recv[d], displ[d] * elem);
                if (dst != send[d]) {
                    set(d);
                    cuda_check(
                        cudaMemcpyAsync(dst, send[d], counts[d] * elem,
                                        cudaMemcpyDeviceToDevice, copy_s_[d]),
                        "leiden: self allgatherv");
                }
            }
        }
        ring_step_sync();
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int q = (d - step - 1 + 2 * P) % P;
                const i64 len = counts[q] * elem;
                if (len > 0) {
                    copy_async(d, at(recv[d], displ[q] * elem), prev,
                               at(recv[prev], displ[q] * elem), len, copy_s_);
                }
            }
            if (step + 1 < P - 1) ring_step_sync();
        }
        end_ring();
    }

    void allgather_host(const i64* in, int k, i64* out) override {
        std::copy(in, in + static_cast<std::size_t>(parts()) * k, out);
    }

    void allreduce_or(u32* const* in, u32* const* out, u32* const* scratch,
                      i64 words, bool on_aux = false) override {
        const int P = parts();
        if (words <= 0) return;
        if (P == 1) {
            if (in[0] != out[0]) {
                set(0);
                cuda_check(cudaMemcpyAsync(out[0], in[0], words * sizeof(u32),
                                           cudaMemcpyDeviceToDevice, s_[0]),
                           "leiden: copy or");
            }
            return;
        }
        const bool use_aux = on_aux && supports_aux_overlap();
        const std::vector<cudaStream_t>& cs = use_aux ? aux_s_ : copy_s_;
        if (P == 2) {
            if (!use_aux) begin_all();
            copy_async(0, scratch[0], 1, in[1],
                       words * static_cast<i64>(sizeof(u32)), cs);
            copy_async(1, scratch[1], 0, in[0],
                       words * static_cast<i64>(sizeof(u32)), cs);
            if (!use_aux) {
                end_all();
                // Run part_or_kernel on compute streams s_[d] after copies
                // land.
                for (int d = 0; d < 2; ++d) {
                    set(d);
                    part_or_kernel<<<grid_items(words), kBlock, 0, s_[d]>>>(
                        in[d], out[d], scratch[d], 1, words);
                    CUDA_CHECK_LAST_ERROR(part_or_kernel);
                }
            } else {
                // Run part_or_kernel directly on aux_s_[d] (in[d] and
                // scratch[d] are both ready on aux_s_[d]; wait_aux_on_compute
                // syncs later). Ensure peer copy from other rank finishes
                // before in[d] could ever be modified (caller does not modify
                // in[d] until after wait_aux_on_compute).
                for (int d = 0; d < 2; ++d) {
                    set(d);
                    part_or_kernel<<<grid_items(words), kBlock, 0, aux_s_[d]>>>(
                        in[d], out[d], scratch[d], 1, words);
                    CUDA_CHECK_LAST_ERROR(part_or_kernel);
                }
            }
            return;
        }
        // P > 2: Ring Reduce-Scatter + Ring AllGather (2*(P-1)/P traffic,
        // needs only ceil(words/P) <= words scratch per GPU!).
        std::vector<i64> lo(static_cast<std::size_t>(P) + 1, 0);
        for (int k = 0; k <= P; ++k)
            lo[static_cast<std::size_t>(k)] = (words * k) / P;
        if (!use_aux) begin_ring();
        for (int d = 0; d < P; ++d) {
            if (in[d] != out[d]) {
                set(d);
                cuda_check(cudaMemcpyAsync(out[d], in[d], words * sizeof(u32),
                                           cudaMemcpyDeviceToDevice, cs[d]),
                           "leiden: ring or init");
            }
        }
        ring_step_sync_on(cs, use_aux ? ev_aux_ : ev_copy_);
        // Reduce-Scatter: P - 1 steps
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int c = (d - step - 1 + 2 * P) % P;
                const i64 len = lo[c + 1] - lo[c];
                if (len > 0) {
                    copy_async(d, scratch[d], prev, out[prev] + lo[c],
                               len * static_cast<i64>(sizeof(u32)), cs);
                    set(d);
                    part_or_kernel<<<grid_items(len), kBlock, 0, cs[d]>>>(
                        out[d] + lo[c], out[d] + lo[c], scratch[d], 1, len);
                    CUDA_CHECK_LAST_ERROR(part_or_kernel);
                }
            }
            ring_step_sync_on(cs, use_aux ? ev_aux_ : ev_copy_);
        }
        // AllGather: P - 1 steps
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int c = (d - step + P) % P;
                const i64 len = lo[c + 1] - lo[c];
                if (len > 0) {
                    copy_async(d, out[d] + lo[c], prev, out[prev] + lo[c],
                               len * static_cast<i64>(sizeof(u32)), cs);
                }
            }
            if (step + 1 < P - 1)
                ring_step_sync_on(cs, use_aux ? ev_aux_ : ev_copy_);
        }
        if (!use_aux) end_ring();
    }

    void allreduce_sum_i64(const i64* const* in, i64* const* out,
                           i64* const* scratch, i64 count) override {
        const int P = parts();
        if (count <= 0) return;
        if (P == 1) {
            if (in[0] != out[0]) {
                set(0);
                cuda_check(cudaMemcpyAsync(out[0], in[0], count * sizeof(i64),
                                           cudaMemcpyDeviceToDevice, s_[0]),
                           "leiden: copy sum");
            }
            return;
        }
        if (P == 2) {
            begin_all();
            copy_async(0, scratch[0], 1, in[1],
                       count * static_cast<i64>(sizeof(i64)), copy_s_);
            copy_async(1, scratch[1], 0, in[0],
                       count * static_cast<i64>(sizeof(i64)), copy_s_);
            end_all();
            for (int d = 0; d < 2; ++d) {
                set(d);
                part_sum_i64_kernel<<<grid_items(count), kBlock, 0, s_[d]>>>(
                    in[d], out[d], scratch[d], 1, count);
                CUDA_CHECK_LAST_ERROR(part_sum_i64_kernel);
            }
            return;
        }
        // P > 2: Ring Reduce-Scatter + Ring AllGather (2*(P-1)/P traffic,
        // needs only ceil(count/P) <= count scratch per GPU!).
        std::vector<i64> lo(static_cast<std::size_t>(P) + 1, 0);
        for (int k = 0; k <= P; ++k)
            lo[static_cast<std::size_t>(k)] = (count * k) / P;
        begin_ring();
        for (int d = 0; d < P; ++d) {
            if (in[d] != out[d]) {
                set(d);
                cuda_check(
                    cudaMemcpyAsync(out[d], in[d], count * sizeof(i64),
                                    cudaMemcpyDeviceToDevice, copy_s_[d]),
                    "leiden: ring sum init");
            }
        }
        ring_step_sync();
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int c = (d - step - 1 + 2 * P) % P;
                const i64 len = lo[c + 1] - lo[c];
                if (len > 0) {
                    copy_async(d, scratch[d], prev, out[prev] + lo[c],
                               len * static_cast<i64>(sizeof(i64)), copy_s_);
                    set(d);
                    part_sum_i64_kernel<<<grid_items(len), kBlock, 0,
                                          copy_s_[d]>>>(
                        out[d] + lo[c], out[d] + lo[c], scratch[d], 1, len);
                    CUDA_CHECK_LAST_ERROR(part_sum_i64_kernel);
                }
            }
            ring_step_sync();
        }
        for (int step = 0; step < P - 1; ++step) {
            for (int d = 0; d < P; ++d) {
                const int prev = (d - 1 + P) % P;
                const int c = (d - step + P) % P;
                const i64 len = lo[c + 1] - lo[c];
                if (len > 0) {
                    copy_async(d, out[d] + lo[c], prev, out[prev] + lo[c],
                               len * static_cast<i64>(sizeof(i64)), copy_s_);
                }
            }
            if (step + 1 < P - 1) ring_step_sync();
        }
        end_ring();
    }

    void gatherv(int root, const void* const* send, int elem, const i64* counts,
                 void* recv) override {
        const int P = parts();
        begin_all();
        i64 displ = 0;
        for (int q = 0; q < P; ++q) {
            const i64 bytes = counts[q] * elem;
            if (bytes > 0)
                copy_async(root, at(recv, displ * elem), q, send[q], bytes,
                           copy_s_);
            displ += counts[q];
        }
        end_all();
    }

    void alltoallv_batch(const AllToAllVSpec* specs, int n_specs) override {
        const int P = parts();
        begin_all();
        for (int s = 0; s < n_specs; ++s) {
            const AllToAllVSpec& sp = specs[s];
            for (int q = 0; q < P; ++q) {
                i64 displ = 0;
                for (int p = 0; p < P; ++p) {
                    const i64 cnt =
                        sp.counts[static_cast<std::size_t>(p) * P + q];
                    const i64 bytes = cnt * sp.elem;
                    if (bytes > 0) {
                        copy_async(
                            q, at(sp.recv_ptrs[q], displ * sp.elem), p,
                            sp.send_ptrs[static_cast<std::size_t>(p) * P + q],
                            bytes, copy_s_);
                    }
                    displ += cnt;
                }
            }
        }
        end_all();
    }

    void send_recv_pairs(const PairCopy* pairs, int n_pairs,
                         const void* const* send, void* const* recv,
                         i64 bytes) override {
        if (n_pairs <= 0 || bytes <= 0) return;
        begin_all();
        for (int k = 0; k < n_pairs; ++k) {
            copy_async(pairs[k].dst, recv[pairs[k].dst], pairs[k].src,
                       send[pairs[k].src], bytes, copy_s_);
        }
        end_all();
    }

    void bcast(int root, void* const* bufs, i64 bytes) override {
        const int P = parts();
        if (P <= 1 || bytes <= 0) return;
        begin_all();
        if (P == 2) {
            const int other = 1 - root;
            copy_async(other, bufs[other], root, bufs[root], bytes, copy_s_);
            end_all();
            return;
        }
        // Binomial tree broadcast in ceil(log2(P)) parallel rounds!
        for (int stride = 1; stride < P; stride <<= 1) {
            for (int rel = 0; rel < stride && rel + stride < P; ++rel) {
                const int src = (root + rel) % P;
                const int dst = (root + rel + stride) % P;
                copy_async(dst, bufs[dst], src, bufs[src], bytes, copy_s_);
            }
            if ((stride << 1) < P) {
                for (int i = 0; i < P; ++i) {
                    set(i);
                    cuda_check(cudaEventRecord(ev_copy_[i], copy_s_[i]),
                               "leiden: bcast step");
                }
                for (int i = 0; i < P; ++i) {
                    set(i);
                    for (int j = 0; j < P; ++j)
                        if (j != i)
                            cuda_check(
                                cudaStreamWaitEvent(copy_s_[i], ev_copy_[j], 0),
                                "leiden: bcast step wait");
                }
            }
        }
        end_all();
    }

   private:
    PartResources& res_;
    const std::vector<int>& dev_;
    const std::vector<cudaStream_t>& s_;
    const std::vector<cudaStream_t>& copy_s_;
    const std::vector<cudaStream_t>& aux_s_;
    const std::vector<cudaEvent_t>& ev_;
    const std::vector<cudaEvent_t>& ev_copy_;
    const std::vector<cudaEvent_t>& ev_aux_;
    const std::vector<cudaEvent_t>& ev_aux_in_;
    bool peer_;

    static void* at(const void* p, i64 off) {
        return static_cast<char*>(const_cast<void*>(p)) + off;
    }
    void set(int i) {
        cuda_check(cudaSetDevice(dev_[static_cast<std::size_t>(i)]),
                   "leiden: cudaSetDevice");
    }

    // All-to-all handoff from compute streams s_ to copy streams copy_s_.
    void begin_all() {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(ev_[i], s_[i]), "leiden: begin_all");
        }
        for (int i = 0; i < P; ++i) {
            set(i);
            for (int j = 0; j < P; ++j)
                cuda_check(cudaStreamWaitEvent(copy_s_[i], ev_[j], 0),
                           "leiden: begin_all wait");
        }
    }
    void end_all() {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(ev_copy_[i], copy_s_[i]),
                       "leiden: end_all");
        }
        for (int i = 0; i < P; ++i) {
            set(i);
            for (int j = 0; j < P; ++j)
                cuda_check(cudaStreamWaitEvent(s_[i], ev_copy_[j], 0),
                           "leiden: end_all wait");
        }
    }

    // Neighbor-only ring handoff (O(P) event waits instead of O(P^2)).
    void begin_ring() {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(ev_[i], s_[i]), "leiden: begin_ring");
        }
        for (int i = 0; i < P; ++i) {
            const int prev = (i - 1 + P) % P;
            set(i);
            cuda_check(cudaStreamWaitEvent(copy_s_[i], ev_[i], 0),
                       "leiden: ring wait self");
            cuda_check(cudaStreamWaitEvent(copy_s_[i], ev_[prev], 0),
                       "leiden: ring wait prev");
        }
    }
    void ring_step_sync() {
        ring_step_sync_on(copy_s_, ev_copy_);
    }
    void ring_step_sync_on(const std::vector<cudaStream_t>& cs,
                           const std::vector<cudaEvent_t>& evc) {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(evc[i], cs[i]), "leiden: ring step");
        }
        for (int i = 0; i < P; ++i) {
            const int prev = (i - 1 + P) % P;
            const int next = (i + 1) % P;
            set(i);
            cuda_check(cudaStreamWaitEvent(cs[i], evc[prev], 0),
                       "leiden: ring wait prev");
            cuda_check(cudaStreamWaitEvent(cs[i], evc[next], 0),
                       "leiden: ring wait next");
        }
    }
    void end_ring() {
        const int P = parts();
        for (int i = 0; i < P; ++i) {
            set(i);
            cuda_check(cudaEventRecord(ev_copy_[i], copy_s_[i]),
                       "leiden: end_ring");
        }
        for (int i = 0; i < P; ++i) {
            const int next = (i + 1) % P;
            set(i);
            cuda_check(cudaStreamWaitEvent(s_[i], ev_copy_[i], 0),
                       "leiden: end_ring self");
            cuda_check(cudaStreamWaitEvent(s_[i], ev_copy_[next], 0),
                       "leiden: end_ring next");
        }
    }

    // Async copy of `bytes` from partition q (src) to partition d (dst).
    // Uses peer / D2D when peer_ or same device, else double-buffered async
    // pinned host staging with ZERO cudaStreamSynchronize calls.
    void copy_async(int d, void* dst, int q, const void* src, i64 bytes,
                    const std::vector<cudaStream_t>& cs) {
        if (bytes <= 0 || (d == q && dst == src)) return;
        if (peer_ || d == q ||
            dev_[static_cast<std::size_t>(d)] ==
                dev_[static_cast<std::size_t>(q)]) {
            set(d);
            if (dev_[static_cast<std::size_t>(d)] ==
                dev_[static_cast<std::size_t>(q)]) {
                cuda_check(cudaMemcpyAsync(dst, src, bytes,
                                           cudaMemcpyDeviceToDevice, cs[d]),
                           "leiden: exchange copy");
            } else {
                cuda_check(cudaMemcpyPeerAsync(
                               dst, dev_[static_cast<std::size_t>(d)], src,
                               dev_[static_cast<std::size_t>(q)], bytes, cs[d]),
                           "leiden: exchange peer copy");
            }
            return;
        }
        // Double-buffered async pinned staging (D2H on cs[q] || H2D on cs[d]).
        // ev_d2h[2*q+slot] lives on dev_[q] (recorded on cs[q]);
        // ev_h2d[2*d+slot] lives on dev_[d] (recorded on cs[d]).
        constexpr i64 kChunk = static_cast<i64>(PartResources::kStageChunk);
        int slot = 0;
        for (i64 off = 0; off < bytes; off += kChunk, slot ^= 1) {
            const std::size_t m =
                static_cast<std::size_t>(std::min<i64>(kChunk, bytes - off));
            void* buf = res_.stage_buf(d, slot);
            const std::size_t ei_q = static_cast<std::size_t>(2 * q + slot);
            const std::size_t ei_d = static_cast<std::size_t>(2 * d + slot);
            set(q);
            cuda_check(cudaStreamWaitEvent(cs[q], res_.ev_h2d[ei_d], 0),
                       "leiden: stage wait h2d");
            cuda_check(cudaMemcpyAsync(buf, at(src, off), m,
                                       cudaMemcpyDeviceToHost, cs[q]),
                       "leiden: stage d2h");
            cuda_check(cudaEventRecord(res_.ev_d2h[ei_q], cs[q]),
                       "leiden: stage rec d2h");
            set(d);
            cuda_check(cudaStreamWaitEvent(cs[d], res_.ev_d2h[ei_q], 0),
                       "leiden: stage wait d2h");
            cuda_check(cudaMemcpyAsync(at(dst, off), buf, m,
                                       cudaMemcpyHostToDevice, cs[d]),
                       "leiden: stage h2d");
            cuda_check(cudaEventRecord(res_.ev_h2d[ei_d], cs[d]),
                       "leiden: stage rec h2d");
        }
    }
};

// ============================================================================
// Runtime-loaded NcclExchange (dlopen("libnccl.so.2"), zero CMake link)
// ============================================================================
class NcclExchange final : public Exchange {
   public:
    explicit NcclExchange(PartResources& res)
        : res_(res), api_(NcclApi::instance()), dev_(res.dev), s_(res.s) {
    }
    ~NcclExchange() override = default;
    NcclExchange(const NcclExchange&) = delete;
    NcclExchange& operator=(const NcclExchange&) = delete;

    int parts() const override {
        return static_cast<int>(dev_.size());
    }
    int n_local() const override {
        return parts();
    }
    int global(int i) const override {
        return i;
    }
    const char* backend_name() const override {
        return "nccl";
    }
    bool is_nccl() const override {
        return true;
    }
    void parallel_for(const std::function<void(int)>& fn) override {
        res_.pool->run([&](int i) {
            try {
                fn(i);
            } catch (const PeerFaultAbort&) {
                throw;
            } catch (...) {
                res_.abort_on_peer_fault();
                throw;
            }
        });
    }
    bool needs_sum_scratch() const override {
        return false;
    }
    bool supports_aux_overlap() const override {
        return false;
    }
    void check_async_error() override {
        int err = NcclApi::kSuccess;
        bool oom = false;
        std::string detail;
        if (res_.check_and_abort_nccl(&err, &oom, &detail)) {
            res_.peer_faulted.store(true, std::memory_order_release);
            api_.throw_error(err, "leiden_mg: ncclCommGetAsyncError", oom,
                             detail);
        }
    }
    void abort_on_error() noexcept override {
        res_.abort_on_peer_fault();
    }
    bool peer_faulted() const noexcept override {
        return res_.peer_faulted.load(std::memory_order_acquire);
    }

    void allgather_slices(void* const* bufs, int elem,
                          const i64* bounds) override {
        const int P = parts();
        if (P <= 1) return;
        // Fast path: uniform slice length starting at offset 0 -> native
        // ncclAllGather.
        const i64 len0 = bounds[1] - bounds[0];
        bool uniform = (bounds[0] == 0);
        for (int q = 1; q < P && uniform; ++q) {
            if (bounds[q + 1] - bounds[q] != len0) {
                uniform = false;
                break;
            }
        }
        if (uniform) {
            if (len0 <= 0) return;
            const std::size_t bytes =
                static_cast<std::size_t>(len0) * static_cast<std::size_t>(elem);
            NcclGroupGuard grp = begin_group();
            const auto& comms = grp.comms();
            for (int d = 0; d < P; ++d) {
                set(d);
                grp.check(
                    api_.all_gather(at(bufs[d], bounds[d] * elem), bufs[d],
                                    bytes, NcclApi::kUint8, comms[d], s_[d]),
                    "ncclAllGather");
            }
            grp.finish();
            return;
        }
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int d = 0; d < P; ++d) {
            set(d);
            const i64 send_b = (bounds[d + 1] - bounds[d]) * elem;
            const void* sp = at(bufs[d], bounds[d] * elem);
            for (int q = 0; q < P; ++q) {
                if (q == d) continue;
                if (send_b > 0)
                    grp.check(api_.send(sp, static_cast<std::size_t>(send_b),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclSend");
                const i64 recv_b = (bounds[q + 1] - bounds[q]) * elem;
                if (recv_b > 0)
                    grp.check(api_.recv(at(bufs[d], bounds[q] * elem),
                                        static_cast<std::size_t>(recv_b),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclRecv");
            }
        }
        grp.finish();
    }

    void allgather_slices2(void* const* bufs1, int elem1, void* const* bufs2,
                           int elem2, const i64* bounds) override {
        const int P = parts();
        if (P <= 1) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int d = 0; d < P; ++d) {
            set(d);
            const i64 len_d = bounds[d + 1] - bounds[d];
            for (int q = 0; q < P; ++q) {
                if (q == d) continue;
                const i64 len_q = bounds[q + 1] - bounds[q];
                if (len_d > 0) {
                    grp.check(api_.send(at(bufs1[d], bounds[d] * elem1),
                                        static_cast<std::size_t>(len_d * elem1),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclSend");
                    grp.check(api_.send(at(bufs2[d], bounds[d] * elem2),
                                        static_cast<std::size_t>(len_d * elem2),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclSend");
                }
                if (len_q > 0) {
                    grp.check(api_.recv(at(bufs1[d], bounds[q] * elem1),
                                        static_cast<std::size_t>(len_q * elem1),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclRecv");
                    grp.check(api_.recv(at(bufs2[d], bounds[q] * elem2),
                                        static_cast<std::size_t>(len_q * elem2),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclRecv");
                }
            }
        }
        grp.finish();
    }

    void allgatherv(const void* const* send, void* const* recv, int elem,
                    const i64* counts) override {
        const int P = parts();
        std::vector<i64> displ(static_cast<std::size_t>(P) + 1, 0);
        for (int q = 0; q < P; ++q)
            displ[static_cast<std::size_t>(q + 1)] =
                displ[static_cast<std::size_t>(q)] + counts[q];
        // Self copies first on each rank's stream.
        for (int d = 0; d < P; ++d) {
            if (counts[d] > 0) {
                void* dst = at(recv[d], displ[d] * elem);
                if (dst != send[d]) {
                    set(d);
                    cuda_check(cudaMemcpyAsync(dst, send[d], counts[d] * elem,
                                               cudaMemcpyDeviceToDevice, s_[d]),
                               "leiden: nccl self allgatherv");
                }
            }
        }
        if (P <= 1) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int d = 0; d < P; ++d) {
            set(d);
            const i64 sb = counts[d] * elem;
            for (int q = 0; q < P; ++q) {
                if (q == d) continue;
                if (sb > 0)
                    grp.check(api_.send(send[d], static_cast<std::size_t>(sb),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclSend");
                const i64 rb = counts[q] * elem;
                if (rb > 0)
                    grp.check(api_.recv(at(recv[d], displ[q] * elem),
                                        static_cast<std::size_t>(rb),
                                        NcclApi::kUint8, q, comms[d], s_[d]),
                              "ncclRecv");
            }
        }
        grp.finish();
    }

    void allgather_host(const i64* in, int k, i64* out) override {
        std::copy(in, in + static_cast<std::size_t>(parts()) * k, out);
    }

    void allreduce_or(u32* const* in, u32* const* out, u32* const* scratch,
                      i64 words, bool /*on_aux*/ = false) override {
        const int P = parts();
        if (words <= 0) return;
        if (P == 1) {
            if (in[0] != out[0]) {
                set(0);
                cuda_check(cudaMemcpyAsync(out[0], in[0], words * sizeof(u32),
                                           cudaMemcpyDeviceToDevice, s_[0]),
                           "leiden: nccl or copy");
            }
            return;
        }
        if (P == 2) {
            {
                NcclGroupGuard grp = begin_group();
                const auto& comms = grp.comms();
                set(0);
                grp.check(api_.send(in[0], static_cast<std::size_t>(words),
                                    NcclApi::kUint32, 1, comms[0], s_[0]),
                          "ncclSend");
                grp.check(api_.recv(scratch[0], static_cast<std::size_t>(words),
                                    NcclApi::kUint32, 1, comms[0], s_[0]),
                          "ncclRecv");
                set(1);
                grp.check(api_.send(in[1], static_cast<std::size_t>(words),
                                    NcclApi::kUint32, 0, comms[1], s_[1]),
                          "ncclSend");
                grp.check(api_.recv(scratch[1], static_cast<std::size_t>(words),
                                    NcclApi::kUint32, 0, comms[1], s_[1]),
                          "ncclRecv");
                grp.finish();
            }
            for (int d = 0; d < 2; ++d) {
                set(d);
                part_or_kernel<<<grid_items(words), kBlock, 0, s_[d]>>>(
                    in[d], out[d], scratch[d], 1, words);
                CUDA_CHECK_LAST_ERROR(part_or_kernel);
            }
            return;
        }
        // P > 2: Ring Reduce-Scatter + Ring AllGather over ncclSend/ncclRecv.
        std::vector<i64> lo(static_cast<std::size_t>(P) + 1, 0);
        for (int k = 0; k <= P; ++k)
            lo[static_cast<std::size_t>(k)] = (words * k) / P;
        for (int d = 0; d < P; ++d) {
            if (in[d] != out[d]) {
                set(d);
                cuda_check(cudaMemcpyAsync(out[d], in[d], words * sizeof(u32),
                                           cudaMemcpyDeviceToDevice, s_[d]),
                           "leiden: nccl ring or init");
            }
        }
        for (int step = 0; step < P - 1; ++step) {
            {
                NcclGroupGuard grp = begin_group();
                const auto& comms = grp.comms();
                for (int d = 0; d < P; ++d) {
                    set(d);
                    const int next = (d + 1) % P;
                    const int prev = (d - 1 + P) % P;
                    const int sc = (d - step + P) % P;
                    const int rc = (d - step - 1 + 2 * P) % P;
                    const i64 slen = lo[sc + 1] - lo[sc];
                    const i64 rlen = lo[rc + 1] - lo[rc];
                    if (slen > 0)
                        grp.check(
                            api_.send(out[d] + lo[sc],
                                      static_cast<std::size_t>(slen),
                                      NcclApi::kUint32, next, comms[d], s_[d]),
                            "ncclSend");
                    if (rlen > 0)
                        grp.check(
                            api_.recv(scratch[d],
                                      static_cast<std::size_t>(rlen),
                                      NcclApi::kUint32, prev, comms[d], s_[d]),
                            "ncclRecv");
                }
                grp.finish();
            }
            for (int d = 0; d < P; ++d) {
                const int rc = (d - step - 1 + 2 * P) % P;
                const i64 rlen = lo[rc + 1] - lo[rc];
                if (rlen > 0) {
                    set(d);
                    part_or_kernel<<<grid_items(rlen), kBlock, 0, s_[d]>>>(
                        out[d] + lo[rc], out[d] + lo[rc], scratch[d], 1, rlen);
                    CUDA_CHECK_LAST_ERROR(part_or_kernel);
                }
            }
        }
        for (int step = 0; step < P - 1; ++step) {
            NcclGroupGuard grp = begin_group();
            const auto& comms = grp.comms();
            for (int d = 0; d < P; ++d) {
                set(d);
                const int next = (d + 1) % P;
                const int prev = (d - 1 + P) % P;
                const int sc = (d - step + 1 + P) % P;
                const int rc = (d - step + P) % P;
                const i64 slen = lo[sc + 1] - lo[sc];
                const i64 rlen = lo[rc + 1] - lo[rc];
                if (slen > 0)
                    grp.check(
                        api_.send(out[d] + lo[sc],
                                  static_cast<std::size_t>(slen),
                                  NcclApi::kUint32, next, comms[d], s_[d]),
                        "ncclSend");
                if (rlen > 0)
                    grp.check(
                        api_.recv(out[d] + lo[rc],
                                  static_cast<std::size_t>(rlen),
                                  NcclApi::kUint32, prev, comms[d], s_[d]),
                        "ncclRecv");
            }
            grp.finish();
        }
    }

    void allreduce_disjoint_u32(u32* const* in, u32* const* out,
                                u32* const* /*scratch*/, i64 count) override {
        const int P = parts();
        if (count <= 0) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int d = 0; d < P; ++d) {
            set(d);
            grp.check(api_.all_reduce(
                          in[d], out[d], static_cast<std::size_t>(count),
                          NcclApi::kUint32, NcclApi::kSum, comms[d], s_[d]),
                      "ncclAllReduce");
        }
        grp.finish();
    }

    void allreduce_sum_i64(const i64* const* in, i64* const* out,
                           i64* const* /*scratch*/, i64 count) override {
        const int P = parts();
        if (count <= 0) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int d = 0; d < P; ++d) {
            set(d);
            grp.check(api_.all_reduce(
                          in[d], out[d], static_cast<std::size_t>(count),
                          NcclApi::kInt64, NcclApi::kSum, comms[d], s_[d]),
                      "ncclAllReduce");
        }
        grp.finish();
    }

    void gatherv(int root, const void* const* send, int elem, const i64* counts,
                 void* recv) override {
        const int P = parts();
        std::vector<i64> displ(static_cast<std::size_t>(P) + 1, 0);
        for (int q = 0; q < P; ++q)
            displ[static_cast<std::size_t>(q + 1)] =
                displ[static_cast<std::size_t>(q)] + counts[q];
        if (counts[root] > 0) {
            void* dst = at(recv, displ[root] * elem);
            if (dst != send[root]) {
                set(root);
                cuda_check(cudaMemcpyAsync(dst, send[root], counts[root] * elem,
                                           cudaMemcpyDeviceToDevice, s_[root]),
                           "leiden: nccl self gatherv");
            }
        }
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int q = 0; q < P; ++q) {
            if (q == root || counts[q] <= 0) continue;
            const std::size_t bytes =
                static_cast<std::size_t>(counts[q] * elem);
            set(q);
            grp.check(api_.send(send[q], bytes, NcclApi::kUint8, root, comms[q],
                                s_[q]),
                      "ncclSend");
            set(root);
            grp.check(api_.recv(at(recv, displ[q] * elem), bytes,
                                NcclApi::kUint8, q, comms[root], s_[root]),
                      "ncclRecv");
        }
        grp.finish();
    }

    void alltoallv_batch(const AllToAllVSpec* specs, int n_specs) override {
        const int P = parts();
        // Precompute displacements [spec][q][p].
        std::vector<std::vector<i64>> displ(
            static_cast<std::size_t>(n_specs),
            std::vector<i64>(static_cast<std::size_t>(P) * P, 0));
        for (int s = 0; s < n_specs; ++s) {
            const AllToAllVSpec& sp = specs[s];
            for (int q = 0; q < P; ++q) {
                i64 acc = 0;
                for (int p = 0; p < P; ++p) {
                    const std::size_t pq = static_cast<std::size_t>(p) * P + q;
                    displ[static_cast<std::size_t>(s)][pq] = acc;
                    const i64 cnt = sp.counts[pq];
                    if (p == q && cnt > 0) {
                        void* dst = at(sp.recv_ptrs[q], acc * sp.elem);
                        if (dst != sp.send_ptrs[pq]) {
                            set(q);
                            cuda_check(cudaMemcpyAsync(
                                           dst, sp.send_ptrs[pq], cnt * sp.elem,
                                           cudaMemcpyDeviceToDevice, s_[q]),
                                       "leiden: nccl self a2av");
                        }
                    }
                    acc += cnt;
                }
            }
        }
        if (P <= 1) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int s = 0; s < n_specs; ++s) {
            const AllToAllVSpec& sp = specs[s];
            for (int d = 0; d < P; ++d) {
                set(d);
                for (int q = 0; q < P; ++q) {
                    if (q == d) continue;
                    const std::size_t dq = static_cast<std::size_t>(d) * P + q;
                    const i64 sc = sp.counts[dq];
                    if (sc > 0)
                        grp.check(
                            api_.send(sp.send_ptrs[dq],
                                      static_cast<std::size_t>(sc * sp.elem),
                                      NcclApi::kUint8, q, comms[d], s_[d]),
                            "ncclSend");
                    const std::size_t qd = static_cast<std::size_t>(q) * P + d;
                    const i64 rc = sp.counts[qd];
                    if (rc > 0) {
                        const i64 disp = displ[static_cast<std::size_t>(s)][qd];
                        grp.check(
                            api_.recv(at(sp.recv_ptrs[d], disp * sp.elem),
                                      static_cast<std::size_t>(rc * sp.elem),
                                      NcclApi::kUint8, q, comms[d], s_[d]),
                            "ncclRecv");
                    }
                }
            }
        }
        grp.finish();
    }

    void send_recv_pairs(const PairCopy* pairs, int n_pairs,
                         const void* const* send, void* const* recv,
                         i64 bytes) override {
        if (n_pairs <= 0 || bytes <= 0) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int k = 0; k < n_pairs; ++k) {
            const int src = pairs[k].src;
            const int dst = pairs[k].dst;
            set(src);
            grp.check(api_.send(send[src], static_cast<std::size_t>(bytes),
                                NcclApi::kUint8, dst, comms[src], s_[src]),
                      "ncclSend");
            set(dst);
            grp.check(api_.recv(recv[dst], static_cast<std::size_t>(bytes),
                                NcclApi::kUint8, src, comms[dst], s_[dst]),
                      "ncclRecv");
        }
        grp.finish();
    }

    void bcast(int root, void* const* bufs, i64 bytes) override {
        const int P = parts();
        if (P <= 1 || bytes <= 0) return;
        NcclGroupGuard grp = begin_group();
        const auto& comms = grp.comms();
        for (int d = 0; d < P; ++d) {
            set(d);
            grp.check(api_.broadcast(bufs[d], bufs[d],
                                     static_cast<std::size_t>(bytes),
                                     NcclApi::kUint8, root, comms[d], s_[d]),
                      "ncclBroadcast");
        }
        grp.finish();
    }

   private:
    PartResources& res_;
    const NcclApi& api_;
    const std::vector<int>& dev_;
    const std::vector<cudaStream_t>& s_;

    NcclGroupGuard begin_group() {
        auto comms = res_.snapshot_nccl_comms();
        if (comms.size() != dev_.size()) {
            int err = NcclApi::kSuccess;
            bool oom = false;
            std::string detail;
            if (res_.check_and_abort_nccl(&err, &oom, &detail)) {
                api_.throw_error(err, "leiden_mg: ncclCommGetAsyncError", oom,
                                 detail);
            }
            if (res_.peer_faulted.load(std::memory_order_acquire)) {
                throw PeerFaultAbort{};
            }
            throw std::runtime_error(
                "leiden_mg: NCCL communicators unavailable");
        }
        return NcclGroupGuard(api_, res_, std::move(comms));
    }

    static void* at(const void* p, i64 off) {
        return static_cast<char*>(const_cast<void*>(p)) + off;
    }
    void set(int i) {
        cuda_check(cudaSetDevice(dev_[static_cast<std::size_t>(i)]),
                   "leiden: cudaSetDevice");
    }
};

inline std::string parse_mg_backend_env() {
    const char* env = std::getenv("RSC_LEIDEN_MG_BACKEND");
    const std::string mode = (env && env[0]) ? std::string(env) : "auto";
    if (mode != "auto" && mode != "peer" && mode != "nccl" && mode != "host") {
        throw std::invalid_argument(
            "leiden_mg: invalid RSC_LEIDEN_MG_BACKEND='" + mode +
            "' (expected one of: auto, peer, nccl, host)");
    }
    return mode;
}

// Selects Exchange backend based on RSC_LEIDEN_MG_BACKEND
// (auto|peer|host|nccl).
inline std::unique_ptr<Exchange> make_mg_exchange(PartResources& res,
                                                  bool peer) {
    const std::string mode = parse_mg_backend_env();
    if (mode == "host") {
        return std::make_unique<PeerRingExchange>(res, /*peer=*/false);
    }
    if (mode == "peer") {
        if (!peer && res.has_multiple_physical_devices()) {
            throw std::runtime_error(
                "leiden_mg: RSC_LEIDEN_MG_BACKEND=peer requested, but P2P "
                "peer access is unavailable");
        }
        return std::make_unique<PeerRingExchange>(res, peer);
    }
    if (mode == "nccl") {
        if (res.dev.size() < 2 || !res.distinct_devices()) {
            throw std::invalid_argument(
                "leiden_mg: RSC_LEIDEN_MG_BACKEND=nccl requires at least 2 "
                "distinct GPUs");
        }
        (void)res.ensure_nccl(/*required=*/true);
        return std::make_unique<NcclExchange>(res);
    }
    // mode == "auto": prefer PeerRingExchange when P2P works on P <= 2;
    // prefer NCCL on P >= 4 or when P2P is unavailable (if libnccl is present).
    const bool prefer_nccl =
        (res.dev.size() >= 4 || (!peer && res.dev.size() >= 2)) &&
        res.distinct_devices();
    if (prefer_nccl && res.ensure_nccl(/*required=*/false))
        return std::make_unique<NcclExchange>(res);
    return std::make_unique<PeerRingExchange>(res, peer);
}

// Partition p stores local offsets indptr_local[0..n_local] starting at 0 and
// ending at nnz[p].
inline void check_partition_rows(const std::vector<const i64*>& ip,
                                 const std::vector<int>& devices,
                                 const std::vector<i64>& bounds,
                                 const std::vector<i64>& nnz) {
    bool ok = true;
    for (std::size_t p = 0; p < ip.size() && ok; ++p) {
        const i64 n_local = bounds[p + 1] - bounds[p];
        i64 v0 = -1, v1 = -1;
        cuda_check(cudaSetDevice(devices[p]), "leiden: cudaSetDevice");
        cuda_check(cudaMemcpy(&v0, ip[p], sizeof(i64), cudaMemcpyDeviceToHost),
                   "leiden_mg: partition offsets");
        cuda_check(cudaMemcpy(&v1, ip[p] + n_local, sizeof(i64),
                              cudaMemcpyDeviceToHost),
                   "leiden_mg: partition offsets");
        ok = v0 == 0 && v1 == nnz[p];
    }
    if (!ok)
        throw std::invalid_argument(
            "leiden_mg: indptrs[p] must hold the rows [bounds[p], "
            "bounds[p + 1]) only");
}

inline nb::dict call_leiden_mg(
    const std::vector<nb::ndarray<const i64, nb::c_contig>>& indptrs,
    const std::vector<nb::ndarray<const int, nb::c_contig>>& indices,
    const std::vector<any_ro_array>& data, const std::vector<int>& devices,
    const std::vector<i64>& bounds, bool use_weights, const nb::dict& check,
    std::vector<nb::ndarray<std::uint8_t, nb::c_contig>>& workspaces, bool peer,
    host_labels& labels_out, const std::vector<double>& resolutions,
    const std::vector<std::uint32_t>& seeds, int n_iterations,
    const optional_gpu_array<const int>& init, const nb::object& arena_alloc,
    const nb::object& arena_free, bool low_memory, i64 handoff_edges,
    bool validated = false) {
    const std::size_t P = indptrs.size();
    if (P < 1) throw std::invalid_argument("leiden_mg: at least 1 partition");
    (void)parse_mg_backend_env();
    if (indices.size() != P || data.size() != P || devices.size() != P ||
        bounds.size() != P + 1)
        throw std::invalid_argument(
            "leiden_mg: indptrs, indices, data, devices and P + 1 bounds");
    int dev_count = 0;
    cuda_check(cudaGetDeviceCount(&dev_count), "leiden_mg: cudaGetDeviceCount");
    const i64 n = bounds[P];
    if (n < 0 || n >= kMaxVertices - 1)
        throw std::invalid_argument("leiden: n must be < 2^30 - 1");
    if (bounds[0] != 0)
        throw std::invalid_argument("leiden_mg: bounds must run from 0 to n");
    std::vector<i64> nnz(P);
    i64 nnz_total = 0;
    const bool data_f32 = check_data_is_f32(data[0]);
    for (std::size_t p = 0; p < P; ++p) {
        if (devices[p] < 0 || devices[p] >= dev_count)
            throw std::invalid_argument("leiden_mg: invalid device id");
        check_gpu_array_device(indptrs[p], devices[p], "indptrs");
        check_gpu_array_device(indices[p], devices[p], "indices");
        check_gpu_array_device(data[p], devices[p], "data");
        if (indptrs[p].size() > 0)
            check_ptr_alignment(indptrs[p].data(), alignof(i64), "indptrs");
        if (indices[p].size() > 0)
            check_ptr_alignment(indices[p].data(), alignof(int), "indices");
        if (check_data_is_f32(data[p]) != data_f32)
            throw std::invalid_argument(
                "leiden_mg: all partitions must share the same data dtype");
        if (bounds[p + 1] < bounds[p] ||
            (p > 0 && bounds[p] % kWarp != 0 && bounds[p] != n))
            throw std::invalid_argument(
                "leiden_mg: bounds must be non-decreasing multiples of 32 "
                "(or n)");
        const i64 n_local = bounds[p + 1] - bounds[p];
        if (indptrs[p].ndim() != 1 ||
            static_cast<i64>(indptrs[p].size()) != n_local + 1)
            throw std::invalid_argument(
                "leiden_mg: indptrs[p] must hold the rows [bounds[p], "
                "bounds[p + 1]) only (length n_local + 1)");
        if (indices[p].ndim() != 1 || data[p].ndim() != 1)
            throw std::invalid_argument(
                "leiden_mg: indices[p] and data[p] must be 1-D arrays");
        nnz[p] = static_cast<i64>(indices[p].size());
        if (static_cast<i64>(data[p].size()) != nnz[p])
            throw std::invalid_argument(
                "data and indices must have equal length");
        nnz_total += nnz[p];
    }
    const std::size_t n_res = resolutions.size();
    if (n_res == 0 || seeds.size() != n_res)
        throw std::invalid_argument(
            "one seed per resolution (at least one) is required");
    for (double g : resolutions) check_gamma(g);
    if (!(n_iterations == -1 ||
          (n_iterations >= 1 && n_iterations < (1 << 16))))
        throw std::invalid_argument(
            "n_iterations must be a positive integer or -1");
    const bool run = !workspaces.empty();
    if (run && (arena_alloc.is_none() || arena_free.is_none()))
        throw std::invalid_argument("a run needs arena_alloc and arena_free");
    if (run && workspaces.size() != P)
        throw std::invalid_argument("leiden_mg: one workspace per partition");
    if (run) {
        for (std::size_t p = 0; p < P; ++p) {
            check_gpu_array_device(workspaces[p], devices[p], "workspaces");
            if (workspaces[p].ndim() != 1)
                throw std::invalid_argument(
                    "leiden_mg: workspaces[p] must be a 1-D GPU array");
            if (workspaces[p].size() > 0)
                check_ptr_alignment(workspaces[p].data(), kAlign, "workspaces");
        }
    }
    if (init) {
        check_gpu_array_device(*init, devices[0], "initial_membership");
        if (init->size() > 0)
            check_ptr_alignment(init->data(), alignof(int),
                                "initial_membership");
    }
    if (run != labels_out.has_value())
        throw std::invalid_argument("workspaces and labels_out go together");
    if (labels_out &&
        (labels_out->ndim() != 2 || labels_out->shape(0) != n_res ||
         static_cast<i64>(labels_out->shape(1)) != n))
        throw std::invalid_argument(
            "labels_out must have shape (len(resolutions), n)");
    if (labels_out && labels_out->size() > 0)
        check_ptr_alignment(labels_out->data(), alignof(int), "labels_out");
    if (init && static_cast<i64>(init->size()) != n)
        throw std::invalid_argument("initial_membership must have n entries");
    DriverInput in;
    in.n = n;
    in.nnz = nnz_total;
    in.use_weights = use_weights;
    in.info = info_from_dict(check);
    throw_structure_errors(in.info.flags);
    if (in.info.flags & (kFlagNegative | kFlagNonFinite))
        throw std::invalid_argument(
            "leiden: adjacency weights must be finite and non-negative");
    if (in.info.flags & (kFlagNonCanonical | kFlagAsymmetric))
        throw std::invalid_argument(
            "leiden: input must be canonical and symmetric (run canonicalize / "
            "A + A.T first)");
    if (in.info.n_counted < 0 || in.info.n_counted >= kMaxCountedEntries)
        throw std::invalid_argument("leiden: nnz_counted out of range");
    in.gammas = resolutions;
    in.seeds.assign(seeds.begin(), seeds.end());
    in.init = init ? init->data() : nullptr;
    in.labels_out = labels_out ? labels_out->data() : nullptr;
    DriverParams dp;
    dp.n_iterations = n_iterations;
    dp.max_replicas = 1;
    dp.low_memory = low_memory;
    dp.handoff_edges = handoff_edges;
    LayoutParams lp;
    lp.n = n;
    lp.wkind = call_wkind(in.info, use_weights, data_f32, resolutions);
    lp.subrounds = kNumSubrounds;
    lp.borrow_indptr = true;
    lp.partitioned = true;
    std::vector<Part> parts(P);
    nb::dict d;
    nb::list need;
    RestoreDevice restore;
    for (std::size_t p = 0; p < P; ++p) {
        cuda_check(cudaSetDevice(devices[p]), "leiden: cudaSetDevice");
        lp.nnz = nnz[p];
        lp.n_local = bounds[p + 1] - bounds[p];
        parts[p].L = make_layout(lp, run ? workspaces[p].data() : nullptr);
        need.append(parts[p].L.total);
        if (run && parts[p].L.total > workspaces[p].size())
            throw std::invalid_argument(
                "leiden_mg: workspace too small for its layout");
    }
    d["required_bytes"] = need;
    if (!run) {
        d["status"] = "size";
        return d;
    }
    std::vector<const i64*> ip(P);
    std::vector<const int*> ix(P);
    std::vector<const void*> wd(P);
    for (std::size_t p = 0; p < P; ++p) {
        ip[p] = indptrs[p].data();
        ix[p] = indices[p].data();
        wd[p] = data[p].data();
    }
    std::vector<ArenaGrower> growers(P);
    DriverResult out;
    const char* backend_used = "";
    int max_slabs = 0;
    i64 max_recv_bytes = 0;
    {
        nb::gil_scoped_release release;
        PartResourcesLease res(devices);
        cudaError_t sync_err = cudaSuccess;
        try {
            res->peer_faulted.store(false, std::memory_order_release);
            if (validated) {
                check_partition_rows(ip, devices, bounds, nnz);
            } else {
                validate_partition_csr(ip, ix, devices, bounds, nnz,
                                       "leiden_mg");
            }
            for (std::size_t p = 0; p < P; ++p) {
                Part& part = parts[p];
                part.global = static_cast<int>(p);
                part.device = devices[p];
                part.s = res->s[p];
                part.pinned =
                    static_cast<char*>(res->pinned) + p * kPinnedBytes;
                part.h_poll = res->h_poll ? &res->h_poll[p] : nullptr;
                part.d_poll = p < res->d_poll.size() ? res->d_poll[p] : nullptr;
                part.poll_gen = &res->poll_gen;
                part.v0 = bounds[p];
                part.v1 = bounds[p + 1];
                part.nnz = nnz[p];
                part.L.pinned = part.pinned;
                growers[p] = python_grower(arena_alloc, arena_free, devices[p],
                                           res->s[p]);
                growers[p].on_unwind = [](void* ctx) noexcept {
                    static_cast<PartResources*>(ctx)->abort_on_peer_fault();
                };
                growers[p].on_unwind_ctx = res.ptr.get();
                part.L.arena.grow = &growers[p];
            }
            std::unique_ptr<Exchange> ex = make_mg_exchange(*res, peer);
            backend_used = ex->backend_name();
            const PartitionedDriver::Quantize quantize = [&](Part& part,
                                                             double gamma) {
                const std::size_t p = static_cast<std::size_t>(part.global);
                return run_quantize(IdxPtr{ip[p], true}, IdxPtr{ix[p], false},
                                    wd[p], data_f32, n, part.nnz, use_weights,
                                    gamma, in.info, part.L, ClassThresholds{},
                                    part.s, part.v0, part.v1);
            };
            {
                PartitionedDriver drv(parts, *ex, dp, n, bounds);
                drv.run(in, quantize, out);
                max_slabs = drv.max_slabs();
                max_recv_bytes = drv.max_recv_bytes();
            }
            int nccl_err = NcclApi::kSuccess;
            bool nccl_oom = false;
            std::string nccl_detail;
            sync_err = res->synchronize(&nccl_err, &nccl_oom, &nccl_detail);
            if (nccl_err == NcclApi::kSuccess && sync_err == cudaSuccess) {
                for (Part& p : parts) p.L.arena.reset();
                res.mark_healthy();
            } else {
                const bool oom =
                    nccl_oom || (nccl_err != NcclApi::kSuccess &&
                                 NcclApi::instance().detect_oom(&devices));
                res->abort_and_sync();
                for (Part& p : parts) p.L.arena.reset_nothrow();
                res.discard();
                if (nccl_err != NcclApi::kSuccess) {
                    NcclApi::instance().throw_error(
                        nccl_err, "leiden_mg: ncclCommGetAsyncError", oom,
                        nccl_detail);
                }
                cuda_check(sync_err, "leiden_mg: stream sync");
            }
        } catch (...) {
            if (res.ptr) {
                res->abort_and_sync();
                for (Part& p : parts) p.L.arena.reset_nothrow();
                res.discard();
            } else {
                for (Part& p : parts) p.L.arena.reset_nothrow();
            }
            cudaGetLastError();
            throw;
        }
    }
    d["status"] = "ok";
    d["backend"] = backend_used;
    d["max_slabs"] = max_slabs;
    d["max_recv_bytes"] = max_recv_bytes;
    nb::list q, k;
    for (const ResolutionResult& x : out.res) {
        q.append(x.modularity);
        k.append(x.n_clusters);
    }
    d["modularity"] = q;
    d["n_clusters"] = k;
    return d;
}

// Level 0 split into P = len(indptrs) row ranges [bounds[p], bounds[p + 1]),
// partition p on devices[p] (several may share one): indptrs[p] holds local
// int64 offsets of length (bounds[p + 1] - bounds[p] + 1) starting at 0 and
// ending at len(indices[p]), indices[p] / data[p] its entries. `check`: merged
// ingest_check of the whole graph. Without workspaces the call only sizes them.
//
// Stream readiness precondition: `leiden_mg` executes on its own internal
// non-blocking CUDA streams per partition, so all caller-supplied GPU inputs
// (`indptrs`, `indices`, `data`, `initial_membership`) and `workspaces` must
// already be ready (producer streams synchronized) before invoking `leiden_mg`.
inline void register_mg(nb::module_& m) {
    m.def(
        "leiden_mg",
        [](std::vector<nb::ndarray<const i64, nb::c_contig>> indptrs,
           std::vector<nb::ndarray<const int, nb::c_contig>> indices,
           std::vector<any_ro_array> data, std::vector<int> devices,
           std::vector<long long> bounds, bool use_weights, nb::dict check,
           std::vector<nb::ndarray<std::uint8_t, nb::c_contig>> workspaces,
           bool peer, host_labels labels_out, std::vector<double> resolutions,
           std::vector<std::uint32_t> seeds, int n_iterations,
           optional_gpu_array<const int> initial_membership,
           nb::object arena_alloc, nb::object arena_free, bool low_memory,
           long long handoff_edges, bool validated) {
            return call_leiden_mg(
                indptrs, indices, data, devices,
                std::vector<i64>(bounds.begin(), bounds.end()), use_weights,
                check, workspaces, peer, labels_out, resolutions, seeds,
                n_iterations, initial_membership, arena_alloc, arena_free,
                low_memory, static_cast<i64>(handoff_edges), validated);
        },
        "indptrs"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "devices"_a, "bounds"_a, "use_weights"_a,
        "check"_a, "workspaces"_a.noconvert(), "peer"_a,
        "labels_out"_a.noconvert().none() = nb::none(), "resolutions"_a,
        "seeds"_a, "n_iterations"_a,
        "initial_membership"_a.noconvert().none() = nb::none(),
        "arena_alloc"_a = nb::none(), "arena_free"_a = nb::none(),
        "low_memory"_a = false, "handoff_edges"_a = -1ll, "validated"_a = false,
        "Run partitioned multi-GPU Leiden on internal non-blocking streams. "
        "All caller-supplied GPU inputs (indptrs, indices, data, "
        "initial_membership) and workspaces must be ready (producer streams "
        "synchronized) before calling leiden_mg.");
    m.def(
        "clear_mg_cache",
        [](int device) {
            nb::gil_scoped_release rel;
            RestoreDevice restore(/*strict=*/false);
            mg_resource_pool().clear(device);
        },
        "device"_a = -1);
    m.def(
        "clear_idle_mg_cache",
        [](int device) {
            nb::gil_scoped_release rel;
            RestoreDevice restore(/*strict=*/false);
            return mg_resource_pool().clear_idle(device);
        },
        "device"_a = -1);
    m.def(
        "has_mg_cache",
        [](int device) { return mg_resource_pool().has_device(device); },
        "device"_a = -1);
    m.def(
        "mg_cache_bytes",
        [](int device) { return mg_resource_pool().cached_bytes(device); },
        "device"_a = -1);
    m.def("set_nccl_lib_path",
          [](const std::string& path) { NcclApi::set_hint_path(path); });
    m.def("nccl_available", []() {
        return NcclApi::instance().loaded.load(std::memory_order_acquire);
    });
    m.def("_test_mg_cache_size",
          []() { return mg_resource_pool().idle_count(); });
    m.def("_test_nccl_msg_indicates_oom", [](const std::string& msg) {
        return NcclApi::msg_indicates_oom(msg.c_str());
    });
    m.def("_test_nccl_throw_error", [](const std::string& detail) {
        NcclApi::instance().throw_error(2, "leiden_mg: ncclCommInitAll",
                                        /*oom=*/false, detail);
    });
    m.def(
        "_test_plan_seg_slabs",
        [](nb::ndarray<const i64, nb::c_contig> seg_lens, long long max_entries,
           int device) -> nb::tuple {
            if (seg_lens.ndim() != 1) {
                throw std::invalid_argument(
                    "leiden: seg_lens must be a 1-D int64 array");
            }
            if (max_entries < 1) {
                throw std::invalid_argument("leiden: max_entries must be >= 1");
            }
            const int P = 2;
            const i64 cost_per_row = 8ll * static_cast<i64>(P) + 12ll;
            if (max_entries > std::numeric_limits<i64>::max() / cost_per_row) {
                throw std::invalid_argument("leiden: max_entries overflows");
            }
            const i64 cost_cap = static_cast<i64>(max_entries) * cost_per_row;
            int ndev = 0;
            cuda_check(cudaGetDeviceCount(&ndev), "leiden: cudaGetDeviceCount");
            if (device < 0 || device >= ndev) {
                throw std::invalid_argument("leiden: invalid CUDA device");
            }
            const std::size_t n_segs_sz = seg_lens.size();
            constexpr std::size_t kMaxTestPlanSegs =
                static_cast<std::size_t>(std::numeric_limits<int>::max() / 2);
            if (n_segs_sz > kMaxTestPlanSegs) {
                throw nb::value_error(
                    "leiden: seg_lens length exceeds safe int32 range");
            }
            const int n_segs = static_cast<int>(n_segs_sz);
            const bool is_gpu = is_gpu_device_type(seg_lens.device_type());
            if (!is_gpu && seg_lens.device_type() != nb::device::cpu::value) {
                throw std::invalid_argument(
                    "leiden: seg_lens must be a CPU or CUDA int64 array");
            }
            if (is_gpu) {
                check_gpu_array_device(seg_lens, device, "seg_lens");
            }
            if (n_segs > 0) {
                check_ptr_alignment(seg_lens.data(), alignof(i64), "seg_lens");
            }

            RestoreDevice restore;
            cuda_check(cudaSetDevice(device), "leiden: test plan set device");
            auto cupy = nb::module_::import_("cupy");
            auto empty = cupy.attr("empty");
            cudaStream_t stream =
                reinterpret_cast<cudaStream_t>(nb::cast<std::uintptr_t>(
                    cupy.attr("cuda").attr("get_current_stream")().attr(
                        "ptr")));

            if (n_segs == 0) {
                return nb::make_tuple(empty(0, "int32"), empty(0, "int32"),
                                      empty(0, "int64"), empty(0, "int64"));
            }

            std::vector<i64> h_lens(n_segs_sz);
            if (is_gpu) {
                nb::gil_scoped_release rel;
                cuda_check(cudaMemcpyAsync(h_lens.data(), seg_lens.data(),
                                           n_segs_sz * sizeof(i64),
                                           cudaMemcpyDeviceToHost, stream),
                           "leiden: test plan seg_lens d2h");
                cuda_check(cudaStreamSynchronize(stream),
                           "leiden: test plan seg_lens sync");
            } else {
                std::memcpy(h_lens.data(), seg_lens.data(),
                            n_segs_sz * sizeof(i64));
            }

            std::vector<i64> h_sa(n_segs_sz);
            std::vector<i64> h_sb(n_segs_sz);
            const i64 max_rows =
                (std::numeric_limits<i64>::max() - cost_cap) / cost_per_row;
            i64 total_rows = 0;
            i64 max_total_slabs = 0;
            for (std::size_t j = 0; j < n_segs_sz; ++j) {
                const i64 len = h_lens[j];
                if (len < 0) {
                    throw std::invalid_argument(
                        "leiden: seg_lens entries must be non-negative");
                }
                if (len > max_rows - total_rows) {
                    throw std::invalid_argument(
                        "leiden: total segment length overflows cost budget");
                }
                h_sa[j] = total_rows;
                total_rows += len;
                h_sb[j] = total_rows;
                if (len > 0) {
                    const i64 slabs_j =
                        (len - 1) / static_cast<i64>(max_entries) + 1;
                    if (slabs_j >
                        static_cast<i64>(std::numeric_limits<int>::max()) -
                            max_total_slabs) {
                        throw std::invalid_argument(
                            "leiden: total slabs exceed int32 range");
                    }
                    max_total_slabs += slabs_j;
                }
            }

            nb::object ep_obj =
                cupy.attr("arange")(total_rows + 1, "dtype"_a = "int64");
            nb::object sa_obj = empty(n_segs, "int64");
            nb::object sb_obj = empty(n_segs, "int64");
            nb::object seg_cnt_obj = empty(n_segs, "int32");
            nb::object offs_obj = empty(n_segs, "int32");
            auto ep_arr =
                nb::cast<nb::ndarray<const i64, nb::c_contig>>(ep_obj);
            auto sa_arr = nb::cast<nb::ndarray<i64, nb::c_contig>>(sa_obj);
            auto sb_arr = nb::cast<nb::ndarray<i64, nb::c_contig>>(sb_obj);
            auto cnt_arr =
                nb::cast<nb::ndarray<int, nb::c_contig>>(seg_cnt_obj);
            auto off_arr = nb::cast<nb::ndarray<int, nb::c_contig>>(offs_obj);

            std::size_t scan_bytes = 0;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           nullptr, scan_bytes, cnt_arr.data(), off_arr.data(),
                           n_segs, stream),
                       "leiden: test plan scan temp");
            nb::object tmp_obj =
                empty(scan_bytes > 0 ? scan_bytes : 1, "uint8");
            auto tmp_arr =
                nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(tmp_obj);

            int last_off = 0;
            int last_cnt = 0;
            {
                nb::gil_scoped_release rel;
                cuda_check(cudaMemcpyAsync(sa_arr.data(), h_sa.data(),
                                           n_segs_sz * sizeof(i64),
                                           cudaMemcpyHostToDevice, stream),
                           "leiden: test plan seg_a h2d");
                cuda_check(cudaMemcpyAsync(sb_arr.data(), h_sb.data(),
                                           n_segs_sz * sizeof(i64),
                                           cudaMemcpyHostToDevice, stream),
                           "leiden: test plan seg_b h2d");
                const unsigned g = grid_items(n_segs);
                part_count_seg_slabs_kernel<<<g, kBlock, 0, stream>>>(
                    ep_arr.data(), sa_arr.data(), sb_arr.data(), n_segs, P,
                    cost_cap, cnt_arr.data());
                CUDA_CHECK_LAST_ERROR(part_count_seg_slabs_kernel);
                cuda_check(cub::DeviceScan::ExclusiveSum(
                               tmp_arr.data(), scan_bytes, cnt_arr.data(),
                               off_arr.data(), n_segs, stream),
                           "leiden: test plan exclusive sum");
                cuda_check(cudaMemcpyAsync(
                               &last_off, off_arr.data() + (n_segs - 1),
                               sizeof(int), cudaMemcpyDeviceToHost, stream),
                           "leiden: test plan last off d2h");
                cuda_check(cudaMemcpyAsync(
                               &last_cnt, cnt_arr.data() + (n_segs - 1),
                               sizeof(int), cudaMemcpyDeviceToHost, stream),
                           "leiden: test plan last cnt d2h");
                cuda_check(cudaStreamSynchronize(stream),
                           "leiden: test plan count sync");
            }

            const i64 total_slabs =
                static_cast<i64>(last_off) + static_cast<i64>(last_cnt);
            if (total_slabs < 0 || total_slabs > max_total_slabs) {
                throw std::runtime_error(
                    "leiden: test plan unexpected slab count");
            }
            nb::object out_s0_obj = empty(total_slabs, "int64");
            nb::object out_s1_obj = empty(total_slabs, "int64");
            if (total_slabs > 0) {
                auto s0_arr =
                    nb::cast<nb::ndarray<i64, nb::c_contig>>(out_s0_obj);
                auto s1_arr =
                    nb::cast<nb::ndarray<i64, nb::c_contig>>(out_s1_obj);
                nb::gil_scoped_release rel;
                const unsigned g = grid_items(n_segs);
                part_fill_seg_slabs_kernel<<<g, kBlock, 0, stream>>>(
                    ep_arr.data(), sa_arr.data(), sb_arr.data(), off_arr.data(),
                    n_segs, P, cost_cap, s0_arr.data(), s1_arr.data());
                CUDA_CHECK_LAST_ERROR(part_fill_seg_slabs_kernel);
                cuda_check(cudaStreamSynchronize(stream),
                           "leiden: test plan fill sync");
            }
            return nb::make_tuple(seg_cnt_obj, offs_obj, out_s0_obj,
                                  out_s1_obj);
        },
        "seg_lens"_a.noconvert(), "max_entries"_a, "device"_a = 0);
    m.def("_test_grid_items_threads", [](long long n) {
        return static_cast<long long>(grid_items(static_cast<i64>(n))) *
               static_cast<long long>(kBlock);
    });
}

}  // namespace leiden
