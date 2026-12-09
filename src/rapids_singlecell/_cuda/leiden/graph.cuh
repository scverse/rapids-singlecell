#pragma once

// Explicit CUDA graphs for the per-level phases. A list of KernelCalls runs as
// stream launches or as a GraphChain, a DAG of kernel nodes (stream capture
// fails on rsc's legacy NULL stream) instantiated once per call and replayed
// with updated nodes.
// Replays start kernels ~0.6 us apart instead of ~2 us (GB10), bitwise equal.

#include <cstring>
#include <type_traits>

#include "numerics.cuh"

namespace leiden {

constexpr int kCallMaxArgs = 24;
constexpr std::size_t kCallArgBytes = 512;

// One kernel launch, its arguments stored as the kernel's parameter types.
class KernelCall {
   public:
    template <typename... P, typename... A>
    void set(bool enabled, void (*f)(P...), dim3 grid, dim3 block,
             unsigned smem, const A&... a) {
        static_assert(sizeof...(P) == sizeof...(A),
                      "KernelCall: argument count does not match the kernel");
        static_assert(sizeof...(P) <= kCallMaxArgs,
                      "KernelCall: too many args");
        enabled_ = enabled;
        func_ = reinterpret_cast<const void*>(f);
        grid_ = grid;
        block_ = block;
        smem_ = smem;
        nargs_ = 0;
        std::size_t off = 0;
        (put<std::remove_cv_t<P>>(off, a), ...);
        used_ = static_cast<unsigned short>(off);
    }

    // Same launch (function, geometry and argument bytes).
    bool same(const KernelCall& o) const {
        return enabled_ == o.enabled_ && func_ == o.func_ &&
               grid_.x == o.grid_.x && grid_.y == o.grid_.y &&
               grid_.z == o.grid_.z && block_.x == o.block_.x &&
               block_.y == o.block_.y && block_.z == o.block_.z &&
               smem_ == o.smem_ && nargs_ == o.nargs_ && used_ == o.used_ &&
               std::memcmp(store_, o.store_, used_) == 0;
    }

    bool enabled() const {
        return enabled_;
    }

    // Kernel-node parameters; `args` (kCallMaxArgs) must outlive the result.
    cudaKernelNodeParams params(void** args) const {
        for (int i = 0; i < nargs_; ++i)
            args[i] = const_cast<unsigned char*>(store_ + off_[i]);
        cudaKernelNodeParams p{};
        p.func = const_cast<void*>(func_);
        p.gridDim = grid_;
        p.blockDim = block_;
        p.sharedMemBytes = smem_;
        p.kernelParams = args;
        p.extra = nullptr;
        return p;
    }

    void launch(cudaStream_t s) const {
        if (!enabled_) return;
        void* args[kCallMaxArgs];
        params(args);
        cuda_check(cudaLaunchKernel(func_, grid_, block_, args, smem_, s),
                   "leiden: kernel launch");
    }

   private:
    template <typename T, typename U>
    void put(std::size_t& off, const U& v) {
        const T t = v;  // implicit conversion to the parameter type
        off = (off + alignof(T) - 1) / alignof(T) * alignof(T);
        if (off + sizeof(T) > kCallArgBytes)
            throw std::logic_error("KernelCall: argument storage exceeded");
        std::memcpy(store_ + off, &t, sizeof(T));
        off_[nargs_++] = static_cast<unsigned short>(off);
        off += sizeof(T);
    }

    bool enabled_ = false;
    const void* func_ = nullptr;
    dim3 grid_{1, 1, 1};
    dim3 block_{1, 1, 1};
    unsigned smem_ = 0;
    int nargs_ = 0;
    unsigned short used_ = 0;  // argument bytes
    unsigned short off_[kCallMaxArgs] = {};
    alignas(16) unsigned char store_[kCallArgBytes] = {};
};

inline void launch_calls(const KernelCall* calls, int count, cudaStream_t s) {
    for (int i = 0; i < count; ++i) calls[i].launch(s);
}

// deps[i]: the earlier calls that call i waits for (stream order satisfies it).
using GraphDeps = std::vector<std::vector<int>>;

// A DAG of kernel nodes, built on the first launch (or a new topology), then
// replayed with updated arguments and enabled flags.
class GraphChain {
   public:
    GraphChain() = default;
    GraphChain(const GraphChain&) = delete;
    GraphChain& operator=(const GraphChain&) = delete;
    ~GraphChain() {
        reset();
    }

    void launch(const KernelCall* calls, int count, const GraphDeps& deps,
                cudaStream_t s) {
        in_.assign(calls, calls + count);
        const bool rebuild =
            !exec_ || static_cast<int>(nodes_.size()) != count || deps_ != deps;
        if (rebuild) {
            build(count, deps);
        } else {
            update(count);
        }
        cuda_check(cudaGraphLaunch(exec_, s), "leiden: graph launch");
    }

    // In-flight launches complete first (the runtime defers the free).
    void reset() {
        if (exec_) cudaGraphExecDestroy(exec_);
        if (graph_) cudaGraphDestroy(graph_);
        exec_ = nullptr;
        graph_ = nullptr;
        nodes_.clear();
        on_.clear();
        cur_.clear();
        deps_.clear();
    }

   private:
    void build(int count, const GraphDeps& deps) {
        reset();
        if (static_cast<int>(deps.size()) != count)
            throw std::logic_error("GraphChain: one dependency list per call");
        try {
            cuda_check(cudaGraphCreate(&graph_, 0), "leiden: graph create");
            nodes_.assign(static_cast<std::size_t>(count), nullptr);
            on_.assign(static_cast<std::size_t>(count), 1);
            void* args[kCallMaxArgs];
            std::vector<cudaGraphNode_t> dep;
            for (int i = 0; i < count; ++i) {
                const cudaKernelNodeParams p = in_[i].params(args);
                dep.clear();
                for (int d : deps[i]) {
                    if (d < 0 || d >= i)
                        throw std::logic_error("GraphChain: bad dependency");
                    dep.push_back(nodes_[d]);
                }
                cuda_check(cudaGraphAddKernelNode(&nodes_[i], graph_,
                                                  dep.data(), dep.size(), &p),
                           "leiden: graph kernel node");
            }
            cuda_check(cudaGraphInstantiate(&exec_, graph_, 0),
                       "leiden: graph instantiate");
            cur_ = in_;
            deps_ = deps;
            for (int i = 0; i < count; ++i) {
                if (!in_[i].enabled()) {
                    cuda_check(cudaGraphNodeSetEnabled(exec_, nodes_[i], 0),
                               "leiden: graph node disable");
                    on_[i] = 0;
                }
            }
        } catch (...) {
            reset();
            throw;
        }
    }

    // Only changed nodes are updated (an update costs host time and an upload).
    void update(int count) {
        void* args[kCallMaxArgs];
        for (int i = 0; i < count; ++i) {
            const KernelCall& c = in_[static_cast<std::size_t>(i)];
            if (c.same(cur_[static_cast<std::size_t>(i)])) continue;
            if (c.enabled()) {
                const cudaKernelNodeParams p = c.params(args);
                cuda_check(
                    cudaGraphExecKernelNodeSetParams(exec_, nodes_[i], &p),
                    "leiden: graph node update");
                if (!on_[i]) {
                    cuda_check(cudaGraphNodeSetEnabled(exec_, nodes_[i], 1),
                               "leiden: graph node enable");
                    on_[i] = 1;
                }
            } else if (on_[i]) {
                cuda_check(cudaGraphNodeSetEnabled(exec_, nodes_[i], 0),
                           "leiden: graph node disable");
                on_[i] = 0;
            }
            cur_[static_cast<std::size_t>(i)] = c;
        }
    }

    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    std::vector<cudaGraphNode_t> nodes_;
    std::vector<char> on_;
    std::vector<KernelCall> in_;   // the launch being replayed
    std::vector<KernelCall> cur_;  // what the nodes hold
    GraphDeps deps_;
};

inline GraphDeps chain_deps(int count) {  // call i waits for i - 1
    GraphDeps d(static_cast<std::size_t>(count));
    for (int i = 1; i < count; ++i) d[i].assign(1, i - 1);  // gcc 12: not = {}
    return d;
}

// Launches the calls in order: a chained replay of `graph` or stream launches.
inline void launch_chain(const std::vector<KernelCall>& calls,
                         GraphChain* graph, cudaStream_t s) {
    const int count = static_cast<int>(calls.size());
    if (count == 0) return;
    if (graph) {
        graph->launch(calls.data(), count, chain_deps(count), s);
    } else {
        launch_calls(calls.data(), count, s);
    }
}

}  // namespace leiden
