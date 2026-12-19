#pragma once
#include "nb_types.h"
#include <type_traits>
#include <memory>

namespace {
// CuPy exposes an array's shape, contiguity and pointer directly. Avoid a
// temporary DLPack capsule for each argument of short reductions. Only exact
// CuPy arrays take this path. All other producers use nanobind as usual.
struct CuPyFields {
    explicit CuPyFields(nb::handle module) : cp(nb::borrow(module)) {
    }
    nb::object cp;
    nb::object type = cp.attr("ndarray");
    nb::object current_stream = cp.attr("cuda").attr("get_current_stream");
    nb::object i32 = cp.attr("dtype")("int32"), i64 = cp.attr("dtype")("int64"),
               f32 = cp.attr("dtype")("float32"),
               f64 = cp.attr("dtype")("float64"),
               boolean = cp.attr("dtype")("bool");
    nb::str dtype{"dtype"}, flags{"flags"}, contig{"c_contiguous"},
        shape{"shape"}, data{"data"}, ptr{"ptr"};
    template <typename T>
    nb::handle expected() const {
        using U = std::remove_const_t<T>;
        if constexpr (std::is_same_v<U, int>) return i32;
        if constexpr (std::is_same_v<U, long long>) return i64;
        if constexpr (std::is_same_v<U, float>) return f32;
        if constexpr (std::is_same_v<U, double>) return f64;
        return boolean;
    }
};
// The functions own the field names, never any argument or device pointer.
std::weak_ptr<CuPyFields> fields;
auto cupy_fields() {
    auto owner = fields.lock();
    if (!owner) {
        // Stub generation imports this extension without CuPy installed.
        auto cp =
            nb::module_::import_("sys").attr("modules").attr("get")("cupy");
        if (nb::hasattr(cp, "ndarray") && nb::hasattr(cp, "dtype") &&
            nb::hasattr(cp, "cuda"))
            fields = owner = std::make_shared<CuPyFields>(cp);
    }
    return owner;
}

// Match CuPy's DLPack handoff to the legacy stream once for all arguments.
inline cudaStream_t sparse_stream(const std::shared_ptr<CuPyFields>& f,
                                  std::uintptr_t stream) {
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (f && (!s || s == cudaStreamLegacy)) {
        auto producer = f->current_stream();
        if (nb::cast<uintptr_t>(nb::getattr(producer, f->ptr)) != 0)
            f->cp.attr("cuda").attr("Stream").attr("null").attr("wait_event")(
                producer.attr("record")());
    }
    return s;
}

template <class T, class Device>
struct SparseArray {
    gpu_array_c<T, Device> fallback;
    T* pointer = nullptr;
    size_t dims[2]{}, rank = 0;
    T* data() const {
        return pointer;
    }
    size_t ndim() const {
        return rank;
    }
    size_t shape(size_t i) const {
        return dims[i];
    }
    size_t size() const {
        return dims[0] * dims[1];
    }
    size_t nbytes() const {
        return size() * sizeof(T);
    }
};
}  // namespace
namespace nanobind::detail {
template <class T, class Device>
struct type_caster<SparseArray<T, Device>> {
    using Array = SparseArray<T, Device>;
    using Default = type_caster<gpu_array_c<T, Device>>;
    NB_TYPE_CASTER(Array, Default::Name)
    bool from_python(handle src, uint8_t flags,
                     cleanup_list* cleanup) noexcept {
        const auto f = fields.lock();
        if (f && src.type().is(f->type)) {
            try {
                // A failed overload must not export a DLPack capsule.
                // That handoff can invalidate the caller's stream capture.
                auto dtype = getattr(src, f->dtype);
                const int match = PyObject_RichCompareBool(
                    dtype.ptr(), f->expected<T>().ptr(), Py_EQ);
                if (match < 0) throw nb::python_error();
                if (!match && !(flags & uint8_t(cast_flags::convert)))
                    return false;
                auto dims = getattr(src, f->shape);
                auto n = nb::len(dims);
                if (match && (n == 1 || n == 2) &&
                    getattr(getattr(src, f->flags), f->contig)
                        .is(nb::bool_(true))) {
                    value.pointer = reinterpret_cast<T*>(nb::cast<uintptr_t>(
                        getattr(getattr(src, f->data), f->ptr)));
                    value.rank = n;
                    value.dims[0] = nb::cast<size_t>(dims[0]);
                    value.dims[1] = n == 2 ? nb::cast<size_t>(dims[1]) : 1;
                    return true;
                }
            } catch (...) {
                return false;
            }
        }
        Default caster;
        if (!caster.from_python(src, flags, cleanup)) return false;
        auto& a = value.fallback = std::move(caster.value);
        value.pointer = a.data();
        value.rank = a.ndim();
        value.dims[0] = a.ndim() ? a.shape(0) : 1;
        value.dims[1] = a.ndim() > 1 ? a.shape(1) : 1;
        return true;
    }
};
}  // namespace nanobind::detail
