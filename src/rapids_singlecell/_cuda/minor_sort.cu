#include <cub/device/device_radix_sort.cuh>

// Keep CUB instantiations out of each reducer's translation unit. Double
// buffers let the caller reuse both sides across bounded-size input chunks.
template <class Key>
cudaError_t minor_sort(void* scratch, size_t& bytes, Key*& keys, Key* other,
                       int*& order, int* alternate, int n, int bits,
                       cudaStream_t stream) {
    cub::DoubleBuffer<Key> k(keys, other);
    cub::DoubleBuffer<int> v(order, alternate);
    auto status = cub::DeviceRadixSort::SortPairs(scratch, bytes, k, v, n, 0,
                                                  bits, stream);
    keys = k.Current();
    order = v.Current();
    return status;
}

template cudaError_t minor_sort<unsigned>(void*, size_t&, unsigned*&, unsigned*,
                                          int*&, int*, int, int, cudaStream_t);
template cudaError_t minor_sort<unsigned long long>(void*, size_t&,
                                                    unsigned long long*&,
                                                    unsigned long long*, int*&,
                                                    int*, int, int,
                                                    cudaStream_t);
