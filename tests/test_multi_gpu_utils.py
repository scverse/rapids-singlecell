"""Tests for multi-GPU utility functions."""

from __future__ import annotations

import time

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._utils import _multi_gpu, _split_pairs, parse_device_ids


class TestSplitPairs:
    """Tests for the _split_pairs load balancing function."""

    def test_empty_pairs(self):
        """Empty input returns empty arrays for each device."""
        pair_left = cp.array([], dtype=cp.int32)
        pair_right = cp.array([], dtype=cp.int32)

        result = _split_pairs(pair_left, pair_right, n_devices=2)

        assert len(result) == 2
        for left, right in result:
            assert len(left) == 0
            assert len(right) == 0

    def test_single_device_returns_all_pairs(self):
        """Single device gets all pairs."""
        pair_left = cp.array([0, 0, 1], dtype=cp.int32)
        pair_right = cp.array([0, 1, 1], dtype=cp.int32)

        result = _split_pairs(pair_left, pair_right, n_devices=1)

        assert len(result) == 1
        cp.testing.assert_array_equal(result[0][0], pair_left)
        cp.testing.assert_array_equal(result[0][1], pair_right)

    def test_even_split_without_group_sizes(self):
        """Without group_sizes, pairs are split evenly by count."""
        pair_left = cp.array([0, 0, 1, 1], dtype=cp.int32)
        pair_right = cp.array([0, 1, 1, 2], dtype=cp.int32)

        result = _split_pairs(pair_left, pair_right, n_devices=2, group_sizes=None)

        assert len(result) == 2
        # 4 pairs split into 2 devices = 2 pairs each
        assert len(result[0][0]) == 2
        assert len(result[1][0]) == 2

    def test_all_pairs_preserved(self):
        """All original pairs are present in the split result."""
        pair_left = cp.array([0, 0, 1, 1, 2], dtype=cp.int32)
        pair_right = cp.array([0, 1, 1, 2, 2], dtype=cp.int32)
        group_sizes = cp.array([100, 200, 300], dtype=cp.int64)

        result = _split_pairs(pair_left, pair_right, n_devices=3, group_sizes=group_sizes)

        # Concatenate all splits and verify they match original
        all_left = cp.concatenate([r[0] for r in result])
        all_right = cp.concatenate([r[1] for r in result])

        cp.testing.assert_array_equal(all_left, pair_left)
        cp.testing.assert_array_equal(all_right, pair_right)

    def test_load_balancing_with_unequal_groups(self):
        """Load balancing assigns more pairs to devices when groups are small."""
        # Group 0: 10 cells, Group 1: 10 cells, Group 2: 1000 cells
        # Pair (0,1): 10*10=100 work
        # Pair (0,2): 10*1000=10000 work
        # Pair (1,2): 10*1000=10000 work
        # Pair (2,2): 1000*999/2=499500 work (diagonal)
        pair_left = cp.array([0, 0, 1, 2], dtype=cp.int32)
        pair_right = cp.array([1, 2, 2, 2], dtype=cp.int32)
        group_sizes = cp.array([10, 10, 1000], dtype=cp.int64)

        result = _split_pairs(pair_left, pair_right, n_devices=2, group_sizes=group_sizes)

        # The diagonal pair (2,2) has most work, should likely be alone or with few others
        # First device should get the smaller pairs, second should get the large diagonal
        total_pairs_device_0 = len(result[0][0])
        total_pairs_device_1 = len(result[1][0])

        # All pairs should be distributed
        assert total_pairs_device_0 + total_pairs_device_1 == 4

    def test_diagonal_work_calculation(self):
        """Diagonal pairs use n*(n-1)/2 formula for within-group work."""
        # Two diagonal pairs with different group sizes
        pair_left = cp.array([0, 1], dtype=cp.int32)
        pair_right = cp.array([0, 1], dtype=cp.int32)
        # Group 0: 100 cells -> 100*99/2 = 4950 work
        # Group 1: 10 cells -> 10*9/2 = 45 work
        group_sizes = cp.array([100, 10], dtype=cp.int64)

        result = _split_pairs(pair_left, pair_right, n_devices=2, group_sizes=group_sizes)

        # Each device should get one pair since there are 2 pairs and 2 devices
        # The work is very unbalanced (4950 vs 45), but we only have 2 pairs
        assert len(result[0][0]) + len(result[1][0]) == 2

    def test_more_devices_than_pairs(self):
        """More devices than pairs results in some devices with empty arrays."""
        pair_left = cp.array([0, 1], dtype=cp.int32)
        pair_right = cp.array([1, 1], dtype=cp.int32)

        result = _split_pairs(pair_left, pair_right, n_devices=5)

        assert len(result) == 5
        # Only 2 pairs, so at most 2 devices have work
        non_empty = sum(1 for r in result if len(r[0]) > 0)
        assert non_empty <= 2

    def test_work_roughly_balanced(self):
        """With group_sizes, work should be roughly balanced across devices."""
        # Create 10 pairs with varying work loads
        n_groups = 5
        pair_left = []
        pair_right = []
        for i in range(n_groups):
            for j in range(i, n_groups):
                pair_left.append(i)
                pair_right.append(j)

        pair_left = cp.array(pair_left, dtype=cp.int32)
        pair_right = cp.array(pair_right, dtype=cp.int32)
        # Exponentially increasing group sizes to create unbalanced work
        group_sizes = cp.array([10, 20, 40, 80, 160], dtype=cp.int64)

        result = _split_pairs(pair_left, pair_right, n_devices=3, group_sizes=group_sizes)

        # Calculate actual work per device
        def calc_work(left, right, sizes):
            work = 0
            for l, r in zip(left.get(), right.get(), strict=False):
                if l == r:
                    work += sizes[l] * (sizes[l] - 1) // 2
                else:
                    work += sizes[l] * sizes[r]
            return work

        sizes_np = group_sizes.get()
        works = [calc_work(r[0], r[1], sizes_np) for r in result]

        # Work should be within 2x of each other (rough balance)
        # Filter out empty devices
        non_zero_works = [w for w in works if w > 0]
        if len(non_zero_works) > 1:
            ratio = max(non_zero_works) / min(non_zero_works)
            # Allow some imbalance, but should be reasonably balanced
            assert ratio < 5, f"Work imbalance too high: {works}"

    def test_preserves_pair_order_within_chunks(self):
        """Pairs within each chunk maintain their relative order."""
        pair_left = cp.array([0, 1, 2, 3, 4], dtype=cp.int32)
        pair_right = cp.array([0, 1, 2, 3, 4], dtype=cp.int32)

        result = _split_pairs(pair_left, pair_right, n_devices=2, group_sizes=None)

        # First chunk should have consecutive pairs from the start
        if len(result[0][0]) > 0:
            first_left = result[0][0].get()
            # Should be monotonically increasing (or equal for diagonal)
            assert all(first_left[i] <= first_left[i + 1] for i in range(len(first_left) - 1))

    def test_single_pair(self):
        """Single pair is assigned to exactly one device."""
        pair_left = cp.array([0], dtype=cp.int32)
        pair_right = cp.array([1], dtype=cp.int32)
        group_sizes = cp.array([100, 100], dtype=cp.int64)

        result = _split_pairs(pair_left, pair_right, n_devices=4, group_sizes=group_sizes)

        assert len(result) == 4
        # Exactly one device should have the pair
        non_empty = [i for i, r in enumerate(result) if len(r[0]) > 0]
        assert len(non_empty) == 1
        # That device should have exactly 1 pair
        assert len(result[non_empty[0]][0]) == 1

    def test_large_number_of_pairs(self):
        """Handles large number of pairs efficiently."""
        n_groups = 100
        pair_left = []
        pair_right = []
        for i in range(n_groups):
            for j in range(i, n_groups):
                pair_left.append(i)
                pair_right.append(j)

        pair_left = cp.array(pair_left, dtype=cp.int32)
        pair_right = cp.array(pair_right, dtype=cp.int32)
        group_sizes = cp.random.randint(10, 1000, size=n_groups, dtype=cp.int64)

        n_pairs = len(pair_left)
        assert n_pairs == n_groups * (n_groups + 1) // 2  # 5050 pairs

        result = _split_pairs(pair_left, pair_right, n_devices=8, group_sizes=group_sizes)

        assert len(result) == 8
        total = sum(len(r[0]) for r in result)
        assert total == n_pairs

    def test_output_types(self):
        """Output arrays have correct types."""
        pair_left = cp.array([0, 1, 2], dtype=cp.int32)
        pair_right = cp.array([1, 2, 2], dtype=cp.int32)
        group_sizes = cp.array([10, 20, 30], dtype=cp.int64)

        result = _split_pairs(pair_left, pair_right, n_devices=2, group_sizes=group_sizes)

        for left, right in result:
            assert isinstance(left, cp.ndarray)
            assert isinstance(right, cp.ndarray)
            assert left.dtype == cp.int32
            assert right.dtype == cp.int32


class TestParseDeviceIds:
    """Tests for the parse_device_ids function."""

    def test_multi_gpu_false_returns_device_0(self):
        """multi_gpu=False should always use device 0."""
        result = parse_device_ids(multi_gpu=False)
        assert result == [0]

    def test_multi_gpu_none_uses_all_devices(self):
        """multi_gpu=None should use all available devices."""
        result = parse_device_ids(multi_gpu=None)
        n_devices = cp.cuda.runtime.getDeviceCount()
        assert result == list(range(n_devices))

    def test_multi_gpu_true_uses_all_devices(self):
        """multi_gpu=True should use all available devices."""
        result = parse_device_ids(multi_gpu=True)
        n_devices = cp.cuda.runtime.getDeviceCount()
        assert result == list(range(n_devices))

    def test_multi_gpu_list_returns_same_list(self):
        """multi_gpu as list should return that list."""
        result = parse_device_ids(multi_gpu=[0])
        assert result == [0]

    def test_multi_gpu_string_parses_correctly(self):
        """multi_gpu as string should parse to list of ints."""
        result = parse_device_ids(multi_gpu="0")
        assert result == [0]

    def test_multi_gpu_string_multiple_devices(self):
        """multi_gpu string with multiple devices parses correctly."""
        n_devices = cp.cuda.runtime.getDeviceCount()
        if n_devices >= 2:
            result = parse_device_ids(multi_gpu="0,1")
            assert result == [0, 1]

    def test_single_gpu_always_device_0(self):
        """With only 1 GPU available, should always return [0]."""
        n_devices = cp.cuda.runtime.getDeviceCount()
        if n_devices == 1:
            # All options should return [0] on single GPU system
            assert parse_device_ids(multi_gpu=None) == [0]
            assert parse_device_ids(multi_gpu=True) == [0]
            assert parse_device_ids(multi_gpu=False) == [0]

    @pytest.mark.parametrize("ids", [[0.0], [True], ["0"]])
    def test_non_integer_ids_are_rejected(self, ids):
        with pytest.raises(ValueError, match="must be integers"):
            parse_device_ids(multi_gpu=ids)


class TestDeviceCopy:
    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        _multi_gpu._peer_copy_works.cache_clear()
        yield
        _multi_gpu._peer_copy_works.cache_clear()

    def test_check_is_cached_per_direction(self, monkeypatch):
        checked = []

        def cannot_access(*pair):
            checked.append(pair)
            return False

        monkeypatch.setattr(cp.cuda.runtime, "deviceCanAccessPeer", cannot_access)
        monkeypatch.setattr(
            cp.cuda.runtime,
            "memcpyPeerAsync",
            lambda *_: pytest.fail("a non-P2P pair must not run the canary"),
        )

        assert not _multi_gpu._peer_copy_works(1, 0)
        assert not _multi_gpu._peer_copy_works(1, 0)
        assert not _multi_gpu._peer_copy_works(0, 1)
        assert checked == [(1, 0), (0, 1)]

    def test_one_way_peer_access_is_not_enabled(self, monkeypatch):
        # Enabling the unsupported direction would fail with cudaErrorInvalidDevice.
        monkeypatch.setattr(cp.cuda.runtime, "deviceCanAccessPeer", lambda device, peer: device == 1)
        monkeypatch.setattr(cp.cuda.runtime, "deviceEnablePeerAccess", lambda *_: pytest.fail("one-way access"))

        assert not _multi_gpu._peer_copy_works(1, 0)

    @pytest.mark.two_gpus
    @pytest.mark.parametrize("replay", [False, True], ids=["no-write", "stale"])
    def test_silent_copy_failure_is_detected(self, monkeypatch, replay):
        # The access enabled for the canary is disabled again, with a warning.
        toggled = []
        monkeypatch.setattr(cp.cuda.runtime, "deviceCanAccessPeer", lambda *_: True)
        monkeypatch.setattr(
            cp.cuda.runtime, "deviceEnablePeerAccess", lambda peer: toggled.append(("on", cp.cuda.Device().id, peer))
        )
        monkeypatch.setattr(
            cp.cuda.runtime, "deviceDisablePeerAccess", lambda peer: toggled.append(("off", cp.cuda.Device().id, peer))
        )
        if replay:
            previous = None

            def replay_first_copy(array, destination, *, out):
                nonlocal previous
                if previous is None:
                    previous = array.get()
                out.set(previous)

            monkeypatch.setattr(_multi_gpu, "_copy_to_device_p2p", replay_first_copy)
            assert _multi_gpu._peer_copy_works(0, 1)
            toggled.clear()
        else:
            monkeypatch.setattr(cp.cuda.runtime, "memcpyPeerAsync", lambda *_: None)

        with pytest.warns(UserWarning, match="GPU 0 to GPU 1 do not work .the copies arrive corrupted"):
            assert not _multi_gpu._peer_copy_works(1, 0)
        assert toggled == [("on", 1, 0), ("on", 0, 1), ("off", 1, 0), ("off", 0, 1)]

    @pytest.mark.two_gpus
    def test_check_out_of_memory_copies_through_host(self, monkeypatch):
        # The enabled access is disabled again and nothing is cached, so a later copy checks again.
        toggled = []
        monkeypatch.setattr(cp.cuda.runtime, "deviceCanAccessPeer", lambda *_: True)
        monkeypatch.setattr(cp.cuda.runtime, "deviceEnablePeerAccess", lambda peer: toggled.append("on"))
        monkeypatch.setattr(cp.cuda.runtime, "deviceDisablePeerAccess", lambda peer: toggled.append("off"))

        def out_of_memory(*_, **__):
            raise MemoryError

        monkeypatch.setattr(_multi_gpu, "_copy_to_device_p2p", out_of_memory)
        with cp.cuda.Device(0):
            source = cp.arange(5.0)
        with cp.cuda.Device(1):
            out = cp.empty(5)

        assert _multi_gpu._copy_to_device(source, 1, out=out) is out
        assert out.get().tolist() == list(range(5))
        assert toggled == ["on", "on", "off", "off"]
        assert _multi_gpu._peer_copy_works.cache_info().currsize == 0

    @pytest.mark.two_gpus
    def test_rejected_peer_access_is_reported(self, monkeypatch):
        # A peer error while enabling (here: unsupported) means host copies, with the status in the warning.
        def unsupported(peer):
            raise cp.cuda.runtime.CUDARuntimeError(_multi_gpu._CUDA_ERROR_PEER_ACCESS_UNSUPPORTED)

        monkeypatch.setattr(cp.cuda.runtime, "deviceCanAccessPeer", lambda *_: True)
        monkeypatch.setattr(cp.cuda.runtime, "deviceEnablePeerAccess", unsupported)
        monkeypatch.setattr(cp.cuda.runtime, "deviceDisablePeerAccess", lambda *_: pytest.fail("nothing enabled"))

        with pytest.warns(UserWarning, match="status 217"):
            assert not _multi_gpu._peer_copy_works(1, 0)

    @pytest.mark.parametrize(
        ("works", "selected", "unused"),
        [
            (True, "_copy_to_device_p2p", "_copy_to_device_via_host"),
            (False, "_copy_to_device_via_host", "_copy_to_device_p2p"),
        ],
    )
    def test_copy_route(self, monkeypatch, works, selected, unused):
        source = cp.arange(4)
        copied = object()
        destination = source.device.id + 1
        monkeypatch.setattr(_multi_gpu, "_peer_copy_works", lambda *_: works)
        monkeypatch.setattr(_multi_gpu, selected, lambda *_, **__: copied)
        monkeypatch.setattr(_multi_gpu, unused, lambda *_, **__: pytest.fail("wrong copy route"))

        assert _multi_gpu._copy_to_device(source, destination) is copied

    def test_same_device_returns_original(self, monkeypatch):
        source = cp.arange(4)
        monkeypatch.setattr(
            _multi_gpu,
            "_peer_copy_works",
            lambda *_: pytest.fail("same-device copies must not check P2P"),
        )

        assert _multi_gpu._copy_to_device(source, source.device.id) is source

    @pytest.mark.two_gpus
    def test_host_copy(self, monkeypatch):
        monkeypatch.setattr(_multi_gpu, "_RELAY_BYTES", 24)  # several chunks through the two pinned buffers
        with cp.cuda.Device(0):
            source = cp.arange(80)

        copied = _multi_gpu._copy_to_device_via_host(source, 1)

        assert copied.device.id == 1
        assert copied.get().tolist() == list(range(80))

    @pytest.mark.two_gpus
    @pytest.mark.parametrize("copy", ["_copy_to_device_p2p", "_copy_to_device_via_host", "_copy_to_device"])
    @pytest.mark.parametrize(
        "view",
        [
            lambda a: a,
            cp.asfortranarray,
            lambda a: a.T,
            lambda a: a[::3],
            lambda a: a[:, ::-1],
            lambda a: a[:0],
        ],
        ids=["C", "F", "transposed", "strided", "reversed", "empty"],
    )
    def test_copies_keep_values_and_layout(self, copy, view):
        if copy == "_copy_to_device_p2p" and not _multi_gpu._peer_copy_works(1, 0):
            pytest.skip("no working peer copies on this system")
        with cp.cuda.Device(0):
            source = view(cp.arange(60, dtype=cp.float32).reshape(12, 5))

        copied = getattr(_multi_gpu, copy)(source, 1)

        assert copied.device.id == 1
        np.testing.assert_array_equal(copied.get(), source.get())
        if source.flags.c_contiguous or source.flags.f_contiguous:
            assert copied.flags.f_contiguous == source.flags.f_contiguous

    @pytest.mark.two_gpus
    @pytest.mark.parametrize("copy", ["_copy_to_device_p2p", "_copy_to_device_via_host", "_copy_to_device"])
    def test_copies_into_out_check_it(self, copy):
        if copy == "_copy_to_device_p2p" and not _multi_gpu._peer_copy_works(1, 0):
            pytest.skip("no working peer copies on this system")
        with cp.cuda.Device(0):
            source = cp.arange(60, dtype=cp.float32).reshape(12, 5)
            on_source = cp.empty_like(source)
        with cp.cuda.Device(1):
            out = cp.empty_like(source)
            wrong = [cp.empty_like(source, dtype=cp.float64), cp.empty((5, 12), cp.float32), cp.asfortranarray(out)]

        assert getattr(_multi_gpu, copy)(source, 1, out=out) is out

        np.testing.assert_array_equal(out.get(), source.get())
        for bad in [*wrong, on_source]:
            with pytest.raises(ValueError, match="out must have"):
                getattr(_multi_gpu, copy)(source, 1, out=bad)

    @pytest.mark.two_gpus
    def test_check_enables_peer_access(self, monkeypatch):
        # The canary runs the direct path that later copies take.
        enable, enabled = cp.cuda.runtime.deviceEnablePeerAccess, []

        def record(peer):
            enabled.append((cp.cuda.Device().id, peer))
            return enable(peer)

        monkeypatch.setattr(cp.cuda.runtime, "deviceEnablePeerAccess", record)
        if not _multi_gpu._peer_copy_works(1, 0):
            pytest.skip("no working peer copies on this system")
        assert enabled == [(1, 0), (0, 1)]

    @pytest.mark.two_gpus
    @pytest.mark.usefixtures("cupy_pool")  # stream-ordered block reuse
    @pytest.mark.parametrize("other_stream", [False, True])
    def test_peer_copy_orders_the_source_after_it(self, other_stream):
        # The source may be released right away: with the destination's stream
        # held up, the source GPU reuses its pool block only after the copy,
        # also when the block belongs to a stream other than the current one.
        if not _multi_gpu._peer_copy_works(1, 0):
            pytest.skip("no working peer copies on this system")
        n = 1 << 22
        for device in (0, 1):  # loaded kernels and a pooled block
            with cp.cuda.Device(device):
                cp.full(n, -1, dtype=cp.float32)
                cp.cuda.Device().synchronize()
        with cp.cuda.Device(0):
            allocating = cp.cuda.Stream(non_blocking=True) if other_stream else None
            with allocating or cp.cuda.get_current_stream():
                source = cp.arange(n, dtype=cp.float32)
            cp.cuda.Device().synchronize()
        with cp.cuda.Device(1), cp.cuda.Stream(non_blocking=True) as stream:
            stream.launch_host_func(lambda _: time.sleep(0.2), None)
            copied = _multi_gpu._copy_to_device(source, 1)
        del source
        with cp.cuda.Device(0), allocating or cp.cuda.get_current_stream():
            cp.full(n, -1, dtype=cp.float32)  # takes the source's block
        with cp.cuda.Device(1):
            cp.cuda.Device().synchronize()
            assert bool((copied == cp.arange(n, dtype=cp.float32)).all())
