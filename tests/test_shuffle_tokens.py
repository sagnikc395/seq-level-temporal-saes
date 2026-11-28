"""`data.shuffle_tokens` (#16): shuffles *within* a window and nowhere else.

known answer: every shuffled window is a permutation of exactly one source window, the stream of windows is the same with
and without the flag, the attention sink never enters the shuffle, and the flag off changes nothing.
must fail: a loader that mixes positions across windows is caught by the single-source check.
"""
import torch
from safetensors.torch import save_file

from stsae.data.activations import CacheMeta, CachedShardLoader, TensorLoader, permute_within_windows

N, L, D = 64, 12, 5


def _unchecked(loader):
    """These tests are about window order, not scale: skip XConvention's first-batch E||x|| = sqrt(d) check (#25) on their synthetic tensors."""
    loader.x.checked = True
    return loader


def _acts() -> torch.Tensor:
    """Window i holds vectors i*1000 + position: the integer part names the window, the fractional part the position."""
    w = torch.arange(N, dtype=torch.float32)[:, None, None] * 1000
    p = torch.arange(L, dtype=torch.float32)[None, :, None]
    return (w + p).expand(N, L, D).contiguous()


def _windows(batch: torch.Tensor) -> list[torch.Tensor]:
    return list(batch)


def test_permute_within_windows_never_mixes_windows() -> None:
    x = _acts()[:8]
    y = permute_within_windows(x, torch.Generator().manual_seed(0))
    for xi, yi in zip(x, y):
        assert torch.equal(torch.sort(xi[:, 0]).values, torch.sort(yi[:, 0]).values)   # same multiset of rows
    assert any(not torch.equal(xi, yi) for xi, yi in zip(x, y)), "nothing was permuted"


def test_tensor_loader_flag_off_is_identity_and_on_keeps_the_window_stream() -> None:
    acts = _acts()
    off = _unchecked(TensorLoader(acts, batch_size=8, seed=3, scale=1.0))
    on = _unchecked(TensorLoader(acts, batch_size=8, seed=3, scale=1.0, shuffle_tokens=True))
    for b_off, b_on in zip(iter(off), iter(on)):
        # same windows in the same order (permutation-invariant summary), different order inside the window
        assert torch.equal(b_off.sum(1), b_on.sum(1))
        assert not torch.equal(b_off, b_on)
        for w in b_on:
            assert torch.unique((w[:, 0] // 1000)).numel() == 1, "a shuffled window mixes source windows"
        break
    first = next(iter(_unchecked(TensorLoader(acts, batch_size=8, seed=3, scale=1.0))))
    again = next(iter(_unchecked(TensorLoader(acts, batch_size=8, seed=3, scale=1.0))))
    assert torch.equal(first, again)


def test_cached_loader_drops_the_sink_before_shuffling(tmp_path) -> None:
    acts = _acts()
    acts[:, 0] = -1.0                                     # the "sink": a sentinel at position 0 of every window
    save_file({"acts": acts}, str(tmp_path / "shard_00000.safetensors"))
    CacheMeta(model_name="m", layer=8, window_len=L, d_model=D, n_windows=N, n_shards=1, scale=1.0).save(tmp_path)
    kw = dict(batch_size=8, shuffle_buffer=16, seed=1, device="cpu", dtype=torch.float32, scale=1.0, drop_sink=True)
    off = next(iter(_unchecked(CachedShardLoader(tmp_path, **kw))))
    on = next(iter(_unchecked(CachedShardLoader(tmp_path, shuffle_tokens=True, **kw))))
    assert off.shape == on.shape == (8, L - 1, D)
    assert (on >= 0).all(), "the sink sentinel leaked into the shuffled windows"
    assert torch.equal(off.sum(1), on.sum(1)), "the flag changed which windows were drawn"
    assert not torch.equal(off, on)


def test_positions_before_start_are_left_in_place() -> None:
    """known answer: with start=7 the burn-in positions 0..6 are untouched and 7..L-1 are a within-window permutation."""
    x = _acts()[:8]
    y = permute_within_windows(x, torch.Generator().manual_seed(2), start=7)
    assert torch.equal(x[:, :7], y[:, :7])
    for xi, yi in zip(x, y):
        assert torch.equal(torch.sort(xi[7:, 0]).values, torch.sort(yi[7:, 0]).values)
    assert any(not torch.equal(xi[7:], yi[7:]) for xi, yi in zip(x, y))


def test_perm_seed_changes_the_permutation_not_the_window_stream() -> None:
    """known answer (C3): same window stream, different within-window order when only perm_seed differs; same perm_seed repeats."""
    acts = _acts()
    kw = dict(batch_size=8, seed=3, scale=1.0, shuffle_tokens=True)
    a, b, a2 = (next(iter(_unchecked(TensorLoader(acts, perm_seed=s, **kw)))) for s in (10, 11, 10))
    assert torch.equal(a, a2) and not torch.equal(a, b)
    assert torch.equal(a.sum(1), b.sum(1))
