"""steps/parakeet_guard.py: parakeet-mlx 0.5.3's stft, kept inside the audio, and nothing else changed.

The MLX tests run on the CPU device (no GPU needed) and skip where MLX or parakeet-mlx can't be imported.
"""
from __future__ import annotations

import inspect
import types

import pytest

from audiointake.steps import parakeet_guard as pg

N_FFT, WIN, HOP = 512, 400, 160          # Parakeet's: 25 ms windows, 10 ms hops, 512-point FFT at 16 kHz


@pytest.fixture
def mx_cpu():
    try:
        import mlx.core as mx
        import parakeet_mlx.audio as audio
    except Exception as e:  # noqa: BLE001 - no MLX here (no wheel, no Metal): nothing to check against
        pytest.skip(f"MLX or parakeet-mlx can't be imported here: {e}")
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield mx, audio
    finally:
        mx.set_default_device(before)


def _hann(mx):
    import numpy as np
    return mx.array(np.hanning(WIN + 1)[:-1].astype("float32"))


def test_another_stft_runs_unguarded(capsys):
    def stft(x, n_fft):
        return x
    mod = types.SimpleNamespace(stft=stft)
    assert pg.guard(mod) is False and mod.stft is stft
    assert "isn't 0.5.3's; running it unguarded" in capsys.readouterr().err


def test_guarding_twice_is_guarded():
    mod = types.SimpleNamespace(stft=pg.stft)
    assert pg.guard(mod) is True and mod.stft is pg.stft


def test_the_guard_is_written_against_the_installed_parakeet_mlx(mx_cpu):
    import importlib.metadata

    _, audio = mx_cpu
    assert importlib.metadata.version("parakeet-mlx") == "0.5.3" and pg.source_sha256(audio.stft) == \
        pg.UPSTREAM_STFT_SHA256, "parakeet-mlx moved: 0.8.1 fixed the stft upstream, so retire the guard"


def test_the_copy_is_upstreams_line_for_line_but_the_guard(mx_cpu):
    _, audio = mx_cpu

    def body(fn):
        lines = inspect.getsource(fn).splitlines()
        return lines[next(i for i, x in enumerate(lines) if x.strip() == "if win_length is None:"):]
    ours = body(pg.stft)
    guard = [i for i, x in enumerate(ours) if x.lstrip().startswith("if n_fft > win_length:")]
    assert len(guard) == 1
    del ours[guard[0]:guard[0] + 2]
    assert ours == body(audio.stft)
    assert inspect.getsource(pg.stft).count("import mlx.core as mx") == 1


def _reach(mx, monkeypatch, fn, n):
    """How many samples past the end of the padded audio ``fn``'s framing reads, for ``n`` samples of audio."""
    seen = []
    real = mx.as_strided

    def spy(a, shape=None, strides=None, **kw):
        seen.append((a.size, shape, strides))
        return real(a, shape=shape, strides=strides, **kw)
    monkeypatch.setattr(mx, "as_strided", spy)
    out = fn(mx.zeros((n,)), N_FFT, HOP, WIN, _hann(mx))
    mx.eval(out)
    (size, shape, strides), = seen
    return (shape[0] - 1) * strides[0] + (shape[1] - 1) * strides[1] + 1 - size, shape[0]


@pytest.mark.parametrize("n", [15_888, 16_000, 16_112, 48_059])
def test_upstream_reads_past_the_audio_and_the_guard_never_does(mx_cpu, monkeypatch, n):
    mx, audio = mx_cpu
    up, up_rows = _reach(mx, monkeypatch, audio.stft, n)
    ours, our_rows = _reach(mx, monkeypatch, pg.stft, n)
    assert ours <= 0 and our_rows == up_rows                         # inside the buffer, the same rows
    assert up == {15_888: 112, 16_000: 0, 16_112: 48, 48_059: 101}[n]  # upstream: up to n_fft - win_length past


@pytest.mark.parametrize("n", [15_888, 16_112, 48_059])
def test_the_guard_changes_no_finite_row(mx_cpu, n):
    import numpy as np

    mx, audio = mx_cpu
    x = mx.array((np.random.default_rng(n).standard_normal(n) * 0.1).astype("float32"))
    up = np.array(audio.stft(x, N_FFT, HOP, WIN, _hann(mx)))
    ours = np.array(pg.stft(x, N_FFT, HOP, WIN, _hann(mx)))
    assert ours.shape == up.shape and np.isfinite(ours).all()
    assert ours[:-1].tobytes() == up[:-1].tobytes()                   # every row before the last: the same bytes
    ok = np.isfinite(up[-1])                                           # the last: upstream read whatever followed
    assert (ours[-1][ok] == up[-1][ok]).all()


def test_features_are_byte_identical_where_upstream_stays_inside(mx_cpu, monkeypatch):
    import numpy as np

    mx, audio = mx_cpu
    args = audio.PreprocessArgs(sample_rate=16_000, normalize="per_feature", window_size=0.025, window_stride=0.01,
                                window="hann", features=128, n_fft=N_FFT, dither=0.0)
    x = mx.array((np.random.default_rng(7).standard_normal(16_000) * 0.1).astype("float32"))   # reach 0, above
    before = np.array(audio.get_logmel(x, args)).tobytes()
    monkeypatch.setattr(audio, "stft", audio.stft)
    assert pg.guard(audio) is True and audio.stft is pg.stft
    assert np.array(audio.get_logmel(x, args)).tobytes() == before
