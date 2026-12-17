"""steps/parakeet_guard.py: parakeet-mlx 0.8.2's stft with 0.1.5's row count, inside the audio, nothing else changed.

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
    assert "isn't 0.8.2's; running it unguarded" in capsys.readouterr().err


def test_guarding_twice_is_guarded():
    mod = types.SimpleNamespace(stft=pg.stft)
    assert pg.guard(mod) is True and mod.stft is pg.stft


def test_the_guard_is_written_against_the_installed_parakeet_mlx(mx_cpu):
    import importlib.metadata

    _, audio = mx_cpu
    assert importlib.metadata.version("parakeet-mlx") == "0.8.2" and pg.source_sha256(audio.stft) == \
        pg.UPSTREAM_STFT_SHA256, "parakeet-mlx moved: A/B the new stft's row count before re-pinning the SHA-256"


def test_the_copy_is_upstreams_line_for_line_but_the_guard(mx_cpu):
    _, audio = mx_cpu

    def body(fn):
        lines = inspect.getsource(fn).splitlines()
        return lines[next(i for i, x in enumerate(lines) if x.strip() == "if win_length is None:"):]
    ours = body(pg.stft)
    guard = [i for i, x in enumerate(ours) if x.lstrip().startswith("if n_fft > win_length:")]
    assert len(guard) == 1
    rows = [i for i, x in enumerate(ours) if x.lstrip().startswith("t = (x.size - win_length")]
    assert len(rows) == 1
    ours[rows[0]] = "    t = (x.size - n_fft + hop_length) // hop_length"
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
def test_both_stay_inside_and_the_guard_keeps_0_1_5s_rows(mx_cpu, monkeypatch, n):
    mx, audio = mx_cpu
    up, up_rows = _reach(mx, monkeypatch, audio.stft, n)
    ours, our_rows = _reach(mx, monkeypatch, pg.stft, n)
    assert up <= 0 and ours <= 0                                      # neither reads past the buffer
    assert our_rows == (n + 2 * (N_FFT // 2) - WIN + HOP) // HOP       # 0.5.3's count, what 0.1.5 transcribed with
    assert our_rows - up_rows == {15_888: 1, 16_000: 0, 16_112: 1, 48_059: 1}[n]   # upstream drops a partial row


@pytest.mark.parametrize("n", [15_888, 16_112, 48_059])
def test_the_guard_changes_no_finite_row(mx_cpu, n):
    import numpy as np

    mx, audio = mx_cpu
    x = mx.array((np.random.default_rng(n).standard_normal(n) * 0.1).astype("float32"))
    up = np.array(audio.stft(x, N_FFT, HOP, WIN, _hann(mx)))
    ours = np.array(pg.stft(x, N_FFT, HOP, WIN, _hann(mx)))
    assert ours.shape[0] == up.shape[0] + 1 and np.isfinite(ours).all()
    assert ours[:-1].tobytes() == up.tobytes()                        # every row upstream makes: the same bytes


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
