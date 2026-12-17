"""steps/parakeet_guard.py: parakeet-mlx runs on the stft that stays inside the audio, and nothing is replaced.

The MLX tests run on the CPU device (no GPU needed) and skip where MLX or parakeet-mlx can't be imported.
"""
from __future__ import annotations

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


def test_another_stft_is_named_on_stderr_and_left_in_place(capsys):
    def stft(x, n_fft):
        return x
    mod = types.SimpleNamespace(stft=stft)
    assert pg.guard(mod) is False and mod.stft is stft
    assert "isn't the checked 0.8.2 one" in capsys.readouterr().err


def test_the_module_replaces_nothing():
    assert not hasattr(pg, "stft")


def test_the_check_is_written_against_the_installed_parakeet_mlx(mx_cpu, capsys):
    import importlib.metadata

    _, audio = mx_cpu
    assert importlib.metadata.version("parakeet-mlx") == "0.8.2" and pg.source_sha256(audio.stft) == \
        pg.FIXED_STFT_SHA256, "parakeet-mlx moved: check its stft still stays inside the audio, then re-pin the SHA-256"
    assert pg.guard(audio) is True and capsys.readouterr().err == ""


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
    return (shape[0] - 1) * strides[0] + (shape[1] - 1) * strides[1] + 1 - size


@pytest.mark.parametrize("n", [15_888, 16_000, 16_112, 48_059])
def test_upstreams_stft_never_reads_past_the_audio(mx_cpu, monkeypatch, n):
    mx, audio = mx_cpu
    assert _reach(mx, monkeypatch, audio.stft, n) <= 0
