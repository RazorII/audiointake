"""steps/whisper_guard.py: mlx_whisper 0.4.3's spectrogram, computed in blocks, byte for byte the same and a fraction
of the memory; the cache cap. The MLX tests run on generated noise and skip where MLX can't run."""
from __future__ import annotations

import inspect
import sys
import types
import wave

import pytest

from audiointake.steps import whisper_guard as wg


@pytest.fixture
def mlx():
    try:
        import mlx.core as mx
        import mlx_whisper.audio as audio
        mx.eval(mx.ones(4).sum())
    except Exception as e:  # noqa: BLE001 - no MLX here (no wheel, no Metal): nothing to check against
        pytest.skip(f"MLX or mlx_whisper can't run here: {e}")
    tr = sys.modules["mlx_whisper.transcribe"]
    before = tr.log_mel_spectrogram
    try:
        yield mx, audio, tr
    finally:
        tr.log_mel_spectrogram = before


def noise(seconds: float, extra: int = 0, *, loud_at: float = 0.5):
    """Noise whose level changes every half second, its loudest moment at ``loud_at`` of the way through."""
    import numpy as np

    rng = np.random.default_rng(7)
    n = int(seconds * 16000) + extra
    x = rng.normal(0, 300, n) * np.repeat(rng.uniform(0.01, 3, n // 8000 + 1), 8000)[:n]
    k = int(n * loud_at)
    x[k:k + 1600] *= 30
    return x.clip(-32768, 32767).astype("<i2")


def write(path, x, *, rate=16000, channels=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(x.tobytes())
    return str(path)


def both(mlx, path, n_mels=128, padding=480000):
    import numpy as np

    mx, audio, _ = mlx
    whole = np.array(audio.log_mel_spectrogram(audio.load_audio(path), n_mels=n_mels, padding=padding))
    with wave.open(path) as w:
        return whole, np.array(wg.log_mel_blocks(w, n_mels, padding))


def test_another_version_runs_as_it_is(capsys):
    def log_mel_spectrogram(audio, n_mels=80, padding=0):
        return audio
    tr = types.SimpleNamespace(log_mel_spectrogram=log_mel_spectrogram)
    assert wg.guard(tr, types.SimpleNamespace(stft=log_mel_spectrogram)) is False
    assert tr.log_mel_spectrogram is log_mel_spectrogram
    assert "isn't 0.4.3's; running it as it is" in capsys.readouterr().err


def test_the_guard_is_written_against_the_installed_mlx_whisper(mlx):
    import importlib.metadata

    _, audio, tr = mlx
    assert importlib.metadata.version("mlx-whisper") == "0.4.3"
    assert wg.source_sha256(audio.stft, tr.log_mel_spectrogram) == wg.UPSTREAM_SHA256, \
        "mlx_whisper moved: compare its spectrogram with the blocks before pinning the new SHA-256"
    # transcribe() must still take a path, load the audio through this function, and look it up by name.
    assert "log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)" in inspect.getsource(tr.transcribe)
    assert tr.N_SAMPLES == wg.SILENCE
    assert wg.guard(tr, audio) is True
    ours = tr.log_mel_spectrogram
    assert wg.guard(tr, audio) is True and tr.log_mel_spectrogram is ours


@pytest.mark.parametrize("seconds,extra", [(0.01, 0), (0.5, 0), (7, 1), (29.99, 0), (30, 159), (59.99, 0), (60, 77),
                                           (89, 160), (119.5, 80), (150, 5)])
def test_blocks_give_the_same_bytes(mlx, ffmpeg, tmp_path, seconds, extra):
    whole, blocks = both(mlx, write(tmp_path / "a.wav", noise(seconds, extra, loud_at=0.99)))
    assert whole.shape == blocks.shape and whole.tobytes() == blocks.tobytes()


def test_without_the_silence_at_the_end_mlx_whispers_own_code_runs(mlx, ffmpeg, tmp_path, monkeypatch):
    """On an M1 the last 2 s of the blocks can differ in the last bits; the 30 s of silence are what covers them."""
    _, audio, tr = mlx
    assert wg.guard(tr, audio)
    monkeypatch.setattr(wg, "log_mel_blocks", lambda *a: pytest.fail("read in blocks"))
    for padding in (0, 479999, 480001):
        assert tr.log_mel_spectrogram(write(tmp_path / "a.wav", noise(2)), n_mels=128, padding=padding).shape[1] == 128


@pytest.mark.parametrize("loud_at", [0.0, 0.3, 0.95])
def test_the_loudest_value_is_the_whole_recordings(mlx, ffmpeg, tmp_path, loud_at):
    whole, blocks = both(mlx, write(tmp_path / "a.wav", noise(200, loud_at=loud_at)))
    assert whole.tobytes() == blocks.tobytes()


def test_blocks_need_a_fraction_of_the_memory(mlx, ffmpeg, tmp_path):
    mx, audio, _ = mlx
    path = write(tmp_path / "a.wav", noise(1200))

    def peak(run):
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(run())
        return mx.get_peak_memory() - base
    whole = peak(lambda: audio.log_mel_spectrogram(path, n_mels=128, padding=480000))
    with wave.open(path) as w:
        blocks = peak(lambda: wg.log_mel_blocks(w, 128, 480000))
    assert blocks * 5 < whole, (blocks >> 20, whole >> 20)


def test_only_a_16k_mono_16_bit_wav_is_read_in_blocks(mlx, ffmpeg, tmp_path, monkeypatch):
    mx, audio, tr = mlx
    assert wg.guard(tr, audio)
    seen = []
    monkeypatch.setattr(wg, "log_mel_blocks", lambda w, n, p: seen.append((w.getnframes(), n, p)))
    x = noise(2)
    tr.log_mel_spectrogram(write(tmp_path / "ok.wav", x), n_mels=128, padding=480000)
    assert seen == [(32000, 128, 480000)]
    for other in (write(tmp_path / "44k.wav", x, rate=44100), write(tmp_path / "stereo.wav", x, channels=2),
                  mx.array(x).astype(mx.float32)):
        assert tr.log_mel_spectrogram(other, n_mels=128, padding=480000).shape[1] == 128
    assert len(seen) == 1


def test_main_caps_the_cache_guards_and_passes_the_arguments_on(mlx, monkeypatch):
    mx, _, tr = mlx
    from mlx_whisper import cli
    limits, seen = [], []
    monkeypatch.setattr(mx, "set_cache_limit", limits.append)
    monkeypatch.setattr(cli, "main", lambda: seen.append((list(sys.argv), tr.log_mel_spectrogram.guarded)))
    monkeypatch.setattr(sys, "argv", ["x"])
    assert wg.main(["/a.wav", "--model", "/m"]) == 0
    assert limits == [1 << 30] and seen == [(["mlx_whisper", "/a.wav", "--model", "/m"], True)]


def test_a_wav_shorter_than_its_header_says_goes_to_mlx_whispers_own_code(tmp_path):
    whole = tmp_path / "whole.wav"
    write(whole, noise(2))
    data = whole.read_bytes()
    w = wg.pcm16(str(whole))
    assert w is not None
    w.close()
    short = tmp_path / "short.wav"
    size = (len(data) - 8 + 34).to_bytes(4, "little")
    listed = data[:4] + size + data[8:36] + b"LIST" + (26).to_bytes(4, "little") + b"INFOISFT"
    listed += (14).to_bytes(4, "little") + b"x" * 14 + data[36:]
    for whole_file in (data, listed):                    # ffmpeg writes a LIST chunk before the samples
        short.write_bytes(whole_file)
        w = wg.pcm16(str(short))
        assert w is not None and w.tell() == 0
        w.close()
        for lost in (1, 2, 30, len(data) // 2):
            short.write_bytes(whole_file[:-lost])
            assert wg.pcm16(str(short)) is None, lost
        for outer in (50, 1000):                         # the outer length is wrong: it won't open, or won't read
            short.write_bytes(whole_file[:4] + outer.to_bytes(4, "little") + whole_file[8:])
            assert wg.pcm16(str(short)) is None, outer
