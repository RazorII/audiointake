"""mlx_whisper's command line with its memory held down on long recordings (mlx_whisper 0.4.3).

  python -I -B -X utf8 -m audiointake.steps.whisper_guard AUDIO --model DIR ...   (mlx_whisper's own arguments)

mlx_whisper builds the log-mel spectrogram of the whole recording in one go, with the model already loaded: about
0.7 MiB for every second of audio, close to 10 GiB for four hours. And MLX keeps the memory its operations are done
with for reuse, by default up to one and a half times what the GPU should hold. So this module

* caps that cache (``CACHE_LIMIT``). The cap changes what is kept, never what is computed;
* puts ``log_mel_spectrogram`` below in place of mlx_whisper's own, known by the SHA-256 of its source. It reads a
  16 kHz mono 16-bit wav (what the vote is given) block by block and gives the same values, byte for byte, with the
  30 s of silence ``transcribe()`` adds at the end. Without them the last 2 s can differ in the last bits (seen on an
  M1, not on an M5), so that goes to mlx_whisper's own function, as any other input does, and as everything does when
  the source is another version's, with one line on stderr.

``log_mel_spectrogram`` follows mlx_whisper 0.4.3's ``log_mel_spectrogram`` and ``stft`` (MIT, the licence in
THIRD-PARTY.md). Nothing here imports MLX or mlx_whisper until it runs.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
import wave
from types import ModuleType

MODULE = "audiointake.steps.whisper_guard"
# mlx_whisper 0.4.3: the two functions rewritten below, in this order
UPSTREAM_SHA256 = "53047087435d653dcece87f8676e529b14e671181deea774ddec2d7558ae2095"
CACHE_LIMIT = 1 << 30        # bytes MLX may keep for reuse
SILENCE = 480000             # samples transcribe() adds at the end (mlx_whisper's N_SAMPLES); see above
BLOCK = 6000                 # frames at a time (60 s). A multiple of 100: other sizes can change the last bits


def source_sha256(*fns) -> str | None:
    try:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        return None


def _pcm16(path: str) -> wave.Wave_read | None:
    """The wav, open, when it is 16 kHz mono 16-bit PCM and as long as its header says; None for anything else."""
    try:
        w = wave.open(path, "rb")
    except (OSError, EOFError, RuntimeError, wave.Error):   # RuntimeError: sizes that contradict each other
        return None
    try:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2) and w.getnframes() > 0:
            w.setpos(w.getnframes() - 1)
            if len(w.readframes(1)) == 2:                      # its last sample is there
                w.rewind()
                return w
    except (OSError, RuntimeError):                            # a length that contradicts another one in the header
        pass
    w.close()
    return None


def _samples(w: wave.Wave_read, lo: int, hi: int, total: int, pad: int):
    """int16 samples ``lo`` to ``hi`` of the recording as the spectrogram sees it: silence up to ``total`` samples,
    then ``pad`` samples mirrored at each end."""
    import numpy as np

    n = w.getnframes()
    at = np.abs(np.arange(lo, hi) - pad)                       # before the start: mirrored
    at = np.where(at >= total, 2 * (total - 1) - at, at)       # past the end: mirrored
    out = np.zeros(hi - lo, np.int16)
    real = at < n
    if real.any():
        first, last = int(at[real].min()), int(at[real].max())
        w.setpos(first)
        x = np.frombuffer(w.readframes(last - first + 1), "<i2")
        out[real] = x[at[real] - first]
    return out


def log_mel_blocks(w: wave.Wave_read, n_mels: int, padding: int):
    """mlx_whisper's log-mel spectrogram of the wav, computed ``BLOCK`` frames at a time."""
    import mlx.core as mx
    from mlx_whisper.audio import HOP_LENGTH as HOP, N_FFT, hanning, mel_filters

    pad = N_FFT // 2
    total = w.getnframes() + padding
    frames = (total + 2 * pad - N_FFT + HOP) // HOP - 1        # upstream drops the last frame
    window, filters = hanning(N_FFT), mel_filters(n_mels).T
    blocks, top = [], None
    for s in range(0, frames, BLOCK):
        e = min(s + BLOCK, frames)
        x = mx.array(_samples(w, s * HOP, (e - 1) * HOP + N_FFT, total, pad)).astype(mx.float32) / 32768.0
        rows = mx.as_strided(x, shape=[e - s, N_FFT], strides=[HOP, 1])
        spec = mx.maximum(mx.fft.rfft(rows * window).abs().square() @ filters, 1e-10).log10()
        loudest = spec.max()
        mx.eval(spec, loudest)
        blocks.append(spec)
        top = loudest if top is None else mx.maximum(top, loudest)
    floor = top - 8.0                                          # the whole recording's loudest value, as upstream
    for i, spec in enumerate(blocks):
        blocks[i] = (mx.maximum(spec, floor) + 4.0) / 4.0
        mx.eval(blocks[i])
    return mx.concatenate(blocks)


def guard(transcribe: ModuleType, audio: ModuleType) -> bool:
    """Put the block-wise spectrogram in place of mlx_whisper's own, when that is the one written against; True if
    it did. ``transcribe`` is the module that calls it (it holds the function by name)."""
    upstream = transcribe.log_mel_spectrogram
    if getattr(upstream, "guarded", False):
        return True
    if source_sha256(getattr(audio, "stft", None), upstream) != UPSTREAM_SHA256:
        print("whisper guard: mlx_whisper's spectrogram isn't 0.4.3's; running it as it is", file=sys.stderr)
        return False

    def log_mel_spectrogram(audio, n_mels: int = 80, padding: int = 0):
        w = _pcm16(audio) if isinstance(audio, str) and padding == SILENCE else None
        if w is None:
            return upstream(audio, n_mels=n_mels, padding=padding)
        with w:
            return log_mel_blocks(w, n_mels, padding)

    log_mel_spectrogram.guarded = True
    transcribe.log_mel_spectrogram = log_mel_spectrogram
    return True


def main(args: list[str] | None = None) -> int:
    import mlx.core as mx
    import mlx_whisper.audio as audio
    from mlx_whisper import cli

    mx.set_cache_limit(CACHE_LIMIT)
    guard(sys.modules["mlx_whisper.transcribe"], audio)        # the package's own `transcribe` is the function
    sys.argv = ["mlx_whisper", *(sys.argv[1:] if args is None else args)]     # its parser reads sys.argv
    cli.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
