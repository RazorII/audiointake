"""parakeet-mlx's command line, with audiointake's stft frame count kept (parakeet-mlx 0.8.2).

  python -I -B -X utf8 -m audiointake.steps.parakeet_guard AUDIO --model DIR ...   (parakeet-mlx's own arguments)

parakeet-mlx 0.5.3 framed the padded audio with ``as_strided`` in rows of ``n_fft`` samples but counted the rows by
``win_length``. Parakeet's models use n_fft 512 and win_length 400, so the last row of a chunk read up to 112 samples
past the end of the audio's buffer; a NaN there turned a whole chunk into ``<unk>`` (upstream issue #66). Until
audiointake 0.1.5 this module gave that row zeros to read instead. parakeet-mlx 0.8.1 fixed the read upstream by
counting the rows by ``n_fft``, which drops that last row whenever a chunk's length isn't a multiple of the hop:
only a recording's last chunk, by one 10 ms frame, but the model then reads the whole last chunk differently
(measured on 77 recordings on 2026-12-17: every transcript difference between 0.5.3 and 0.8.2 sat there).

So the guard keeps the row count audiointake's transcripts were made with: it replaces 0.8.2's stft, known by the
SHA-256 of its source, with the copy below, which counts the rows by ``win_length`` and gives the last row zeros to
read. Every row upstream also makes is the same, byte for byte. Any other stft runs unchanged, with one line on
stderr saying so.

``stft`` below is parakeet-mlx 0.8.2's (Apache-2.0, the licence in THIRD-PARTY.md), changed only where marked.

Both callers (the ensemble step and setup's model check) build the command with ``argv.parakeet``. Nothing here
imports MLX or parakeet-mlx until it runs.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
from types import ModuleType

MODULE = "audiointake.steps.parakeet_guard"
UPSTREAM_STFT_SHA256 = "6369005f5aec3136de15e36178c40491f99d637a89b6b3ea8a3daabbb38080db"   # parakeet-mlx 0.8.2


def stft(x, n_fft, hop_length=None, win_length=None, window=None, axis=-1, pad_mode="reflect"):
    """parakeet-mlx 0.8.2's ``audio.stft``, line for line, but rows counted by win_length, with zeros to read."""
    import mlx.core as mx

    if win_length is None:
        win_length = n_fft
    if hop_length is None:
        hop_length = n_fft // 4
    if window is None:
        window = mx.ones(win_length)

    if win_length != n_fft:
        if win_length > n_fft:
            window = window[:n_fft]
        else:
            padding = [(0, n_fft - win_length)]
            window = mx.pad(window, padding)

    def _pad(x, padding, pad_mode="reflect"):
        if pad_mode == "constant":
            return mx.pad(x, [(padding, padding)])
        elif pad_mode == "reflect":
            prefix = x[1 : padding + 1][::-1]
            suffix = x[-(padding + 1) : -1][::-1]
            return mx.concatenate([prefix, x, suffix])
        else:
            raise ValueError(f"Invalid pad_mode {pad_mode}")

    padding = n_fft // 2
    x = _pad(x, padding, pad_mode)

    strides = [hop_length, 1]
    t = (x.size - win_length + hop_length) // hop_length   # the guard: 0.5.3's row count, not n_fft's
    if n_fft > win_length:   # the guard: the last row's n_fft - win_length samples past the audio are zeros
        x = mx.concatenate([x, mx.zeros((n_fft - win_length,), dtype=x.dtype)])
    shape = [t, n_fft]
    x = mx.as_strided(x, shape=shape, strides=strides)
    return mx.fft.rfft(x * window)


def source_sha256(fn) -> str | None:
    try:
        return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        return None


def guard(audio: ModuleType) -> bool:
    """Put the guarded stft in place of parakeet-mlx's own, when that is the one written against; True if it did."""
    current = getattr(audio, "stft", None)
    if current is stft:
        return True
    if source_sha256(current) != UPSTREAM_STFT_SHA256:
        print("parakeet guard: parakeet-mlx's stft isn't 0.8.2's; running it unguarded", file=sys.stderr)
        return False
    audio.stft = stft          # get_logmel looks stft up in its module when it runs
    return True


def main(args: list[str] | None = None) -> int:
    import parakeet_mlx.audio as audio
    from parakeet_mlx.cli import app

    guard(audio)
    app(args=list(sys.argv[1:] if args is None else args), prog_name="parakeet-mlx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
