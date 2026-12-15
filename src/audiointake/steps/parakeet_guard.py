"""parakeet-mlx's command line, with its stft kept inside the audio (parakeet-mlx 0.5.3; upstream issue #66).

  python -I -B -X utf8 -m audiointake.steps.parakeet_guard AUDIO --model DIR ...   (parakeet-mlx's own arguments)

parakeet-mlx 0.5.3 frames the padded audio with ``as_strided`` in rows of ``n_fft`` samples but counts the rows by
``win_length``. Parakeet's models use n_fft 512 and win_length 400, so the last row of every chunk reads up to 112
samples past the end of the audio's buffer, from whatever memory follows it. The window is zero there, so a finite
value changes nothing; a NaN or an infinity turns that row's features into NaN, the chunk's normalisation spreads it
over the whole chunk, and the chunk decodes as ``<unk>``: rarely, and not the same way twice.

Here the padded audio gets n_fft - win_length zeros at its end before the framing, so the last row reads those
instead. The row count stays as it was, so every finite result is the same, byte for byte. parakeet-mlx 0.8.1
fixed this upstream, so the guard replaces only the stft it was written against (0.5.3's, known by the SHA-256 of
its source); any other stft runs unchanged, with one line on stderr saying so.

``stft`` below is parakeet-mlx 0.5.3's (Apache-2.0, the licence in THIRD-PARTY.md), changed only where marked.

Both callers (the ensemble step and setup's model check) build the command with ``argv.parakeet``. Nothing here
imports MLX or parakeet-mlx until it runs.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
from types import ModuleType

MODULE = "audiointake.steps.parakeet_guard"
UPSTREAM_STFT_SHA256 = "4cf7d76daf5a6a46c40619d6748070f19cdbf60b3d4c6f4675c1abae0d851db1"   # parakeet-mlx 0.5.3


def stft(x, n_fft, hop_length=None, win_length=None, window=None, axis=-1, pad_mode="reflect"):
    """parakeet-mlx 0.5.3's ``audio.stft``, line for line, plus the zeros after the padded audio."""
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
    t = (x.size - win_length + hop_length) // hop_length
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
        print("parakeet guard: parakeet-mlx's stft isn't 0.5.3's; running it unguarded", file=sys.stderr)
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
