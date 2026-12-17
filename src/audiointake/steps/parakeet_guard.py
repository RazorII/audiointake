"""parakeet-mlx's command line, run only on the stft that stays inside the audio (upstream issue #66).

  python -I -B -X utf8 -m audiointake.steps.parakeet_guard AUDIO --model DIR ...   (parakeet-mlx's own arguments)

parakeet-mlx 0.5.3 framed the padded audio with ``as_strided`` in rows of ``n_fft`` samples but counted the rows by
``win_length``. Parakeet's models use n_fft 512 and win_length 400, so the last row of every chunk read up to 112
samples past the end of the audio's buffer; a NaN there turned a whole chunk into ``<unk>``, rarely and not the
same way twice. Until audiointake 0.1.5 this module replaced that stft with a copy that read zeros instead.
parakeet-mlx 0.8.1 fixed it upstream by counting the rows by ``n_fft``, and audiointake pins a fixed release, so
nothing is replaced any more: the module checks that the installed stft is the fixed one it was checked against
(known by the SHA-256 of its source) and says so in one stderr line when it isn't, then runs parakeet-mlx as it is.

Both callers (the ensemble step and setup's model check) build the command with ``argv.parakeet``. Nothing here
imports MLX or parakeet-mlx until it runs.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
from types import ModuleType

MODULE = "audiointake.steps.parakeet_guard"
FIXED_STFT_SHA256 = "6369005f5aec3136de15e36178c40491f99d637a89b6b3ea8a3daabbb38080db"   # parakeet-mlx 0.8.2


def source_sha256(fn) -> str | None:
    try:
        return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        return None


def guard(audio: ModuleType) -> bool:
    """True when parakeet-mlx's stft is the fixed one this was checked against; otherwise one line on stderr."""
    if source_sha256(getattr(audio, "stft", None)) == FIXED_STFT_SHA256:
        return True
    print("parakeet guard: parakeet-mlx's stft isn't the checked 0.8.2 one; running it as it is", file=sys.stderr)
    return False


def main(args: list[str] | None = None) -> int:
    import parakeet_mlx.audio as audio
    from parakeet_mlx.cli import app

    guard(audio)
    app(args=list(sys.argv[1:] if args is None else args), prog_name="parakeet-mlx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
