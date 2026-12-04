# Support

Questions go to [Discussions](https://github.com/RazorII/audiointake/discussions/categories/q-a), bugs to [Issues](https://github.com/RazorII/audiointake/issues), security problems to [SECURITY.md](SECURITY.md).

## What never goes in an issue

A `--json` record holds file paths, durations, speaker names and codes, never transcript text. Check the names and paths before you post one, and never post a transcript, a recording or a voiceprint.

## Known and planned

We know about these already, so they need no new issue unless one behaves differently from what's written here. Bigger additions are in the README's [What's planned](README.md#whats-planned).

- Norwegian speech is transcribed as Swedish, with no warning. Meanwhile, no setting fixes it. Planned: a Norwegian pack, and a warning when the speech isn't in a language audiointake reads.
- `apply --choice speakers` and `enroll` stop on a recording whose default audio track is Apple Positional Audio, such as a Vox.md Spatial Audio take. `transcribe` reads these since 0.1.3. Meanwhile, make a stereo copy with `ffmpeg -i take.mp4 -map 0:a:0 -c copy take.m4a` and use that. Planned: both read them as `transcribe` does.
- On a Mac with 16 GB of memory or less, setup and doctor say memory and speed haven't been measured there (`memory_unmeasured`). It still runs, and long recordings may be slow. Planned: measurements on 16 GB, then the warning only where it still applies.
