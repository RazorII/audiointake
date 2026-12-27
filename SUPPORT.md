# Support

Questions go to [Discussions](https://github.com/RazorII/audiointake/discussions/categories/q-a), bugs to [Issues](https://github.com/RazorII/audiointake/issues), security problems to [SECURITY.md](SECURITY.md).

## What never goes in an issue

A `--json` record holds file paths, durations, speaker names and codes, never transcript text. Check the names and paths before you post one, and never post a transcript, a recording or a voiceprint.

## Known and planned

We know about these already, so they need no new issue unless one behaves differently from what's written here. Bigger additions are in the README's [What's planned](README.md#whats-planned).

- Without the Norwegian pack, Norwegian speech is transcribed as Swedish. `audiointake setup --pack nb` adds the pack, then transcribe with `--lang nb`; a recording that's already transcribed needs `--overwrite` too, or `audiointake apply` when its record offers Norwegian. With any language pack installed, audiointake usually says so when much of a recording of 2 minutes or more sounds Norwegian.
- On a Mac with less than 16 GB of memory, setup and doctor say memory and speed haven't been measured there (`memory_unmeasured`). We haven't tested one. On a Mac with 16 GB, audiointake itself needed up to 6.3 GiB for a 1-hour recording and up to 8.5 GiB for 4 hours; with `--lang nb`, up to 5.9 and 6.4 GiB.
- Norwegian is slow on older Macs: with `--lang nb`, an hour of conversation took 78 minutes on a MacBook Air (M1, 16 GB), against 9 minutes on a MacBook Pro (M5 Pro).
