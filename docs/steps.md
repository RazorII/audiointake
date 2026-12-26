# The engine steps

`src/audiointake/steps/` holds the engine: the speech-recogniser ensemble, the Thai worker, the Norwegian worker, speaker
identification, the word-level speaker merge, the slim timestamp sidecar and the RTTM reader. Except for `holes.py` and
`norwegian.py`, which were written for audiointake, each module keeps the logic of the engine it was ported from line
for line, so its outputs are byte for byte what that engine wrote; the goldens in `tests/fixtures/steps/` hold those
bytes. A change to anything here changes transcripts: measure before and after,
and say so in the pull request.

Every model runs in its own child process, one after another, so only one model is in memory at a time. The pure
steps (merging, the speaker merge, slimming, counting) run in the calling process. Children are started only through
`proc.run`, and every fixed command line comes from `argv.py`. The pipeline's children get the run's scrubbed
environment; a worker that starts a child of its own (the Thai and the Norwegian worker's diarizer, the speaker
worker's ffmpeg) passes on only the run variables from its own environment, and its allowlist is the one program its
parent gave it.

Run as a program (the Thai, Norwegian and speaker workers, and the ensemble's command line), a steps module stops its
children when it is stopped. Each child leads its own process group, so a signal to the program's group doesn't reach
them by itself: `ensemble.run_program` turns SIGTERM, SIGHUP and SIGINT into `Killed`, which unwinds through every
`finally` (work folders and temporary files go), then stops every child still running (SIGTERM to its group, SIGKILL a
second later) and exits 128 + the signal. A SIGKILL can't be caught: a program killed that way leaves its children to
the `proc.run` that started it.

| Module | Runs | What it does |
|---|---|---|
| `ensemble.py` | in process; starts the recognisers, Whisper and the Thai worker as children | Parakeet Ultra as the primary model, Parakeet v3 filling its gaps; the vote route for a language Parakeet reads less well; the Thai turns put in place |
| `parakeet_guard.py` | child (`python -I -B -X utf8 -m audiointake.steps.parakeet_guard AUDIO --model ...`), once per Parakeet model; setup's model check runs it too | parakeet-mlx's own command line, with 0.8.2's stft counting its frames as 0.5.3 did: 0.8.2 drops a recording's last partial frame, which changes how the model reads the whole last chunk. That frame reads zeros, never past the audio (0.5.3 read up to 112 samples past the end, and a NaN there turned a whole chunk into `<unk>`). Every frame 0.8.2 makes is unchanged; any other stft runs as it is, with one line on stderr |
| `whisper_guard.py` | child (`python -I -B -X utf8 -m audiointake.steps.whisper_guard AUDIO --model ...`), on the vote route; setup's model check runs it too | mlx_whisper's own command line with less memory on a long recording: the spectrogram is computed 60 seconds at a time, scaled by the whole recording's loudest value as mlx_whisper does, so its bytes are the same, and MLX keeps at most 1 GiB of freed buffers. Any other version's spectrogram runs as it is, with one line on stderr |
| `holes.py` | finding the holes and putting the words in: in process; reading them: child (`python -I -B -X utf8 -m audiointake.steps.holes WAV --model DIR --holes HOLES.json --out OUT.json`), after the diarizer, only when there is a hole | reads the parts of speaker turns that have no word in the transcript, each on its own |
| `thai.py` | child (`python -I -B -m audiointake.steps.thai run ...`) | screens for Thai with Whisper's language ID, finds the Thai speaker turns, transcribes them with the Thai model |
| `norwegian.py` | finding and reading the turns: child (`python -I -B -X utf8 -m audiointake.steps.norwegian run ...`), after the holes, only when Norwegian was asked for; `added` and `merge`: in process | checks each speaker turn's language with Whisper, reads the Norwegian ones with Whisper large-v3, and puts them in the place of Parakeet's words |
| `speaker_id.py` | `match` as a child (`python -I -B -m audiointake.steps.speaker_id match ...`); enrolment and the voiceprint calls in process | names diarizer labels from enrolled voiceprints; enrols voices with a check against mixed or misattributed speech |
| `merge_speakers.py` | in process | puts a speaker label on every word; `Speaker N` numbering; names |
| `slim_asr.py` | in process | the compact `.asr.json` sidecar (sentence and word timestamps) |
| `rttm.py` | in process | the one RTTM reader |

## ensemble

```python
ensemble.transcribe(audio, outdir, template, fmt, rt, *, force_lang=None, log, duration_s=None, keep_raw=False,
                    not_by_itself=()) -> EnsembleResult
```

Writes `<outdir>/<template>.json` (the recogniser's JSON shape: `{"text", "sentences": [...]}`) and/or
`<outdir>/<template>.txt` (one line), for `fmt` `"json"`, `"txt"` or `"all"`. `outdir` must be under `rt.work_root`:
the wavs a run makes (hundreds of MB for a long recording) are written beside it. Raises `AsrFailed` (`asr_failed`)
when the primary model fails, or when a merge step can't read what a model wrote; nothing is written then. When the
primary model fails, ffmpeg first decodes the recording to nowhere (`argv.decode_check`, stopping at the first
error): if that fails too, the code is `decode_failed` instead. `audio` is the recording itself, except when
ffmpeg's own choice of its audio stream is Apple Positional Audio, which ffmpeg can't decode, and another audio
stream isn't: the pipeline then passes a copy of that other stream (`argv.audio_stream_copy`, no re-encoding), and
the diarizer's wav is made from the same copy. `apply --choice` and `enroll` read such a recording the same
way; `enroll`'s copy of a clip keeps the clip's file name, in a numbered folder of its own.

- **Gap fill.** Ultra's text is kept; v3's words are inserted only where Ultra has nothing, at a mean confidence of
  at least 0.5, each filled run as its own sentence so the diarizer labels it by who spoke at that moment.
- **The vote route** (`VOTE_LANGS`, one entry per language). It runs when `lang()` finds the language's function
  words in Ultra's text (at least 30 words, a share of at least 0.08), or when `force_lang` names that language,
  and only when the route's pack is installed (`hu_vote` in `rt.routes` and the Whisper model in `rt.models`).
  Whisper large-v3 reads the loudness-normalised audio; Ultra and v3 overrule it where they agree; Ultra replaces
  segments Whisper looped on or invented and fills stretches it dropped. Any other `force_lang` changes nothing.
  `not_by_itself` names codes whose vote runs only when `force_lang` asks for it: a vote writes the whole recording
  and would leave nothing for the Norwegian worker, so a run that asks for Norwegian and not for Hungarian passes
  `hu` there.
- **What each Parakeet heard.** With `keep_raw`, Ultra's and v3's own outputs are kept beside the result until the run
  ends, because the Norwegian worker compares them.
- **Thai.** With `thai_screen` in `rt.routes` and the Whisper model installed, the Thai worker screens every
  recording. With `thai_turns` and the Thai model it also transcribes the Thai turns, and `thai()` drops Parakeet's
  words inside them and puts the Thai in their place. Without the Thai model the worker runs with `--screen-only`:
  it reports Thai it finds and nothing else changes.
- **The tag** (`EnsembleResult.tag`, and `asr=` in the classic sidecar): the models' manifest tags, e.g.
  `parakeet-ultra-mlx+parakeet-tdt-0.6b-v3-gapfill`, `whisper-large-v3+ultra/v3-vote`, `…+typhoon-whisper-large-v3-thai`.
  `+hu-failed` marks a vote that failed (the transcript is Ultra's alone) and `+th-failed` a Thai screen or Thai
  transcription that failed (the transcript is kept without it).

`EnsembleResult` fields beyond the paths and the tag:

| Field | Meaning |
|---|---|
| `hu_share` | the share of Ultra's words that are the vote language's function words |
| `hu_detected` | `lang()` found the vote language (whatever was forced) |
| `hu_route` | `"vote"` the vote ran; `"vote_failed"` it ran and failed (`+hu-failed`); `"no_pack"` the vote language was detected or forced but its pack isn't installed, so gap fill ran; `"gapfill"` gap fill ran for any other recording; `"none"` there was no fill (no fill model, or it failed) |
| `fill_ok` | false only when the fill model ran and failed |
| `thai` | `ThaiSummary`: `screened` (the worker ran and answered), `windows` and `thai_windows` (30 s windows screened, and those at P(th) ≥ 0.5), `turns` and `seconds` (Thai turns put in), `screen_only` (Thai found, no Thai model), `failed` (`+th-failed`) |
| `raw_ultra`, `raw_v3` | the files `keep_raw` kept: what Ultra and v3 each wrote, before gap fill; otherwise `None` |

`duration_s` sizes the children's timeouts (`proc.child_timeout`); without it each child gets six hours, so a long
recording is never cut off by a floor meant for a short one. `log` gets the stats lines (counts only), the tags
and a failed child's last stderr lines; never transcript text, and a child's stdout is never kept.

The module's command line keeps the engine's subcommands:

```
python -m audiointake.steps.ensemble lang    <primary.json>
python -m audiointake.steps.ensemble gapfill <primary.json> <fill.json> <out.json> [--tau 0.5]
python -m audiointake.steps.ensemble hu      <whisper.json> <ultra.json> <v3.json> <16k.wav> <out.json>
python -m audiointake.steps.ensemble thai    <base.json> <thai.json> <out.json>
python -m audiointake.steps.ensemble transcribe <audio> --output-dir D --output-template T [--output-format txt|json|all]
```

`transcribe` takes the run lock, gets its runtime from `setup.runtime.resolve(names=False)`, works in the run's work
folder, copies `T.json` / `T.txt` into `D`, prints the tag on stdout and exits 0. It exits 3 when the primary model
fails or a merge step fails (nothing is written then); a setup problem exits with its own code (3 when audiointake
isn't set up). A recording whose length ffprobe can't give runs with the six-hour cap on each child. It honours two
switches, and nothing else in the package reads them: `THAI=off` drops the
Thai routes, and `PARAKEET_FILL_MODEL` set to the empty string runs without the fill model. Children never see either
(they get the runtime's environment only). The other variables the reference implementation read (the model names, the
Whisper and diarizer paths, the voiceprint folder) are not read: the package runs its pinned, verified models.

## holes

Where a recording changes language, both Parakeet models can leave out whole speaker turns, and gap fill has nothing
to add there. So once the speakers are known, the pipeline looks for speech without words and has Ultra read it again.

- **Finding.** A hole is a part of a speaker's turn, 2 seconds or longer, without a word in the transcript. It ends
  where the turn ends, so two speakers' languages never share a clip. A sentence without word times (Whisper's, the
  Thai model's) counts as covered from 1 second before it to 1 second after it, because those times are that loose.
  Where two speakers' holes overlap, no moment is read twice.
- **Reading.** One child process, Ultra, each hole cut out by itself with 0.1 seconds on either side. A hole longer
  than 60 seconds is cut at a quiet moment. Only the holes are loaded, never the whole recording.
- **Putting in.** A reading goes in when its words have a mean confidence of at least 0.87, as sentences marked
  `"fill": true`. Nothing already in the transcript changes: a sentence that spans a hole is split there, with the
  same words at the same times. A word left on its own there can lose its speaker label when it lies outside every
  turn. A word the transcript already has right beside the hole isn't written again.
- **Before Norwegian.** What was read here is still Parakeet's. The Norwegian worker gets the added words as a list of
  their own, and those inside a Norwegian turn go like Parakeet's other words there.
- **What stays missing.** Shorter gaps, and readings the model isn't sure of: unclear speech, people talking over each
  other, a language Parakeet can't read. The limit isn't perfect there: in 300 Thai clips read without the Thai pack,
  13 of the 365 turns that had no words got made-up ones.
- **When it doesn't run.** Without speakers (`--no-speakers`, or no diarizer installed), because nothing then says
  where speech is; and in `apply`, which works from the transcript there is. A failed reading leaves the transcript
  as it was.

Both numbers, 2 seconds and 0.87, were measured with the pinned models. Another model needs them measured again.

## The Thai worker

```
python -I -B -m audiointake.steps.thai run WAV ULTRA_JSON V3_JSON|"" OUT --lid-model DIR
       [--fluidaudio BIN --nemotron DIR] [--typhoon DIR --typhoon-tag NAME] [--screen-only] [--rttm R]
```

`WAV` is 16 kHz mono; the two JSONs are the recognisers' outputs (`""` without v3). `--lid-model` is the Whisper
large-v3 folder. `--fluidaudio` (an absolute path) and `--nemotron` (both or neither) give speaker turns through
`argv.diarize`; without them the turns come from pauses in the audio's energy (voiced runs split at pauses of 0.3 s
or more). The ensemble passes them whenever the runtime has a diarizer, so only a Mac without the speaker program
takes the Thai turns from energy; `--no-speakers` drops the labels but keeps the diarizer for the Thai turns, so
the Thai text is the same with and without it. `--typhoon` is the converted Thai model and
`--typhoon-tag` the name the output and the tag give it; they go together, and the name never comes from the
folder. Output:

- no Thai: `{"thai": false, "windows", "max_p_th"}`, exit 0;
- `--screen-only` and Thai found: `{"thai": true, "screen_only": true, "windows", "thai_windows", "max_p_th"}`, exit 0;
- Thai found and transcribed: `{"thai": true, "model", "turns_from": "nemotron"|"energy", "windows", "thai_windows",
  "turns": [{start, end, spk, p_thai, p_en, text}], "stats"}`, exit 0;
- Thai found without `--typhoon` or `--screen-only`: exit 1.

Its constants are the engine's: the screen at P(th) 0.5 on voiced 30 s windows; the second pass that also counts the
East and Southeast Asian languages Whisper confuses with Thai (`THAI_LIKE`), only within 10 s of a confirmed Thai
turn (a known limit: someone speaking one of those languages next to Thai speech can be read as Thai); the English
veto from the two recognisers; turns of at most 15 s; a 440-token budget per turn. The mlx and numpy imports are
inside the functions, so the module imports without a Metal device.

## The Norwegian worker

```
python -I -B -X utf8 -m audiointake.steps.norwegian run WAV ULTRA_JSON V3_JSON|"" OUT --model DIR
       --state asked|forced [--reread JSON] [--exclude JSON] [--rttm R] [--fluidaudio BIN --nemotron DIR]
```

Parakeet has no Norwegian. It writes it as if it were Swedish, and is often sure of it, so nothing in its own output
shows where the Norwegian is. This worker asks Whisper for each turn's language, decides which turns are Norwegian and
reads those. It runs only when `nb` is among the `--lang` codes and the pack is installed, after the holes are filled
and before the speakers are matched. When the vote route has written the whole recording as Hungarian, it doesn't run
(`norwegian_skipped`).

`WAV` is 16 kHz mono; the two JSONs are the Parakeet outputs as Parakeet wrote them, before gap fill (`""` without v3).
`--model` is the Whisper large-v3 folder, loaded once for the check and the reading. `--reread` holds the words the
hole reading added (`added(before, after)` lists them), `--exclude` the stretches another step has already written (the
Thai turns), as start and end pairs. `--rttm` gives the speaker turns; `--fluidaudio` and `--nemotron` (both or
neither) make them here when there are none. Without either, or when the diarizer fails or finds nobody, the turns come
from pauses in the sound and have no speaker.

**Asked or forced.** `--state asked` is Norwegian beside other languages (`--lang en,nb`), and `apply --lang nb` unless
the first run was a typed `--lang nb` that had no pack yet: each turn is checked, and a Swedish or Danish one stays.
`--state forced` is a typed `--lang nb` alone: whatever isn't clearly English is Norwegian.

**Which turns are Norwegian.** The turns are made as the Thai worker makes them (flattened, the same speaker's joined
at under 0.3 s, at most 15 s), with the excluded stretches cut out first. Each turn of 1 second or more is checked, and
the first of these that holds decides it:

| Name | What decides |
|---|---|
| `english-words` | English: both Parakeets heard the same clear English words, and English is Whisper's likeliest language that isn't Norwegian, at 0.15 or more. Four words when Whisper says Norwegian, two when it doesn't |
| `norwegian` | Norwegian: Whisper's `no` and `nn` together at 0.5 or more |
| `english` | English: on top at 0.8 or more |
| `other-language` | another language, so it stays: on top at 0.8 or more, in a turn of 2 seconds or more. In a shorter one Whisper misses Norwegian too often for its no to count |
| `english-reread` | English: two clear English words that only the hole reading heard |

A turn that none of them decides, or that is too short to check, follows its neighbours:

| Name | What decides |
|---|---|
| `english-ahead` | it stays: its own check puts English before Norwegian, and at least a tenth of the recording's decided turns are English |
| `neighbour` | Norwegian: the nearest decided turn before or after it is, within 10 seconds |
| `undecided` | it stays: no Norwegian turn is near |

With `--state forced` a turn is Norwegian unless `english-words`, `english`, `english-reread` or `english-ahead` holds;
the ones only that makes Norwegian are marked `forced`.

**Reading.** One speaker's Norwegian turns less than 1 second apart are joined, up to 28 seconds, and read as one clip,
with up to 0.4 seconds of sound on each side but never any of a neighbouring turn or an excluded stretch. A reading
that repeats itself (it compresses better than Whisper's own limit of 2.4, or collapses) is read again in halves, and a
half that still does at temperatures 0.2 and 0.4 with a fixed seed, so two runs give the same text. Up to four copies
in a row are speech ("ja, ja, ja, ja") and stay. A half that never stops is written with its runaway repeat folded to
one copy. Only a clip that was nothing but the repeat is given up. The subtitle credits Whisper makes up for sound it
can't make out ("Teksting av" and a name) are dropped when they're the whole reading, and cut when they follow a
finished sentence. One cut short, "Teksting" alone or a thanks for watching goes only when it's the whole reading and
Parakeet heard nothing like it there, because people say those too. Each clip gets at most 440 tokens.

**Sound it left out.** Whisper sometimes stops before the speech does, or skips some of it, and nothing in its text
says so. Where 1 second of voice or more has no word, between two words or at a turn's ends, that stretch is read once
more by itself, and what it gives goes in there. It's left out when it's English, by the same rules as a turn, or when
its reading is empty, repeats itself or is a credit. A stretch of 3 seconds of voice or more that still has no word
ends the sentence at the word before it, so the gap shows and `speech_not_transcribed` can count it.

**Putting it in.** `merge(doc, result)` drops the Parakeet words whose middle lies in `clips`, the sound a turn was
written for, whatever their confidence, and splits a sentence at what goes; no word outside them changes. A word is
where its letters and digits are: Parakeet can time its full stop seconds later. A sentence that has no word times goes
only when it lies wholly inside a clip, and one with a `lang` (Thai) is never touched. Each written turn becomes one
sentence with `"lang": "nb"`, its word times where Whisper's fit the text, and its speaker's label when the turns have
speakers. Parakeet's words stay where Whisper wrote nothing: in a clip that was empty, a credit or given up, and in a
stretch that was somebody else's English. Without a Norwegian turn `merge` returns the document it was given.

Output, with exit 0: `norwegian` (false when no turn was written), `state`, `model`, `turns_from` (`"nemotron"` or
`"energy"`), `turns` (start, end, speaker, text and words), `clips` (the sound they were written for), `stats` (counts
only) and `debug` (every turn's check and what decided it). It lies in the run's work folder and goes with it. For
measuring, `AUDIOINTAKE_KEEP_STEPS=DIR` in the environment keeps a copy in `DIR` as `<stem>.norwegian.json`, or as
`<stem>.<record id>.norwegian.json` for a second recording of that name in the same command. It holds transcript text,
and audiointake never deletes it. Every failure exits with another code and writes no output.

In `stats`, a clip whose first reading repeated itself (`looped`) is then `repaired` (it reads well in halves),
`shortened` (written without the repeat, so something may be missing) or `given_up` (Parakeet's words stay), or its
second reading was `empty` or a credit (`made_up`). `holes` and `filled` count the stretches that were read once more
and those that gave words. `unread` is the seconds of voice in the written clips that still have no word, in stretches
of a second or more, without those that turned out to be English. The clips that gave no text at all aren't in it:
audiointake adds them from `debug` before it says how much Norwegian stayed unread.

So a run that asks for Norwegian ends in one of three ways: Norwegian turns put in (`+whisper-large-v3-norwegian` in
the tag); none worth the name (the note `norwegian_none`): no turn was written, and what it took for Norwegian and
couldn't read comes to less than 5 seconds, as when a turn in another language is misheard; or the step failed, or
wrote nothing and left 5 seconds or more unread (the warning `norwegian_failed`, `+nb-failed` in the tag). In the last
two the transcript stays the core models' own.

**Known limits.**

- **Turns under a second can't be checked.** There's too little sound, so they follow their neighbours, and a short
  English answer between Norwegian turns can come out in Norwegian. It stays when Whisper finds no Norwegian in it.
- **Two people at once.** Each stretch of sound is one speaker's. What another says in Norwegian at the same time comes
  under the first one's name or not at all.
- **English in a mostly Norwegian recording.** Some longer English turns come out in Norwegian too: Whisper hears them
  as Norwegian and the two Parakeets didn't agree on enough English words, or no check decides the turn and it follows
  a Norwegian neighbour. `english-ahead` prevents that only when at least a tenth of the decided turns are English.
- **Swedish and Danish.** With `--state forced` they come out in Norwegian, because only English is kept. With `asked`
  they stay when Whisper is sure of them; a turn shorter than 2 seconds, or one Whisper isn't sure of, follows a
  Norwegian neighbour. Danish next to Norwegian hasn't been tested.
- **Bokmål only.** Whisper is told to write Norwegian and writes Bokmål. Speech it hears as Nynorsk (`nn`) counts as
  Norwegian and is written in Bokmål as well.

The numbers were set and judged on public recordings; measure them again when Whisper or Parakeet changes. The mlx and
numpy imports are inside the functions, so the module imports without a Metal device.

## Speaker ID

The worker, as the pipeline runs it after diarization:

```
python -I -B -m audiointake.steps.speaker_id match WAV RTTM --out OUT --voices DIR --model ONNX
```

It prints `label<TAB>name|-<TAB>score<TAB>why` per label and writes the speakers sidecar (`engine`, the thresholds,
`enrolled`, `labels`: per label `name`, `score`, `best_guess`, `runner_up`, `speech_s`, `why`). The sidecar names
every enrolled person, so outside `--format sidecars` only the labels that were named reach a transcript or a record.
A label is named with at least 8 s of clean speech (its turns minus any overlap, 0.25 s trimmed at each cut), a
cosine of at least 0.58 to that person's voiceprint, and a lead of at least 0.08 over the next. The other
subcommands keep their arguments and need `--voices` and `--model` too:

```
... enroll-label NAME WAV RTTM LABEL --source "what this is" [--lang XX] [--force] --voices DIR --model ONNX
... enroll NAME LANG CLIP... [--force] [--ffmpeg PATH] --voices DIR --model ONNX
... list --voices DIR --model ONNX
... check --voices DIR --model ONNX
```

Every failure of the command line prints `speaker_id: <message>` on stderr and exits 1; an invalid name is refused
before the model loads.

Library calls (for the CLI's `enroll` and `voices`): `match`, `enroll_label` (up to 30 s of a label's clean
speech), `enroll_clips` (up to 60 s of each clip's longest 10 s pieces), `list_prints`, `check_prints`,
`remove_print`, `rename_print`, `voices_digest` (per print made with this model: file name, model hash and
`updated`, never vectors; `""` when there is none, the same value as `voices.digest`), `scan` (counts: usable
prints, prints made with another model, other files), `check_name`. A refused source raises `HeldBack` with its
reasons as codes (`not_matching_print`, `matches_someone_else`, `mixed_voices`, `two_voices`, in that order); too
little speech raises `TooLittleSpeech` (`too_little_speech`); a clip ffmpeg can't read raises `ClipUnreadable`
(`decode_failed`, an `AudioIntakeError`). Nothing is written for a refused source. `enroll_clips` adds clips one
after another, each written as it passes, so a clip that fails leaves the earlier ones enrolled: every exception it
raises carries `results`, the clips already added. Each clip's 16 kHz copy goes in `work_dir`, else in the
environment's `TMPDIR` (the run's work folder when the pipeline calls it).

Voiceprints are `<voices>/<name lowercased>.json`: `{name, model_sha256, vectors: [{vec, source, seconds, lang,
added}], updated}`, folder 0700 and files 0600. Every top-level `*.json` not starting with `.` is read as a
voiceprint; a file made with another model file is skipped, never mixed in.

## Merge, slim, RTTM

```python
merge_speakers.merge(asr, rttm_text, names, split=True) -> Merged
merge_speakers.count_speakers(rttm_text) -> int
slim_asr.slim(d) -> str
rttm.segments_from_text(text) -> list[dict]
rttm.segments_from_path(path) -> list[dict]
```

`merge` returns the lines the command line writes (`"Speaker 1: ..."`, or a name) and one `Turn` per line with
its label, display, start and end. `names` maps a label to its display; a label without one (an empty or `None`
display counts as none) is `Speaker N`,
numbered in order of first appearance among the labels without a name, so passing a display for every label keeps
everyone's number. Without diarization there is one plain line and one `Turn` per sentence (label `None`, display
`""`). An ASR JSON with no sentence raises `NoSentences`: the plain text stands, and that isn't a failed merge.

Each word goes to the speaker turn it overlaps most. One that overlaps none takes the label of the word before it in
its sentence, else of the word after it, else the sentence's own. Parakeet sometimes starts and ends a word at the
same moment, so it overlaps nothing, even inside a turn. When such a word or sentence finds no speaker any other way,
it goes to the turn that starts at that moment or before and ends after it. Where turns overlap, that's the one that
began last, and of two that began together the first in the RTTM. Any other word outside every turn is `Speaker ?`.

`slim` returns the sidecar's exact text: compact JSON, start and end to 3 decimals, words to 2, `"w"` only where the
words rejoin to the sentence text. The RTTM reader counts fields from the right, because a file id can contain
spaces.

## The goldens

`tests/fixtures/steps/` holds synthetic inputs (made-up words, placeholder names, tone "voices") and the outputs the
reference implementation produced from them; `manifest.json` lists each case. Audio, voiceprints and speaker sidecars are
never stored: the tests rebuild audio from seeds (`fixtures/steps/synth.py`) and compare sidecars and voiceprints by
SHA-256. The goldens are regenerated only by the maintainer, from the reference implementation, and a change to them is a
change to every transcript.
