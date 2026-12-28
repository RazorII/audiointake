# Benchmarks

How well each release of audiointake transcribes, how often it puts the right speaker on a word, and how fast it works, measured the same way for every release. Each release is installed the way a user installs it, set up in a data folder of its own, and transcribes the same public clips and meetings, so a change between two releases is a change in audiointake, not in the test.

![Word error rates on FLEURS and AMI, words with the right speaker and the real-time factor on AMI, by release](benchmarks/history.svg)

The dashed lines are [Minutes](https://github.com/silverstein/minutes) 0.44.1, an open-source app that records and transcribes meetings on the device, on the same clips and meetings with its default settings: [how it was run](#other-tools-on-the-same-test).

AMI's word error rate sits far above FLEURS' because the test is much harder. A FLEURS clip is one sentence read aloud. Each AMI meeting is four people in conversation (in three of the meetings, a design team acting out set roles; the fourth, an ordinary meeting), recorded by one microphone of an eight-microphone array in the room rather than by headsets, and in 18 % of their speech time two or more people talk at once. The AMI transcripts also count every filler and broken-off word, such as "uh", "um" and "mm-hmm", about 5 % of their words, and a transcript that leaves one out is charged an error.

<!-- bench-history:start -->
| Version | Date | Mac | Dataset | Word error rate, FLEURS German (%) ↓ | Word error rate, FLEURS Spanish (%) ↓ | Word error rate, FLEURS Hungarian (%) ↓ | Character error rate, FLEURS Thai (%) ↓ | Word error rate, AMI meetings (%) ↓ | Words with the right speaker, AMI meetings (%) ↑ | Real-time factor, AMI meetings ↓ | Word error rate, FLEURS Norwegian (%) ↓ | Raw run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1.0 | 2026-11-17 | no run: the same models and transcription path as 0.1.2, whose run stands for this release; 0.1.0 can no longer be set up, as the speaker model's upstream file was replaced on 2026-11-19 |  |  |  |  |  |  |  |  |  |  |
| 0.1.1 | 2026-11-28 | no run: the same models and transcription path as 0.1.2, whose run stands for this release; 0.1.2 changed only the version, an install hint and the pin of its build tool |  |  |  |  |  |  |  |  |  |  |
| 0.1.2 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  |  | 41.25 | 97.67 | 0.0268 |  | [`run-0.1.2-2026-12-17.json`](benchmarks/run-0.1.2-2026-12-17.json) |
| 0.1.2 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 3.45 | 2.6 | 13.92 | 6.33 |  |  |  |  | [`run-0.1.2-2026-12-17.json`](benchmarks/run-0.1.2-2026-12-17.json) |
| 0.1.3 | 2026-12-04 | no run: the same models and transcription path as 0.1.2, whose run stands for this release; 0.1.3 only picks another audio stream when a file's default is Apple Positional Audio, and every clip and meeting here has one stream |  |  |  |  |  |  |  |  |  |  |
| 0.1.4 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  |  | 41.25 | 97.67 | 0.0277 |  | [`run-0.1.4-2026-12-17.json`](benchmarks/run-0.1.4-2026-12-17.json) |
| 0.1.4 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 3.45 | 2.6 | 13.92 | 6.33 |  |  |  |  | [`run-0.1.4-2026-12-17.json`](benchmarks/run-0.1.4-2026-12-17.json) |
| 0.1.5 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  |  | 41.25 | 97.68 | 0.028 |  | [`run-0.1.5-2026-12-17.json`](benchmarks/run-0.1.5-2026-12-17.json) |
| 0.1.5 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 3.45 | 2.6 | 13.92 | 6.33 |  |  |  |  | [`run-0.1.5-2026-12-17.json`](benchmarks/run-0.1.5-2026-12-17.json) |
| 0.1.6 | 2026-12-18 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  |  | 41.25 | 97.68 | 0.0274 |  | [`run-0.1.6-2026-12-18.json`](benchmarks/run-0.1.6-2026-12-18.json) |
| 0.1.6 | 2026-12-18 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 3.45 | 2.3 | 13.92 | 6.33 |  |  |  |  | [`run-0.1.6-2026-12-18.json`](benchmarks/run-0.1.6-2026-12-18.json) |
| 0.1.7 | 2026-12-26 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  |  | 41.14 | 97.68 | 0.0274 |  | [`run-0.1.7-2026-12-26.json`](benchmarks/run-0.1.7-2026-12-26.json) |
| 0.1.7 | 2026-12-26 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 3.45 | 2.3 | 13.92 | 6.33 |  |  |  |  | [`run-0.1.7-2026-12-26.json`](benchmarks/run-0.1.7-2026-12-26.json) |
| 0.1.8 | 2026-12-28 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  |  | 41.14 | 97.68 | 0.0273 |  | [`run-0.1.8-2026-12-28.json`](benchmarks/run-0.1.8-2026-12-28.json) |
| 0.1.8 | 2026-12-28 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 3.45 | 2.3 | 13.92 | 6.33 |  |  |  |  | [`run-0.1.8-2026-12-28.json`](benchmarks/run-0.1.8-2026-12-28.json) |
| 0.1.8 | 2026-12-28 | MacBook Pro, Apple M5 Pro, 64 GB (norwegian) | `google/fleurs` @`d5f215a493cf` |  |  |  |  |  |  |  | 8.13 | [`run-0.1.8-2026-12-28.json`](benchmarks/run-0.1.8-2026-12-28.json) |

The chart joins a line only between runs on the same Mac and the same dataset revision (and variant, where one is named), so a changed machine or dataset starts a new line.

## Other tools on the same test

Each row is another tool measured on a Mac and a dataset revision the runs above use, with the same metrics. A blank cell is a metric the tool doesn't produce. The chart draws each as a dashed line.

| Tool | Date | Mac | Dataset | Word error rate, FLEURS German (%) ↓ | Word error rate, FLEURS Spanish (%) ↓ | Word error rate, FLEURS Hungarian (%) ↓ | Word error rate, AMI meetings (%) ↓ | Real-time factor, AMI meetings ↓ | How it was run | Raw run |
|---|---|---|---|---|---|---|---|---|---|---|
| [Minutes](https://github.com/silverstein/minutes) 0.44.1 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `ami` @`6cf864f147a6` |  |  |  | 41.52 | 0.0281 | `minutes process -t meeting`, its meeting route, with its default settings, which ran Parakeet v3 (parakeet-tdt-0.6b-v3-int8, through sherpa-onnx) for speech and pyannote-rs for speakers; summaries off, network blocked, one warm-up file first; each meeting timed from start to exit, model loading included | [`run-minutes-0.44.1-2026-12-17.json`](benchmarks/run-minutes-0.44.1-2026-12-17.json) |
| [Minutes](https://github.com/silverstein/minutes) 0.44.1 | 2026-12-17 | MacBook Pro, Apple M5 Pro, 64 GB | `google/fleurs` @`d5f215a493cf` | 4.08 | 2.83 | 16.37 |  |  | `minutes process`, its route for a single recording, with its default settings, which ran Parakeet v3 (parakeet-tdt-0.6b-v3-int8, through sherpa-onnx); no language named, network blocked; Thai not run: Parakeet v3 is made for 25 European languages, and Thai isn't one | [`run-minutes-0.44.1-2026-12-17.json`](benchmarks/run-minutes-0.44.1-2026-12-17.json) |
<!-- bench-history:end -->

[Minutes](https://github.com/silverstein/minutes) is a free, open-source (MIT) conversation memory app. It records and transcribes meetings, calls, voice memos and dictation on the device, keeps each as a Markdown file, and lets Claude Code, Codex, Cursor and other MCP clients query them. It comes as a desktop app and a command line, and has had 130 releases since March 2026. These figures measure one part of it, its transcription with its default settings, on these clips and these four meetings, on this Mac. Its transcript gives a speaker and a time for each line rather than each word, so it has no figure for words with the right speaker, and its speech model, Parakeet v3, is made for 25 European languages, so Thai wasn't run.

<!-- bench-conditions:start -->
## Test conditions

What each run ran under, recorded while it ran by `scripts/bench_conditions.py`: the Mac and its settings, whether it started cool and idle, and its temperatures, fans and power. A run that isn't clean has no real-time factor in the tables above.

**audiointake 0.1.6**, 2026-12-18, MacBook Pro, Apple M5 Pro, 64 GB ([`run-0.1.6-2026-12-18.json`](benchmarks/run-0.1.6-2026-12-18.json)):

| Condition | |
|---|---|
| The Mac | MacBook Pro, Apple M5 Pro, 18 CPU cores (6 Super, 12 Performance), 20 GPU cores, 64 GB, macOS 27.3 (26C62) |
| Setup | on mains power, Energy Mode high power, lid open, nice 0, scheduling priority 31 |
| Started cool and idle | yes, after waiting 1447 s |
| Chip temperature | 59.5 °C on average, 68.5 at most |
| Fans | 1540 rpm on average, 2445 at most |
| System power | 27.7 W on average, 81.1 at most; 3.41 Wh per hour of audio |
| audiointake's peak memory | 3.91 GiB resident (RSS, which also counts the files it mapped) |
| Sensors | the Mac's own sensors, read through IOKit and the SMC, without root (System Health thermal-logd) |

**audiointake 0.1.7**, 2026-12-26, MacBook Pro, Apple M5 Pro, 64 GB ([`run-0.1.7-2026-12-26.json`](benchmarks/run-0.1.7-2026-12-26.json)):

| Condition | |
|---|---|
| The Mac | MacBook Pro, Apple M5 Pro, 18 CPU cores (6 Super, 12 Performance), 20 GPU cores, 64 GB, macOS 27.3 (26C62) |
| Setup | on mains power, Energy Mode high power, lid open, nice 0, scheduling priority 31 |
| Started cool and idle | yes, after waiting 182 s |
| Chip temperature | 60.7 °C on average, 70.8 at most |
| Fans | 1528 rpm on average, 2319 at most |
| System power | 30.6 W on average, 83.1 at most; 3.79 Wh per hour of audio |
| audiointake's peak memory | 6.31 GiB (memory footprint, as Activity Monitor counts it) |
| Sensors | the Mac's own sensors, read through IOKit and the SMC, without root |

**audiointake 0.1.8**, 2026-12-28, MacBook Pro, Apple M5 Pro, 64 GB ([`run-0.1.8-2026-12-28.json`](benchmarks/run-0.1.8-2026-12-28.json)):

| Condition | |
|---|---|
| The Mac | MacBook Pro, Apple M5 Pro, 18 CPU cores (6 Super, 12 Performance), 20 GPU cores, 64 GB, macOS 27.3 (26C62) |
| Setup | on mains power, Energy Mode high power, lid open, nice 0, scheduling priority 31 |
| Started cool and idle | yes, after waiting 1817 s |
| Chip temperature | 56 °C on average, 70.7 at most |
| Fans | 969 rpm on average, 1491 at most |
| System power | 27.6 W on average, 93.3 at most; 3.35 Wh per hour of audio |
| audiointake's peak memory | 6.31 GiB (memory footprint, as Activity Monitor counts it) |
| Sensors | the Mac's own sensors, read through IOKit and the SMC, without root |
<!-- bench-conditions:end -->

## What is measured

- **FLEURS.** 50 fixed test clips each of German, Spanish (Latin American), Hungarian and Thai from google/fleurs: one read sentence per clip. The Spanish clips are translations of the same sentences as German's. Each clip goes through the whole transcription step as `audiointake transcribe` runs it, language screen and Thai screen included, with the release's own Python (`python -m audiointake.steps.ensemble transcribe`), and with no language named. So a Hungarian clip takes the route a recording takes when nobody passes `--lang hu`.
- **FLEURS Norwegian.** All 357 Bokmål test clips, each through `audiointake transcribe --lang nb`, because Norwegian is read only when it's asked for, in a step after the one the other clips are measured with. Its words are scored like the other languages'. It has an entry of its own, so the other four languages stay comparable with earlier releases.
- **Norwegian conversation.** The README's figure comes from 516 clips of NB Samtale's test part: podcasts and live events, in Bokmål, by the Language Bank at the National Library of Norway. They're scored differently from FLEURS, so the two figures don't compare. Which clips, how they're scored and how to run them: [bench/README.md](../bench/README.md#norwegian-the-whole-command). They aren't part of a release's run.
- **AMI.** Four test meetings of the AMI Meeting Corpus (ES2004a, IS1009a, TS3003a, EN2002a; 92 minutes, one far-field microphone, four people each), one at a time, each with `audiointake transcribe MEETING --format sidecars,json --no-names`.
- **Word error rate.** The edit distance between the transcript's words and the reference's, over the reference's word count, pooled over a test's clips or meetings (all errors over all words). Words are compared in lower case without punctuation; FLEURS keeps accents. Thai is scored by character in spoken form: its letters, marks and digits, with numbers written out as words, so a digit and the spoken number compare equal. On AMI the reference is the AMI manual transcripts in time order, and the transcript's words are its turns in order.
- **Words with the right speaker.** Each transcript word's speaker is compared with the reference speaker whose turn covers the middle of that word (BUTSpeechFIT's word-aligned reference). audiointake's speakers are matched one to one with the reference speakers by the most time they share. A word that no single reference speaker covers, in overlapping speech or a pause, isn't judged. The figure is the share of judged words with the right speaker, pooled over the four meetings, each word given its speaker by that release's own rule.
- **Real-time factor.** The seconds the four `transcribe` commands took, from start to exit with model loading included, over the four meetings' seconds of audio. Lower is faster: 0.026 is a minute of audio in about 1.6 seconds.
- **The datasets.** FLEURS is fetched at a fixed dataset commit, each language's test file checked against its SHA-256, and its entries name `google/fleurs` at that commit. The AMI meetings' audio, the reference speakers at a fixed BUTSpeechFIT commit and the AMI manual transcripts are each pinned by SHA-256 in `bench/ami.py`. The AMI entries name `ami` at the first 16 hex digits of the SHA-256 of those pins, one line each; `python bench/bench_release.py datasets` prints the lines. A changed pin changes the revision and starts a new line on the chart.
- **The Mac.** Each entry names the Mac it ran on. Runs on another Mac start their own line.

A release that changed nothing a run touches is listed with the reason instead of numbers.

## Measuring a release

From a checkout of this repo, with the development environment installed with the bench extras (`scripts/dev-install.sh --extras test,bench`) and uv on the path. First install the release in a folder of its own, with its dependencies as they stood when it was published (PUBLISHED is the time its tag was made, as `git for-each-ref --format='%(taggerdate:iso-strict)' refs/tags/vX.Y.Z` prints it), and set it up with the Hungarian and Thai packs in a data folder of its own. The Norwegian pack (`nb`) is optional: with it, the run measures Norwegian too, and needs the clips the second `prep` line fetches. Then fetch the clips and the meetings, and run it:

```
UV_TOOL_DIR=~/bench/X.Y.Z/tools UV_TOOL_BIN_DIR=~/bench/X.Y.Z/bin uv tool install --python 3.14 --exclude-newer PUBLISHED https://github.com/RazorII/audiointake/releases/download/vX.Y.Z/audiointake-X.Y.Z-py3-none-any.whl
AUDIOINTAKE_HOME=~/bench/X.Y.Z/home AUDIOINTAKE_CACHE=~/bench/X.Y.Z/cache ~/bench/X.Y.Z/bin/audiointake setup --pack hu --pack th --pack nb
python bench/fleurs.py prep ~/bench/fleurs de_de es_419 hu_hu th_th
python bench/fleurs.py prep ~/bench/fleurs nb_no --every-recording
python bench/ami.py fetch ~/bench/ami --annotations
python bench/bench_release.py run --version X.Y.Z --python ~/bench/X.Y.Z/tools/audiointake/bin/python --cli ~/bench/X.Y.Z/bin/audiointake --fleurs ~/bench/fleurs --ami ~/bench/ami --home ~/bench/X.Y.Z/home --cache ~/bench/X.Y.Z/cache --scratch ~/bench/X.Y.Z/work --mac-id ID --mac-description "MacBook Pro, Apple M5 Pro, 64 GB"
```

`--mac-id` is a short lowercase id for the Mac, the same for every run on it (`mac17-8` for a Mac17,8). `run` checks everything before any model starts: that the release's command and its Python both say X.Y.Z, that the core, Hungarian and Thai packs are installed, verified and current (and the Norwegian one, if it's there), that the AMI meetings and references match their pins, and that the FLEURS clips are all there and are the ones earlier runs read. `--preflight` stops there. Then it transcribes, scores, writes the run file and its entries in `history.json` (one for FLEURS, one for AMI and, with the Norwegian pack, one for FLEURS Norwegian) and redraws the chart and the table. It writes nothing when a step fails, a route reports a failure, or a meeting's record isn't done. Every program it starts gets the release's data folder and cache, works offline, and runs in the scratch folder, which must be new or empty and outside the checkout. A release not published yet is installed from the wheel `tools/build_wheel.py` builds for it. `no-run` adds a release without a run, with the reason. The release script refuses to tag a version that has no entry, or while the chart isn't drawn from `history.json` as it stands.

While it runs, `run` records the conditions it ran under with `scripts/bench_conditions.py`. Before FLEURS it waits until the Mac is cool and idle (`--gate`, 5400 seconds at most), then samples the Mac every 2 seconds until the last meeting is done. `--sensors` takes a command that prints the Mac's temperatures, fans and power (the format is at the top of `scripts/bench_conditions.py`), and `--sensors-label` says in words where they come from; without them, those rows say *not recorded*. A run that didn't start cool and idle, ran on battery, in Low Power Mode or at a low scheduling priority, or shared the Mac with other busy programs isn't clean: its seconds stay in its run file, but the tables get no real-time factor from it. The *Test conditions* section shows each run's conditions in a table. `--no-conditions` records none, for a trial run, and publishes no real-time factor either.

## Measuring another tool

Another tool can take the same test, so its numbers sit beside audiointake's on the same clips and meetings. `bench/bench_others.py` runs the tool's own commands with its default settings, then scores and times them with the same code as a release's run. So far it can run [Minutes](https://github.com/silverstein/minutes). Install the tool and set it up as its own guide says, then:

```
python bench/bench_others.py run --tool minutes --version X.Y.Z --cli CLI --models MODELS --sandbox PROFILE --path BIN --fleurs ~/bench/fleurs --ami ~/bench/ami --scratch ~/bench/minutes-X.Y.Z --mac-id ID --mac-description "MacBook Pro, Apple M5 Pro, 64 GB" --build "RELEASE FILE"
```

`--models` is the folder the tool's own setup put its models in, `--path` a folder of programs the tool needs, such as ffmpeg, `--sandbox` a sandbox-exec profile that denies the network, and `--build` names the file the tool was installed from. Every call of the tool runs inside that profile, with a home folder of its own in the scratch folder that holds its settings and its models, and only HOME, PATH, LANG, TMPDIR and USER in its environment. For Minutes, the settings turn summaries, the calendar, call detection and the knowledge base off, and change nothing about transcription. `run` checks that the tool's command names X.Y.Z and that the Mac and both datasets are ones a release's run used, so the chart can place the results. One untimed warm-up file goes first. Then each FLEURS clip goes through the tool's route for a single recording, with no language named, and each AMI meeting through its meeting route, timed from start to exit with model loading included. A FLEURS language the tool's speech model isn't made for isn't run, and the run file says why. A tool whose transcript doesn't give a speaker and a time for every word has no figure for words with the right speaker. `run` writes the run file, puts the results in `history.json` under `others`, and redraws the chart and the tables. `--preflight` runs the checks and stops. It records the conditions as a release's run does, with the same options, waiting for a cool, idle Mac after the warm-up.

## Why Whisper large-v3 reads Norwegian

The Norwegian pack (0.1.8) reads with Whisper large-v3. It was picked from four models on 23 and 24 December 2026, all on the same public recordings on the MacBook Pro. What each model had to reach was written down before its test. These are word error rates of the models on their own, clip by clip; the figures in the README are audiointake's with the pack.

| Model | FLEURS, sentences read aloud (357 clips) | NB Tale, free speech, one person (730 clips): left-out words count in runs of five or more / every one counts | NB Samtale, conversation in Bokmål (516 clips) | The same, only voices the Norwegian Parakeet never trained on (249 clips) |
|---|---|---|---|---|
| **Whisper large-v3**, chosen | 8.26 % | 11.15 % / 15.71 % | 24.04 % | 25.25 % |
| [NB-Whisper large](https://huggingface.co/NbAiLab/nb-whisper-large), National Library of Norway | 5.76 % | 8.82 % / 12.78 % | 26.70 % | 27.67 % |
| [Norwegian Parakeet](https://huggingface.co/ahdrage/norwegian-parakeet), a fine-tune of Parakeet Ultra | trained on this set | 13.11 % / 16.19 % | trained on part of it | 13.26 % |
| [Cohere Transcribe 2.0 Nordic](https://huggingface.co/mortenfc/cohere-transcribe-2-nordic), a fine-tune | 6.38 % | 11.88 % / 13.44 % | trained on these voices | trained on these voices |
| Parakeet Ultra, audiointake's core model | | | 70.47 % | |

NB Tale's text is word for word, with every small word, and models that tidy up speech leave some of those out. So its first figure, the one that decided, counts left-out words only where five or more are missing in a row. That was fixed before the test.

- **NB-Whisper** mishears less (5.1 % of the words in the conversations, against 8.9 %), but it leaves whole passages out: 9.8 % of the words were lost in runs of five or more, against 3.1 %. For a transcript of a conversation, a missing passage is worse than a misheard word, because nothing shows that it's missing.
- **The Norwegian Parakeet** is far better on conversation and was the closest call. It had to be clearly better on conversations put together from the voices it never trained on (by its author's published split), by at least 2 points at the cautious end of the 95 % interval. It came to 1.97 (25.33 % against 29.59 %, words given to the wrong speaker included). Those voices still come from the collection it was trained on, and on NB Tale, which its author doesn't list as training data, it was worse than Whisper. A test on Norwegian conversation from another source could change the choice.
- **Cohere Transcribe 2.0 Nordic** had to be better by the same 2 points on NB Tale, and by the count that decided it was slightly worse than Whisper there. With every word counted it was better by 2.3 points, but by only 1.6 at the cautious end, so it would have missed the mark that way too. All the voices in the conversation clips also occur in a set it was trained on, so its score there says nothing about new voices.
- **Whisper large-v3** is also the model the Hungarian and Thai packs already use, so the Norwegian pack adds no second one.

Model revisions: Whisper large-v3 `49e6aa286ad6` (`mlx-community/whisper-large-v3-mlx`), NB-Whisper `8c6249fdeeb4`, Norwegian Parakeet `82197031a9ce`, Cohere Transcribe 2.0 Nordic `3e371ed4`.

## What the Norwegian pack was tested on

All of it is public speech, and most of it is short clips cut out of longer recordings. A recording like the ones in this table should come out about as well as the figures say. For the kinds in the list below it, we don't know yet.

| Recordings | What they are | What was measured |
|---|---|---|
| FLEURS Norwegian | 357 clips, 75 minutes: sentences read aloud, one person at a time. 329 of the clips are women | 8.1 % word errors with the pack |
| NB Samtale, live events | 355 clips, 37 people: talks, debates and conversations in rooms and halls at the National Library of Norway, with some background noise | 23.0 % with the pack |
| NB Samtale, podcasts | 161 clips, 13 people: conversations in a studio | 25.7 % with the pack |
| NB Tale | 730 clips of one person talking freely: 365 people from 24 groups, some with Norwegian as a foreign language | only the models on their own, in the table above |
| Conversations put together from NB Samtale | 24 recordings, 104 minutes, two people in each, no one talking over anyone | 31.9 % on 13 of them and 29.6 % on the other 11, counting words given to the wrong person as errors too. Time and memory: [below](#long-recordings-on-16-gb) |
| Norwegian and English in one recording | 13 recordings, 78 minutes: NB Samtale mixed with AMI meetings, whose English is mostly by non-native speakers | with a prototype: 314 of 319 Norwegian turns of 2 seconds or more were found, and 9 of 300 English turns of 1 second or more came out in Norwegian |
| Norwegian and Swedish in one recording | 12 recordings, 59 minutes: NB Samtale mixed with speech from the Swedish parliament | with a prototype: 4.2 % of the Swedish words came out in Norwegian |
| One whole recording | a 7-minute public video from a book festival, four people | read by a Norwegian speaker: every turn had the right speaker, and no passage was missing |

**Dialects differ.** On NB Samtale with the pack, speakers from eastern Norway had 21.4 % word errors (35 people), from northern Norway 27.2 % (9 people) and from Trøndelag 30.2 % (4 people). Western and south-western Norway had one person each, too few for a figure. From person to person it went from 2.7 to 56.9 %.

**Not tested:**

- phone and video calls
- a phone lying on the table in a meeting. The room recordings above come from staged events
- people talking over each other: clips with overlapping speech were left out, so on lively conversation expect more errors than the figures show
- loud places, such as a street or a café, and speech over music
- long real conversations from start to finish. The hour and the four hours used for time and memory were put together from clips
- Danish and Norwegian in one recording
- Nynorsk as a written form. The pack always writes Bokmål. On 180 clips whose reference is in Nynorsk, Whisper on its own had 42.2 % word errors, and part of that is only the different spelling

## Long recordings on 16 GB

Measured on 25 and 26 December 2026 with 0.1.7's code on a MacBook Air (M1, 16 GB, macOS 27.3), on mains power, with the Hungarian and Thai packs installed, one recording at a time. In four of the six runs (the three of 1 hour and Hungarian at 4 hours) macOS's own background programs used about 15 % of the processor, so those times may be slightly high. The two Norwegian runs were made on the same Mac in the night of 26 to 27 December 2026 with a build of 0.1.8, with `--lang nb`. During the longer one other programs were busy in 14 % of the samples, so its time may be slightly high too. A Time Machine backup ran during 23 of the 310 minutes of the longer Norwegian run.

| Route | Length | Time | Memory, all of audiointake's programs together | Memory, its largest program |
|---|---|---|---|---|
| core | 1 hour | 9 min | 5.7 GiB | 5.7 GiB |
| core | 4 hours | 39 min | 6.4 GiB | 6.3 GiB |
| Hungarian | 1 hour | 27 min | 6.2 GiB | 5.6 GiB |
| Hungarian | 4 hours | 110 min | 8.3 GiB | 6.3 GiB |
| Thai | 1 hour | | 6.3 GiB | 5.7 GiB |
| Thai | 4 hours | | 8.5 GiB | 6.4 GiB |
| Norwegian | 1 hour | 78 min | 5.9 GiB | 5.9 GiB |
| Norwegian | 4 hours | 310 min | 6.4 GiB | 6.3 GiB |

- **Memory** is the most a run can have held at one moment: the peaks of the programs that were running at the same time, added up. macOS reported no memory pressure in any of the eight runs and swapped nothing out. In an earlier 4-hour Hungarian run it reported pressure for about 6 seconds; that run finished too, with the same transcript. A second account was logged in on the Mac during that run and during the 4-hour core and Thai runs.
- **The recordings.** Core: four AMI meetings of the same group (EN2001a, b, d and e), one after the other, cut to length. Hungarian and Thai: the 50 FLEURS clips of that language with half a second of silence between them, repeated in a different order until the length is reached. Norwegian: conversations put together from public test speech, one after the other and repeated until the length is reached. They hold more voices than the 8 the speaker labels tell apart, so the Norwegian time is close to a real recording's, not the same.
- **Thai has no time here** because these clips are a best case for it: a conversation has many more turns, and each turn costs the Thai model a full 30-second window.
- **0.1.6** needed 9.4 GiB for the 4-hour core recording, 12.3 for the Hungarian and 11.9 for the Thai one, and macOS reported memory pressure in all three.

## The unsupported-language warning's cut-offs

audiointake warns (`unsupported_language`) when much of a recording sounds like a language it doesn't read. The Thai screen already runs Whisper large-v3's language ID on every voiced 30-second window, and the warning reads each window's most likely language from that same pass. It warns when at least 4 windows, and at least half of them, have a language audiointake doesn't read on top at a probability of 0.7 or more. When the screen found Thai, windows heard as a language Thai is often mistaken for (Vietnamese, Chinese, Korean, Japanese and others) don't count. The warning needs a language pack, whichever: the core models have no Whisper to hear the language with.

Norwegian has a pack since then, so it gets its own warning (`norwegian_heard`) at the same marks, with Bokmål and Nynorsk (Whisper's `no` and `nn`) counted together. A run that was asked to read Norwegian never gives it.

The cut-offs were set on 2026-12-18 with `bench/lid_screen.py`, which runs the screen's own code on a folder of recordings:

- **Read languages, for false alarms.** FLEURS in the 26 languages audiointake read then (50 clips each, pinned in `bench/fleurs.py`), the eight AMI test meetings, and 77 of the maintainer's own recordings (39 hours). No FLEURS language except Maltese was heard as an unread language in more than 5 % of its windows. Maltese was heard as Arabic in 42 % of its windows, 28 % at a probability of 0.7 or more. In the AMI meetings, far-field English was sometimes heard as Welsh, at most 8 % of a meeting's windows at 0.7 or more.
- **Unread languages, for hits.** FLEURS Arabic (Egypt), Hindi, Icelandic, Japanese, Korean, Norwegian Bokmål (which had no pack yet), Turkish and Vietnamese, 50 clips each. At 0.7 or more, every window was heard as an unread language in Arabic, Japanese, Korean, Norwegian, Turkish and Vietnamese, 80 % in Icelandic and 70 % in Hindi.

So half sits between the worst read language (28 %) and the weakest unread one (70 %). FLEURS clips are one sentence, one window each, so they measure single windows; whether a long recording in an unread language reaches the same share hasn't been measured yet.
