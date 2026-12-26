# Third-party software and data

audiointake's own code is MIT licensed ("Copyright (c) 2026 RazorII"). Nothing below is copied into this repository except the code listed under *Code ported from elsewhere*: the libraries are installed from PyPI when you install audiointake, the models are downloaded from their publishers at setup, and the speaker program is built from its source on your Mac. Licence ids are SPDX identifiers, read from each package's metadata and licence files (2026-11-17). Not legal advice.

## Runtime dependencies

| Package | Licence | What audiointake uses it for |
|---|---|---|
| `parakeet-mlx` | Apache-2.0 | runs the two Parakeet speech models on the Mac's GPU |
| `mlx-whisper` | MIT | runs Whisper large-v3 and the Thai model, and Whisper's language identification |
| `mlx` | MIT | Apple's machine-learning framework the models run on |
| `mlx-metal` | MIT | MLX's GPU library for macOS |
| `numpy` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | arrays for audio, timings and voice embeddings |
| `scipy` | BSD-3-Clause | signal filtering in mlx-whisper's word timing; its wheels bundle further libraries under their own licences, listed in the wheel |
| `numba` | BSD-2-Clause | compiles mlx-whisper's word-timing code |
| `tiktoken` | MIT | Whisper's tokenizer |
| `huggingface-hub` | Apache-2.0 | imported by parakeet-mlx and mlx-whisper, which use it to fetch a model by name; audiointake always hands them a model folder already on the Mac, with `HF_HUB_OFFLINE=1`, and setup downloads with its own fetcher |
| `sherpa-onnx` | Apache-2.0 | runs the CAM++ speaker-recognition model |
| `sherpa-onnx-core` | Apache-2.0 | sherpa-onnx's native library; bundles onnxruntime (MIT), whose telemetry audiointake switches off |
| `soundfile` | BSD-3-Clause | reads WAV files for speaker recognition; bundles libsndfile (LGPL-2.1-or-later), installed from PyPI, never redistributed by this project |
| `imageio-ffmpeg` | BSD-2-Clause; the ffmpeg 9.0 binary it carries is built with `--enable-gpl` (GPL-2.0-or-later) | the fallback ffmpeg, used only on a Mac with no ffmpeg of its own: run as a separate program, checked against its pinned fingerprint, installed by uv from PyPI on your Mac and never redistributed by this project |

## Installed with them

These come in with the packages above; uv picks their versions when it installs.

| Package | Licence | Pulled in by |
|---|---|---|
| `annotated-doc` | MIT | typer |
| `annotated-types` | MIT | pydantic |
| `anyio` | MIT | httpx2 |
| `certifi` | MPL-2.0 | requests |
| `cffi` | MIT-0 | soundfile |
| `charset-normalizer` | MIT | requests |
| `click` | BSD-3-Clause | huggingface-hub |
| `dacite` | MIT | parakeet-mlx |
| `filelock` | MIT | huggingface-hub, torch |
| `fsspec` | BSD-3-Clause | huggingface-hub, torch |
| `h11` | MIT | httpcore2 |
| `hf-xet` | Apache-2.0 | huggingface-hub (installed, never used: setup doesn't use Xet) |
| `httpcore2` | BSD-3-Clause | httpx2 |
| `httpx2` | BSD-3-Clause | huggingface-hub |
| `idna` | BSD-3-Clause | anyio, httpx2, requests |
| `jinja2` | BSD-3-Clause | torch |
| `llvmlite` | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | numba |
| `markdown-it-py` | MIT | rich |
| `markupsafe` | BSD-3-Clause | jinja2 |
| `mdurl` | MIT | markdown-it-py |
| `more-itertools` | MIT | mlx-whisper |
| `mpmath` | BSD-3-Clause | sympy |
| `networkx` | BSD-3-Clause | torch |
| `packaging` | Apache-2.0 OR BSD-2-Clause | huggingface-hub |
| `pycparser` | BSD-3-Clause | cffi |
| `pydantic` | MIT | typer |
| `pydantic-core` | MIT | pydantic |
| `pygments` | BSD-2-Clause | rich |
| `pyyaml` | MIT | huggingface-hub |
| `regex` | Apache-2.0 AND CNRI-Python | tiktoken |
| `requests` | Apache-2.0 | tiktoken |
| `rich` | MIT | typer |
| `setuptools` | MIT | torch |
| `shellingham` | ISC | typer |
| `sympy` | BSD-3-Clause | torch |
| `torch` | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | mlx-whisper (installed because mlx-whisper declares it; audiointake never imports it) |
| `tqdm` | MPL-2.0 AND MIT | huggingface-hub, mlx-whisper |
| `truststore` | MIT | httpcore2, httpx2 |
| `typer` | MIT | parakeet-mlx |
| `typing-extensions` | PSF-2.0 | anyio, huggingface-hub, pydantic, soundfile, torch |
| `typing-inspection` | MIT | pydantic |
| `urllib3` | MIT | requests |

## Models

Downloaded at setup from Hugging Face or GitHub, each file at a pinned revision and checked against its pinned SHA-256. None is redistributed by this project.

| Model | Pack | Licence | Credit and source |
|---|---|---|---|
| Parakeet Ultra, MLX conversion | core | CC-BY-4.0 | [moondream/parakeet-ultra](https://huggingface.co/moondream/parakeet-ultra), a post-trained version of NVIDIA's [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), in the MLX conversion [selcukkubur/parakeet-ultra-mlx](https://huggingface.co/selcukkubur/parakeet-ultra-mlx). Credit belongs to moondream for parakeet-ultra and to NVIDIA for parakeet-tdt-0.6b-v3 underneath it (the conversion's model card). |
| Parakeet TDT 0.6B v3, MLX conversion | core | CC-BY-4.0 | NVIDIA's [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), in the MLX conversion [mlx-community/parakeet-tdt-0.6b-v3](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3). |
| Nemotron 3 diarization, Core ML conversion | core | OpenMDW-1.1 | NVIDIA's [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), released under the OpenMDW License v1.1, converted to Core ML by Fluid Inference ([FluidInference/nemotron-3-diarization-coreml](https://huggingface.co/FluidInference/nemotron-3-diarization-coreml)); the converted weights carry the same licence (its model card). |
| CAM++ speaker recognition (`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`) | core | Apache-2.0 | From [3D-Speaker](https://github.com/modelscope/3D-Speaker) (Apache-2.0), model `iic/speech_campplus_sv_zh_en_16k-common_advanced` on ModelScope, whose card says Apache License 2.0; the ONNX file is sherpa-onnx's, from its [speaker-recongition-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) release, whose notes say each model has its own licence, that of its repository. Checked at all three sources on 2026-11-17. Since 0.1.1 audiointake downloads the same file (the same SHA-256) from the sherpa-onnx maintainer's Hugging Face repository [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) at a pinned revision, because the release's file was replaced under the same name on 2026-11-19. |
| Whisper large-v3, MLX conversion | `hu`, `th`, `nb` | MIT | OpenAI's Whisper large-v3, in the MLX conversion [mlx-community/whisper-large-v3-mlx](https://huggingface.co/mlx-community/whisper-large-v3-mlx). |
| Typhoon Whisper large-v3 | `th` | MIT | [typhoon-ai/typhoon-whisper-large-v3](https://huggingface.co/typhoon-ai/typhoon-whisper-large-v3), a Thai fine-tune of Whisper large-v3 by Typhoon, MIT "inherited from OpenAI Whisper" (its model card). The same card says that by using the model you agree to the [OpenTyphoon Terms and Conditions](https://opentyphoon.ai/tac) and acknowledge its [Privacy Notice](https://opentyphoon.ai/privacy). audiointake downloads it from Hugging Face only when you install the `th` pack, and converts it to MLX on your Mac with the key map below. |

Typhoon, the Thai pack's model, is MIT-licensed by its publisher. Its model page names GigaSpeech 2 among its training data, and that dataset's access terms allow only non-commercial research and education.

## Built at setup on your Mac

The speaker program, `fluidaudiocli`, is built by `audiointake setup` from [FluidAudio](https://github.com/FluidInference/FluidAudio) at tag v0.18.0, commit `e15287985625dbf544a343df679436789ffb03fb`, with the Swift toolchain of Apple's Command Line Tools or Xcode. It is built on your Mac and never redistributed by this project, and no prebuilt copy is ever shipped. Its licences are in FluidAudio's `LICENSE` and `ThirdPartyLicenses/` folder at that commit; `audiointake about` points to them.

| Part | Licence | Note |
|---|---|---|
| FluidAudio | Apache-2.0 | FluidAudio v0.18.0 has no top-level NOTICE file |
| NemoTextProcessing (FluidInference/text-processing-rs v0.3.1, prebuilt xcframework, linked by default) | Apache-2.0, with permissive (Apache-2.0 or MIT) dependencies: NVIDIA NeMo Text Processing's grammars (Apache-2.0) and rustfst (MIT OR Apache-2.0) among them | Pinned by FluidAudio's `Package.swift` checksum. FluidAudio's `ThirdPartyLicenses/NemoTextProcessing-LICENSE.md` names v0.3.0, while that commit's `Package.swift` downloads v0.3.1. |
| fastcluster | BSD-2-Clause | part of FluidAudio's diarization code |
| VBx | Apache-2.0 | part of FluidAudio's diarization code |
| LuxTTS English pronunciation data, in FluidAudio's default build | derived from espeak-ng (GPL-3.0-or-later) and FrequencyWords (CC-BY-SA-4.0) | Text-to-speech data that diarization never uses. It is built on your Mac and is not copied into audiointake's tool folder, which holds only `fluidaudiocli` and the resource bundles diarization needs. FluidAudio's text-to-speech data for other languages is likewise left out. |

## Code ported from elsewhere

`src/audiointake/setup/convert.py` converts the Thai model to MLX with the key map from [ml-explore/mlx-examples](https://github.com/ml-explore/mlx-examples) `whisper/convert.py`, commit `e52c128d113f10546f0fa391f87edcc58d3880cb`, under this licence:

```
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`src/audiointake/steps/whisper_guard.py` follows the `stft` and `log_mel_spectrogram` functions of [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) `mlx_whisper/audio.py`, as released on PyPI as 0.4.3 (the module pins their source by its SHA-256). It is changed to work through a recording in blocks with the same result. mlx-whisper is under the MIT licence above, with the same copyright line.

`src/audiointake/steps/parakeet_guard.py` holds a copy of the `stft` function from [senstella/parakeet-mlx](https://github.com/senstella/parakeet-mlx) `parakeet_mlx/audio.py`, as released on PyPI as 0.8.2 (the repository has no tags; the module pins the function's source by its SHA-256). It is changed in two places, marked in the code: the frames are counted as parakeet-mlx 0.5.3 counted them, which audiointake's transcripts were made with, and the padded audio gets zeros after it, so that last frame never reads past it (parakeet-mlx issue #66). parakeet-mlx is under this licence (its terms below; the file's appendix on applying it to your own work is left out), and has no NOTICE file:

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS
```

## Test and bench data

Fetched when a test, the bench or setup needs it, checked against its pinned SHA-256, and never committed to this repository.

| Data | Licence | Used for |
|---|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), audio and annotations | CC-BY-4.0 ([licence](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)) | setup's 30-second test recording (part of meeting ES2004a), the tests, and the speaker benchmarks |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | CC-BY-4.0 | the word-error-rate benchmarks and the language tests |
| [NB Samtale](https://www.nb.no/sprakbanken/en/resource-catalogue/oai-nb-no-sbr-85/), the test part's Bokmål clips ([Sprakbanken/nb_samtale](https://huggingface.co/datasets/Sprakbanken/nb_samtale)) | CC0-1.0 | the word error rate on Norwegian conversation; fetched by hand at the revision `bench/README.md` names, by no script here |
| [BUT AMI diarization setup](https://github.com/BUTSpeechFIT/AMI-diarization-setup) reference RTTMs | Apache-2.0 (the repository's LICENSE, re-read on 2026-11-17); the annotations they're made from are AMI's (CC-BY-4.0) | the speaker benchmarks' reference of who spoke when |

Credit: the AMI Meeting Corpus, collected by the AMI project consortium, FLEURS, by Google, and NB Samtale, by the Language Bank at the National Library of Norway.

## Never used

- No audio, transcript or voiceprint is committed to this repository. The tests and the bench fetch public AMI and FLEURS clips when they run, and keep anything made from them, voiceprints of AMI's speakers included, in a work folder outside the repository.
- No prebuilt speaker program is ever shipped, so FluidAudio's text-to-speech data, derived from GPL-3.0-or-later and CC-BY-SA-4.0 sources, is never distributed by this project.
- No model is downloaded through `huggingface_hub`'s own downloader or Xet, and no Hugging Face token is ever read or sent.
- No PyPI data wheels: the models are too large for them, and come from their publishers instead.
