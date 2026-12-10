<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

# Basalt-Ampere

A fork of [jesdga95/basalt](https://github.com/jesdga95/basalt), tracking upstream (currently v0.7.2) with three changes:

- **Ampere (sm_86 / sm_80) peer cards**: configure with `-DPEER_AMPERE=ON` and an RTX 3080-class (sm_86) or A100/A30 (sm_80) GPU can serve as the expert tier in `--gpu-mode peer` beside a Blackwell main card — the same role `-DPEER_ADA=ON` plays for sm_89. An Ampere card is never the main card and never a split/tensor card, and it takes no prompt layers: an older peer reads experts, never a prompt's layers. This follows upstream pull request [#442](https://github.com/jesdga95/basalt/pull/442), validated by that thread's testers.
- **Ampere peer expert share**: an sm_86 or sm_80 peer has no FP8 tensor cores and reads experts through the integer row kernels, so it defaults to a quarter of its free-VRAM expert share — a VRAM-proportional slice stalls decode. An explicit `--gpu-share` is always honored. `src/model/multi_gpu.cpp`.
- **WSL2 pinned-memory fallback**: upstream v0.7.0 fails to load on WSL2 (`copy to device 0: out of memory` after `placed ram ~39 GiB`) — the host VMM pins only ~16-17 GiB, and a refused whole-range registration must not be retried in slices when Linux reports no OS-side pin budget. `src/core/ram_load.cpp` + `src/platform/system.cpp`.

A standard benchmark for every code change and card combination lives in `tools/stdbench/`.

Everything else is upstream behavior; with both peer options off the build is byte-identical in logic.

Build: upstream instructions plus `-DPEER_AMPERE=ON` (combinable with `-DPEER_ADA=ON`). Releases: [Releases](../../releases). Status: compiles warning-free in all four peer-option combinations; the GPU-selection and expert-share logic are unit-tested; CI builds the combined peer gencode.

Fork issues go here; upstream ones go to [jesdga95/basalt](https://github.com/jesdga95/basalt).

---

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basalt.jgulfo.com](https://basalt.jgulfo.com).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- CUDA 13.
- CMake 3.24+ and Ninja, GCC 13+ (Linux), Python 3.12+, and enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Prebuilt Linux and Windows archives for x64 and Arm64 are attached to each
[release](../../releases) — the x64 archives are built with `PEER_AMPERE` ([what they need](docs/platforms.md#release-archives)); otherwise build from source:

```sh
git clone https://github.com/ACSmith1337/Basalt-Ampere && cd Basalt-Ampere
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DPEER_AMPERE=ON
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # Windows: from an x64 VS 2022 prompt, an Arm64 machine from an Arm64 one
                                        # ([platforms](docs/platforms.md#building-on-windows))
                                        # Ninja runs one compile a CPU thread; another generator: [building](docs/building.md#the-generator)
                                        # -DBASALT_MODELS is required: all, or the ids of the models you want, such as -DBASALT_MODELS=qwen4exp ([building](docs/building.md#building-only-some-models))
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

`-DPEER_AMPERE=ON` is the fork's addition: it compiles the peer kernels for sm_86 and sm_80, so an RTX 3080-class or A100/A30 GPU can be the expert tier beside a Blackwell main card. Leave it off for a plain upstream build.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

With an Ampere peer, put the Blackwell (sm_120) card first in `gpu` and the sm_86 card after it. The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller RAM footprints and lower KLD at matched size; currently supported for DeepSeek-V4.1-Flash (single GPU and two-GPU `--gpu-mode split`), with `--gpu-mode peer` and further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and GLM-5.3-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) to the project.

## License

MIT, see [LICENSE](LICENSE).
