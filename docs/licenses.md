# Licenses and example provenance

[MIT](../LICENSE) covers NNDE code. Keep [the notices](../THIRD_PARTY.txt) with distributions. The offline viewer embeds the notices and the static deployment includes a separate copy. Terms for external models, libraries and voice use remain independent.

## Distributed browser files

| Component | Included files | Upstream |
| --- | --- | --- |
| Dagre 1.1.5 with Graphlib 2.2.4 | dagre.min.js | [MIT](https://github.com/dagrejs/dagre/blob/v1.1.5/LICENSE) and [MIT](https://github.com/dagrejs/graphlib/blob/v2.2.4/LICENSE) |
| fflate 0.8.2 | fflate.min.js | [MIT](https://github.com/101arrowz/fflate/blob/v0.8.2/LICENSE) |
| ONNX Runtime Web 1.26.0 | ort.mjs and gzip-compressed WebAssembly | [MIT](https://github.com/microsoft/onnxruntime/blob/v1.26.0/LICENSE) and [third-party notices](https://github.com/microsoft/onnxruntime/blob/v1.26.0/ThirdPartyNotices.txt) |

## Examples and recordings

The small ONNX graphs contain test data. [The gated network](../examples/build_demo.py) uses seeded random weights. The recorded gallery contains model structure, shape observations, numerical summaries and tensor samples. It ships no pretrained checkpoints or speech recordings as model inputs.

| Example | Source and scope |
| --- | --- |
| CAM++ | [ModelScope](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced) · Apache-2.0. The second comparison changes a pooling option as a control. |
| ECAPA-TDNN | [SpeechBrain](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) · Apache-2.0. [Speech examples](../examples/speech.py) use a synthetic signal. |
| Whisper Tiny | [OpenAI Whisper](https://github.com/openai/whisper#license) · MIT. Recorded example only. |
| ResNet-18 | [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) · BSD-3-Clause. [Random initialization](../examples/resnet.py). |
| Walkthrough | The tour shows [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) and uses synthetic narration from [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base). Both model cards indicate Apache-2.0. No voice reference file or model checkpoint is included. The software license grants no rights to impersonate a speaker. |

The [pinned regression inventory](fixture-sources.md) records the available license tags, including custom and missing entries. The optional test setup fetches configuration files separately. Tests retain observations such as module paths, parameter names, dimensions and expected dependencies. Repository names in examples and tests identify sources. Check the original terms for any separate download, use or redistribution.

## Installed separately

| Use | Dependencies and upstream terms |
| --- | --- |
| Python package | [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · BSD-3-Clause |
| Tracing and forward passes | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) · BSD-style and additional notices, [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) · Apache-2.0 |
| ONNX comparison | [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) · Apache-2.0, [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) · MIT and additional notices |
| Examples | [FunASR](https://github.com/modelscope/FunASR/blob/main/LICENSE) · MIT, [SpeechBrain](https://github.com/speechbrain/speechbrain/blob/develop/LICENSE) · Apache-2.0, [torchaudio](https://github.com/pytorch/audio/blob/main/LICENSE) · BSD-style, Whisper and torchvision as above |
| Browser tests | [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) · Apache-2.0, locally installed Node.js and Chrome |

This inventory distinguishes shipped files from separately installed tools. Review the exact installed versions and their transitive dependencies again before distributing an environment or a container.
