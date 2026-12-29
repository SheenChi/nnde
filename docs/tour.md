# From input to output

[Watch the English demo](../README.md#video-demo) · [Captions](tour.en.srt) · [Narration](narration.en.md) · [中文跟练](tour.zh.md) · [README](../README.md)

Both language editions use synthetic narration. The walkthrough uses captured runs, with close-ups and shortened waits. Playback speed does not reflect inference time.

| Start | Try it | What to look for |
| --- | --- | --- |
| 00:07 | Open [blocks.onnx](../nnde/web/blocks.onnx), choose **Run inference** and enter `[[1,2,3,4,5,6,7,8]]` | The full graph includes three repeating blocks. |
| 00:28 | Press **Play flow** | Eight features become sixteen. The last of the four output probabilities is about 0.923. |
| 00:48 | Expand the first block, select Multiply and trace each input. Rerun with zeros. | Both branches produce 32 values. On rerun 15 products change. |
| 01:36 | Start the local server, choose Hugging Face and enable the weight-free forward pass. | Follow the audio features into the decoder and inspect layer 1 of 24 in the audio encoder. |
| 02:06 | Trace a PyTorch script, inspect the residual addition and open the failure example. | The next layer expects five features but receives four. |
| 02:30 | Open CAM++ Tensor Diff and jump to the first deviation. | Average pooling is the first observed mismatch. With the pooling change all 983 paired ports pass for this input. The 68 unpaired ports remain unchecked. |

The home page example uses a different input. To reproduce the exact numbers, open the file above and enter the same eight numbers.

## Reproduce the repository trace

The demo used `https://huggingface.co/Qwen/Qwen3-ASR-1.7B` with the model implementation already installed in the local Python environment. Start with `python -m nnde serve` for a registered model. The demo environment also used a trusted registration module available on its Python path.

```sh
python -m nnde serve --library transformers_backend.modeling_qwen3_asr
```

Only import trusted modules. A weight-free trace uses synthetic inputs and reports paths and shapes. It cannot show learned activation values. Static inferences and unverified branches are labeled separately.

## Trace the two example scripts

Run these commands from the project root with PyTorch installed. The second script deliberately fails and saves its partial trace.

```sh
python -m nnde run --source --json trace.json -o debug.html examples/project.py 16
python -m nnde run --root . --source -o shape.html examples/debug_failures.py shape
```
