# NNDE · Neural Network Dataflow Explorer

**See how data flows through a neural network.** Start with the full model. Follow one input through its layers, expand a block in place and inspect the tensors on either side of an operation.

NNDE is an interactive neural network visualizer for PyTorch and ONNX. Use the browser-based ONNX viewer to run inference, explore a PyTorch execution trace, or inspect a Hugging Face model graph before downloading weights. Tensor Diff compares intermediate outputs across runtimes.

**[Try the live demo](https://huggingface.co/spaces/sheenchi/nnde)** · [Watch in English](#video-demo) · [Follow along](docs/tour.md) · [中文说明](README.zh-CN.md) · [中文视频](README.zh-CN.md#中文演示) · [MIT](LICENSE)

## Video demo

https://github.com/user-attachments/assets/7aafedce-4adb-415f-a592-05374c002614

[English captions](docs/tour.en.srt) · [Download 1080p](https://raw.githubusercontent.com/SheenChi/nnde/main/docs/demo.mp4) · [Offline viewer](https://github.com/SheenChi/nnde/releases/latest)

## Try the offline viewer

Open `NNDE-Viewer-0.1.0.html` in a recent Chrome or Edge. English is the default. Choose **ZH** to switch to Chinese. Your browser remembers the selection. To build the viewer from source, run `python -m nnde viewer -o viewer.html` with Python 3.10 or newer in the repository root.

To reproduce the tour, open [blocks.onnx](nnde/web/blocks.onnx) and run it with `[[1,2,3,4,5,6,7,8]]`. You can also start from the home page.

- **Run ONNX example** executes a small gated network locally. Expand a block and select the multiplication. Switch input ports to see the two branches. Change the input and rerun to compare against the last successful result.
- **Explore PyTorch trace** opens a recording of [a regular Python project](examples/project.py). Inspect a residual addition to see how the values change even when the shape stays the same.
- Press `[` or `]` to step through recorded events. **From** and **To** follow tensor dependencies. Press Space to animate the dependencies and `0` to fit the graph. Playback does not represent execution time.

## Open a Hugging Face model

In the [public Space](https://huggingface.co/spaces/sheenchi/nnde), **Load graph** uses Hugging Face directly. If that connection fails, **Load via hf-mirror.com** sends the public repository ID and revision to a third-party mirror for this import only. Check the reported commit before comparing results. A mirror can lag behind the Hub. Both options read live metadata and may look up public source text on GitHub.

For deployments with CPU capacity, run `python -m deploy.build_space out --docker` and publish the contents of the new directory. The browser asks the Space for public metadata over a same-origin API. Only a root config with a supported shard index or Safetensors header is supported. The Space has no Python execution or upload endpoint. Omit `--docker` for static hosting.

Paste the repository URL into **Hugging Face**. Available metadata may only establish a parameter tree. For supported models, run `nnde serve` with the trusted model implementation installed and choose weight-free Forward. The recorded path and shapes are for synthetic inputs. Activation values require actual inference.

## Trace your project

Install from this source tree in the environment that already runs your script. The torch extra installs PyTorch if needed.

```sh
python -m pip install -e '.[torch]'
nnde run --source --json trace.json -o debug.html examples/project.py 16
```

In your own working directory, use either a file or a package entry point. Put NNDE options before the target. Arguments after it are passed to your application.

```sh
nnde run --root . -o debug.html scripts/predict.py --input sample.wav
nnde run -m --json run.json -o debug.html my_package.predict --input sample.wav
```

Open the HTML or drop the JSON into the viewer. The script runs normally with its own permissions and side effects. Use trusted code and small inputs. The viewer replays captured events. Compiled operations, native kernels and other processes can hide internal steps. If an uncaught exception escapes after capture starts, NNDE attempts to save a partial trace and exits with a failure status.

Snapshots are sampled. By default, the recording contains tensor statistics, small previews, filenames and line numbers. Use `--sample 0` to omit values. Source excerpts require `--source`. Inspect traces for private data before sharing them. For a reproducible failure try `nnde run --source -o fault.html examples/debug_failures.py shape`. This command deliberately exits with code 1.

## Inspect your own ONNX model

Drop a single ONNX file with embedded weights into the viewer. Supply JSON arrays, NPY files or an NPZ archive keyed by input name. Preprocessing outside the model remains the caller's responsibility. ONNX Runtime Web executes the main graph on the CPU. Values are available after a successful run. External weights, nested subgraphs and custom kernels have limitations. Capturing intermediate tensors can use substantially more memory than standard inference.

Rerun comparisons match tensors by name and compare up to two million non-parameter elements across matching shapes and types. Larger tensors may show only summaries. Failed attempts preserve the last valid result. Clearing the run removes its values. Static repository analysis and weight-free shape traces do not establish runtime activation values.

## Distribution

The browser viewer bundles its dependencies. Opening local files does not require network access. Loading a public repository explicitly makes network requests. No public package registry installation is required. See [MIT license](LICENSE) and [third-party notices](THIRD_PARTY.txt).

## Compare PyTorch against ONNX

Install the local source tree and run a controlled branch regression.

```sh
python -m pip install -e '.[diff]'
python examples/diff_example.py changed.onnx --change
python -m nnde diff examples.diff_example:make changed.onnx -o comparison.html
```

Open the HTML and click **First deviation**. For your own project, pass a trusted local factory returning a loaded module and a tuple of positional tensor inputs. The CLI accepts an NPZ with ONNX input names. The Python interface is `nnde.diff.compare(model.eval(), (x,), "model.onnx")`. Default tolerances are 1e-4 for both absolute and relative error. Use `--fail-on-diff` to return status 1 after saving a failing report.

Red indicates the earliest observed failure in PyTorch order, amber marks other mismatches, and gray marks unpaired ports. A green group may still contain unpaired tensors. Matching uses data dependencies, operator compatibility and export scopes. Shape-only guesses are excluded. Numerical comparisons use full tensors. Unpaired or fused internals can hide earlier divergence. The [Tensor Diff chapter](docs/tour.md) compares an original export with a controlled change to pooling.

## Development and publishing

See [release and hosting instructions](docs/publishing.md), [licenses and example provenance](docs/licenses.md) and [security guidance](SECURITY.md). Before running the full model regression suite, review [upstream sources](docs/fixture-sources.md) and run `python -m deploy.fixtures`. The viewer and normal Python workflows do not require the regression downloads.
