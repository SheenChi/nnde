# Neural Network Dataflow Explorer

| Time | Narration | Source |
|---|---|---|
| 00:00 | We put eight numbers into a neural network, and we get four probabilities back. What happens in between? | A |
| 00:06 | Let's open a local Onyx file. Right away, you can see the whole model. | A |
| 00:10 | Read it from top to bottom. A linear projection feeds three repeating blocks, followed by the output layer. | A |
| 00:17 | Click Run inference. Enter the numbers one through eight, in a single row. | A |
| 00:22 | Now run the model in your browser. See those numbers on the connections? They're from this run. | A |
| 00:28 | Press play at the bottom. Watch the blue highlight move from the input through the network. | A |
| 00:33 | This first layer turns eight input features into sixteen. | A |
| 00:37 | After three blocks, the shape is still the same. But look at the values. They've changed. | A |
| 00:42 | Here are the four probabilities. The last one is about zero point nine two three. | A |
| 00:48 | So what happened inside those blocks? Click the plus sign to open the first one, right here in the graph. | A |
| 00:54 | Notice how the same input takes two paths. The left branch extracts features. The right branch assigns a weight to each one. | A |
| 01:01 | Click where the paths meet. Each branch sends thirty two numbers here. This operation multiplies them in pairs. | A |
| 01:08 | Select the first input and click Trace. The highlighted path leads back to the left branch. | A |
| 01:14 | Switch to the second input and trace it. Now the path leads to the weights on the right. | A |
| 01:19 | Open the values panel. Here you can inspect all thirty two weights, one by one. | A |
| 01:24 | What if we replace all eight inputs with zeros? Let's run it again. | A |
| 01:29 | Back at the same operation, compare the output to the last run. Fifteen of the thirty two products changed. | A |
| 01:35 | To explore a larger model, start the local server. Then open Hugging Face from the home page. | B |
| 01:41 | Paste the link to this speech recognition model. Then select the option to run a forward pass without weights. | B |
| 01:47 | We're using synthetic inputs. This shows the path and tensor shapes, but without the trained weights we don't get activation values. | B |
| 01:55 | On the full graph, you can see where audio features feed into the text decoder. | B |
| 01:59 | Expand the audio encoder. There are twenty four layers. Let's take a closer look at the first one. | B |
| 02:06 | You can also trace your own PyTorch project. Run your usual script with this command to capture the source lines. | C |
| 02:12 | Select the addition inside the residual block. On the right, you can see the exact line that adds the original input back in. | C |
| 02:19 | What if the script crashes? Open the part of the run we captured, and click the failed operation. | C |
| 02:24 | Here's the problem. One layer sends four features, but the next one expects five. | C |
| 02:29 | What if your results change after export? Open this comparison of the same input in PyTorch and Onyx. | D |
| 02:36 | We matched nine hundred and eighty three ports. Click here to jump to the first mismatch we could observe. | D |
| 02:42 | Step fifty two is an average pooling operation. Here, eighty out of a hundred and twenty eight values exceed the tolerance. | D |
| 02:49 | Switch to the copy with the pooling setting adjusted. For this input, every matched port now passes. | D |
| 02:56 | Now it's your turn. Run the built-in example and follow your own input through the model. | A |

- **A**　nnde/web/blocks.onnx
- **B**　Qwen/Qwen3-ASR-1.7B · Forward (Meta)
- **C**　examples/project.py + examples/debug_failures.py
- **D**　CAM++ · nnde/web/gallery.json.gz
