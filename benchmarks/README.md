# Stage 1 — real model numerical inference benchmark

**Result: measured CPU inference, not a hardware demonstration or video-generation
test.** Conducted on Dec 26, 2026 on the Dot cloud computer, not Shiva's 8 GB
Windows laptop. The first study uses a small 15M parameter TinyStories language
model to validate the pipeline and isolate storage/dequantization tradeoffs.

## Reproduce
Linux/WSL, Python 3.12, NumPy 2.3.5; no GPU, account or paid API required. Download only the
open model from the pinned source; do not commit checkpoint weights.

```sh
python -m pip install -r benchmarks/requirements.txt
mkdir -p models /tmp/vega-reference
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/58e1696980dcbdf80b2dfe876819104a174f5e78/stories15M.bin -o models/stories15M.bin
# Optional independent C reference, using the exact upstream revision and MIT license:
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o /tmp/vega-reference/run.c
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/LICENSE -o /tmp/vega-reference/LICENSE
cp benchmarks/reference_probe.c /tmp/vega-reference/probe.c
cc -O2 /tmp/vega-reference/probe.c -lm -o /tmp/vega-reference/probe
/tmp/vega-reference/probe models/stories15M.bin >/tmp/vega-reference/logits.bin
python -m unittest discover -s benchmarks -v
python benchmarks/real_model.py models/stories15M.bin --reference-logits /tmp/vega-reference/logits.bin --output benchmarks/stage1-local.json
```

Pinned model SHA-256:
`cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a`.
Upstream C source SHA-256:
`9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd`.
Sources: [model card and MIT license](https://huggingface.co/karpathy/tinyllamas),
[llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb)
and [upstream MIT license](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/LICENSE).
No third-party model or runtime is redistributed here.

## Measured results

Actual resident weight/scale arrays, decimal MB and one BLAS thread.
Each mode ran in its own process, one warm-up plus three repetitions of the
same 12 input tokens. Reported throughput is token count divided by median sequence duration.

| Storage format | Packed weights + scales (MB) | Tokens/s, run 1 / repeat | Top-1 agreement vs FP32 | Mean KL vs FP32, run 1 |
|---|---:|---:|---:|---:|
| FP32 | 60.77 | 33.42 / 27.72 | 12/12 | 0 |
| FP16 | 30.39 | 17.96 / 27.59 | 12/12 | 0.00000112 |
| INT8 | 15.40 | 67.70 / 71.87 | 12/12 | 0.00240 |
| INT4 | 7.81 | 3.83 / 4.02 | 7/12 | 0.84770 |

Raw records: [first run](stage1-results.json), [repeat run](stage1-repeat.json).
The independent upstream C run agreed with FP32 on 12/12 top-1 predictions
and had logit RMSE approx 7.34e-6. The model implementation is therefore
numerically checked on these inputs; this is not proof for arbitrary inputs.

## Interpretation
- INT8 reduced weight storage ~75% vs FP32 while matching all top-1 outputs on
  this short numerical probe. This is a promising baseline for deeper testing.
- INT4 reduced storage ~87%, but altered five of twelve top-1 outputs and was far
  slower in this implementation. **Reject naive INT4 as a quality/speed default.**
- INT8 happened to be faster here in two sequential runs. Timing is host- and
  implementation-specific; there is no measured hardware or general speed claim.
  INT4 uses actual packed nibbles but decodes them in software for every matrix
  multiplication. All four formats use FP32 arithmetic after decoding/expansion.
- Peak process RSS is recorded separately and includes loading/quantization
  temporaries, Python/NumPy, and KV cache. Packed weight size is not total RAM.
- Fixed token IDs and agreement with FP32 are only numerical fidelity tests;
  they do not measure factual accuracy, story quality, or video visual quality.

## Next experiment gate
Use a larger, permitted reference model and natural-language held-out evaluation,
test groupwise or mixed-precision quantization with measurable fidelity and timing,
and profile actual host bandwidth/memory on the target laptop if authorized.
Only then compare measured data against the simulator and choose a matrix-multiply
hardware kernel. A video model requires a separate matched-output validation.
No grant application, chip synthesis, or purchase has been made.
