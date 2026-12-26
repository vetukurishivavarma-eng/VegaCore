# Stage 3 — native INT8 inference on a sampled validation corpus

**A software study on the cloud CPU, not a custom accelerator, video benchmark,
or new quantization invention.** Stage 2 used packed weights but decoded them
into FP32 for matrix multiplication. Stage 3 evaluates the established native
Q8_0-style implementation in upstream llama2.c, whose dot product multiplies
signed 8-bit codes and accumulates in INT32 before applying FP32 scales. It also
quantizes activations at runtime. The FP32 and INT8 engines are unmodified
upstream sources, compiled using the same compiler/options, without OpenMP.

The VegaCore-specific addition is a reproducible NumPy exporter from the pinned
legacy 42M checkpoint into llama2.c version 2 with group size 32, a common
benchmark harness and an evaluation script. Group size 32 divides both the
512-wide model and 1376-wide feed-forward inputs; a group size of 64 would drop
a tail in the upstream quantized matrix loop for this model. Embeddings are
tied to the output head, and normalization weights remain FP32.
The upstream INT8 runtime expands the input embedding table to FP32 in RAM
for lookup, so checkpoint size is explicitly separate from process RSS.

## Evaluation

The public TinyStories validation text file is pinned by revision and SHA-256.
Select 16 eligible stories using fixed seed 20261226, in source order, before
inference; each is truncated to the first 48 next-token predictions using the
same upstream tokenizer. Record only selection indices, text hash, aggregated
metrics and checkpoint hashes, not the dataset or raw logits. This validation
subset is broader than Stage 2, but independent exclusion from the exact
checkpoint training data has not been established. Do not generalize to
real-world text, instruction following, reasoning or video.

Compute teacher-forced next-token perplexity, top-1 agreement, mean KL,
and logit RMSE. Record model-file bytes, peak process RSS, load time, and
forward-only throughput (one warmup story; two measured passes; output
serialization excluded). Files are read in separate processes and the
validation target arrays must match exactly. No accelerator speed or energy
projection is made. Screening thresholds set before evaluation:
>=95% top-1 agreement, perplexity <=1.05x FP32, and >=70% smaller model file.
Whether speed actually improves is reported separately; no speed claim if not.

## Reproduction (no paid services)

```sh
python -m pip install -r benchmarks/requirements.txt
mkdir -p models /tmp/vega-stage3
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/58e1696980dcbdf80b2dfe876819104a174f5e78/stories42M.bin -o models/stories42M.bin
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin -o models/tokenizer.bin
curl -fL https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt -o models/TinyStories-valid.txt
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o /tmp/vega-stage3/run.c
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c -o /tmp/vega-stage3/runq.c
python -m unittest discover -s tests -v
python -m unittest discover -s benchmarks -v
python benchmarks/stage3.py models/stories42M.bin models/tokenizer.bin models/TinyStories-valid.txt /tmp/vega-stage3 --output benchmarks/stage3-local.json
```

Sources: [MIT TinyLlamas checkpoint](https://huggingface.co/karpathy/tinyllamas),
[MIT llama2.c reference and native INT8 source](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb),
[TinyStories validation dataset (CDLA-Sharing-1.0)](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
Use model, tokenizer and corpus subject to their respective upstream terms.
The repository redistributes none of those assets or upstream source.
All file hashes and compiler options are in the raw result.

## Measured results

| Engine | Checkpoint MB | Forward tokens/s | Perplexity | Reported peak RSS MiB |
|---|---:|---:|---:|---:|
| fp32 | 167.02 | 19.28 | 3.481200 | 258.7 |
| q8 | 46.93 | 71.85 | 3.481636 | 258.7 |

768 matched target predictions from 16 stories. Native Q8: **3.73x faster**, **71.9% smaller checkpoint**, **99.22% top-1 agreement**, and perplexity ratio 1.000125. Mean KL 0.000454; RMSE 0.088986. Quality/storage gate: PASS.

The reported peak RSS was identical for both child processes; it may include inherited launch high-water accounting on Linux. This is not evidence of total RAM reduction. The upstream runtime also expands input embeddings, so use an isolated process-only memory measurement in a future test.

**Decision:** adopt established native Q8 as the current software reference. This comparison demonstrates that integer compute can outperform the FP32 reference on this host, not that VegaCore invented a faster accelerator or that it outperforms a mature optimized production runtime.

**Next gate:** measure target host memory and USB transfer (with owner authorization), compare a production runtime such as llama.cpp or another optimized engine at matched quality, and validate representative video-transformer operators before proposing a hardware architecture. No hardware, video generation, paid service or purchase was involved.

[Raw benchmark evidence](stage3-results.json).
