# Stage 2 — 42M model and groupwise quantization

**CPU research benchmark on the cloud computer. Not a physical accelerator, video
model, proof of novelty, or a production-quality evaluation.**

Stage 1 identified naïve row-wise INT4 as a weak baseline. Here we expand to
TinyStories 42M (roughly 2.75x the first checkpoint's parameter count), and
compare five formats using identical next-token prompts:
FP32, row-wise INT8, row-wise INT4, symmetric group-of-32 INT4, and group-of-32
INT4 with the tied embedding/output projection in row-wise INT8.
All quantized weights are actually packed in memory. Matrix multiplication
still uses FP32 arithmetic and software dequantization; no native integer
kernel is claimed.

## Method and criteria

Six short newly authored stories (88 predictions) are fixed in stage2.py.
Their actual English text is encoded with the upstream tokenizer. This is a
small exploratory out-of-calibration probe, not a statistically representative
or independently held-out corpus. There is no guarantee of no training overlap.
We measure teacher-forced ground-truth next-token perplexity, agreement with
FP32 top-1, logit RMSE, KL divergence, median throughput over two repetitions,
packed weight/scale storage including norms, allocated KV cache and process
peak RSS (including load and quantization temporaries). Every format uses the
same model, inputs and one BLAS thread, in separate processes. CPU throughput
is implementation-specific, not a projected chip speed.

The screening gate, set in code before running, is >=90% top-1 agreement,
perplexity <=1.05x FP32 and >=80% smaller weight storage than FP32.
A passing probe does not establish general quality. A slower candidate is
not a speed improvement even if it passes the quality-and-storage screen.

## Reproduce (no paid API or GPU)
```sh
python -m pip install -r benchmarks/requirements.txt
mkdir -p models /tmp/vega-stage2-ref
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/58e1696980dcbdf80b2dfe876819104a174f5e78/stories42M.bin -o models/stories42M.bin
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin -o models/tokenizer.bin
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o /tmp/vega-stage2-ref/run.c
cp benchmarks/stage2_reference.c /tmp/vega-stage2-ref/probe.c
cc -O2 /tmp/vega-stage2-ref/probe.c -lm -o /tmp/vega-stage2-ref/probe
PYTHONPATH=benchmarks python -c 'from stage2 import TEXTS; print("\n".join(TEXTS))' > /tmp/vega-stage2-ref/texts.txt
/tmp/vega-stage2-ref/probe models/stories42M.bin models/tokenizer.bin /tmp/vega-stage2-ref/logits.bin < /tmp/vega-stage2-ref/texts.txt > /tmp/vega-stage2-ref/tokens.txt
python -m unittest discover -s tests -v
python -m unittest discover -s benchmarks -v
python benchmarks/stage2.py models/stories42M.bin models/tokenizer.bin --output benchmarks/stage2-local.json --reference-logits /tmp/vega-stage2-ref/logits.bin --reference-tokens /tmp/vega-stage2-ref/tokens.txt --repeats 2
```

Sources: [TinyLlamas MIT model card](https://huggingface.co/karpathy/tinyllamas),
[pinned model revision](https://huggingface.co/karpathy/tinyllamas/tree/58e1696980dcbdf80b2dfe876819104a174f5e78),
[llama2.c reference](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb).
The input weights, tokenizer (observe applicable upstream tokenizer terms) and reference
engine are downloaded for local testing; none is redistributed in this repository.

Pinned SHA-256 checkpoints:
- stories42M.bin: `9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b`
- tokenizer.bin: `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`
- reference run.c: `9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd`

## Measured results

| Format | Weight storage MB | Saving vs FP32 | Tokens/s | Top-1 agreement | Perplexity | Peak RSS MiB | 4-bit gate |
|---|---:|---:|---:|---:|---:|---:|---|
| fp32 | 166.76 | 0.0% | 9.06 | 100.0% | 29.52 | 373.0 | N/A |
| int8 | 42.01 | 74.8% | 14.06 | 97.7% | 29.62 | 235.3 | N/A |
| int4-row | 21.17 | 87.3% | 1.36 | 83.0% | 37.77 | 219.1 | FAIL |
| int4-g32 | 26.09 | 84.4% | 2.28 | 84.1% | 34.37 | 285.2 | FAIL |
| mixed-g32 | 32.36 | 80.6% | 3.36 | 79.5% | 33.03 | 231.9 | FAIL |

C reference agreed on all token IDs and 100.0% of top-1 logits; RMSE 6.54e-06. Separate FP32 cross-check, not included in timing.

**Decision:** Keep INT8 as the reference low-memory configuration: ~75% less
weight storage, 86/88 top-1 agreement and ~0.33% higher perplexity. It was
faster than FP32 on this CPU and small probe. No tested 4-bit method
satisfies the quality-and-storage gate. Groupwise INT4 reduces model error
relative to row-wise INT4 but remains slow; the INT8 embedding mixed mode
reduces perplexity and KL further, yet worsens top-1 agreement. Do not
promote 4-bit or claim a chip speedup. The allocated KV cache (32 MiB)
and measured peak RSS are separate from packed weight storage. See
[raw results](stage2-results.json).


**Next gate:** compare a mature optimized runtime and representative held-out
corpus on the same model; test calibration-aware quantization only with
independent evaluation; add video-specific matched-quality measurements
before using the findings to justify an accelerator architecture or funding.
No physical hardware, USB test, video benchmark, or purchase occurred.
