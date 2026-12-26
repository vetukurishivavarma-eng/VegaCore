# Stage 5 — Can an 8 GiB laptop + VegaCore run a dense 70B model?

**Outcome: analytical feasibility screening, not measured inference.** A compact
8 GiB accelerator with a 0.8 GB/s effective USB link does not make dense 70B
usable for interactive decoding under the modeled assumptions. More device
memory and memory bandwidth, rather than USB alone, are essential.
No 70B weights were downloaded, no tokens generated, no hardware purchased.
The Stage 4 measured result remains valid only on the 42M checkpoint.

## Reproducible architecture and format

Target: Llama 3.3 70B Instruct. The shape is from the [pinned model configuration
mirror](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/blob/b6284849f6901630c95ed3a4f3345a2b4f2bc759/config.json),
with 80 layers, hidden width 8192, 64 attention heads, 8 KV heads, head width
128, MLP width 28672 and vocabulary 128256. The input and output embeddings
are separate. Matrices and RMSNorm weights total 70,553,706,496 parameters.
No weights or proprietary model data are included. This is a shape-based
estimate, not a claim about a specific quantized release or its accuracy.

For each layer the dense matrix count is
2*h*h + 2*h*(kv_heads*head_dim) + 3*h*intermediate. Include both embedding
matrices and 2 RMSNorm vectors per layer plus the final norm. FP16 matrix
storage is two bytes per parameter; hypothetical Q8/Q4 uses one or half a
byte plus a four-byte scale per 32 weights (norms FP32). This mirrors the
group-scale assumption in earlier research, **not** the byte format of every
GGUF quant. Container metadata, allocation alignment, tokenizer and overheads
are not included in weight storage.

| Format | Modeled weights | Minimal full resident compute-device memory at 4096 context |
|---|---:|---:|
| FP16 | 141.11 GB | 143.52 GB / 133.66 GiB |
| Group-32 Q8 | 79.38 GB | 81.79 GB / 76.17 GiB |
| Group-32 Q4 | 44.10 GB | 46.52 GB / 43.32 GiB |

GB = decimal billion bytes; GiB = 2^30 bytes. KV cache uses BF16/FP16:
2 * 80 * 8 * 128 * context * 2 bytes = 1.342 GB at 4096 context.
Assume 1 GiB additional compute workspace. 8 GiB laptop RAM includes a
3 GiB OS/host reserve. These reserves are illustrative, not measurements.
The host uses remaining memory to cache frequently-read weights. The device
uses its space after fixed buffers; any nonresident weights are streamed
from SSD via host. Only the currently requested token embedding row is read;
the entire dense output projection and all transformer layers are read.
No speculative decoding, batching, MoE or model parallelism.

## Estimated decode performance (batch 1, context 4096)

| Format | 8 GiB laptop alone | +8 GiB VegaCore @0.8 GB/s | +48 GiB VegaCore | +80 GiB VegaCore |
|---|---:|---:|---:|---:|
| FP16 | 90.70 s/token | 166.04 s/token | 112.36 s/token | 69.41 s/token |
| Q8 | 50.16 s/token | 90.03 s/token | 36.34 s/token | 1.99 s/token |
| Q4 | 26.99 s/token | 46.59 s/token | 1.12 s/token | 1.12 s/token |

All values are optimistic **lower bounds on latency**, not timings.
Assumed SSD 1.5 GB/s, host memory 20 GB/s, accelerator memory 40 GB/s,
host 0.2 TOPS and accelerator 20 TOPS, perfect overlap between transfer
and compute. Each floor is bytes/bandwidth or operations/throughput;
max of the floors is used. Model includes attention work at the stated
context length, but excludes prefill, startup, operating-system contention,
protocol overhead, cache writes, allocator overhead, and kernel inefficiency.
These assumptions are deliberately not calibrated to Shiva's physical laptop.
Even with ideal scheduling actual decode can be slower. The laptop-only
case is hypothetical SSD streaming, not proof that the laptop can launch
the model. It would also require sufficient SSD space and a suitable runtime.

At Q4 with an 8 GiB device, roughly 37.27 GB per output token still crosses
the link and 31.90 GB must come from SSD. Improving the link to 3.2 GB/s
or 7 GB/s still leaves an SSD floor of 21.27 s/token. More compute TOPS alone
cannot fix this. A resident 48 GiB Q4 device at 40 GB/s local bandwidth is
limited to ~0.89 tokens/sec; an interactive 5 tokens/sec target requires
at least ~224 GB/s of effective local memory bandwidth at this context
(and adequate compute, with all other overheads excluded). Q4 fidelity is
unverified; prior Stage 2 Q4 failed its small-model quality gate.

## How Stage 4 scales (and does not scale)

Stage 4 removed a redundant FP32 copy of the input embedding, not the
stored model parameters. At this 70B shape, this avoids 4,202,692,608 bytes
(~4.20 GB / 3.91 GiB) **if** a reference runtime would otherwise allocate
the redundant copy. This is ~5.3% of the modeled Q8 weight payload,
not 56% of total RAM. Optimized runtimes may already avoid this copy.
In the hypothetical 8 GiB accelerator, Q8 latency floor changes from
95.28 to 90.03 s/token by allowing a larger weight cache. Q4 changes
from 51.84 to 46.59 s/token. These are sensitivity estimates, not measured
improvements. The stage 4 exact-output result cannot establish quality
for a different checkpoint or reduced precision.

## Funding demo: why this negative result matters

- Stage 4 demonstrated an exact-output memory optimization on real data.
- Stage 5 identifies a physical design constraint before buying hardware:
  capacity and bandwidth dominate dense 70B, and USB streaming alone loses.
- The 70B result does not invalidate a compact accelerator for smaller
  models, but does rule out presenting an 8 GiB USB device as an interactive
  70B solution under these assumptions. Target 1–3B, then 7–8B measurable
  inference; evaluate a current optimized baseline and actual link bandwidth.
- A lab FPGA can prove one representative INT8 matrix-vector kernel;
  it cannot demonstrate this entire 70B model. Funding should support
  measured kernel efficiency and a memory-system prototype, not a claim
  of completed silicon, high-speed 70B inference, or video generation.

## Reproduce

```sh
python benchmarks/stage5.py
python -m unittest discover -s benchmarks -p 'test_stage5.py' -v
```

171 scenarios sweep context (512/4096/8192), formats, device capacities
(0, 4, 8, 16, 32, 48, 80 GiB) and 3 link rates where an accelerator is used.
JSON includes every scenario, archival assumptions, and stock-vs-lazy
sensitivity. Ten new analytical unit tests pass; 36 total repository tests
pass. The stage is complete as an analytical feasibility study only.
