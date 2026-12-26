# VegaCore — AI accelerator research

**Goal:** Investigate whether a compact external AI inference accelerator could reduce
the memory, cost and power required for useful generative workloads on ordinary laptops.

## Interactive dashboard — software demo

[Open the local workbench instructions](dashboard/README.md). Submit real TinyStories or Qwen prompts, compare peak memory and native decode rates, save runs in SQLite, and try a safe 70B analytical preflight. The dashboard never claims a physical chip or launches 70B without weights. [HTTP integration evidence](dashboard/demo-evidence.json) records synthetic test prompts and outputs.

## Status: Stage 6 real small-model baseline (software research, not a chip)

[Stage 6 small instruction model](benchmarks/STAGE6.md): official Qwen 0.5B Q8/Q4 on a mature native CPU runtime. Q4 had 20.5% lower peak RSS and 6/6 matching smoke answers; measured ~11.25 tokens/sec vs 9.95 Q8. Existing quantization, not a VegaCore-specific speedup. Same-model loading comparison shows no material peak RSS gain, and stronger hardware-kernel differentiation is needed.

[Stage 5 70B feasibility](benchmarks/STAGE5.md): 171 modeled scenarios using a dense 70.55B architecture. With an 8 GiB laptop and hypothetical 8 GiB USB accelerator, Q4 is not resident and has an optimistic 46.59 s/token floor at 0.8 GB/s. Stage 4 embedding optimization does not eliminate model weight storage. These are analytical estimates, not actual 70B inference.

[Stage 4 benchmark and live demo](benchmarks/STAGE4.md): remove the redundant FP32 embedding copy in the pinned native Q8 engine. Peak process RSS falls from 111.8 to 49.3 MiB (55.9% lower) with bit-for-bit identical logits on 768 predictions. Reverse-order replication confirms memory and exact output parity. Speed varies by run. No hardware or video capability is demonstrated.

[Funding demo guide](demo/README.md) explains how to present live evidence and the next research gates.

[Stage 3 benchmark](benchmarks/STAGE3.md): established native C Q8 runtime compared with FP32 on 768 sampled public validation predictions; 3.73x faster and 99.22% top-1 agreement on this CPU. This is a software baseline, not a new chip or video result.

[Stage 2 benchmark](benchmarks/STAGE2.md): real 42M model, six newly authored stories and five precision modes. INT8 retains high fidelity; all tested 4-bit modes miss the pre-set quality gate. No hardware or video demonstration.

[Stage 1 benchmark](benchmarks/README.md): real TinyStories 15M model tested across FP32, FP16, INT8 and packed INT4 storage, cross-checked against upstream C inference. No video or accelerator benchmark yet.

The Stage 0 simulator models parameter storage, a simplified attention workspace, compute and
data transfer. Stage 0 did not generate a video, load a model or measure physical
hardware. Its estimates are not evidence of superiority over a GPU, FPGA, or existing
NPU. All values in the example are explicitly hypothetical; the 5-billion parameter
scenario is an illustrative transformer workload, not an implementation or precise
profiling of a named model.

## Run locally (Python 3.10+; no dependencies)

```sh
python -m unittest discover -s tests -v
python simulator.py --config examples/assumptions.json --output results.json
```

The CLI prints a JSON comparison of 16-, 8- and 4-bit parameter storage, dense
versus tiled attention workspace, and resident versus streaming weights.

## Example findings — analytical, not measured

Under the hypothetical 8 GB device, 0.8 GB/s effective host link, and illustrative
5B parameter workload (30 denoising steps):

| Weight bits | Storage mode | Estimated peak modeled device bytes | Host transfer | Optimistic model time floor |
|---|---|---:|---:|---:|
| 16 | Resident | 10.113 GB | 10.01 GB | Does not fit |
| 16 | Stream | 0.447 GB | 300.01 GB | 375.01 s |
| 8 | Resident | 5.113 GB | 5.01 GB | 66.08 s |
| 4 | Resident | 2.613 GB | 2.51 GB | 66.08 s |

All rows use tiled attention, decimal GB, and fixed assumed compute throughput.
The 4-bit row does **not** establish visual quality or compute speedup: quantization
overhead, actual activations, metadata, scheduling and hardware utilization are unknown.
The modeled time is an optimistic floor for the included work, not a full generation
latency estimate; separate serial estimate is not a rigorous upper bound.

## Research milestones

1. Validate assumptions using real, license-compatible open model operator shapes and
   profiling evidence; verify laptop hardware and USB speed without modifying it.
2. Compare equal-quality reference inference with reduced precision and different
   data-movement strategies. Record RAM/VRAM, time, errors, and output quality.
3. Only after measurable improvement, explore a small RTL/FPGA kernel and independent
   review. No hardware purchase without explicit authorization and funding.
4. Pursue a VLSI lab collaboration and prototype grant only after prior-art and IP
   review; do not claim a prototype or guaranteed financing based on estimates.

See [research protocol](docs/RESEARCH.md) for methodology, prior art, and next gates.
