# Stage 6 — Real small instruction model / optimized runtime baseline

**A real Qwen2.5-0.5B-Instruct model completed inference on a cloud CPU.**
This tests ordinary existing software, not physical VegaCore hardware or a
novel quantizer. Results establish a practical baseline to beat before
investing in the accelerator. The earlier Stage 4 finding is not generalized
to this runtime. Stage 5 70B feasibility remains analytical.

## Inputs and method

- [Official Qwen GGUF release](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67).
  Q8_0 and Q4_K_M are pre-existing upstream quantizations, verified SHA-256.
  The official model name is 0.5B; the runtime reports 630,167,424 parameters
  in its GGUF accounting. We preserve this discrepancy rather than treating
  it as a different checkpoint or an independently verified parameter count.
- [Official llama.cpp CPU runtime b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368),
  commit 7b923e60a; archive SHA-256 in JSON. No GPU layers, one CPU thread,
  context 512, max 24 generated tokens, greedy decoding, fixed prompts,
  CPU Intel Xeon Platinum 8573C on Linux cloud. Not a Windows laptop test.
- Six predeclared simple checks (arithmetic, capital, sort, ID extraction,
  conversion and HTTP status), alternating format order. Pass means output
  starts with the expected answer; this is not a broad accuracy evaluation.
  Peak RSS sampled from the actual child's Linux VmHWM, separately checked
  against wait4. Model file size is exact; RSS is measured and includes
  mapped resident pages, runtime and workspace. No system RAM claim.
- Independent fixed-workload upstream llama-bench: 64 synthetic prompt tokens
  and 32 synthetic decode tokens, two repetitions for each format.

## Measured results

| | Q8_0 | Q4_K_M |
|---|---:|---:|
| Model file bytes | 675,710,816 | 491,400,032 |
| Median actual peak process RSS (six tasks) | 718.24 MiB | 570.80 MiB |
| Smoke check passes | 6/6 | 6/6 |
| Fixed workload prefill tokens/s (mean) | 60.77 | 61.70 |
| Fixed workload decode tokens/s (mean) | 9.95 | 11.25 |

Q4 uses 27.28% less model storage and ~20.53% less peak RSS; fixed-workload
decode is ~13.02% faster on this host. All six answers matched across both
formats. These few easy questions do not establish equivalent model
quality on complex tasks or in other models. Quantization was upstream
work; VegaCore cannot claim this speed or memory improvement as its own.

## Memory loading experiment (identical Q8 model and prompt)

Asked the model to explain a database index. Both modes on both repeats
generated exactly the same text:

> A database index is a data structure in a database that helps to speed up query execution by providing a fast lookup of data

| Mode | Peak RSS MiB, repeats | Reported load time ms, repeats |
|---|---|---|
| mmap | 717.91, 717.81 | 402.20, 510.29 |
| ordinary load | 717.92, 718.13 | 1030.35, 1113.61 |

Mapped loading reduced observed startup load time but did **not** materially
reduce peak RSS in this workload. Both access the weights during inference.
The mature runtime already avoids much unnecessary duplication; do not
expect the 56% Stage 4 result to carry over. This is valuable negative
evidence. Warm filesystem cache and background CPU variability are uncontrolled.

## Accelerator implications (simulation, not measured USB)

At the assumed effective USB bandwidth of 0.8 GB/s, transferring the entire
Q8 file once costs 0.845 seconds, Q4 costs 0.614 seconds, ignoring overhead.
A deliberately pessimistic full-file stream for every output token would
limit rate to 1.18 and 1.63 tokens/sec respectively. Real per-token bytes
depend on architecture and tensor caches; these figures illustrate the
transfer cost, not exact USB latency. Keep weights resident on the device,
and transfer small activations or inputs only. Both files fit easily in
hypothetical 8 GiB device memory subject to other buffers. Actual FPGA
performance and total power remain unmeasured.

**Funding takeaway:** Low-memory inference of this small instruction model
already exists and works, so simply running it is not a competitive
advantage. The next defensible milestone is an independently measurable
matrix-vector accelerator kernel and actual memory traffic/power comparison
against these existing baselines. No claim of hardware or 70B support.

## Reproduce

Download the exact official GGUF files at the revision above as q8.gguf
and q4.gguf. Obtain the official pinned x64 CPU release from GitHub.

```sh
python benchmarks/stage6.py /path/to/llama-completion /path/to/gguf-directory
/path/to/llama-bench -m /path/to/q8.gguf -m /path/to/q4.gguf -t 1 -ngl 0 -p 64 -n 32 -r 2 -lm mmap -o json
python -m unittest discover -s benchmarks -p 'test_stage6.py' -v
```

The saved JSON contains the 12 smoke results, four identical-output
loading runs and four fixed-workload benchmark records, along with
checksum and assumptions. The separate llama-bench command generates
its benchmark records; the Python script generates the smoke and loading
records. No binaries or model weights are redistributed. Four new tests
passed, 40 total repository unit tests passed. No paid resources used.
