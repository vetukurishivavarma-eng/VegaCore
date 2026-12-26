# Research protocol and go/no-go gates

## Scope
A compact external inference device for selected workloads. Video generation is a
long-term target, not the initial minimum feasible experiment. No paid services,
hardware purchases or live customer claims are authorized. Keep this independent
from the quantum computing research project.

## Prior art
- [Hailo-10H M.2 module brief](https://hailo.ai/hailo-files/hailo-10h-m-2-et-product-brief-en/):
  an existing compact NPU with dedicated on-module memory and PCIe. The generic
  idea of an external/edge AI accelerator is therefore not novel.
- [Google Coral](https://developers.google.com/coral): existing edge AI hardware
  and software tooling.
- [Wan2.2 reference implementation](https://github.com/Wan-Video/Wan2.2):
  its 5B video model's documented launch example needs 24GB VRAM. This is a
  reference configuration, not proof of an inherent minimum.
- [USB4 specification overview](https://usb.org/usb4): Type-C describes a
  connector; actual transfer capabilities depend on host, device, cable and protocol.
- [FlashAttention](https://arxiv.org/abs/2205.14135) and low-precision inference
  are established techniques; neither is itself a new invention.

## Model and omissions
Weight bytes = parameters × weight bits / 8. Modeled activations are eight
configurable token-by-hidden arrays. Dense score workspace is heads × tokens² ×
activation bytes; the tiled proxy substitutes a bounded tile width. The streaming
case assumes equal-size layers and no retained weights between steps.
Compute operations are a simplified dense transformer proxy (linear projections
plus attention matrix operations); compute and memory throughput are upper-bound
capabilities modified by assumed utilization. USB rate is *effective GB/s*.
The latency floor assumes perfect overlap; the serial model adds those terms.
The energy estimate assumes constant device power at that floor, not wall power.

Excluded: real model tensor layout, quantization scales/metadata, text encoders,
VAE, storage IO, temporary buffers, compiler/operator support, intermediate spills,
USB overhead and contention, real power, thermal throttling, and output quality.
Do not use this as a hardware purchasing estimate or claim it runs a real model.

## Evidence required for stage 1
- Obtain a permitted reference workload and its exact model revision, license,
  resolution, frames, steps, precision, hardware, and deterministic input.
- Profile memory hotspots and actual data movement; run multiple timed repeats
  after warm-up; report median and tail latency, peak RAM/VRAM and failures.
- Compare baseline and candidate using equal output dimensions and quality
  checks. A small synthetic test can establish correctness but not video fidelity.
- Pre-register comparison metrics and include the costs/assumptions of each device.
  Record measured and modeled results separately; reject a hypothesis if it fails.
- Before public disclosure of a potentially novel architecture, review IP rights
  and patent implications. This public repository contains generic reference models,
  not a patent-ready invention.

## Prototype funding research (not confirmed eligibility)
- [DST NIDHI PRAYAS 2.0](https://nidhi.dst.gov.in/prayas2-0/) offers prototype
  support up to ₹20 lakh or advanced-centre support up to ₹40 lakh. Its March 2026
  [guidelines](https://cdnbbsr.s3waas.gov.in/s312b1e42dc0746f22cf361267de07073f/uploads/2026/05/20260520803129779.pdf)
  require a tangible product, IP ownership/permission, applicable citizenship and
  age criteria, employer NOC where employed, and full-time project commitment.
  Pure software work does not qualify. An actual call, eligibility, employment
  compatibility and funds remain unverified. Do not resign or incur expense.
- [MeitY Chips to Startup](https://c2s.gov.in/about_c2s.jsp) supports institutional
  semiconductor design/prototyping. A qualifying institution partnership is a
  possible later route, not guaranteed funding for an individual.
- Seek lab feedback and independently verified benchmark evidence before applying.
