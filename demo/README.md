# VegaCore funding demonstration — research checkpoint

**Do not present this as a production-ready accelerator or as a novel
quantization algorithm.** It is a tested software proof of a narrower,
measurable memory optimization. See [Stage 4 report](../benchmarks/STAGE4.md).

## 3-minute demonstration

1. **30 seconds — problem.** Ordinary laptops have limited RAM and cannot
   comfortably run large generative models. VegaCore studies reducing
   avoidable data expansion and movement before developing hardware.
2. **60 seconds — live proof.** Run the live demonstration from Stage 4's
   reproduction instructions. Show the two genuine greedy executions, the
   exact same output, and their measured peak process RAM. No video playback
   is simulated and no fabricated numbers are displayed.
3. **45 seconds — independently reproducible evidence.** Show raw hashes,
   fixed corpus, identical 768-prediction logit arrays, 55.9% lower peak RSS
   vs stock native Q8, and the reverse-order repeat. State that speeds vary
   and that existing mature runtimes may already use a similar optimization.
4. **45 seconds — what support buys.** Independent comparison with optimized
   Q8 and larger workloads, measured performance on representative laptops
   and video-transformer kernels, then a single-kernel hardware feasibility
   proof with a lab. This is evidence-based, milestone funding, not a demand
   for full chip fabrication.

## Printable briefing
The four-page briefing is generated directly from the recorded benchmark JSON.
To reproduce it (optional dependency):
```sh
python -m pip install reportlab
python demo/build_brief.py --output /tmp/VegaCore-Stage4-Demo-Brief.pdf
```

The live CLI is independently runnable without this briefing. Review
prior art and potentially protectable intellectual property before disclosing
any future novel architecture. Confirm applicable employer/IP restrictions
and eligibility before filing any funding application.
