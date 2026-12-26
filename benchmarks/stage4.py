"""VegaCore Stage 4: measure process RSS and remove an unnecessary eager copy
of the quantized embedding table. Research adaptation of pinned MIT llama2.c;
not a new quantization method or evidence of a hardware accelerator.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
from stage3 import (DATA_SHA, SOURCE_SHA, FLAGS, GROUP, REPEATS, MAX_PREDICTIONS,
                    SEED, CHECKPOINT_SHA, TOKENIZER_SHA, convert, select, evaluate, sha, np)

# On-demand dequantization of exactly the same row into the existing activation
# buffer. free(NULL) is defined, so the upstream lifecycle remains unchanged.
OLD_LOAD = """    w->token_embedding_table = malloc(p->vocab_size * p->dim * sizeof(float));
    dequantize(w->q_tokens, w->token_embedding_table, p->vocab_size * p->dim);"""
NEW_LOAD = """    w->token_embedding_table = NULL; // VegaCore: no redundant FP32 copy"""
OLD_FORWARD = """    memcpy(x, w->token_embedding_table + token*dim, dim * sizeof(float));"""
NEW_FORWARD = """    // VegaCore: dequantize one aligned row from the existing Q8 embedding.
    if (dim % GS != 0) { fprintf(stderr, "unaligned embedding row\\n"); exit(11); }
    size_t offset = (size_t)token * dim;
    QuantizedTensor embedding_row = {w->q_tokens->q + offset, w->q_tokens->s + offset / GS};
    dequantize(&embedding_row, x, dim);"""
GATES = {"min_rss_reduction_vs_native_q8": 0.25, "min_speed_ratio_vs_native_q8": 0.90,
         "require_bit_exact_logits_vs_native_q8": True}

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("expected exactly one source match")
    return source.replace(old, new)

def lazy_source(source):
    return replace_once(replace_once(source, OLD_LOAD, NEW_LOAD), OLD_FORWARD, NEW_FORWARD)

def proc_probe(source):
    # Linux /proc/self/status VmHWM measures the resident pages of the current
    # executable's mm; unlike inherited getrusage(RUSAGE_SELF) high-water
    # accounting, this identifies the address space after exec. Fail closed.
    helper = """
static long process_hwm_kib(void) {
    char line[256];
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    long kib = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmHWM: %ld kB", &kib) == 1) break;
    }
    fclose(f);
    return kib > 0 ? kib : -1;
}
"""
    source = replace_once(source, "#define MAX_STORIES 128", helper + "#define MAX_STORIES 128")
    source = replace_once(source, "    printf(\"{", "    long hwm = process_hwm_kib(); if(hwm < 1) return 12;\n    printf(\"{")
    return replace_once(source, "load,usage.ru_maxrss);", "load,hwm);")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "validation", "upstream_dir"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    for path, expected in [(a.checkpoint, CHECKPOINT_SHA), (a.tokenizer, TOKENIZER_SHA),
                           (a.validation, DATA_SHA), *[(a.upstream_dir/n, v) for n, v in SOURCE_SHA.items()]]:
        if sha(path) != expected:
            ap.error(f"SHA256 mismatch: {path.name}")
    ids, stories, population = select(a.validation.read_text())
    data = ("\n".join(stories) + "\n").encode()
    modes = {}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        modelq = p / "q8.bin"
        convert(a.checkpoint, modelq)
        lazy = p / "runq_lazy.c"
        lazy.write_text(lazy_source((a.upstream_dir/"runq.c").read_text()))
        probe = p / "probe.c"
        probe.write_text(proc_probe(Path(__file__).with_name("stage3_probe.c").read_text()))
        for name, src, model in (
            ("fp32", a.upstream_dir/"run.c", a.checkpoint),
            ("native_q8", a.upstream_dir/"runq.c", modelq),
            ("vegacore_lazy_q8", lazy, modelq),
        ):
            exe = p / name
            subprocess.run(["cc", *FLAGS, f'-DENGINE="{src.resolve()}"', str(probe), "-lm", "-o", str(exe)], check=True)
            logits, targets = p/f"{name}.logits", p/f"{name}.targets"
            # Separate executables and same deterministic teacher-forced input.
            run = subprocess.run([str(exe), str(model), str(a.tokenizer), str(logits),
                                  str(targets), str(MAX_PREDICTIONS), str(REPEATS)],
                                  input=data, capture_output=True, check=True)
            r = json.loads(run.stdout)
            r.update(checkpoint_bytes=model.stat().st_size, checkpoint_sha256=sha(model),
                     engine_sha256=sha(src), logits_sha256=sha(logits), targets_sha256=sha(targets))
            r["tokens_per_second"] = r["predictions"]/statistics.median(r["forward_seconds"])
            modes[name] = r
            print(name, json.dumps(r), flush=True)
        n = modes["fp32"]["predictions"]
        targets = np.fromfile(p/"fp32.targets", dtype="<i4")
        if n < 400 or len(targets) != n or any(r["predictions"] != n or
           r["targets_sha256"] != modes["fp32"]["targets_sha256"] for r in modes.values()):
            raise ValueError("target sequence mismatch")
        def logit(name): return np.memmap(p/f"{name}.logits", dtype="<f4", mode="r", shape=(n, 32000))
        f, q, v = (modes[k] for k in ("fp32", "native_q8", "vegacore_lazy_q8"))
        scores = evaluate(logit("fp32"), logit("vegacore_lazy_q8"), targets)
        scores.update(bit_exact_vs_native_q8=v["logits_sha256"] == q["logits_sha256"],
            rss_reduction_vs_native_q8=1-v["peak_rss_kib"]/q["peak_rss_kib"],
            rss_reduction_vs_fp32=1-v["peak_rss_kib"]/f["peak_rss_kib"],
            speed_ratio_vs_native_q8=v["tokens_per_second"]/q["tokens_per_second"],
            speed_ratio_vs_fp32=v["tokens_per_second"]/f["tokens_per_second"],
            file_reduction_vs_fp32=1-v["checkpoint_bytes"]/f["checkpoint_bytes"],
            ppl_ratio=scores["q8_ppl"]/scores["fp32_ppl"])
        scores["pass"] = bool(scores["bit_exact_vs_native_q8"] and
            scores["rss_reduction_vs_native_q8"] >= GATES["min_rss_reduction_vs_native_q8"] and
            scores["speed_ratio_vs_native_q8"] >= GATES["min_speed_ratio_vs_native_q8"])
        cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), "unknown")
        report = dict(model="TinyStories 42M", checkpoint_revision="58e1696980dcbdf80b2dfe876819104a174f5e78",
            upstream_revision="350e04fe35433e6d2941dce5a1f53308f87058eb", source_sha256=SOURCE_SHA,
            tokenizer_sha256=TOKENIZER_SHA, corpus_sha256=DATA_SHA, corpus_revision="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            seed=SEED, eligible_stories=population, selected_indices=ids, selected_text_sha256=hashlib.sha256(data).hexdigest(),
            group_size=GROUP, repeats=REPEATS, max_predictions_per_story=MAX_PREDICTIONS,
            compiler=subprocess.check_output(["cc","--version"],text=True).splitlines()[0], flags=FLAGS, cpu=cpu,
            rss_method="Linux /proc/self/status VmHWM; current executable address space; read inside each C child after inference",
            gates=GATES, modes=modes, scores=scores,
            limitations="Single cloud CPU, small English text model, fixed sampled public validation split, no video/USB/energy/hardware or mature runtime claim.")
        a.output.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(scores), flush=True)
if __name__ == "__main__":
    main()
