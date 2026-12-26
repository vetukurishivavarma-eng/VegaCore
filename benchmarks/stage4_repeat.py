"""Reverse-order replication: lazy Q8 first, stock Q8 second, same corpus.
Use the first run to cross-check exact target/logit hashes; measure independently.
"""
import argparse, hashlib, json, statistics, subprocess, tempfile
from pathlib import Path
from stage3 import (FLAGS, REPEATS, MAX_PREDICTIONS, CHECKPOINT_SHA, TOKENIZER_SHA,
                    DATA_SHA, SOURCE_SHA, convert, select, sha)
from stage4 import lazy_source, proc_probe, GATES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","tokenizer","validation","upstream_dir","primary"):
        p.add_argument(name,type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    src=a.upstream_dir/"runq.c"
    for path,expected in ((a.checkpoint,CHECKPOINT_SHA),(a.tokenizer,TOKENIZER_SHA),
                         (a.validation,DATA_SHA),(src,SOURCE_SHA["runq.c"])):
        if sha(path)!=expected: p.error(f"hash mismatch: {path.name}")
    prior=json.loads(a.primary.read_text())
    ids,stories,_=select(a.validation.read_text())
    data=("\n".join(stories)+"\n").encode()
    if ids!=prior["selected_indices"] or hashlib.sha256(data).hexdigest()!=prior["selected_text_sha256"]:
        p.error("benchmark input mismatch")
    modes={}
    with tempfile.TemporaryDirectory() as td:
        t=Path(td); model=t/"q8.bin"; convert(a.checkpoint,model)
        lazy=t/"lazy.c"; lazy.write_text(lazy_source(src.read_text()))
        probe=t/"probe.c"; probe.write_text(proc_probe(Path(__file__).with_name("stage3_probe.c").read_text()))
        for name,engine in (("vegacore_lazy_q8",lazy),("native_q8",src)):
            exe=t/name; logits=t/f"{name}.logits"; targets=t/f"{name}.targets"
            subprocess.run(["cc",*FLAGS,f'-DENGINE="{engine.resolve()}"',str(probe),"-lm","-o",str(exe)],check=True)
            r=json.loads(subprocess.run([str(exe),str(model),str(a.tokenizer),str(logits),str(targets),
                str(MAX_PREDICTIONS),str(REPEATS)],input=data,capture_output=True,check=True).stdout)
            r.update(logits_sha256=sha(logits),targets_sha256=sha(targets),checkpoint_sha256=sha(model),
                     tokens_per_second=r["predictions"]/statistics.median(r["forward_seconds"]))
            if r["predictions"]!=prior["modes"][name]["predictions"] or any(r[k]!=prior["modes"][name][k] for k in
                    ("targets_sha256","logits_sha256","checkpoint_sha256")):
                raise ValueError(f"independent replication mismatch: {name}")
            modes[name]=r
            print(name,json.dumps(r),flush=True)
    v,q=(modes[k] for k in ("vegacore_lazy_q8","native_q8"))
    scores=dict(bit_exact_vs_native_q8=v["logits_sha256"]==q["logits_sha256"],
        rss_reduction=1-v["peak_rss_kib"]/q["peak_rss_kib"],
        speed_ratio=v["tokens_per_second"]/q["tokens_per_second"])
    scores["pass"]=bool(scores["bit_exact_vs_native_q8"] and scores["rss_reduction"]>=GATES["min_rss_reduction_vs_native_q8"]
                        and scores["speed_ratio"]>=GATES["min_speed_ratio_vs_native_q8"])
    r=dict(order=["vegacore_lazy_q8","native_q8"],primary_sha256=sha(a.primary),selected_indices=ids,
           compiler=prior["compiler"],flags=FLAGS,cpu=prior["cpu"],repeats=REPEATS,modes=modes,scores=scores)
    a.output.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(scores),flush=True)
if __name__=="__main__": main()
