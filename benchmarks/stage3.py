"""Native Q8_0 weight/activation inference vs FP32 on a fixed validation subset.
Uses externally downloaded, pinned upstream llama2.c engines; no model or corpus
redistribution. Quantized runtime actually performs int8 multiplication.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import tempfile
import time
from stage2 import sha, CHECKPOINT_SHA, TOKENIZER_SHA, nll, np

DATA_SHA="94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"
SOURCE_SHA={"run.c":"9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd",
            "runq.c":"ba9cc681afca79f994f815dfeffc4a61c5b3ca8c5d4d4dcb75c8d375856ba548"}
GROUP=32
SAMPLE_COUNT=16
MAX_PREDICTIONS=48
SEED=20261226
REPEATS=2
GATES={"min_top1":0.95,"max_ppl_ratio":1.05,"min_file_saving":0.70}
FLAGS=["-O3","-march=native","-D_GNU_SOURCE"]

def quantize(values, group=GROUP):
    x=np.asarray(values,dtype=np.float32).reshape(-1)
    if group<1 or x.size%group: raise ValueError("group does not divide tensor")
    x=x.reshape(-1,group)
    scales=np.max(np.abs(x),axis=1).astype(np.float32)/127
    # Zero groups use scale one and all-zero codes.
    scales=np.where(scales==0, np.float32(1), scales)
    q=np.clip(np.rint(x/scales[:,None]),-127,127).astype(np.int8)
    return q,scales.astype("<f4")

def convert(path,out,group=GROUP):
    header=Path(path).open("rb")
    config=struct.unpack("<7i",header.read(28))
    header.close()
    d,h,l,nh,nk,vs,ctx=config
    if config!=(512,1376,8,8,8,32000,1024):
        raise ValueError("expected pinned 42M checkpoint")
    # Upstream runq's dot-product loop requires every matrix input width divisible by GS.
    if group <= 0 or d%group or h%group: raise ValueError("group drops input columns")
    weights=np.memmap(path,mode="r",dtype="<f4",offset=28)
    off=0
    def take(n):
        nonlocal off
        a=weights[off:off+n]
        if a.size!=n: raise ValueError("truncated legacy weights")
        off+=n
        return a
    embedded=take(vs*d)
    att_norm=take(l*d)
    attention=[take(d*d) for _ in range(4*l)]
    ff_norm=take(l*d)
    feedforward=[take(h*d) for _ in range(3*l)]
    final_norm=take(d)
    take(ctx*(d//nh)) # legacy rotary tables
    if off!=weights.size: raise ValueError("unexpected legacy trailing bytes")
    matrices=[embedded,*attention,*feedforward]
    hdr=struct.pack("<Ii7iBi",0x616b3432,2,*config,1,group)
    with open(out,"wb") as f:
        f.write(hdr.ljust(256,b"\0"))
        for w in (att_norm,ff_norm,final_norm): f.write(w.tobytes())
        for w in matrices:
            q,s=quantize(w,group)
            f.write(q.tobytes())
            f.write(s.tobytes())
    expected=256+(2*l*d+d)*4+sum(w.size+4*w.size//group for w in matrices)
    if Path(out).stat().st_size!=expected: raise ValueError("quantized file size mismatch")
    return expected

def select(text):
    stories=[" ".join(s.split()) for s in text.split("<|endoftext|>")]
    eligible=[i for i,s in enumerate(stories) if 200<=len(s.encode("utf-8"))<12000]
    chosen=sorted(random.Random(SEED).sample(eligible,SAMPLE_COUNT))
    return chosen,[stories[i] for i in chosen],len(eligible)

def evaluate(ref,other,targets):
    top=0
    kl=0
    squared=0
    losses=[0.,0.]
    for i in range(0,len(targets),16):
        j=min(i+16,len(targets))
        a=np.array(ref[i:j],dtype=np.float64)
        b=np.array(other[i:j],dtype=np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError("nonfinite logits")
        top+=np.sum(a.argmax(1)==b.argmax(1))
        squared+=np.sum((a-b)**2)
        losses[0]+=nll(a,targets[i:j]).sum()
        losses[1]+=nll(b,targets[i:j]).sum()
        a-=a.max(axis=1,keepdims=True)
        b-=b.max(axis=1,keepdims=True)
        a-=np.log(np.exp(a).sum(axis=1,keepdims=True))
        b-=np.log(np.exp(b).sum(axis=1,keepdims=True))
        kl+=np.sum(np.exp(a)*(a-b))
    return dict(top1_agreement=float(top/len(targets)),mean_kl=float(kl/len(targets)),
                logits_rmse=float(np.sqrt(squared/ref.size)),
                fp32_ppl=float(np.exp(losses[0]/len(targets))),
                q8_ppl=float(np.exp(losses[1]/len(targets))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("validation",type=Path)
    p.add_argument("upstream_dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    for path,expected in [(a.checkpoint,CHECKPOINT_SHA),(a.tokenizer,TOKENIZER_SHA),(a.validation,DATA_SHA),
        *[(a.upstream_dir/name,expected) for name,expected in SOURCE_SHA.items()]]:
        if sha(path)!=expected: p.error(f"SHA mismatch: {path.name}")
    ids,stories,population=select(a.validation.read_text())
    data=("\n".join(stories)+"\n").encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        t=Path(td)
        q8=t/"model-q8.bin"
        start=time.perf_counter()
        convert(a.checkpoint,q8)
        convert_time=time.perf_counter()-start
        metadata=[]
        for mode,source,model in (("fp32","run.c",a.checkpoint),("q8","runq.c",q8)):
            exe=t/mode
            command=["cc",*FLAGS,f'-DENGINE="{(a.upstream_dir/source).resolve()}"',
                str(Path(__file__).with_name("stage3_probe.c")),"-lm","-o",str(exe)]
            subprocess.run(command,check=True)
            raw=t/f"{mode}.logits"
            target=t/f"{mode}.targets"
            proc=subprocess.run([str(exe),str(model),str(a.tokenizer),str(raw),str(target),
                str(MAX_PREDICTIONS),str(REPEATS)],input=data,capture_output=True,check=True)
            row=json.loads(proc.stdout)
            row.update(mode=mode,checkpoint_bytes=model.stat().st_size,checkpoint_sha256=sha(model))
            row["tokens_per_second"]=row["predictions"]/statistics.median(row["forward_seconds"])
            metadata.append(row)
            print(json.dumps(row),flush=True)
        a_targets=np.fromfile(t/"fp32.targets",dtype="<i4")
        b_targets=np.fromfile(t/"q8.targets",dtype="<i4")
        if not np.array_equal(a_targets,b_targets): raise ValueError("target sequence mismatch")
        if len(a_targets)<400 or len(a_targets)!=metadata[0]["predictions"] or len(a_targets)!=metadata[1]["predictions"]:
            raise ValueError("insufficient or inconsistent corpus coverage")
        ref=np.memmap(t/"fp32.logits",mode="r",dtype="<f4",shape=(len(a_targets),32000))
        other=np.memmap(t/"q8.logits",mode="r",dtype="<f4",shape=ref.shape)
        scores=evaluate(ref,other,a_targets)
        scores["ppl_ratio"]=scores["q8_ppl"]/scores["fp32_ppl"]
        scores["file_saving"]=1-metadata[1]["checkpoint_bytes"]/metadata[0]["checkpoint_bytes"]
        scores["speed_ratio"]=metadata[1]["tokens_per_second"]/metadata[0]["tokens_per_second"]
        scores["passes_quality_storage_gate"]=(scores["top1_agreement"]>=GATES["min_top1"]
          and scores["ppl_ratio"]<=GATES["max_ppl_ratio"] and scores["file_saving"]>=GATES["min_file_saving"])
        result=dict(model="TinyStories 42M",model_revision="58e1696980dcbdf80b2dfe876819104a174f5e78",
            corpus_revision="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            corpus_file="TinyStories-valid.txt",corpus_sha256=DATA_SHA,eligible_stories=population,
            seed=SEED,selected_indices=ids,selected_text_sha256=hashlib.sha256(data).hexdigest(),
            max_predictions_per_story=MAX_PREDICTIONS,group_size=GROUP,source_sha256=SOURCE_SHA,
            compiler=subprocess.check_output(["cc","--version"],text=True).splitlines()[0],compiler_flags=FLAGS,
            repeats=REPEATS,gates=GATES,conversion_seconds=convert_time,modes=metadata,scores=scores,
            limitations="Small sampled public validation split; model training exclusion is not independently proven. CPU forward only, not end-to-end generation, hardware, USB or video.")
        a.output.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(scores),flush=True)

if __name__=="__main__": main()
