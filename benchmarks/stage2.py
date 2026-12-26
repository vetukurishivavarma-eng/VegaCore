"""Stage 2: model storage, CPU speed and next-token quality on new short stories.
No weight calibration on these texts; this is a small authored probe, not a
representative language benchmark or a video/physical accelerator test.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import struct
import subprocess
import sys
import tempfile
import time

from real_model import Matrix, Model, quality, np, BLOCK_ROWS

# Signed 4-bit code lookup; avoids a Python branch per value.
NIBBLES = np.array([[v % 16 if v % 16 < 8 else v % 16 - 16,
                     v // 16 if v // 16 < 8 else v // 16 - 16]
                    for v in range(256)], dtype=np.int8)

TEXTS = (
    "Mia found a tiny bell under the tree. She rang it softly.",
    "The puppy followed Ben home. He gave it a bowl of water.",
    "A red kite flew over the lake. Then the wind stopped.",
    "Nora put her blue cup on the table. It fell down.",
    "Sam wanted to help his sister. He carried her heavy bag.",
    "At night the little fox saw a bright star in the sky.",
)
MODES = ("fp32", "int8", "int4-row", "int4-g32", "mixed-g32")
CHECKPOINT_SHA = "9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b"
TOKENIZER_SHA = "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"
GATES = dict(min_top1=0.90, max_perplexity_ratio=1.05,
             min_storage_saving=0.80)

class Group4:
    def __init__(self, values, group=32):
        if group <= 0 or group % 2:
            raise ValueError("group must be a positive even number")
        self.shape = values.shape
        self.group = group
        rows, cols = self.shape
        padded = math.ceil(cols/group)*group
        groups = np.pad(values, ((0, 0),(0,padded-cols))).reshape(rows,-1,group)
        self.scale = np.maximum(np.max(np.abs(groups),axis=2),1e-12).astype(np.float32)/7
        q = np.clip(np.rint(groups/self.scale[:,:,None]),-7,7).astype(np.int8)
        q = q.reshape(rows,padded)
        self.data = ((q[:,::2].astype(np.uint8)&15) |
                     ((q[:,1::2].astype(np.uint8)&15)<<4))
    @property
    def nbytes(self):
        return self.data.nbytes + self.scale.nbytes
    def rows(self,start,stop):
        data=NIBBLES[self.data[start:stop]].reshape(stop-start,-1,self.group)
        return (data.astype(np.float32)*self.scale[start:stop,:,None]).reshape(stop-start,-1)[:,:self.shape[1]]
    def matvec(self,x):
        out=np.empty(self.shape[0],np.float32)
        for start in range(0,self.shape[0],BLOCK_ROWS):
            stop=min(start+BLOCK_ROWS,self.shape[0])
            out[start:stop]=self.rows(start,stop)@x
        return out

def factory(mode):
    def create(values, shape):
        if mode in ("fp32","int8","int4-row"):
            return Matrix(values,{"fp32":32,"int8":8,"int4-row":4}[mode])
        if mode == "mixed-g32" and shape[0] == 32000:
            return Matrix(values,8)  # shared token embedding/output head
        return Group4(values)
    return create

class Tokenizer:
    """ASCII probe encoding for llama2.c's vocab/score binary and BPE merges.
    Implements dummy space prefix and highest-score adjacent pair merge.
    Does not claim general Unicode or chat-template support.
    """
    def __init__(self,path):
        self.entries=[]
        with open(path,"rb") as f:
            struct.unpack("<i",f.read(4))
            for _ in range(32000):
                score,n=struct.unpack("<fi",f.read(8))
                if n<0 or n>1000: raise ValueError("invalid vocab item")
                raw=f.read(n)
                if len(raw)!=n: raise ValueError("truncated tokenizer")
                self.entries.append((raw,score))
            if f.read(1): raise ValueError("extra tokenizer data")
        self.ids={t:i for i,(t,_) in enumerate(self.entries)}
    def encode(self,text):
        if not text.isascii() or not text: raise ValueError("ASCII nonempty probe only")
        ids=[1,self.ids[b" "]]
        for b in text.encode("ascii"):
            ids.append(self.ids.get(bytes([b]), b+3))
        while True:
            matches=[]
            for j in range(len(ids)-1):
                if ids[j]==1: continue
                token=self.entries[ids[j]][0]+self.entries[ids[j+1]][0]
                if token in self.ids:
                    k=self.ids[token]
                    matches.append((self.entries[k][1],-j,k))
            if not matches: break
            _,neg,k=max(matches)
            j=-neg
            ids[j:j+2]=[k]
        return ids

def nll(logits,targets):
    z=logits.astype(np.float64)
    z-=z.max(axis=1,keepdims=True)
    logsum=np.log(np.exp(z).sum(axis=1))
    return logsum-z[np.arange(len(z)),targets]

def run_worker(args):
    tok=Tokenizer(args.tokenizer)
    ids=[tok.encode(t) for t in TEXTS]
    gc.collect()
    load_start=time.perf_counter()
    m=Model(args.checkpoint,32,matrix_factory=factory(args.worker))
    load_s=time.perf_counter()-load_start
    def run():
        return np.stack([m.forward(t,pos) for seq in ids for pos,t in enumerate(seq[:-1])])
    # Independent sequence contexts: forward overwrites only current prefix.
    m.forward(ids[0][0],0)
    durations=[]
    for _ in range(args.repeats):
        start=time.perf_counter()
        logits=run()
        durations.append(time.perf_counter()-start)
    if not np.isfinite(logits).all(): raise ValueError("nonfinite logits")
    targets=np.array([t for seq in ids for t in seq[1:]])
    losses=nll(logits,targets)
    np.save(args.output,logits)
    print(json.dumps(dict(mode=args.worker,model_storage_bytes=m.weight_bytes,
         kv_cache_bytes=m.kv_bytes,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         load_seconds=load_s,repeat_seconds=durations,tokens=len(targets),
         tokens_per_second=len(targets)/statistics.median(durations),
         mean_nll=float(losses.mean()),perplexity=float(np.exp(losses.mean())),
         token_ids=ids)))

def sha(path):
    digest=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("tokenizer")
    p.add_argument("--output",required=True)
    p.add_argument("--worker",choices=MODES)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--reference-logits",type=Path)
    p.add_argument("--reference-tokens",type=Path)
    a=p.parse_args()
    if a.repeats<1: p.error("need at least one repetition")
    if a.worker: return run_worker(a)
    if sha(a.checkpoint)!=CHECKPOINT_SHA or sha(a.tokenizer)!=TOKENIZER_SHA:
        p.error("checkpoint/tokenizer SHA256 mismatch")
    results=[]
    with tempfile.TemporaryDirectory() as td:
        for mode in MODES:
            out=str(Path(td)/f"{mode}.npy")
            proc=subprocess.run([sys.executable,__file__,a.checkpoint,a.tokenizer,
                 "--worker",mode,"--repeats",str(a.repeats),"--output",out],
                 capture_output=True,text=True,check=True)
            row=json.loads(proc.stdout)
            logits=np.load(out)
            if mode=="fp32": ref=logits.copy()
            row.update(quality(ref,logits))
            row["storage_saving"]=1-row["model_storage_bytes"]/results[0]["model_storage_bytes"] if results else 0
            row["perplexity_ratio"]=row["perplexity"]/results[0]["perplexity"] if results else 1
            row["passes_four_bit_probe_gate"]=(row["top1_agreement"]>=GATES["min_top1"]
                and row["perplexity_ratio"]<=GATES["max_perplexity_ratio"]
                and row["storage_saving"]>=GATES["min_storage_saving"])
            results.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!="token_ids"}),flush=True)
    result=dict(model="karpathy/tinyllamas stories42M.bin",checkpoint_sha256=sha(a.checkpoint),
        tokenizer_sha256=sha(a.tokenizer),texts=TEXTS,gates=GATES,repeats=a.repeats,
        environment=dict(platform=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,blas_threads=1),
        modes=results,limitations="New authored ASCII story probe, not representative or independently verified corpus quality. CPU FP32 arithmetic after decoding, no video or hardware.")
    if a.reference_logits:
        external=np.fromfile(a.reference_logits,dtype="<f4").reshape(ref.shape)
        result["upstream_c_reference"]=quality(external,ref)
    if a.reference_tokens:
        external_ids=[list(map(int,line.split())) for line in a.reference_tokens.read_text().splitlines()]
        result["upstream_c_tokenizer_exact_match"]=(external_ids==results[0]["token_ids"])
        if not result["upstream_c_tokenizer_exact_match"]: raise ValueError("tokenizer disagreement")
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__": main()
