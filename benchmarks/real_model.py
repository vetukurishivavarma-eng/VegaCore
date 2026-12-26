"""Measure a real TinyStories 15M checkpoint, not a real accelerator.

Reference: karpathy/llama2.c (MIT); checkpoint karpathy/tinyllamas (MIT).
NumPy inference implementation adapted from the publicly documented architecture,
with block-dequantized FP32 matvec. Integer weights are actually packed in memory;
arithmetic is FP32, not an INT4 hardware kernel. Fixed token IDs are a fidelity
probe, not a language quality benchmark.
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

# One BLAS thread makes repetitions and modes comparable.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

REVISION = "58e1696980dcbdf80b2dfe876819104a174f5e78"
CHECKPOINT_SHA = "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"
TOKENS = (1, 9038, 2501, 263, 1234, 29889, 450, 350, 278, 727, 526, 29889)
BLOCK_ROWS = 256


class Matrix:
    def __init__(self, values, bits):
        self.shape = values.shape
        self.bits = bits
        self.scale = None
        if bits in (32, 16):
            self.data = np.array(values, dtype=np.float32 if bits == 32 else np.float16)
            return
        qmax = 127 if bits == 8 else 7
        self.scale = np.maximum(np.max(np.abs(values), axis=1), 1e-12).astype(np.float32) / qmax
        q = np.clip(np.rint(values / self.scale[:, None]), -qmax, qmax).astype(np.int8)
        if bits == 8:
            self.data = q
        elif bits == 4:
            if q.shape[1] % 2:
                q = np.pad(q, ((0, 0), (0, 1)))
            self.data = ((q[:, 0::2].astype(np.uint8) & 15) |
                         ((q[:, 1::2].astype(np.uint8) & 15) << 4))
        else:
            raise ValueError("unsupported bit width")

    @property
    def nbytes(self):
        return self.data.nbytes + (0 if self.scale is None else self.scale.nbytes)

    def rows(self, start, stop):
        data = self.data[start:stop]
        if self.bits in (32, 16):
            return data.astype(np.float32, copy=False)
        if self.bits == 4:
            q = np.empty((data.shape[0], data.shape[1]*2), np.int8)
            q[:, 0::2] = data & 15
            q[:, 1::2] = data >> 4
            q[q >= 8] -= 16
            data = q[:, :self.shape[1]]
        return data.astype(np.float32) * self.scale[start:stop, None]

    def matvec(self, x):
        if self.bits == 32:
            return self.data @ x
        out = np.empty(self.shape[0], np.float32)
        for i in range(0, self.shape[0], BLOCK_ROWS):
            j = min(i+BLOCK_ROWS, self.shape[0])
            out[i:j] = self.rows(i, j) @ x
        return out


class Model:
    def __init__(self, path, bits, matrix_factory=None):
        with open(path, "rb") as f:
            d, h, l, nh, nk, vs, ctx = struct.unpack("<7i", f.read(28))
        if (d,h,l,nh,nk,vs,ctx) not in ((288,768,6,6,6,32000,256), (512,1376,8,8,8,32000,1024)):
            raise ValueError("unsupported 15M/42M checkpoint shape")
        self.d, self.l, self.nh, self.hd, self.vs, self.ctx = d,l,nh,d//nh,vs,ctx
        data = np.memmap(path, mode="r", dtype="<f4", offset=28)
        offset = 0
        def take(shape):
            nonlocal offset
            n = int(np.prod(shape))
            a = data[offset:offset+n].reshape(shape)
            offset += n
            return a
        def mat(shape):
            values = take(shape)
            return Matrix(values, bits) if matrix_factory is None else matrix_factory(values, shape)
        def norms(shape):
            return np.array(take(shape), dtype=np.float32)
        def layers(shape):
            return [mat(shape) for _ in range(l)]
        self.emb = mat((vs,d))
        self.att_norms = norms((l,d))
        self.wq,self.wk,self.wv,self.wo = [layers((d,d)) for _ in range(4)]
        self.ff_norms = norms((l,d))
        self.w1,self.w2,self.w3 = layers((h,d)),layers((d,h)),layers((h,d))
        self.final_norm=norms((d,))
        take((ctx,self.hd))  # legacy rotary tables; not model parameters
        if offset != data.size:
            raise ValueError("unexpected checkpoint length")
        del data
        self.matrices = [self.emb] + [m for group in (self.wq,self.wk,self.wv,self.wo,self.w1,self.w2,self.w3) for m in group]
        self.weight_bytes = sum(m.nbytes for m in self.matrices)+sum(x.nbytes for x in (self.att_norms,self.ff_norms,self.final_norm))
        self.key=np.zeros((l,ctx,nh,self.hd),np.float32)
        self.val=np.zeros_like(self.key)
        self.kv_bytes=self.key.nbytes+self.val.nbytes
        self.freq=(10000.0 ** (-np.arange(0,self.hd,2,dtype=np.float32)/self.hd))

    @staticmethod
    def rms(x,weight):
        return x * (1/np.sqrt(np.mean(x*x)+1e-5)) * weight

    def rotary(self, x, pos):
        c,s=np.cos(pos*self.freq),np.sin(pos*self.freq)
        y=x.reshape(self.nh,self.hd).copy()
        a,b=y[:,0::2].copy(),y[:,1::2].copy()
        y[:,0::2]=a*c-b*s
        y[:,1::2]=a*s+b*c
        return y

    def forward(self, token, pos):
        if not (0<=token<self.vs and 0<=pos<self.ctx):
            raise ValueError("invalid token/position")
        x=self.emb.rows(token,token+1)[0].copy()
        for i in range(self.l):
            z=self.rms(x,self.att_norms[i])
            q=self.rotary(self.wq[i].matvec(z),pos)
            k=self.rotary(self.wk[i].matvec(z),pos)
            v=self.wv[i].matvec(z).reshape(self.nh,self.hd)
            self.key[i,pos]=k
            self.val[i,pos]=v
            scores=np.einsum("hd,thd->ht",q,self.key[i,:pos+1])/np.sqrt(self.hd)
            probs=np.exp(scores-scores.max(axis=1,keepdims=True))
            probs/=probs.sum(axis=1,keepdims=True)
            att=np.einsum("ht,thd->hd",probs,self.val[i,:pos+1]).reshape(self.d)
            x=x+self.wo[i].matvec(att)
            z=self.rms(x,self.ff_norms[i])
            f=self.w1[i].matvec(z)
            swiglu=(f/(1+np.exp(-np.clip(f,-80,80))))*self.w3[i].matvec(z)
            x=x+self.w2[i].matvec(swiglu)
        return self.emb.matvec(self.rms(x,self.final_norm)).astype(np.float32)


def run_worker(path,bits,output):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=CHECKPOINT_SHA:
        raise ValueError("checkpoint SHA mismatch")
    gc.collect()
    baseline_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start=time.perf_counter()
    m=Model(path,bits)
    load_s=time.perf_counter()-start
    gc.collect()
    def forward_all():
        return np.stack([m.forward(token,pos) for pos,token in enumerate(TOKENS)])
    forward_all()  # warm-up
    samples=[]
    for _ in range(3):
        start=time.perf_counter()
        logits=forward_all()
        samples.append(time.perf_counter()-start)
    if not np.isfinite(logits).all():
        raise ValueError("non-finite inference")
    np.save(output,logits)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(bits=bits,model_storage_bytes=m.weight_bytes,kv_cache_bytes=m.kv_bytes,
          peak_process_rss_kib=rss,preload_peak_rss_kib=baseline_rss,
          load_seconds=load_s,repeat_seconds=samples,
          median_ms_per_token=1000*statistics.median(samples)/len(TOKENS),
          tokens_per_second=len(TOKENS)/statistics.median(samples))))


def quality(ref, x):
    def logsoftmax(y):
        y=y.astype(np.float64)
        z=y-y.max(axis=1,keepdims=True)
        return z-np.log(np.exp(z).sum(axis=1,keepdims=True))
    a,b=logsoftmax(ref),logsoftmax(x)
    return dict(top1_agreement=float(np.mean(ref.argmax(1)==x.argmax(1))),
                mean_kl=float(np.mean(np.sum(np.exp(a)*(a-b),axis=1))),
                logits_rmse=float(np.sqrt(np.mean((ref.astype(np.float64)-x)**2))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--output",default="stage1-results.json")
    p.add_argument("--worker",type=int,choices=(32,16,8,4))
    p.add_argument("--reference-logits",type=Path)
    a=p.parse_args()
    if a.worker:
        run_worker(a.checkpoint,a.worker,a.output)
        return
    import tempfile
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for bits in (32,16,8,4):
            output=str(Path(td)/f"logits{bits}.npy")
            proc=subprocess.run([sys.executable,__file__,a.checkpoint,"--worker",str(bits),"--output",output],capture_output=True,text=True,check=True)
            row=json.loads(proc.stdout)
            logits=np.load(output)
            if bits==32:
                ref=logits.copy()
            row.update(quality(ref,logits))
            rows.append(row)
        result=dict(model="karpathy/tinyllamas stories15M.bin",revision=REVISION,
                    sha256=CHECKPOINT_SHA,token_ids=TOKENS,iterations=3,
                    environment=dict(platform=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,machine=platform.machine(),blas_threads=1),
                    modes=rows,limitations="Tiny language model, fixed token-id probe, CPU NumPy FP32 compute including block dequantization; no video, hardware, energy or natural-language evaluation. Peak process RSS includes model load and quantization temporaries.")
        if a.reference_logits:
            external=np.fromfile(a.reference_logits,dtype="<f4").reshape(ref.shape)
            result["upstream_c_reference"]=quality(external,ref)
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
