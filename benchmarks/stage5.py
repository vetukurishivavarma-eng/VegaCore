"""Stage 5: analytical dense Llama 3.3 70B decode, no weights or hardware required."""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

GB = 10**9
GIB = 2**30

@dataclass(frozen=True)
class Shape:
    hidden: int = 8192
    intermediate: int = 28672
    layers: int = 80
    heads: int = 64
    kv_heads: int = 8
    head_dim: int = 128
    vocab: int = 128256
    @property
    def embedding(self): return self.hidden * self.vocab
    @property
    def layer_matrices(self):
        h, k = self.hidden, self.kv_heads * self.head_dim
        return 2*h*h + 2*h*k + 3*h*self.intermediate
    @property
    def norms(self): return (2*self.layers+1)*self.hidden
    @property
    def matrix_params(self): return 2*self.embedding+self.layers*self.layer_matrices
    @property
    def params(self): return self.matrix_params+self.norms
    def kv_bytes(self, tokens, bytes_per_element=2):
        return 2*self.layers*self.kv_heads*self.head_dim*tokens*bytes_per_element

MODEL=Shape()
FORMATS = {'FP16': 2, 'Q8_group32': 1+4/32, 'Q4_group32': .5+4/32}

def model_bytes(fmt):
    return int(MODEL.matrix_params*FORMATS[fmt])+MODEL.norms*4

def touched_bytes(fmt):
    # One embedding row; the output head and every transformer matrix are used.
    return model_bytes(fmt)-int((MODEL.embedding-MODEL.hidden)*FORMATS[fmt])

def estimate(fmt, context=4096, host_gib=8, device_gib=0,
             link_gbps=.8, ssd_gbps=1.5, host_bw=20, device_bw=40,
             tops=20, host_tops=.2, lazy=True):
    if fmt not in FORMATS or context < 1 or host_gib < 4 or device_gib < 0 or min(link_gbps,ssd_gbps,host_bw,device_bw,tops,host_tops)<=0:
        raise ValueError('invalid scenario')
    kv=MODEL.kv_bytes(context)
    weights=model_bytes(fmt)
    touched=touched_bytes(fmt)
    # Assumed OS reserve 3 GiB, runtime/activations reserve 1 GiB on compute device.
    # Stock-style FP32 embedding copy is deliberately retained only for sensitivity.
    # It is not needed by optimized mature engines and cannot replace the full weights.
    extra=0 if lazy or fmt=='FP16' else 4*MODEL.embedding
    host_available=int((host_gib-3)*GIB)
    compute_available=int(device_gib*GIB) if device_gib else host_available
    fixed=kv+GIB+extra
    if fixed > compute_available:
        return dict(format=fmt, context=context,host_gib=host_gib,device_gib=device_gib,
                    lazy_embedding=lazy,link_GBps=link_gbps,ssd_GBps=ssd_gbps,
                    fixed_bytes=fixed,weights_bytes=weights,kv_bytes=kv,
                    status='fixed_workspace_does_not_fit',tokens_per_second_ceiling=None)
    compute_cache=min(touched,compute_available-fixed)
    # Favor caching only bytes touched each token; no residency requirement for untouched rows.
    host_cache=min(touched-compute_cache,host_available) if device_gib else 0
    link_bytes=touched-compute_cache if device_gib else 0
    disk_bytes=touched-compute_cache-host_cache
    # Compulsory single-token reads + KV read, excluding extra transfers and writes.
    compute_mem_bytes=touched+kv
    mat_ops=2*(MODEL.layers*MODEL.layer_matrices+MODEL.embedding)
    attention_ops=4*MODEL.layers*MODEL.hidden*context
    floors={'ssd':disk_bytes/(ssd_gbps*GB),'link':link_bytes/(link_gbps*GB),
            'compute_memory':compute_mem_bytes/((device_bw if device_gib else host_bw)*GB),
            'compute':(mat_ops+attention_ops)/((tops if device_gib else host_tops)*1e12)}
    # Perfect overlap is optimistic. Sum is illustrative non-overlap, not a guaranteed upper bound.
    floor=max(floors.values())
    return dict(format=fmt,context=context,host_gib=host_gib,device_gib=device_gib,
                lazy_embedding=lazy,link_GBps=link_gbps,ssd_GBps=ssd_gbps,
                fixed_bytes=fixed,weights_bytes=weights,kv_bytes=kv,
                full_resident_fits=weights+fixed<=compute_available,
                compute_cached_bytes=compute_cache,host_cached_bytes=host_cache,
                disk_bytes_per_token=disk_bytes,link_bytes_per_token=link_bytes,
                dominant_bound=max(floors,key=floors.get),seconds_floors=floors,
                seconds_per_token_floor=floor, tokens_per_second_ceiling=1/floor,
                seconds_per_token_nonoverlap=sum(floors.values()),
                status='analytical_only')

def run():
    rows=[estimate(fmt,context=ctx,device_gib=dev,link_gbps=link)
          for fmt in FORMATS for ctx in (512,4096,8192) for dev in (0,4,8,16,32,48,80)
          for link in ((.8,3.2,7.0) if dev else (.8,))]
    comparison=[estimate(fmt,device_gib=dev,lazy=lazy) for fmt in FORMATS for dev in (0,8,48,80) for lazy in (False,True)]
    return {'stage':5,'classification':'analytical simulation; no real 70B inference',
            'architecture':'Llama 3.3 70B Instruct dense shape', 'shape':asdict(MODEL),
            'parameter_count':MODEL.params,'embedding_fp32_copy_bytes':4*MODEL.embedding,
            'weight_bytes':{fmt:model_bytes(fmt) for fmt in FORMATS},
            'assumptions':{'host_OS_GiB':3,'runtime_reserve_GiB':1,'KV_precision_bits':16,
                'host_RAM_GiB':8,'effective_link_GBps':[.8,3.2,7.0], 'SSD_GBps':1.5,
                'host_RAM_GBps':20,'device_RAM_GBps':40,'host_TOPS':.2,'device_TOPS':20,
                'format_group_size':32,'scale_bytes_per_group':4,'batch':1,
                'mode':'steady-state autoregressive decode; optimistic perfect overlap; no prefill'},
            'scenarios':rows,'stock_vs_lazy_sensitivity':comparison}

if __name__=='__main__':
    result=run()
    path=Path(__file__).with_name('stage5-results.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(f"{result['parameter_count']:,} parameters; {len(result['scenarios'])} scenarios saved to {path}")
    for fmt in FORMATS:
        for dev in (0,8,48,80):
            r=estimate(fmt,device_gib=dev)
            print(fmt,dev, 'GB weights',round(r['weights_bytes']/GB,2), 'ceiling',r.get('tokens_per_second_ceiling'),'resident',r.get('full_resident_fits'))
