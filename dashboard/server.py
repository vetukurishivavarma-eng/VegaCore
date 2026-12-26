"""Local-only VegaCore evaluation workbench. No model is fetched on a run."""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, sqlite3, subprocess, sys, tempfile, threading, time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from stage5 import estimate, model_bytes, GIB
from stage6 import MODELS, prompt as qwen_prompt, execute as linux_execute

MODELS_DIR = ROOT / "models"
DB = ROOT / "results/dashboard.sqlite3"
RUNTIME = MODELS_DIR / "runtime" / ("llama-completion.exe" if os.name == "nt" else "llama-completion")
LOCK = threading.Lock()
CHECKSUMS = {}
CATALOG = {
    "tiny": {"label":"TinyStories 42M · VegaCore comparison","kind":"actual","description":"Greedy text continuation; stock Q8 vs VegaCore lazy Q8. Requires Linux and pinned inputs."},
    "qwen": {"label":"Qwen 2.5 0.5B · Q4 / Q8","kind":"actual","description":"Open instruction model, existing upstream quantization; real native CPU inference."},
    "70b": {"label":"Llama 3.3 70B · feasibility / preflight","kind":"simulation","description":"Try an analytical scenario and see whether the selected memory can fit the model. No weights are downloaded or loaded."},
}
def db_open():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn=sqlite3.connect(DB, timeout=10)
    conn.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, created TEXT NOT NULL, model TEXT NOT NULL, prompt TEXT NOT NULL, status TEXT NOT NULL, result TEXT NOT NULL)")
    return conn
def save(model, prompt, result):
    with db_open() as conn:
        cursor=conn.execute("INSERT INTO runs(created,model,prompt,status,result) VALUES (?,?,?,?,?)", (datetime.now(timezone.utc).isoformat(),model,prompt,result["status"],json.dumps(result, ensure_ascii=False)))
        result["id"]=cursor.lastrowid
    return result
def history():
    with db_open() as conn:
        return [dict(id=i,created=t,model=m,prompt=p,status=s,result=json.loads(r)) for i,t,m,p,s,r in conn.execute("SELECT id,created,model,prompt,status,result FROM runs ORDER BY id DESC LIMIT 100")]
def available_bytes():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"): return int(line.split()[1])*1024
        if os.name=="nt":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(name,ctypes.c_ulonglong) for name in ("total","available","page","page_available","virtual","virtual_available","ext")]
            m=MemoryStatus();m.length=ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): return int(m.available)
        return None
def checked(p, expected):
    if not p.is_file(): return False
    stat=p.stat(); key=(str(p),stat.st_size,stat.st_mtime_ns)
    if key not in CHECKSUMS:
        h=hashlib.sha256()
        with p.open("rb") as f:
            while b:=f.read(1024*1024): h.update(b)
        CHECKSUMS[key]=h.hexdigest()
    return CHECKSUMS[key]==expected
def readiness():
    tiny = sys.platform.startswith("linux") and shutil.which("cc") is not None and all(p.is_file() for p in (MODELS_DIR/"stories42M.bin",MODELS_DIR/"tokenizer.bin",MODELS_DIR/"upstream/runq.c"))
    qwen=RUNTIME.is_file() and all((MODELS_DIR/f).is_file() for f,_ in MODELS.values())
    return {"tiny":bool(tiny),"qwen":bool(qwen),"70b":True,"available_ram_bytes":available_bytes(),"free_storage_bytes":shutil.disk_usage(ROOT).free,"runtime":str(RUNTIME.name)}
def linux_or_portable_execute(cmd):
    if sys.platform.startswith("linux"): return linux_execute(cmd)
    # psutil on Windows yields Windows peak working set via peak_wset.
    try: import psutil
    except ImportError: raise RuntimeError("Install psutil for Windows process memory metrics.")
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        start=time.monotonic()
        p=subprocess.Popen([str(c) for c in cmd],stdout=out,stderr=err,stdin=subprocess.DEVNULL)
        peak=0
        while p.poll() is None:
            try:
                m=psutil.Process(p.pid).memory_info()
                peak=max(peak,getattr(m,"peak_wset",m.rss))
            except psutil.Error: pass
            if time.monotonic()-start>180:
                p.kill();p.wait();raise TimeoutError("Inference exceeded 180 seconds.")
            time.sleep(.02)
        out.seek(0);err.seek(0)
        stdout=out.read().decode(errors="replace");stderr=err.read().decode(errors="replace")
        if p.returncode: raise RuntimeError(stderr[-1000:])
        return {"seconds":time.monotonic()-start,"sampled_vmhwm_kib":peak/1024 if peak else None,"stdout":stdout,"stderr":stderr}
def guard(min_gib):
    av=available_bytes()
    if av is None or av < min_gib*GIB:
        raise RuntimeError(f"Preflight blocked: need at least {min_gib} GiB available RAM; no model launched.")
def run_tiny(query, tokens):
    if not readiness()["tiny"]: raise RuntimeError("TinyStories assets or Linux C compiler missing. See dashboard README.")
    guard(1)
    with tempfile.TemporaryDirectory() as td:
        output=Path(td)/"live.json"
        cmd=[sys.executable,str(ROOT/"benchmarks/live_demo.py"),str(MODELS_DIR/"stories42M.bin"),str(MODELS_DIR/"tokenizer.bin"),str(MODELS_DIR/"upstream"),"--prompt",query,"--steps",str(tokens),"--output",str(output)]
        start=time.monotonic()
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
        if not output.exists() or r.returncode not in (0,2): raise RuntimeError("TinyStories runner failed: "+r.stderr[-900:])
        data=json.loads(output.read_text())
        rows=[dict(label=m["mode"],output=m["output"],peak_rss_mib=m["peak_rss_kib"]/1024,tokens_per_second=m["upstream_reported_tokens_per_second"],output_sha256=m["output_sha256"]) for m in data["modes"]]
        saving=100*(1-rows[1]["peak_rss_mib"]/rows[0]["peak_rss_mib"])
        return dict(status="success" if data["identical_generated_bytes"] else "mismatch",kind="actual",model="TinyStories 42M",rows=rows,identical=data["identical_generated_bytes"],rss_saving_pct=saving,wall_seconds=time.monotonic()-start,notes="Actual identical-weight comparison; greedy text continuation, not an instruction chatbot. Total wall time includes preparation.")
def run_qwen(query,tokens):
    if not readiness()["qwen"]: raise RuntimeError("Qwen model files or pinned llama.cpp runtime absent. See dashboard README.")
    guard(2)
    version=subprocess.check_output([str(RUNTIME),"--version"],stderr=subprocess.STDOUT,text=True,timeout=10)
    if "13368" not in version: raise RuntimeError("Unpinned runtime; use b13368.")
    rows=[]
    for label,(name,digest) in MODELS.items():
        path=MODELS_DIR/name
        if not checked(path,digest): raise RuntimeError(f"{label} checksum mismatch; no inference.")
        r=linux_or_portable_execute([RUNTIME,"-m",path,"-t","1","-tb","1","-ngl","0","-c","512","-n",str(tokens),"--temp","0","--seed","42","-no-cnv","--no-display-prompt","--perf","--load-mode","mmap","--simple-io","-p",qwen_prompt(query)])
        timings=[line.strip() for line in r["stderr"].splitlines() if "eval time" in line or "load time" in line]
        m=re.search(r"(?:^|\n)[^\n]*?(?<!prompt )\beval time\s*=.*?([\d.]+)\s+tokens per second",r["stderr"])
        rss=r["sampled_vmhwm_kib"]
        rows.append(dict(label=label,output=r["stdout"].strip(),peak_rss_mib=rss/1024 if rss else None,tokens_per_second=float(m[1]) if m else None,wall_seconds=r["seconds"],model_bytes=path.stat().st_size,timing_lines=timings))
    return dict(status="success",kind="actual",model="Qwen2.5 0.5B Instruct",rows=rows,identical=rows[0]["output"]==rows[1]["output"],rss_saving_pct=100*(1-rows[1]["peak_rss_mib"]/rows[0]["peak_rss_mib"]) if all(x["peak_rss_mib"] for x in rows) else None,notes="Upstream Qwen and llama.cpp quantization, not a VegaCore improvement. One CPU thread; 512 context.")
def simulate_70b(data):
    host=float(data.get("host_gib",8)); device=float(data.get("device_gib",0)); link=float(data.get("link",.8)); ctx=int(data.get("context",4096)); fmt=data.get("format","Q4_group32")
    if host not in (8,16,32,64,128) or device not in (0,4,8,16,32,48,80) or link not in (.8,3.2,7.0) or ctx not in (512,4096,8192): raise ValueError("Invalid simulation configuration")
    result=estimate(fmt,context=ctx,host_gib=host,device_gib=device,link_gbps=link)
    need=result["weights_bytes"]+result["fixed_bytes"]
    av=available_bytes()
    return dict(status="blocked_no_weights",kind="simulation",model="Llama 3.3 70B shape",actual_inference=False,scenario=result,actual_host_available_bytes=av,required_compute_bytes=need,notes="No real 70B weights configured. This is analytical only; no process started. Even if the modeled scenario fits, it is not hardware proof. The prompt is recorded but not sent to a model.")
def run(data):
    model=data.get("model");query=data.get("prompt","")
    if model not in CATALOG or not isinstance(query,str) or not 1<=len(query.encode())<=512: raise ValueError("Choose a listed model and a prompt 1–512 UTF-8 bytes.")
    tokens=int(data.get("tokens",32))
    if not 8<=tokens<=96: raise ValueError("Choose 8–96 tokens.")
    if not LOCK.acquire(blocking=False): raise RuntimeError("Another run is in progress; wait for it to finish.")
    try:
        try:
            if model=="tiny": result=run_tiny(query,tokens)
            elif model=="qwen": result=run_qwen(query,tokens)
            else: result=simulate_70b(data)
        except (RuntimeError,TimeoutError,subprocess.SubprocessError,OSError) as e:
            result=dict(status="blocked_or_failed",kind=CATALOG[model]["kind"],error=str(e),actual_inference=False)
        return save(model,query,result)
    finally: LOCK.release()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send_json(self,data,status=200):
        payload=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status);self.send_header("Content-Type","application/json; charset=utf-8");self.send_header("Cache-Control","no-store");self.send_header("Content-Length",len(payload));self.end_headers();self.wfile.write(payload)
    def do_GET(self):
        if self.path=="/":
            payload=(Path(__file__).with_name("index.html")).read_bytes()
            self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Length",len(payload));self.end_headers();self.wfile.write(payload)
        elif self.path=="/api/info": self.send_json(dict(catalog=CATALOG,readiness=readiness()))
        elif self.path=="/api/history": self.send_json(history())
        elif self.path=="/api/evidence":
            self.send_json({"stage4":{"stock_rss_mib":111.80,"lazy_rss_mib":49.30,"saving_pct":55.90,"parity":"768 bit-identical logit arrays"},"stage6":{"q8_rss_mib":718.24,"q4_rss_mib":570.80,"q8_decode_tps":9.95,"q4_decode_tps":11.25,"smoke":"6/6 each"}})
        else: self.send_json({"error":"Not found"},404)
    def do_POST(self):
        if self.path!="/api/run": return self.send_json({"error":"Not found"},404)
        # Only same-origin browser requests; bind to loopback. No CORS.
        if self.headers.get("Origin") not in (None,f"http://{self.headers.get('Host')}"):
            return self.send_json({"error":"Origin not allowed"},403)
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=8192: raise ValueError("Request too large")
            self.send_json(run(json.loads(self.rfile.read(n))))
        except (ValueError,TypeError,json.JSONDecodeError) as e: self.send_json({"error":str(e)},400)
        except RuntimeError as e: self.send_json({"error":str(e)},409)
def main():
    global DB,RUNTIME,MODELS_DIR
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8765);p.add_argument("--db",type=Path,default=DB);p.add_argument("--models",type=Path,default=MODELS_DIR);p.add_argument("--runtime",type=Path,default=RUNTIME);a=p.parse_args()
    DB=a.db;MODELS_DIR=a.models;RUNTIME=a.runtime
    print(f"VegaCore: http://127.0.0.1:{a.port} (local only)",flush=True)
    ThreadingHTTPServer(("127.0.0.1",a.port),Handler).serve_forever()
if __name__=="__main__": main()
