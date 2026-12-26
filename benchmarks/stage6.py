"""Real CPU small-model baseline with pinned official Qwen GGUF and llama.cpp.
No model or binary is redistributed. Supply paths to downloaded verified files.
"""
import argparse, hashlib, json, os, re, subprocess, tempfile, time
from pathlib import Path

MODEL_REV = '9217f5db79a29953eb74d5343926648285ec7e67'
RUNTIME_TAG = 'b13368'
MODELS = {
    'Q8_0': ('q8.gguf', 'ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e'),
    'Q4_K_M': ('q4.gguf', '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'),
}
# Fixed before inference; simple smoke tasks, not a general intelligence benchmark.
TASKS = (
    ('arithmetic', 'What is 17 + 25? Reply with only the number.', r'^\s*42\b'),
    ('capital', 'What is the capital of Japan? Reply with only the city name.', r'^\s*Tokyo\b'),
    ('sort', 'Sort these numbers in ascending order: 7, 2, 9, 1. Reply with just the comma-separated numbers.', r'^\s*1\s*,\s*2\s*,\s*7\s*,\s*9\b'),
    ('extract', 'The booking ID is VC-812 and the time is 9 AM. Return only the booking ID.', r'^\s*VC-812\b'),
    ('conversion', 'How many centimeters are in 2 meters? Reply with just the number.', r'^\s*200\b'),
    ('backend', 'What HTTP status code means Not Found? Reply with only the number.', r'^\s*404\b'),
)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(1024*1024): h.update(b)
    return h.hexdigest()

def prompt(text):
    return '<|im_start|>system\nYou are a concise assistant.<|im_end|>\n<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'

def execute(cmd):
    # Use an independent child wait4 and sample its own Linux VmHWM.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start=time.monotonic()
        p=subprocess.Popen([str(c) for c in cmd],stdout=out,stderr=err,stdin=subprocess.DEVNULL)
        hwm=0
        while True:
            try:
                s=Path(f'/proc/{p.pid}/status').read_text()
                m=re.search(r'^VmHWM:\s*(\d+)\s*kB',s,re.M)
                if m: hwm=max(hwm,int(m[1]))
            except (OSError,UnicodeError): pass
            pid,status,usage=os.wait4(p.pid,os.WNOHANG)
            if pid:
                p.returncode=os.waitstatus_to_exitcode(status)
                break
            if time.monotonic()-start>180:
                p.kill(); os.wait4(p.pid,0); p.returncode=-9
                raise TimeoutError(str(cmd[0]))
            time.sleep(.02)
        elapsed=time.monotonic()-start
        out.seek(0);err.seek(0)
        stdout=out.read().decode(errors='replace');stderr=err.read().decode(errors='replace')
        if p.returncode: raise RuntimeError(stderr[-2500:])
        return dict(seconds=elapsed,peak_rss_kib_wait4=usage.ru_maxrss,
                    sampled_vmhwm_kib=hwm, stdout=stdout,stderr=stderr)

def score(text, pattern):
    return bool(re.search(pattern,text,re.I))

def run(binary, model_dir):
    version=subprocess.check_output([str(binary),'--version'],stderr=subprocess.STDOUT,text=True).strip()
    if '13368' not in version: raise ValueError('Unexpected llama.cpp version: '+version)
    metadata={}
    for name,(file,digest) in MODELS.items():
        p=model_dir/file
        got=sha(p)
        if got!=digest: raise ValueError(f'{name} checksum mismatch: {got}')
        metadata[name]={'bytes':p.stat().st_size,'sha256':got}
    runs=[]
    # Alternate formats; use one identical CPU thread for fair comparison.
    for task,query,pattern in TASKS:
        for label in MODELS if len(runs)%4==0 else reversed(MODELS):
            model=model_dir/MODELS[label][0]
            r=execute([binary,'-m',model,'-t','1','-tb','1','-ngl','0','-c','512','-n','24',
                       '--temp','0','--seed','42','-no-cnv','--no-display-prompt','--perf',
                       '--load-mode','mmap','--simple-io','-p',prompt(query)])
            output=r['stdout'].strip()
            r.update(task=task,format=label,correct=score(output,pattern),answer=output)
            del r['stdout']
            # Keep only timing and memory summary from stderr, no private path or full loader logs.
            r['runtime_timing']=[line.strip() for line in r.pop('stderr').splitlines()
              if 'eval time' in line or 'load time' in line or 'total time' in line or 'tokens per second' in line]
            runs.append(r)
            print(label,task,r['correct'],r['sampled_vmhwm_kib'],repr(output),flush=True)
    # Same weights/ prompt, mmap versus explicit load; benchmark actual memory tradeoff.
    load_comparison=[]
    for mode in ('mmap','none','none','mmap'):
        r=execute([binary,'-m',model_dir/MODELS['Q8_0'][0],'-t','1','-tb','1','-ngl','0','-c','512','-n','24',
                   '--temp','0','--seed','42','-no-cnv','--no-display-prompt','--perf',
                   '--load-mode',mode,'--simple-io','-p',prompt('Explain what a database index is in one short sentence.')])
        load_comparison.append(dict(mode=mode,seconds=r['seconds'],peak_rss_kib_wait4=r['peak_rss_kib_wait4'],
            sampled_vmhwm_kib=r['sampled_vmhwm_kib'],answer=r['stdout'].strip(),
            runtime_timing=[x.strip() for x in r['stderr'].splitlines() if 'eval time' in x or 'load time' in x or 'total time' in x]))
    return dict(stage=6,classification='actual CPU inference; not VegaCore silicon or physical USB',
         model='Qwen2.5-0.5B-Instruct official GGUF',model_revision=MODEL_REV,runtime=version,
         model_files=metadata,context=512,threads=1,max_generation_tokens=24,
         cpu=next((l.partition(':')[2].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
         tasks=[{'id':t,'prompt':q,'answer_regex':p} for t,q,p in TASKS],runs=runs,load_comparison=load_comparison)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('models',type=Path);p.add_argument('--output',type=Path,default=Path(__file__).with_name('stage6-results.json'))
    a=p.parse_args();a.output.write_text(json.dumps(run(a.binary,a.models),indent=2)+'\n')
