"""Optional one-time verified downloads for the local workbench."""
import argparse, hashlib, os, platform, shutil, sys, tarfile, urllib.request, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/"models"
QWEN="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/"
LLAMA="https://github.com/ggml-org/llama.cpp/releases/download/b13368/"
UP="https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/"
ASSETS=[
("q4.gguf",QWEN+"qwen2.5-0.5b-instruct-q4_k_m.gguf","74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
("q8.gguf",QWEN+"qwen2.5-0.5b-instruct-q8_0.gguf","ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"),
]
TINY=[
("stories42M.bin","https://huggingface.co/karpathy/tinyllamas/resolve/58e1696980dcbdf80b2dfe876819104a174f5e78/stories42M.bin","9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b"),
("tokenizer.bin",UP+"tokenizer.bin","50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
("upstream/runq.c",UP+"runq.c","ba9cc681afca79f994f815dfeffc4a61c5b3ca8c5d4d4dcb75c8d375856ba548"),
]
def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()
def get(name,url,digest):
    p=MODELS/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file() and sha(p)==digest: print("Verified existing",name,flush=True);return p
    tmp=p.with_name(p.name+".part")
    print("Downloading",name,flush=True)
    with urllib.request.urlopen(url,timeout=120) as conn,tmp.open("wb") as f: shutil.copyfileobj(conn,f,1024*1024)
    if sha(tmp)!=digest: raise RuntimeError("Checksum mismatch: "+name)
    tmp.replace(p);print("Verified",name,flush=True);return p
def setup():
    p=argparse.ArgumentParser();p.add_argument("--tiny-only",action="store_true");a=p.parse_args()
    if platform.machine().lower() not in ("x86_64","amd64"): raise SystemExit("Pinned setup supports x64. Configure your own verified runtime manually.")
    if a.tiny_only and not sys.platform.startswith("linux"): raise SystemExit("Stage 4 live proof requires Linux or WSL.")
    MODELS.mkdir(exist_ok=True)
    if shutil.disk_usage(MODELS).free < (250 if a.tiny_only else 1800)*1024**2:raise SystemExit("Not enough free disk. Place the whole repository on a drive with sufficient space.")
    if sys.platform.startswith("linux"):
        for item in TINY:get(*item)
    if a.tiny_only:return
    for item in ASSETS:get(*item)
    if os.name=="nt": name="llama-b13368-bin-win-cpu-x64.zip";digest="6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f"
    elif sys.platform.startswith("linux"):name="llama-b13368-bin-ubuntu-x64.tar.gz";digest="20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"
    else:raise SystemExit("Only Windows/Linux x64 setup supported.")
    archive=get(name,LLAMA+name,digest);dest=MODELS/"runtime";dest.mkdir(exist_ok=True)
    # Flatten only regular filenames, from the hash-pinned official runtime.
    if os.name=="nt":
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not info.is_dir():
                    with z.open(info) as src,(dest/Path(info.filename).name).open("wb") as out:shutil.copyfileobj(src,out)
    else:
        with tarfile.open(archive) as t:
            # Official archive is hash-pinned; preserve its shared-library aliases.
            base=dest.resolve()
            for member in t.getmembers():
                pieces=Path(member.name).parts
                if len(pieces)<2:continue
                member.name=str(Path(*pieces[1:]))
                target=(dest/member.name).resolve()
                if not target.is_relative_to(base): raise RuntimeError("Unsafe archive path")
                if member.issym() or member.islnk():
                    if Path(member.linkname).is_absolute() or ".." in Path(member.linkname).parts:raise RuntimeError("Unsafe archive link")
                t.extract(member,dest,filter="data")
    print("Asset setup complete; start dashboard/server.py.",flush=True)
if __name__=="__main__":setup()
