# VegaCore inference workbench (demo)
A real local evaluation dashboard. Not a physical chip; not a hosted API.
- **TinyStories 42M:** Stage 4 live native stock Q8 vs VegaCore lazy Q8, same weights and prompt, actual output parity, peak RSS, generation speed. Linux/WSL only (uses /proc and C compiler).
- **Qwen2.5-0.5B-Instruct:** real Q4/Q8 using pinned llama.cpp, an upstream baseline, not a new VegaCore optimization. Windows/Linux x64.
- **70B:** analytical preflight, hypothetical host/chip RAM, format, USB bandwidth and context. It never loads or downloads 70B weights. Every result, including blocked experiments, is stored in SQLite.

## Start
Install Python 3.10+ and use a drive with at least 2 GiB free (not the crowded C drive).
On Windows: 
```powershell
py -3 -m pip install psutil
py -3 dashboard/setup_assets.py
dashboard\Start-Windows.cmd
```
On Linux or WSL:
```sh
python -m pip install numpy
python dashboard/setup_assets.py
python dashboard/server.py
```
For only the small TinyStories demonstration on Linux, pass `--tiny-only` to setup. Model assets are downloaded from pinned official public sources, hashes checked, and never committed; no paid API. Qwen downloads are ~1.17 GB, TinyStories ~167 MB, plus runtime. The Windows setup is not yet physically tested. On Linux use Python 3.12+ for the setup's tar extraction filter, and a C compiler for Stage 4. On Windows use x64 and available free RAM >=2 GiB. Close other heavy apps beforehand.

Open http://127.0.0.1:8765. Select a model, type a prompt, and Run. TinyStories is text continuation, not an instruction assistant. Qwen is instruction-following but is small and may be wrong. Actual run times vary. History in results/dashboard.sqlite3 (local; no secrets, use synthetic prompts). Export JSON from the dashboard. Server binds only to loopback and permits one run at a time; no public deployment, no external connections during inference.

The 70B option is intentionally blocked safely: records the modeled RAM and transfer ceiling instead of hanging a laptop. Even if hypothetical resources fit, this does not prove hardware inference. The 70B format includes group quantization metadata, so it exceeds the idealized 35 GB raw 4-bit weights estimate. 
