"""Generate a four-slide, private funding demo briefing from recorded JSON.
Uses reportlab; does not generate new benchmark results or upload anything.
"""
import argparse,json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
BG="#0C1626"; FG="#F1F5FA"; SECOND="#B4C1D1"; TEAL="#65E1C1"; GOLD="#F5C67A"; PANEL="#17263A"
def text(c,x,y,s,size=14,color=FG,font="Helvetica"):
    c.setFillColor(HexColor(color)); c.setFont(font,size); c.drawString(x,y,s)
def wrapped(c,x,y,s,width,size=16,color=SECOND,leading=None):
    leading=leading or size*1.35
    for line in simpleSplit(s,"Helvetica",size,width):
        text(c,x,y,line,size,color); y-=leading
    return y
def rect(c,x,y,w,h,color,rad=12):
    c.setFillColor(HexColor(color));c.roundRect(x,y,w,h,rad,stroke=0,fill=1)
def page(c,num,label):
    c.setFillColor(HexColor(BG));c.rect(0,0,W,H,fill=1,stroke=0)
    text(c,48,500,"VEGACORE",16,TEAL,"Helvetica-Bold")
    text(c,186,500,"/  " + label,13,SECOND)
    c.setStrokeColor(HexColor("#304057"));c.line(48,487,912,487)
    text(c,48,23,"STAGE 4  |  RESEARCH PROTOTYPE  |  26 DEC 2026",10,SECOND)
    text(c,875,23,f"{num:02d} / 04",10,SECOND)
def title(c,s): text(c,48,440,s,32,FG,"Helvetica-Bold")
def metric(c,x,label,val,note):
    rect(c,x,260,273,137,PANEL)
    text(c,x+20,370,label,12,SECOND,"Helvetica-Bold")
    text(c,x+20,315,val,36,TEAL,"Helvetica-Bold")
    wrapped(c,x+20,286,note,235,12)
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=json.loads((ROOT/"benchmarks/stage4-results.json").read_text())
    rr=json.loads((ROOT/"benchmarks/stage4-repeat.json").read_text())
    d=json.loads((ROOT/"benchmarks/live-demo-results.json").read_text())
    s=r["scores"]; rep=rr["scores"]; m=r["modes"]; f,q,v=(m[k] for k in ("fp32","native_q8","vegacore_lazy_q8"))
    assert s["pass"] and rep["pass"] and d["identical_generated_bytes"]
    c=canvas.Canvas(str(a.output),pagesize=(W,H));c.setTitle("VegaCore | Stage 4 funding demo briefing")
    page(c,1,"The opportunity")
    title(c,"Less memory. Same model output.")
    metric(c,48,"MEASURED PEAK RAM",f'{s["rss_reduction_vs_native_q8"]:.1%} less',"vs stock native INT8, fixed model and corpus")
    metric(c,343,"MODEL OUTPUT","768 / 768","Bit-for-bit identical logits vs stock INT8")
    metric(c,638,"MODEL FILE",f'{s["file_reduction_vs_fp32"]:.1%} less',"vs FP32, from existing Q8 quantization")
    wrapped(c,48,215,"Problem: useful generative models need more memory and compute than an ordinary laptop can afford.",844,19,FG)
    wrapped(c,48,154,"Our hypothesis: avoid unnecessary expansion and movement of model data. A small software experiment now demonstrates an actual memory reduction, rather than only a simulator estimate.",844,17)
    wrapped(c,48,82,"Scope: English text research model (42M), cloud CPU. No chip, video generation, energy or USB claims.",844,12,GOLD)
    c.showPage()
    page(c,2,"Measured evidence")
    title(c,"A 62.5 MiB copy removed")
    text(c,48,393,"Process peak resident memory (MiB)  |  same CPU, same 768 targets",16,SECOND)
    maxmb=f["peak_rss_kib"]/1024
    for y,key,color in [(334,"fp32","#8493A6"),(263,"native_q8","#93A9BD"),(192,"vegacore_lazy_q8",TEAL)]:
        item=m[key];mb=item["peak_rss_kib"]/1024
        label={"fp32":"FP32 reference","native_q8":"Stock native INT8","vegacore_lazy_q8":"VegaCore lazy INT8"}[key]
        text(c,48,y+8,label,15,FG,"Helvetica-Bold")
        rect(c,270,y,490*mb/maxmb,25,color,5)
        text(c,785,y+5,f"{mb:.1f} MiB",18,FG,"Helvetica-Bold")
    wrapped(c,48,130,f'Reverse-order replication: {rep["rss_reduction"]:.1%} less RAM and identical logits. Forward-only speed: {s["speed_ratio_vs_native_q8"]:.2f}x in the first run, {rep["speed_ratio"]:.2f}x in reverse order. Speed is host- and workload-dependent, not a device claim.',850,16)
    text(c,48,58,"Measured in each process using Linux VmHWM. Thresholds and raw hashes are in the repository.",12,SECOND)
    c.showPage()
    page(c,3,"Live demo")
    title(c,"One prompt. Two real executions.")
    rect(c,48,310,864,88,PANEL)
    text(c,67,376,"DEMO PROMPT  |  deterministic greedy decoding",12,TEAL,"Helvetica-Bold")
    wrapped(c,67,347,d["prompt"],814,17,FG)
    for x,mr in zip((48,490),d["modes"]):
        rect(c,x,150,420,140,PANEL)
        label="Stock native INT8" if mr["mode"]=="native_q8" else "VegaCore lazy INT8"
        text(c,x+20,260,label,18,FG,"Helvetica-Bold")
        text(c,x+20,211,f'{mr["peak_rss_kib"]/1024:.1f} MiB',33,TEAL,"Helvetica-Bold")
        text(c,x+20,175,"Measured peak process RAM",14,SECOND)
    wrapped(c,48,113,"Result: generated text bytes match exactly. Run benchmarks/live_demo.py with the pinned model/tokenizer and upstream source to repeat this live.",850,16)
    text(c,48,55,"This is a tiny text-generation demo, not a video model or hardware demonstration.",12,GOLD)
    c.showPage()
    page(c,4,"Why support the next milestone?")
    title(c,"Fund the next proof, not a fabrication promise.")
    for i,(head,body) in enumerate([
      ("1  Independent performance validation","Compare against mature optimized Q8 runtimes, then larger models; repeat on an ordinary laptop, record peak memory, quality, speed and energy."),
      ("2  Video workload evidence","Profile a public video-transformer model; test representative kernels and visual fidelity. Measure real host-link throughput, no extrapolated video claim."),
      ("3  One accelerator kernel prototype","Partner with a VLSI/FPGA lab. Demonstrate measured data-movement, power and performance advantage before considering broader hardware.")]):
        y=370-i*94
        text(c,48,y,head,20,TEAL,"Helvetica-Bold")
        wrapped(c,48,y-27,body,850,15)
    wrapped(c,48,83,"Ask: independent reviewer, lab access and milestone-based prototype support. Do not assume grant eligibility; review prior art, IP and employer permissions before application.",850,13,GOLD)
    text(c,48,48,"Evidence: github.com/vetukurishivavarma-eng/VegaCore  |  benchmarks/STAGE4.md",11,SECOND)
    c.showPage();c.save()
if __name__=="__main__":main()
