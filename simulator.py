"""Analytical, dependency-free accelerator model. Not measured hardware performance."""
from __future__ import annotations
import argparse
import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workload:
    parameters: int = 5_000_000_000
    tokens: int = 2048
    hidden: int = 3072
    layers: int = 30
    steps: int = 30
    weight_bits: int = 16
    activation_bytes: int = 2
    live_activation_buffers: int = 8
    heads: int = 24
    attention_tile: int = 128
    output_bytes: int = 10_000_000
    def __post_init__(self):
        for k, v in dataclasses.asdict(self).items():
            if not isinstance(v, int) or v <= 0:
                raise ValueError(f"{k} must be a positive integer")
        if self.weight_bits not in (4, 8, 16, 32):
            raise ValueError("weight_bits must be 4, 8, 16 or 32")
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")


@dataclass(frozen=True)
class Device:
    name: str = "hypothetical USB accelerator"
    memory_gb: float = 8
    memory_gbps: float = 40
    usb_gbps: float = 0.8  # effective GB/s, not nominal Gbit/s
    compute_tops: float = 20
    compute_utilization: float = 0.5
    power_w: float = 12
    def __post_init__(self):
        for k, v in dataclasses.asdict(self).items():
            if k != "name" and (not math.isfinite(v) or v <= 0):
                raise ValueError(f"{k} must be finite and positive")
        if self.compute_utilization > 1:
            raise ValueError("compute_utilization must not exceed 1")


def simulate(w: Workload, d: Device, *, attention: str = "tiled", transfer: str = "resident") -> dict:
    """Optimistic lower-bound estimate; no model-specific compiler or timings."""
    if attention not in ("dense", "tiled") or transfer not in ("resident", "stream"):
        raise ValueError("unknown attention/transfer mode")
    weights = math.ceil(w.parameters * w.weight_bits / 8)
    activations = w.tokens * w.hidden * w.activation_bytes * w.live_activation_buffers
    # Scores for one layer only, not all layers. Tiled workspace is a simplified proxy.
    scores = w.heads * w.tokens * (w.tokens if attention == "dense" else min(w.attention_tile, w.tokens)) * w.activation_bytes
    workspace = activations + scores
    # Dense weights use at least one read per step. Streaming assumes equal layers
    # and no persistent caching, rather than claiming any actual accelerator support.
    block = weights if transfer == "resident" else math.ceil(weights / w.layers)
    peak_bytes = block + workspace
    fits = peak_bytes <= d.memory_gb * 1e9
    ops = (2 * w.parameters * w.tokens + 4 * w.layers * w.tokens**2 * w.hidden) * w.steps
    local_reads = weights * w.steps
    host_bytes = weights * (1 if transfer == "resident" else w.steps) + w.output_bytes
    compute_s = ops / (d.compute_tops * 1e12 * d.compute_utilization)
    dram_s = local_reads / (d.memory_gbps * 1e9)
    usb_s = host_bytes / (d.usb_gbps * 1e9)
    # Fully overlapped compute/local/host transfer is an optimistic theoretical floor.
    lower = max(compute_s, dram_s, usb_s) if fits else None
    serial = compute_s + dram_s + usb_s if fits else None
    return dict(attention=attention, transfer=transfer, fits= fits,
                weights_gb=weights/1e9, workspace_gb=workspace/1e9,
                peak_gb=peak_bytes/1e9, host_transfer_gb=host_bytes/1e9,
                compute_seconds=compute_s, local_memory_seconds=dram_s,
                usb_seconds=usb_s, optimistic_time_floor_seconds=lower,
                serial_model_seconds=serial, nominal_floor_energy_j=None if lower is None else lower*d.power_w,
                bottleneck=max({"compute":compute_s,"local_memory":dram_s,"usb":usb_s}, key={"compute":compute_s,"local_memory":dram_s,"usb":usb_s}.get),
                evidence="analytical estimate only; not a real video inference, quality or power measurement")


def run() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    c = json.loads(args.config.read_text()) if args.config else {}
    dev = Device(**c.get("device", {}))
    w0 = Workload(**c.get("workload", {}))
    cases = []
    for bits in (16, 8, 4):
        w = dataclasses.replace(w0, weight_bits=bits)
        for attention in ("dense", "tiled"):
            for transfer in ("resident", "stream"):
                cases.append({"weight_bits":bits, **simulate(w,dev,attention=attention,transfer=transfer)})
    result = {"workload":dataclasses.asdict(w0),"device":dataclasses.asdict(dev),"cases":cases,
              "warning":"All device and workload parameters are assumptions, no checkpoints downloaded, no rendering or quality evaluation performed."}
    payload = json.dumps(result,indent=2)
    if args.output:
        args.output.write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    run()
