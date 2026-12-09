"""Current per micron vs transistor width for SKY130 nfet_01v8 / pfet_01v8 at L = 0.15 um.

SKY130 models are binned in width. This sweeps W finely at one corner, temperature and bias and
prints |Id|/W, so jumps between bins are visible. Use it to pick widths where the model is smooth
before running any sizing study.

Usage (Ubuntu):
    python3 scripts/width_bins.py --pdk $PDK --ngspice ngspice --corner sf --temp -40 --v 0.6 --out results/bins
"""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def sweep(pdk, ngspice, corner, temp, v, ws):
    lines = ["* width bins", f'.lib "{pdk}/libs.tech/ngspice/sky130.lib.spice" {corner}',
             f".temp {temp}", f"VGN gn 0 {v}", f"VGP gp 0 {-v}"]
    for i, w in enumerate(ws):
        lines += [f"VDN{i} dn{i} 0 {v}", f"XN{i} dn{i} gn 0 0 sky130_fd_pr__nfet_01v8 W={w} L=0.15",
                  f"VDP{i} dp{i} 0 {-v}", f"XP{i} dp{i} gp 0 0 sky130_fd_pr__pfet_01v8 W={w} L=0.15"]
    lines += [".control", "op"]
    lines += [f"print abs(i(VDN{i})) abs(i(VDP{i}))" for i in range(len(ws))]
    lines += [".endc", ".end"]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / ".spiceinit").write_text((Path(pdk) / "libs.tech/ngspice/spinit").read_text())
        (Path(d) / "t.cir").write_text("\n".join(lines))
        r = subprocess.run([ngspice, "-b", "t.cir"], cwd=d, capture_output=True, text=True, timeout=600)
    vals = [float(l.split("=")[1]) for l in r.stdout.splitlines() if l.strip().startswith("abs(") and "=" in l]
    if len(vals) != 2 * len(ws):
        raise RuntimeError(f"ngspice output not understood\n{r.stdout[-800:]}{r.stderr[-800:]}")
    return vals[0::2], vals[1::2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--corner", default="sf")
    ap.add_argument("--temp", type=float, default=-40)
    ap.add_argument("--v", type=float, default=0.6, help="|Vgs| = |Vds| in volts")
    ap.add_argument("--out", type=Path, default=Path("results/bins"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ws = [round(w, 3) for w in np.arange(0.42, 1.401, 0.01)]
    n, p = sweep(a.pdk, a.ngspice, a.corner, a.temp, a.v, ws)
    path = a.out / f"bins_{a.corner}_{a.temp:g}C_{a.v:g}V.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["W_um", "nfet_I_per_W_nA_um", "pfet_I_per_W_nA_um"])
        for wi, ni, pi in zip(ws, n, p):
            w.writerow([wi, f"{ni / wi * 1e9:.5g}", f"{pi / wi * 1e9:.5g}"])
    print(f"wrote {path} ({len(ws)} widths)")


if __name__ == "__main__":
    main()
