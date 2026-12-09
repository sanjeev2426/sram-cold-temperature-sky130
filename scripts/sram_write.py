"""Write margin of a SKY130 6T cell: bitline-sweep write trip point (WTP).

Full 6T cell, WL = VDD, BLB = VDD, cell initially stores Q = 1 (set with .nodeset).
BL is swept from VDD down to 0 V in 1 mV steps (DC sweep, each point starts from the previous
solution, so the cell stays on the Q = 1 branch until it flips). The write trip point is the BL
voltage at which V(Q) crosses V(QB).

  * Higher WTP = easier to write (the cell flips while BL is still high).
  * WTP = 0 means the cell could not be written even with BL at 0 V (write failure).

Usage (Ubuntu):
    python3 scripts/sram_write.py --pdk $PDK --ngspice ngspice --out results/write
"""
import argparse
import csv
import itertools
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CORNERS = ["tt", "ss", "ff", "sf", "fs"]
TEMPS = [-40, 27, 125]
VDDS = [1.8, 1.2, 1.0, 0.8, 0.6]
STEP = 0.001


def deck(pdk, corner, temp, vdd, wpu, wpd, wax, l):
    return f"""* 6T write trip point {corner} {temp}C VDD={vdd}
.lib "{pdk}/libs.tech/ngspice/sky130.lib.spice" {corner}
.temp {temp}
.option abstol=1e-15 gmin=1e-15
VDD vdd 0 {vdd}
VWL wl 0 {vdd}
VBL bl 0 {vdd}
VBLB blb 0 {vdd}
XPUQ  q  qb vdd vdd sky130_fd_pr__pfet_01v8 W={wpu} L={l}
XPDQ  q  qb 0   0   sky130_fd_pr__nfet_01v8 W={wpd} L={l}
XPUQB qb q  vdd vdd sky130_fd_pr__pfet_01v8 W={wpu} L={l}
XPDQB qb q  0   0   sky130_fd_pr__nfet_01v8 W={wpd} L={l}
XAXQ  bl  wl q  0 sky130_fd_pr__nfet_01v8 W={wax} L={l}
XAXQB blb wl qb 0 sky130_fd_pr__nfet_01v8 W={wax} L={l}
.nodeset v(q)={vdd} v(qb)=0
.control
dc VBL {vdd} 0 -{STEP}
wrdata out.txt v(q) v(qb)
.endc
.end
"""


def wtp(a, corner, temp, vdd):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / ".spiceinit").write_text(
            (Path(a.pdk) / "libs.tech/ngspice/spinit").read_text())
        (Path(d) / "t.cir").write_text(deck(a.pdk, corner, temp, vdd, a.wpu, a.wpd, a.wax, a.l))
        r = subprocess.run([a.ngspice, "-b", "t.cir"], cwd=d, capture_output=True, text=True,
                           timeout=600)
        out = Path(d) / "out.txt"
        if r.returncode or not out.exists():
            raise RuntimeError(f"{corner} {temp} {vdd}: ngspice failed\n{r.stdout[-600:]}{r.stderr[-600:]}")
        data = np.loadtxt(out)
    vbl, q, qb = data[:, 0], data[:, 1], data[:, 3]
    if not q[0] > qb[0]:
        raise RuntimeError(f"{corner} {temp} {vdd}: cell did not start in the Q=1 state")
    flipped = np.nonzero(q <= qb)[0]
    if flipped.size == 0:
        return 0.0
    i = flipped[0]
    # interpolate the BL value where q - qb crosses zero
    d0, d1 = q[i - 1] - qb[i - 1], q[i] - qb[i]
    return float(vbl[i - 1] + (vbl[i] - vbl[i - 1]) * d0 / (d0 - d1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--out", type=Path, default=Path("results/write"))
    ap.add_argument("--corners", nargs="+", default=CORNERS)
    ap.add_argument("--temps", nargs="+", type=float, default=TEMPS)
    ap.add_argument("--vdds", nargs="+", type=float, default=VDDS)
    ap.add_argument("--wpu", type=float, default=0.42)
    ap.add_argument("--wpd", type=float, default=0.84)
    ap.add_argument("--wax", type=float, default=0.42)
    ap.add_argument("--l", type=float, default=0.15)
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(a.corners, a.temps, a.vdds))
    with ThreadPoolExecutor(a.jobs) as ex:
        vals = list(ex.map(lambda j: wtp(a, *j), jobs))
    rows = [dict(corner=c, temp_C=t, vdd_V=v, wpu=a.wpu, wpd=a.wpd, wax=a.wax, l=a.l,
                 wtp_mV=round(1000 * w, 2), wtp_frac_vdd=round(w / v, 4))
            for (c, t, v), w in zip(jobs, vals)]
    name = f"write{('_' + a.tag) if a.tag else ''}.csv"
    with (a.out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out / name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
