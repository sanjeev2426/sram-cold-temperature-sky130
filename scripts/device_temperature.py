"""Temperature behaviour of SKY130 1.8 V MOSFET models across process corners.

For each corner and temperature this extracts, with ngspice:
  * Vth  - constant-current threshold at |Vds| = 50 mV (I = 100 nA * W/L)
  * SS   - subthreshold swing, mV/decade, around 1 nA * W/L
  * Ion  - |Id| at |Vgs| = |Vds| = 1.8 V
  * Ioff - |Id| at Vgs = 0, |Vds| = 1.8 V

Usage (Ubuntu):
    python3 scripts/device_temperature.py --pdk $PDK_ROOT/sky130A --ngspice ngspice --out results/devices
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
TEMPS = [-40, -20, 0, 27, 85, 125]
DEVICES = {
    "nfet_01v8": dict(cell="sky130_fd_pr__nfet_01v8", sign=1),
    "pfet_01v8": dict(cell="sky130_fd_pr__pfet_01v8", sign=-1),
}
W, L = 1.0, 0.15  # um
VDD = 1.8


def deck(pdk, corner, temp, cell, sign, vds):
    s = sign
    return f"""* {cell} {corner} {temp}C Vds={vds}
.lib "{pdk}/libs.tech/ngspice/sky130.lib.spice" {corner}
.temp {temp}
.option scale=1e-6 abstol=1e-15 gmin=1e-15
XM1 d g 0 b {cell} W={W} L={L}
VD d 0 {s * vds}
VG g 0 0
VB b 0 0
.control
dc VG 0 {s * VDD} {s * 0.002}
let id = abs(i(VD))
wrdata out.txt id
.endc
.end
"""


def sweep(pdk, ngspice, corner, temp, name, vds):
    cfg = DEVICES[name]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / ".spiceinit").write_text(
            (Path(pdk) / "libs.tech/ngspice/spinit").read_text())
        (Path(d) / "t.cir").write_text(deck(pdk, corner, temp, cfg["cell"], cfg["sign"], vds))
        r = subprocess.run([ngspice, "-b", "t.cir"], cwd=d, capture_output=True, text=True, timeout=300)
        out = Path(d) / "out.txt"
        if r.returncode or not out.exists():
            raise RuntimeError(f"{name} {corner} {temp}: ngspice failed\n{r.stderr[-800:]}")
        data = np.loadtxt(out)
    vg, idd = np.abs(data[:, 0]), data[:, 1]
    return vg, idd


def metrics(pdk, ngspice, corner, temp, name):
    vg_lin, id_lin = sweep(pdk, ngspice, corner, temp, name, 0.05)
    vg_sat, id_sat = sweep(pdk, ngspice, corner, temp, name, VDD)
    icrit = 100e-9 * W / L
    vth = float(np.interp(np.log10(icrit), np.log10(id_lin), vg_lin))
    isub = 1e-9 * W / L
    mask = (id_lin > isub / 10) & (id_lin < isub * 10)
    slope = np.polyfit(np.log10(id_lin[mask]), vg_lin[mask], 1)[0] if mask.sum() > 3 else float("nan")
    return dict(device=name, corner=corner, temp_C=temp, vth_V=round(vth, 5),
                ss_mV_dec=round(1000 * slope, 2), ion_uA=round(id_sat[-1] * 1e6, 3),
                ioff_pA=round(id_sat[0] * 1e12, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True, help="path to sky130A")
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--out", type=Path, default=Path("results/devices"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(DEVICES, CORNERS, TEMPS))
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda j: metrics(a.pdk, a.ngspice, j[1], j[2], j[0]), jobs))
    path = a.out / "device_temperature.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
