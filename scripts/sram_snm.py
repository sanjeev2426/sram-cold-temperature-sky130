"""Hold and read static noise margin of a SKY130 6T SRAM cell vs corner and temperature.

Method (Seevinck, List, Lohstroh, JSSC 1987):
  * One half-cell is simulated with ngspice: inverter (PU, PD) whose output node is
    also connected to the bitline through the access NMOS.
      hold : WL = 0,   BL = VDD
      read : WL = VDD, BL = VDD (bitline clamped at precharge, worst case)
  * The input is swept 0..VDD to get the transfer curve y = f(x).
  * The butterfly is f(x) together with its mirror x = f(y) (symmetric cell, no mismatch).
  * Both curves are rotated by 45 degrees. For each lobe, the largest embedded square has
    side = max(vertical gap between the rotated curves) / sqrt(2).
  * SNM = smaller of the two lobes. A negative value means the cell has lost one stable
    state (the butterfly has no second eye).

Device sizes are in microns WITHOUT a 'u' suffix, because the SKY130 library sets
.option scale=1e-6.

Usage (Ubuntu):
    python3 scripts/sram_snm.py --pdk $PDK_ROOT/sky130A --ngspice ngspice --out results/snm
    python3 scripts/sram_snm.py --pdk ... --wpu 0.42 --wpd 0.84 --wax 0.42 --l 0.15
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
STEP = 0.001  # V


def deck(pdk, corner, temp, mode, vdd, wpu, wpd, wax, l):
    vwl = vdd if mode == "read" else 0.0
    return f"""* 6T half-cell, {mode}, {corner}, {temp} C
.lib "{pdk}/libs.tech/ngspice/sky130.lib.spice" {corner}
.temp {temp}
.option abstol=1e-15 gmin=1e-15
VDD vdd 0 {vdd}
VIN in 0 0
VWL wl 0 {vwl}
VBL bl 0 {vdd}
XPU out in vdd vdd sky130_fd_pr__pfet_01v8 W={wpu} L={l}
XPD out in 0 0 sky130_fd_pr__nfet_01v8 W={wpd} L={l}
XAX bl wl out 0 sky130_fd_pr__nfet_01v8 W={wax} L={l}
.control
dc VIN 0 {vdd} {STEP}
wrdata out.txt v(out)
.endc
.end
"""


def vtc(pdk, ngspice, corner, temp, mode, vdd, sizes, timeout=1800):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / ".spiceinit").write_text(
            (Path(pdk) / "libs.tech/ngspice/spinit").read_text())
        (Path(d) / "t.cir").write_text(deck(pdk, corner, temp, mode, vdd, *sizes))
        r = subprocess.run([ngspice, "-b", "t.cir"], cwd=d, capture_output=True,
                           text=True, timeout=timeout)
        out = Path(d) / "out.txt"
        if r.returncode or not out.exists():
            raise RuntimeError(f"{mode} {corner} {temp}: ngspice failed\n{r.stdout[-600:]}{r.stderr[-600:]}")
        data = np.loadtxt(out)
    return data[:, 0], data[:, 1]


def snm_from_vtc(x, y):
    """Return (lobe_upper_left, lobe_lower_right, snm) in volts from y = f(x)."""
    # curve 1: (x, f(x)); curve 2 (mirror): (f(x), x)
    s2 = np.sqrt(2.0)
    u1, v1 = (x - y) / s2, (x + y) / s2
    u2, v2 = (y - x) / s2, (y + x) / s2
    o1, o2 = np.argsort(u1), np.argsort(u2)
    u1, v1, u2, v2 = u1[o1], v1[o1], u2[o2], v2[o2]
    lo, hi = max(u1.min(), u2.min()), min(u1.max(), u2.max())
    u = np.linspace(lo, hi, 4001)
    gap = np.interp(u, u1, v1) - np.interp(u, u2, v2)
    # Upper-left eye (u < 0): the transfer curve f is the upper boundary and its mirror the
    # lower one, so the eye height is max(gap). Lower-right eye (u > 0): the mirror is on top,
    # so the eye height is max(-gap). If an eye has closed, its value is <= 0.
    left = gap[u < 0]
    right = gap[u > 0]
    a = left.max() / s2 if left.size else float("nan")
    b = (-right).max() / s2 if right.size else float("nan")
    return a, b, min(a, b)


def one(args, corner, temp, mode):
    sizes = (args.wpu, args.wpd, args.wax, args.l)
    x, y = vtc(args.pdk, args.ngspice, corner, temp, mode, args.vdd, sizes)
    a, b, snm = snm_from_vtc(x, y)
    if args.save_curves:
        np.savetxt(args.out / "curves" / f"{mode}_{corner}_{temp}.txt",
                   np.column_stack([x, y]), header="vin vout", fmt="%.6f")
    return dict(mode=mode, corner=corner, temp_C=temp, vdd_V=args.vdd,
                wpu=args.wpu, wpd=args.wpd, wax=args.wax, l=args.l,
                lobe1_mV=round(1000 * a, 2), lobe2_mV=round(1000 * b, 2),
                snm_mV=round(1000 * snm, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--out", type=Path, default=Path("results/snm"))
    ap.add_argument("--vdd", type=float, default=1.8)
    ap.add_argument("--wpu", type=float, default=0.42)
    ap.add_argument("--wpd", type=float, default=0.84)
    ap.add_argument("--wax", type=float, default=0.42)
    ap.add_argument("--l", type=float, default=0.15)
    ap.add_argument("--corners", nargs="+", default=CORNERS)
    ap.add_argument("--temps", nargs="+", type=float, default=TEMPS)
    ap.add_argument("--modes", nargs="+", default=["hold", "read"])
    ap.add_argument("--tag", default="", help="suffix for the CSV name")
    ap.add_argument("--save-curves", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.save_curves:
        (a.out / "curves").mkdir(exist_ok=True)
    jobs = list(itertools.product(a.corners, a.temps, a.modes))
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda j: one(a, *j), jobs))
    name = f"snm{('_' + a.tag) if a.tag else ''}.csv"
    with (a.out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out / name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
