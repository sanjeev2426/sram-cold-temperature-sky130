"""Does cell sizing move the voltage below which cold becomes the worst case for read SNM?

For each sizing (pull-down width WPD and pull-up width WPU, access width WAX fixed), this runs the
read SNM (same method as sram_snm.py) at -40 C and 125 C over a list of supply voltages, in one
corner (default sf, the worst one). It reports:
  * the read SNM at each point
  * delta = SNM(-40 C) - SNM(125 C); negative means cold is worse
  * the crossover VDD where delta changes sign (linear interpolation), if any

Cell ratio CR = WPD/WAX, pull-up ratio PR = WPU/WAX.

Usage (Ubuntu):
    python3 scripts/sram_sizing.py --pdk $PDK --ngspice ngspice --out results/sizing
"""
import argparse
import csv
import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sram_snm import snm_from_vtc, vtc  # noqa: E402

# Only widths where the SKY130 width bins join smoothly. SKY130 models are binned in width; the bin
# edges are the measured widths. At cold, near-threshold bias some edges jump strongly (pfet at
# 0.55 um, nfet at 0.64 um: up to 2x in current per um), and widths inside a bin can sit far from any
# measured device. These widths were checked to be continuous (within a few %) at sf, -40 C, 0.6 V.
WAX = 0.42
WPDS = [0.74, 0.84, 1.0, 1.26]    # CR = 1.76, 2.0, 2.38, 3.0
WPUS = [0.42, 0.84, 1.0]          # PR = 1.0, 2.0, 2.38
VDDS = [1.8, 1.2, 1.0, 0.8, 0.6]
TEMPS = [-40, 125]


def point(a, wpd, wpu, vdd, temp):
    # Each finished point is saved, so a rerun after an interruption skips it.
    f = a.out / "points" / f"{a.corner}_wpd{wpd}_wpu{wpu}_vdd{vdd}_t{temp}.txt"
    if f.exists():
        return float(f.read_text())
    x, y = vtc(a.pdk, a.ngspice, a.corner, temp, "read", vdd, (wpu, wpd, WAX, a.l),
               timeout=a.timeout)
    val = 1000 * snm_from_vtc(x, y)[2]
    f.write_text(f"{val:.6f}")
    return val


def crossover(vdds, deltas):
    pts = sorted(zip(vdds, deltas))
    for (v0, d0), (v1, d1) in zip(pts, pts[1:]):
        if d0 < 0 <= d1 or d0 >= 0 > d1:
            return round(v0 + (v1 - v0) * (0 - d0) / (d1 - d0), 3)
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--out", type=Path, default=Path("results/sizing"))
    ap.add_argument("--corner", default="sf")
    ap.add_argument("--l", type=float, default=0.15)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=int, default=1800, help="seconds allowed per ngspice run")
    a = ap.parse_args()
    (a.out / "points").mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(WPDS, WPUS, VDDS, TEMPS))
    with ThreadPoolExecutor(a.jobs) as ex:
        vals = dict(zip(jobs, ex.map(lambda j: point(a, *j), jobs)))
    rows = []
    for wpd, wpu in itertools.product(WPDS, WPUS):
        deltas = []
        for vdd in VDDS:
            cold, hot = vals[(wpd, wpu, vdd, -40)], vals[(wpd, wpu, vdd, 125)]
            deltas.append(cold - hot)
            rows.append(dict(corner=a.corner, wpd=wpd, wpu=wpu, wax=WAX, CR=round(wpd / WAX, 2),
                             PR=round(wpu / WAX, 2), vdd_V=vdd, snm_m40_mV=round(cold, 2),
                             snm_125_mV=round(hot, 2), delta_mV=round(cold - hot, 2),
                             crossover_V=""))
        cx = crossover(VDDS, deltas)
        for r in rows[-len(VDDS):]:
            r["crossover_V"] = cx
    path = a.out / f"sizing_{a.corner}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
