"""Read/write sizing trade-off of a SKY130 6T cell at the two opposite worst corners.

At low VDD the worst read corner is sf at -40 C (weak, cold pFET) and the worst write corner is
fs at 125 C (strong, hot pFET; weak access nFET). For each sizing this script computes, over VDD:
  * read SNM at sf, -40 C          (same method as sram_snm.py)
  * write trip point at fs, 125 C  (same method as sram_write.py)
and the lowest VDD at which both exceed a margin (default 10 % of VDD, nominal models, no mismatch).

Only bin-safe widths are used (see width_bins.py).

Usage (Ubuntu):
    python3 scripts/sram_tradeoff.py --pdk $PDK --ngspice ngspice --out results/tradeoff
"""
import argparse
import csv
import itertools
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sram_snm import snm_from_vtc, vtc  # noqa: E402
import sram_write  # noqa: E402

WPUS = [0.42, 0.84, 1.0]
WPDS = [0.84, 1.26]
WAXS = [0.42, 0.74]
VDDS = [1.8, 1.2, 1.0, 0.8, 0.6]
READ_CORNER, READ_T = "sf", -40
WRITE_CORNER, WRITE_T = "fs", 125


def job(a, kind, wpu, wpd, wax, vdd):
    f = a.out / "points" / f"{kind}_wpu{wpu}_wpd{wpd}_wax{wax}_vdd{vdd}.txt"
    if f.exists():
        return float(f.read_text())
    if kind == "read":
        x, y = vtc(a.pdk, a.ngspice, READ_CORNER, READ_T, "read", vdd, (wpu, wpd, wax, a.l),
                   timeout=a.timeout)
        val = 1000 * snm_from_vtc(x, y)[2]
    else:
        w = types.SimpleNamespace(pdk=a.pdk, ngspice=a.ngspice, wpu=wpu, wpd=wpd, wax=wax, l=a.l)
        val = 1000 * sram_write.wtp(w, WRITE_CORNER, WRITE_T, vdd)
    f.write_text(f"{val:.6f}")
    return val


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--out", type=Path, default=Path("results/tradeoff"))
    ap.add_argument("--l", type=float, default=0.15)
    ap.add_argument("--margin", type=float, default=0.10, help="required margin as a fraction of VDD")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    (a.out / "points").mkdir(parents=True, exist_ok=True)
    sizes = list(itertools.product(WPUS, WPDS, WAXS))
    jobs = [(k, *s, v) for s in sizes for v in VDDS for k in ("read", "write")]
    with ThreadPoolExecutor(a.jobs) as ex:
        vals = dict(zip(jobs, ex.map(lambda j: job(a, *j), jobs)))
    rows = []
    for wpu, wpd, wax in sizes:
        ok_vdds = []
        for v in VDDS:
            r, w = vals[("read", wpu, wpd, wax, v)], vals[("write", wpu, wpd, wax, v)]
            ok = r >= a.margin * 1000 * v and w >= a.margin * 1000 * v
            if ok:
                ok_vdds.append(v)
            rows.append(dict(wpu=wpu, wpd=wpd, wax=wax, vdd_V=v, read_snm_sf_m40_mV=round(r, 2),
                             wtp_fs_125_mV=round(w, 2), both_ok=int(ok), vmin_V=""))
        vmin = min(ok_vdds) if ok_vdds else ""
        for r in rows[-len(VDDS):]:
            r["vmin_V"] = vmin
    path = a.out / "tradeoff.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
