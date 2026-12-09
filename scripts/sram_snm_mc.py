"""Monte Carlo (local mismatch) read/hold SNM of a SKY130 6T cell.

Uses the SKY130 mismatch corners (tt_mm, sf_mm, ...): every transistor gets its own random
threshold/oxide/offset shift scaled by 1/sqrt(W*L), as defined by SkyWater.

Per Monte Carlo sample, the two half-cells (A and B) are simulated with independent devices:
    inverter A: input QB = x, output Q  = fA(x)
    inverter B: input Q  = y, output QB = fB(y)
The butterfly is (x, fA(x)) together with (fB(y), y). The SNM of each eye is found by the same
45-degree rotation as sram_snm.py. The value is SIGNED: a negative SNM means that eye has closed
(the cell has lost a stable state), so failures stay in the distribution instead of being clipped
to zero.

ngspice reloads the model parameters with `mc_source` for each sample, so one ngspice process
runs all samples of one condition. `setseed` makes a run repeatable on the same ngspice build.

Each condition's samples are saved as soon as it finishes. Rerunning the same command reuses saved
conditions and retries only missing or failed ones. Each ngspice process can grow to ~1.7 GB with
200 samples; on a VM with 4 GB use --jobs 1.

Usage (Ubuntu):
    python3 scripts/sram_snm_mc.py --pdk $PDK --ngspice ngspice --out results/mc \\
        --corners tt sf --temps -40 27 125 --vdds 1.8 1.0 0.8 0.6 --samples 200
"""
import argparse
import csv
import itertools
import math
import os
import subprocess
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STEP = 0.002  # V


def deck(pdk, corner, temp, mode, vdd, n, seed, wpu, wpd, wax, l):
    vwl = vdd if mode == "read" else 0.0
    half = ""
    for h in "AB":
        half += f"""XPU{h} o{h} in vdd vdd sky130_fd_pr__pfet_01v8 W={wpu} L={l}
XPD{h} o{h} in 0 0 sky130_fd_pr__nfet_01v8 W={wpd} L={l}
XAX{h} bl wl o{h} 0 sky130_fd_pr__nfet_01v8 W={wax} L={l}
"""
    return f"""* 6T Monte Carlo {mode} {corner}_mm {temp}C VDD={vdd}
.lib "{pdk}/libs.tech/ngspice/sky130.lib.spice" {corner}_mm
.temp {temp}
.option abstol=1e-15 gmin=1e-15
VDD vdd 0 {vdd}
VIN in 0 0
VWL wl 0 {vwl}
VBL bl 0 {vdd}
{half}
.control
set appendwrite
setseed {seed}
let k = 0
dowhile k < {n}
  if k > 0
    mc_source
  end
  dc VIN 0 {vdd} {STEP}
  wrdata out.txt v(oA) v(oB)
  let k = k + 1
end
.endc
.end
"""


def signed_snm(x, ya, yb):
    """Signed SNM (V) of the butterfly (x, ya(x)) and (yb(t), t)."""
    s2 = math.sqrt(2.0)
    u1, v1 = (x - ya) / s2, (x + ya) / s2      # curve 1: (x, fA(x))
    u2, v2 = (yb - x) / s2, (yb + x) / s2      # curve 2: (fB(t), t)
    o1, o2 = np.argsort(u1), np.argsort(u2)
    u1, v1, u2, v2 = u1[o1], v1[o1], u2[o2], v2[o2]
    lo, hi = max(u1.min(), u2.min()), min(u1.max(), u2.max())
    u = np.linspace(lo, hi, 4001)
    gap = np.interp(u, u1, v1) - np.interp(u, u2, v2)
    left, right = gap[u < 0], gap[u > 0]
    a = left.max() / s2      # upper-left eye
    b = (-right).max() / s2  # lower-right eye
    return a, b, min(a, b)


def stats(a, corner, temp, mode, vdd, seed, snm):
    mu, sd = float(snm.mean()), float(snm.std(ddof=1))
    return dict(mode=mode, corner=corner, temp_C=temp, vdd_V=vdd, samples=len(snm), seed=seed,
                mean_mV=round(mu, 2), sigma_mV=round(sd, 2), min_mV=round(float(snm.min()), 2),
                mu_over_sigma=round(mu / sd, 2) if sd > 0 else float("nan"),
                fails=int((snm <= 0).sum()), status="ok")


def run_condition(a, corner, temp, mode, vdd):
    seed = (1000 + zlib.crc32(f"{corner}|{temp}|{mode}|{vdd}".encode()) % 100000
            if a.seed is None else a.seed)
    sample_file = a.out / "samples" / f"{mode}_{corner}_{temp}_{vdd}.txt"
    # Resume: a condition whose samples were already saved is not simulated again.
    if sample_file.exists():
        snm = np.atleast_1d(np.loadtxt(sample_file))
        if len(snm) == a.samples:
            print(f"reusing {sample_file.name}", flush=True)
            return stats(a, corner, temp, mode, vdd, seed, snm)
    try:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".spiceinit").write_text(
                (Path(a.pdk) / "libs.tech/ngspice/spinit").read_text())
            (Path(d) / "t.cir").write_text(
                deck(a.pdk, corner, temp, mode, vdd, a.samples, seed, a.wpu, a.wpd, a.wax, a.l))
            r = subprocess.run([a.ngspice, "-b", "t.cir"], cwd=d, capture_output=True,
                               text=True, timeout=36000)
            out = Path(d) / "out.txt"
            if r.returncode or not out.exists():
                raise RuntimeError(f"ngspice exit code {r.returncode}: {(r.stdout + r.stderr)[-300:]}")
            data = np.loadtxt(out)
        npts = int(round(vdd / STEP)) + 1
        if data.shape[0] != npts * a.samples:
            raise RuntimeError(f"expected {npts * a.samples} rows, got {data.shape[0]}")
        blocks = data.reshape(a.samples, npts, data.shape[1])
        # wrdata writes "x v(oA) x v(oB)"
        snm = np.array([signed_snm(b[:, 0], b[:, 1], b[:, 3])[2] for b in blocks]) * 1000.0
    except Exception as e:  # keep the other conditions; report this one as failed
        print(f"FAILED {mode} {corner} {temp} {vdd}: {e}", flush=True)
        return dict(mode=mode, corner=corner, temp_C=temp, vdd_V=vdd, samples=0, seed=seed,
                    mean_mV="", sigma_mV="", min_mV="", mu_over_sigma="", fails="",
                    status=f"failed: {str(e)[:120]}")
    np.savetxt(sample_file, snm, fmt="%.3f",
               header=f"signed SNM in mV, {a.samples} samples, seed {seed}")
    print(f"done {sample_file.name}", flush=True)
    return stats(a, corner, temp, mode, vdd, seed, snm)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--out", type=Path, default=Path("results/mc"))
    ap.add_argument("--corners", nargs="+", default=["tt", "sf"])
    ap.add_argument("--temps", nargs="+", type=float, default=[-40, 27, 125])
    ap.add_argument("--vdds", nargs="+", type=float, default=[1.8, 1.0, 0.8, 0.6])
    ap.add_argument("--modes", nargs="+", default=["read"])
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None, help="fixed seed for every condition")
    ap.add_argument("--wpu", type=float, default=0.42)
    ap.add_argument("--wpd", type=float, default=0.84)
    ap.add_argument("--wax", type=float, default=0.42)
    ap.add_argument("--l", type=float, default=0.15)
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    (a.out / "samples").mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(a.corners, a.temps, a.modes, a.vdds))
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda j: run_condition(a, *j), jobs))
    name = f"mc{('_' + a.tag) if a.tag else ''}.csv"
    with (a.out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    bad = sum(r["status"] != "ok" for r in rows)
    print(f"wrote {a.out / name} ({len(rows)} conditions, {bad} failed)")
    if bad:
        print("Rerun the same command to retry only the failed conditions (finished ones are reused).")
        print("If ngspice ran out of memory, add --jobs 1.")


if __name__ == "__main__":
    main()
