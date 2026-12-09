"""Make the Paper A figures from YOUR result files (no simulation is run here).

Usage (Ubuntu):
    python3 scripts/make_figures.py --results results --out figures
    # Fig. 3 at 0.6 V needs saved curves; make them once with:
    python3 scripts/sram_snm.py --pdk $PDK --ngspice ngspice --out results/snm06 \
        --vdd 0.6 --corners sf --temps -40 125 --modes read --save-curves

Writes figures/figN_*.png (300 dpi) and .pdf. A figure whose data is missing is skipped with a
message. Colours: temperatures use a cold-blue / grey / hot-orange diverging scale; corners use a
fixed categorical order; every series also has its own marker or line style so the figures read in
greyscale print.
"""
import argparse
import csv
import glob
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEMP_STYLE = {-40: dict(color="#257de0", marker="v", ls="-", label="−40 °C"),
              27: dict(color="#8a8a8a", marker="o", ls="--", label="27 °C"),
              125: dict(color="#f47230", marker="^", ls="-.", label="125 °C")}
CORNERS = ["tt", "ss", "ff", "sf", "fs"]
CORNER_STYLE = {c: dict(color=col, marker=m, ls=ls) for c, col, m, ls in zip(
    CORNERS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"],
    ["o", "s", "D", "v", "^"], ["-", "--", "-.", ":", (0, (5, 1, 1, 1))])}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 300,
})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


def fig2_devices(res, out):
    f = res / "devices" / "device_temperature.csv"
    if not f.exists():
        return print("skip Fig. 2: no", f)
    d = rows(f)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, dev, title in zip(axs, ["nfet_01v8", "pfet_01v8"], ["nFET (01v8)", "pFET (01v8)"]):
        for c in CORNERS:
            pts = sorted((float(r["temp_C"]), float(r["vth_V"])) for r in d
                         if r["device"] == dev and r["corner"] == c)
            ax.plot(*zip(*pts), label=c, **CORNER_STYLE[c])
        ax.set_title(f"{title}: |Vth| vs temperature")
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("|Vth| (V)")
    axs[1].legend(title="corner", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, out, "fig2_device_vth")


def butterfly(ax, f, style, label):
    x, y = np.loadtxt(f, unpack=True)
    ax.plot(x, y, color=style["color"], ls=style["ls"], lw=1.6, label=label)
    ax.plot(y, x, color=style["color"], ls=style["ls"], lw=1.6)


def fig3_butterflies(res, out):
    panels = [("1.8 V", res / "snm" / "curves"), ("0.6 V", res / "snm06" / "curves")]
    have = [(t, p) for t, p in panels
            if (p / "read_sf_-40.txt").exists() or (p / "read_sf_-40.0.txt").exists()]
    if not have:
        return print("skip Fig. 3: no saved read curves")
    fig, axs = plt.subplots(1, len(have), figsize=(3.4 * len(have), 3.3))
    axs = np.atleast_1d(axs)
    for ax, (title, p) in zip(axs, have):
        for t in (-40, 125):
            fp = p / f"read_sf_{t}.txt"
            if not fp.exists():
                fp = p / f"read_sf_{float(t)}.txt"
            if fp.exists():
                butterfly(ax, fp, TEMP_STYLE[t], TEMP_STYLE[t]["label"])
        ax.set_aspect("equal")
        ax.set_title(f"Read butterfly, sf corner, VDD = {title}")
        ax.set_xlabel("V(QB) (V)")
        ax.set_ylabel("V(Q) (V)")
        ax.legend(loc="upper right")
    if len(have) < 2:
        print("note: Fig. 3 has only the 1.8 V panel; run sram_snm.py for 0.6 V with --save-curves")
    save(fig, out, "fig3_read_butterflies")


def snm_by_vdd(res, mode="read"):
    data = {}
    files = [res / "snm" / "snm_baseline.csv"] + sorted(Path(res / "snm").glob("snm_vdd*.csv"))
    for f in files:
        if not f.exists():
            continue
        for r in rows(f):
            if r["mode"] == mode:
                data[(r["corner"], float(r["temp_C"]), float(r["vdd_V"]))] = float(r["snm_mV"])
    return data


def fig4_snm_vs_vdd(res, out):
    data = snm_by_vdd(res)
    if not data:
        return print("skip Fig. 4: no SNM CSVs")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, c in zip(axs, ["tt", "sf"]):
        for t in (-40, 27, 125):
            pts = sorted((v, s) for (cc, tt, v), s in data.items() if cc == c and tt == t)
            if pts:
                st = TEMP_STYLE[t]
                ax.plot(*zip(*pts), color=st["color"], marker=st["marker"], ls=st["ls"],
                        label=st["label"])
        ax.set_title(f"Read SNM vs supply, {c} corner")
        ax.set_xlabel("VDD (V)")
    axs[0].set_ylabel("Read SNM (mV)")
    axs[1].legend(loc="upper left")
    save(fig, out, "fig4_read_snm_vs_vdd")


def fig5_montecarlo(res, out):
    f = res / "mc" / "mc.csv"
    if not f.exists():
        return print("skip Fig. 5: no", f)
    d = rows(f)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axs[0]
    bins = np.arange(-60, 121, 5)
    for t in (125, 27, -40):
        fs = glob.glob(str(res / "mc" / "samples" / f"read_sf_{float(t)}_0.6.txt"))
        if fs:
            s = np.loadtxt(fs[0])
            st = TEMP_STYLE[t]
            ax.hist(s, bins=bins, histtype="step", lw=1.6, color=st["color"], ls=st["ls"],
                    label=f"{st['label']}  ({int((s <= 0).sum())}/{len(s)} fail)")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
    ax.set_title("Monte Carlo read SNM, sf, 0.6 V")
    ax.set_xlabel("Signed read SNM (mV)")
    ax.set_ylabel("Cells")
    ax.legend(loc="upper left", fontsize=7.5)
    ax = axs[1]
    for t in (-40, 27, 125):
        pts = sorted((float(r["vdd_V"]), float(r["mu_over_sigma"])) for r in d
                     if r["corner"] == "sf" and float(r["temp_C"]) == t and r["mu_over_sigma"])
        st = TEMP_STYLE[t]
        ax.plot(*zip(*pts), color=st["color"], marker=st["marker"], ls=st["ls"], label=st["label"])
    ax.axhline(6, color=INK2, lw=0.8, ls=":")
    ax.text(1.79, 6.4, "μ/σ = 6", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.set_title("Read SNM mean/sigma, sf corner")
    ax.set_xlabel("VDD (V)")
    ax.set_ylabel("μ/σ")
    ax.legend(loc="upper left")
    save(fig, out, "fig5_montecarlo")


def fig6_write(res, out):
    f = res / "write" / "write.csv"
    if not f.exists():
        return print("skip Fig. 6: no", f)
    d = rows(f)
    vdds = [1.8, 1.0, 0.6]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    for ax, v in zip(axs, vdds):
        for c in CORNERS:
            pts = sorted((float(r["temp_C"]), float(r["wtp_mV"])) for r in d
                         if r["corner"] == c and float(r["vdd_V"]) == v)
            ax.plot(*zip(*pts), label=c, **CORNER_STYLE[c])
        ax.set_title(f"VDD = {v} V")
        ax.set_xlabel("Temperature (°C)")
    axs[0].set_ylabel("Write trip point (mV)")
    fig.suptitle("Write trip point vs temperature (higher = easier to write; 0 = cannot be written)",
                 fontsize=9.5, y=1.02)
    axs[2].legend(title="corner", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, out, "fig6_write_trip_point")


def fig7_sizing(res, out):
    fs, ft = res / "sizing" / "sizing_sf.csv", res / "tradeoff" / "tradeoff.csv"
    if not fs.exists() and not ft.exists():
        return print("skip Fig. 7: no sizing/trade-off CSVs")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    if fs.exists():
        d = rows(fs)
        crs = sorted({float(r["CR"]) for r in d})
        for i, cr in enumerate(crs):
            pts = sorted({(float(r["PR"]), float(r["crossover_V"])) for r in d
                          if float(r["CR"]) == cr and r["crossover_V"]})
            st = CORNER_STYLE[CORNERS[i % 5]]
            axs[0].plot(*zip(*pts), color=st["color"], marker=st["marker"], ls=st["ls"],
                        label=f"CR = {cr:g}")
        axs[0].set_title("Crossover VDD (cold becomes worst), sf")
        axs[0].set_xlabel("Pull-up ratio PR = W_PU / W_AX")
        axs[0].set_ylabel("Crossover VDD (V)")
        axs[0].legend(loc="lower right")
    if ft.exists():
        d = [r for r in rows(ft) if float(r["vdd_V"]) == 1.0]
        ax = axs[1]
        ok = [r for r in d if float(r["wtp_fs_125_mV"]) > 0]
        bad = [r for r in d if float(r["wtp_fs_125_mV"]) <= 0]
        ax.plot([float(r["read_snm_sf_m40_mV"]) for r in ok], [float(r["wtp_fs_125_mV"]) for r in ok],
                "o", color="#257de0", mec="white", mew=1.0, ms=7, label="writable")
        ax.plot([float(r["read_snm_sf_m40_mV"]) for r in bad], [0.0] * len(bad), "X",
                color="#f47230", mec="white", mew=0.8, ms=8,
                label=f"cannot be written ({len(bad)} sizings)")
        for r in ok:
            x, y = float(r["read_snm_sf_m40_mV"]), float(r["wtp_fs_125_mV"])
            lab = f"{float(r['wpu']):g}/{float(r['wpd']):g}/{float(r['wax']):g}"
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(5, -3), fontsize=6.5,
                        color=INK2)
        ax.axvline(100, color=INK2, lw=0.8, ls=":")
        ax.axhline(100, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(-8, 112)
        ax.set_title("Read (sf, −40 °C) vs write (fs, 125 °C), 1.0 V")
        ax.set_xlabel("Read SNM (mV)")
        ax.set_ylabel("Write trip point (mV)")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=7)
        ax.text(0.03, 0.42, "dotted: 10 % of VDD\nlabels: PU/PD/AX (µm)", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color=INK2)
    save(fig, out, "fig7_sizing_tradeoff")


def fig8_bins(res, out):
    fs = sorted((res / "bins").glob("bins_*.csv"))
    if not fs:
        return print("skip Fig. 8: no bins CSVs")
    fig, axs = plt.subplots(1, len(fs), figsize=(3.6 * len(fs), 2.8))
    axs = np.atleast_1d(axs)
    for ax, f in zip(axs, fs):
        d = rows(f)
        w = [float(r["W_um"]) for r in d]
        ax.plot(w, [float(r["nfet_I_per_W_nA_um"]) / 1000 for r in d], color="#257de0", ls="-",
                lw=1.4, label="nFET")
        ax.plot(w, [float(r["pfet_I_per_W_nA_um"]) / 1000 for r in d], color="#f47230", ls="--",
                lw=1.4, label="pFET")
        vals = [float(r["nfet_I_per_W_nA_um"]) for r in d] + [float(r["pfet_I_per_W_nA_um"]) for r in d]
        if max(vals) / max(min(vals), 1e-30) > 20:
            ax.set_yscale("log")
        for ws in (0.42, 0.74, 0.84, 1.0, 1.26):
            ax.axvline(ws, color=GRID, lw=1.0, zorder=0)
        c, t, v = f.stem.replace("bins_", "").split("_")
        ax.set_title(f"{c}, {t.replace('C', ' °C').replace('-', '−')}, |Vgs| = |Vds| = {v.replace('V', ' V')}")
        ax.set_xlabel("Width W (µm), L = 0.15 µm")
        ax.set_ylabel("|Id| / W (µA/µm)")
    fig.subplots_adjust(wspace=0.35)
    axs[0].legend(loc="center")
    save(fig, out, "fig8_width_bins")


def fig9_old_vs_new(res, out):
    f = res / "old_pvt_snm_recheck.csv"
    if not f.exists():
        return print("skip Fig. 9: no", f)
    d = rows(f)
    o = np.array([float(r["old_calc_snm_mV"]) for r in d])
    n = np.array([float(r["corrected_mV"]) for r in d])
    bad = np.abs(o - n) > 5
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    lim = [0, max(n.max(), o.max()) * 1.05]
    ax.plot(lim, lim, color=GRID, lw=1.2, zorder=0)
    ax.plot(n[~bad], o[~bad], "o", color="#257de0", mec="white", mew=0.8, ms=6,
            label=f"agree ({(~bad).sum()})")
    ax.plot(n[bad], o[bad], "X", color="#f47230", mec="white", mew=0.8, ms=8,
            label=f"false 0 mV ({bad.sum()})")
    ax.set_xlabel("Corrected SNM (mV)")
    ax.set_ylabel("Original script SNM (mV)")
    ax.set_title("Re-analysis of 45 earlier SNM curves")
    ax.legend(loc="upper left")
    save(fig, out, "fig9_old_vs_corrected_snm")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    for fn in (fig2_devices, fig3_butterflies, fig4_snm_vs_vdd, fig5_montecarlo, fig6_write,
               fig7_sizing, fig8_bins, fig9_old_vs_new):
        fn(a.results, a.out)


if __name__ == "__main__":
    main()
