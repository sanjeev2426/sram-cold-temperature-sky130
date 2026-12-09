# Low-Temperature Behaviour of SKY130 Devices and 6T SRAM Stability

A simulation study of how SkyWater SKY130 1.8 V transistors and a 6T SRAM cell
behave from −40 °C to 125 °C across process corners and supply voltage, with
local-mismatch Monte Carlo, write margin, sizing and model width-bin checks.
All results use the open SKY130 models with ngspice.

> **Status: research in progress, unpublished.**

## Findings

1. **At nominal supply, cooling helps.** At 1.8 V the read SNM improves on
   cooling in every corner (TT: 387 mV at 125 °C → 439 mV at −40 °C).
2. **Below about 1.2 V the trend reverses in slow-PMOS corners.** In SS and SF,
   −40 °C becomes the worst case; it does not reverse in FF or FS. This follows
   the device data: the PMOS threshold rises faster than the NMOS threshold on
   cooling.
3. **Mismatch turns this into failures.** At SF, 0.6 V, 96 of 200 Monte Carlo
   cells lose a stable state at −40 °C, compared with 16 at 27 °C and none at
   125 °C.
4. **Write ability degrades with heat instead.** Write trip point is worst
   when hot in almost every corner, and FS cannot be written at 1.0 V or below.
5. **Sizing does not remove the cold crossover.** It moves the crossover
   between about 1.25 V and 1.46 V across the 12 sizings (higher pull-up ratio
   pushes it up).
6. **Width bins matter at cold, low voltage.** SKY130 model width bins cause
   current-per-µm jumps near threshold at −40 °C (PMOS at 0.55 µm, NMOS at
   0.64 µm), so only bin-safe widths are used.

## Key results

Read SNM (mV), cell PU/PD/AX = 0.42/0.84/0.42 µm, L = 0.15 µm:

| VDD | TT −40 °C | TT 125 °C | SF −40 °C | SF 125 °C |
|---|---:|---:|---:|---:|
| 1.8 V | 439 | 387 | 356 | 282 |
| 1.2 V | 284 | 294 | 196 | 204 |
| 1.0 V | 243 | 256 | 135 | 163 |
| 0.8 V | 212 | 219 | 73 | 116 |
| 0.6 V | 176 | 168 | 9 | 65 |

Monte Carlo read SNM at SF, 200 samples per point (signed; negative = cell lost bistability):

| VDD | Temp | Mean | σ | Min | Failing cells |
|---|---|---:|---:|---:|---:|
| 0.8 V | −40 °C | 61.9 mV | 13.4 mV | 23.2 mV | 0 |
| 0.6 V | −40 °C | 0.1 mV | 15.5 mV | −47.0 mV | 96 |
| 0.6 V | 27 °C | 23.4 mV | 15.1 mV | −21.1 mV | 16 |
| 0.6 V | 125 °C | 52.3 mV | 13.6 mV | 12.2 mV | 0 |

Figures 2–9 in `figures/` (PNG and PDF) are generated from `results/` by
`scripts/make_figures.py`.

## Method

| Script | What it does |
|---|---|
| `device_temperature.py` | Vth (constant current), subthreshold swing, Ion and Ioff for nfet/pfet_01v8: 5 corners × 6 temperatures |
| `sram_snm.py` | Read and hold SNM by Seevinck's 45° rotated-axis method on the butterfly curve |
| `sram_snm_mc.py` | Monte Carlo with SkyWater mismatch corners; independent devices in each half-cell, signed SNM |
| `sram_write.py` | Write trip point by bitline sweep with WL = VDD |
| `sram_sizing.py` | Read SNM vs VDD at −40 and 125 °C for 12 sizings, SF corner |
| `sram_tradeoff.py` | Read stability vs write ability across sizings |
| `width_bins.py` | Current per µm vs width, to locate model bin edges |
| `make_figures.py` | Builds all figures from the result CSVs (no simulation) |

Each Monte Carlo condition has a fixed seed, recorded in `results/mc/mc.csv`.

## Reproduce

Needs ngspice (tested with 45 and 47), Python 3 with NumPy and Matplotlib, and
the SKY130A PDK from open_pdks (results were produced with build `bdc9412`).

```bash
PDK=$PDK_ROOT/sky130A
python3 scripts/device_temperature.py --pdk $PDK --ngspice ngspice --out results/devices
python3 scripts/sram_snm.py  --pdk $PDK --ngspice ngspice --out results/snm --save-curves --tag baseline
for v in 1.2 1.0 0.8 0.6; do
  python3 scripts/sram_snm.py --pdk $PDK --ngspice ngspice --out results/snm --vdd $v --tag vdd$v
done
python3 scripts/sram_snm_mc.py --pdk $PDK --ngspice ngspice --out results/mc \
    --corners tt sf --temps -40 27 125 --vdds 1.8 1.0 0.8 0.6 --samples 200
python3 scripts/sram_write.py  --pdk $PDK --ngspice ngspice --out results/write
python3 scripts/sram_sizing.py --pdk $PDK --ngspice ngspice --out results/sizing
python3 scripts/make_figures.py --results results --out figures
```

Approximate run times on 4 cores: devices 6 min, SNM 3.5 min per VDD, Monte
Carlo 15 min, write 2 min, sizing 10 min.

## Verification (7 Dec 2026)

- `sram_snm.py` rerun independently for TT and SF at −40 and 125 °C, at 1.8 V
  and 0.6 V: all eight values match the table above exactly.
- `make_figures.py` regenerates all eight figures from the stored results.
