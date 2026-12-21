# Spin emulator

Spin and mass of a black hole with an axion cloud after a time `t`, for any black hole mass, boson mass, decay constant and initial spin. It interpolates 31,716 N-level evolution runs (self-interaction, self-gravity and gravitational-wave emission), and 11,498 further runs with the initial spin just above a superradiance threshold, instead of solving the level network again.

**Bottom line.** Against independent direct runs the time of a spin drop is reproduced to 0.06 dex in 90 % of cases; one of the 281 drops of the random test is off by more than 0.3 dex (0.6 dex). For initial spins just above a threshold it is 0.12 dex in 90 % of cases, with 4 of 260 drops off by more than 0.3 dex (worst 0.47). At fixed spin, 0.07 dex in time is 1-2 % in boson mass or 8 % in f_a. The grid runs use the Nmax = 8 level basis; where the 215-level basis gives a different drop time the emulator follows the 215-level runs (see "Limits").

**Version of 21 Dec 2026.** Runs redone with the corrected superradiance and GW tables (commit be1a730) wherever they changed (alpha 0.26 - 0.40 and >= 1.13): several old superradiance tables held a wrong overtone near threshold, which made the m = 3 drop up to 1.7 dex early at alpha 0.30 - 0.37. The third-drop correction of 17 Dec, which had been compensating for this, is removed.

## Use

```python
from emu2 import SpinEmulator
e = SpinEmulator()                                              # loads the tables, about 5 s
a, m = e.spin(M=30.0, f_a=1e15, a0=0.9, t=1e8, alpha=0.2)       # spin and M/M0 after t
a, m = e.spin(M=30.0, f_a=1e15, a0=0.9, t=[1e6, 1e8], mu=8.9e-13)
a, m, p, kind = e.spin(M=30.0, f_a=1e15, a0=0.9, t=1e8, alpha=0.2, branch="late", info=True)
e.near_threshold(alpha=0.62, a0=0.71)                           # (m, spin excess) or None
```

| Quantity | Unit | Range of the tables |
|---|---|---|
| `M`, initial black hole mass | solar masses | any (see time window) |
| `mu`, boson mass, or `alpha` = G M mu at the start | eV | alpha 0.01 - 1.4 |
| `f_a` | GeV | 1e11 - 1e19 |
| `a0`, initial spin | | 0.1 - 0.998 |
| `t` | yr | 1e-6 (M/10) to 5e10 (M/10) |

Outside the ranges the nearest table value is used; after the end of the time window the last value is returned. A new point costs about 0.1 s, further times at the same point are free (`t` may be an array).

Options:
- `branch`: where the time of a later drop has two branches (see below), `"auto"` (default) takes the more likely one, `"early"` / `"late"` force one. With `info=True` the call also returns the weight `p` of the late branch (`None`: no choice at this point) and `kind` (1 near a single switch, 2 erratic zone).
- `SpinEmulator(corr215=False)`: without the 215-level correction. `SpinEmulator(pin=False)`: without the cloud-size rule just above a threshold. `SpinEmulator(strip=False)`: without the threshold-strip table.
- `e.curve(alpha, f_a, a0)` returns the full history on the grid `e.U` (ln of t in yr at 10 solar masses), a flag (0 runs complete, 1 continued by scaling, 2 held constant) and the time reached.

## Accuracy

Timing error = difference in log10 of the time at which the spin passes the midpoint of a drop.

| Test | Drops | Median | 90 % | Off by > 0.3 dex |
|---|---|---|---|---|
| 500 direct runs at random points | 281 | 0.007 | 0.06 | 1 (0.6 dex) |
| Fine alpha scans (a0 = 0.95, three f_a), later drops | 113 | 0.000 | 0.008 | 0 |
| 215-level runs, second drop, f_a <= 1e16, alpha 0.14 - 0.25 | 112 | 0.04 | 0.17 | 0 (worst 0.26) |
| 215-level runs to 1 Gyr, a0 = 0.95, alpha 0.3 - 1.4, f_a 1e14 and 1e16 (old tables) | 12 | 0.01 | 0.34 | 2 (both at alpha = 1.4) |
| 67 215-level runs, corrected tables, a0 0.7 - 0.99, alpha 0.30 - 0.40 and 1.13 - 1.20, f_a 2e16 - 1e18 | 150 | 0.001 | 0.013 | 2 (0.4 dex at t = 3e-3 yr; 2.8 dex at alpha 1.20, f_a 1e17) |
| 320 direct runs with a0 just above a threshold of m = 2, 3, 4 | 260 | 0.02 | 0.12 | 4 (worst 0.47) |
| of these, the 18 points on the m = 2 threshold at a0 0.54 - 0.70, against 215-level runs | 20 | 0.002 | 0.02 | 0 (worst 0.08) |

In the last two rows the reference is the 215-level run where one exists (18 points); with the corrected tables the direct Nmax = 8 runs agree with them within 0.04 dex. The spin itself differs by more than 0.05 from the direct run in 0.04 % of the time samples of the random test.

## Limits

1. **Level basis.** The grid runs use the Nmax = 8 basis with cap states (106 levels). Where the 215-level basis was compared: (i) Second (m = 2) drop at f_a <= 1e16, alpha 0.14 - 0.25: Nmax = 8 runs with a sharp drop were 1.2 - 1.5 dex early, because 11-4-4, absent from the small basis, clamps 322. Corrected (next section). (ii) Third (m = 3) drop: the 1.6 dex disagreement at alpha 0.30 - 0.37 found earlier came from the wrong superradiance tables (7-2-2, 8-2-2), not from the basis; with the corrected tables 148 of 150 drops of 67 215-level runs agree within 0.3 dex, the exception being the second drop at alpha 1.20, f_a 1e17 (2.8 dex early). (iii) 26 runs to 1 Gyr at a0 = 0.95, alpha 0.15 - 1.4, f_a = 1e12, 1e14, 1e16: the spin at the end agrees within 0.004 at 22 points (worst 0.02); the two drops at alpha = 1.4, the edge of the grid, are 0.4 and 0.7 dex late. (iv) 35 runs to 5e10 yr at a0 = 0.95, alpha 0.31 - 1.18, f_a 1e15 - 1e18 (old tables): first drops within 0.07 dex, later drops within 0.22 dex. Later drops at other initial spins and at f_a < 1e15 have not been compared.
2. **Initial spin just above a superradiance threshold, f_a >= 1e16 GeV.** A small cloud of mode m can hold up mode m + 1 by up to 3 dex or not at all, depending on its size: along the spin excess x = a0 - a_c the time of the next drop lies on a few branches with sharp boundaries. The strip table (next section) gives the branch. What remains: a boundary is known to 12 % in x on most lines, so a query on a boundary can be on the wrong branch; the f_a planes of the table are a quarter to half a decade apart (the one miss of the random test, 0.6 dex); and ten m = 2 lines are from 215-level runs. Below f_a = 1e16 there is no strip table. `near_threshold` identifies the queries.
3. **Two branches.** In 5 % of the (alpha, f_a) plane the time of a later drop switches between an early and a late track from one run to the next. Both histories are available; the default choice was right in 69 of 70 scan cases.
4. **Mass.** At fixed alpha and f_a the history depends on M through t/M only (spin within 0.003 between 10 and 1e4 solar masses). The one-quantum seed breaks this slightly: drops are 0.03 dex later at 1e4 and 0.07 dex later at 1e8 solar masses (f_a >= 1e16).
5. **Stalled runs.** At f_a <= 1e14 some runs stall (spin pinned at a threshold, or a fast relaxation oscillation). They are continued with the history of the next higher f_a, using that the history depends on t f_a^2 only (crossing times agree to four digits for 3e11 <= f_a <= 1e14, alpha >= 0.09). 506 of the 31,716 curves could not be continued and are held constant (flag 2).
6. **f_a = 1e11.** The runs leave the t f_a^2 scaling at alpha >= 0.26 (spin-down 1.3 - 3 times faster). Not understood; the emulator follows the runs.

## How it works

- **Runs.** 10 solar masses, 5e10 yr, 19 initial spins (0.1 - 0.998, steps of 0.05 between 0.4 and 0.9) x 17 f_a (half decades) x 60 alpha (logarithmic), plus 12,337 runs at extra alpha in single (a0, f_a) columns, placed in eight rounds where neighbouring runs differed most.
- **Histories are staircases.** The spin sits on plateaus at the thresholds a_c(alpha, m) of successive modes and drops between them. Interpolation matches plateau to plateau and drop to drop, so a drop that moves in time between two runs stays one drop.
- **Order.** alpha within a column, then f_a, then initial spin. Along alpha the plateau values follow the thresholds and the first drop is moved with the superradiance rate; along the initial spin a run is restarted from the wanted spin (first drop rescaled with the rate ratio).
- **Branches** (`branch.py`). Drop times along alpha form smooth tracks; where two tracks coexist the runs are labelled early or late and each branch is interpolated on its own.
- **215-level correction** (`corr215.py`). At f_a < 1e16 and 0.1 < alpha < 0.32 a run with a sharp m = 2 drop is moved onto the 215-level drop: log10 t50 + 2 log10(f_a / 1e15) = 7.975 - 5.934 x - 0.125 x^2 + 0.052 (a0 - 0.95), x = ln(alpha / 0.2), fitted to 104 runs (rms 0.06 dex), with the 215-level drop profile. Runs with a slow drop already agree and are left alone.
- **Threshold strips** (`strip.py`). 10,747 runs with a0 = a_c(alpha, m) + x for m = 2 - 5: 12 values of x from 0.0007 to 0.1 and further ones where the branch changes, lines 4 % apart in alpha, 11 values of f_a from 1e16 to 1e19. For a query with 0 < x < 0.1 the next drop of the interpolated history is moved to the time of the table; between lines and f_a planes the table interpolates the branch boundaries, not the times across them. On ten m = 2 lines (alpha 0.293 - 0.314 in steps of 1 %, 0.344 and 0.358; initial spin 0.54 - 0.65) the table holds 215-level runs (751) instead; with the corrected tables the Nmax = 8 runs agree with them.
- **Cloud-size rule** (`unpin`). For an initial spin just above a threshold that the lower spin node is below: if the upper node is held up by more than 2 dex but the runs of the neighbouring columns say a cloud this small is not, the first drop of the upper node is followed by the lower node restarted at the threshold.

## Files

- `emu2.py` (emulator), `emu_core.py` (curve interpolation), `branch.py` (branch labels), `corr215.py` (215-level correction), `strip.py` (threshold strips).
- `emu_grid.npz` (grid runs), `emu_ref.npz` (refinement runs): spin and M/M0 on a common grid of 3000 times. `corr215_cal.npz` (drop times of the 215-level runs), `emu_strip.npz` (next-drop times of the strip runs).

The run outputs are not in the repository. One run of the grid:

```
NL_SI_FROM_SG=1 NL_BH_M4_SPIN=1 NL_SPIN_TABLE=src/rate_sve/spin_table_v1.txt \
julia run_Nlevels.jl --MassBH 10 --SpinBH <a0> --f_a <f_a> --alpha <alpha> --Nmax 8 --tau_max 5e10 \
  --self_grav true --gw_model rel --regime_split true --solver radau --analytic_jac \
  --timescale_saves false --maxiters 1e8 --n_times 2000 --t_save_start 1e-6 --save_factor Inf
```
