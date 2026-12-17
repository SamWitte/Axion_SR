"""Second (m = 2) spin drop at f_a <= FMAX: the Nmax 8 runs with a sharp drop are 1.2-1.5 dex early against the 215-level runs
(11-4-4, missing in the Nmax 8 basis, clamps 322). Such a run is time-warped onto the 215-level drop: time of the 50 % level from a fit
to the 215-level runs (corr215_cal.npz, scaling t ~ f_a^-2), profile TAU. python3 corr215.py -> fit residuals.
Third (m = 3) drop at f_a >= F3MIN, alpha 0.33 - 0.44: Nmax 8 runs up to 1.6 dex early, moved onto the 215-level time (fix3, corr215_cal3.npz)."""
import os
import numpy as np

D = os.path.dirname(os.path.abspath(__file__)); L10 = np.log(10)
FMAX, WSHARP, WSHARP2 = 9.9e15, 0.4, 0.65          # f_a limit; sharp: 50 -> 90 % below WSHARP dex (or 10 -> 50 % below WSHARP2)
Y = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98])
TAU = np.array([-1.02, -0.58, -0.34, -0.15, 0.0, 0.14, 0.29, 0.44, 0.63, 0.76, 0.89])     # log10 t(level) - log10 t(50 %), 215 levels
PRE = 1.0                                         # dex before the 10 % level left unchanged


def ac(al, m):
    w = al * (1 - al ** 2 / (2.0 * (m + 1) ** 2)); return 4 * m * w / (m * m + 4 * w * w)


def _feat(al, a0): x = np.log(np.asarray(al, float) / 0.2); return np.stack([np.ones_like(x), x, x * x, np.asarray(a0, float) - 0.95 + 0 * x], -1)


def fit(cal=None):
    """Least-squares fit of T = log10 t50 + 2 log10(f_a / 1e15) of the 215-level runs; returns coefficients, points, residuals."""
    d = np.load(cal or D + "/corr215_cal.npz"); R = d["R"]; i50 = 5 + int(np.argmin(abs(d["Y"] - 0.5))); k = (R[:, 1] < 5e15) & np.isfinite(R[:, i50]); R = R[k]
    T = R[:, i50] + 2 * np.log10(R[:, 1] / 1e15); F = _feat(R[:, 2], R[:, 0])
    if len(np.unique(R[:, 0])) < 4: F[:, 3] = 0
    c = np.linalg.lstsq(F, T, rcond=None)[0]; return c, R, T - F @ c


_C = None
def t50(al, a0, fa):
    """log10 time [yr, 10 Msun] of the 50 % level of the m = 2 drop with 215 levels."""
    global _C
    if _C is None: _C = fit()[0]
    return float(_feat(al, a0) @ _C) - 2 * np.log10(fa / 1e15)


def levels(U, s, a0, al, reach=np.inf):
    """ln t at which the spin passes the levels Y of the m = 2 drop (nan: not reached); None without such a drop."""
    a1, a2 = min(ac(al, 1), a0), ac(al, 2)
    if a1 - a2 < 0.03: return None
    out = []
    for y in Y:
        k = np.flatnonzero((s < a1 - y * (a1 - a2)) & (U <= reach)); out.append(U[k[0]] if len(k) and k[0] > 0 else np.nan)
    return np.array(out)


def sharp(u):
    """True / False for a sharp / slow drop, None if it cannot be told."""
    if u is None: return None
    if np.isfinite(u[8]) and np.isfinite(u[4]): return bool(u[8] - u[4] < WSHARP * L10)
    if np.isfinite(u[4]) and np.isfinite(u[0]): return bool(u[4] - u[0] < WSHARP2 * L10)
    return None


def fix(U, s, m, a0, fa, al, reach=np.inf):
    """Spin and M/M0 on the ln t grid U with a sharp m = 2 drop moved onto the 215-level drop; also the new reach and whether changed."""
    if fa > FMAX or not 0.1 < al < 0.32: return s, m, reach, False
    u = levels(U, s, a0, al, reach)
    if not sharp(u): return s, m, reach, False
    k = np.isfinite(u); uo = u[k]; un = t50(al, a0, fa) * L10 + TAU[k] * L10
    un = np.maximum(un, uo); un = np.maximum.accumulate(un + 1e-6 * np.arange(len(un)))
    up = max(uo[0] - PRE * L10, U[0]); big = U[-1] - U[0] + 50.0
    xn = np.r_[U[0], up, un, un[-1] + big]; xo = np.r_[U[0], up, uo, uo[-1] + big]
    g = np.interp(U, xn, xo)                      # old time shown at each new time
    return np.interp(g, U, s), np.interp(g, U, m), (float(np.interp(reach, xo, xn)) if np.isfinite(reach) else reach), True


F3MIN, A3LO, A3HI, X3MIN, D3 = 3e16, 0.33, 0.44, 0.05, 0.25   # third (m = 3) drop: f_a and alpha range, least a0 - a_c(m = 2), least shift in dex


def _feat3(al, a0): x = np.log(np.asarray(al, float) / 0.35); y = np.asarray(a0, float) - 0.9 + 0 * x; return np.stack([np.ones_like(x), x, x * x, y, y * y], -1)


_C3 = None
def t3(al, a0):
    """log10 time [yr, 10 Msun] of the m = 3 drop with 215 levels: 433 grows once the 322 cloud has decayed by GW emission (fit to corr215_cal3.npz)."""
    global _C3
    if _C3 is None: R = np.load(D + "/corr215_cal3.npz")["R"]; _C3 = np.linalg.lstsq(_feat3(R[:, 2], R[:, 0]), R[:, 3], rcond=None)[0]
    return float(_feat3(al, a0) @ _C3)


def fix3(U, s, m, a0, fa, al, reach=np.inf):
    """An m = 3 drop that the Nmax 8 basis has early (alpha 0.33 - 0.44, f_a >= 3e16) moved onto the 215-level time; also whether changed."""
    if fa < F3MIN or not A3LO <= al <= A3HI or a0 - ac(al, 2) < X3MIN: return s, m, False
    lev = 0.5 * (ac(al, 2) + ac(al, 3)); k = np.flatnonzero((s < lev) & (U <= reach))
    if len(k) == 0 or k[0] == 0 or U[k[0]] / L10 > t3(al, a0) - D3: return s, m, False
    from strip import move_drop
    s2, m2 = move_drop(U, s, m, U[k[0]] / L10, t3(al, a0)); return s2, m2, True


if __name__ == "__main__":
    c, R, res = fit(); print("coefficients", np.round(c, 3), "; points %d; residual rms %.3f, max %.3f" % (len(R), res.std(), abs(res).max()))
    for r, e in zip(R, res): print("  a0 %.3f f_a %.1e alpha %.5f  %+.2f" % (r[0], r[1], r[2], e))
