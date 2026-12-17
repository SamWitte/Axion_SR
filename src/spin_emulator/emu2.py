#!/usr/bin/env python3
"""Spin emulator: Nmax 8 run grid (emu_grid.npz) plus refinement runs at extra alpha in single (a0, f_a) columns (emu_ref.npz).

    from emu2 import SpinEmulator
    e = SpinEmulator()
    a, m = e.spin(M=30.0, f_a=1e15, a0=0.9, t=1e8, alpha=0.2)   # spin and M/M0 after t years; or mu=<boson mass in eV>
    a, m, p, kind = e.spin(..., branch="late", info=True)       # branch: auto, best, late, early, blend; p = late weight, kind 1 switch / 2 erratic
    SpinEmulator(corr215=False): without the 215-level correction of the second drop at f_a < 1e16 (corr215.py)
    SpinEmulator(pin=False): without the cloud-size rule just above a threshold (unpin)
    SpinEmulator(strip=False): without the strip runs along the thresholds (strip.py, emu_strip.npz)
    e.near_threshold(alpha, a0): initial spin just above a threshold, where the timing of the next drop is least certain

alpha = G M0 mu at the start. The runs are for 10 Msun; other masses use t -> t (10 Msun / M).
    python3 emu2.py build     -> emu_ref.npz from grid/out_ref (stalled runs continued with the t f_a^2 scaling)"""
import glob, os, sys
import numpy as np
from scipy.optimize import brentq
from emu_core import morph_seg, a0_blend, alpha_retime, alpha_blend, restart, _first, _gam, _tmid, _plat, _compose, _acm, AMAX
from branch import label_column, shift_drop
import corr215 as c215
import strip as stp

D = os.path.dirname(os.path.abspath(__file__))
ALPHA_PER_EV_MSUN = 7.4832e9      # alpha = mu[eV] M[Msun] * this
FSCALE = 3.3e14                   # donors of the t f_a^2 continuation are at or below this f_a
DSKIP, DEXT = 0.06, 0.15              # ln alpha: reach for a run of the wanted branch (both sides, one side)
BLK, EPAD, EJOIN, ESEP = 0.03, 0.02, 0.05, 0.5   # ln alpha: a branch block narrower than BLK marks an erratic zone; padding; zones closer than EJOIN are joined
PLATE, PHELD, PREACH, L10 = 1.0, 2.0, 3.0, np.log(10)   # dex: late in a column scan; upper run held up; cloud sizes within this factor of a scanned one


def _leave(U, s, reach, q, tol=0.012):
    """log10 time at which a run leaves its plateau at q, and the next plateau (inf: on it at the end, nan: no such plateau)."""
    P = [p for p in _plat(U, s) if U[p[0]] < reach]
    if not P: return np.nan, np.nan
    n = int(np.argmin([abs(p[2] - q) for p in P])); p = P[n]
    if abs(p[2] - q) > tol: return np.nan, np.nan
    if n == len(P) - 1: return np.inf, np.nan
    k = np.flatnonzero(s[p[1]:] < 0.5 * (p[2] + P[n + 1][2])); return (U[p[1] + k[0]] / L10 if len(k) else np.inf), P[n + 1][2]


class SpinEmulator:
    def __init__(self, base=None, ref=None, use_ref=True, a0mode=1, amode=2, corr215=True, pin=True, strip=True):
        self.a0mode = a0mode; self.amode = amode; self.corr215 = corr215; self.nfix = 0; self.pin = pin; self.stp = {}
        self.stab = stp.StripTable(strip if isinstance(strip, str) else None) if strip and os.path.isfile(strip if isinstance(strip, str) else D + "/emu_strip.npz") else None
        g = np.load(base or D + "/emu_grid.npz")
        self.U, self.A0, self.FA, self.AL, self.M0 = g["U"], g["A0"], g["FA"], g["AL"], float(g["M0"])
        self.S, self.M, self.flag, self.uend = g["S"], g["M"], g["flag"], g["uend"]
        if corr215:                                        # sharp m = 2 drops moved onto the 215-level drop
            self.S, self.M, self.uend = self.S.copy(), self.M.copy(), np.array(self.uend, float)
            for q in zip(*np.nonzero(self.flag >= 0)):
                if self.FA[q[1]] > c215.FMAX or not 0.1 < self.AL[q[2]] < 0.32: continue
                s, m, re, ch = c215.fix(self.U, self.S[q].astype(float), self.M[q].astype(float), self.A0[q[0]], self.FA[q[1]], self.AL[q[2]], float(self.uend[q]) if self.flag[q] == 2 else np.inf)
                if ch: self.S[q], self.M[q] = s, m; self.nfix += 1; self.uend[q] = re if self.flag[q] == 2 else self.uend[q]
            for q in zip(*np.nonzero(self.flag >= 0)):         # early m = 3 drops moved onto the 215-level time
                if self.FA[q[1]] < c215.F3MIN or not c215.A3LO <= self.AL[q[2]] <= c215.A3HI: continue
                s, m, ch = c215.fix3(self.U, self.S[q].astype(float), self.M[q].astype(float), self.A0[q[0]], self.FA[q[1]], self.AL[q[2]], float(self.uend[q]) if self.flag[q] == 2 else np.inf)
                if ch: self.S[q], self.M[q] = s, m; self.nfix += 1
        self.col = {}; self.rS, self.rM, self.rmeta = [], [], []; self.lab = {}; self.zon = {}; self.pix = {}
        for i in range(len(self.A0)):
            for j in range(len(self.FA)):
                ks = [k for k in range(len(self.AL)) if self.flag[i, j, k] >= 0]
                self.col[(i, j)] = [self.AL[ks].astype(float), [(0, (i, j, k)) for k in ks]]
        ref = ref or D + "/emu_ref.npz"
        if use_ref and os.path.isfile(ref):
            r = dict(np.load(ref)); A0r = r["A0"]; im = [int(np.argmin(abs(self.A0 - a))) for a in A0r]
            for n in range(len(r["al"])):
                i = im[int(r["ia"][n])]
                if abs(self.A0[i] - A0r[int(r["ia"][n])]) > 1e-4: continue
                j, al, s, m, fl, ue = int(r["jf"][n]), float(r["al"][n]), r["S"][n], r["M"][n], int(r["flag"][n]), float(r["uend"][n])
                if corr215:
                    s, m, re, ch = c215.fix(self.U, s.astype(float), m.astype(float), self.A0[i], self.FA[j], al, ue if fl == 2 else np.inf); self.nfix += ch; ue = re if fl == 2 else ue
                    s, m, ch = c215.fix3(self.U, np.asarray(s, float), np.asarray(m, float), self.A0[i], self.FA[j], al, ue if fl == 2 else np.inf); self.nfix += ch
                self.add(i, j, al, s, m, fl, ue)

    def add(self, i, j, al, s, m, flag, uend):
        """Insert a refinement run into column (i, j)."""
        c = self.col[(i, j)]
        if np.min(np.abs(np.log(c[0] / al))) < 1e-5: return False
        self.lab.pop((i, j), None); self.zon.pop((i, j), None); self.pix = {}; self.stp = {k: v for k, v in self.stp.items() if k[:2] != (i, j)}
        self.rS.append(np.asarray(s, np.float32)); self.rM.append(np.asarray(m, np.float32)); self.rmeta.append((i, j, al, flag, uend))
        p = int(np.searchsorted(c[0], al)); c[0] = np.insert(c[0], p, al); c[1].insert(p, (1, len(self.rS) - 1)); return True

    def node(self, i, j, n):
        """Curve n of column (i, j): spin, M/M0, flag, reach in ln t."""
        src, q = self.col[(i, j)][1][n]
        if src == 0: fl = int(self.flag[q]); return self.S[q].astype(float), self.M[q].astype(float), fl, (float(self.uend[q]) if fl == 2 else np.inf)
        fl = self.rmeta[q][3]; return self.rS[q].astype(float), self.rM[q].astype(float), fl, (self.rmeta[q][4] if fl == 2 else np.inf)

    def labels(self, i, j):
        """Branch labels of the runs of a column (0, 1 early, 2 late), time of the labelled drop, track slope."""
        if (i, j) not in self.lab:
            al = self.col[(i, j)][0]; cur = []
            for n in range(len(al)): c = self.node(i, j, n); cur.append((c[0], min(c[3], self.U[-1] + 1)))
            self.lab[(i, j)] = label_column(self.U, al, cur)
        return self.lab[(i, j)]

    def zones(self, i, j):
        """Erratic zones of a column (alpha ranges): a block of one branch narrower than BLK whose drop time is off both neighbours by ESEP dex."""
        if (i, j) not in self.zon:
            al = self.col[(i, j)][0]; lab, tl = self.labels(i, j)[:2]; n = np.flatnonzero(lab > 0); sw = [k for k in range(len(n) - 1) if lab[n[k]] != lab[n[k + 1]]]; Z = []
            for a, b in zip(sw[:-1], sw[1:]):
                lo, hi = al[n[a]], al[n[b + 1]]; sg = 1 if lab[n[b]] == 2 else -1; tb = tl[n[a + 1:b + 1]]
                if np.log(hi / lo) >= BLK or sg * (tb.min() if sg > 0 else tb.max()) < sg * tl[n[a]] + ESEP or sg * (tb.min() if sg > 0 else tb.max()) < sg * tl[n[b + 1]] + ESEP: continue
                lo, hi = lo * np.exp(-EPAD), hi * np.exp(EPAD)
                if Z and np.log(lo / Z[-1][1]) < EJOIN: Z[-1][1] = hi
                else: Z.append([lo, hi])
            self.zon[(i, j)] = Z
        return self.zon[(i, j)]

    def p_late(self, i, j, alpha):
        """Weight of the late branch at alpha in a column and the kind (1 single switch, 2 erratic); None where there is no branch choice."""
        al = self.col[(i, j)][0]; lab = self.labels(i, j)[0]; k1 = int(np.clip(np.searchsorted(al, alpha), 1, len(al) - 1)); k0 = k1 - 1
        if lab[k0] == 0 and lab[k1] == 0: return None
        x = np.log(al / alpha)
        if any(lo <= alpha <= hi for lo, hi in self.zones(i, j)): near = sorted(np.flatnonzero(lab > 0), key=lambda n: abs(x[n]))[:6]; return float((lab[near] == 2).mean()), 2
        if lab[k0] and lab[k1] and lab[k0] != lab[k1]: return 0.5, 1
        n = k0 if (lab[k0] and (not lab[k1] or abs(x[k0]) <= abs(x[k1]))) else k1; return float(lab[n] == 2), 1

    def at_alpha(self, i, j, alpha, br=0):
        al = self.col[(i, j)][0]; k1 = int(np.clip(np.searchsorted(al, alpha), 1, len(al) - 1)); k0 = k1 - 1
        if br:
            lab, tl, sl = self.labels(i, j)
            if lab[k0] not in (0, br) or lab[k1] not in (0, br):                 # only runs of this branch (or without a branch) are used
                x = np.log(al / alpha); A = [n for n in range(k0, -1, -1) if x[n] >= -DSKIP and lab[n] in (0, br)][:1]; B = [n for n in range(k1, len(al)) if x[n] <= DSKIP and lab[n] in (0, br)][:1]
                if A and B and (lab[A[0]] == br or lab[B[0]] == br or x[B[0]] - x[A[0]] < 0.06): k0, k1 = A[0], B[0]
                else:
                    C = [n for n in (A + B) if lab[n] == br] or [n for n in np.argsort(np.abs(x)) if lab[n] == br and abs(x[n]) <= DEXT][:1]
                    if C:
                        n = min(C, key=lambda q: abs(x[q])); c = self.node(i, j, n); s, m = shift_drop(self.U, c[0], c[1], tl[n], -sl[n] * x[n] * np.log(10)); return s, m, c[2], c[3]
        w = float(np.clip(np.log(alpha / al[k0]) / np.log(al[k1] / al[k0]), 0, 1)); a, b = self.node(i, j, k0), self.node(i, j, k1)
        if w <= 1e-9: return a
        if w >= 1 - 1e-9: return b
        fl, re = max(a[2], b[2]), min(a[3], b[3])
        if self.amode == 2: s, m = alpha_blend(self.U, a[:2], al[k0], b[:2], al[k1], alpha, w, self.pidx(i, j, k0, k0 - 1), self.pidx(i, j, k1, k1 + 1)); return s, m, fl, re
        if self.amode: a, b = alpha_retime(self.U, a[:2], al[k0], b[:2], al[k1], alpha, w)
        s, m = morph_seg(self.U, a[0], b[0], w, a[1], b[1]); return s, m, fl, re

    def pidx(self, i, j, k, kn):
        """Power-law index of the first-drop time along alpha from the runs k and kn of a column (None: not available)."""
        if (i, j, k, kn) in self.pix: return self.pix[(i, j, k, kn)]
        al = self.col[(i, j)][0]; p = None
        if 0 <= kn < len(al):
            a, b = self.node(i, j, k), self.node(i, j, kn); fa, fb = _first(self.U, a[0], al[k]), _first(self.U, b[0], al[kn])
            if fa and fb and fa[1] == fb[1]:
                mm = fa[1] if max(al[k], al[kn]) < AMAX else 0; a0 = float(a[0][0]); ga, gb = _gam(a0, fa[0][1][2], mm), _gam(a0, fb[0][1][2], mm)
                if min(ga, gb) > 0: p = float(np.clip(-(_tmid(self.U, a[0], fa[0]) + np.log(ga) - _tmid(self.U, b[0], fb[0]) - np.log(gb)) / np.log(al[k] / al[kn]), -5, 4 * fa[1] + 15))
        self.pix[(i, j, k, kn)] = p; return p

    def strip(self, i, j, m):
        """Runs of column (i, j) just below the threshold of mode m: cloud size a0 - a_c, lateness (dex) of the next drop against the runs above the threshold."""
        if (i, j, m) not in self.stp:
            a0 = self.A0[i]; al = self.col[(i, j)][0]; U = self.U; out = None; f = lambda x: _acm(x, m) - a0; hi = min(1.4, 0.5 * m)
            if f(0.01) < 0 < f(hi):
                ath = brentq(f, 0.01, hi); X, T = [], []
                for n in np.flatnonzero((al > ath) & (al < ath * 1.22)):
                    c = self.node(i, j, n); t, q2 = _leave(U, c[0], min(c[3], U[-1] + 1), a0, 0.004)
                    if np.isfinite(t) and abs(q2 - _acm(al[n], m + 1)) < 0.03: X.append(np.log(al[n])); T.append(t)
                if len(X) >= 2 and np.std(T - np.polyval(np.polyfit(X, T, 1), X)) < 0.1:
                    c = np.polyfit(X, T, 1); rows = []
                    for n in np.flatnonzero((al < ath) & (al > ath * 0.78)):
                        r = self.node(i, j, n); t = _leave(U, r[0], min(r[3], U[-1] + 1), _acm(al[n], m))[0]; tf = np.polyval(c, np.log(al[n]))
                        if np.isnan(t) or (np.isinf(t) and min(r[3], U[-1]) / L10 - tf < PLATE): continue
                        rows.append((a0 - _acm(al[n], m), t - tf))
                    if rows: out = np.array(sorted(rows))
            self.stp[(i, j, m)] = out
        return self.stp[(i, j, m)]

    def p_pin(self, i, j, m, x):
        """Weight of 'held up' for a mode-m cloud of size x from the runs of column (i, j); None: no run with a similar cloud."""
        r = self.strip(i, j, m)
        if r is None: return None
        k = int(np.searchsorted(r[:, 0], x))
        if k == 0: return float(r[0, 1] > PLATE) if x * PREACH > r[0, 0] else None
        if k == len(r): return float(r[-1, 1] > PLATE) if x < PREACH * r[-1, 0] else None
        w = np.log(x / r[k - 1, 0]) / np.log(r[k, 0] / r[k - 1, 0]); return float((1 - w) * (r[k - 1, 1] > PLATE) + w * (r[k, 1] > PLATE))

    def unpin(self, i0, i1, alpha, fa, a0, lo, hi):
        """Initial spin just above a threshold that the lower node is below. Where the upper run is held up at the threshold and the
        column scans say a cloud this small does not hold the next drop up: first drop of the upper run, then the lower run from the threshold."""
        U = self.U; m = next((m for m in range(2, 7) if alpha < 0.5 * m and self.A0[i0] < _acm(alpha, m) < a0 - 1e-4), None)
        if m is None: return None
        q = _acm(alpha, m); P, Q = _plat(U, hi[0]), _plat(U, lo[0])
        if len(P) < 2 or P[0][0] > 2 or abs(P[1][2] - q) > 0.012 or len(Q) < 2 or Q[0][0] > 2: return None
        if not _leave(U, hi[0], min(hi[3], U[-1] + 1), P[1][2])[0] * L10 - _tmid(U, lo[0], Q) > PHELD * L10: return None
        FA = self.FA; j1 = int(np.clip(np.searchsorted(FA, fa), 1, len(FA) - 1)); wf = float(np.clip(np.log(fa / FA[j1 - 1]) / np.log(FA[j1] / FA[j1 - 1]), 0, 1))
        wa = (a0 - self.A0[i0]) / (self.A0[i1] - self.A0[i0]); num = den = 0.0
        for i, ua in ((i0, 1 - wa), (i1, wa)):
            for j, uf in ((j1 - 1, 1 - wf), (j1, wf)):
                p = self.p_pin(i, j, m, a0 - q) if uf > 0.02 else None
                if p is not None: num += ua * uf * p; den += ua * uf
        if den == 0 or num >= 0.5 * den: return None
        return self.free(alpha, a0, lo, hi, P, Q)

    def free(self, alpha, a0, lo, hi, P, Q):
        """First drop of the upper run, then the lower run from the threshold."""
        U = self.U; up = restart(U, hi[0], hi[1], a0, alpha, P); PT = _plat(U, up[0])
        if len(PT) < 2 or PT[0][0] > 2: return None
        qq = PT[1][2]; n = min(PT[1][0] + 40, PT[1][1]); sF = np.maximum(up[0], qq); sF[n:] = qq; mF = np.array(up[1]); mF[n:] = mF[n]
        ts, tm = restart(U, lo[0], lo[1], qq, alpha, Q); s, mm = _compose(sF, mF, ts, tm, qq); return s, mm, max(lo[2], hi[2]), min(lo[3], hi[3])

    def strip_fix(self, alpha, fa, a0, cands):
        """Initial spin just above a threshold: the next drop of the closest candidate history is moved to the time of the strip runs."""
        mo = stp.mode_of(alpha, a0); T = self.stab.time(mo[0], fa, alpha, mo[1]) if mo else None
        if T is None: return cands[0]
        U = self.U; m, x = mo; T0 = [stp.t_half(U, c[0], alpha, m, min(c[3], U[-1] + 1)) for c in cands]; w = float(np.clip((stp.XHI - x) / (stp.XHI - stp.XFADE), 0, 1))
        if T >= stp.TNONE - 0.3 and any(np.isinf(t) for t in T0): return cands[int(np.argmax(np.isinf(T0)))]
        k = [n for n in range(len(cands)) if np.isfinite(T0[n])]
        if not k: return cands[0]
        n = min(k, key=lambda q: abs(T0[q] - T)); c = cands[n]; s, mm = stp.move_drop(U, c[0], c[1], T0[n], T0[n] + w * (T - T0[n])); return s, mm, c[2], c[3]

    def near_threshold(self, alpha, a0, xmax=0.03):
        """(m, a0 - a_c) if the initial spin lies within xmax above the threshold of a mode m >= 2, else None."""
        for m in range(2, 7):
            x = a0 - _acm(alpha, m)
            if alpha < 0.5 * m and 0 < x < xmax: return m, float(x)
        return None

    def at_fa(self, i, alpha, fa, br=0):
        FA = self.FA; j1 = int(np.clip(np.searchsorted(FA, fa), 1, len(FA) - 1)); j0 = j1 - 1
        w = float(np.clip(np.log(fa / FA[j0]) / np.log(FA[j1] / FA[j0]), 0, 1)); a, b = self.at_alpha(i, j0, alpha, br), self.at_alpha(i, j1, alpha, br)
        if w <= 1e-9: return a
        if w >= 1 - 1e-9: return b
        s, m = morph_seg(self.U, a[0], b[0], w, a[1], b[1]); return s, m, max(a[2], b[2]), min(a[3], b[3])

    def curve(self, alpha, f_a, a0, br=0):
        """Spin and M/M0 on the ln t grid self.U (t in yr at 10 Msun), flag (0 runs complete, 1 scaled continuation, 2 held), reach.
        br = 1 / 2: early / late branch where the time of a later drop has two branches."""
        A0 = self.A0; a0c = float(np.clip(a0, A0[0], A0[-1])); i1 = int(np.clip(np.searchsorted(A0, a0c), 1, len(A0) - 1)); i0 = i1 - 1
        w = (a0c - A0[i0]) / (A0[i1] - A0[i0])
        if w <= 1e-9 or w >= 1 - 1e-9:
            r = self.at_fa(i0 if w <= 1e-9 else i1, alpha, f_a, br); return r if self.stab is None else self.strip_fix(alpha, f_a, a0c, [r])
        a, b = self.at_fa(i0, alpha, f_a, br), self.at_fa(i1, alpha, f_a, br); r = self.unpin(i0, i1, alpha, f_a, a0c, a, b) if self.pin else None
        if r is None: s, m = (a0_blend(self.U, a[:2], A0[i0], b[:2], A0[i1], a0c, alpha) if self.a0mode > 0 else morph_seg(self.U, a[0], b[0], w, a[1], b[1])); r = (s, m, max(a[2], b[2]), min(a[3], b[3]))
        if self.stab is None or f_a < self.stab.FA[0] * 0.999 or stp.mode_of(alpha, a0c) is None: return r
        P, Q = _plat(self.U, b[0]), _plat(self.U, a[0]); alt = self.free(alpha, a0c, a, b, P, Q) if len(P) >= 2 and P[0][0] <= 2 and len(Q) >= 2 and Q[0][0] <= 2 else None
        return self.strip_fix(alpha, f_a, a0c, [r] + ([alt] if alt is not None else []) + [(a0_blend(self.U, a[:2], A0[i0], b[:2], A0[i1], a0c, alpha) + (max(a[2], b[2]), min(a[3], b[3])))])

    def branches(self, alpha, f_a, a0, branch="auto"):
        """Weight of the late branch, kind (0 none, 1 single switch, 2 erratic), early history, late history, chosen history.
        branch: auto (late in an erratic zone, else the more likely one), best (more likely one), late, early, blend. Without a branch choice all are the same."""
        A0, FA = self.A0, self.FA; a0c = float(np.clip(a0, A0[0], A0[-1])); i1 = int(np.clip(np.searchsorted(A0, a0c), 1, len(A0) - 1)); j1 = int(np.clip(np.searchsorted(FA, f_a), 1, len(FA) - 1))
        wa = (a0c - A0[i1 - 1]) / (A0[i1] - A0[i1 - 1]); wf = float(np.clip(np.log(f_a / FA[j1 - 1]) / np.log(FA[j1] / FA[j1 - 1]), 0, 1)); num = den = 0.0; kind = 0
        for i, ua in ((i1 - 1, 1 - wa), (i1, wa)):
            for j, uf in ((j1 - 1, 1 - wf), (j1, wf)):
                p = self.p_late(i, j, alpha) if ua * uf > 0.02 else None
                if p is not None: num += ua * uf * p[0]; den += ua * uf; kind = max(kind, p[1])
        if den == 0: c = self.curve(alpha, f_a, a0); return None, 0, c, c, c
        E, L = self.curve(alpha, f_a, a0, 1), self.curve(alpha, f_a, a0, 2); p = num / den
        if np.max(np.abs(E[0] - L[0])) < 1e-4: return None, 0, E, E, E
        late = {"late": True, "early": False, "best": p >= 0.5, "auto": p >= 0.5 or (kind == 2 and p > 0)}.get(branch)
        return p, kind, E, L, (self.curve(alpha, f_a, a0) if late is None else L if late else E)

    def spin(self, M, f_a, a0, t, alpha=None, mu=None, branch="auto", info=False):
        """Spin and M/M0 of a black hole of initial mass M [Msun] and spin a0 after t [yr] (scalar or array).
        branch as in branches(); info=True also returns the late weight (None: no branch choice) and the kind."""
        if alpha is None: alpha = mu * M * ALPHA_PER_EV_MSUN
        p, kind, E, L, c = self.branches(alpha, f_a, a0, branch); u = np.log(np.maximum(np.asarray(t, float) * self.M0 / M, 1e-300))
        out = (np.interp(u, self.U, c[0]), np.interp(u, self.U, c[1])); return out + (p, kind) if info else out


def build(outdirs=("grid/out_ref",), out=None):
    e = SpinEmulator(use_ref=False, corr215=False); U = e.U; runs = []
    for od in outdirs:
        for f in glob.glob(D + "/" + od + "/hyb_M10_*.npz"):
            n = os.path.basename(f)[:-4].split("_"); a0, fa, al = float(n[2][1:]), float(n[3][2:]), float(n[4][1:])
            i, j = int(np.argmin(abs(e.A0 - a0))), int(np.argmin(abs(np.log(e.FA / fa))))
            if abs(e.A0[i] - a0) > 1e-4 or abs(np.log(e.FA[j] / fa)) > 1e-3: continue      # not on a grid column
            runs.append((-j, i, al, f))
    cnt = {0: 0, 1: 0, 2: 0}; jumps = []
    for mj, i, al, f in sorted(runs):                                                    # high f_a first
        j = -mj; d = np.load(f, allow_pickle=True); t = np.asarray(d["t"], float); k = t > 0; u = np.log(t[k])
        s = np.interp(U, u, np.asarray(d["spin"], float)[k], left=float(d["spin"][0])); m = np.interp(U, u, (np.asarray(d["mass"], float) / d["mass"][0])[k], left=1.0)
        ue = u[-1]; fl = 0
        if not (str(d["retcode"]) == "Success" or ue >= U[-1] - 1e-9):
            cut = U > ue; fl = 2; s[cut], m[cut] = s[~cut][-1], m[~cut][-1]; reach_out = ue
            for jd in range(j + 1, len(e.FA)):
                if e.FA[jd] > FSCALE: break
                sh = 2 * np.log(e.FA[j] / e.FA[jd]); ds, dm, dfl, dre = e.at_alpha(i, jd, al); reach = dre - sh
                if reach <= ue + 0.1: continue
                jumps.append(abs(np.interp(ue + sh, U, ds) - s[~cut][-1]))
                s[cut], m[cut] = np.interp(U[cut] + sh, U, ds), np.interp(U[cut] + sh, U, dm); fl = 1 if reach >= U[-1] else 2; reach_out = reach; break
            ue = reach_out
        if e.add(i, j, al, s, m, fl, ue): cnt[fl] += 1
    ia, jf, al, fl, ue = (np.array([q[c] for q in e.rmeta]) for c in range(5)) if e.rmeta else (np.zeros(0),) * 5
    out = out or D + "/emu_ref.npz"
    np.savez_compressed(out + ".tmp.npz", S=np.array(e.rS, np.float32).reshape(len(e.rS), len(U)), M=np.array(e.rM, np.float32).reshape(len(e.rM), len(U)), ia=ia.astype(int), jf=jf.astype(int), al=al.astype(float), flag=fl.astype(int), uend=ue.astype(float), A0=e.A0)
    os.replace(out + ".tmp.npz", out)
    print("refinement runs %d: complete %d, continued by scaling %d, held constant %d" % (len(e.rS), cnt[0], cnt[1], cnt[2]))
    if jumps: print("spin mismatch at the joins: median %.4f, 90 %% %.4f, max %.4f" % (np.median(jumps), np.percentile(jumps, 90), max(jumps)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build": build()
    else:
        e = SpinEmulator(); print("columns %d, base runs %d, refinement runs %d" % (len(e.col), int((e.flag >= 0).sum()), len(e.rS)))
