"""Threshold strips: initial spin a0 = a_c(alpha, m) + x with a small excess x. Time of the next drop from runs along the threshold lines.
    python3 strip.py build   -> emu_strip.npz from grid/out_strip2 and grid/tasks/strip2_manifest.txt"""
import glob, os, sys
import numpy as np
from emu_core import plateaus, morph, _acm

D = os.path.dirname(os.path.abspath(__file__)); L10 = np.log(10)
TNONE = 11.3                      # log10 t standing for 'no drop within the run'
XLO, XHI, XFADE = 5e-4, 0.1, 0.07


def mode_of(alpha, a0):
    """Mode whose threshold lies closest below a0 (m >= 2), and the excess; None outside every strip."""
    c = [(a0 - _acm(alpha, m), m) for m in range(2, 7) if alpha < 0.5 * m and a0 - _acm(alpha, m) > 0]
    if not c: return None
    x, m = min(c); return (m, float(x)) if x < XHI else None


def t_half(U, s, alpha, m, reach=np.inf):
    """log10 time at which the spin passes halfway between the thresholds of m and m + 1 (inf: not within reach)."""
    lev = 0.5 * (_acm(alpha, m) + _acm(alpha, m + 1)); k = np.flatnonzero(s < lev)
    if len(k) == 0 or U[k[0]] > reach: return np.inf
    k = k[0]
    if k == 0: return U[0] / L10
    return (U[k - 1] + (U[k] - U[k - 1]) * (s[k - 1] - lev) / (s[k - 1] - s[k])) / L10


def move_drop(U, s, m, t_from, t_to, gap=0.3):
    """The drop at log10 time t_from moved to t_to: the plateau before it is stretched or shortened, the plateau after it takes up
    the difference; later drops stay where they are unless the moved drop reaches them."""
    u0 = t_from * L10; d = (min(t_to, U[-1] / L10 + 1.0) - t_from) * L10
    if abs(d) < 1e-6: return s, m
    P = plateaus(U, s); B = [p for p in P if U[p[0]] < u0]; A = [p for p in P if U[p[0]] >= u0]
    if not B: return s, m
    ua, ub = U[B[-1][0]], min(U[B[-1][1]], u0); d = max(d, -(ub - ua) + 0.2)
    if ub - ua < 0.25: return s, m
    uc, ud = (U[A[0][0]], U[A[0][1]]) if A else (U[-1], U[-1]); uc = max(uc, ub + 1e-3); ud = max(ud, uc); E = U[-1] + abs(d) + 2
    e = max(uc + d + gap - ud, 0.0) if A and ud < U[-1] - 1e-9 else (d if not A or d < 0 else max(uc + d - ud, 0.0))
    new = [U[0], ua, ub + d, uc + d, ud + e, E + e]; old = [U[0], ua, ub, uc, ud, E]
    k = [0] + [i for i in range(1, 6) if new[i] > max(new[:i]) + 1e-9 and old[i] > max(old[:i]) - 1e-12]
    uo = np.interp(U, [new[i] for i in k], [old[i] for i in k]); return np.interp(uo, U, s), np.interp(uo, U, m)


TOL, GAP, NU = 0.5, 0.6, 17      # dex between branches; cost of a branch without partner; samples per branch


def _segs(lx, t):
    """Line T(ln x) -> branches (lo, hi, lx, t, none); a boundary lies midway between the points either side of a jump."""
    if len(lx) == 0: return []
    non = t >= TNONE; cut = [0] + [k + 1 for k in range(len(lx) - 1) if non[k] != non[k + 1] or (not non[k] and abs(t[k + 1] - t[k]) > TOL)] + [len(lx)]
    return [(lx[0] if a == 0 else 0.5 * (lx[a - 1] + lx[a]), lx[-1] if b == len(lx) else 0.5 * (lx[b - 1] + lx[b]), lx[a:b], t[a:b], bool(non[a])) for a, b in zip(cut[:-1], cut[1:])]


def _val(s): return TNONE if s[4] else float(np.median(s[3]))


def _align(A, B):
    """Order-preserving pairing of the branches of two lines: [(i, j)], None for a branch that only one line has."""
    va, vb = [_val(s) for s in A], [_val(s) for s in B]
    if len(A) == len(B) and all(a[4] == b[4] for a, b in zip(A, B)) and all((va[k + 1] > va[k]) == (vb[k + 1] > vb[k]) for k in range(len(A) - 1)): return [(k, k) for k in range(len(A))]
    na, nb = len(A), len(B); C = np.zeros((na + 1, nb + 1)); C[:, 0] = GAP * np.arange(na + 1); C[0, :] = GAP * np.arange(nb + 1)
    c = lambda i, j: np.inf if A[i][4] != B[j][4] else abs(va[i] - vb[j])
    for i in range(1, na + 1):
        for j in range(1, nb + 1): C[i, j] = min(C[i - 1, j - 1] + c(i - 1, j - 1), C[i - 1, j] + GAP, C[i, j - 1] + GAP)
    P = []; i, j = na, nb
    while i > 0 or j > 0:
        if i > 0 and j > 0 and C[i, j] == C[i - 1, j - 1] + c(i - 1, j - 1): P.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and C[i, j] == C[i - 1, j] + GAP: P.append((i - 1, None)); i -= 1
        else: P.append((None, j - 1)); j -= 1
    return P[::-1]


def _mix(A, B, w, da=0.0, db=0.0):
    """Line at weight w between two lines (B at w = 1; da, db added to their times): boundaries of paired branches move linearly,
    a branch without partner shrinks to nothing at the other line."""
    A = [(s[0], s[1], s[2], s[3] if s[4] else s[3] + da, s[4]) for s in A or []]; B = [(s[0], s[1], s[2], s[3] if s[4] else s[3] + db, s[4]) for s in B or []]
    if not A or not B: return A or B
    P = _align(A, B)
    if not any(i is not None and j is not None for i, j in P): return A if w < 0.5 else B
    u = np.linspace(0, 1, NU); out = []; ja, jb = A[0][0], B[0][0]
    for i, j in P:
        a = A[i] if i is not None else None; b = B[j] if j is not None else None
        la, ha = (a[0], a[1]) if a else (ja, ja); lb, hb = (b[0], b[1]) if b else (jb, jb); lo, hi = (1 - w) * la + w * lb, (1 - w) * ha + w * hb; ja, jb = ha, hb
        if hi - lo < 1e-9 and len(P) > 1: continue
        ta = np.interp(la + u * (ha - la), a[2], a[3]) if a else None; tb = np.interp(lb + u * (hb - lb), b[2], b[3]) if b else None
        out.append((lo, hi, lo + u * (hi - lo), ta if b is None else tb if a is None else (1 - w) * ta + w * tb, (a or b)[4]))
    return out or (A if w < 0.5 else B)


def _eval(S, lx):
    if not S: return None
    lx = min(max(lx, S[0][0]), S[-1][1])
    for s in S:
        if lx <= s[1] + 1e-12: return TNONE if s[4] else float(np.interp(lx, s[2], s[3]))
    return TNONE if S[-1][4] else float(S[-1][3][-1])


class StripTable:
    """Next-drop time T(m, f_a, alpha, x) from the runs along the threshold lines (emu_strip.npz). Along x the times lie on a few smooth
    branches (drop on time, held up, none) with sharp boundaries; between lines in alpha and planes in f_a the boundaries are interpolated."""
    def __init__(self, path=None):
        z = np.load(path or D + "/emu_strip.npz"); self.FA = z["FA"]; self.L = {}; self.b = {}
        for m, j in sorted({(int(a), int(b)) for a, b in zip(z["m"], z["jf"])}):
            s = (z["m"] == m) & (z["jf"] == j) & np.isfinite(z["T"]); al = np.unique(np.round(z["al"][s], 6)); lines = []
            for a in al:
                q = s & (np.abs(z["al"] - a) < 1e-6); o = np.argsort(z["x"][q]); lines.append((np.log(z["x"][q][o]), z["T"][q][o]))
            sl = []
            for (xa, ta), (xb, tb), a0, a1 in zip(lines[:-1], lines[1:], al[:-1], al[1:]):
                for x, t in zip(xa, ta):
                    k = np.flatnonzero(np.abs(xb - x) < 1e-3)
                    if len(k) and t < TNONE and tb[k[0]] < TNONE: sl.append((tb[k[0]] - t) / np.log(a1 / a0))
            self.L[(m, j)] = (al, [_segs(x, t) for x, t in lines]); self.b[(m, j)] = float(np.median(sl)) if len(sl) >= 5 else 0.0

    def _node(self, m, j, alpha):
        """Line at alpha of one f_a plane (None outside its alpha range)."""
        if (m, j) not in self.L: return None
        al, lines = self.L[(m, j)]; b = self.b[(m, j)]
        if len(al) < 2 or not al[0] * 0.98 <= alpha <= al[-1] * 1.02: return None
        k1 = int(np.clip(np.searchsorted(al, alpha), 1, len(al) - 1)); w = float(np.clip(np.log(alpha / al[k1 - 1]) / np.log(al[k1] / al[k1 - 1]), 0, 1))
        return _mix(lines[k1 - 1], lines[k1], w, b * np.log(alpha / al[k1 - 1]), b * np.log(alpha / al[k1]))

    def time(self, m, fa, alpha, x):
        """log10 time of the next drop (>= TNONE: none within the runs); None outside the table."""
        FA = self.FA
        if fa < FA[0] * 0.999: return None
        j1 = int(np.clip(np.searchsorted(FA, fa), 1, len(FA) - 1)); wf = float(np.clip(np.log(fa / FA[j1 - 1]) / np.log(FA[j1] / FA[j1 - 1]), 0, 1))
        a, b = self._node(m, j1 - 1, alpha), self._node(m, j1, alpha)
        if not a and not b: return None
        return _eval(a if not b else b if not a else _mix(a, b, wf), np.log(np.clip(x, XLO, XHI)))


def build(sub="grid/out_strip2", man="grid/tasks/strip2*_manifest.txt", out=None, use215=True):
    g = np.load(D + "/emu_grid.npz"); U = g["U"]; L = [l for f in sorted(glob.glob(D + "/" + man)) for l in open(f)]
    FA = np.array(sorted({float(l.split("_fa")[1].split("_")[0]) for l in L})); rows = []; n = {"runs": 0, "drop": 0, "none": 0, "unknown": 0}
    for l in L:
        nm, m, k, li, x = l.split(); f = D + "/" + sub + "/" + nm + ".npz"
        if not os.path.isfile(f): continue
        p = nm.split("_"); a0, fa, al = float(p[2][1:]), float(p[3][2:]), float(p[4][1:]); d = np.load(f, allow_pickle=True); t = np.asarray(d["t"], float); kk = t > 0
        if kk.sum() < 5: continue
        u = np.log(t[kk]); s = np.interp(U, u, np.asarray(d["spin"], float)[kk], left=float(d["spin"][0])); done = str(d["retcode"]) == "Success" or u[-1] >= U[-1] - 1e-9
        T = t_half(U, s, al, int(m), U[-1] if done else u[-1]); n["runs"] += 1
        if np.isinf(T): T = TNONE if done or u[-1] > U[-1] - 2.3 else np.nan
        n["drop" if np.isfinite(T) and T < TNONE else "none" if np.isfinite(T) else "unknown"] += 1
        rows.append((int(m), int(np.argmin(abs(np.log(FA / fa)))), al, float(x), T, a0))
    r5 = rows215(U, FA) if str(use215) not in ("0", "False") else []; c5 = {(r[0], r[1], round(r[2], 6)) for r in r5}       # 215-level columns replace the Nmax 8 ones
    rows = [r for r in rows if (r[0], r[1], round(r[2], 6)) not in c5] + r5
    R = np.array(rows); out = out or D + "/emu_strip.npz"
    np.savez_compressed(out + ".tmp.npz", m=R[:, 0].astype(int), jf=R[:, 1].astype(int), al=R[:, 2], x=R[:, 3], T=R[:, 4], a0=R[:, 5], FA=FA); os.replace(out + ".tmp.npz", out)
    print("strip runs %(runs)d: next drop timed %(drop)d, none within the run %(none)d, unknown (run stopped early) %(unknown)d" % n + "; 215-level rows %d in %d columns" % (len(r5), len(c5)))


L215 = (0.293198, 0.296130, 0.299091, 0.302082, 0.305180, 0.308154, 0.311236, 0.314348, 0.344147, 0.358212)   # m = 2 lines taken from 215-level runs (bench_lowfa set st215n)


def rows215(U, FA, lines=None, nmin=6):
    B = D + "/../sg_ext/bench_lowfa/runs/"; col = {}
    for al in (L215 if lines is None else lines):
        for d in glob.glob(B + "M10_s*_a%.6f_st215n" % al):
            g = glob.glob(d + "/Time_*.dat"); p = os.path.basename(d).split("_"); a0, fa = float(p[1][1:]), float(p[2][2:]); j = int(np.argmin(abs(np.log(FA / fa))))
            if not g or abs(np.log(FA[j] / fa)) > 1e-3: continue
            t = np.loadtxt(g[0]); s = np.loadtxt(glob.glob(d + "/Spin_*.dat")[0]); k = t > 0; u = np.log(t[k]); T = t_half(U, np.interp(U, u, s[k], left=s[0]), al, 2, u[-1] + 1e-9)
            if np.isinf(T): T = TNONE if u[-1] > U[-1] - 2.3 else np.nan
            col.setdefault((2, j, al), []).append((2, j, al, a0 - _acm(al, 2), T, a0))
    return [r for c in col.values() if len(c) >= nmin for r in c]


def refine(tag, path=None, rmin=1.12):
    """Runs at the geometric mean of two neighbouring x of a line whose times are on different branches -> grid/tasks/<tag>.txt and manifest."""
    z = np.load(path or D + "/emu_strip.npz"); FA = z["FA"]; tasks, man = [], []
    have = {os.path.basename(f)[:-4] for f in glob.glob(D + "/grid/out_strip2/*.npz")} | set(os.listdir(D + "/grid/out_strip2/failed") if os.path.isdir(D + "/grid/out_strip2/failed") else [])
    for m, j in sorted({(int(a), int(b)) for a, b in zip(z["m"], z["jf"])}):
        s = (z["m"] == m) & (z["jf"] == j) & np.isfinite(z["T"])
        for al in np.unique(np.round(z["al"][s], 6)):
            q = s & (np.abs(z["al"] - al) < 1e-6); o = np.argsort(z["x"][q]); x, t = z["x"][q][o], z["T"][q][o]
            for k in range(len(x) - 1):
                if x[k + 1] / x[k] < rmin or not ((t[k] >= TNONE) != (t[k + 1] >= TNONE) or abs(t[k] - t[k + 1]) > TOL): continue
                xm = float(np.sqrt(x[k] * x[k + 1])); a0 = _acm(al, m) + xm; nm = "hyb_M10_s%.6f_fa%.3e_a%.6f" % (a0, FA[j], al)
                if nm in have or not 0.1 <= a0 <= 0.998: continue
                tasks.append("%s 10 %.6f %.3e %.6f 5e10 hyb\n" % (nm, a0, FA[j], al)); man.append("%s %d -1 -1 %.6e\n" % (nm, m, xm))
    for p, Lw in ((D + "/grid/tasks/%s.txt" % tag, tasks), (D + "/grid/tasks/%s_manifest.txt" % tag, man)):
        open(p + ".tmp", "w").writelines(Lw); os.replace(p + ".tmp", p)
    print("%d runs in grid/tasks/%s.txt" % (len(tasks), tag))


def planes(tag, *fas):
    """The lattice of strip2 (all m, alpha, x) at further f_a -> grid/tasks/<tag>.txt and manifest."""
    pts = sorted({(l.split()[0].split("_")[2], l.split()[0].split("_")[4], l.split()[1], l.split()[4]) for l in open(D + "/grid/tasks/strip2_manifest.txt")}); tasks, man = [], []
    for fa in fas:
        for s0, al, m, x in pts:
            nm = "hyb_M10_%s_fa%.3e_%s" % (s0, float(fa), al); tasks.append("%s 10 %s %.3e %s 5e10 hyb\n" % (nm, s0[1:], float(fa), al[1:])); man.append("%s %s -1 -1 %s\n" % (nm, m, x))
    for q, Lw in ((D + "/grid/tasks/%s.txt" % tag, tasks), (D + "/grid/tasks/%s_manifest.txt" % tag, man)):
        open(q + ".tmp", "w").writelines(Lw); os.replace(q + ".tmp", q)
    print("%d runs in grid/tasks/%s.txt" % (len(tasks), tag))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build": build(*sys.argv[2:])
    if len(sys.argv) > 2 and sys.argv[1] == "refine": refine(*sys.argv[2:])
    if len(sys.argv) > 3 and sys.argv[1] == "planes": planes(*sys.argv[2:])
