"""Early/late branch labels of the runs of one (a0, f_a) column. Along alpha the time of a drop follows smooth tracks;
where two tracks coexist within R in ln alpha a run is labelled early (1) or late (2), else 0."""
import numpy as np
from emu_core import plateaus, align

TAU, DROP, R, TOL0, TOLX, SL0, GAP, SEP = 0.08, 0.02, 0.15, 0.25, 3.0, 6.0, 0.30, 0.5
L10 = np.log(10)


def feats(U, s, reach):
    """Plateau values and log10 time of the change after each plateau (nan: none, small, or beyond reach)."""
    P = [p for p in plateaus(U, s) if U[p[0]] < reach]; T = []
    for a, b in zip(P[:-1], P[1:]):
        seg = s[a[1]:b[0] + 1]; t = U[a[1] + int(np.argmin(abs(seg - 0.5 * (a[2] + b[2]))))]
        T.append(t / L10 if abs(a[2] - b[2]) >= DROP and t < reach else np.nan)
    return P, T + [np.nan]


def drop_tracks(U, al, curves):
    """Per plateau identity: list of tracks, each a list of (node, ln alpha, log10 t)."""
    N = len(al); x = np.log(al); F = [feats(U, s, r) for s, r in curves]
    ids = [list(range(len(F[0][0])))]; nxt = len(F[0][0])
    for n in range(1, N):
        pr = dict((q, p) for p, q in align(F[n - 1][0], F[n][0], TAU)); cur = []
        for q in range(len(F[n][0])):
            if q in pr: cur.append(ids[n - 1][pr[q]])
            else: cur.append(nxt); nxt += 1
        ids.append(cur)
    seq = {}; nod = {}
    for n in range(N):
        for p, k in enumerate(ids[n]):
            if p > 0 and np.isfinite(F[n][1][p]): seq.setdefault(k, []).append((n, x[n], F[n][1][p]))      # first drop: no branches
            elif p > 0 and p == len(ids[n]) - 1 and curves[n][1] >= U[-1] and curves[n][0][-1] > F[n][0][p][2] - DROP: nod.setdefault(k, []).append((n, x[n]))   # still on the plateau at the end
    out = {}
    for k, pts in seq.items():
        tracks = []; last = None
        for n, xn, tn in pts:
            best, be = None, None
            for tr in tracks:
                dx = xn - tr[-1][1]
                if dx > GAP: continue
                sl = _slope(tr)
                if sl is None and last is not None and last is not tr: sl = _slope(last)
                if sl is None: err, tol = abs(tn - tr[-1][2]), TOL0 + SL0 * dx
                else: err, tol = abs(tn - tr[-1][2] - sl * dx), TOL0 + TOLX * dx
                if err < tol and (be is None or err < be): best, be = tr, err
            if best is None: best = []; tracks.append(best)
            best.append((n, xn, tn)); last = best
        out[k] = tracks
    return out, nod


def _slope(tr):
    for m in range(len(tr) - 2, -1, -1):
        if tr[-1][1] - tr[m][1] >= 0.02: return (tr[-1][2] - tr[m][2]) / (tr[-1][1] - tr[m][1])
    return None


def label_column(U, al, curves):
    """Per run: label 0 / 1 (early) / 2 (late), log10 time of the labelled drop (inf if none), slope d log10 t / d ln alpha of its track."""
    N = len(al); lab = np.zeros(N, int); tl = np.full(N, np.inf); sl = np.zeros(N); TR, nod = drop_tracks(U, al, curves); TMAX = U[-1] / L10
    for k, pts in nod.items():                                # runs that keep the plateau next to runs that drop well inside the window
        for tr in TR.get(k, []):
            X, T = np.array([p[1] for p in tr]), np.array([p[2] for p in tr]); S = np.gradient(T, X) if len(X) > 1 and np.all(np.diff(X) > 0) else np.zeros(len(X))
            for n, xn in pts:
                q = int(np.argmin(np.abs(X - xn)))
                if abs(X[q] - xn) > R or T[q] + S[q] * (xn - X[q]) > TMAX - 0.7 or tl[n] < TMAX: continue
                lab[n] = 2; tl[n] = TMAX + 1; sl[n] = S[q]
                for q2 in np.flatnonzero(np.abs(X - xn) < R):
                    m = tr[q2][0]
                    if lab[m] == 0: lab[m] = 1; tl[m] = T[q2]; sl[m] = S[q2]
    for k, tracks in TR.items():
        if len(tracks) < 2: continue
        X = [np.array([p[1] for p in tr]) for tr in tracks]; T = [np.array([p[2] for p in tr]) for tr in tracks]
        S = [np.gradient(T[a], X[a]) if len(X[a]) > 1 and np.all(np.diff(X[a]) > 0) else None for a in range(len(tracks))]
        for a, tr in enumerate(tracks):
            for q, (n, xn, tn) in enumerate(tr):
                near = [b for b in range(len(tracks)) if b != a and np.min(np.abs(X[b] - xn)) < R]
                sa = S[a][q] if S[a] is not None else next((float(np.interp(xn, X[b], S[b])) for b in near if S[b] is not None), 0.0)
                oth = [np.interp(xn, X[b], T[b]) + sa * (xn - np.clip(xn, X[b][0], X[b][-1])) for b in near]
                oth = [o for o in oth if abs(o - tn) > SEP]
                if not oth or (tn >= tl[n] and lab[n] != 1): continue
                lab[n] = 1 if tn < min(oth) else 2; tl[n] = tn; sl[n] = sa
    return lab, tl, sl


def shift_drop(U, s, m, t10, d):
    """The drop at log10 time t10 and everything after it moved by d in ln t (the plateau before it is stretched or shortened)."""
    P = plateaus(U, s); u0 = t10 * L10; c = [p for p in P if U[p[0]] < u0]
    if not c or abs(d) < 1e-6: return s, m
    ua, ub = U[c[-1][0]], min(U[c[-1][1]], u0); d = max(d, -(ub - ua) + 0.2)
    if ub - ua < 0.3: return s, m
    uo = np.interp(U, [U[0], ua, ub + d, U[-1] + abs(d) + 1], [U[0], ua, ub, U[-1] + abs(d) + 1 - d])
    return np.interp(uo, U, s), np.interp(uo, U, m)
