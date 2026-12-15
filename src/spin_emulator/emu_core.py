"""Curve interpolation for the spin emulator: spin histories on a common ln t grid are blended along the curve
(features matched by cumulative variation), so that a drop that moves in time between two grid nodes stays one drop."""
import numpy as np

EPS = 1e-7


def _par(u, s, norm):
    c = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(s)))])
    if norm and c[-1] > 1e-6: c = c / c[-1]
    return c + EPS * (u - u[0])


def morph(u, sa, sb, w, ma=None, mb=None, mode="norm"):
    """Curve at weight w between sa (w = 0) and sb (w = 1); ma, mb (mass) are carried along with the same matching.
    mode: 'lin' fixed-time blend, 'norm' matching by the fraction of the total variation, 'abs' by its absolute value."""
    if mode == "lin" or w <= 0 or w >= 1:
        s = (1 - w) * sa + w * sb
        return s if ma is None else (s, (1 - w) * ma + w * mb)
    ca, cb = _par(u, sa, mode == "norm"), _par(u, sb, mode == "norm")
    c = np.union1d(ca, cb)
    ua, ub = np.interp(c, ca, u), np.interp(c, cb, u)
    uw = (1 - w) * ua + w * ub
    s = np.interp(u, uw, (1 - w) * np.interp(c, ca, sa) + w * np.interp(c, cb, sb))
    if ma is None: return s
    return s, np.interp(u, uw, (1 - w) * np.interp(c, ca, ma) + w * np.interp(c, cb, mb))


def shift(u, s, du):
    """s(u - du): the same history delayed by du in ln t (start value before the first point)."""
    return np.interp(u - du, u, s)


def plateaus(u, s, h=40, delta=0.002, lmin=1.5):
    """Stretches where the spin stays within delta over at least lmin in ln t: list of [i0, i1, value]."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    flat = (maximum_filter1d(s, 2 * h + 1, mode="nearest") - minimum_filter1d(s, 2 * h + 1, mode="nearest")) < delta
    idx = np.flatnonzero(flat); P = []
    if len(idx) == 0: return P
    brk = np.flatnonzero(np.diff(idx) > 1)
    for i0, i1 in zip(np.r_[idx[0], idx[brk + 1]], np.r_[idx[brk], idx[-1]]):
        j0, j1 = max(i0 - h, 0), min(i1 + h, len(u) - 1)
        if P and j0 < P[-1][1]: j0 = P[-1][1]
        if u[j1] - u[j0] >= lmin: P.append([int(j0), int(j1), float(np.median(s[j0:j1 + 1]))])
    return P


def align(pa, pb, tau=0.12):
    """Order-preserving matching of two plateau lists by value (pairs closer than tau)."""
    na, nb = len(pa), len(pb); sc = np.zeros((na + 1, nb + 1)); mv = np.zeros((na + 1, nb + 1), int)
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            g = tau - abs(pa[i - 1][2] - pb[j - 1][2]); best, m = sc[i - 1, j], 1
            if sc[i, j - 1] > best: best, m = sc[i, j - 1], 2
            if g > 0 and sc[i - 1, j - 1] + g > best: best, m = sc[i - 1, j - 1] + g, 3
            sc[i, j], mv[i, j] = best, m
    i, j, out = na, nb, []
    while i > 0 and j > 0:
        if mv[i, j] == 3: out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif mv[i, j] == 2: j -= 1
        else: i -= 1
    return out[::-1]


def _cseg(u, s, P, idx):
    tv = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(s)))]) + EPS * (u - u[0]); c = np.zeros(len(u)); prev = 0
    for k, pi in enumerate(idx):
        i0, i1 = P[pi][0], P[pi][1]
        if i0 > prev: seg = tv[prev:i0 + 1]; c[prev:i0 + 1] = 2 * k - 1 + (seg - seg[0]) / (seg[-1] - seg[0])
        if i1 > i0: c[i0:i1 + 1] = 2 * k + (u[i0:i1 + 1] - u[i0]) / (u[i1] - u[i0])
        prev = i1
    if prev < len(u) - 1: seg = tv[prev:]; c[prev:] = 2 * len(idx) - 1 + (seg - seg[0])
    return c


def morph_seg(u, sa, sb, w, ma=None, mb=None, tau=0.12, **kw):
    """As morph, with plateaus matched to plateaus (by value) and the changes between them matched in between."""
    if w <= 0 or w >= 1:
        s = (1 - w) * sa + w * sb
        return s if ma is None else (s, (1 - w) * ma + w * mb)
    pa, pb = plateaus(u, sa, **kw), plateaus(u, sb, **kw); pairs = align(pa, pb, tau); lead = None
    if pairs:                                                # a change before the first matched plateau in one curve only: kept at its own time
        ia, ib = pa[pairs[0][0]], pb[pairs[0][1]]
        if ia[0] > 0 and ib[0] == 0: lead = (1, min(ia[0], ib[1] - 1)); ib[0] = lead[1]
        elif ib[0] > 0 and ia[0] == 0: lead = (0, min(ib[0], ia[1] - 1)); ia[0] = lead[1]
    ca, cb = _cseg(u, sa, pa, [p[0] for p in pairs]), _cseg(u, sb, pb, [p[1] for p in pairs])
    if lead and lead[1] > 0:
        src, dst = (ca, cb) if lead[0] == 1 else (cb, ca); n = lead[1] + 1; x = src[:n] + 1
        dst[:n] = -1 + (x / x[-1] if x[-1] > 0 else np.linspace(0, 1, n))
    c = np.union1d(ca, cb)
    ua, ub = np.interp(c, ca, u), np.interp(c, cb, u); uw = (1 - w) * ua + w * ub
    s = np.interp(u, uw, (1 - w) * np.interp(c, ca, sa) + w * np.interp(c, cb, sb))
    if ma is None: return s
    return s, np.interp(u, uw, (1 - w) * np.interp(c, ca, ma) + w * np.interp(c, cb, mb))


DEL, TOLV, ONSET, MODE, AMAX = 0.01, 0.05, 0.03, 1, 0.5


def _rp(a): return 1.0 + np.sqrt(max(1.0 - a * a, 0.0))


def _acm(alpha, m):
    w = alpha * (1 - alpha ** 2 / (2.0 * (m + 1) ** 2)); return 4 * m * w / (m * m + 4 * w * w)


def _mode(q, alpha): return 1 + int(np.argmin([abs(np.log(max(q, 1e-6) / _acm(alpha, m))) for m in range(1, 9)]))


def _gam(a, q, m):
    """Superradiance rate of mode m (Detweiler, up to a constant) at spin a, for threshold spin q; m = 0: threshold factor only."""
    x = a - q * _rp(a) / _rp(q)
    if x <= 0: return 0.0
    pr = 1.0
    for j in range(1, m + 1): pr *= j * j * (1 - a * a) + m * m * x * x
    return x * pr


def _tmid(u, s, P):
    lev = 0.5 * (P[0][2] + P[1][2]); k = np.flatnonzero(s < lev); return u[k[0]] if len(k) else u[-1]


def _plat(u, s):
    P = plateaus(u, s)
    if P and s[-1] < P[-1][2] - 0.005: P.append([len(u) - 1, len(u) - 1, float(s[-1])])
    return P


def _clip(s, m, P):
    """Curve without its first drop (starts on its first plateau)."""
    i1, q = min(P[1][0] + 40, P[1][1]), P[1][2]; s = np.minimum(s, q); s[:i1] = q; k = np.arange(len(s)) < i1
    return s, np.where(k, 1.0, m / m[i1]), [[0, P[1][1], q]] + P[2:]


def _compose(sF, mF, ts, tm, q):
    live = np.minimum.accumulate(ts >= ts[0] - 0.002); n = int(live.sum())
    return np.where(live, ts + (sF - q), ts), np.where(live, mF, mF[n - 1]) * tm


def restart(u, s, m, a_new, alpha, P=None, R=None):
    """The history s (mass m) started from the spin a_new instead: first drop clipped or rescaled and moved in time
    (growth time with the rate ratio; below the old start the run is followed from the time it passes a_new)."""
    s, m = np.array(s, float), np.array(m, float); P = _plat(u, s) if P is None else [list(p) for p in P]
    if not P or P[0][0] > 2: return s + (a_new - s[0]), m
    while len(P) >= 2 and (a_new <= P[1][2] + 1e-6 or P[0][2] - P[1][2] < 1e-3): s, m, P = _clip(s, m, P)
    if len(P) < 2: return s + (a_new - s[0]), m
    a, q, i1 = P[0][2], P[1][2], min(P[1][0] + 40, P[1][1]); md = _mode(q, alpha) if alpha < AMAX else 0; g0, g1 = _gam(a, q, md), _gam(a_new, q, md)
    g = np.clip((s - q) / (a - q), 0.0, 1.0); g[i1:] = 0.0; k = np.arange(len(s)) < i1
    ts = np.minimum(s, q); ts[:i1] = q; mq = m[i1]; mf = np.where(k, np.maximum(m, mq), mq); tm = np.where(k, 1.0, m / mq)
    t = np.exp(u); kk = np.flatnonzero(g < 1 - ONSET); ton = t[kk[0]] if len(kk) else t[-1]
    if g1 <= 0: return _compose(np.full(len(u), a_new), np.ones(len(u)), ts, tm, q)
    R = g0 / g1 if R is None else R
    if a_new < a:
        kk = np.flatnonzero(g < (a_new - q) / (a - q)); ta = max(t[kk[0]] if len(kk) else t[-1], ton); d = R * ton - ta
        up = np.log(np.maximum(t - d, t[0])); sF = np.minimum(a_new, q + (a - q) * np.interp(up, u, g))
        mF = np.minimum(1.0, np.interp(up, u, mf) / np.interp(np.log(ta), u, mf))
    else:
        up = np.log(np.maximum(t - (R - 1) * ton, t[0])); sF = q + (a_new - q) * np.interp(up, u, g)
        mF = 1 - (a_new - q) / (a - q) * (1 - np.interp(up, u, mf))
    return _compose(sF, mF, ts, tm, q)


def a0_blend(u, lo, a_lo, hi, a_hi, a, alpha, virtual=False):
    """History for the initial spin a between two runs of the same alpha and f_a (lo, hi = (spin, mass) curves).
    Both runs are first restarted at a and then blended; a first drop of the upper run that the lower run does not have
    (it starts below that plateau) is taken from the upper run alone, and below that plateau from the lower run alone."""
    w = (a - a_lo) / (a_hi - a_lo); sl, ml = np.array(lo[0], float), np.array(lo[1], float); sh, mh = np.array(hi[0], float), np.array(hi[1], float)
    P = _plat(u, sh); Q = _plat(u, sl)
    while len(P) >= 2 and P[0][2] - P[1][2] < 1e-3: sh, mh, P = _clip(sh, mh, P)
    new = len(P) >= 2 and P[0][0] <= 2 and (P[1][2] > a_lo - DEL or not any(abs(q[2] - P[1][2]) < TOLV for q in Q[1:]))
    if not new:
        if virtual: return restart(u, sl, ml, a, alpha, Q)
        if MODE == 0: return morph_seg(u, sl, sh, w, ml, mh)
        Ra = Rb = 1.0
        if len(Q) >= 2 and len(P) >= 2 and abs(Q[1][2] - P[1][2]) < TOLV and a_lo > Q[1][2] + 1e-3:
            md = _mode(P[1][2], alpha) if alpha < AMAX else 0
            ga, gb, gt = _gam(a_lo, Q[1][2], md), _gam(a_hi, P[1][2], md), _gam(a, (1 - w) * Q[1][2] + w * P[1][2], md)
            if ga > 0 and gb > 0 and gt > 0 and abs(np.log(gb / ga)) > 0.05:
                wp = float(np.clip(np.log(gt / ga) / np.log(gb / ga), 0, 1)); dT = _tmid(u, sh, P) - _tmid(u, sl, Q); Ra, Rb = np.exp(wp * dT), np.exp(-(1 - wp) * dT)
        ra, rb = restart(u, sl, ml, a, alpha, Q, Ra), restart(u, sh, mh, a, alpha, P, Rb); return morph_seg(u, ra[0], rb[0], w, ra[1], rb[1])
    if a > P[1][2] + 1e-9: return restart(u, sh, mh, a, alpha, P)
    vs, vm, VP = _clip(sh, mh, P); return a0_blend(u, (sl, ml), a_lo, (vs, vm), P[1][2], a, alpha, True)


def alpha_retime(u, lo, al_lo, hi, al_hi, alpha, w):
    """Two runs of the same a0 at neighbouring alpha: their first drops are moved by the common factor that corrects the
    log-linear blend of the drop time for the divergence of the growth time at the threshold."""
    Q, P = _plat(u, lo[0]), _plat(u, hi[0])
    if len(P) < 2 or len(Q) < 2 or P[0][0] > 2 or Q[0][0] > 2: return lo, hi
    a0, qa, qb = float(lo[0][0]), Q[1][2], P[1][2]; md = _mode(qa, al_lo)
    if _mode(qb, al_hi) != md or abs(np.log(qa / _acm(al_lo, md)) - np.log(qb / _acm(al_hi, md))) > 0.05: return lo, hi
    qt = (1 - w) * qa * _acm(alpha, md) / _acm(al_lo, md) + w * qb * _acm(alpha, md) / _acm(al_hi, md)
    xa, xb, xt = (a0 - q * _rp(a0) / _rp(q) for q in (qa, qb, qt))
    if min(xa, xb, xt) <= 0: return lo, hi
    C = float(np.clip(-np.log(xt) + (1 - w) * np.log(xa) + w * np.log(xb), -3, 3))
    if abs(C) < 0.02: return lo, hi
    return restart(u, lo[0], lo[1], a0, al_lo, Q, np.exp(C)), restart(u, hi[0], hi[1], a0, al_hi, P, np.exp(C))


YONLY = True
XR, XS = 1.3, 0.012      # threshold handling along alpha: ratio of the distances to the threshold; a drop below XS counts as absent


def _first(u, s, alpha):
    """First drop of a run that starts on a plateau and ends at a superradiance threshold: plateaus, mode."""
    P = _plat(u, s)
    if len(P) < 2 or P[0][0] > 2 or P[0][2] - P[1][2] < 3e-3: return None
    md = _mode(P[1][2], alpha)
    return (P, md) if abs(np.log(P[1][2] / _acm(alpha, md))) < 0.05 else None


def _to_alpha(u, s, m, P, md, al0, alpha, p=None):
    """Run at al0 moved to alpha: spins scaled with the threshold, first drop moved in time with the rate ratio."""
    k = _acm(alpha, md) / _acm(al0, md); a0 = float(s[0]); mm = md if max(al0, alpha) < AMAX else 0
    g0, g1 = _gam(a0, P[1][2], mm), _gam(a0, P[1][2] * k, mm)
    R = (al0 / alpha) ** (4 * md + 5 if p is None else p) * g0 / g1 if g1 > 0 else None
    return restart(u, np.asarray(s, float) * k, m, a0, alpha, [[q[0], q[1], q[2] * k] for q in P], R)


def alpha_blend(u, A, alA, B, alB, alpha, w, pA=None, pB=None):
    """Two runs of the same a0 at neighbouring alpha blended at alpha (w = weight of B). Where the first drop ends at a threshold
    that moves with alpha both runs are first moved to alpha; a first drop that only one run has is taken from that run alone."""
    fa, fb = _first(u, A[0], alA), _first(u, B[0], alB); plain = lambda: morph_seg(u, A[0], B[0], w, A[1], B[1])
    if not fa and not fb: return plain()
    if fa and fb and fa[1] == fb[1]:
        a0 = float(A[0][0]); xa, xb = (a0 - P[1][2] * _rp(a0) / _rp(P[1][2]) for P in (fa[0], fb[0]))
        if min(xa, xb) <= 0 or max(xa, xb) / min(xa, xb) < XR: return plain()
        ra, rb = _to_alpha(u, A[0], A[1], fa[0], fa[1], alA, alpha, pA), _to_alpha(u, B[0], B[1], fb[0], fb[1], alB, alpha, pB)
        return morph_seg(u, ra[0], rb[0], w, ra[1], rb[1])
    if fa and fb and abs(fa[0][1][2] - fb[0][1][2]) < 0.03: return plain()
    X, fx, alX, pX, Y, fy, alY, pY, wy = (A, fa, alA, pA, B, fb, alB, pB, w) if fa and (not fb or fa[0][1][2] > fb[0][1][2]) else (B, fb, alB, pB, A, fa, alA, pA, 1 - w)
    P, md = fx; a0 = float(X[0][0]); qy = P[1][2] * _acm(alY, md) / _acm(alX, md)
    if a0 - qy * _rp(a0) / _rp(qy) > XS: return plain()                       # the other run should have this drop too
    xs, xm = _to_alpha(u, X[0], X[1], P, md, alX, alpha, pX); PT = _plat(u, xs); qt = P[1][2] * _acm(alpha, md) / _acm(alX, md)
    if YONLY and a0 - qt * _rp(a0) / _rp(qt) < 1e-4: return _to_alpha(u, Y[0], Y[1], fy[0], fy[1], alY, alpha, pY) if fy else (Y[0], Y[1])     # no such drop at alpha: follow the run without it
    if a0 - qt * _rp(a0) / _rp(qt) < 1e-4 or len(PT) < 2 or PT[0][0] > 2 or PT[0][2] - PT[1][2] < 1e-3: return morph_seg(u, xs, Y[0], wy, xm, Y[1])
    q = PT[1][2]; i1 = min(PT[1][0] + 40, PT[1][1]); sF = np.maximum(xs, q); sF[i1:] = q; mF = np.array(xm); mF[i1:] = xm[i1]
    ts, tm, _ = _clip(xs, xm, PT); t2 = morph_seg(u, ts, Y[0], wy, tm, Y[1])
    return _compose(sF, mF, np.minimum(t2[0], q), t2[1], q)
