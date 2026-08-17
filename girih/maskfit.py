import numpy as np

from .group import tables


def round_to_odd(x):
    k = np.rint((np.asarray(x, dtype=np.float64) - 1.0) / 2.0)
    return (2 * k + 1).astype(np.int64)


def gap_cost_vec(gaps, K, w):
    return (np.maximum(gaps - K, 0) + w - 1) // w


def total_cost(cnt, K, w, M):
    idx = np.flatnonzero(cnt)
    if idx.size == 0:
        return 0
    gaps = np.append(np.diff(idx), M - idx[-1])
    tail = (int(idx[0]) + w - 1) // w
    return int(np.sum(gap_cost_vec(gaps, K, w))) + tail


def _neighbours(occ_idx, p, M):
    L = occ_idx.size
    i = np.searchsorted(occ_idx, p, side="left")
    prev = occ_idx[(i - 1) % L]
    at = occ_idx[i % L] == p
    nxt = occ_idx[(i + np.where(at, 1, 0)) % L]
    return prev, nxt, at


def _gc(x, K, w, M):
    x = np.where(x <= 0, M, x)
    return (np.maximum(x - K, 0) + w - 1) // w


def maskfit(atilde, N, K, w, budget, J=3, g=5, refine=10):
    twoN = 2 * N
    M = N // 2
    dl, _, _ = tables(N, g)
    a0 = round_to_odd(atilde)
    e0 = a0 - np.asarray(atilde, dtype=np.float64)
    a0 = a0 % twoN
    n = a0.size
    cp = [a0]
    ce = [e0]
    for j in range(1, J + 1):
        cp.append((a0 + 2 * j) % twoN)
        ce.append(e0 + 2 * j)
        cp.append((a0 - 2 * j) % twoN)
        ce.append(e0 - 2 * j)
    cp = np.array(cp)
    ce = np.array(ce)
    ct = dl[cp]
    d2 = ce ** 2 - e0 ** 2
    C = cp.shape[0]
    cur_pos = a0.copy()
    cur_t = dl[a0].copy()
    cnt = np.bincount(cur_t, minlength=M)
    used = float(np.sum(e0 ** 2))
    cost = total_cost(cnt, K, w, M)
    moves = 0
    jj = np.repeat(np.arange(n)[None, :], C, axis=0)
    best_single = (0, None)
    start_cost = cost
    while cost > 0:
        occ_idx = np.flatnonzero(cnt)
        if occ_idx.size < 2:
            break
        src_t = cur_t[jj]
        dst_t = ct
        valid = (dst_t != src_t) & (d2 > 1e-12) & (used + d2 <= budget)
        if not valid.any():
            break
        sel = np.argwhere(valid)
        cc = sel[:, 0]
        ci = sel[:, 1]
        dst = ct[cc, ci]
        src = cur_t[ci]
        pv, nx, at = _neighbours(occ_idx, dst, M)
        add_delta = np.where(
            at, 0,
            _gc((dst - pv) % M, K, w, M) + _gc((nx - dst) % M, K, w, M)
            - _gc((nx - pv) % M, K, w, M))
        pv2, nx2, _ = _neighbours(occ_idx, src, M)
        single = cnt[src] == 1
        rem_delta = np.where(
            single,
            _gc((nx2 - pv2) % M, K, w, M) - _gc((src - pv2) % M, K, w, M)
            - _gc((nx2 - src) % M, K, w, M), 0)
        tmin = int(occ_idx[0])
        old_tail = (tmin + w - 1) // w
        new_tail = (np.minimum(dst, tmin) + w - 1) // w
        tail_delta = new_tail - old_tail
        gain = -(add_delta + rem_delta + tail_delta)
        cost_i = d2[cc, ci]
        ratio = np.where(gain > 0, gain / cost_i, -1.0)
        order = np.argsort(-ratio)[:refine]
        best = None
        best_ratio = 0.0
        for k in order:
            if ratio[k] <= 0:
                break
            s0, d0 = int(src[k]), int(dst[k])
            cnt[s0] -= 1
            cnt[d0] += 1
            nc = total_cost(cnt, K, w, M)
            cnt[s0] += 1
            cnt[d0] -= 1
            gn = cost - nc
            if moves == 0 and gn > best_single[0]:
                best_single = (gn, (int(cc[k]), int(ci[k]), s0, d0,
                                    float(cost_i[k]), nc))
            if gn > 0 and gn / cost_i[k] > best_ratio:
                best_ratio = gn / cost_i[k]
                best = (int(cc[k]), int(ci[k]), s0, d0, float(cost_i[k]), nc)
        if best is None:
            break
        c, i, s0, d0, dn, nc = best
        cnt[s0] -= 1
        cnt[d0] += 1
        cur_t[i] = d0
        cur_pos[i] = cp[c, i]
        used += dn
        cost = nc
        moves += 1
    if best_single[1] is not None and start_cost - best_single[0] < cost:
        c, i, s0, d0, dn, nc = best_single[1]
        pos2 = a0.copy()
        pos2[i] = cp[c, i]
        return pos2, float(np.sum(e0 ** 2)) + dn, nc, 1
    return cur_pos, used, cost, moves


def modswitch_real(a_int, Qks, N):
    return np.asarray(a_int, dtype=np.float64) * (2.0 * N) / float(Qks)
