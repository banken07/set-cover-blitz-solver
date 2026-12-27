# Exact set cover, least CPU: dominated-set and element-domination
# reduction, rarity relabelling, greedy upper bound, then iterative
# deepening decision search pruned by two dual-ascent weight bounds
# (byte-table weight sums), a packing bound near the leaves, a
# minimum-gain filter, and a transposition table on uncovered masks.
import os, sys, math
sys.setrecursionlimit(10000)
NODES = [0]

def solve_one(U, masks):
    full0 = (1 << U) - 1
    masks = [m for m in masks if m]
    union = 0
    for m in masks: union |= m
    if union != full0:
        return -1
    masks = list(set(masks))
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept
    # element domination drop
    while True:
        elem_sets = [[] for _ in range(U)]
        for idx, m in enumerate(masks):
            mm = m
            while mm:
                lsb = mm & -mm
                elem_sets[lsb.bit_length() - 1].append(idx)
                mm ^= lsb
        eset = [set(s) for s in elem_sets]
        drop = 0
        for e in range(U):
            if not elem_sets[e]:
                continue
            for f in range(U):
                if f != e and elem_sets[f] and eset[f] <= eset[e] and (eset[f] != eset[e] or f < e):
                    drop |= 1 << e
                    break
        if not drop:
            break
        masks = [m & ~drop for m in masks]
        masks = [m for m in masks if m]
    live = [e for e in range(U) if any(m >> e & 1 for m in masks)]
    # relabel live elements by rarity ascending -> rarest is bit 0
    deg = {e: 0 for e in live}
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            if e in deg: deg[e] += 1
            mm ^= lsb
    live.sort(key=lambda e: deg[e])
    remap = {e: i for i, e in enumerate(live)}
    V = len(live)
    nmasks = []
    for m in masks:
        nm = 0; mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            if e in remap: nm |= 1 << remap[e]
            mm ^= lsb
        if nm: nmasks.append(nm)
    masks = list(set(nmasks))
    full = (1 << V) - 1
    # greedy UB
    def greedy():
        unc = full; chosen = []
        while unc:
            best = None; bestg = -1
            for m in masks:
                g = (m & unc).bit_count()
                if g > bestg:
                    bestg = g; best = m
            chosen.append(best); unc &= ~best
        i = 0
        while i < len(chosen):
            cov = 0
            for j, m in enumerate(chosen):
                if j != i: cov |= m
            if cov == full:
                chosen.pop(i)
            else:
                i += 1
        return len(chosen)
    best = greedy()
    maxsz = max(m.bit_count() for m in masks)
    elem_sets = [[] for _ in range(V)]
    for idx, m in enumerate(masks):
        mm = m
        while mm:
            lsb = mm & -mm
            elem_sets[lsb.bit_length() - 1].append(idx)
            mm ^= lsb
    co = [0] * V
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            co[lsb.bit_length() - 1] |= m
            mm ^= lsb
    # dual ascent rarest-first (bit order) and reverse; keep better
    def dual(order):
        w = [0.0] * V
        slack = [1.0] * len(masks)
        for e in order:
            cand = elem_sets[e]
            d = min(slack[i] for i in cand)
            if d > 0:
                w[e] = d
                for i in cand:
                    slack[i] -= d
        return w
    w1 = dual(range(V))
    w2 = dual(range(V - 1, -1, -1))
    if sum(w2) > sum(w1):
        w1, w2 = w2, w1
    # byte weight tables for w1 and w2
    def tables(w):
        tabs = []
        for b in range(5):
            tab = [0.0] * 256
            for v in range(256):
                s = 0.0
                for bit in range(8):
                    e = b * 8 + bit
                    if v >> bit & 1 and e < V:
                        s += w[e]
                tab[v] = s
            tabs.append(tab)
        return tabs
    t1 = tables(w1); t2 = tables(w2)
    tot1 = sum(w1); tot2 = sum(w2)
    lb = max(-(-V // maxsz), math.ceil(tot1 - 1e-9))
    pack = 0; blocked = 0
    for e in range(V):
        if not (blocked >> e) & 1:
            pack += 1; blocked |= co[e]
    lb = max(lb, pack)
    if lb >= best:
        return best
    seen = {}
    M = masks; ES = elem_sets
    t10, t11, t12, t13, t14 = t1
    t20, t21, t22, t23, t24 = t2
    def dfs(unc, rem, s1, s2):
        NODES[0] += 1
        if unc == 0:
            return True
        if rem == 0 or s1 > rem + 1e-9 or s2 > rem + 1e-9:
            return False
        cnt = unc.bit_count()
        if cnt > rem * maxsz:
            return False
        prev = seen.get(unc)
        if prev is not None and prev >= rem:
            return False
        seen[unc] = rem
        if rem <= 5:
            pack = 0; blocked = 0; u = unc
            while u:
                lsb = u & -u; e2 = lsb.bit_length() - 1; u ^= lsb
                if not (blocked >> e2) & 1:
                    pack += 1
                    if pack > rem:
                        return False
                    blocked |= co[e2]
        e = (unc & -unc).bit_length() - 1
        gmin = cnt - (rem - 1) * maxsz
        cand = []
        for i in ES[e]:
            g = (M[i] & unc).bit_count()
            if g >= gmin:
                cand.append((-g, i))
        cand.sort()
        for _, i in cand:
            m = M[i]
            removed = unc & m
            r1 = t10[removed & 255] + t11[(removed >> 8) & 255] + t12[(removed >> 16) & 255] + t13[(removed >> 24) & 255] + t14[removed >> 32]
            r2 = t20[removed & 255] + t21[(removed >> 8) & 255] + t22[(removed >> 16) & 255] + t23[(removed >> 24) & 255] + t24[removed >> 32]
            if dfs(unc & ~m, rem - 1, s1 - r1, s2 - r2):
                return True
        return False
    for K in range(lb, best):
        seen.clear()
        if dfs(full, K, tot1, tot2):
            return K
    return best

def main():
    inp = None
    try:
        for n in os.listdir('/input'):
            if n.endswith('.in'):
                inp = '/input/' + n; break
    except OSError:
        pass
    data = open(inp, 'rb').read() if inp else sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    T = nums[0]; i = 1; out = []
    for _ in range(T):
        U = nums[i]; Mm = nums[i + 1]; i += 2
        masks = []
        for _ in range(Mm):
            k = nums[i]; i += 1; m = 0
            for _ in range(k):
                m |= 1 << nums[i]; i += 1
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    text = '\n'.join(out) + '\n'
    if inp:
        os.makedirs('/output', exist_ok=True)
        with open('/output/' + os.path.basename(inp)[:-3] + '.out', 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    if os.environ.get('NODES'):
        print('nodes', NODES[0], file=sys.stderr)

if __name__ == '__main__':
    main()
