#!/usr/bin/env python3
"""Reads the router log of pim-route (docs/PLAN.md step 9.2b) and reports how the experts are used, how loaded 4 nodes
are under a placement, and writes a placement and a per-expert dtype plan (src/expert_plan.hpp).

  route-analysis.py corpus.route [--train-prefix train-] [--held-prefix held-] [--nodes 4]
                    [--placement-out placement.json] [--budget-gb 3.0] [--plan-out plan] [--iterations 8000]

Segments whose name starts with the train prefix fit the placement and the plan; the held-out ones only score them.
With --plan-out P it writes P-both.plan (q3k for the most-used experts of a node, q2k for the rest, both matrices) and
P-down.plan (down at q3k for all experts, gate_up q3k for the most-used)."""
import argparse, json, os, struct
import numpy as np

def load(path):
    f = open(path, 'rb').read()
    assert f[:4] == b'PIMR'
    L, K, E, S = struct.unpack_from('<4I', f, 4)
    off, segs = 20, {}
    for _ in range(S):
        if off + 4 > len(f): break
        n, = struct.unpack_from('<I', f, off); name = os.path.basename(f[off + 4:off + 4 + n].decode()); off += 4 + n
        T, = struct.unpack_from('<I', f, off); off += 4
        if off + T * L * K * 6 > len(f): break
        ids = np.frombuffer(f, '<u2', T * L * K, off).reshape(T, L, K).astype(np.int64); off += T * L * K * 2
        w = np.frombuffer(f, '<f4', T * L * K, off).reshape(T, L, K); off += T * L * K * 4
        segs[name] = (ids, w)
    return L, K, E, segs

def cat(segs, prefix):
    sel = [v for k, v in segs.items() if k.startswith(prefix)]
    return np.concatenate([v[0] for v in sel]), np.concatenate([v[1] for v in sel])

def usage(ids, w, E):
    T, L, K = ids.shape
    cnt, wt = np.zeros((L, E)), np.zeros((L, E))
    for l in range(L):
        cnt[l] = np.bincount(ids[:, l].ravel(), minlength=E)
        wt[l] = np.bincount(ids[:, l].ravel(), weights=w[:, l].ravel(), minlength=E)
    return cnt, wt

def loads(ids, node_of, nodes):
    """[T, L, nodes]: how many of a token's chosen experts each node holds, per layer."""
    T, L, K = ids.shape
    node = node_of[np.arange(L)[None, :, None], ids]
    return (node[..., None] == np.arange(nodes)).sum(2)

def balance_row(name, ids, node_of, nodes):
    c = loads(ids, node_of, nodes)
    m = c.max(2)                       # per token and layer: what the layer's slowest node does
    tot = m.sum(1)                     # per token: the sum over layers (the decode time, in experts)
    ideal = ids.shape[2] // nodes * ids.shape[1]
    print(f"  {name:34s} max/layer mean {m.mean():.3f} p90 {np.percentile(m, 90):.0f} p99 {np.percentile(m, 99):.0f} | "
          f"per token sum over {ids.shape[1]} layers: mean {tot.mean():.1f} p90 {np.percentile(tot, 90):.1f} ({tot.mean() / ideal:.2f}x the ideal {ideal})")
    return m.mean()

def local_search(ids_l, node_of_l, nodes, iterations, rng):
    """Swap experts between nodes while the mean over tokens of the largest node load does not rise."""
    T, K = ids_l.shape
    ar = np.arange(nodes)
    def cost(a): return (a[ids_l][..., None] == ar).sum(1).max(1).mean()
    a, best = node_of_l.copy(), cost(node_of_l)
    for _ in range(iterations):
        i, j = rng.integers(len(a), size=2)
        if a[i] == a[j]: continue
        a[i], a[j] = a[j], a[i]
        c = cost(a)
        if c <= best: best = c
        else: a[i], a[j] = a[j], a[i]
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('route'); ap.add_argument('--train-prefix', default='train-'); ap.add_argument('--held-prefix', default='held-')
    ap.add_argument('--nodes', type=int, default=4); ap.add_argument('--iterations', type=int, default=8000)
    ap.add_argument('--placement-out'); ap.add_argument('--plan-out'); ap.add_argument('--budget-gb', type=float, default=3.0)
    ap.add_argument('--no-search', action='store_true')
    a = ap.parse_args()
    L, K, E, segs = load(a.route)
    tr, trw = cat(segs, a.train_prefix); ho, how = cat(segs, a.held_prefix)
    N = a.nodes
    print(f"{L} layers, {E} experts, top-{K}; train {len(tr)} tokens in {sum(k.startswith(a.train_prefix) for k in segs)} texts, "
          f"held out {len(ho)} tokens in {sum(k.startswith(a.held_prefix) for k in segs)} texts")
    cnt, wt = usage(tr, trw, E)
    hcnt, hwt = usage(ho, how, E)

    print("\nusage: share of a layer's routings on its N most-used experts (mean over layers [min..max]); held-out text, "
          "with the experts ranked on the train text")
    for n in (8, 16, 32, 64, 128, 192):
        s = np.sort(cnt, 1)[:, ::-1][:, :n].sum(1) / cnt.sum(1)
        top = np.argsort(-cnt, 1)[:, :n]
        h = np.take_along_axis(hcnt, top, 1).sum(1) / hcnt.sum(1)
        print(f"  top {n:3d} of {E}: {s.mean() * 100:5.1f}% [{s.min() * 100:.1f}..{s.max() * 100:.1f}]   held out {h.mean() * 100:5.1f}%   (uniform: {n / E * 100:.1f}%)")
    p = cnt / cnt.sum(1, keepdims=True)
    ent = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1) / np.log(E)
    print(f"  entropy / uniform entropy: mean {ent.mean():.3f} [{ent.min():.3f}..{ent.max():.3f}]; experts never routed in train: "
          f"{(cnt == 0).sum()} of {L * E}; routings per expert and layer: mean {cnt.sum() / (L * E):.0f}, max {cnt.max():.0f}")
    by_layer = np.argsort(-cnt.sum(1))
    print(f"  most concentrated layers (top-32 share): " +
          ", ".join(f"{l}:{np.sort(cnt[l])[::-1][:32].sum() / cnt[l].sum() * 100:.0f}%" for l in np.argsort(-(np.sort(cnt, 1)[:, ::-1][:, :32].sum(1) / cnt.sum(1)))[:5]))

    rng = np.random.default_rng(0)
    contiguous = np.tile(np.arange(E) * N // E, (L, 1))
    placements = {'contiguous (0-63, 64-127, ..)': contiguous, 'interleaved (e mod nodes)': np.tile(np.arange(E) % N, (L, 1))}
    snake = np.zeros((L, E), int)
    pat = np.array([0, 1, 2, 3, 3, 2, 1, 0] * (E // 8 + 1))[:E] if N == 4 else np.arange(E) % N
    for l in range(L): snake[l, np.argsort(-cnt[l], kind='stable')] = pat
    placements['usage snake (balanced by use)'] = snake
    if not a.no_search:
        found = np.zeros((L, E), int)
        for l in range(L):
            found[l] = local_search(tr[:, l], snake[l], N, a.iterations, rng)
        placements['snake + swap search on co-use'] = found
    rand = [np.stack([rng.permutation(contiguous[l]) for l in range(L)]) for _ in range(5)]

    print(f"\nload balance over {N} nodes (experts of a token's top-{K} on the busiest node; ideal {K // N} per layer)")
    for part, (ids) in (('train', tr), ('HELD OUT', ho)):
        print(f" {part}:")
        for name, pl in placements.items(): balance_row(name, ids, pl, N)
        m = np.mean([loads(ids, r, N).max(2).mean() for r in rand])
        print(f"  {'random equal split (mean of 5)':34s} max/layer mean {m:.3f}")

    if a.placement_out:
        best = placements.get('snake + swap search on co-use', snake)
        json.dump({'nodes': N, 'node_of': best.tolist(), 'contiguous': False}, open(a.placement_out, 'w'))
    if a.plan_out:
        pl = placements.get('snake + swap search on co-use', snake) if a.placement_out else contiguous
        for which, label in ((contiguous, 'contiguous'), (pl, 'searched')):
            write_plans(a, which, cnt, wt, hwt, L, E, N, label)

def write_plans(a, node_of, cnt, wt, hwt, L, E, N, label):
    # bytes of one matrix: gate_up 2*512*2048 weights, down 2048*512
    GU, DN = 2 * 512 * 2048, 2048 * 512
    b = lambda n, bpw: n * bpw / 8
    q2, q3 = 2.375, 3.1875
    budget = a.budget_gb * 1e9
    score = wt / wt.sum(1, keepdims=True)          # a layer's share of routing weight, so layers compare
    for mode in ('both', 'down'):
        base = b(GU, q2) + b(DN, q3 if mode == 'down' else q2)
        up = (b(GU, q3) - b(GU, q2)) + (0 if mode == 'down' else b(DN, q3) - b(DN, q2))
        lines = [f"default q2k {'q3k' if mode == 'down' else 'q2k'}"]
        per_node, hot, mass_train, mass_held = [], 0, 0, 0
        picked = np.zeros((L, E), bool)
        for n in range(N):
            members = [(score[l, e], l, e) for l in range(L) for e in range(E) if node_of[l, e] == n]
            spare = budget - base * len(members)
            k = max(0, int(spare // up))
            for s, l, e in sorted(members, key=lambda t: -t[0])[:k]: picked[l, e] = True
            per_node.append(base * len(members) + up * min(k, len(members)))
        for l in range(L):
            for e in range(E):
                if picked[l, e]: lines.append(f"{l} {e} q3k q3k")
        out = f"{a.plan_out}-{mode}-{label}.plan"
        open(out, 'w').write("# written by tools/route-analysis.py: " + f"{mode}, {label} placement, {a.budget_gb} GB per node\n" + "\n".join(lines) + "\n")
        hs = hwt / hwt.sum(1, keepdims=True)
        print(f"\nplan {out}: {picked.sum()} of {L * E} experts at q3k ({picked.mean() * 100:.1f}%); bytes per node " +
              ", ".join(f"{x / 1e9:.3f}" for x in per_node) + f" GB; share of routing weight on q3k experts: train {np.mean((score * picked).sum(1)) * 100:.1f}%, held out {np.mean((hs * picked).sum(1)) * 100:.1f}%")

if __name__ == '__main__':
    main()
