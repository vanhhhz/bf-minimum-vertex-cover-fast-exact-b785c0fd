import os
import sys


def solve_graph(n: int, adj: list[int]) -> int:
    # Compute Minimum Vertex Cover size = n - Maximum Independent Set size.
    rem = (1 << n) - 1
    mis = 0

    # Bitmask lookup: 1 << v -> v is fast via .bit_length() - 1
    # Helper: solve a single connected component `comp` (subset of `rem`)
    def solve_component(comp: int, g: list[int]) -> int:
        # Iterative exact reductions on `comp`:
        # 1. deg 0 -> mis += 1, remove
        # 2. deg 1 -> mis += 1, remove v and neighbor
        # 3. deg 2 -> if neighbors adjacent: mis += 1, remove v,u,w;
        #             else fold {v,u,w} into u, mis += 1
        # 4. dominance: if adj[u] & ~(adj[v] | (1<<v)) == 0 for v in adj[u], remove v
        add = 0
        # Work on local copy of adjacency restricted to comp
        # First mask g to comp
        tmp = comp
        while tmp:
            b = tmp & -tmp
            tmp ^= b
            v = b.bit_length() - 1
            g[v] &= comp

        while True:
            changed = False
            # Pass 1: deg 0, 1, 2
            tmp = comp
            while tmp:
                b = tmp & -tmp
                tmp ^= b
                if not (comp & b):
                    continue
                v = b.bit_length() - 1
                nv = g[v]
                if not nv:
                    comp ^= b
                    add += 1
                    changed = True
                elif not (nv & (nv - 1)):
                    # deg 1
                    u = nv.bit_length() - 1
                    comp ^= b | nv
                    add += 1
                    # remove u from its neighbors
                    nu = g[u] ^ b
                    while nu:
                        nb = nu & -nu
                        nu ^= nb
                        g[nb.bit_length() - 1] ^= nv
                    g[u] = 0
                    g[v] = 0
                    changed = True
                else:
                    b1 = nv & -nv
                    nv2 = nv ^ b1
                    if not (nv2 & (nv2 - 1)):
                        # deg 2: neighbors u (b1) and w (nv2)
                        u = b1.bit_length() - 1
                        w = nv2.bit_length() - 1
                        if g[u] & nv2:
                            # triangle tip (simplicial): take v, remove v, u, w
                            comp ^= b | b1 | nv2
                            add += 1
                            rm = b | b1 | nv2
                            # remove u and w from their neighbors outside rm
                            nu = g[u] & ~rm
                            while nu:
                                nb = nu & -nu
                                nu ^= nb
                                g[nb.bit_length() - 1] ^= b1
                            nw = g[w] & ~rm
                            while nw:
                                nb = nw & -nw
                                nw ^= nb
                                g[nb.bit_length() - 1] ^= nv2
                            g[v] = g[u] = g[w] = 0
                            changed = True
                        else:
                            # degree-2 folding: contract {v, u, w} into u
                            comp ^= b | nv2
                            add += 1
                            nu = g[u] ^ b
                            nw = g[w] ^ b
                            # remove w from its neighbors, connect them to u
                            t = nw
                            while t:
                                nb = t & -t
                                t ^= nb
                                wi = nb.bit_length() - 1
                                g[wi] = (g[wi] ^ nv2) | b1
                            g[u] = nu | nw
                            g[v] = 0
                            g[w] = 0
                            changed = True

            if changed:
                continue

            # Pass 2: Dominance (for adjacent u, v: if N[u] subset N[v], delete v)
            tmp = comp
            while tmp:
                b = tmp & -tmp
                tmp ^= b
                if not (comp & b):
                    continue
                u = b.bit_length() - 1
                nu = g[u]
                t = nu
                while t:
                    vb = t & -t
                    t ^= vb
                    v = vb.bit_length() - 1
                    if not (nu & ~(g[v] | vb)):
                        # N[u] <= N[v]: remove v
                        comp ^= vb
                        nv = g[v]
                        while nv:
                            nb = nv & -nv
                            nv ^= nb
                            g[nb.bit_length() - 1] ^= vb
                        g[v] = 0
                        changed = True
                        break
                if changed:
                    break

            if not changed:
                break

        if not comp:
            return add

        # Re-split into connected components after reductions (and check bipartiteness)
        res = add
        rem_c = comp
        while rem_c:
            lsb = rem_c & -rem_c
            sub = lsb
            side0 = lsb
            side1 = 0
            layer = lsb
            is_bip = True
            while layer:
                nxt = 0
                t = layer
                while t:
                    b = t & -t
                    t ^= b
                    nxt |= g[b.bit_length() - 1]
                nxt &= rem_c
                if nxt & side0:
                    is_bip = False
                nxt &= ~sub
                sub |= nxt
                side1 |= nxt
                side0, side1 = side1, side0
                layer = nxt
            rem_c ^= sub

            k = sub.bit_count()
            if k <= 2:
                res += 1
                continue
            if is_bip:
                res += k - bipartite_matching(side0, side1, g)
                continue

            # Check if clique or cycle
            all_k_minus_1 = True
            all_2 = True
            t = sub
            while t:
                b = t & -t
                t ^= b
                d = g[b.bit_length() - 1].bit_count()
                if d != k - 1:
                    all_k_minus_1 = False
                if d != 2:
                    all_2 = False
                if not all_k_minus_1 and not all_2:
                    break
            if all_k_minus_1:
                res += 1
                continue
            if all_2:
                res += k >> 1
                continue

            res += bbmc_mis(sub, g)

        return res

    def bipartite_matching(side0: int, side1: int, g: list[int]) -> int:
        # Put smaller side on left
        if side0.bit_count() > side1.bit_count():
            side0, side1 = side1, side0
        match_r = {}
        # Greedy initial matching
        matched_l = 0
        matched_r = 0
        t = side0
        while t:
            b = t & -t
            t ^= b
            u = b.bit_length() - 1
            avail = g[u] & ~matched_r
            if avail:
                rb = avail & -avail
                matched_l |= b
                matched_r |= rb
                match_r[rb] = u

        # Kuhn augmenting paths for unmatched vertices in side0
        unmatched = side0 ^ matched_l
        ans = matched_l.bit_count()
        while unmatched:
            b = unmatched & -unmatched
            unmatched ^= b
            u0 = b.bit_length() - 1
            visited = 0

            def dfs(u: int) -> bool:
                nonlocal visited
                cand = g[u] & ~visited
                while cand:
                    rb = cand & -cand
                    cand ^= rb
                    visited |= rb
                    if rb not in match_r or dfs(match_r[rb]):
                        match_r[rb] = u
                        return True
                return False

            if dfs(u0):
                ans += 1
        return ans

    def bbmc_mis(sub: int, g: list[int]) -> int:
        # Relabel vertices of `sub` to 0..k-1 in degeneracy order of complement
        # (equivalently: repeatedly pick vertex of MAX degree in G, place at end)
        k = sub.bit_count()
        order = [0] * k
        active = sub
        for pos in range(k - 1, -1, -1):
            best_v = -1
            best_d = -1
            t = active
            while t:
                b = t & -t
                t ^= b
                v = b.bit_length() - 1
                d = (g[v] & active).bit_count()
                if d > best_d:
                    best_d = d
                    best_v = v
            order[pos] = best_v
            active ^= 1 << best_v

        # Build compact k-vertex adjacency and non-adjacency bitmasks
        full = (1 << k) - 1
        pos_map = [0] * n
        for i, v in enumerate(order):
            pos_map[v] = 1 << i
        cadj = [0] * k
        cnon = [0] * k
        for i, v in enumerate(order):
            m = 0
            nv = g[v] & sub
            while nv:
                b = nv & -nv
                nv ^= b
                m |= pos_map[b.bit_length() - 1]
            cadj[i] = m
            cnon[i] = full ^ (1 << i) ^ m

        # Deterministic greedy min-degree MIS for strong initial lower bound
        best = 0
        rem_g = full
        while rem_g:
            best_i = -1
            best_d = k
            t = rem_g
            while t:
                b = t & -t
                t ^= b
                i = b.bit_length() - 1
                d = (cadj[i] & rem_g).bit_count()
                if d < best_d:
                    best_d = d
                    best_i = i
                    if d == 0:
                        break
            best += 1
            rem_g &= cnon[best_i]

        # Threshold-coloring BBMC search
        def expand(p: int, cur: int) -> None:
            nonlocal best
            need = best - cur
            rem_p = p
            c = 0
            while rem_p and c < need:
                cand = rem_p
                while cand:
                    b = cand & -cand
                    rem_p ^= b
                    cand &= cadj[b.bit_length() - 1]
                c += 1
            if not rem_p:
                return

            # Collect remaining color classes above `need`
            classes = []
            while rem_p:
                cand = rem_p
                cls = 0
                while cand:
                    b = cand & -cand
                    rem_p ^= b
                    cls |= b
                    cand &= cadj[b.bit_length() - 1]
                classes.append(cls)

            q = p
            c_idx = need + len(classes)
            for idx in range(len(classes) - 1, -1, -1):
                if cur + c_idx <= best:
                    return
                cls = classes[idx]
                while cls:
                    b = cls & -cls
                    cls ^= b
                    q ^= b
                    nxt = q & cnon[b.bit_length() - 1]
                    if nxt:
                        if cur + 1 + nxt.bit_count() > best:
                            expand(nxt, cur + 1)
                    else:
                        if cur + 1 > best:
                            best = cur + 1
                    if cur + c_idx <= best:
                        return
                c_idx -= 1

        expand(full, 0)
        return best

    # Top-level connected component decomposition + bipartiteness check
    g = adj[:]
    while rem:
        lsb = rem & -rem
        if not g[lsb.bit_length() - 1]:
            rem ^= lsb
            mis += 1
            continue
        comp = lsb
        side0 = lsb
        side1 = 0
        layer = lsb
        is_bip = True
        while layer:
            nxt = 0
            t = layer
            while t:
                b = t & -t
                t ^= b
                nxt |= g[b.bit_length() - 1]
            nxt &= rem
            if nxt & side0:
                is_bip = False
            nxt &= ~comp
            comp |= nxt
            side1 |= nxt
            side0, side1 = side1, side0
            layer = nxt
        rem ^= comp

        k = comp.bit_count()
        if k == 2:
            mis += 1
        elif is_bip:
            mis += k - bipartite_matching(side0, side1, g)
        else:
            mis += solve_component(comp, g)

    return n - mis


def main() -> None:
    if len(sys.argv) == 3:
        in_path = sys.argv[1]
        out_path = sys.argv[2]
    else:
        in_path = ""
        out_path = ""
        for name in os.listdir("/input"):
            if name.endswith(".in"):
                in_path = "/input/" + name
                out_path = "/output/" + name[:-3] + ".out"
                break

    with open(in_path, "rb") as f:
        tokens = f.read().split()

    it = map(int, tokens)
    t = next(it)
    out = [None] * t
    for gi in range(t):
        n = next(it)
        m = next(it)
        if m == 0:
            out[gi] = "0"
            continue
        adj = [0] * n
        bits = [1 << i for i in range(n)]
        for _ in range(m):
            u = next(it)
            v = next(it)
            if u != v:
                adj[u] |= bits[v]
                adj[v] |= bits[u]
        out[gi] = str(solve_graph(n, adj))

    with open(out_path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
