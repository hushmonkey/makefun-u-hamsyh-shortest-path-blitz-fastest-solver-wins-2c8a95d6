import os
from heapq import heappop, heappush

# Shortest-path queries: group queries by source, dedupe targets, one
# early-stopping Dijkstra per source. Self-loops are dropped at build time
# (non-negative weights can never improve a distance). Distances are exact
# Python integers; weights up to 1e12, paths up to ~1e16, beyond float53.


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        name = os.listdir(in_dir)[0]
    except OSError:
        name = "input.in"
    in_path = os.path.join(in_dir, name)
    stem = name[:-3] if name.endswith(".in") else name
    out_path = os.path.join(out_dir, stem + ".out")

    with open(in_path, "rb") as fh:
        ints = list(map(int, fh.read().split()))
    n, m, q = ints[0], ints[1], ints[2]
    ans = [-1] * q

    # Group queries by source -> {target: [query indices]}; s == t is 0.
    groups = {}
    p = 1 + 2 + 3 * m
    for qi in range(q):
        s = ints[p]
        t = ints[p + 1]
        p += 2
        if s == t:
            ans[qi] = 0
            continue
        td = groups.get(s)
        if td is None:
            groups[s] = {t: [qi]}
        else:
            lst = td.get(t)
            if lst is None:
                td[t] = [qi]
            else:
                lst.append(qi)

    if m:
        adj = [[] for _ in range(n)]
        i = 1 + 2
        for _ in range(m):
            u = ints[i]
            v = ints[i + 1]
            w = ints[i + 2]
            i += 3
            if u != v:
                adj[u].append((v, w))

        inf = 1 << 62
        push = heappush
        pop = heappop
        # Many sources on a big id space: a fresh distance list per source
        # costs N slots each, so stamp-shared arrays win there. Few sources:
        # the fresh list (built by C-level multiplication) is cheaper.
        if len(groups) * n > 262144:
            dist = [inf] * n
            seen = [0] * n
            stamp = 0
            for s, td in groups.items():
                stamp += 1
                need = set(td)
                dist[s] = 0
                seen[s] = stamp
                heap = [(0, s)]
                while heap and need:
                    d, u = pop(heap)
                    if d != dist[u]:
                        continue
                    if u in need:
                        for qi in td[u]:
                            ans[qi] = d
                        need.discard(u)
                        if not need:
                            break
                    for v, w in adj[u]:
                        nd = d + w
                        if seen[v] != stamp:
                            seen[v] = stamp
                            dist[v] = nd
                            push(heap, (nd, v))
                        elif nd < dist[v]:
                            dist[v] = nd
                            push(heap, (nd, v))
        else:
            for s, td in groups.items():
                dist = [inf] * n
                dist[s] = 0
                need = set(td)
                heap = [(0, s)]
                while heap and need:
                    d, u = pop(heap)
                    if d != dist[u]:
                        continue
                    if u in need:
                        for qi in td[u]:
                            ans[qi] = d
                        need.discard(u)
                        if not need:
                            break
                    for v, w in adj[u]:
                        nd = d + w
                        if nd < dist[v]:
                            dist[v] = nd
                            push(heap, (nd, v))

    text = "\n".join(map(str, ans))
    if text:
        text += "\n"
    with open(out_path, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
