"""benchmark.py - Dijkstra heap vs array, and A* vs Dijkstra search effort."""
import random
import time
import tracemalloc

from graph import Graph
from shortest_path import dijkstra_heap, dijkstra_array, astar, dijkstra_to_target

SIZES = [100, 250, 500, 1000, 2000, 4000]
ASTAR_SIZES = [100, 500, 1000, 2000, 4000]


def _best_ms(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1000


def run(sizes=SIZES):
    rows = []
    for n in sizes:
        g = Graph.random_graph(n, avg_degree=4, seed=n)
        h = _best_ms(dijkstra_heap, g, "N0")
        a = _best_ms(dijkstra_array, g, "N0", repeat=1 if n >= 2000 else 3)
        same = all(abs(x - y) < 1e-9 for x, y in
                   zip(dijkstra_heap(g, "N0")[0].values(), dijkstra_array(g, "N0")[0].values()))
        tracemalloc.start()
        dijkstra_heap(g, "N0")
        peak = tracemalloc.get_traced_memory()[1] / 1024
        tracemalloc.stop()
        rows.append({"n": n, "e": g.num_edges(), "heap_ms": h, "array_ms": a,
                     "speedup": a / h if h else 0.0, "same": same, "peak_kb": peak})
    return rows


def run_astar(sizes=ASTAR_SIZES, queries=30):
    rows = []
    for n in sizes:
        g = Graph.random_graph(n, avg_degree=4, seed=n + 7)
        rnd = random.Random(n)
        ids = list(g.adj)
        dn = an = 0
        same = True
        for _ in range(queries):
            s, t = rnd.sample(ids, 2)
            d1, _, e1 = dijkstra_to_target(g, s, t)
            d2, _, e2 = astar(g, s, t)
            same &= abs(d1 - d2) < 1e-9
            dn += e1
            an += e2
        rows.append({"n": n, "dij_nodes": dn / queries, "astar_nodes": an / queries,
                     "saving": 100 * (1 - an / dn), "same": same})
    return rows


def print_table(rows):
    print(f"{'V':>6} {'E':>6} {'Heap ms':>9} {'Array ms':>10} {'Speed-up':>9} {'Mem KB':>8} {'Same':>6}")
    print("-" * 60)
    for r in rows:
        print(f"{r['n']:>6} {r['e']:>6} {r['heap_ms']:>9.2f} {r['array_ms']:>10.2f} "
              f"{r['speedup']:>8.1f}x {r['peak_kb']:>8.1f} {str(r['same']):>6}")


def print_astar_table(rows):
    print(f"{'V':>6} {'Dijkstra expanded':>18} {'A* expanded':>12} {'Saved':>7} {'Same km':>8}")
    print("-" * 55)
    for r in rows:
        print(f"{r['n']:>6} {r['dij_nodes']:>18.0f} {r['astar_nodes']:>12.0f} "
              f"{r['saving']:>6.0f}% {str(r['same']):>8}")
