"""Smart Delivery Route Optimization System - Ghaziabad edition (menu driven).

Run:  python main.py            interactive menu
      python main.py --demo     run every feature once (used to produce output/ traces)
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from graph import Graph, GraphError                                          # noqa: E402
from shortest_path import (shortest_path, astar, dijkstra_to_target,         # noqa: E402
                           DistanceCache, dijkstra_heap, INF)
import scheduler as sch                                                       # noqa: E402
import visualize as viz                                                       # noqa: E402
import benchmark                                                              # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
DEPOT = "W"


def banner(title):
    print("\n" + "=" * 70 + f"\n {title}\n" + "=" * 70)


class App:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.g = Graph.from_csv(os.path.join(DATA, "locations.csv"), os.path.join(DATA, "roads.csv"))
        self.orders = sch.load_orders(os.path.join(DATA, "deliveries.csv"), self.g)
        self.cache = DistanceCache(self.g)
        self.best_plan = None

    # 1 --------------------------------------------------------------
    def show_network(self):
        banner("1. DELIVERY NETWORK - GHAZIABAD")
        print(f"Locations: {self.g.num_vertices()}   Roads: {self.g.num_edges()}   "
              f"Connected parts: {len(self.g.components())}   Depot: {DEPOT}")
        for u in self.g.adj:
            near = ", ".join(f"{v}({w:g})" for v, w in sorted(self.g.adj[u].items()))
            print(f"  {u}  {self.g.name(u):<22}-> {near}")
        print("\nOrders:")
        print(f"  {'ID':<4}{'Customer':<16}{'Loc':<4}{'Priority':<8}{'Deadline':>9}{'kg':>5}")
        for o in self.orders:
            print(f"  {o['id']:<4}{o['customer']:<16}{o['loc']:<4}{sch.PRIORITY_NAME[o['priority']]:<8}"
                  f"{o['deadline']:>9.0f}{o['weight']:>5.0f}")

    # 2 --------------------------------------------------------------
    def path(self, s, t):
        banner(f"2. SHORTEST PATH (Dijkstra, heap)  {s} -> {t}")
        try:
            d, p = shortest_path(self.g, s, t)
        except GraphError as e:
            print("Error:", e)
            return
        if d == INF:
            print(f"No route: {t} cannot be reached from {s}")
        else:
            print("Route   :", " -> ".join(f"{x}({self.g.name(x)})" for x in p))
            print(f"Distance: {d:.1f} km   Drive time: {sch.travel_min(d):.0f} min   "
                  f"Fuel cost: Rs {d * sch.FUEL_RS_PER_KM:.0f}")

    # 3 --------------------------------------------------------------
    def compare_astar(self, s, t):
        banner(f"3. A* vs DIJKSTRA  {s} -> {t}")
        try:
            d1, p1, e1 = dijkstra_to_target(self.g, s, t)
            d2, p2, e2 = astar(self.g, s, t)
        except GraphError as e:
            print("Error:", e)
            return
        if d1 == INF:
            print("No route exists between these places")
            return
        print(f"Dijkstra: {d1:.1f} km via {'-'.join(p1)}   places expanded: {e1}")
        print(f"A*      : {d2:.1f} km via {'-'.join(p2)}   places expanded: {e2}")
        print("Same distance:", abs(d1 - d2) < 1e-9)

    # 4 --------------------------------------------------------------
    def from_depot(self):
        banner("4. SHORTEST DISTANCE FROM WAREHOUSE TO EVERY LOCATION")
        dist, _ = dijkstra_heap(self.g, DEPOT)
        print(f"{'Loc':<4}{'Name':<22}{'km':>6}{'min':>6}  Path")
        for v in sorted(dist, key=dist.get):
            print(f"{v:<4}{self.g.name(v):<22}{dist[v]:>6.1f}{sch.travel_min(dist[v]):>6.0f}  "
                  f"{'-'.join(self.cache.path(DEPOT, v))}")

    # 5 --------------------------------------------------------------
    def _print_plan(self, plan):
        print(f"{'Stop':<5}{'Order':<6}{'Customer':<16}{'Loc':<4}{'Priority':<8}"
              f"{'Arrive':>7}{'Due':>6}{'Late':>6}  Status")
        for k, r in enumerate(plan["rows"], start=1):
            arr = f"{r['arrive']:.0f}" if r["arrive"] is not None else "-"
            late = f"{r['late']:.0f}" if r["late"] is not None else "-"
            print(f"{k:<5}{r['id']:<6}{r['customer']:<16}{r['loc']:<4}{sch.PRIORITY_NAME[r['priority']]:<8}"
                  f"{arr:>7}{r['deadline']:>6.0f}{late:>6}  {r['status']}")
        print(f"Distance {plan['km']:.1f} km | Time {plan['minutes']:.0f} min | "
              f"Fuel Rs {plan['fuel_rs']:.0f} | Late {plan['late']} | Weighted late {plan['weighted_late']:.0f}")
        print("Path:", " -> ".join(plan["path"]))

    def plan_routes(self, draw=True):
        ev = lambda seq: sch.evaluate(self.g, DEPOT, seq, self.cache)
        banner("5a. GREEDY 1 - NEAREST NEIGHBOUR")
        nn = ev(sch.nearest_neighbour_route(self.g, DEPOT, self.orders, self.cache))
        self._print_plan(nn)
        banner("5b. GREEDY 2 - EARLIEST DEADLINE FIRST")
        edf = ev(sch.edf_schedule(self.orders))
        self._print_plan(edf)
        banner("5c. GREEDY 3 - LEAST SLACK FIRST")
        lsf = ev(sch.least_slack_route(self.g, DEPOT, self.orders, self.cache))
        self._print_plan(lsf)
        banner("5d. OPTIMIZED - LOCAL SEARCH (2-opt + relocate) FROM EVERY GREEDY PLAN")
        t0 = time.perf_counter()
        seq, seed, rounds = sch.optimize(self.g, DEPOT, self.orders, self.cache)
        ms = (time.perf_counter() - t0) * 1000
        opt = ev(seq)
        self.best_plan = opt
        self._print_plan(opt)
        print(f"Best start: {seed} plan | improvement rounds: {rounds} | search time: {ms:.1f} ms")
        t0 = time.perf_counter()
        bf = ev(sch.brute_force_route(self.g, DEPOT, self.orders, self.cache))
        ms_bf = (time.perf_counter() - t0) * 1000
        same = (round(bf["weighted_late"], 6), round(bf["km"], 6)) == (round(opt["weighted_late"], 6), round(opt["km"], 6))
        print(f"Brute force check (9! = 362880 routes, {ms_bf / 1000:.1f} s): best {bf['km']:.1f} km, "
              f"{bf['late']} late -> optimized plan is {'OPTIMAL' if same else 'NOT optimal'}")
        print("\nSUMMARY")
        print(f"{'Strategy':<28}{'km':>7}{'Late':>6}{'Late min':>9}{'Weighted':>9}{'Fuel Rs':>8}{'Time':>6}")
        rows = [("Nearest Neighbour", nn), ("Earliest Deadline First", edf),
                ("Least Slack First", lsf), ("Local search (optimized)", opt)]
        for n, p in rows:
            print(f"{n:<28}{p['km']:>7.1f}{p['late']:>6}{p['late_min']:>9.0f}"
                  f"{p['weighted_late']:>9.0f}{p['fuel_rs']:>8.0f}{p['minutes']:>6.0f}")
        extra = opt["fuel_rs"] - nn["fuel_rs"]
        print(f"Recommended: local search plan (extra fuel vs nearest neighbour: Rs {extra:.0f}, "
              f"late orders {nn['late']} -> {opt['late']})")
        if draw:
            names = ["Nearest\nNeighbour", "Earliest\nDeadline", "Least\nSlack", "Local\nsearch"]
            files = {"route_nearest_neighbour.png": ("Nearest Neighbour", nn),
                     "route_edf.png": ("Earliest Deadline First", edf),
                     "route_least_slack.png": ("Least Slack First", lsf),
                     "route_optimized.png": ("Optimized (local search)", opt)}
            for fn, (label, p) in files.items():
                viz.plot_route(self.g, p["path"], os.path.join(OUT, fn),
                               f"{label}: {p['km']:.1f} km, {p['late']} late", self.orders, DEPOT,
                               [r["loc"] for r in p["rows"]])
            viz.plot_compare(names, [p["km"] for _, p in rows], [p["late"] for _, p in rows],
                             [p["weighted_late"] for _, p in rows], os.path.join(OUT, "strategy_compare.png"))
            print("Saved: output/route_*.png and output/strategy_compare.png")

    # 6 --------------------------------------------------------------
    def vehicles(self, n, cap):
        banner(f"6. VEHICLE ASSIGNMENT ({n} vehicles, limit {cap:g} kg each)")
        try:
            loads, left = sch.assign_vehicles(self.orders, n, cap)
        except ValueError as e:
            print("Error:", e)
            return
        total_km = 0.0
        for vid, group in loads.items():
            if not group:
                print(f"Van {vid + 1}: no orders")
                continue
            seq, _, _ = sch.optimize(self.g, DEPOT, group, self.cache)
            p = sch.evaluate(self.g, DEPOT, seq, self.cache)
            total_km += p["km"]
            print(f"Van {vid + 1}: {sum(o['weight'] for o in group):.0f} kg | orders "
                  f"{', '.join(o['id'] for o in seq)} | {p['km']:.1f} km | {p['minutes']:.0f} min | late {p['late']}")
            print("   path:", " -> ".join(p["path"]))
        print(f"Fleet distance: {total_km:.1f} km   Fleet fuel: Rs {total_km * sch.FUEL_RS_PER_KM:.0f}")
        if left:
            print("Not assigned (too heavy):", ", ".join(o["id"] for o in left))

    # 7 --------------------------------------------------------------
    def draw_path(self, s, t):
        banner(f"7. DRAW SHORTEST PATH {s} -> {t}")
        try:
            d, p = shortest_path(self.g, s, t)
        except GraphError as e:
            print("Error:", e)
            return
        if d == INF:
            print("No route to draw")
            return
        f = viz.plot_route(self.g, p, os.path.join(OUT, f"path_{s}_{t}.png"),
                           f"Shortest path {s} -> {t} ({d:.1f} km)", [], s, legend=False)
        print("Saved:", os.path.relpath(f, BASE))

    # 8 --------------------------------------------------------------
    def bench(self):
        banner("8. BENCHMARK A: DIJKSTRA HEAP vs ARRAY")
        res = benchmark.run()
        benchmark.print_table(res)
        viz.plot_benchmark(res, os.path.join(OUT, "benchmark.png"))
        banner("8. BENCHMARK B: A* vs DIJKSTRA (30 random queries per size)")
        res2 = benchmark.run_astar()
        benchmark.print_astar_table(res2)
        viz.plot_astar(res2, os.path.join(OUT, "astar_benchmark.png"))
        print("Saved: output/benchmark.png, output/astar_benchmark.png")

    # 9 --------------------------------------------------------------
    def add_road(self, u, v, km):
        banner(f"9. ADD ROAD {u} - {v} ({km} km)")
        try:
            self.g.add_road(u, v, km)
            self.cache = DistanceCache(self.g)
            print("Road added. Roads now:", self.g.num_edges())
        except GraphError as e:
            print("Error:", e)

    # 10 -------------------------------------------------------------
    def export(self):
        banner("10. EXPORT DISPATCH SHEET")
        if self.best_plan is None:
            seq, _, _ = sch.optimize(self.g, DEPOT, self.orders, self.cache)
            self.best_plan = sch.evaluate(self.g, DEPOT, seq, self.cache)
        f = sch.export_dispatch_csv(self.best_plan, os.path.join(OUT, "dispatch_plan.csv"))
        print("Saved:", os.path.relpath(f, BASE), f"({len(self.best_plan['rows'])} stops)")


MENU = """
====== SMART DELIVERY ROUTE OPTIMIZER (GHAZIABAD) ======
 1. Show network and orders        6. Assign orders to vans
 2. Shortest path (Dijkstra)       7. Draw a shortest path
 3. A* vs Dijkstra                 8. Benchmarks
 4. Distances from warehouse       9. Add a road
 5. Plan routes (4 strategies)    10. Export dispatch sheet
 0. Exit"""


def ask(msg):
    return input(msg).strip()


def menu():
    app = App()
    while True:
        print(MENU)
        try:
            c = ask("Enter choice: ")
            if c == "1": app.show_network()
            elif c == "2": app.path(ask("From id: ").upper(), ask("To id: ").upper())
            elif c == "3": app.compare_astar(ask("From id: ").upper(), ask("To id: ").upper())
            elif c == "4": app.from_depot()
            elif c == "5": app.plan_routes()
            elif c == "6": app.vehicles(int(ask("Vans: ")), float(ask("Limit kg per van: ")))
            elif c == "7": app.draw_path(ask("From id: ").upper(), ask("To id: ").upper())
            elif c == "8": app.bench()
            elif c == "9": app.add_road(ask("From id: ").upper(), ask("To id: ").upper(), ask("Distance km: "))
            elif c == "10": app.export()
            elif c == "0":
                print("Goodbye!")
                break
            else:
                print("Invalid choice, enter a number from 0 to 10")
        except ValueError:
            print("Error: please enter a valid number")
        except (EOFError, KeyboardInterrupt):
            print("\nInput closed - exiting.")
            break


def demo():
    app = App()
    app.show_network()
    app.path("W", "J")
    app.path("C", "I")
    app.path("W", "X")
    app.compare_astar("C", "I")
    app.from_depot()
    app.plan_routes()
    app.vehicles(2, 25)
    app.vehicles(0, 25)
    app.draw_path("C", "J")
    app.add_road("W", "Z", 4)
    app.add_road("A", "E", -2)
    app.export()
    app.bench()


if __name__ == "__main__":
    demo() if "--demo" in sys.argv else menu()
