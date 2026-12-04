"""scheduler.py - delivery planning on top of the road graph.

Greedy planners
    nearest_neighbour_route : always drive to the closest pending order
    edf_schedule            : Earliest Deadline First (sort by deadline)
    least_slack_route       : pick the order with the smallest slack (deadline - arrival)
Improvement
    improve_route           : local search (2-opt + relocate, best-improvement)
    optimize                : local search started from every greedy plan, keep the best
Fleet
    assign_vehicles         : min-heap load balancing with a weight limit

Objective used everywhere: priority-weighted minutes late first, then km.
"""
import csv
import heapq
from itertools import permutations

from graph import GraphError
from shortest_path import DistanceCache, INF

SPEED_KMPH = 25.0            # average speed in Ghaziabad traffic
FUEL_RS_PER_KM = 9.0         # running cost of one van
PRIORITY_WEIGHT = {1: 3, 2: 2, 3: 1}      # 1 = urgent, 2 = normal, 3 = low
PRIORITY_NAME = {1: "URGENT", 2: "NORMAL", 3: "LOW"}


def travel_min(km):
    return km / SPEED_KMPH * 60.0


def load_orders(path, graph):
    orders = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            oid = row["order_id"]
            if row["location"] not in graph.adj:
                raise GraphError(f"Order {oid}: unknown location {row['location']}")
            try:
                o = {"id": oid, "customer": row["customer"], "loc": row["location"],
                     "deadline": float(row["deadline_min"]), "service": float(row["service_min"]),
                     "weight": float(row["weight_kg"]), "priority": int(row["priority"])}
            except ValueError:
                raise GraphError(f"Order {oid}: a numeric field is not a number")
            if o["priority"] not in PRIORITY_WEIGHT:
                raise GraphError(f"Order {oid}: priority must be 1, 2 or 3")
            if o["weight"] <= 0 or o["deadline"] <= 0:
                raise GraphError(f"Order {oid}: weight and deadline must be positive")
            orders.append(o)
    return orders


def evaluate(graph, depot, seq, cache=None):
    """Drive the sequence from the depot and back; report arrival, lateness, km, fuel cost."""
    cache = cache or DistanceCache(graph)
    clock, km, here, rows, path = 0.0, 0.0, depot, [], [depot]
    for o in seq:
        d = cache.distance(here, o["loc"])
        if d == INF:
            rows.append({**o, "arrive": None, "late": None, "status": "UNREACHABLE"})
            continue
        km += d
        clock += travel_min(d)
        late = max(0.0, clock - o["deadline"])
        rows.append({**o, "arrive": clock, "late": late, "status": "LATE" if late else "ON TIME"})
        path += cache.path(here, o["loc"])[1:]
        clock += o["service"]
        here = o["loc"]
    back = cache.distance(here, depot)
    if back < INF:
        km += back
        clock += travel_min(back)
        path += cache.path(here, depot)[1:]
    weighted = sum(PRIORITY_WEIGHT[r["priority"]] * (r["late"] or 0) for r in rows)
    return {"rows": rows, "km": km, "minutes": clock, "path": path,
            "late": sum(r["status"] == "LATE" for r in rows),
            "unreachable": sum(r["status"] == "UNREACHABLE" for r in rows),
            "late_min": sum(r["late"] or 0 for r in rows),
            "weighted_late": weighted, "fuel_rs": km * FUEL_RS_PER_KM}


def cost(graph, depot, seq, cache):
    p = evaluate(graph, depot, seq, cache)
    return (round(p["weighted_late"], 6), round(p["km"], 6))


# ---------------- greedy planners ----------------
def nearest_neighbour_route(graph, depot, orders, cache=None):
    cache = cache or DistanceCache(graph)
    pending, seq, here = list(orders), [], depot
    while pending:
        nxt = min(pending, key=lambda o: (cache.distance(here, o["loc"]), o["id"]))
        seq.append(nxt)
        pending.remove(nxt)
        if cache.distance(here, nxt["loc"]) < INF:
            here = nxt["loc"]
    return seq


def edf_schedule(orders):
    return sorted(orders, key=lambda o: (o["deadline"], o["id"]))


def least_slack_route(graph, depot, orders, cache=None):
    """Greedy: slack = deadline - (current time + driving time to that order)."""
    cache = cache or DistanceCache(graph)
    pending, seq, here, clock = list(orders), [], depot, 0.0

    def slack(o):
        d = cache.distance(here, o["loc"])
        return (INF if d == INF else o["deadline"] - (clock + travel_min(d)), o["id"])

    while pending:
        nxt = min(pending, key=slack)
        pending.remove(nxt)
        seq.append(nxt)
        d = cache.distance(here, nxt["loc"])
        if d < INF:
            clock += travel_min(d) + nxt["service"]
            here = nxt["loc"]
    return seq


# ---------------- vehicles ----------------
def assign_vehicles(orders, n_vehicles, capacity_kg):
    """Heaviest order first -> least loaded vehicle that can still carry it."""
    if n_vehicles <= 0:
        raise ValueError("Number of vehicles must be at least 1")
    heap = [(0.0, i) for i in range(n_vehicles)]
    loads = {i: [] for i in range(n_vehicles)}
    left = []
    for o in sorted(orders, key=lambda o: (-o["weight"], o["id"])):
        skipped, placed = [], False
        while heap:
            load, vid = heapq.heappop(heap)
            if load + o["weight"] <= capacity_kg:
                loads[vid].append(o)
                heapq.heappush(heap, (load + o["weight"], vid))
                placed = True
                break
            skipped.append((load, vid))
        for item in skipped:
            heapq.heappush(heap, item)
        if not placed:
            left.append(o)
    return loads, left


# ---------------- improvement ----------------
def _neighbourhood(seq):
    n = len(seq)
    for i in range(n - 1):                         # 2-opt: reverse seq[i..j]
        for j in range(i + 1, n):
            yield seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
    for i in range(n):                             # relocate: move one order
        rest = seq[:i] + seq[i + 1:]
        for j in range(n):
            if j != i:
                yield rest[:j] + [seq[i]] + rest[j:]


def improve_route(graph, depot, seq, cache=None, max_rounds=500):
    """Best-improvement local search.  Returns (sequence, rounds_used)."""
    cache = cache or DistanceCache(graph)
    best = list(seq)
    best_cost = cost(graph, depot, best, cache)
    rounds = 0
    while rounds < max_rounds:
        cand, cand_cost = None, best_cost
        for s in _neighbourhood(best):
            c = cost(graph, depot, s, cache)
            if c < cand_cost:
                cand, cand_cost = s, c
        if cand is None:
            break
        best, best_cost = cand, cand_cost
        rounds += 1
    return best, rounds


def optimize(graph, depot, orders, cache=None):
    """Multi-start: improve NN, EDF and least-slack plans, return the best one.
    Returns (sequence, name_of_seed, total_rounds)."""
    cache = cache or DistanceCache(graph)
    seeds = {"NN": nearest_neighbour_route(graph, depot, orders, cache),
             "EDF": edf_schedule(orders),
             "LSF": least_slack_route(graph, depot, orders, cache)}
    best = None
    rounds = 0
    for name, s in seeds.items():
        seq, r = improve_route(graph, depot, s, cache)
        rounds += r
        c = cost(graph, depot, seq, cache)
        if best is None or c < best[0]:
            best = (c, seq, name)
    return best[1], best[2], rounds


def brute_force_route(graph, depot, orders, cache=None):
    """Exact answer by trying all n! orders (limited to n <= 9)."""
    if len(orders) > 9:
        raise ValueError("Brute force is limited to 9 orders (9! = 362880 routes)")
    cache = cache or DistanceCache(graph)
    for o in orders:
        cache.get(o["loc"])
    cache.get(depot)
    return list(min(permutations(orders), key=lambda p: cost(graph, depot, p, cache)))


# ---------------- export ----------------
def export_dispatch_csv(plan, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stop", "order_id", "customer", "location", "priority",
                    "arrive_min", "deadline_min", "late_min", "status"])
        for k, r in enumerate(plan["rows"], start=1):
            w.writerow([k, r["id"], r["customer"], r["loc"], PRIORITY_NAME[r["priority"]],
                        "" if r["arrive"] is None else round(r["arrive"], 1), r["deadline"],
                        "" if r["late"] is None else round(r["late"], 1), r["status"]])
        w.writerow([])
        w.writerow(["total_km", round(plan["km"], 1), "fuel_rs", round(plan["fuel_rs"], 1),
                    "weighted_late", round(plan["weighted_late"], 1)])
    return path
