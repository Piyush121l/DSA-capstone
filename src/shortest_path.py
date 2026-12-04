"""shortest_path.py - shortest road distance between places.

dijkstra_heap   binary min-heap (heapq)        O((V + E) log V)
dijkstra_array  linear scan for the minimum    O(V^2)   (kept for comparison)
astar           Dijkstra guided by a straight-line heuristic, stops at the target
"""
import heapq
import math

INF = math.inf


def dijkstra_heap(graph, source):
    graph.check(source)
    dist = {v: INF for v in graph.adj}
    prev = {v: None for v in graph.adj}
    dist[source] = 0.0
    heap = [(0.0, source)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:                       # stale entry (lazy deletion)
            continue
        done.add(u)
        for v, w in graph.neighbours(u):
            nd = d + w
            if nd < dist[v]:
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def dijkstra_array(graph, source):
    graph.check(source)
    dist = {v: INF for v in graph.adj}
    prev = {v: None for v in graph.adj}
    dist[source] = 0.0
    pending = set(graph.adj)
    while pending:
        u = min(pending, key=dist.__getitem__)      # O(V) scan every time
        if dist[u] == INF:
            break
        pending.remove(u)
        for v, w in graph.neighbours(u):
            if dist[u] + w < dist[v]:
                dist[v], prev[v] = dist[u] + w, u
    return dist, prev


def build_path(prev, source, target):
    path, node = [], target
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    return path if path and path[0] == source else []


def shortest_path(graph, source, target, method="heap"):
    """Return (km, path); (inf, []) when target cannot be reached."""
    graph.check(source)
    graph.check(target)
    if source == target:
        return 0.0, [source]
    if method == "astar":
        d, p, _ = astar(graph, source, target)
        return d, p
    algo = dijkstra_heap if method == "heap" else dijkstra_array
    dist, prev = algo(graph, source)
    if dist[target] == INF:
        return INF, []
    return dist[target], build_path(prev, source, target)


def _search(graph, source, target, use_heuristic):
    """Common loop for A* (use_heuristic=True) and early-exit Dijkstra (False).
    Returns (km, path, nodes_expanded)."""
    graph.check(source)
    graph.check(target)
    h = (lambda v: graph.straight_line(v, target)) if use_heuristic else (lambda v: 0.0)
    g_cost = {source: 0.0}
    prev = {source: None}
    heap = [(h(source), source)]
    closed = set()
    while heap:
        _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        if u == target:
            return g_cost[u], build_path(prev, source, target), len(closed)
        for v, w in graph.neighbours(u):
            ng = g_cost[u] + w
            if ng < g_cost.get(v, INF):
                g_cost[v], prev[v] = ng, u
                heapq.heappush(heap, (ng + h(v), v))
    return INF, [], len(closed)


def astar(graph, source, target):
    return _search(graph, source, target, True)


def dijkstra_to_target(graph, source, target):
    return _search(graph, source, target, False)


class DistanceCache:
    """Hash map: source -> Dijkstra result, so repeated queries cost O(1)."""

    def __init__(self, graph):
        self.graph = graph
        self.store = {}
        self.runs = 0                       # how many Dijkstra runs were really needed

    def get(self, source):
        if source not in self.store:
            self.store[source] = dijkstra_heap(self.graph, source)
            self.runs += 1
        return self.store[source]

    def distance(self, u, v):
        return self.get(u)[0][v]

    def path(self, u, v):
        return [u] if u == v else build_path(self.get(u)[1], u, v)
