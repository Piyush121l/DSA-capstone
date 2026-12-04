"""graph.py - road network of Ghaziabad stored as a weighted undirected graph.

Data structures used
    dict (hash map)   : location id -> details, O(1) lookup
    adjacency list    : {u: {v: km}}  -> O(V + E) memory (road maps are sparse)
"""
import csv
import math
import random
from collections import deque


class GraphError(ValueError):
    """Raised for bad input: unknown place, wrong distance, duplicate id ..."""


class Graph:
    def __init__(self):
        self.locations = {}      # id -> {"name", "x", "y"}
        self.adj = {}            # id -> {neighbour: km}

    # ----- building -----
    def add_location(self, loc_id, name=None, x=0.0, y=0.0):
        loc_id = str(loc_id).strip()
        if not loc_id:
            raise GraphError("Location id cannot be empty")
        if loc_id in self.locations:
            raise GraphError(f"Location '{loc_id}' already exists")
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            raise GraphError(f"Coordinates of '{loc_id}' must be numbers")
        self.locations[loc_id] = {"name": name or loc_id, "x": x, "y": y}
        self.adj[loc_id] = {}

    def add_road(self, u, v, km):
        u, v = str(u).strip(), str(v).strip()
        for node in (u, v):
            if node not in self.adj:
                raise GraphError(f"Unknown location '{node}'")
        if u == v:
            raise GraphError("A road must join two different locations")
        try:
            km = float(km)
        except (TypeError, ValueError):
            raise GraphError(f"Distance '{km}' is not a number")
        if not math.isfinite(km) or km <= 0:
            raise GraphError(f"Distance must be positive, got {km}")
        self.adj[u][v] = km
        self.adj[v][u] = km

    def remove_road(self, u, v):
        if v not in self.adj.get(u, {}):
            raise GraphError(f"No road between '{u}' and '{v}'")
        del self.adj[u][v]
        del self.adj[v][u]

    # ----- queries -----
    def name(self, loc_id):
        return self.locations[loc_id]["name"]

    def check(self, loc_id):
        if loc_id not in self.adj:
            raise GraphError(f"Unknown location '{loc_id}'")

    def num_vertices(self):
        return len(self.adj)

    def num_edges(self):
        return sum(len(n) for n in self.adj.values()) // 2

    def neighbours(self, u):
        return self.adj[u].items()

    def straight_line(self, u, v):
        """Euclidean distance between two places (heuristic used by A*)."""
        a, b = self.locations[u], self.locations[v]
        return math.hypot(a["x"] - b["x"], a["y"] - b["y"])

    def components(self):
        """Connected components by BFS (finds places cut off from the rest)."""
        seen, parts = set(), []
        for start in self.adj:
            if start in seen:
                continue
            seen.add(start)
            queue, part = deque([start]), []
            while queue:
                u = queue.popleft()
                part.append(u)
                for v in self.adj[u]:
                    if v not in seen:
                        seen.add(v)
                        queue.append(v)
            parts.append(sorted(part))
        return parts

    # ----- constructors -----
    @classmethod
    def from_csv(cls, locations_file, roads_file):
        g = cls()
        with open(locations_file, newline="") as f:
            for row in csv.DictReader(f):
                g.add_location(row["id"], row["name"], row["x"], row["y"])
        with open(roads_file, newline="") as f:
            for row in csv.DictReader(f):
                g.add_road(row["from"], row["to"], row["distance_km"])
        return g

    @classmethod
    def random_graph(cls, n, avg_degree=4, seed=1):
        """Random connected road map with n places.  Every road is at least as
        long as the straight line between its ends, so A* stays admissible."""
        rnd = random.Random(seed)
        g = cls()
        for i in range(n):
            g.add_location(f"N{i}", f"N{i}", rnd.uniform(0, 100), rnd.uniform(0, 100))
        ids = list(g.adj)

        def link(u, v):
            g.add_road(u, v, round(g.straight_line(u, v) * rnd.uniform(1.0, 1.4) + 0.01, 3))

        for i in range(1, n):                      # random spanning tree = connected
            link(ids[i], ids[rnd.randrange(i)])
        extra = max(0, n * avg_degree // 2 - (n - 1))
        while extra > 0:
            u, v = rnd.sample(ids, 2)
            if v not in g.adj[u]:
                link(u, v)
                extra -= 1
        return g
