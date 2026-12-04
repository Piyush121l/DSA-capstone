"""visualize.py - colour route maps and charts saved as PNG (matplotlib)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PRIORITY_COLOR = {1: "#d62728", 2: "#ff9f1c", 3: "#2ca02c"}   # urgent / normal / low
ROUTE_COLOR = "#1f4e9c"


def _base_map(ax, graph):
    drawn = set()
    for u in graph.adj:
        for v, w in graph.adj[u].items():
            if (v, u) in drawn:
                continue
            drawn.add((u, v))
            a, b = graph.locations[u], graph.locations[v]
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color="#c9ced6", lw=1.2, zorder=1)
            ax.text((a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2, f"{w:g}", fontsize=6.5,
                    color="#7a828e", ha="center",
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8), zorder=2)


def plot_route(graph, path, filename, title, orders=None, depot=None, visit_order=None, legend=True):
    """orders: list of order dicts (to colour stops by priority)."""
    fig, ax = plt.subplots(figsize=(8, 6.2))
    _base_map(ax, graph)
    for i in range(len(path) - 1):
        a, b = graph.locations[path[i]], graph.locations[path[i + 1]]
        ax.annotate("", xy=(b["x"], b["y"]), xytext=(a["x"], a["y"]),
                    arrowprops=dict(arrowstyle="-|>", color=ROUTE_COLOR, lw=2.0, alpha=0.9,
                                    shrinkA=6, shrinkB=6), zorder=3)
    prio = {o["loc"]: o["priority"] for o in (orders or [])}
    for vid, loc in graph.locations.items():
        if vid == depot:
            ax.scatter(loc["x"], loc["y"], s=300, marker="*", color="#111", zorder=5)
        elif vid in prio:
            ax.scatter(loc["x"], loc["y"], s=170, color=PRIORITY_COLOR[prio[vid]],
                       edgecolor="white", lw=1.5, zorder=5)
        else:
            ax.scatter(loc["x"], loc["y"], s=70, color="#e8ebf0", edgecolor="#7a828e", zorder=5)
        ax.text(loc["x"], loc["y"] + 0.4, f"{vid}: {loc['name']}", ha="center", fontsize=7.5, zorder=6)
    for k, loc_id in enumerate(visit_order or [], start=1):
        loc = graph.locations[loc_id]
        ax.text(loc["x"] + 0.3, loc["y"] - 0.55, str(k), fontsize=8, fontweight="bold", color="white",
                ha="center", va="center", zorder=7,
                bbox=dict(boxstyle="circle,pad=0.25", fc=ROUTE_COLOR, ec="white"))
    if legend:
        from matplotlib.lines import Line2D
        items = [Line2D([], [], marker="*", ls="", color="#111", ms=12, label="Warehouse")]
        items += [Line2D([], [], marker="o", ls="", color=PRIORITY_COLOR[p], ms=9, label=n)
                  for p, n in ((1, "Urgent"), (2, "Normal"), (3, "Low"))]
        ax.legend(handles=items, loc="lower left", fontsize=7.5, frameon=True, framealpha=0.9)
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.08)
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)
    return filename


def plot_benchmark(results, filename):
    sizes = [r["n"] for r in results]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax in (a1, a2):
        ax.plot(sizes, [r["heap_ms"] for r in results], "-o", color="#1f4e9c", label="Heap  O((V+E) log V)")
        ax.plot(sizes, [r["array_ms"] for r in results], "--s", color="#d62728", label="Array  O(V^2)")
        ax.set_xlabel("Locations (V)")
        ax.set_ylabel("Time (ms)")
        ax.grid(alpha=0.3)
    a1.set_title("Linear scale", fontweight="bold")
    a2.set_yscale("log")
    a2.set_xscale("log")
    a2.set_title("Log-log scale", fontweight="bold")
    a1.legend(frameon=False, fontsize=8)
    fig.suptitle("Dijkstra: binary heap vs array scan", fontweight="bold")
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)
    return filename


def plot_astar(results, filename):
    sizes = [r["n"] for r in results]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(sizes, [r["dij_nodes"] for r in results], "-o", color="#d62728", label="Dijkstra (stops at target)")
    ax.plot(sizes, [r["astar_nodes"] for r in results], "-s", color="#2ca02c", label="A* (straight-line heuristic)")
    ax.set_xlabel("Locations (V)")
    ax.set_ylabel("Average places expanded per query")
    ax.set_title("A* vs Dijkstra: search effort", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)
    return filename


def plot_compare(names, km, late, weighted, filename):
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.9))
    colors = ["#8da0cb", "#8da0cb", "#8da0cb", "#2ca02c"][:len(names)]
    b = a1.bar(x, km, color=colors)
    for r in b:
        a1.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    a1.set_xticks(x, names, fontsize=8)
    a1.set_ylabel("Total distance (km)")
    a1.set_title("Distance", fontweight="bold")
    b = a2.bar(x, late, color=["#f4a582" if v else "#2ca02c" for v in late])
    for r, wv in zip(b, weighted):
        a2.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{int(r.get_height())} late\n(w={wv:.0f})",
                ha="center", va="bottom", fontsize=8)
    a2.set_xticks(x, names, fontsize=8)
    a2.set_ylim(0, max(late + [1]) * 1.4)
    a2.set_ylabel("Late deliveries")
    a2.set_title("Lateness (w = priority-weighted late minutes)", fontweight="bold", fontsize=9)
    fig.suptitle("Routing strategies compared", fontweight="bold")
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)
    return filename
