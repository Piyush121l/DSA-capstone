# Smart Delivery Route Optimization System (Ghaziabad edition)

**Student:** Piyush | **Roll No:** 2601940028 | **Course:** MCA (AI/ML)

A menu-driven Python program that models Ghaziabad as a weighted graph, finds shortest paths
(Dijkstra and A*), plans delivery routes with three greedy strategies, improves them with local search,
assigns orders to vans with a min-heap, and draws colour route maps.

## Features
| # | Feature | Algorithm / data structure |
|---|---|---|
| 1 | Network (13 places, 21 roads) and 9 prioritised orders | Adjacency list (dict of dicts) + hash maps |
| 2 | Shortest path | Dijkstra with binary heap (`heapq`) |
| 3 | A* vs Dijkstra | Straight-line heuristic, count of places expanded |
| 4 | Distances from warehouse | Single-source Dijkstra + path rebuild |
| 5 | Route planning | Nearest Neighbour, Earliest Deadline First, Least Slack First, local search (2-opt + relocate), brute-force check |
| 6 | Vans | Min-heap load balancing with weight limit, each van optimized |
| 7 | Draw a path | matplotlib PNG |
| 8 | Benchmarks | Heap vs array (100-4000 nodes); A* vs Dijkstra |
| 9 | Add a road | Validation (unknown place, negative or text distance) |
| 10 | Export dispatch sheet | CSV in `output/` |

Objective: priority-weighted minutes late first (urgent x3, normal x2, low x1), then total km.
Speed 25 km/h, fuel Rs 9 per km.

## Structure
```
smart-delivery-route-optimizer/
├── main.py                 # menu + --demo
├── src/  graph.py  shortest_path.py  scheduler.py  visualize.py  benchmark.py
├── data/ locations.csv  roads.csv  deliveries.csv
├── tests/test_system.py    # 33 unit tests
└── output/                 # traces, PNG maps, dispatch_plan.csv
```

## Run
```bash
pip install matplotlib
python main.py                              # menu
python main.py --demo                       # every feature once
python -m unittest discover -s tests -v     # tests
```

## Key results (sample data)
| Strategy | km | Late orders |
|---|---|---|
| Nearest Neighbour | 53.9 | 1 (urgent order 100 min late) |
| Earliest Deadline First | 106.2 | 3 |
| Least Slack First | 120.2 | 4 |
| Local search (optimized) | 73.5 | 0 (equals brute-force optimum) |
