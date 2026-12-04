"""Test cases: valid, invalid, boundary, disconnected graphs, A*, priorities and sizes.
Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from graph import Graph, GraphError                                                  # noqa: E402
from shortest_path import (shortest_path, dijkstra_heap, dijkstra_array, astar,      # noqa: E402
                           dijkstra_to_target, DistanceCache, INF)
import scheduler as sch                                                               # noqa: E402

DATA = os.path.join(ROOT, "data")


def city():
    return Graph.from_csv(os.path.join(DATA, "locations.csv"), os.path.join(DATA, "roads.csv"))


def orders_of(g):
    return sch.load_orders(os.path.join(DATA, "deliveries.csv"), g)


def tiny():
    g = Graph()
    for i in "WXY":
        g.add_location(i, i, ord(i) - 87, 0)
    g.add_road("W", "X", 2)
    g.add_road("X", "Y", 3)
    return g


class ValidCases(unittest.TestCase):
    def test_load_network(self):
        g = city()
        self.assertEqual((g.num_vertices(), g.num_edges()), (13, 21))

    def test_known_shortest_path(self):
        d, p = shortest_path(city(), "W", "J")
        self.assertAlmostEqual(d, 9.5)
        self.assertEqual(p, ["W", "F", "K", "J"])

    def test_heap_and_array_agree(self):
        g = city()
        self.assertEqual(dijkstra_heap(g, "W")[0], dijkstra_array(g, "W")[0])

    def test_astar_matches_dijkstra_on_city(self):
        g = city()
        for s in g.adj:
            for t in g.adj:
                self.assertAlmostEqual(astar(g, s, t)[0], dijkstra_to_target(g, s, t)[0])

    def test_astar_expands_no_more_places(self):
        g = city()
        self.assertLessEqual(astar(g, "C", "I")[2], dijkstra_to_target(g, "C", "I")[2])

    def test_all_orders_scheduled(self):
        g = city()
        plan = sch.evaluate(g, "W", sch.nearest_neighbour_route(g, "W", orders_of(g)))
        self.assertEqual(len(plan["rows"]), 9)
        self.assertEqual((plan["path"][0], plan["path"][-1]), ("W", "W"))

    def test_edf_order(self):
        o = [{"id": "a", "deadline": 50}, {"id": "b", "deadline": 10}, {"id": "c", "deadline": 30}]
        self.assertEqual([x["id"] for x in sch.edf_schedule(o)], ["b", "c", "a"])

    def test_least_slack_visits_every_order(self):
        g = city()
        seq = sch.least_slack_route(g, "W", orders_of(g))
        self.assertEqual(sorted(o["id"] for o in seq), sorted(o["id"] for o in orders_of(g)))

    def test_local_search_not_worse_than_greedy(self):
        g = city()
        c = DistanceCache(g)
        o = orders_of(g)
        nn = sch.nearest_neighbour_route(g, "W", o, c)
        opt, _ = sch.improve_route(g, "W", nn, c)
        self.assertLessEqual(sch.cost(g, "W", opt, c), sch.cost(g, "W", nn, c))

    def test_optimized_matches_brute_force_on_six_orders(self):
        g = city()
        c = DistanceCache(g)
        o = orders_of(g)[:6]
        opt, _, _ = sch.optimize(g, "W", o, c)
        bf = sch.brute_force_route(g, "W", o, c)
        self.assertEqual(sch.cost(g, "W", opt, c)[0], sch.cost(g, "W", bf, c)[0])

    def test_priority_weight_counts_urgent_lateness_more(self):
        g = tiny()
        base = {"loc": "Y", "service": 0, "weight": 1, "deadline": 1, "customer": "c"}
        urgent = sch.evaluate(g, "W", [{**base, "id": "u", "priority": 1}])
        low = sch.evaluate(g, "W", [{**base, "id": "l", "priority": 3}])
        self.assertEqual(urgent["weighted_late"], 3 * low["weighted_late"])

    def test_vehicle_capacity_respected(self):
        o = [{"id": str(i), "weight": w} for i, w in enumerate([8, 7, 6, 5, 4, 3])]
        loads, left = sch.assign_vehicles(o, 2, 20)
        self.assertEqual(left, [])
        for group in loads.values():
            self.assertLessEqual(sum(x["weight"] for x in group), 20)

    def test_export_dispatch_csv(self):
        g = city()
        plan = sch.evaluate(g, "W", orders_of(g))
        with tempfile.TemporaryDirectory() as d:
            f = sch.export_dispatch_csv(plan, os.path.join(d, "p.csv"))
            with open(f) as fh:
                self.assertEqual(len(fh.read().splitlines()), 1 + 9 + 2)


class InvalidCases(unittest.TestCase):
    def test_unknown_location(self):
        with self.assertRaises(GraphError):
            shortest_path(city(), "W", "X")

    def test_negative_distance(self):
        with self.assertRaises(GraphError):
            tiny().add_road("W", "Y", -2)

    def test_text_distance(self):
        with self.assertRaises(GraphError):
            tiny().add_road("W", "Y", "abc")

    def test_zero_distance(self):
        with self.assertRaises(GraphError):
            tiny().add_road("W", "Y", 0)

    def test_self_loop_and_duplicate_id(self):
        g = tiny()
        with self.assertRaises(GraphError):
            g.add_road("X", "X", 1)
        with self.assertRaises(GraphError):
            g.add_location("W")

    def test_zero_vehicles(self):
        with self.assertRaises(ValueError):
            sch.assign_vehicles([], 0, 10)

    def test_bad_priority_in_orders_file(self):
        g = city()
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "o.csv")
            with open(f, "w") as fh:
                fh.write("order_id,customer,location,deadline_min,service_min,weight_kg,priority\n"
                         "P1,x,A,50,5,2,9\n")
            with self.assertRaises(GraphError):
                sch.load_orders(f, g)


class BoundaryCases(unittest.TestCase):
    def test_same_source_and_target(self):
        self.assertEqual(shortest_path(city(), "W", "W"), (0.0, ["W"]))

    def test_single_node(self):
        g = Graph()
        g.add_location("S")
        self.assertEqual(dijkstra_heap(g, "S")[0], {"S": 0.0})

    def test_two_nodes_one_road(self):
        d, p = shortest_path(tiny(), "W", "X")
        self.assertEqual((d, p), (2.0, ["W", "X"]))

    def test_empty_order_list(self):
        g = city()
        plan = sch.evaluate(g, "W", [])
        self.assertEqual((plan["km"], plan["path"]), (0.0, ["W"]))

    def test_order_heavier_than_capacity(self):
        loads, left = sch.assign_vehicles([{"id": "big", "weight": 50}], 2, 20)
        self.assertEqual([o["id"] for o in left], ["big"])

    def test_single_order_route(self):
        g = city()
        seq, _, _ = sch.optimize(g, "W", orders_of(g)[:1])
        self.assertEqual(len(seq), 1)


class DisconnectedCases(unittest.TestCase):
    def setUp(self):
        self.g = city()
        self.g.add_location("M", "Island", 20, 20)

    def test_unreachable_returns_inf(self):
        d, p = shortest_path(self.g, "W", "M")
        self.assertEqual((d, p), (INF, []))

    def test_astar_unreachable(self):
        self.assertEqual(astar(self.g, "W", "M")[:2], (INF, []))

    def test_components_detected(self):
        self.assertEqual(len(self.g.components()), 2)

    def test_unreachable_order_flagged(self):
        o = orders_of(self.g) + [{"id": "PX", "customer": "x", "loc": "M", "deadline": 60,
                                  "service": 5, "weight": 1, "priority": 2}]
        plan = sch.evaluate(self.g, "W", sch.nearest_neighbour_route(self.g, "W", o))
        self.assertEqual(plan["unreachable"], 1)

    def test_connect_then_reach(self):
        self.g.add_road("J", "M", 13.4)
        self.assertAlmostEqual(shortest_path(self.g, "W", "M")[0], 9.5 + 13.4)


class SizeCases(unittest.TestCase):
    def test_random_graphs_connected_and_consistent(self):
        for n in (10, 100, 500, 1000):
            g = Graph.random_graph(n, seed=n)
            self.assertEqual(len(g.components()), 1)
            a, b = dijkstra_heap(g, "N0")[0], dijkstra_array(g, "N0")[0]
            self.assertTrue(all(abs(a[k] - b[k]) < 1e-9 for k in a))

    def test_astar_equals_dijkstra_on_random_graph(self):
        g = Graph.random_graph(300, seed=5)
        for t in ("N10", "N150", "N299"):
            self.assertAlmostEqual(astar(g, "N0", t)[0], dijkstra_to_target(g, "N0", t)[0])


if __name__ == "__main__":
    unittest.main()
