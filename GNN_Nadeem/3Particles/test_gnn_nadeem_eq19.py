"""Independent numerical checks and an EDEM deck substitute for Eq. (19)."""

import csv
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gnn_nadeem_eq19 import analyze_deck, calculate_frame, read_settings


def points(xs):
    return np.array([(x, 0, 0) for x in xs], dtype=float).reshape(-1, 3)


class Particle:
    def __init__(self, xs):
        self.xs = xs

    def getPositions(self):
        return points(self.xs)


class FakeDeck:
    def __init__(self, path, mode):
        if mode != "r":
            raise AssertionError("Deck must open in read-only mode")
        self.timestepValues = [0.0, 1.0, 2.0]
        self.timestep = [
            {"AM": Particle([0, 4]), "CB_SubParticle": Particle([1]),
             "B1": Particle(binder)}
            for binder in ([], [8], [8])
        ]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class GNNTests(unittest.TestCase):
    def calculate(self, groups, k=1, batch=2):
        return calculate_frame(*map(points, groups), k_neighbors=k,
                               batch_size=batch, workers=1)

    def test_segregated(self):
        self.assertEqual(self.calculate(([0, 1], [10, 11], [20, 21]))["gnn_eq19"], 0)

    def test_unequal_counts(self):
        # AM's two neighbors are CB and Binder. CB and Binder each see AM.
        row = self.calculate(([0, 4], [1], [8]))
        self.assertEqual(row["sum_other_neighbors_of_AM"], 2)
        self.assertEqual(row["sum_other_neighbors_of_CB"], 1)
        self.assertEqual(row["sum_other_neighbors_of_Binder"], 1)
        self.assertAlmostEqual(row["gnn_eq19"], 2/2 + 1/3 + 1/3)

    def test_effective_k_and_equal_counts(self):
        row = self.calculate(([0], [1], [2]), k=12)
        self.assertEqual(row["k_effective"], 2)
        self.assertEqual(row["status"], "k_reduced_small_system")
        self.assertEqual(row["gnn_eq19"], 1.5)

    def test_missing_species(self):
        row = self.calculate(([0, 4], [1], []))
        self.assertTrue(np.isnan(row["gnn_eq19"]))
        self.assertEqual(row["status"], "missing_species")

    def test_coincident_centers_exclude_only_self(self):
        row = self.calculate(([0, 0], [0], [0]), k=3)
        self.assertEqual(row["sum_other_neighbors_of_AM"], 4)
        self.assertEqual(row["sum_other_neighbors_of_CB"], 3)
        self.assertEqual(row["sum_other_neighbors_of_Binder"], 3)
        self.assertAlmostEqual(row["gnn_eq19"], 4/3)

    def test_batch_size_does_not_change_result(self):
        groups = ([0, 4], [1], [8])
        self.assertEqual(self.calculate(groups, batch=1), self.calculate(groups, batch=20))

    def test_random_label_reference_by_exact_enumeration(self):
        xs = [0, 1, 4, 9]
        rows = [
            self.calculate(([x for x in xs if x not in (b, c)], [b], [c]))
            for b, c in itertools.permutations(xs, 2)
        ]
        self.assertAlmostEqual(np.mean([row["gnn_eq19"] for row in rows]), 4/3)
        self.assertEqual(rows[0]["random_reference"], 4/3)

    def test_example_settings(self):
        settings = read_settings(Path(__file__).with_name("GNNMixingIdx_Eq19_settings.txt"))
        self.assertEqual((settings.am_type, settings.cb_type, settings.binder_type),
                         ("AM", "CB_SubParticle", "Binder"))
        self.assertEqual(settings.k_neighbors, 12)

    def test_deck_pipeline_and_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            config = out / "test_settings.txt"
            config.write_text("binder_type=B1\nk_neighbors=1\nworkers=1\n"
                              "start_time=0\nend_time=1\nmake_plots=no\n",
                              encoding="utf-8")
            analyze_deck(out / "example.dem", read_settings(config), out, DeckClass=FakeDeck)
            with (out / "gnn_eq19_by_time.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["status"], "missing_species")
            self.assertAlmostEqual(float(rows[1]["gnn_eq19"]), 5/3)
            metadata = json.loads((out / "analysis_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["binder_type"], "B1")
            self.assertEqual(metadata["saved_timesteps_analyzed"], 2)


if __name__ == "__main__":
    unittest.main()
