#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent unit + property tests; no EDEM license needed.

Run: python -m unittest -v test_gnn_nadeem_eq18.py
"""
import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gnn_nadeem_eq18 import (
    Settings, add_derivative, analyze_deck, calculate_frame,
    get_particle_positions, gnn_eq18_from_cross_counts,
    parse_selector, read_settings, select_timesteps, validate_settings,
)


def slow_independent_reference(AM, CB, k):
    """O(N^2) reference; does NOT reuse production cKDTree logic.

    Explicitly implements the full expression in Eq. (18).
    Avoid tied distances in cross-check inputs, so nearest sets are unambiguous.
    """
    p = np.concatenate((AM, CB), axis=0)
    NA, NB, N = len(AM), len(CB), len(p)
    k = min(k, N - 1)
    sum_ab = 0.0
    sum_ba = 0.0
    for i in range(N):
        squared_distances = np.sum((p - p[i]) ** 2, axis=1)
        squared_distances[i] = np.inf
        ids = np.argsort(squared_distances, kind="stable")[:k]
        if i < NA:
            sum_ab += np.count_nonzero(ids >= NA) / k
        else:
            sum_ba += np.count_nonzero(ids < NA) / k
    return (1 / N) * ((N / NB) * sum_ab + (N / NA) * sum_ba)


class TestEq18Algebra(unittest.TestCase):
    def test_eq18_cross_denominators_are_reversed_relative_to_old_code(self):
        # NA=4, NB=2, k=2; sums of fractions are 1 and 2.
        self.assertAlmostEqual(gnn_eq18_from_cross_counts(2, 4, 4, 2, 2), 1.0)
        self.assertNotAlmostEqual(2 / (2 * 4) + 4 / (2 * 2), 1.0)

    def test_two_opposite_particles_yield_two_not_one(self):
        self.assertEqual(gnn_eq18_from_cross_counts(1, 1, 1, 1, 1), 2.0)

    def test_both_sums_zero(self):
        self.assertEqual(gnn_eq18_from_cross_counts(0, 0, 10, 20, 8), 0.0)

    def test_missing_species_nan(self):
        self.assertTrue(math.isnan(gnn_eq18_from_cross_counts(0, 0, 0, 10, 1)))
        self.assertTrue(math.isnan(gnn_eq18_from_cross_counts(0, 0, 10, 0, 1)))

    def test_negative_count_fails(self):
        with self.assertRaises(ValueError):
            gnn_eq18_from_cross_counts(-1, 0, 5, 5, 2)

    def test_overflow_count_fails(self):
        with self.assertRaises(ValueError):
            gnn_eq18_from_cross_counts(11, 0, 5, 5, 2)


class TestNeighbors(unittest.TestCase):
    def test_two_particles_exact(self):
        actual = calculate_frame(np.array([[0., 0., 0.]]),
                                 np.array([[1., 0., 0.]]), k_neighbors=12,
                                 batch_size=1, workers=1)
        self.assertEqual(actual["gnn_eq18"], 2.0)
        self.assertEqual(actual["k_effective"], 1)
        self.assertEqual(actual["status"], "k_reduced_small_system")

    def test_complete_segregation(self):
        am = np.array([[0., 0., 0.], [0., 0., 1.], [0., 0., 2.], [0., 0., 3.]])
        cb = am + np.array([100., 0., 0.])
        result = calculate_frame(am, cb, k_neighbors=2, batch_size=3, workers=1)
        self.assertEqual(result["gnn_eq18"], 0.0)
        self.assertEqual(result["sum_CB_neighbors_of_AM"], 0)
        self.assertEqual(result["sum_AM_neighbors_of_CB"], 0)

    def test_perfect_alternating_neighbors_can_exceed_one(self):
        am = np.array([[0., 0., 0.], [10., 0., 0.]])
        cb = np.array([[0.1, 0., 0.], [10.1, 0., 0.]])
        r = calculate_frame(am, cb, k_neighbors=1, workers=1)
        self.assertEqual(r["gnn_eq18"], 2.0)

    def test_no_particles_returns_nan_not_zero(self):
        r = calculate_frame(np.empty((0, 3)), np.ones((3, 3)), workers=1)
        self.assertTrue(math.isnan(r["gnn_eq18"]))
        self.assertEqual(r["status"], "missing_species")

    def test_empty_arrays_in_strange_shape_accepted(self):
        r = calculate_frame(np.array([]), np.array([[1., 2., 3.]]), workers=1)
        self.assertEqual(r["n_AM"], 0)

    def test_nan_coordinates_raise(self):
        with self.assertRaises(ValueError):
            calculate_frame(np.array([[np.nan, 0., 0.]]),
                            np.array([[0., 0., 1.]]), workers=1)

    def test_bad_coordinates_raise(self):
        with self.assertRaises(ValueError):
            calculate_frame(np.array([[0., 1.]]),
                            np.array([[0., 0., 1.]]), workers=1)

    def test_coincident_points_do_not_duplicate_neighbors(self):
        # Many equal distances: self may be missing among k+1 returned IDs.
        am = np.zeros((16, 3))
        cb = np.zeros((9, 3))
        r = calculate_frame(am, cb, k_neighbors=12, batch_size=4, workers=1)
        self.assertEqual(r["k_effective"], 12)
        self.assertTrue(math.isfinite(r["gnn_eq18"]))
        self.assertLessEqual(r["sum_CB_neighbors_of_AM"], 16 * 12)
        self.assertLessEqual(r["sum_AM_neighbors_of_CB"], 9 * 12)

    def test_random_reference_finite_population(self):
        r = calculate_frame(np.array([[0., 0., 0.]]),
                            np.array([[1., 0., 0.]]), k_neighbors=1, workers=1)
        self.assertEqual(r["random_reference"], 2.0)

    def test_unequal_abundances_bruteforce_crosscheck(self):
        rng = np.random.default_rng(918)
        am = rng.normal(size=(24, 3))
        cb = rng.normal(loc=0.2, size=(7, 3))
        for k in (1, 2, 3, 5, 12, 30):
            ref = slow_independent_reference(am, cb, k)
            got = calculate_frame(am, cb, k_neighbors=k, batch_size=5, workers=1)
            self.assertAlmostEqual(got["gnn_eq18"], ref, places=12)

    def test_ten_randomized_bruteforce_cases(self):
        rng = np.random.default_rng(1234)
        for n_A, n_B, k in ((3, 9, 1), (9, 3, 3), (5, 15, 7),
                            (23, 13, 10), (15, 22, 4),
                            (12, 29, 17), (7, 4, 3), (18, 11, 1),
                            (50, 5, 7), (6, 18, 22)):
            am = rng.uniform(-2, 2, size=(n_A, 3))
            cb = rng.uniform(-2, 2, size=(n_B, 3))
            ref = slow_independent_reference(am, cb, k)
            out = calculate_frame(am, cb, k_neighbors=k, batch_size=7, workers=2)
            self.assertAlmostEqual(out["gnn_eq18"], ref, places=12)

    def test_batch_size_invariance(self):
        rng = np.random.default_rng(4)
        am = rng.random((40, 3))
        cb = rng.random((8, 3))
        for k in (1, 5, 12, 24):
            ref = calculate_frame(am, cb, k_neighbors=k, batch_size=1, workers=1)
            for batch in (2, 3, 12, 200):
                out = calculate_frame(am, cb, k_neighbors=k,
                                      batch_size=batch, workers=1)
                self.assertEqual(out["sum_CB_neighbors_of_AM"], ref["sum_CB_neighbors_of_AM"])
                self.assertEqual(out["sum_AM_neighbors_of_CB"], ref["sum_AM_neighbors_of_CB"])

    def test_large_unequal_random_mix_close_to_one(self):
        rng = np.random.default_rng(303)
        p = rng.random((5000, 3))
        types = rng.permutation(5000)
        am = p[types[:4500]]
        cb = p[types[4500:]]
        r = calculate_frame(am, cb, k_neighbors=12, batch_size=600, workers=2)
        self.assertAlmostEqual(r["gnn_eq18"], r["random_reference"], delta=0.055)


class TestSettingsAndTimes(unittest.TestCase):
    def test_old_two_line_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "GNNMixingIdx_settings.txt"
            p.write_text("Analysis_start_time (s)\n0.8\n\n"
                         "Analysis_end_time(s)\n14\n\n"
                         "Number of Neigbor Particle\n12\n\nGenerate_plots?\nyes\n")
            s = read_settings(p)
            self.assertEqual((s.start_time, s.end_time, s.k_neighbors), (0.8, 14, 12))
            self.assertTrue(s.make_plots)

    def test_modern_settings_particle_selectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.txt"
            p.write_text("start_time = 1.2\nend_time = 9\n"
                         "k_neighbors=24\nam_type = 0\ncb_type = CB_SubParticle\n"
                         "make_plots = no\nbatch_size=400\nworkers=-1\n")
            s = read_settings(p)
            self.assertEqual(s.am_type, 0)
            self.assertEqual(s.cb_type, "CB_SubParticle")
            self.assertEqual(s.k_neighbors, 24)
            self.assertEqual(s.workers, -1)
            self.assertFalse(s.make_plots)

    def test_does_not_accidentally_parse_numbers_in_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.txt"
            p.write_text("start_time=2\nend_time=3\nk_neighbors=12\n")
            self.assertEqual(read_settings(p).start_time, 2.0)

    def test_unknown_label_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.txt"
            p.write_text("[wrong] 42\n")
            with self.assertRaises(ValueError):
                read_settings(p)

    def test_duplicate_label_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.txt"
            p.write_text("start_time=1\nstart_time=2\n")
            with self.assertRaises(ValueError):
                read_settings(p)

    def test_sanity_check_settings(self):
        with self.assertRaises(ValueError):
            validate_settings(Settings(k_neighbors=0))
        with self.assertRaises(ValueError):
            validate_settings(Settings(end_time=0))
        with self.assertRaises(ValueError):
            validate_settings(Settings(am_type="A", cb_type="A"))
        with self.assertRaises(ValueError):
            validate_settings(Settings(workers=0))

    def test_select_inclusive_end(self):
        values = [0.2, 0.8, 2.0, 13.9, 14.0, 14.1]
        np.testing.assert_array_equal(select_timesteps(values, 0.8, 14), [1, 2, 3, 4])

    def test_select_empty_works(self):
        self.assertEqual(select_timesteps([0, 1, 2], 4, 5).size, 0)

    def test_reject_nonmonotonic_timestamps(self):
        with self.assertRaises(ValueError):
            select_timesteps([0, 1, 1], 0, 1)

    def test_selector_index_or_name(self):
        self.assertEqual(parse_selector("0"), 0)
        self.assertEqual(parse_selector("CB_SubParticle"), "CB_SubParticle")

    def test_derivative_uneven_timestamps(self):
        # y=2*t, exact derivative 2 for any uneven sampling.
        rows = [{"time_s": t, "gnn_eq18": 2*t} for t in [0., 0.3, 2.1, 4.0]]
        add_derivative(rows)
        np.testing.assert_allclose([r["dGNN_dt_per_s"] for r in rows], [2]*4)

    def test_derivative_one_point_nan(self):
        rows = [{"time_s": 5.0, "gnn_eq18": 1.0}]
        add_derivative(rows)
        self.assertTrue(math.isnan(rows[0]["dGNN_dt_per_s"]))


class FakeParticle:
    def __init__(self, xyz):
        self.xyz = xyz

    def getPositions(self):
        return self.xyz


class FakeStep:
    def __init__(self, a, b):
        self.data = {"AM": FakeParticle(a), "CB_SubParticle": FakeParticle(b),
                     0: FakeParticle(a), 1: FakeParticle(b)}

    def __getitem__(self, key):
        return self.data[key]


class FakeDeck:
    opened_modes = []

    def __init__(self, path, mode="r"):
        self.opened_modes.append(mode)
        self.timestepValues = np.array([0., 0.8, 1.0, 1.2, 14., 14.2])
        a = np.array([[0., 0., 0.], [0., 0., 1.], [0., 0., 2.]])
        b = np.array([[20., 0., 0.], [20., 0., 1.]])
        self.timestep = [FakeStep(a, b) for _ in self.timestepValues]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class TestFakeEDEMIntegration(unittest.TestCase):
    def test_reads_either_named_or_indexed_types(self):
        with FakeDeck("dummy.dem", mode="r") as deck:
            self.assertEqual(get_particle_positions(deck, 0, "AM").shape, (3, 3))
            self.assertEqual(get_particle_positions(deck, 0, 1).shape, (2, 3))

    def test_missing_particle_type_fails_loudly(self):
        with FakeDeck("dummy.dem", mode="r") as deck:
            with self.assertRaisesRegex(RuntimeError, "Verify"):
                get_particle_positions(deck, 0, "nonexistent")

    def test_analyze_exports_csv_and_respects_readonly_and_endtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(start_time=0.8, end_time=14.0,
                                k_neighbors=2, batch_size=2,
                                workers=1, make_plots=False)
            out = Path(tmp) / "output"
            rows = analyze_deck("dummy.dem", settings, out, DeckClass=FakeDeck)
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["time_s"] for r in rows], [0.8, 1.0, 1.2, 14.0])
            self.assertEqual(FakeDeck.opened_modes[-1], "r")
            self.assertTrue((out / "gnn_eq18_by_time.csv").is_file())
            with (out / "gnn_eq18_by_time.csv").open(encoding="utf-8-sig") as f:
                contents = list(csv.DictReader(f))
            self.assertEqual(len(contents), 4)
            self.assertIn("gnn_eq18", contents[0])
            self.assertIn("random_reference", contents[0])

    def test_no_frames_in_window_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Settings(start_time=3., end_time=5., make_plots=False)
            with self.assertRaisesRegex(ValueError, "No saved"):
                analyze_deck("dummy.dem", cfg, tmp, DeckClass=FakeDeck)


if __name__ == "__main__":
    unittest.main(verbosity=2)
