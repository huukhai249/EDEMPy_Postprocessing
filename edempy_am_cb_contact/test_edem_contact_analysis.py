"""Independent unit tests for edem_contact_analysis.py. Requires NumPy only.

Run: python -m unittest -v test_edem_contact_analysis.py
No Altair license, EDEMpy import, or .dem file is required for these tests.
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from edem_contact_analysis import (
    analyze_snapshot, analyze_edem_timestep, particle_names,
    select_indices, write_results,
)


class MockParticle:
    def __init__(self, ids):
        self.ids = np.asarray(ids, dtype=np.int64)

    def getIds(self):
        return self.ids


class MockSurfContacts:
    def __init__(self, contacts, overlap=None):
        self.contacts = np.asarray(contacts, dtype=np.int64).reshape((-1, 2))
        self.overlap = np.asarray(overlap if overlap is not None else
                                  [1.0] * len(self.contacts), dtype=float)

    def getIds(self):
        return self.contacts

    def getNormalOverlap(self):
        return self.overlap


class MockTimestep:
    def __init__(self, am, cb, contacts, overlap=None):
        self.particle = {"AM": MockParticle(am), "CB_SubParticle": MockParticle(cb)}
        self.contact = type("ContactData", (), {"surfSurf": MockSurfContacts(contacts, overlap)})()


class MockDeck:
    def __init__(self, timesteps, times=None):
        self.timestep = timesteps
        self.numTimesteps = len(timesteps)
        self.timestepValues = times or list(range(len(timesteps)))
        self.particleNames = ["AM", "CB_SubParticle"]


class TestContactAnalysis(unittest.TestCase):
    def test_mixed_types_both_directions_and_histogram(self):
        # AM 10: 3 CB records; AM 11: 1; AM 12,13: zero.
        pairs = [[10,20],[21,10],[10,22],[11,20],[10,11],[20,21],[33,10]]
        s = analyze_snapshot([10,11,12,13], [20,21,22], pairs, chunk_size=2)
        self.assertEqual(s.am_cb_contacts, 4)
        self.assertEqual(s.total_pp_contacts, 7)
        self.assertEqual(s.contacted_am, 2)
        self.assertAlmostEqual(s.mean_contacts_per_am, 1.0)
        self.assertAlmostEqual(s.fraction_am_contacted, .5)
        self.assertEqual(s.maximum_contacts_per_am, 3)
        np.testing.assert_array_equal(s.sorted_am_ids, [10,11,12,13])
        np.testing.assert_array_equal(s.counts_per_am, [3,1,0,0])
        np.testing.assert_array_equal(s.histogram, [2,1,0,1])
        self.assertEqual(int(s.histogram.sum()), s.n_am)
        self.assertEqual(int(np.dot(np.arange(len(s.histogram)), s.histogram)), 4)

    def test_unsorted_ids(self):
        s = analyze_snapshot([13,11,10,12], [22,20,21], [[21,10],[11,20]])
        np.testing.assert_array_equal(s.sorted_am_ids, [10,11,12,13])
        np.testing.assert_array_equal(s.counts_per_am, [1,1,0,0])

    def test_no_contacts_and_empty_EDEM_array(self):
        for pairs in ([], np.empty((0,2), dtype=np.int64)):
            s = analyze_snapshot([1,2,3], [4,5], pairs)
            self.assertEqual(s.am_cb_contacts, 0)
            self.assertEqual(s.contacted_am, 0)
            np.testing.assert_array_equal(s.histogram, [3])

    def test_only_AM_AM_and_CB_CB(self):
        s = analyze_snapshot([1,2], [3,4], [[1,2],[3,4]])
        self.assertEqual(s.am_cb_contacts, 0)
        self.assertEqual(s.total_pp_contacts, 2)

    def test_duplicate_IDs_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze_snapshot([1,1], [2], [[1,2]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze_snapshot([1], [2,2], [[1,2]])

    def test_overlap_between_groups_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            analyze_snapshot([1,2], [2,3], [[1,2]])

    def test_invalid_contact_shape_rejected(self):
        with self.assertRaisesRegex(ValueError, r"\(N, 2\)"):
            analyze_snapshot([1], [2], [[1,2,3]])

    def test_non_integer_id_dtype_rejected(self):
        with self.assertRaisesRegex(ValueError, "integers"):
            analyze_snapshot([1.0], [2], [[1,2]])
        with self.assertRaisesRegex(ValueError, "integer"):
            analyze_snapshot([1], [2], [[1.,2.]])

    def test_contact_definition_overlap_positive_only(self):
        pairs = [[1,9], [9,2], [2,10], [10,1]]
        overlaps = [.01, 0.0, -.01, .5]
        s = analyze_snapshot([1,2], [9,10], pairs,
                             contact_definition="overlap", normal_overlaps=overlaps)
        self.assertEqual(s.am_cb_contacts, 2)
        np.testing.assert_array_equal(s.counts_per_am, [2,0])
        with self.assertRaisesRegex(ValueError, "requires"):
            analyze_snapshot([1], [9], [[1,9]], contact_definition="overlap")
        with self.assertRaisesRegex(ValueError, "different lengths"):
            analyze_snapshot([1], [9], [[1,9]], contact_definition="overlap", normal_overlaps=[])

    def test_large_64_bit_ids_not_rounded(self):
        a = 2**54 + 123
        b = 2**54 + 567
        s = analyze_snapshot(np.array([a], dtype=np.int64),
                             np.array([b], dtype=np.int64),
                             np.array([[b,a]], dtype=np.int64))
        self.assertEqual(s.am_cb_contacts, 1)

    def test_pure_python_oracle_randomized(self):
        rng = np.random.default_rng(405)
        am = np.arange(1000, 1060, dtype=np.int64)
        cb = np.arange(2000, 2070, dtype=np.int64)
        other = np.arange(4000, 4010, dtype=np.int64)
        pool = np.concatenate((am, cb, other))
        for _ in range(40):
            pairs = rng.choice(pool, size=(500, 2))
            overlaps = rng.choice([-.1, 0.0, .1], size=len(pairs))
            for mode in ["detected", "overlap"]:
                result = analyze_snapshot(am, cb, pairs, contact_definition=mode,
                                          normal_overlaps=overlaps if mode=="overlap" else None,
                                          chunk_size=47)
                ref = {int(x): 0 for x in am}
                a_set, c_set = set(am), set(cb)
                for (left, right), gap in zip(pairs, overlaps):
                    if mode == "overlap" and not (gap > 0):
                        continue
                    if left in a_set and right in c_set:
                        ref[int(left)] += 1
                    if right in a_set and left in c_set:
                        ref[int(right)] += 1
                expected = [ref[int(x)] for x in sorted(am)]
                np.testing.assert_array_equal(result.counts_per_am, expected)
                self.assertEqual(result.am_cb_contacts, sum(expected))
                self.assertEqual(result.contacted_am, sum(x>0 for x in expected))

    def test_mock_EDEMpy_adapter_and_indices(self):
        deck = MockDeck([
            MockTimestep([1,2],[9], [[1,9]]),
            MockTimestep([1,2],[9], [[9,2], [1,2]]),
            MockTimestep([1,2],[9], [[1,9], [9,2]]),
        ], times=[0.0, 0.1, 0.2])
        self.assertEqual(list(particle_names(deck)), ["AM", "CB_SubParticle"])
        self.assertEqual(select_indices(deck, first_time=.09, last_time=.2), [1,2])
        self.assertEqual(select_indices(deck, only_last=True), [2])
        s = analyze_edem_timestep(deck, 1, "AM", "CB_SubParticle", "detected")
        self.assertEqual(s.am_cb_contacts, 1)
        self.assertEqual(s.contacted_am, 1)

    def test_realistic_one_million_AM_performance_shape(self):
        # Keeps unit-test memory modest but exercises O(n_am) bookkeeping.
        am = np.arange(1,100_001, dtype=np.int64)
        cb = np.arange(300_001,310_001, dtype=np.int64)
        pairs = np.column_stack((am[::10], np.repeat(cb[0], len(am[::10]))))
        s = analyze_snapshot(am, cb, pairs, chunk_size=2_500)
        self.assertEqual(s.n_am, 100_000)
        self.assertEqual(s.contacted_am, 10_000)
        self.assertEqual(s.am_cb_contacts, 10_000)
        self.assertAlmostEqual(s.fraction_am_contacted, .1)
        np.testing.assert_array_equal(s.histogram, [90_000,10_000])

    def test_csv_writer_and_expected_count(self):
        deck = MockDeck([MockTimestep([1,2,3],[9,10], [[1,9],[9,2], [1,2]])], [12.5])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            rows = write_results(deck, [0], target, "AM", "CB_SubParticle",
                                 "detected", 100, save_last_am_csv=True,
                                 expected_last_count=2)
            self.assertEqual(rows[0]["am_cb_contact_records"], 2)
            with (target/"am_cb_Pk.csv").open(encoding="utf-8-sig", newline="") as file:
                hist = list(csv.DictReader(file))
            self.assertEqual([(int(x["contacts_per_am_k"]), int(x["n_am"])) for x in hist],
                             [(0,1),(1,2)])
            with (target/"am_cb_per_AM_last.csv").open(encoding="utf-8-sig",newline="") as file:
                particles = list(csv.DictReader(file))
            self.assertEqual(len(particles), 3)
            with (target/"analysis_metadata.json").open(encoding="utf-8") as file:
                meta = json.load(file)
            self.assertEqual(meta["definition"], "detected")
            with self.assertRaisesRegex(AssertionError, "Analyst"):
                write_results(deck,[0],target,"AM","CB_SubParticle","detected",100,
                              expected_last_count=3)

    def test_missing_AM_type_in_mock_detected(self):
        deck = MockDeck([MockTimestep([1],[9],[[1,9]])])
        with self.assertRaisesRegex(RuntimeError, "list-types"):
            analyze_edem_timestep(deck, 0, "NOT_AM", "CB_SubParticle", "detected")

    def test_all_zero_warning_and_guard(self):
        deck = MockDeck([MockTimestep([1,2],[9], [])], [5.0])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertWarnsRegex(RuntimeWarning, "ZERO AM--CB"):
                write_results(deck, [0], Path(tmp), "AM", "CB_SubParticle", "detected", 50)
            with self.assertRaisesRegex(RuntimeError, "ZERO AM--CB"):
                write_results(deck, [0], Path(tmp), "AM", "CB_SubParticle", "detected", 50,
                              error_on_all_zero=True)

    def test_partial_save_contact_warning(self):
        deck = MockDeck([MockTimestep([1],[9],[[1,9]]),
                         MockTimestep([1],[9], [])], [10., 10.1])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertWarnsRegex(RuntimeWarning, "Partial Saves"):
                write_results(deck, [0,1], Path(tmp), "AM", "CB_SubParticle", "detected", 50)

    def test_bytes_particle_names_decoded(self):
        deck = MockDeck([MockTimestep([1],[9],[[1,9]])])
        deck.particleNames = [b"AM", b"CB_SubParticle"]
        self.assertEqual(list(particle_names(deck)), ["AM", "CB_SubParticle"])

    def test_empty_AM_fails_rather_than_divide_by_zero(self):
        with self.assertRaisesRegex(ValueError, "No AM"):
            analyze_snapshot([], [2], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
