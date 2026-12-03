import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import stress_collision_based as stress


class Collision:
    def __init__(self, second, start, force):
        self.second = second
        self.start = start
        self.force = force

    def getNumCollisions(self): return 1
    def getFirstIds(self): return [1]
    def getSecondIds(self): return [self.second]
    def getStartTime(self): return [self.start]
    def getEndTimes(self): return [9]
    def getTotalNormalForce(self): return [[self.force, 0, 0]]
    def getTotalTangentialForce(self): return [[0, 0, 0]]
    def getMaxNormalForce(self): return [[90, 0, 0]]
    def getMaxTangentialForce(self): return [[0, 0, 0]]
    def getPositions(self): return [[0, 0, 0]]
    def getNormalEnergy(self): return [4]
    def getShearEnergy(self): return [2]
    def getFirstRadius(self): return [0.001]
    def getSecondRadius(self): return [0.001]


class Particles:
    def __init__(self, ids):
        self.ids = ids

    def getIds(self): return self.ids
    def getMass(self): return np.full(len(self.ids), 2.)
    def getSphereRadii(self): return np.full(len(self.ids), 0.001)
    def getAngularVelocity(self): return np.ones((len(self.ids), 3))


class FakeDeck:
    def __init__(self, path, mode):
        assert mode == "r"
        self.timestepValues = [3, 4, 6, 8]
        self.timestep = []
        for second, start, force, ids in (
            (2, 2.5, 10, [2]), (2, 2.5, 10, [2]),
            (3, 5, 20, [2, 3]), (3, 7, 30, [3])
        ):
            self.timestep.append(SimpleNamespace(
                h5ParticleTypes=("NCM", "Other"),
                particle={"NCM": Particles([1]), "Other": Particles(ids)},
                collision=SimpleNamespace(surfSurf=Collision(second, start, force)),
            ))

    def __enter__(self): return self
    def __exit__(self, *args): return False


class SettingsAndStressTests(unittest.TestCase):
    def test_supplied_settings(self):
        settings = stress.load_settings(Path("Stress_settings.txt"))
        self.assertEqual((settings.start_time, settings.end_time, settings.extract_data_time,
                          settings.host_particle_material, settings.high_impact_threshold),
                         (4, 8, 6, "NCM", 80))
        self.assertTrue(settings.generate_plots)

    def test_no_cross_event_matching(self):
        old = stress.collision_event_keys(np.array([1]), np.array([2]), np.array([1.]))
        new = stress.collision_event_keys(np.array([2, 2]), np.array([1, 1]), np.array([1., 2.]))
        result = stress.match_previous(new, np.zeros((2, 3)), old, np.zeros((1, 3)))
        np.testing.assert_array_equal(result, [0, -1])

    def test_duplicate_key_matches_by_position(self):
        keys = stress.collision_event_keys(np.array([1, 1]), np.array([2, 2]), np.array([1., 1.]))
        initial = np.array([[0., 0., 0.], [10., 0., 0.]])
        np.testing.assert_array_equal(stress.match_previous(keys, initial[::-1], keys, initial), [1, 0])

    def test_empty_collision_needs_only_count_getter(self):
        step = SimpleNamespace(collision=SimpleNamespace(
            surfSurf=SimpleNamespace(getNumCollisions=lambda: 0)))
        settings = stress.load_settings(Path("Stress_settings.txt"))
        particles = stress.build_particle_metadata(step, None, {}, True)
        summary, detail, state = stress.analyze_timestep(
            step, 6.0, 4.0, settings, particles, stress.HostTypeMetadata(()), {}, {}, None, True
        )
        self.assertEqual(summary["number_of_collisions"], 0)
        self.assertIsNone(detail)
        self.assertIsNone(state)

    def test_stages_have_separate_outputs_and_exclusive_boundary(self):
        settings = replace(stress.load_settings(Path("Stress_settings.txt")), generate_plots=False)
        with TemporaryDirectory() as folder:
            deck = Path(folder) / "mix.dem"
            for stage in ("binary", "binder"):
                stress.process_dem_file(deck, settings, FakeDeck, stage=stage, binder_start=6)
            for label, expected in (("AM_CB", [4]), ("AM_CB_Binder", [6, 8])):
                path = deck.with_name(f"mix_{label}_collision_over_timeAllparticle.csv")
                with path.open() as stream:
                    self.assertEqual([float(row["time"]) for row in csv.DictReader(stream)], expected)
            self.assertTrue(list(deck.parent.glob("mix_AM_CB_collision_extracted_at_*.csv")))
            self.assertTrue(list(deck.parent.glob("mix_AM_CB_Binder_collision_extracted_at_*.csv")))

    def test_two_stage_scripts_use_configured_windows_without_binder_start(self):
        settings = replace(stress.load_settings(Path("Stress_settings.txt")), generate_plots=False)
        with TemporaryDirectory() as folder:
            deck = Path(folder) / "mix.dem"
            for stage, label, expected in (
                ("binary", "AM_CB", [4]),
                ("binder", "AM_CB_Binder", [6, 8]),
            ):
                window = replace(settings, start_time=expected[0], end_time=expected[-1],
                                 extract_data_time=expected[0])
                stress.process_dem_file(deck, window, FakeDeck, stage=stage)
                path = deck.with_name(f"mix_{label}_collision_over_timeAllparticle.csv")
                with path.open() as stream:
                    self.assertEqual([float(row["time"]) for row in csv.DictReader(stream)], expected)

    def test_empty_stage_has_clear_error(self):
        settings = replace(stress.load_settings(Path("Stress_settings.txt")), generate_plots=False)
        with TemporaryDirectory() as folder:
            deck = Path(folder) / "mix.dem"
            with self.assertRaisesRegex(ValueError, "no saved frames"):
                stress.process_dem_file(deck, settings, FakeDeck, stage="binder", binder_start=9)

    def test_particle_stress_sums_repeated_endpoints(self):
        detail = {
            "first_particle_id": np.array([1, 3]),
            "second_particle_id": np.array([2, 1]),
            "normal_stress_value_per_collision": np.array([3.0, 7.0]),
            "shear_stress_value_per_collision": np.array([1.0, 2.0]),
            "stress_value_per_collision": np.array([4.0, 8.0]),
        }
        counts, values, missing = stress.particle_stress_at_extract(np.arange(1, 5), detail)
        np.testing.assert_array_equal(counts, [2, 1, 1, 0])
        np.testing.assert_allclose(values, [[10, 3, 7, 0], [3, 1, 2, 0], [12, 4, 8, 0]])
        self.assertEqual(missing, 0)
        counts, _, missing = stress.particle_stress_at_extract(np.array([1, 2]), detail)
        np.testing.assert_array_equal(counts, [2, 1])
        self.assertEqual(missing, 1)

    def test_pdf_normalization_and_zero_mass(self):
        rows = list(stress.stress_pdf_rows(np.array([0., 0., 1., 3.])))
        self.assertEqual(rows[0][5], 0.5)
        self.assertAlmostEqual(sum(row[6] * (row[2] - row[1]) for row in rows[1:]), 0.5)
        self.assertEqual(list(stress.stress_pdf_rows(np.zeros(3)))[0][5], 1)
        self.assertEqual(list(stress.stress_pdf_rows(np.array([]))), [])

    def test_extract_pdf_files_are_separate_for_each_stage(self):
        settings = replace(stress.load_settings(Path("Stress_settings.txt")), generate_plots=False)
        with TemporaryDirectory() as folder:
            deck = Path(folder) / "mix.dem"
            for stage in ("binary", "binder"):
                stress.process_dem_file(deck, settings, FakeDeck, stage=stage, binder_start=6)
            base = deck.parent
            self.assertEqual(len(list(base.glob("*_particle_stress_pdf_at_*.csv"))), 2)
            data = next(base.glob("mix_AM_CB_Binder_particle_stress_extracted_at_*.csv"))
            with data.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["particle_id"]) for row in rows], [1, 2, 3])
            self.assertEqual([int(row["collision_count"]) for row in rows], [1, 0, 1])
            expected = 10 / (np.pi * 1e-6)
            np.testing.assert_allclose([float(row["total_stress_sum_pa"]) for row in rows],
                                       [expected, 0, expected])
            pdf = next(base.glob("mix_AM_CB_Binder_particle_stress_pdf_at_*.csv"))
            with pdf.open() as stream:
                mass = {row["component"]: float(row["probability"]) for row in csv.DictReader(stream)
                        if row["record_type"] == "zero_mass"}
            self.assertEqual(mass, {"normal": 1/3, "shear": 1, "total": 1/3})

    def test_pipeline_new_ids_warmup_csv_and_plots(self):
        settings = stress.load_settings(Path("Stress_settings.txt"))
        with TemporaryDirectory() as folder:
            base = Path(folder)
            stress.process_dem_file(base / "mix.dem", settings, deck_class=FakeDeck)
            with (base / "mix_collision_over_timeAllparticle.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(row["time"]) for row in rows], [4, 6, 8])
            self.assertEqual(float(rows[1]["collision_frequency"]), 0.5)
            self.assertEqual(float(rows[1]["high_impact_event_fraction"]), 1.0)
            self.assertAlmostEqual(float(rows[1]["Ave_SI_total_per_particle"]), 1.0)
            self.assertAlmostEqual(float(rows[1]["Ave_number_of_collisions_per_particle"]), 2/3)
            area = np.pi * 1e-6
            for row, force in zip(rows, (10, 10, 15)):
                self.assertAlmostEqual(float(row["Ave_stress_value_per_collision"]), force/area)
            extracts = list(base.glob("mix_collision_extracted_at_*.csv"))
            self.assertEqual(len(extracts), 1)
            with extracts[0].open() as stream:
                event = next(csv.DictReader(stream))
            self.assertEqual((float(event["time"]), int(event["second_particle_id"])), (6, 3))
            self.assertAlmostEqual(float(event["specific_energy_total_per_collision"]), 6)
            self.assertGreater((base / "mix_collision_over_time.png").stat().st_size, 0)
            disabled = replace(settings, calc_stress_intensity=False, calc_collision_force=False,
                               calc_stress_tensor=False, generate_plots=False)
            stress.process_dem_file(base / "disabled.dem", disabled, deck_class=FakeDeck)
            self.assertFalse(list(base.glob("disabled*.png")))


if __name__ == "__main__":
    unittest.main()
