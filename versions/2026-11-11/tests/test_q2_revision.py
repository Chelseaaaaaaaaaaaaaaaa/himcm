"""Analytic and accounting checks for the PDF-aligned Q2 scenarios.

Run from himcm/: python -m unittest discover -s tests -p 'test_q2_revision.py'
"""
from __future__ import annotations

import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import q2_revision as q2


class Q2AnalyticChecks(unittest.TestCase):
    def test_fan_limit_applies_to_service_and_remaining_deficit(self):
        baseline = np.array([35.0, 28.0, 25.0])
        raw = np.array([28.0, 20.0, 20.0])
        assessed = q2._assessed_set(baseline, raw, fan=True)
        np.testing.assert_allclose(assessed, [32.0, 25.0, 22.0])
        _, credited = q2._credited_drop(baseline, raw, fan=True)
        np.testing.assert_allclose(credited, [3.0, 2.0, 0.0])
        coverage = 0.4
        residual = q2._residual_deficit(baseline, assessed, coverage)
        np.testing.assert_allclose(
            np.maximum(baseline - q2.TARGET_SET_C, 0.0) - residual,
            coverage * credited,
        )

    def test_warming_is_retained_in_residual_even_when_service_is_zero(self):
        raw, credited = q2._credited_drop([34.0], [36.0], fan=True)
        self.assertEqual(float(credited[0]), 0.0)
        self.assertEqual(float(q2._residual_deficit([34.0], [36.0], 1.0)[0]), 10.0)

    def test_uncovered_passengers_remain_in_mean_and_hotspot(self):
        np.testing.assert_allclose(q2._population_set([35.0], [30.0], 0.2), [34.0])
        np.testing.assert_allclose(q2._hottest_set([35.0], [30.0], 0.2), [35.0])
        np.testing.assert_allclose(q2._population_set([35.0], [np.nan], 0.0), [35.0])

    def test_valid_support_excludes_nan_without_poisoning_sum(self):
        self.assertEqual(q2._weighted_sum([2.0, np.nan], [3.0, 5.0], [True, False]), 6.0)
        with self.assertRaises(ValueError):
            q2._weighted_sum([2.0, np.nan], [3.0, 5.0], [True, True])

    def test_whole_station_off_matches_analytic_heat_balance(self):
        temperature, moisture = q2._steady_state(1, "Off", zoned=False)
        load = q2.Q2B_PEOPLE[1] * q2.Q2B_SENSIBLE_W_PERSON + q2.Q2B_LIGHTS_W.sum()
        loss = q2.Q2B_OUTDOOR_FLOW_KG_S.sum() * q2.Q2B_CP_J_KG_K + q2.Q2B_UA_W_K.sum()
        expected = q2.Q2B_PERIOD_T_C[1] + load / loss
        np.testing.assert_allclose(temperature, expected, atol=1e-12)
        np.testing.assert_allclose(moisture, q2._outdoor_states()[1], atol=1e-12)

    def test_zero_load_constant_outdoor_state_is_preserved(self):
        with patch.object(q2, "Q2B_PERIOD_T_C", np.full(3, 32.0)), \
             patch.object(q2, "Q2B_PEOPLE", np.zeros(3)), \
             patch.object(q2, "Q2B_LIGHTS_W", np.zeros(3)):
            simulation = q2._simulate_euler("Off", 10.0)
        np.testing.assert_allclose(simulation["mean_t"], 32.0, atol=1e-12)
        np.testing.assert_allclose(simulation["mean_w"], simulation["mean_w"][0, 0], atol=1e-12)

    def test_invalid_steps_and_exchange_fail_before_simulation(self):
        for step in (0.0, -1.0, np.nan, np.inf, 7.0):
            with self.subTest(step=step), self.assertRaises(ValueError):
                q2._period_grid(step)
        with self.assertRaises(ValueError):
            q2._simulate_euler("C", 900.0)
        for kwargs in ({"outdoor_scale": -1}, {"mixing_scale": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                q2._simulate_euler("Off", 10.0, **kwargs)

    def test_q2a_empty_shelter_receives_no_service_but_uses_energy(self):
        with patch.object(q2, "Q2A_PEOPLE", np.zeros(3)):
            table = q2._run_q2a()
        np.testing.assert_allclose(table["G_person_C_h"], 0.0)
        np.testing.assert_allclose(table["residual_deficit_person_C_h"], 0.0)
        self.assertTrue((table.loc[table.system.ne("Off"), "full_schedule_energy_kWh"] > 0).all())

    def test_q2a_domain_exclusion_retains_common_window(self):
        def limited_comfort(t, rh, speed):
            t = np.asarray(t, dtype=float)
            valid = t < 33.5
            return np.where(valid, t, np.nan), valid, np.ones(t.shape, dtype=bool)

        with patch.object(q2, "_comfort", side_effect=limited_comfort):
            table = q2._run_q2a()
        np.testing.assert_allclose(table["matched_passenger_h"], 17.5)
        np.testing.assert_allclose(table["shared_unknown_person_h"], 3.75)
        self.assertTrue(np.isfinite(table["G_person_C_h"]).all())
        self.assertTrue(np.isfinite(table["residual_deficit_person_C_h"]).all())


class Q2StationAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = q2._evaluate_dynamic_bundle(10.0)
        cls.summary = q2._dynamic_summary(cls.bundle).set_index("device")
        cls.ledger = q2._dynamic_zone_rows(cls.bundle)

    def test_ledger_counts_device_electricity_once(self):
        ledger_energy = self.ledger.groupby("device")["device_energy_increment_kWh"].sum()
        for device, expected in {"Off": 0.0, "A": 0.125, "B": 0.6, "C": 1.25}.items():
            self.assertAlmostEqual(ledger_energy.loc[device], expected, places=12)
            self.assertAlmostEqual(self.summary.loc[device, "active_energy_kWh"], expected, places=12)

    def test_ledger_service_and_residual_reconcile_with_summary(self):
        for device, group in self.ledger.groupby("device"):
            self.assertAlmostEqual(group["active_G_person_C_h"].sum(), self.summary.loc[device, "G_active_person_C_h"], places=10)
            self.assertAlmostEqual(group["afterglow_G_person_C_h"].sum(), self.summary.loc[device, "G_afterglow_person_C_h"], places=10)
            self.assertAlmostEqual(group["residual_deficit_person_C_h"].sum(), self.summary.loc[device, "residual_deficit_person_C_h"], places=10)

    def test_fan_mean_exposure_agrees_with_deficit_reduction(self):
        off, fan = self.summary.loc["Off"], self.summary.loc["A"]
        self.assertAlmostEqual(
            fan["G_total_person_C_h"],
            off["residual_deficit_person_C_h"] - fan["residual_deficit_person_C_h"], places=10,
        )
        self.assertAlmostEqual(
            off["mean_zone_set_device_c"] - fan["mean_zone_set_device_c"],
            fan["G_total_person_C_h"] / fan["matched_passenger_h"], places=10,
        )
        self.assertEqual(fan["G_afterglow_person_C_h"], 0.0)
        self.assertGreater(self.summary.loc["B", "G_afterglow_person_C_h"], 0.0)

    def test_evaporation_matches_steady_supply_mass_balance(self):
        steady, _ = q2._steady_bundle(zoned=True)
        steady = steady.set_index("device")
        for device in ("B", "C"):
            self.assertGreater(self.summary.loc[device, "modeled_evaporation_L"], 0.0)
            self.assertAlmostEqual(
                self.summary.loc[device, "modeled_evaporation_L"],
                steady.loc[device, "modeled_evaporation_L"], places=10,
            )


if __name__ == "__main__":
    unittest.main()
