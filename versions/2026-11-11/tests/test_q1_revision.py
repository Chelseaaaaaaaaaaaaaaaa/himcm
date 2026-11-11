"""Analytical checks of matched product-service accounting and missing evidence."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from q1_revision import freezer_proxies, safe_product_service


class ProductServiceTests(unittest.TestCase):
    def example(self):
        return pd.DataFrame({
            "interval_start": ["2025-06-01T00:00Z", "2025-06-01T01:00Z"],
            "interval_end": ["2025-06-01T01:00Z", "2025-06-01T03:00Z"],
            "product_mass_kg": [10., 20.],
            "maximum_product_temperature_c": [-20., -18.],
            "temperature_coverage_complete": [True, True],
            "energy_kwh": [1., 3.],
        })

    def test_analytical_mass_hours_and_exact_target(self):
        result = safe_product_service(self.example(), -18.)
        self.assertEqual(result["safe_product_mass_hours_lower_bound"], 50.)
        self.assertEqual(result["metered_energy_kwh"], 4.)
        self.assertEqual(result["efficiency_lower_bound_kg_h_per_kwh"], 12.5)
        self.assertTrue(result["all_represented_service_certified"])

    def test_above_target_maximum_does_not_invent_excursion_duration(self):
        table = self.example()
        table.loc[1, "maximum_product_temperature_c"] = -15.
        result = safe_product_service(table, -18.)
        self.assertEqual(result["safe_product_mass_hours_lower_bound"], 10.)
        self.assertEqual(result["unverified_product_mass_hours"], 40.)
        self.assertEqual(result["above_target_interval_duration_h"], 2.)
        self.assertFalse(result["all_represented_service_certified"])
        self.assertNotIn("unsafe_mass_hours", result)

    def test_missing_temperature_and_unverified_snapshots_get_no_credit(self):
        table = self.example()
        table.loc[0, "maximum_product_temperature_c"] = np.nan
        table.loc[1, "temperature_coverage_complete"] = False
        result = safe_product_service(table, -18.)
        self.assertEqual(result["safe_product_mass_hours_lower_bound"], 0.)
        self.assertEqual(result["unverified_product_mass_hours"], 50.)
        self.assertEqual(result["temperature_unknown_duration_h"], 3.)
        self.assertEqual(result["efficiency_lower_bound_kg_h_per_kwh"], 0.)

    def test_unknown_mass_is_exposed_and_never_filled(self):
        table = self.example()
        table.loc[1, "product_mass_kg"] = np.nan
        result = safe_product_service(table, -18.)
        self.assertEqual(result["safe_product_mass_hours_lower_bound"], 10.)
        self.assertEqual(result["mass_unknown_duration_h"], 2.)

    def test_internal_and_boundary_gaps_invalidate_energy_denominator(self):
        table = self.example()
        table.loc[1, "interval_start"] = "2025-06-01T02:00Z"
        result = safe_product_service(table, -18., observation_start="2025-05-31T23:00Z",
                                      observation_end="2025-06-01T04:00Z")
        self.assertEqual(result["gap_duration_h"], 3.)
        self.assertEqual(result["known_metered_energy_kwh"], 4.)
        self.assertTrue(np.isnan(result["metered_energy_kwh"]))
        self.assertTrue(np.isnan(result["efficiency_lower_bound_kg_h_per_kwh"]))

    def test_missing_energy_and_zero_energy_are_not_infinite_efficiency(self):
        for value in (0., np.nan):
            table = self.example()
            table["energy_kwh"] = value
            result = safe_product_service(table, -18.)
            self.assertTrue(np.isnan(result["efficiency_lower_bound_kg_h_per_kwh"]))

    def test_invalid_or_overlapping_intervals_are_rejected(self):
        for name, value in (("product_mass_kg", -1.), ("energy_kwh", -1.),
                            ("maximum_product_temperature_c", np.inf),
                            ("temperature_coverage_complete", "True"),
                            ("interval_start", "2025-05-31T23:30Z"),
                            ("interval_end", "2025-06-01T00:00Z")):
            table = self.example()
            if name == "temperature_coverage_complete":
                table[name] = table[name].astype(object)
            table.loc[1, name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_product_service(table, -18.)
        with self.assertRaises(ValueError):
            safe_product_service(self.example().drop(columns="energy_kwh"), -18.)
        with self.assertRaises(ValueError):
            safe_product_service(self.example(), np.nan)
        with self.assertRaises(ValueError):
            safe_product_service(self.example(), -18., observation_end="2025-06-01T02:00Z")

    def test_equipment_proxy_does_not_fabricate_product_service(self):
        table = freezer_proxies()
        self.assertEqual(len(table), 2)
        self.assertTrue(table.safe_product_mass_hours_lower_bound.isna().all())
        self.assertTrue(table.efficiency_lower_bound_kg_h_per_kwh.isna().all())
        np.testing.assert_allclose(table.display_area_m2, table.display_area_ft2 * .09290304)
        np.testing.assert_allclose(table.energy_intensity_kwh_per_m2_day,
                                   table.daily_energy_kwh_per_day / table.display_area_m2)


if __name__ == "__main__":
    unittest.main()
