"""Decision-level regression checks; run with python -m unittest discover -s tests."""
import unittest

import numpy as np
import pandas as pd

from model import q4_revision as q4


class EffectivenessDecisionTests(unittest.TestCase):
    @staticmethod
    def candidates():
        # The middle design balances loss of service against saved energy/cost.
        rows = []
        for name, service, coverage, attainment, resource in (
                ("maximum_service", 100., .90, .80, 100.),
                ("compromise", 96., .88, .78, 30.),
                ("minimum_resource", 90., .85, .75, 20.)):
            rows.append(dict(policy_id=name, service_person_c_h=service,
                             effective_coverage=coverage, target_attainment_fraction=attainment,
                             visitor_experience_proxy=.5 * (coverage + attainment),
                             energy_kwh=resource, season_cost_usd=resource,
                             mean_useful_drop_c=1., worsened_fraction=0.,
                             max_daily_runtime_h=8, evaluable_person_fraction=1.))
        return pd.DataFrame(rows)

    def test_balancing_can_choose_compromise_instead_of_maximum_service(self):
        result = q4._add_feasibility(self.candidates(), dict(budget_usd=200., energy_cap_kwh=200.))
        self.assertEqual(result.loc[result.recommended, "policy_id"].tolist(), ["compromise"])
        self.assertTrue(result.pareto.all())

    def test_visitor_target_attainment_changes_dominance(self):
        a = self.candidates().iloc[[0]].copy()
        b = a.copy()
        b["target_attainment_fraction"] = .9
        both = pd.concat([a, b], ignore_index=True)
        self.assertEqual(q4._pareto_mask(both).tolist(), [False, True])

    def test_unknown_exposure_cannot_pass_evidence_gate(self):
        rows = self.candidates()
        rows["evaluable_person_fraction"] = .79
        result = q4._add_feasibility(rows, dict(budget_usd=200., energy_cap_kwh=200.))
        self.assertFalse(result.eligible.any())
        self.assertFalse(result.recommended.any())
        self.assertTrue(result.infeasibility_reasons.str.contains("minimum_evaluable").all())

    def test_shifted_event_conserves_arrivals_in_opening_hours(self):
        venue = q4.q3.venues[0]
        for delta in (-1, 1):
            shifted = q4._peak_shifted_venue(venue, delta)
            self.assertAlmostEqual(sum(venue["arrivals_per_hour"]), sum(shifted["arrivals_per_hour"]))
            closed = list(range(venue["hours"][0])) + list(range(venue["hours"][1], 24))
            self.assertEqual(sum(shifted["arrivals_per_hour"][h] for h in closed), 0.)

    def test_heat_perturbation_preserves_absolute_moisture_and_source(self):
        source = pd.DataFrame(dict(site_id=["abu_dhabi", "miami"], air_temperature_C=[35., 30.],
                                   relative_humidity_pct=[50., 75.], surface_pressure_Pa=[101325., 101325.],
                                   wet_bulb_temperature_C=[26., 26.]))
        before = source.copy(deep=True)
        changed = q4._heated_weather(source, q4.q3.venues[0], 2.)
        pd.testing.assert_frame_equal(source, before)
        self.assertEqual(changed.loc[0, "air_temperature_C"], 37.)
        self.assertEqual(changed.loc[1, "air_temperature_C"], 30.)
        old_w = q4.q3.humidity_ratio(35., 50., 101325.)
        new_w = q4.q3.humidity_ratio(37., changed.loc[0, "relative_humidity_pct"], 101325.)
        self.assertAlmostEqual(old_w, new_w, places=9)
        self.assertLess(changed.loc[0, "wet_bulb_temperature_C"], 37.)

    def test_unavailable_hot_controller_reading_uses_explicit_occupancy_fallback(self):
        context = dict(active=np.ones(2, dtype=bool), hour=np.arange(2),
                       n=np.ones((2, 1)), n_start=np.array([[0.], [2.]]),
                       set0=np.array([[50.], [50.]]), valid0=np.zeros((2, 1), dtype=bool))
        on, unknown = q4._policy_schedule(context, {"units": [1], "schedule": "hot30"},
                                           np.zeros((24, 1), dtype=bool))
        self.assertEqual(on.ravel().tolist(), [False, True])
        self.assertTrue(unknown.all())


if __name__ == "__main__":
    unittest.main()
