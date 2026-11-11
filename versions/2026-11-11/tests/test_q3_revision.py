"""Analytical conservation and prompt-bound checks; no archived-result fixtures."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import q3


class TransportTests(unittest.TestCase):
    def test_closed_zone_heat_and_water_accumulate_exactly(self):
        result = q3.simulate_zones(
            volume_m3=[100.], duration_s=[600., 600.],
            outdoor_temperature_c=[30., 30.], outdoor_humidity_ratio=.01,
            outdoor_flow_m3_s=0., occupants=10.,
            initial_temperature_c=[30.], initial_humidity_ratio=[.01])
        slope_t = 75. * 10 / (1.2 * 1006. * 100.)
        slope_w = .00002 * 10 / (1.2 * 100.)
        np.testing.assert_allclose(result['end_temperature_c'][:, 0], 30 + np.array([600, 1200]) * slope_t)
        np.testing.assert_allclose(result['mean_temperature_c'][:, 0], 30 + np.array([300, 900]) * slope_t)
        np.testing.assert_allclose(result['end_humidity_ratio'][:, 0], .01 + np.array([600, 1200]) * slope_w)
        self.assertLess(result['diagnostics']['maximum_heat_balance_residual_w'], 1e-6)

    def test_interzone_exchange_conserves_heat_and_moisture(self):
        result = q3.simulate_zones(
            volume_m3=[100., 200.], duration_s=[3600.],
            outdoor_temperature_c=[30.], outdoor_humidity_ratio=.01,
            outdoor_flow_m3_s=0., interzone_flow_m3_s=[[0., .5], [.5, 0.]],
            initial_temperature_c=[20., 35.], initial_humidity_ratio=[.005, .02])
        np.testing.assert_allclose(np.dot(result['final_temperature_c'], [100, 200]), 9000., atol=1e-7)
        np.testing.assert_allclose(np.dot(result['final_humidity_ratio'], [100, 200]), 4.5, atol=1e-9)
        self.assertLess(result['diagnostics']['maximum_interzone_heat_sum_w'], 1e-7)

    def test_splitting_interval_preserves_history_and_integrated_mean(self):
        kw = dict(volume_m3=[80.], outdoor_humidity_ratio=.01,
                  outdoor_flow_m3_s=.4, occupants=3., initial_temperature_c=[35.])
        one = q3.simulate_zones(duration_s=[3600.], outdoor_temperature_c=[30.], **kw)
        split = q3.simulate_zones(duration_s=[1200., 2400.], outdoor_temperature_c=[30., 30.], **kw)
        np.testing.assert_allclose(one['final_temperature_c'], split['final_temperature_c'], atol=1e-10)
        mean = np.average(split['mean_temperature_c'], axis=0, weights=[1200, 2400])
        np.testing.assert_allclose(one['mean_temperature_c'][0], mean, atol=1e-10)

    def test_asymmetric_exchange_is_rejected(self):
        with self.assertRaises(ValueError):
            q3.simulate_zones(volume_m3=[100., 200.], duration_s=[3600.],
                              outdoor_temperature_c=[30.], outdoor_humidity_ratio=.01,
                              outdoor_flow_m3_s=0., interzone_flow_m3_s=[[0, 1], [0, 0]])


class CoolingAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weather = q3.load_weather()
        cls.venue = deepcopy(q3.venues[0])
        cls.sample = cls.weather.loc[cls.weather.site_id.eq(cls.venue['weather_site'])].head(24).copy()
        cls.ctx = q3.build_context(cls.venue, cls.sample)

    def test_evaporation_obeys_wet_bulb_cap_and_enthalpy(self):
        for rh in (20., 55., 90., 100.):
            t, w = q3.evaporative_supply(35., rh, 101325., 5., .75)
            twb = q3.psychrolib.GetTWetBulbFromRelHum(35., rh/100, 101325.)
            self.assertGreaterEqual(t, 35. - 5. - 1e-9)
            self.assertGreaterEqual(t, twb - 1e-9)
            self.assertLessEqual(float(q3.rh_from_t_w(t, w, 101325.)), 100. + 1e-8)
            h0 = q3.psychrolib.GetMoistAirEnthalpy(35., q3.humidity_ratio(35., rh, 101325.))
            np.testing.assert_allclose(q3.psychrolib.GetMoistAirEnthalpy(t, w), h0, rtol=1e-9)

    def test_fan_limit_applies_to_experienced_set_and_conserves_service(self):
        ctx = self.ctx
        raw = ctx['set0'] - 10.
        valid = np.ones(raw.shape, bool)
        units = np.ceil(ctx['area']/q3.footprint_m2[0]).astype(int)
        with patch.object(q3, 'set_values', return_value=(raw.copy(), valid, valid)):
            frame = q3.evaluate(ctx, [0]*len(units), units, np.ones_like(raw, bool))
        selected = frame.loc[frame.active & frame.set_domain_valid]
        np.testing.assert_allclose(selected.baseline_set_c-selected.jet_set_c, 3.)
        np.testing.assert_allclose(selected.baseline_set_c-selected.model_raw_jet_set_c, 10.)
        np.testing.assert_allclose(selected.baseline_need_person_c_h,
                                   selected.service_person_c_h + selected.actual_residual_person_c_h)
        np.testing.assert_allclose(frame.air_system_c, frame.air_baseline_c)
        np.testing.assert_allclose(frame.loc[frame.active, 'energy_kwh'].sum(), sum(units)*.25*7)
        self.assertTrue(frame.loc[~frame.active, 'energy_kwh'].eq(0).all())

    def test_off_resources_and_shared_support_alignment(self):
        cases = q3.original_cases(self.ctx)
        off = cases['Off']
        self.assertEqual(off.energy_kwh.sum(), 0.)
        self.assertEqual(off.water_l.sum(), 0.)
        self.assertTrue(off.loc[off.set_domain_valid, 'service_person_c_h'].eq(0).all())
        with self.assertRaisesRegex(ValueError, 'ordered'):
            q3.common_support([off, off.iloc[::-1]])
        with self.assertRaises(ValueError):
            q3.common_support([])

    def test_bad_weather_and_controls_are_rejected(self):
        weather = self.sample.copy()
        weather['relative_humidity_pct'] = 101.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'bad.csv'
            weather.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                q3.load_weather(path)
        with self.assertRaises(ValueError):
            q3.evaluate(self.ctx, [0, 0, 0], [1, np.nan, 1], np.ones_like(self.ctx['n'], bool))
        with self.assertRaises(ValueError):
            q3.evaporative_supply(30., 50., 101325., 5., 1.2)
        venue = dict(self.venue, dwell_minutes=0)
        with self.assertRaises(ValueError):
            q3.build_context(venue, self.sample)


if __name__ == '__main__':
    unittest.main()
