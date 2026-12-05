"""Tests of the solar-still model."""

import math
import unittest

import numpy as np
import pandas as pd

from solardesal.still import (
    StillParameters,
    dunkle_convection_w_m2k,
    dunkle_evaporation_w_m2k,
    external_convection_w_m2k,
    saturation_pressure_pa,
    simulate_still,
    validate_weather,
)


def one_day_weather(peak_irradiance: float = 900.0, ambient: float = 30.0) -> pd.DataFrame:
    """A 24 h day with half-sine irradiance between 06:00 and 18:00."""
    hours = np.arange(25.0)
    sun = np.clip(np.sin(np.pi * (hours - 6.0) / 12.0), 0.0, None)
    return pd.DataFrame(
        {
            "time_h": hours,
            "irradiance_w_m2": peak_irradiance * sun,
            "ambient_temp_c": ambient,
            "wind_speed_m_s": 2.0,
        }
    )


class CorrelationTests(unittest.TestCase):
    def test_saturation_pressure(self):
        # exp(25.317 - 5144 / 333.15) evaluated by hand: exponent 9.8765
        self.assertAlmostEqual(saturation_pressure_pa(60.0), 19467.6, delta=0.5)
        # the correlation should be close to 1 atm at 100 deg C
        self.assertAlmostEqual(saturation_pressure_pa(100.0), 101325.0, delta=1000.0)

    def test_dunkle_hand_value(self):
        # Tw = 60, Tg = 50: Pw = 19467.6 Pa, Pg = 12072.6 Pa
        # bracket = 10 + 7395.0 * 333.15 / (268900 - 19467.6) = 19.877
        # h_c = 0.884 * 19.877^(1/3) = 2.3946; h_e = 0.016273 * 2.3946 * 739.5 = 28.816
        self.assertAlmostEqual(dunkle_convection_w_m2k(60.0, 50.0), 2.3946, places=3)
        self.assertAlmostEqual(dunkle_evaporation_w_m2k(60.0, 50.0), 28.816, places=2)

    def test_no_internal_convection_when_water_is_colder(self):
        self.assertEqual(dunkle_convection_w_m2k(30.0, 35.0), 0.0)
        self.assertEqual(dunkle_evaporation_w_m2k(30.0, 30.0), 0.0)

    def test_external_convection(self):
        self.assertAlmostEqual(external_convection_w_m2k(2.0), 8.8)
        with self.assertRaises(ValueError):
            external_convection_w_m2k(-1.0)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weather = one_day_weather()
        cls.result = simulate_still(cls.weather)

    def test_dark_isothermal_start_gives_no_yield(self):
        weather = one_day_weather(peak_irradiance=0.0)
        # With Tsky = Ta the still starts in exact equilibrium with its surroundings.
        result = simulate_still(weather, StillParameters(sky_temp_depression_c=0.0))
        self.assertEqual(result.summary["total_yield_l_m2"], 0.0)
        self.assertIsNone(result.summary["thermal_efficiency"])
        np.testing.assert_allclose(result.hourly["water_temp_c"], 30.0, atol=1e-12)
        np.testing.assert_allclose(result.hourly["glass_temp_c"], 30.0, atol=1e-12)

    def test_dark_still_with_cold_sky_yields_almost_nothing(self):
        result = simulate_still(one_day_weather(peak_irradiance=0.0))
        self.assertGreaterEqual(result.summary["total_yield_l_m2"], 0.0)
        self.assertLess(result.summary["total_yield_l_m2"], 0.2)

    def test_energy_balance_closes(self):
        s = self.result.summary
        self.assertLess(s["energy_balance_relative_residual"], 1e-9)
        ledger = (
            s["absorbed_energy_kwh_m2"] - s["top_loss_kwh_m2"] - s["bottom_loss_kwh_m2"]
            - s["stored_energy_change_kwh_m2"]
        )
        self.assertAlmostEqual(ledger, 0.0, places=9)

    def test_absorbed_energy_matches_optical_fractions(self):
        p = StillParameters()
        tau = 1.0 - p.glass_absorptance - p.glass_reflectance
        fraction = (
            p.glass_absorptance + tau * p.water_absorptance
            + tau * (1.0 - p.water_absorptance) * p.basin_absorptance
        )
        s = self.result.summary
        self.assertAlmostEqual(
            s["absorbed_energy_kwh_m2"], fraction * s["incident_energy_kwh_m2"], places=6
        )

    def test_incident_energy_matches_trapezoid(self):
        expected = np.trapezoid(self.weather["irradiance_w_m2"], self.weather["time_h"]) / 1000.0
        self.assertAlmostEqual(self.result.summary["incident_energy_kwh_m2"], expected, places=6)

    def test_plausible_ranges(self):
        s = self.result.summary
        self.assertGreater(s["total_yield_l_m2"], 0.0)
        self.assertGreater(s["thermal_efficiency"], 0.0)
        self.assertLess(s["thermal_efficiency"], 1.0)
        self.assertLess(s["peak_water_temp_c"], 100.0)
        self.assertTrue((self.result.hourly["yield_l_m2"] >= 0.0).all())

    def test_more_irradiance_gives_more_yield(self):
        brighter = simulate_still(one_day_weather(peak_irradiance=1100.0))
        dimmer = simulate_still(one_day_weather(peak_irradiance=600.0))
        base = self.result.summary["total_yield_l_m2"]
        self.assertGreater(brighter.summary["total_yield_l_m2"], base)
        self.assertLess(dimmer.summary["total_yield_l_m2"], base)

    def test_shallower_water_gets_hotter(self):
        shallow = simulate_still(self.weather, StillParameters(water_depth_m=0.01))
        deep = simulate_still(self.weather, StillParameters(water_depth_m=0.10))
        self.assertGreater(
            shallow.summary["peak_water_temp_c"], deep.summary["peak_water_temp_c"]
        )

    def test_tables_are_consistent(self):
        hourly, daily, s = self.result.hourly, self.result.daily, self.result.summary
        self.assertEqual(len(hourly), len(self.weather))
        self.assertEqual(len(daily), 1)
        self.assertAlmostEqual(daily["hours_covered"].iloc[0], 24.0)
        self.assertAlmostEqual(daily["yield_l_m2"].sum(), s["total_yield_l_m2"], places=9)
        self.assertAlmostEqual(hourly["yield_l_m2"].sum(), s["total_yield_l_m2"], places=9)
        self.assertAlmostEqual(s["mean_daily_yield_l_m2_day"], s["total_yield_l_m2"], places=9)
        self.assertAlmostEqual(
            daily["thermal_efficiency"].iloc[0], s["thermal_efficiency"], places=9
        )

    def test_initial_temperature_is_used(self):
        result = simulate_still(self.weather, StillParameters(initial_temp_c=45.0))
        self.assertEqual(result.hourly["water_temp_c"].iloc[0], 45.0)


class ValidationTests(unittest.TestCase):
    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "wind_speed_m_s"):
            validate_weather(one_day_weather().drop(columns="wind_speed_m_s"))

    def test_time_must_increase(self):
        weather = one_day_weather()
        weather.loc[3, "time_h"] = 1.0
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_weather(weather)

    def test_negative_irradiance(self):
        weather = one_day_weather()
        weather.loc[10, "irradiance_w_m2"] = -5.0
        with self.assertRaisesRegex(ValueError, "irradiance"):
            validate_weather(weather)

    def test_missing_values(self):
        weather = one_day_weather()
        weather.loc[4, "ambient_temp_c"] = math.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_weather(weather)

    def test_bad_parameters(self):
        with self.assertRaisesRegex(ValueError, "water_depth_m"):
            StillParameters(water_depth_m=0.0)
        with self.assertRaisesRegex(ValueError, "glass_absorptance"):
            StillParameters(glass_absorptance=0.6, glass_reflectance=0.6)
        with self.assertRaisesRegex(ValueError, "finite number"):
            StillParameters(water_depth_m="deep")


if __name__ == "__main__":
    unittest.main()
