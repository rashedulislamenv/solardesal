"""Tests of the levelised cost of water."""

import unittest

from solardesal.lcow import (
    LCOWInputs,
    PARAMETER_NAMES,
    capital_recovery_factor,
    compute_lcow,
    sensitivity_table,
)

HAND_CASE = LCOWInputs(
    capex_usd=1000.0,
    discount_rate=0.10,
    lifetime_years=2.0,
    annual_om_usd=100.0,
    annual_energy_kwh=1000.0,
    energy_price_usd_per_kwh=0.10,
    annual_replacement_usd=50.0,
    daily_production_m3=1.0,
    availability=1.0,
)


class CapitalRecoveryFactorTests(unittest.TestCase):
    def test_two_years_ten_percent(self):
        # 0.1 * 1.21 / (1.21 - 1) = 0.121 / 0.21
        self.assertAlmostEqual(capital_recovery_factor(0.10, 2), 0.121 / 0.21, places=12)

    def test_twenty_years_five_percent(self):
        # tabulated value (A/P, 5 %, 20) = 0.08024
        self.assertAlmostEqual(capital_recovery_factor(0.05, 20), 0.08024, places=5)

    def test_zero_discount_rate(self):
        self.assertAlmostEqual(capital_recovery_factor(0.0, 25), 0.04)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            capital_recovery_factor(-0.01, 20)
        with self.assertRaises(ValueError):
            capital_recovery_factor(0.05, 0)


class LCOWTests(unittest.TestCase):
    def test_hand_computed_value(self):
        # capital 1000 * 0.576190 = 576.190; O&M 100; energy 1000 * 0.1 = 100; replacement 50
        # total 826.190 USD/year over 365 m3/year = 2.263536 USD/m3
        result = compute_lcow(HAND_CASE)
        self.assertAlmostEqual(result["annual_capital_cost_usd"], 576.190476, places=5)
        self.assertAlmostEqual(result["annual_energy_cost_usd"], 100.0)
        self.assertAlmostEqual(result["annual_total_cost_usd"], 826.190476, places=5)
        self.assertAlmostEqual(result["annual_water_production_m3"], 365.0)
        self.assertAlmostEqual(result["lcow_usd_per_m3"], 2.263536, places=6)

    def test_availability_scales_production(self):
        full = compute_lcow(HAND_CASE)["lcow_usd_per_m3"]
        half = compute_lcow(
            LCOWInputs(**{**HAND_CASE.__dict__, "availability": 0.5})
        )["lcow_usd_per_m3"]
        self.assertAlmostEqual(half, 2.0 * full)

    def test_input_validation(self):
        with self.assertRaisesRegex(ValueError, "capex_usd"):
            LCOWInputs(capex_usd=-1.0)
        with self.assertRaisesRegex(ValueError, "daily_production_m3"):
            LCOWInputs(daily_production_m3=0.0)
        with self.assertRaisesRegex(ValueError, "availability"):
            LCOWInputs(availability=1.2)


class SensitivityTests(unittest.TestCase):
    def test_capex_swing_hand_value(self):
        table = sensitivity_table(HAND_CASE, ["capex_usd"], variation=0.2)
        row = table.iloc[0]
        # LCOW is linear in CAPEX: +/-20 % of 576.190 USD/year over 365 m3/year
        self.assertAlmostEqual(row["low_value"], 800.0)
        self.assertAlmostEqual(row["high_value"], 1200.0)
        self.assertAlmostEqual(row["lcow_low_usd_per_m3"], (826.190476 - 115.238095) / 365, places=6)
        self.assertAlmostEqual(row["lcow_high_usd_per_m3"], (826.190476 + 115.238095) / 365, places=6)
        self.assertAlmostEqual(row["swing_usd_per_m3"], 2 * 115.238095 / 365, places=6)

    def test_all_parameters_sorted_by_swing(self):
        table = sensitivity_table(HAND_CASE, variation=0.1)
        self.assertEqual(sorted(table["parameter"]), sorted(PARAMETER_NAMES))
        swings = list(table["swing_usd_per_m3"])
        self.assertEqual(swings, sorted(swings, reverse=True))

    def test_availability_is_capped_at_one(self):
        table = sensitivity_table(HAND_CASE, ["availability"], variation=0.2)
        self.assertEqual(table.loc[0, "high_value"], 1.0)
        self.assertAlmostEqual(table.loc[0, "low_value"], 0.8)

    def test_unknown_parameter(self):
        with self.assertRaisesRegex(ValueError, "unknown sensitivity parameter"):
            sensitivity_table(HAND_CASE, ["capex"])

    def test_invalid_variation(self):
        with self.assertRaises(ValueError):
            sensitivity_table(HAND_CASE, ["capex_usd"], variation=1.0)


if __name__ == "__main__":
    unittest.main()
