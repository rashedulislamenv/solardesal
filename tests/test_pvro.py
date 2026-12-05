"""Tests of the PV-RO sizing."""

import math
import unittest

from solardesal.pvro import PVROInputs, minimum_sec_kwh_m3, osmotic_pressure_pa, size_pvro


class OsmoticPressureTests(unittest.TestCase):
    def test_hand_value(self):
        # 2 * (35000 / 58.44 mol/m3) * 8.314462618 J/(mol K) * 298.15 K = 2.96932e6 Pa
        self.assertAlmostEqual(osmotic_pressure_pa(35.0, 25.0, 2.0, 1.0), 2.96932e6, delta=20.0)

    def test_proportional_to_salinity_and_coefficient(self):
        base = osmotic_pressure_pa(10.0, 25.0, 2.0, 1.0)
        self.assertAlmostEqual(osmotic_pressure_pa(20.0, 25.0, 2.0, 1.0), 2.0 * base)
        self.assertAlmostEqual(osmotic_pressure_pa(10.0, 25.0, 2.0, 0.9), 0.9 * base)

    def test_negative_salinity_rejected(self):
        with self.assertRaises(ValueError):
            osmotic_pressure_pa(-1.0)


class MinimumEnergyTests(unittest.TestCase):
    def test_half_recovery(self):
        # (pi / 0.5) * ln 2 with pi = 3.6e6 Pa = 1 kWh/m3  ->  2 ln 2 kWh/m3
        self.assertAlmostEqual(minimum_sec_kwh_m3(3.6e6, 0.5), 2.0 * math.log(2.0), places=12)

    def test_tends_to_osmotic_pressure_at_low_recovery(self):
        self.assertAlmostEqual(minimum_sec_kwh_m3(3.6e6, 1e-6), 1.0, places=5)

    def test_increases_with_recovery(self):
        values = [minimum_sec_kwh_m3(2.7e6, r) for r in (0.1, 0.3, 0.5, 0.7, 0.9)]
        self.assertEqual(values, sorted(values))

    def test_below_single_stage_energy(self):
        # ln(1/(1-r))/r < 1/(1-r) for 0 < r < 1
        sizing = size_pvro(PVROInputs(recovery=0.45))
        energy = sizing["energy"]
        self.assertLess(
            energy["sec_thermodynamic_min_kwh_m3"], energy["sec_single_stage_ideal_kwh_m3"]
        )

    def test_invalid_recovery(self):
        for recovery in (0.0, 1.0, 1.2):
            with self.assertRaises(ValueError):
                minimum_sec_kwh_m3(2.7e6, recovery)


class SizingTests(unittest.TestCase):
    def test_hand_computed_sizing(self):
        inputs = PVROInputs(
            daily_demand_m3=10.0,
            feed_salinity_g_per_l=35.0,
            recovery=0.5,
            feed_temp_c=25.0,
            vant_hoff_factor=2.0,
            osmotic_coefficient=1.0,
            efficiency_factor=0.5,
            pretreatment_sec_kwh_m3=0.2,
            operating_hours_per_day=10.0,
            peak_sun_hours=5.0,
            performance_ratio=0.8,
            module_efficiency=0.2,
            autonomy_hours=3.0,
            depth_of_discharge=0.5,
            battery_efficiency=1.0,
            design_flux_lmh=20.0,
            element_area_m2=7.9,
        )
        sizing = size_pvro(inputs)
        # pi = 2.96932e6 Pa = 29.6932 bar; SEC_min = 2 ln2 * pi / 3.6e6 = 1.14343 kWh/m3
        sec_min = 2.0 * math.log(2.0) * 2.96932e6 / 3.6e6
        sec_total = sec_min / 0.5 + 0.2  # 2.48686 kWh/m3
        daily = 10.0 * sec_total  # 24.8686 kWh/day
        self.assertAlmostEqual(sizing["osmotic"]["feed_osmotic_pressure_bar"], 29.6932, places=3)
        self.assertAlmostEqual(sizing["osmotic"]["brine_osmotic_pressure_bar"], 59.3864, places=3)
        self.assertAlmostEqual(sizing["osmotic"]["brine_salinity_g_per_l"], 70.0)
        self.assertAlmostEqual(sizing["energy"]["sec_thermodynamic_min_kwh_m3"], sec_min, places=5)
        self.assertAlmostEqual(sizing["energy"]["sec_total_kwh_m3"], 2.48686, places=4)
        self.assertAlmostEqual(sizing["energy"]["daily_energy_kwh"], daily, places=4)
        self.assertAlmostEqual(sizing["energy"]["rated_load_kw"], daily / 10.0, places=5)
        self.assertAlmostEqual(sizing["pv"]["array_kwp"], daily / 4.0, places=4)
        self.assertAlmostEqual(sizing["pv"]["array_area_m2"], daily / 4.0 / 0.2, places=3)
        # battery: load * 3 h / (0.5 * 1.0)
        self.assertAlmostEqual(
            sizing["battery"]["nominal_capacity_kwh"], daily / 10.0 * 6.0, places=4
        )
        # membrane: 10 m3 in 10 h = 1000 L/h; 1000 / 20 = 50 m2; ceil(50 / 7.9) = 7
        self.assertAlmostEqual(sizing["membrane"]["permeate_flow_l_h"], 1000.0)
        self.assertAlmostEqual(sizing["membrane"]["area_m2"], 50.0)
        self.assertEqual(sizing["membrane"]["elements"], 7)
        self.assertAlmostEqual(sizing["flows"]["feed_m3_day"], 20.0)
        self.assertAlmostEqual(sizing["flows"]["brine_m3_day"], 10.0)

    def test_no_battery_without_autonomy(self):
        sizing = size_pvro(PVROInputs(autonomy_hours=0.0))
        self.assertEqual(sizing["battery"]["nominal_capacity_kwh"], 0.0)

    def test_brackish_needs_less_energy_than_seawater(self):
        sea = size_pvro(PVROInputs(feed_salinity_g_per_l=35.0))
        brackish = size_pvro(PVROInputs(feed_salinity_g_per_l=5.0))
        self.assertLess(
            brackish["energy"]["sec_total_kwh_m3"], sea["energy"]["sec_total_kwh_m3"]
        )

    def test_input_validation(self):
        with self.assertRaisesRegex(ValueError, "recovery"):
            PVROInputs(recovery=1.0)
        with self.assertRaisesRegex(ValueError, "daily_demand_m3"):
            PVROInputs(daily_demand_m3=0.0)
        with self.assertRaisesRegex(ValueError, "performance_ratio"):
            PVROInputs(performance_ratio=1.5)
        with self.assertRaisesRegex(ValueError, "operating_hours_per_day"):
            PVROInputs(operating_hours_per_day=30.0)


if __name__ == "__main__":
    unittest.main()
