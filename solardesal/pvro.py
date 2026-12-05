"""Screening-level sizing of a photovoltaic-powered reverse-osmosis (PV-RO) unit.

Osmotic pressure (van 't Hoff, feed salinity treated as NaCl)::

    pi_feed = i * phi * c * R * T          [Pa]
    c = 1000 * S / M_NaCl                  [mol/m3], S in g/L, M_NaCl = 58.44 g/mol

Thermodynamic minimum specific energy at recovery ``r``. Assuming complete salt
rejection and osmotic pressure proportional to concentration, the retentate at
cumulative recovery ``y`` has osmotic pressure ``pi_feed / (1 - y)``. Removing
permeate reversibly needs, per unit volume of feed,

    W_feed = integral_0^r  pi_feed / (1 - y) dy = pi_feed * ln(1 / (1 - r))

and therefore, per unit volume of permeate,

    SEC_min = (pi_feed / r) * ln(1 / (1 - r))      [J/m3 = Pa]

which tends to ``pi_feed`` as ``r -> 0``. Dividing by 3.6e6 gives kWh/m3.

Design specific energy and sizing::

    SEC        = SEC_min / eta + SEC_pretreatment           [kWh/m3]
    E_day      = demand * SEC                               [kWh/day]
    P_load     = E_day / operating_hours                    [kW]
    PV         = E_day / (PSH * PR)                         [kWp]
    A_pv       = PV / (module_efficiency * 1 kW/m2)         [m2]
    battery    = P_load * autonomy_hours / (DoD * eta_b)    [kWh nominal]
    Q_permeate = 1000 * demand / operating_hours            [L/h]
    A_membrane = Q_permeate / design_flux                   [m2]

For reference the module also reports ``pi_feed / (1 - r)``, the brine osmotic
pressure, which is the lowest feed pressure of a single-stage unit and equals
its specific energy with an ideal pump and ideal energy recovery.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

GAS_CONSTANT = 8.314462618  # J/(mol K)
NACL_MOLAR_MASS = 58.44  # g/mol
KELVIN_OFFSET = 273.15
JOULES_PER_KWH = 3.6e6
PASCAL_PER_BAR = 1.0e5


def _param(default: float, description: str) -> float:
    """Dataclass field carrying a help text that the CLI turns into a flag."""
    return field(default=default, metadata={"help": description})


@dataclass(frozen=True)
class PVROInputs:
    """Inputs of the PV-RO sizing.

    All defaults are illustrative, user-overridable assumptions; they are not
    manufacturer or market data.
    """

    daily_demand_m3: float = _param(10.0, "Product water demand, m3/day")
    feed_salinity_g_per_l: float = _param(35.0, "Feed salinity as NaCl-equivalent TDS, g/L")
    recovery: float = _param(0.40, "Permeate recovery (permeate/feed), between 0 and 1")
    feed_temp_c: float = _param(25.0, "Feed temperature, deg C")
    vant_hoff_factor: float = _param(2.0, "van 't Hoff factor i (2 for NaCl)")
    osmotic_coefficient: float = _param(0.92, "Osmotic coefficient phi (non-ideality correction)")
    efficiency_factor: float = _param(
        0.35, "Ratio SEC_min / actual RO SEC (lumps pump, recovery-device and membrane losses)"
    )
    pretreatment_sec_kwh_m3: float = _param(
        0.30, "Energy allowance for intake and pre-treatment, kWh per m3 of product"
    )
    operating_hours_per_day: float = _param(8.0, "Hours per day the RO unit runs at rated flow")
    peak_sun_hours: float = _param(5.0, "Daily irradiation on the array, kWh/m2/day (peak sun hours)")
    performance_ratio: float = _param(0.75, "PV system performance ratio, between 0 and 1")
    module_efficiency: float = _param(0.20, "PV module efficiency at 1 kW/m2, between 0 and 1")
    autonomy_hours: float = _param(2.0, "Hours of rated operation supplied by the battery alone")
    depth_of_discharge: float = _param(0.80, "Usable battery depth of discharge, between 0 and 1")
    battery_efficiency: float = _param(0.90, "Battery discharge efficiency, between 0 and 1")
    design_flux_lmh: float = _param(15.0, "Average design membrane flux, L/(m2 h)")
    element_area_m2: float = _param(7.9, "Active area of one membrane element, m2")

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{item.name} must be a finite number, got {value!r}")
        for name in ("daily_demand_m3", "feed_salinity_g_per_l", "vant_hoff_factor",
                     "osmotic_coefficient", "peak_sun_hours", "design_flux_lmh",
                     "element_area_m2"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if not 0.0 < self.recovery < 1.0:
            raise ValueError("recovery must lie strictly between 0 and 1")
        for name in ("efficiency_factor", "performance_ratio", "module_efficiency",
                     "depth_of_discharge", "battery_efficiency"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in the interval (0, 1]")
        if not 0.0 < self.operating_hours_per_day <= 24.0:
            raise ValueError("operating_hours_per_day must lie in the interval (0, 24]")
        if self.feed_temp_c <= -KELVIN_OFFSET:
            raise ValueError("feed_temp_c must be above absolute zero")
        for name in ("pretreatment_sec_kwh_m3", "autonomy_hours"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")


def osmotic_pressure_pa(
    salinity_g_per_l: float,
    temp_c: float = 25.0,
    vant_hoff_factor: float = 2.0,
    osmotic_coefficient: float = 1.0,
) -> float:
    """van 't Hoff osmotic pressure ``pi = i * phi * (1000 S / 58.44) * R * T`` in Pa."""
    if salinity_g_per_l < 0:
        raise ValueError("salinity must not be negative")
    concentration = 1000.0 * salinity_g_per_l / NACL_MOLAR_MASS  # mol/m3
    return (
        vant_hoff_factor * osmotic_coefficient * concentration * GAS_CONSTANT
        * (temp_c + KELVIN_OFFSET)
    )


def minimum_sec_kwh_m3(feed_osmotic_pressure_pa: float, recovery: float) -> float:
    """Thermodynamic minimum specific energy ``(pi_feed / r) ln(1 / (1 - r))`` in kWh/m3."""
    if not 0.0 < recovery < 1.0:
        raise ValueError("recovery must lie strictly between 0 and 1")
    if feed_osmotic_pressure_pa < 0:
        raise ValueError("osmotic pressure must not be negative")
    return feed_osmotic_pressure_pa / recovery * math.log(1.0 / (1.0 - recovery)) / JOULES_PER_KWH


def size_pvro(inputs: PVROInputs | None = None) -> dict:
    """Size a PV-RO unit; returns a JSON-serialisable dictionary (see module docstring)."""
    inputs = inputs if inputs is not None else PVROInputs()
    pi_feed = osmotic_pressure_pa(
        inputs.feed_salinity_g_per_l, inputs.feed_temp_c,
        inputs.vant_hoff_factor, inputs.osmotic_coefficient,
    )
    pi_brine = pi_feed / (1.0 - inputs.recovery)
    sec_min = minimum_sec_kwh_m3(pi_feed, inputs.recovery)
    sec_ro = sec_min / inputs.efficiency_factor
    sec_total = sec_ro + inputs.pretreatment_sec_kwh_m3

    daily_energy = inputs.daily_demand_m3 * sec_total
    load_kw = daily_energy / inputs.operating_hours_per_day
    pv_kwp = daily_energy / (inputs.peak_sun_hours * inputs.performance_ratio)
    battery_kwh = load_kw * inputs.autonomy_hours / (
        inputs.depth_of_discharge * inputs.battery_efficiency
    )
    permeate_l_h = 1000.0 * inputs.daily_demand_m3 / inputs.operating_hours_per_day
    membrane_area = permeate_l_h / inputs.design_flux_lmh
    feed_m3_day = inputs.daily_demand_m3 / inputs.recovery

    return {
        "inputs": asdict(inputs),
        "osmotic": {
            "feed_osmotic_pressure_bar": pi_feed / PASCAL_PER_BAR,
            "brine_osmotic_pressure_bar": pi_brine / PASCAL_PER_BAR,
            "brine_salinity_g_per_l": inputs.feed_salinity_g_per_l / (1.0 - inputs.recovery),
        },
        "energy": {
            "sec_thermodynamic_min_kwh_m3": sec_min,
            "sec_single_stage_ideal_kwh_m3": pi_brine / JOULES_PER_KWH,
            "sec_ro_kwh_m3": sec_ro,
            "sec_total_kwh_m3": sec_total,
            "daily_energy_kwh": daily_energy,
            "rated_load_kw": load_kw,
        },
        "pv": {
            "array_kwp": pv_kwp,
            "array_area_m2": pv_kwp / inputs.module_efficiency,
        },
        "battery": {"nominal_capacity_kwh": battery_kwh},
        "membrane": {
            "permeate_flow_l_h": permeate_l_h,
            "area_m2": membrane_area,
            "elements": math.ceil(membrane_area / inputs.element_area_m2),
        },
        "flows": {
            "feed_m3_day": feed_m3_day,
            "brine_m3_day": feed_m3_day - inputs.daily_demand_m3,
        },
    }
