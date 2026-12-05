"""Levelised cost of water (LCOW) with one-at-a-time sensitivity analysis.

::

    CRF  = i (1 + i)^n / ((1 + i)^n - 1)          (CRF = 1/n when i = 0)
    LCOW = (CAPEX * CRF + C_om + C_energy + C_replacement) / V_annual
    C_energy = annual_energy_kwh * energy_price
    V_annual = daily_production_m3 * 365 * availability

``i`` is the discount rate per year (fraction), ``n`` the lifetime in years,
costs are in a single currency (labelled USD) and LCOW is in USD/m3.
``C_replacement`` is an annualised allowance for membranes, batteries and other
consumables; it is added without discounting.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace

import pandas as pd

DAYS_PER_YEAR = 365.0


def _param(default: float, description: str) -> float:
    """Dataclass field carrying a help text that the CLI turns into a flag."""
    return field(default=default, metadata={"help": description})


@dataclass(frozen=True)
class LCOWInputs:
    """Inputs of the LCOW calculation.

    The defaults are illustrative placeholders so that the tool runs out of the
    box; they are not market data and should always be overridden.
    """

    capex_usd: float = _param(50000.0, "Total installed capital cost, USD")
    discount_rate: float = _param(0.08, "Discount rate per year, fraction")
    lifetime_years: float = _param(20.0, "Project lifetime, years")
    annual_om_usd: float = _param(2500.0, "Fixed operation and maintenance cost, USD/year")
    annual_energy_kwh: float = _param(0.0, "Purchased energy, kWh/year")
    energy_price_usd_per_kwh: float = _param(0.10, "Price of purchased energy, USD/kWh")
    annual_replacement_usd: float = _param(
        500.0, "Annualised membrane/consumable replacement cost, USD/year"
    )
    daily_production_m3: float = _param(10.0, "Rated water production, m3/day")
    availability: float = _param(0.90, "Fraction of the year the plant produces, between 0 and 1")

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{item.name} must be a finite number, got {value!r}")
        for name in ("capex_usd", "discount_rate", "annual_om_usd", "annual_energy_kwh",
                     "energy_price_usd_per_kwh", "annual_replacement_usd"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        for name in ("lifetime_years", "daily_production_m3"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if not 0.0 < self.availability <= 1.0:
            raise ValueError("availability must lie in the interval (0, 1]")


PARAMETER_NAMES = tuple(item.name for item in fields(LCOWInputs))


def capital_recovery_factor(discount_rate: float, lifetime_years: float) -> float:
    """Capital recovery factor ``i (1+i)^n / ((1+i)^n - 1)`` in 1/year; ``1/n`` if ``i = 0``."""
    if discount_rate < 0:
        raise ValueError("discount_rate must not be negative")
    if lifetime_years <= 0:
        raise ValueError("lifetime_years must be greater than zero")
    if discount_rate == 0:
        return 1.0 / lifetime_years
    growth = (1.0 + discount_rate) ** lifetime_years
    return discount_rate * growth / (growth - 1.0)


def compute_lcow(inputs: LCOWInputs | None = None) -> dict:
    """Return LCOW (USD/m3) with its annual cost breakdown (USD/year)."""
    inputs = inputs if inputs is not None else LCOWInputs()
    crf = capital_recovery_factor(inputs.discount_rate, inputs.lifetime_years)
    annual_capital = inputs.capex_usd * crf
    annual_energy = inputs.annual_energy_kwh * inputs.energy_price_usd_per_kwh
    annual_total = (
        annual_capital + inputs.annual_om_usd + annual_energy + inputs.annual_replacement_usd
    )
    annual_water = inputs.daily_production_m3 * DAYS_PER_YEAR * inputs.availability
    return {
        "inputs": asdict(inputs),
        "capital_recovery_factor": crf,
        "annual_capital_cost_usd": annual_capital,
        "annual_om_cost_usd": inputs.annual_om_usd,
        "annual_energy_cost_usd": annual_energy,
        "annual_replacement_cost_usd": inputs.annual_replacement_usd,
        "annual_total_cost_usd": annual_total,
        "annual_water_production_m3": annual_water,
        "lcow_usd_per_m3": annual_total / annual_water,
    }


def sensitivity_table(
    inputs: LCOWInputs,
    parameters: Sequence[str] | None = None,
    variation: float = 0.20,
) -> pd.DataFrame:
    """One-at-a-time sensitivity (tornado table) of LCOW.

    Each selected parameter is multiplied by ``1 - variation`` and
    ``1 + variation`` while all others stay at their base value. ``availability``
    is capped at 1.0; the values actually applied are listed in the table.

    Returns a table sorted by decreasing swing with columns ``parameter``,
    ``base_value``, ``low_value``, ``high_value``, ``lcow_low_usd_per_m3``,
    ``lcow_high_usd_per_m3`` and ``swing_usd_per_m3`` (absolute difference).
    """
    if not 0.0 < variation < 1.0:
        raise ValueError("variation must lie strictly between 0 and 1")
    names = list(parameters) if parameters is not None else list(PARAMETER_NAMES)
    if not names:
        raise ValueError("no sensitivity parameters selected")
    unknown = [name for name in names if name not in PARAMETER_NAMES]
    if unknown:
        raise ValueError(
            f"unknown sensitivity parameter(s): {', '.join(unknown)}; "
            f"choose from {', '.join(PARAMETER_NAMES)}"
        )
    rows = []
    for name in names:
        base = getattr(inputs, name)
        low = base * (1.0 - variation)
        high = base * (1.0 + variation)
        if name == "availability":
            high = min(high, 1.0)
        lcow_low = compute_lcow(replace(inputs, **{name: low}))["lcow_usd_per_m3"]
        lcow_high = compute_lcow(replace(inputs, **{name: high}))["lcow_usd_per_m3"]
        rows.append(
            {
                "parameter": name,
                "base_value": base,
                "low_value": low,
                "high_value": high,
                "lcow_low_usd_per_m3": lcow_low,
                "lcow_high_usd_per_m3": lcow_high,
                "swing_usd_per_m3": abs(lcow_high - lcow_low),
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values("swing_usd_per_m3", ascending=False, kind="stable").reset_index(
        drop=True
    )
