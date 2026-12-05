"""solardesal: screening toolkit for solar-powered desalination.

Tools
-----
* :mod:`solardesal.still`   - transient model of a passive basin solar still
* :mod:`solardesal.pvro`    - sizing of a photovoltaic-powered reverse-osmosis unit
* :mod:`solardesal.lcow`    - levelised cost of water and sensitivity analysis
* :mod:`solardesal.compare` - weighted-sum and TOPSIS screening of options
"""

from .compare import (
    DecisionProblem,
    parse_problem,
    rank_options,
    topsis_scores,
    weighted_sum_scores,
)
from .lcow import LCOWInputs, capital_recovery_factor, compute_lcow, sensitivity_table
from .pvro import PVROInputs, minimum_sec_kwh_m3, osmotic_pressure_pa, size_pvro
from .still import (
    StillParameters,
    StillResult,
    read_weather_csv,
    simulate_still,
    validate_weather,
)

__version__ = "0.1.0"

__all__ = [
    "DecisionProblem",
    "LCOWInputs",
    "PVROInputs",
    "StillParameters",
    "StillResult",
    "capital_recovery_factor",
    "compute_lcow",
    "minimum_sec_kwh_m3",
    "osmotic_pressure_pa",
    "parse_problem",
    "rank_options",
    "read_weather_csv",
    "sensitivity_table",
    "simulate_still",
    "size_pvro",
    "topsis_scores",
    "validate_weather",
    "weighted_sum_scores",
    "__version__",
]
