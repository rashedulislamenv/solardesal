"""Transient lumped-parameter model of a single-slope passive basin solar still.

The still is represented by three temperature nodes per square metre of basin
area: the glass cover (``Tg``), the basin water (``Tw``) and the basin liner
(``Tb``). Temperatures are in degrees Celsius, heat fluxes in W/m2 of basin
area, heat capacities in J/(m2 K).

Energy balances
---------------
::

    Cg dTg/dt = a_g I + q_c + q_e + q_r - q_ga - q_gsky
    Cw dTw/dt = a_w I + h_bw (Tb - Tw) - q_c - q_e - q_r
    Cb dTb/dt = a_b I - h_bw (Tb - Tw) - U_b (Tb - Ta)

with the absorbed solar fractions

* ``a_g = alpha_g`` (glass),
* ``a_w = tau_g * alpha_w`` (water), ``tau_g = 1 - alpha_g - rho_g``,
* ``a_b = tau_g * (1 - alpha_w) * alpha_b`` (basin liner).

Internal heat transfer between water and glass (Dunkle, 1961), temperatures
in deg C and partial pressures in Pa::

    h_c = 0.884 [ (Tw - Tg) + (Pw - Pg)(Tw + 273.15) / (268.9e3 - Pw) ]^(1/3)
    h_e = 16.273e-3 * h_c * (Pw - Pg) / (Tw - Tg)
    q_c = h_c (Tw - Tg)
    q_e = h_e (Tw - Tg) = 16.273e-3 * h_c * (Pw - Pg)
    q_r = eps_eff * sigma * [ (Tw + 273.15)^4 - (Tg + 273.15)^4 ]
    eps_eff = 1 / (1/eps_w + 1/eps_g - 1)

Saturation vapour pressure (Fernandez and Chargoy, 1990)::

    P(T) = exp(25.317 - 5144 / (T + 273.15))     [Pa]

External losses from the glass cover::

    q_ga   = h_ca (Tg - Ta),   h_ca = 2.8 + 3.0 v   (Watmuff et al., 1977)
    q_gsky = eps_g * sigma * [ (Tg + 273.15)^4 - (Tsky + 273.15)^4 ]
    Tsky   = Ta - 6                                  (Sharma and Mullick, 1991)

Distillate production and efficiency::

    m_dot = q_e / h_fg(Tw)                           [kg/(m2 s)]
    h_fg(T) = 2.501e6 - 2361 T                       [J/kg], linear fit
    eta = integral(q_e dt) / integral(I dt)

When ``Tw <= Tg`` the enclosed air is stably stratified; natural convection
and evaporation from water to glass are set to zero (radiation still acts in
both directions).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m2 K4)
WATER_DENSITY = 1000.0  # kg/m3
WATER_SPECIFIC_HEAT = 4186.0  # J/(kg K)
KELVIN_OFFSET = 273.15
JOULES_PER_KWH = 3.6e6

WEATHER_COLUMNS = ("time_h", "irradiance_w_m2", "ambient_temp_c", "wind_speed_m_s")

# Absolute tolerances for the state vector
# [Tg, Tw, Tb, E_absorbed, E_top, E_bottom, E_evap, distillate, E_incident].
_ATOL = np.array([1e-8, 1e-8, 1e-8, 1e-3, 1e-3, 1e-3, 1e-3, 1e-10, 1e-3])


def _param(default: float | None, description: str) -> float:
    """Dataclass field carrying a help text that the CLI turns into a flag."""
    return field(default=default, metadata={"help": description})


@dataclass(frozen=True)
class StillParameters:
    """Physical parameters of the still (all per m2 of basin area).

    The defaults are illustrative values for a small glass-covered basin still
    and should be replaced by measured or design values where available.
    """

    water_depth_m: float = _param(0.02, "Basin water depth, m")
    glass_absorptance: float = _param(0.05, "Solar absorptance of the glass cover, 0-1")
    glass_reflectance: float = _param(0.10, "Solar reflectance of the glass cover, 0-1")
    water_absorptance: float = _param(
        0.30, "Fraction of transmitted irradiance absorbed in the water layer, 0-1"
    )
    basin_absorptance: float = _param(
        0.85, "Fraction of irradiance reaching the liner that it absorbs, 0-1"
    )
    water_emissivity: float = _param(0.96, "Long-wave emissivity of the water surface")
    glass_emissivity: float = _param(0.88, "Long-wave emissivity of the glass cover")
    glass_heat_capacity_j_m2k: float = _param(
        8400.0, "Areal heat capacity of the glass cover, J/(m2 K) (4 mm glass is about 8400)"
    )
    basin_heat_capacity_j_m2k: float = _param(
        10000.0, "Areal heat capacity of the basin liner, J/(m2 K)"
    )
    basin_water_htc_w_m2k: float = _param(
        135.0, "Convective coefficient between basin liner and water, W/(m2 K)"
    )
    bottom_loss_coeff_w_m2k: float = _param(
        1.5, "Overall bottom and side loss coefficient from basin liner to ambient, W/(m2 K)"
    )
    sky_temp_depression_c: float = _param(
        6.0, "Sky temperature depression, Tsky = Ta - value, K"
    )
    initial_temp_c: float | None = _param(
        None, "Initial temperature of all nodes, deg C (default: first ambient temperature)"
    )

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "initial_temp_c" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{item.name} must be a finite number, got {value!r}")
        for name in ("water_depth_m", "glass_heat_capacity_j_m2k",
                     "basin_heat_capacity_j_m2k", "basin_water_htc_w_m2k"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero")
        for name in ("glass_absorptance", "glass_reflectance",
                     "water_absorptance", "basin_absorptance"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie between 0 and 1")
        if self.glass_absorptance + self.glass_reflectance > 1.0:
            raise ValueError("glass_absorptance + glass_reflectance must not exceed 1")
        for name in ("water_emissivity", "glass_emissivity"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in the interval (0, 1]")
        for name in ("bottom_loss_coeff_w_m2k", "sky_temp_depression_c"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

    @property
    def water_heat_capacity_j_m2k(self) -> float:
        """Areal heat capacity of the water layer, ``rho * cp * depth`` in J/(m2 K)."""
        return WATER_DENSITY * WATER_SPECIFIC_HEAT * self.water_depth_m

    @property
    def glass_transmittance(self) -> float:
        """Solar transmittance of the cover, ``1 - alpha_g - rho_g``."""
        return 1.0 - self.glass_absorptance - self.glass_reflectance

    @property
    def effective_emissivity(self) -> float:
        """Water-glass effective emissivity, ``1 / (1/eps_w + 1/eps_g - 1)``."""
        return 1.0 / (1.0 / self.water_emissivity + 1.0 / self.glass_emissivity - 1.0)


@dataclass(frozen=True)
class StillResult:
    """Output of :func:`simulate_still`.

    Attributes
    ----------
    hourly:
        One row per weather sample: forcing, node temperatures (deg C), yield of
        the interval ending at that row (L/m2) and cumulative yield (L/m2).
    daily:
        One row per 24 h block counted from the first sample: hours covered,
        incident energy (kWh/m2), yield (L/m2) and thermal efficiency.
    summary:
        Totals, energy ledger (kWh/m2), balance residual and the parameters used.
    """

    hourly: pd.DataFrame
    daily: pd.DataFrame
    summary: dict


class HeatFluxes(NamedTuple):
    """Instantaneous heat fluxes in W/m2 of basin area."""

    solar_glass: float
    solar_water: float
    solar_basin: float
    convection_water_glass: float
    evaporation_water_glass: float
    radiation_water_glass: float
    basin_to_water: float
    bottom_loss: float
    convection_glass_ambient: float
    radiation_glass_sky: float


def saturation_pressure_pa(temp_c: float) -> float:
    """Saturation vapour pressure ``P = exp(25.317 - 5144 / (T + 273.15))`` in Pa."""
    return math.exp(25.317 - 5144.0 / (temp_c + KELVIN_OFFSET))


def latent_heat_j_per_kg(temp_c: float) -> float:
    """Latent heat of vaporisation ``h_fg = 2.501e6 - 2361 T`` in J/kg (T in deg C)."""
    return 2.501e6 - 2361.0 * temp_c


def external_convection_w_m2k(wind_speed_m_s: float) -> float:
    """Wind convection coefficient ``h = 2.8 + 3.0 v`` in W/(m2 K) (Watmuff et al., 1977).

    This correlation is convective only, so long-wave exchange with the sky is
    added separately in the glass balance.
    """
    if wind_speed_m_s < 0:
        raise ValueError("wind speed must not be negative")
    return 2.8 + 3.0 * wind_speed_m_s


def dunkle_convection_w_m2k(water_temp_c: float, glass_temp_c: float) -> float:
    """Dunkle natural-convection coefficient between water and glass, W/(m2 K).

    ``h_c = 0.884 [ (Tw - Tg) + (Pw - Pg)(Tw + 273.15) / (268.9e3 - Pw) ]^(1/3)``.
    Returns 0 when ``Tw <= Tg`` (stable stratification).
    """
    if water_temp_c <= glass_temp_c:
        return 0.0
    p_w = saturation_pressure_pa(water_temp_c)
    if p_w >= 268.9e3:
        raise ValueError("water temperature is outside the range of Dunkle's relation")
    p_g = saturation_pressure_pa(glass_temp_c)
    bracket = (water_temp_c - glass_temp_c) + (p_w - p_g) * (water_temp_c + KELVIN_OFFSET) / (
        268.9e3 - p_w
    )
    return 0.884 * bracket ** (1.0 / 3.0)


def dunkle_evaporation_w_m2k(water_temp_c: float, glass_temp_c: float) -> float:
    """Dunkle evaporative coefficient ``h_e = 16.273e-3 h_c (Pw - Pg)/(Tw - Tg)``, W/(m2 K).

    Returns 0 when ``Tw <= Tg``.
    """
    if water_temp_c <= glass_temp_c:
        return 0.0
    h_c = dunkle_convection_w_m2k(water_temp_c, glass_temp_c)
    p_diff = saturation_pressure_pa(water_temp_c) - saturation_pressure_pa(glass_temp_c)
    return 16.273e-3 * h_c * p_diff / (water_temp_c - glass_temp_c)


def heat_fluxes(
    glass_temp_c: float,
    water_temp_c: float,
    basin_temp_c: float,
    irradiance_w_m2: float,
    ambient_temp_c: float,
    wind_speed_m_s: float,
    params: StillParameters,
) -> HeatFluxes:
    """Evaluate every heat flux of the three-node model (W/m2), see module docstring."""
    tau_g = params.glass_transmittance
    h_c = dunkle_convection_w_m2k(water_temp_c, glass_temp_c)
    q_evap = 0.0
    if h_c > 0.0:
        q_evap = 16.273e-3 * h_c * (
            saturation_pressure_pa(water_temp_c) - saturation_pressure_pa(glass_temp_c)
        )
    t_w_k = water_temp_c + KELVIN_OFFSET
    t_g_k = glass_temp_c + KELVIN_OFFSET
    t_sky_k = ambient_temp_c - params.sky_temp_depression_c + KELVIN_OFFSET
    return HeatFluxes(
        solar_glass=params.glass_absorptance * irradiance_w_m2,
        solar_water=tau_g * params.water_absorptance * irradiance_w_m2,
        solar_basin=tau_g * (1.0 - params.water_absorptance) * params.basin_absorptance
        * irradiance_w_m2,
        convection_water_glass=h_c * (water_temp_c - glass_temp_c),
        evaporation_water_glass=q_evap,
        radiation_water_glass=params.effective_emissivity * STEFAN_BOLTZMANN
        * (t_w_k**4 - t_g_k**4),
        basin_to_water=params.basin_water_htc_w_m2k * (basin_temp_c - water_temp_c),
        bottom_loss=params.bottom_loss_coeff_w_m2k * (basin_temp_c - ambient_temp_c),
        convection_glass_ambient=external_convection_w_m2k(wind_speed_m_s)
        * (glass_temp_c - ambient_temp_c),
        radiation_glass_sky=params.glass_emissivity * STEFAN_BOLTZMANN
        * (t_g_k**4 - t_sky_k**4),
    )


def validate_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Check a weather table and return a clean float copy.

    Required columns: ``time_h`` (hours, strictly increasing), ``irradiance_w_m2``
    (>= 0), ``ambient_temp_c`` and ``wind_speed_m_s`` (>= 0). At least two rows.
    """
    missing = [name for name in WEATHER_COLUMNS if name not in weather.columns]
    if missing:
        raise ValueError(f"weather data is missing column(s): {', '.join(missing)}")
    try:
        data = weather.loc[:, list(WEATHER_COLUMNS)].astype(float).reset_index(drop=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"weather data contains non-numeric values: {exc}") from exc
    if len(data) < 2:
        raise ValueError("weather data needs at least two rows")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("weather data contains missing or non-finite values")
    if (np.diff(data["time_h"].to_numpy()) <= 0).any():
        raise ValueError("time_h must be strictly increasing")
    if (data["irradiance_w_m2"] < 0).any():
        raise ValueError("irradiance_w_m2 must not be negative")
    if (data["wind_speed_m_s"] < 0).any():
        raise ValueError("wind_speed_m_s must not be negative")
    return data


def read_weather_csv(path: str | Path) -> pd.DataFrame:
    """Read and validate a weather CSV with the columns in ``WEATHER_COLUMNS``."""
    return validate_weather(pd.read_csv(path))


def _interval_rhs(t0, t1, forcing0, forcing1, params):
    """Right-hand side for one weather interval with linearly interpolated forcing."""
    c_g = params.glass_heat_capacity_j_m2k
    c_w = params.water_heat_capacity_j_m2k
    c_b = params.basin_heat_capacity_j_m2k
    span = t1 - t0

    def rhs(t: float, y: np.ndarray) -> list[float]:
        frac = (t - t0) / span
        irradiance, ambient, wind = (
            a + frac * (b - a) for a, b in zip(forcing0, forcing1)
        )
        q = heat_fluxes(y[0], y[1], y[2], irradiance, ambient, wind, params)
        internal = q.convection_water_glass + q.evaporation_water_glass + q.radiation_water_glass
        top = q.convection_glass_ambient + q.radiation_glass_sky
        return [
            (q.solar_glass + internal - top) / c_g,
            (q.solar_water + q.basin_to_water - internal) / c_w,
            (q.solar_basin - q.basin_to_water - q.bottom_loss) / c_b,
            q.solar_glass + q.solar_water + q.solar_basin,
            top,
            q.bottom_loss,
            q.evaporation_water_glass,
            q.evaporation_water_glass / latent_heat_j_per_kg(y[1]),
            irradiance,
        ]

    return rhs


def simulate_still(
    weather: pd.DataFrame,
    params: StillParameters | None = None,
    rtol: float = 1e-7,
) -> StillResult:
    """Integrate the three-node still model over a weather time series.

    Parameters
    ----------
    weather:
        Table with columns ``time_h``, ``irradiance_w_m2`` (irradiance incident on
        the cover, W/m2), ``ambient_temp_c`` (deg C) and ``wind_speed_m_s`` (m/s).
        Values are interpolated linearly between rows.
    params:
        Still parameters; defaults to ``StillParameters()``.
    rtol:
        Relative tolerance passed to ``scipy.integrate.solve_ivp`` (RK45).

    Returns
    -------
    StillResult
        Hourly table, daily table and summary. Yield is reported in L/m2
        (1 kg of distillate is taken as 1 L). Thermal efficiency is the
        evaporative energy divided by the incident solar energy, and is ``None``
        (``NaN`` in the daily table) when no solar energy was incident.
    """
    if not 0.0 < rtol < 1.0:
        raise ValueError("rtol must lie between 0 and 1")
    params = params if params is not None else StillParameters()
    data = validate_weather(weather)
    time_h = data["time_h"].to_numpy()
    time_s = time_h * 3600.0
    forcing = data[["irradiance_w_m2", "ambient_temp_c", "wind_speed_m_s"]].to_numpy()

    start_temp = params.initial_temp_c if params.initial_temp_c is not None else forcing[0, 1]
    state = np.zeros(9)
    state[:3] = start_temp
    history = np.empty((len(data), 9))
    history[0] = state
    for k in range(len(data) - 1):
        solution = solve_ivp(
            _interval_rhs(time_s[k], time_s[k + 1], forcing[k], forcing[k + 1], params),
            (time_s[k], time_s[k + 1]),
            state,
            method="RK45",
            rtol=rtol,
            atol=_ATOL,
        )
        if not solution.success:
            raise RuntimeError(f"integration failed at t = {time_h[k]} h: {solution.message}")
        state = solution.y[:, -1]
        history[k + 1] = state

    interval_yield = np.diff(history[:, 7], prepend=0.0)
    hourly = data.copy()
    hourly["glass_temp_c"] = history[:, 0]
    hourly["water_temp_c"] = history[:, 1]
    hourly["basin_temp_c"] = history[:, 2]
    hourly["yield_l_m2"] = interval_yield
    hourly["cumulative_yield_l_m2"] = history[:, 7]

    intervals = pd.DataFrame(
        {
            "day": (np.floor((time_h[:-1] - time_h[0]) / 24.0) + 1).astype(int),
            "hours_covered": np.diff(time_h),
            "incident_energy_kwh_m2": np.diff(history[:, 8]) / JOULES_PER_KWH,
            "evaporative_energy_kwh_m2": np.diff(history[:, 6]) / JOULES_PER_KWH,
            "yield_l_m2": interval_yield[1:],
        }
    )
    daily = intervals.groupby("day", as_index=False).sum()
    daily["thermal_efficiency"] = (
        daily["evaporative_energy_kwh_m2"] / daily["incident_energy_kwh_m2"]
    ).where(daily["incident_energy_kwh_m2"] > 0)
    daily = daily.drop(columns="evaporative_energy_kwh_m2")

    final = history[-1]
    capacities = np.array(
        [params.glass_heat_capacity_j_m2k, params.water_heat_capacity_j_m2k,
         params.basin_heat_capacity_j_m2k]
    )
    stored = float(capacities @ (final[:3] - history[0, :3]))
    absorbed, top_loss, bottom_loss, evaporated, total_yield, incident = (
        float(x) for x in final[3:]
    )
    residual = absorbed - top_loss - bottom_loss - stored
    duration_h = float(time_h[-1] - time_h[0])
    summary = {
        "duration_h": duration_h,
        "total_yield_l_m2": total_yield,
        "mean_daily_yield_l_m2_day": total_yield * 24.0 / duration_h,
        "thermal_efficiency": evaporated / incident if incident > 0 else None,
        "peak_water_temp_c": float(history[:, 1].max()),
        "peak_glass_temp_c": float(history[:, 0].max()),
        "incident_energy_kwh_m2": incident / JOULES_PER_KWH,
        "absorbed_energy_kwh_m2": absorbed / JOULES_PER_KWH,
        "evaporative_energy_kwh_m2": evaporated / JOULES_PER_KWH,
        "top_loss_kwh_m2": top_loss / JOULES_PER_KWH,
        "bottom_loss_kwh_m2": bottom_loss / JOULES_PER_KWH,
        "stored_energy_change_kwh_m2": stored / JOULES_PER_KWH,
        "energy_balance_residual_kwh_m2": residual / JOULES_PER_KWH,
        "energy_balance_relative_residual": abs(residual) / absorbed if absorbed > 0 else None,
        "parameters": asdict(params),
    }
    return StillResult(hourly=hourly, daily=daily, summary=summary)
