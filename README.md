# solardesal

A small Python toolkit for screening-level analysis of solar-powered
desalination and water purification. It contains four tools that can be used
from Python or from the command line, with CSV/JSON input and output:

| Tool      | Module                  | What it does |
|-----------|-------------------------|--------------|
| `still`   | `solardesal/still.py`   | Transient lumped-parameter simulation of a single-slope passive basin solar still over a weather time series |
| `pvro`    | `solardesal/pvro.py`    | Sizing of a photovoltaic-powered reverse-osmosis (PV-RO) unit for a daily water demand |
| `lcow`    | `solardesal/lcow.py`    | Levelised cost of water with one-at-a-time sensitivity analysis (tornado table) |
| `compare` | `solardesal/compare.py` | Multi-criteria screening of technology options by weighted sum and TOPSIS |

The toolkit is intended for teaching, early-stage screening and research
prototyping. It has not been validated against experimental or plant data; see
[Limitations](#limitations).

## Install

Requires Python 3.10 or later with `numpy`, `scipy` and `pandas`.

```
pip install -e .
```

This installs the package and the console commands `solardesal`,
`solardesal-still`, `solardesal-pvro`, `solardesal-lcow` and
`solardesal-compare`. Without installing, the tools can be run from the
repository root as `python -m solardesal.cli <tool> ...`, which is the form used
below.

## Quick start

```
python examples/run_demo.py
python -m unittest discover -s tests -v
```

`examples/run_demo.py` runs every tool through the Python API and through the
CLI on the example data. All example data are synthetic or illustrative (see
[Example data](#example-data)).

## Tools and examples

The commands below were run from the repository root on the shipped example
files; the output shown is copied from those runs (long JSON output is
shortened where marked with `...`).

Every model input can be supplied in a JSON file (`--config`), as a flag
(for example `--water-depth-m 0.05`), or both; flags override the file. Keys
starting with `_` in a JSON file are ignored and can be used for notes. Run
`python -m solardesal.cli <tool> --help` for the full list of inputs and
defaults.

### 1. `still` - passive solar still

Input: a weather CSV with columns `time_h`, `irradiance_w_m2`,
`ambient_temp_c`, `wind_speed_m_s`. Output: hourly temperatures and yield,
daily yield and efficiency, and a summary with the energy ledger.

```
python -m solardesal.cli still --weather examples/weather_synthetic_week.csv --output-hourly still_hourly.csv --output-summary still_summary.json
```

```
{
  "duration_h": 168.0,
  "total_yield_l_m2": 39.63660896705933,
  "mean_daily_yield_l_m2_day": 5.662372709579905,
  "thermal_efficiency": 0.5159154955825601,
  "peak_water_temp_c": 77.24276778339049,
  "peak_glass_temp_c": 68.52861185690004,
  ...
}
 day  hours_covered  incident_energy_kwh_m2  yield_l_m2  thermal_efficiency
   1           24.0                  7.2408    5.756609            0.517835
   2           24.0                  6.8129    5.322902            0.510180
   3           24.0                  7.4210    5.920063            0.519636
   4           24.0                  7.1648    5.666580            0.515586
   5           24.0                  6.2838    4.815844            0.501045
   6           24.0                  7.7766    6.304910            0.527547
   7           24.0                  7.3885    5.849701            0.516310
```

These numbers are model output for synthetic clear-sky-like weather and
default (illustrative) still parameters. They describe an idealised still and
are not a prediction for any real device; see [Limitations](#limitations).

Python API:

```python
from solardesal import StillParameters, read_weather_csv, simulate_still

weather = read_weather_csv("examples/weather_synthetic_week.csv")
result = simulate_still(weather, StillParameters(water_depth_m=0.05))
print(result.summary["mean_daily_yield_l_m2_day"])
print(result.daily)
```

### 2. `pvro` - PV-powered reverse osmosis sizing

```
python -m solardesal.cli pvro --config examples/pvro_seawater.json --output sizing.json
```

```
{
  "inputs": { ... },
  "osmotic": {
    "feed_osmotic_pressure_bar": 27.317733179919824,
    "brine_osmotic_pressure_bar": 45.529555299866374,
    "brine_salinity_g_per_l": 58.333333333333336
  },
  "energy": {
    "sec_thermodynamic_min_kwh_m3": 0.9690693119101003,
    "sec_single_stage_ideal_kwh_m3": 1.2647098694407326,
    "sec_ro_kwh_m3": 2.768769462600287,
    "sec_total_kwh_m3": 3.0687694626002866,
    "daily_energy_kwh": 3.0687694626002866,
    "rated_load_kw": 0.3835961828250358
  },
  "pv": {
    "array_kwp": 0.8183385233600764,
    "array_area_m2": 4.0916926168003815
  },
  "battery": {
    "nominal_capacity_kwh": 1.0655449522917662
  },
  "membrane": {
    "permeate_flow_l_h": 125.0,
    "area_m2": 8.333333333333334,
    "elements": 2
  },
  "flows": {
    "feed_m3_day": 2.5,
    "brine_m3_day": 1.5
  }
}
```

(Example case: 1 m3/day of product from a 35 g/L feed at 40 % recovery, with
the illustrative assumptions in `examples/pvro_seawater.json`.)

Python API:

```python
from solardesal import PVROInputs, size_pvro

sizing = size_pvro(PVROInputs(daily_demand_m3=5, feed_salinity_g_per_l=5, recovery=0.7))
print(sizing["pv"]["array_kwp"], sizing["battery"]["nominal_capacity_kwh"])
```

### 3. `lcow` - levelised cost of water

```
python -m solardesal.cli lcow --config examples/lcow_pvro_seawater.json --sensitivity capex_usd,discount_rate,availability --variation 0.2
```

```
{
  "inputs": {
    "capex_usd": 3388.0,
    "discount_rate": 0.08,
    "lifetime_years": 20.0,
    "annual_om_usd": 169.4,
    "annual_energy_kwh": 1008.09,
    "energy_price_usd_per_kwh": 0.0,
    "annual_replacement_usd": 89.96,
    "daily_production_m3": 1.0,
    "availability": 0.9
  },
  "capital_recovery_factor": 0.10185220882315059,
  "annual_capital_cost_usd": 345.0752834928342,
  "annual_om_cost_usd": 169.4,
  "annual_energy_cost_usd": 0.0,
  "annual_replacement_cost_usd": 89.96,
  "annual_total_cost_usd": 604.4352834928343,
  "annual_water_production_m3": 328.5,
  "lcow_usd_per_m3": 1.839985642291733
}
    parameter  base_value  low_value  high_value  lcow_low_usd_per_m3  lcow_high_usd_per_m3  swing_usd_per_m3
 availability        0.90      0.720       1.000             2.299982              1.655987          0.643995
    capex_usd     3388.00   2710.400    4065.600             1.629894              2.050077          0.420183
discount_rate        0.08      0.064       0.096             1.718127              1.968048          0.249921
```

The cost inputs in `examples/lcow_*.json` are illustrative assumptions made up
for the example (defined at the top of `examples/generate_example_data.py`).
They are not market data, and the resulting LCOW values are not cost estimates
for real projects. In this example the energy price is zero because the PV
array and battery are included in CAPEX.

Use `--sensitivity all` to vary every input, and `--output-sensitivity
tornado.csv` to save the table.

Python API:

```python
from solardesal import LCOWInputs, compute_lcow, sensitivity_table

inputs = LCOWInputs(capex_usd=20000, daily_production_m3=5, annual_om_usd=800)
print(compute_lcow(inputs)["lcow_usd_per_m3"])
print(sensitivity_table(inputs, ["capex_usd", "discount_rate"], variation=0.2))
```

### 4. `compare` - weighted sum and TOPSIS

Input: a JSON file with criteria (`name`, `direction` = `benefit` or `cost`,
`weight`) and options (`name`, `values`).

```
python -m solardesal.cli compare --options examples/technology_options.json
```

```
             option  weighted_sum_score  weighted_sum_rank  topsis_closeness  topsis_rank
     pv_ro_brackish            0.839524                  1          0.849746            1
     pv_ro_seawater            0.671922                  2          0.728814            2
passive_solar_still            0.300000                  3          0.261001            3
```

Weights can be overridden on the command line (they are normalised to sum to
one); the ranking depends on them:

```
python -m solardesal.cli compare --options examples/technology_options.json --weights lcow_usd_per_m3=0.1,operational_simplicity_score=0.6
```

```
             option  weighted_sum_score  weighted_sum_rank  topsis_closeness  topsis_rank
     pv_ro_brackish            0.628572                  1          0.584901            1
passive_solar_still            0.608696                  2          0.552225            2
     pv_ro_seawater            0.377943                  3          0.439552            3
```

This ranking is an illustration of the method only. It follows from synthetic
weather, illustrative costs, subjective scores and example weights, and the
brackish option treats a different feed water than the other two. It is not a
technology recommendation.

Python API:

```python
import json
from solardesal import parse_problem, rank_options

problem = parse_problem(json.load(open("examples/technology_options.json")))
print(rank_options(problem.with_weights({"lcow_usd_per_m3": 0.5})))
```

## Example data

Everything in `examples/` is synthetic or illustrative and is produced by the
seeded script `examples/generate_example_data.py` (seed 42):

- `weather_synthetic_week.csv`: 169 hourly rows (seven days) of synthetic
  clear-sky-like weather. Assumptions: latitude 23.8 deg N, starting on
  day-of-year 100, local solar time. Irradiance is the Haurwitz clear-sky
  global horizontal irradiance, `GHI = 1098 cos(z) exp(-0.057 / cos(z))` W/m2,
  multiplied by a random daily haze factor (0.80-1.00) and hourly noise.
  Ambient temperature and wind speed are noisy sinusoids. It is not measured
  data for any location.
- `pvro_seawater.json`, `pvro_brackish.json`: illustrative PV-RO input sets
  (1 m3/day; 35 g/L at 40 % recovery and 5 g/L at 70 % recovery).
- `lcow_solar_still.json`, `lcow_pvro_seawater.json`,
  `lcow_pvro_brackish.json`: LCOW inputs. Sizes come from running the `still`
  and `pvro` tools on the files above; all unit costs, lifetimes and O&M
  fractions are illustrative assumptions, not market data.
- `technology_options.json`: decision matrix for `compare`. Each value has a
  `sources` entry. LCOW, capital cost per m3/day, collector area per m3/day
  and electrical specific energy were computed with tools 1-3 (using the
  illustrative costs); the operational-simplicity scores and the weights are
  illustrative judgements. The still's area per m3/day uses the mean yield of
  the synthetic week as if it applied all year, which is a strong assumption.

## Model background

### Solar still (`still`)

Three temperature nodes per square metre of basin: glass cover `Tg`, basin
water `Tw`, basin liner `Tb` (deg C). `I` is the irradiance on the cover
(W/m2), `Ta` the ambient temperature, `v` the wind speed.

```
Cg dTg/dt = a_g I + q_c + q_e + q_r - q_ga - q_gsky
Cw dTw/dt = a_w I + h_bw (Tb - Tw) - q_c - q_e - q_r
Cb dTb/dt = a_b I - h_bw (Tb - Tw) - U_b (Tb - Ta)
```

Absorbed fractions: `a_g = alpha_g`, `a_w = tau_g alpha_w`,
`a_b = tau_g (1 - alpha_w) alpha_b`, with `tau_g = 1 - alpha_g - rho_g`.
Heat capacities: `Cw = rho cp d` (water depth `d`), `Cg` and `Cb` are inputs.

Internal transfer from water to glass (Dunkle, 1961; temperatures in deg C,
pressures in Pa):

```
h_c = 0.884 [ (Tw - Tg) + (Pw - Pg)(Tw + 273.15) / (268.9e3 - Pw) ]^(1/3)
h_e = 16.273e-3 h_c (Pw - Pg) / (Tw - Tg)
q_c = h_c (Tw - Tg)
q_e = h_e (Tw - Tg)
q_r = eps_eff sigma [ (Tw + 273.15)^4 - (Tg + 273.15)^4 ],  eps_eff = 1 / (1/eps_w + 1/eps_g - 1)
P(T) = exp(25.317 - 5144 / (T + 273.15))    [Pa]
```

External losses from the cover:

```
q_ga   = (2.8 + 3.0 v) (Tg - Ta)                                   (Watmuff et al., 1977)
q_gsky = eps_g sigma [ (Tg + 273.15)^4 - (Tsky + 273.15)^4 ],  Tsky = Ta - 6
```

The convective correlation `2.8 + 3.0 v` was chosen instead of `5.7 + 3.8 v`
because the latter is commonly used as a combined convective-radiative
coefficient, and radiation to the sky is modelled separately here.

Distillate rate and efficiency:

```
m_dot = q_e / h_fg(Tw),   h_fg(T) = 2.501e6 - 2361 T   [J/kg]
eta   = integral(q_e dt) / integral(I dt)
```

When `Tw <= Tg`, `q_c` and `q_e` are set to zero. Weather is interpolated
linearly between rows and each interval is integrated with
`scipy.integrate.solve_ivp` (RK45). The absorbed energy, top loss, bottom loss
and evaporative energy are integrated alongside the temperatures, and the
summary reports the residual `absorbed - top loss - bottom loss - change in
stored heat`. This residual checks the internal bookkeeping of the solver; it
is not evidence of physical accuracy.

### PV-RO sizing (`pvro`)

Osmotic pressure (van 't Hoff, salinity `S` in g/L treated as NaCl):

```
pi_feed = i phi (1000 S / 58.44) R T    [Pa]
```

Thermodynamic minimum specific energy at recovery `r`: with complete salt
rejection and osmotic pressure proportional to concentration, the retentate at
cumulative recovery `y` has osmotic pressure `pi_feed / (1 - y)`. The
reversible work per unit feed volume is
`integral_0^r pi_feed / (1 - y) dy = pi_feed ln(1 / (1 - r))`, so per unit
permeate volume

```
SEC_min = (pi_feed / r) ln(1 / (1 - r))        [J/m3; divide by 3.6e6 for kWh/m3]
```

which tends to `pi_feed` as `r -> 0`. Sizing:

```
SEC        = SEC_min / eta + SEC_pretreatment         [kWh/m3]
E_day      = demand x SEC                             [kWh/day]
P_load     = E_day / operating_hours                  [kW]
PV         = E_day / (PSH x PR)                       [kWp]
A_pv       = PV / module_efficiency                   [m2, at 1 kW/m2]
battery    = P_load x autonomy_hours / (DoD x eta_b)  [kWh]
A_membrane = (1000 x demand / operating_hours) / flux [m2]
```

`eta` (`efficiency_factor`) is a user input that lumps pump, energy-recovery
and membrane losses; its default of 0.35, like every other default, is an
illustrative assumption. The output also lists `pi_feed / (1 - r)`, the brine
osmotic pressure, which is the specific energy of a single-stage unit with an
ideal pump and ideal energy recovery.

### Levelised cost of water (`lcow`)

```
CRF  = i (1 + i)^n / ((1 + i)^n - 1)            (1/n if i = 0)
LCOW = (CAPEX x CRF + C_om + C_energy + C_replacement) / V_annual
C_energy = annual_energy_kwh x energy_price
V_annual = daily_production_m3 x 365 x availability
```

The sensitivity analysis multiplies one input at a time by `1 - variation` and
`1 + variation` (availability is capped at 1) and sorts the inputs by the
resulting LCOW swing.

### Multi-criteria comparison (`compare`)

Weights are normalised to sum to one.

Weighted sum with min-max normalisation:

```
benefit: n_ij = (x_ij - min_j) / (max_j - min_j)
cost:    n_ij = (max_j - x_ij) / (max_j - min_j)
score_i = sum_j w_j n_ij
```

TOPSIS (Hwang and Yoon, 1981):

```
r_ij = x_ij / sqrt(sum_i x_ij^2)
v_ij = w_j r_ij
A+_j = max_i v_ij (benefit) or min_i v_ij (cost);  A-_j the opposite
D+_i = sqrt(sum_j (v_ij - A+_j)^2),  D-_i = sqrt(sum_j (v_ij - A-_j)^2)
C_i  = D-_i / (D+_i + D-_i)
```

### References for the correlations

- Dunkle, R. V. (1961). Solar water distillation: the roof type still and a
  multiple effect diffusion still. International Developments in Heat
  Transfer, ASME, Part V, 895-902.
- Fernandez, J., Chargoy, N. (1990). Multi-stage, indirectly heated solar
  still. Solar Energy 44(4), 215-223. (Saturation pressure fit.)
- Watmuff, J. H., Charters, W. W. S., Proctor, D. (1977). Solar and wind
  induced external coefficients for solar collectors. COMPLES 2, 56.
- Sharma, V. B., Mullick, S. C. (1991). Estimation of heat-transfer
  coefficients, the upward heat flow, and evaporation in a solar still.
  Journal of Solar Energy Engineering 113(1), 36-41. (`Tsky = Ta - 6`.)
- Haurwitz, B. (1945). Insolation in relation to cloudiness and cloud density.
  Journal of Meteorology 2, 154-166. (Clear-sky model used for the synthetic
  weather only.)
- Hwang, C.-L., Yoon, K. (1981). Multiple Attribute Decision Making: Methods
  and Applications. Springer.

## Limitations

solardesal is a simplified screening and research tool. It is not a substitute
for detailed engineering design, pilot testing, or site-specific measurements,
and its results should not be used on their own for investment, procurement or
safety decisions.

- No part of the toolkit has been validated against experimental, field or
  plant data. The unit tests check the equations, hand-computed cases, the
  internal energy bookkeeping and expected trends, not agreement with
  measurements.
- Solar still: lumped (0-D) nodes; cover area equal to basin area; the supplied
  irradiance is used as incident on the cover with constant optical fractions
  (no cover tilt, incidence-angle, shading or side-wall effects); a vapour-tight
  enclosure with no leakage; constant water mass (no drawdown, refill, salinity
  or scaling effects); the sensible heat of the distillate is neglected; side
  losses are lumped into the bottom loss coefficient; Dunkle's relations are
  used outside the conditions for which they were derived when temperatures
  are high. Idealised models of this kind generally give higher yield and
  efficiency than real stills achieve, so the output with default parameters
  should be read as optimistic.
- PV-RO: the van 't Hoff relation with NaCl equivalence is an approximation for
  natural waters; complete salt rejection is assumed; the efficiency factor
  replaces any hydraulic, membrane-transport or energy-recovery model; no
  concentration polarisation, fouling, temperature correction of flux, permeate
  quality, or scaling limits on recovery; PV sizing uses a daily energy balance
  with peak sun hours and a performance ratio (no hourly simulation, and
  battery round-trip losses are not added to the PV energy demand); the number
  of membrane elements is area divided by element area, not a pressure-vessel
  design.
- LCOW: constant annual costs and production, no inflation, degradation,
  taxes, financing structure, residual value or brine-disposal cost;
  replacement costs are an undiscounted annual allowance.
- Comparison: weighted-sum and TOPSIS rankings depend on the chosen criteria,
  normalisation and weights, and TOPSIS can change rank order when options are
  added or removed.
- All default parameter values, and all cost and performance figures in
  `examples/`, are illustrative, user-overridable assumptions. They are not
  market data, manufacturer data or measurements.

## Related publications

The author has published on the topics covered by this toolkit:

1. M. R. Islam, A. A. Abid, M. M. Islam, M. D. M. Hasan (2024). "Sustainable
   Water Purification Techniques: A Review of Solar-Based Desalination
   Methods." Frontiers in Applied Engineering and Technology 1(1), 59-83.
2. M. R. Islam (2025). "AI-Driven Water Purification Model Implementation in
   Smart Cities: Real-Time Solar Desalination and Effluent Treatment."
   International Journal of Business and Economics Insights 5(3), 270-293.

This software is an independent open toolkit on the same topics. It is not the
code or data used in these papers, and it does not reproduce their results.

## Citing

See `CITATION.cff`.

## License

MIT License. Copyright (c) 2026 Md. Rashedul Islam. See `LICENSE`.
