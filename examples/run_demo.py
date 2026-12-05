"""Demonstration of every solardesal tool on the synthetic example data.

Run from the repository root::

    python examples/run_demo.py [--outdir DIRECTORY]

The script uses the Python API for the four tools and then repeats the same
work through the command-line interface, writing CSV/JSON results to
``--outdir`` (a temporary directory by default). All inputs are synthetic or
illustrative; see ``generate_example_data.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from solardesal import (  # noqa: E402  (import after sys.path set-up)
    LCOWInputs,
    PVROInputs,
    compute_lcow,
    parse_problem,
    rank_options,
    read_weather_csv,
    sensitivity_table,
    simulate_still,
    size_pvro,
)
from solardesal.cli import main as cli_main  # noqa: E402


def load_inputs(name: str) -> dict:
    """Read an example JSON file and drop its '_note' comment key."""
    data = json.loads((HERE / name).read_text(encoding="utf-8"))
    return {key: value for key, value in data.items() if not key.startswith("_")}


def demo_api() -> None:
    print("=== 1. still: passive solar still on the synthetic week ===")
    result = simulate_still(read_weather_csv(HERE / "weather_synthetic_week.csv"))
    summary = result.summary
    print(result.daily.round(3).to_string(index=False))
    print(f"mean daily yield : {summary['mean_daily_yield_l_m2_day']:.2f} L/m2/day")
    print(f"thermal efficiency: {summary['thermal_efficiency']:.3f}")
    print(f"peak water temp  : {summary['peak_water_temp_c']:.1f} deg C")
    print(f"energy residual  : {summary['energy_balance_residual_kwh_m2']:.2e} kWh/m2")

    print("\n=== 2. pvro: PV-RO sizing (seawater example) ===")
    sizing = size_pvro(PVROInputs(**load_inputs("pvro_seawater.json")))
    print(f"feed osmotic pressure: {sizing['osmotic']['feed_osmotic_pressure_bar']:.2f} bar")
    print(f"SEC minimum / total  : {sizing['energy']['sec_thermodynamic_min_kwh_m3']:.3f} / "
          f"{sizing['energy']['sec_total_kwh_m3']:.3f} kWh/m3")
    print(f"PV array             : {sizing['pv']['array_kwp']:.3f} kWp "
          f"({sizing['pv']['array_area_m2']:.2f} m2)")
    print(f"battery              : {sizing['battery']['nominal_capacity_kwh']:.3f} kWh")
    print(f"membrane area        : {sizing['membrane']['area_m2']:.2f} m2 "
          f"({sizing['membrane']['elements']} element(s))")

    print("\n=== 3. lcow: levelised cost of water (illustrative costs) ===")
    for name in ("lcow_solar_still.json", "lcow_pvro_seawater.json", "lcow_pvro_brackish.json"):
        lcow = compute_lcow(LCOWInputs(**load_inputs(name)))
        print(f"{name:26s} LCOW = {lcow['lcow_usd_per_m3']:.3f} USD/m3")
    table = sensitivity_table(
        LCOWInputs(**load_inputs("lcow_pvro_seawater.json")),
        ["capex_usd", "discount_rate", "lifetime_years", "annual_om_usd", "availability"],
        variation=0.2,
    )
    print(table.round(4).to_string(index=False))

    print("\n=== 4. compare: weighted sum and TOPSIS ===")
    problem = parse_problem(load_inputs("technology_options.json"))
    print(rank_options(problem).round(4).to_string(index=False))


def demo_cli(outdir: Path) -> None:
    print(f"\n=== Same tools through the CLI, results written to {outdir} ===")
    commands = [
        ["still", "--weather", str(HERE / "weather_synthetic_week.csv"),
         "--output-hourly", str(outdir / "still_hourly.csv"),
         "--output-daily", str(outdir / "still_daily.csv"),
         "--output-summary", str(outdir / "still_summary.json")],
        ["pvro", "--config", str(HERE / "pvro_brackish.json"),
         "--output", str(outdir / "pvro_brackish_sizing.json")],
        ["lcow", "--config", str(HERE / "lcow_solar_still.json"), "--sensitivity", "all",
         "--output", str(outdir / "lcow_solar_still.json"),
         "--output-sensitivity", str(outdir / "lcow_solar_still_tornado.csv")],
        ["compare", "--options", str(HERE / "technology_options.json"),
         "--output", str(outdir / "ranking.csv")],
    ]
    for command in commands:
        print(f"\n$ python -m solardesal.cli {command[0]} ...")
        code = cli_main(command)
        if code != 0:
            raise SystemExit(f"CLI command {command[0]} failed with exit code {code}")
    print("\nfiles written:", ", ".join(sorted(p.name for p in outdir.iterdir())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", help="directory for CLI outputs (default: temporary)")
    args = parser.parse_args()
    demo_api()
    if args.outdir:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        demo_cli(outdir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            demo_cli(Path(tmp))


if __name__ == "__main__":
    main()
