"""Command-line interface: ``python -m solardesal.cli <tool> ...``.

Subcommands: ``still``, ``pvro``, ``lcow`` and ``compare``. Model inputs can be
given in a JSON file (``--config``) and/or as individual flags; flags take
precedence. Keys starting with an underscore in a JSON file are treated as
comments and ignored. Results are printed to standard output and optionally
written to CSV/JSON files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import pandas as pd

from . import __version__
from .compare import parse_problem, rank_options
from .lcow import PARAMETER_NAMES, LCOWInputs, compute_lcow, sensitivity_table
from .pvro import PVROInputs, size_pvro
from .still import StillParameters, read_weather_csv, simulate_still


def _load_json_object(path: str) -> dict:
    """Read a JSON file that must contain an object; drop '_comment'-style keys."""
    with open(path, encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return {key: value for key, value in data.items() if not key.startswith("_")}


def _write_json(data: object, path: str) -> None:
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _records(table: pd.DataFrame) -> list[dict]:
    """Table rows as JSON-safe dictionaries (NaN becomes null)."""
    return json.loads(table.to_json(orient="records"))


def _write_table(table: pd.DataFrame, path: str) -> None:
    """Write a table as JSON records if the path ends in .json, otherwise as CSV."""
    if Path(path).suffix.lower() == ".json":
        _write_json(_records(table), path)
    else:
        table.to_csv(path, index=False)


def _add_model_arguments(parser: argparse.ArgumentParser, cls: type) -> None:
    """Add ``--config`` and one optional float flag per dataclass field."""
    parser.add_argument("--config", help="JSON file with model inputs (flags override it)")
    group = parser.add_argument_group("model inputs")
    for item in fields(cls):
        group.add_argument(
            "--" + item.name.replace("_", "-"),
            type=float,
            default=None,
            help=f"{item.metadata['help']} (default: {item.default})",
        )


def _build_inputs(cls: type, args: argparse.Namespace):
    """Create the input dataclass from the JSON config and the command-line flags."""
    values = _load_json_object(args.config) if args.config else {}
    known = [item.name for item in fields(cls)]
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(
            f"unknown key(s) in {args.config}: {', '.join(unknown)}; "
            f"allowed keys: {', '.join(known)}"
        )
    for name in known:
        flag_value = getattr(args, name)
        if flag_value is not None:
            values[name] = flag_value
    return cls(**values)


def _parse_weights(text: str) -> dict[str, float]:
    """Parse ``name=value,name=value`` into a dictionary."""
    weights = {}
    for part in text.split(","):
        name, separator, value = part.partition("=")
        try:
            if not separator:
                raise ValueError
            weights[name.strip()] = float(value)
        except ValueError:
            raise ValueError(
                f"cannot parse weight {part!r}; expected the form name=value"
            ) from None
    return weights


def _run_still(args: argparse.Namespace) -> None:
    result = simulate_still(read_weather_csv(args.weather), _build_inputs(StillParameters, args))
    if args.output_hourly:
        result.hourly.to_csv(args.output_hourly, index=False)
    if args.output_daily:
        _write_table(result.daily, args.output_daily)
    if args.output_summary:
        _write_json(result.summary, args.output_summary)
    print(json.dumps(result.summary, indent=2, allow_nan=False))
    print(result.daily.to_string(index=False))


def _run_pvro(args: argparse.Namespace) -> None:
    sizing = size_pvro(_build_inputs(PVROInputs, args))
    if args.output:
        _write_json(sizing, args.output)
    print(json.dumps(sizing, indent=2, allow_nan=False))


def _run_lcow(args: argparse.Namespace) -> None:
    inputs = _build_inputs(LCOWInputs, args)
    result = compute_lcow(inputs)
    table = None
    if args.sensitivity:
        names = (
            None if args.sensitivity.strip().lower() == "all"
            else [name.strip() for name in args.sensitivity.split(",")]
        )
        table = sensitivity_table(inputs, names, args.variation)
        result["sensitivity"] = _records(table)
    elif args.output_sensitivity:
        raise ValueError("--output-sensitivity requires --sensitivity")
    if args.output:
        _write_json(result, args.output)
    if table is not None and args.output_sensitivity:
        _write_table(table, args.output_sensitivity)
    print(json.dumps({k: v for k, v in result.items() if k != "sensitivity"}, indent=2,
                     allow_nan=False))
    if table is not None:
        print(table.to_string(index=False))


def _run_compare(args: argparse.Namespace) -> None:
    problem = parse_problem(_load_json_object(args.options))
    if args.weights:
        problem = problem.with_weights(_parse_weights(args.weights))
    ranking = rank_options(problem)
    if args.output:
        _write_table(ranking, args.output)
    print(ranking.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with the four tool subcommands."""
    parser = argparse.ArgumentParser(
        prog="solardesal",
        description="Screening toolkit for solar-powered desalination.",
    )
    parser.add_argument("--version", action="version", version=f"solardesal {__version__}")
    commands = parser.add_subparsers(dest="tool", required=True)

    still = commands.add_parser("still", help="simulate a passive basin solar still")
    still.add_argument(
        "--weather", required=True,
        help="weather CSV with columns time_h, irradiance_w_m2, ambient_temp_c, wind_speed_m_s",
    )
    still.add_argument("--output-hourly", help="write the hourly table to this CSV file")
    still.add_argument("--output-daily", help="write the daily table to this CSV or JSON file")
    still.add_argument("--output-summary", help="write the summary to this JSON file")
    _add_model_arguments(still, StillParameters)
    still.set_defaults(run=_run_still)

    pvro = commands.add_parser("pvro", help="size a PV-powered reverse-osmosis unit")
    pvro.add_argument("--output", help="write the sizing to this JSON file")
    _add_model_arguments(pvro, PVROInputs)
    pvro.set_defaults(run=_run_pvro)

    lcow = commands.add_parser("lcow", help="levelised cost of water and sensitivity")
    lcow.add_argument(
        "--sensitivity",
        help="comma-separated inputs to vary one at a time, or 'all' "
        f"(choices: {', '.join(PARAMETER_NAMES)})",
    )
    lcow.add_argument(
        "--variation", type=float, default=0.20,
        help="relative variation applied in the sensitivity analysis (default: 0.2)",
    )
    lcow.add_argument("--output", help="write the result to this JSON file")
    lcow.add_argument(
        "--output-sensitivity", help="write the tornado table to this CSV or JSON file"
    )
    _add_model_arguments(lcow, LCOWInputs)
    lcow.set_defaults(run=_run_lcow)

    compare = commands.add_parser("compare", help="rank options by weighted sum and TOPSIS")
    compare.add_argument("--options", required=True, help="JSON file with criteria and options")
    compare.add_argument(
        "--weights", help="override criterion weights, e.g. lcow_usd_per_m3=0.5,other=0.1"
    )
    compare.add_argument("--output", help="write the ranking to this CSV or JSON file")
    compare.set_defaults(run=_run_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns 0 on success and 2 on invalid input."""
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def main_still() -> int:
    """Entry point of the ``solardesal-still`` console script."""
    return main(["still", *sys.argv[1:]])


def main_pvro() -> int:
    """Entry point of the ``solardesal-pvro`` console script."""
    return main(["pvro", *sys.argv[1:]])


def main_lcow() -> int:
    """Entry point of the ``solardesal-lcow`` console script."""
    return main(["lcow", *sys.argv[1:]])


def main_compare() -> int:
    """Entry point of the ``solardesal-compare`` console script."""
    return main(["compare", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
