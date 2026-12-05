"""Tests of the command-line interface (run in-process on the shipped examples)."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from solardesal.cli import main
from solardesal.lcow import LCOWInputs, compute_lcow

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def run_cli(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_still(self):
        weather = pd.read_csv(EXAMPLES / "weather_synthetic_week.csv").head(25)
        weather.to_csv(self.tmp / "day.csv", index=False)
        code, out, _ = run_cli(
            "still", "--weather", self.tmp / "day.csv", "--water-depth-m", "0.03",
            "--output-hourly", self.tmp / "hourly.csv",
            "--output-daily", self.tmp / "daily.json",
            "--output-summary", self.tmp / "summary.json",
        )
        self.assertEqual(code, 0)
        summary = json.loads((self.tmp / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["parameters"]["water_depth_m"], 0.03)
        self.assertGreater(summary["total_yield_l_m2"], 0.0)
        hourly = pd.read_csv(self.tmp / "hourly.csv")
        self.assertEqual(len(hourly), 25)
        self.assertIn("water_temp_c", hourly.columns)
        daily = json.loads((self.tmp / "daily.json").read_text(encoding="utf-8"))
        self.assertEqual(len(daily), 1)
        self.assertIn("total_yield_l_m2", out)

    def test_pvro_config_and_flag_override(self):
        code, _, _ = run_cli(
            "pvro", "--config", EXAMPLES / "pvro_seawater.json", "--daily-demand-m3", "4",
            "--output", self.tmp / "sizing.json",
        )
        self.assertEqual(code, 0)
        sizing = json.loads((self.tmp / "sizing.json").read_text(encoding="utf-8"))
        self.assertEqual(sizing["inputs"]["daily_demand_m3"], 4.0)
        self.assertEqual(sizing["inputs"]["feed_salinity_g_per_l"], 35.0)
        self.assertGreater(sizing["pv"]["array_kwp"], 0.0)

    def test_lcow_with_sensitivity(self):
        config = EXAMPLES / "lcow_pvro_seawater.json"
        code, _, _ = run_cli(
            "lcow", "--config", config, "--sensitivity", "capex_usd,discount_rate",
            "--output", self.tmp / "lcow.json",
            "--output-sensitivity", self.tmp / "tornado.csv",
        )
        self.assertEqual(code, 0)
        result = json.loads((self.tmp / "lcow.json").read_text(encoding="utf-8"))
        values = {
            k: v for k, v in json.loads(config.read_text(encoding="utf-8")).items()
            if not k.startswith("_")
        }
        expected = compute_lcow(LCOWInputs(**values))["lcow_usd_per_m3"]
        self.assertAlmostEqual(result["lcow_usd_per_m3"], expected)
        self.assertEqual(len(result["sensitivity"]), 2)
        tornado = pd.read_csv(self.tmp / "tornado.csv")
        self.assertEqual(set(tornado["parameter"]), {"capex_usd", "discount_rate"})

    def test_compare(self):
        code, out, _ = run_cli(
            "compare", "--options", EXAMPLES / "technology_options.json",
            "--weights", "lcow_usd_per_m3=1,operational_simplicity_score=1",
            "--output", self.tmp / "ranking.csv",
        )
        self.assertEqual(code, 0)
        ranking = pd.read_csv(self.tmp / "ranking.csv")
        self.assertEqual(len(ranking), 3)
        self.assertIn("topsis_closeness", out)

    def test_errors_return_code_two(self):
        code, _, err = run_cli("still", "--weather", self.tmp / "missing.csv")
        self.assertEqual(code, 2)
        self.assertIn("error:", err)
        code, _, err = run_cli("pvro", "--recovery", "1.5")
        self.assertEqual(code, 2)
        self.assertIn("recovery", err)
        (self.tmp / "bad.json").write_text('{"capex": 1}', encoding="utf-8")
        code, _, err = run_cli("lcow", "--config", self.tmp / "bad.json")
        self.assertEqual(code, 2)
        self.assertIn("unknown key", err)
        code, _, err = run_cli(
            "compare", "--options", EXAMPLES / "technology_options.json", "--weights", "x"
        )
        self.assertEqual(code, 2)
        self.assertIn("name=value", err)

    def test_module_entry_point(self):
        completed = subprocess.run(
            [sys.executable, "-m", "solardesal.cli", "pvro", "--daily-demand-m3", "2"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["inputs"]["daily_demand_m3"], 2.0)


if __name__ == "__main__":
    unittest.main()
