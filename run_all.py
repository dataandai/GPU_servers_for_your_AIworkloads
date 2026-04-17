#!/usr/bin/env python3
"""Main CLI entry point for the LLM VRAM / KV-cache simulator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.catalog_loader import (
    list_blueprint_records,
    list_deployment_profile_records,
    list_hardware_records,
    list_software_stack_records,
)
from src.reporting import (
    format_detailed_report,
    format_hardware_comparison,
    format_summary_table,
    results_to_json,
)
from src.file_naming import default_json_output_path
from src.simulator import run_scenario_all_hardware, run_scenario_file


def _configure_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(errors="replace")
        except ValueError:
            continue


def _print_catalog(records: list[dict], title: str, fields: list[str]) -> None:
    print(title)
    print("=" * len(title))
    for record in records:
        pieces = [str(record.get(field, "-")) for field in fields]
        print(" • " + " | ".join(pieces))
    print()


def main() -> None:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="LLM VRAM & KV Cache Monte Carlo Simulator"
    )
    parser.add_argument(
        "scenarios",
        nargs="*",
        default=None,
        help="Specific scenario YAML files to run (default: all in scenarios/)",
    )
    parser.add_argument("--json", action="store_true", help="Output results as JSON to stdout")
    parser.add_argument(
        "--json-out",
        default=None,
        help="Write machine-readable JSON results to this file. If omitted, a readable model_hardware_timestamp name is used under output/results/.",
    )
    parser.add_argument(
        "--no-json-write",
        action="store_true",
        help="Do not write results.json to disk",
    )
    parser.add_argument("--detailed", action="store_true", help="Print detailed reports")
    parser.add_argument("--no-comparison", action="store_true", help="Skip hardware comparison analysis")
    parser.add_argument("--list-hardware", action="store_true", help="List curated hardware catalog entries")
    parser.add_argument("--list-stacks", action="store_true", help="List curated software stack profiles")
    parser.add_argument("--list-deployments", action="store_true", help="List deployment / virtualization profiles")
    parser.add_argument("--list-blueprints", action="store_true", help="List curated NVIDIA blueprint records")
    args = parser.parse_args()

    if args.list_hardware:
        _print_catalog(list_hardware_records(), "Curated hardware catalog", ["id", "display_name", "gpu_count", "gpu_id"])
        return
    if args.list_stacks:
        _print_catalog(list_software_stack_records(), "Curated software stacks", ["id", "framework", "vendor_focus"])
        return
    if args.list_deployments:
        _print_catalog(list_deployment_profile_records(), "Deployment profiles", ["id", "mode", "gpu_partitioning"])
        return
    if args.list_blueprints:
        _print_catalog(list_blueprint_records(), "NVIDIA blueprint catalog", ["blueprint_id", "name", "category"])
        return

    if args.scenarios:
        scenario_files = []
        for s in args.scenarios:
            p = Path(s)
            if p.is_file():
                scenario_files.append(p)
            else:
                scenario_files.extend(Path(".").glob(s))
    else:
        scenario_dir = Path(__file__).parent / "scenarios"
        scenario_files = sorted(scenario_dir.glob("*.yaml"))

    if not scenario_files:
        print("No scenario files found!")
        sys.exit(1)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  LLM VRAM & KV Cache Monte Carlo Simulator                 ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"\nFound {len(scenario_files)} scenario(s) to run...")
    print()

    all_results = []
    for sf in scenario_files:
        print(f"  ▸ Running: {sf.name} ...", end=" ", flush=True)
        try:
            results = run_scenario_all_hardware(str(sf))
            all_results.extend(results)
            critical = [r for r in results if getattr(r, "qualitative_risk_level", "") == "CRITICAL"]
            if critical:
                print(f"done ({len(results)} configs, ⚠ {len(critical)} CRITICAL)")
            else:
                print(f"done ({len(results)} configs)")
        except Exception as exc:
            print(f"FAILED: {exc}")
            continue

    print(f"\nTotal simulation runs: {len(all_results)}\n")

    if not all_results:
        print("No successful simulation results were produced.")
        sys.exit(1)

    json_payload = results_to_json(all_results)
    if not args.no_json_write:
        output_path = Path(args.json_out) if args.json_out else default_json_output_path(all_results)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_payload + "\n", encoding="utf-8")
        print(f"JSON results written to: {output_path}")

    if args.json:
        print(json_payload)
        return

    print("=" * 80)
    print("  SUMMARY TABLE")
    print("=" * 80)
    print()
    print(format_summary_table(all_results))
    print()

    if args.detailed:
        for result in all_results:
            print(format_detailed_report(result))

    if not args.no_comparison:
        print(format_hardware_comparison(all_results))


if __name__ == "__main__":
    main()
