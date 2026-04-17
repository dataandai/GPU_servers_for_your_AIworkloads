"""Helpers for loading curated hardware/software/blueprint seed catalogs."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import HardwareProfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_DIR = PROJECT_ROOT / "catalog"

CATALOG_PATHS: dict[str, tuple[str, ...]] = {
    "gpu_catalog": (
        "hardware/gpu_catalog.json",
        "gpu_catalog.json",
    ),
    "hardware_catalog": (
        "hardware/hardware_catalog.json",
        "hardware_catalog.json",
    ),
    "software_stacks": (
        "hardware/software_stacks.json",
        "software_stacks.json",
    ),
    "deployment_profiles": (
        "hardware/deployment_profiles.json",
        "deployment_profiles.json",
    ),
    "hf_model_ingest_contract": (
        "models/hf_model_ingest_contract.json",
        "hf_model_ingest_contract.json",
    ),
    "source_manifest": (
        "sources/source_manifest.md",
        "source_manifest.md",
    ),
    "nvidia_blueprints_catalog": (
        "blueprints/nvidia_blueprints_catalog.json",
    ),
    "nvidia_blueprints_catalog_schema": (
        "blueprints/nvidia_blueprints_catalog.schema.json",
    ),
    "nvidia_blueprint_templates": (
        "blueprints/nvidia_blueprint_templates.json",
    ),
    "workload_simulation_schema": (
        "simulation/workload_simulation.schema.json",
    ),
}


def _catalog_path(logical_name: str) -> Path:
    candidates = CATALOG_PATHS.get(logical_name, (logical_name,))
    for relative in candidates:
        path = CATALOG_DIR / relative
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Catalog file not found for '{logical_name}'. Looked in: "
        + ", ".join(str(CATALOG_DIR / rel) for rel in candidates)
    )


@lru_cache(maxsize=None)
def _load_catalog(logical_name: str) -> Any:
    path = _catalog_path(logical_name)
    if path.suffix.lower() == ".md":
        return path.read_text(encoding="utf-8")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [record for record in payload if isinstance(record, dict)]
    if isinstance(payload, dict):
        for key in ("records", "templates", "items", "entries", "blueprints"):
            value = payload.get(key)
            if isinstance(value, list):
                return [record for record in value if isinstance(record, dict)]
    raise ValueError("Catalog payload is not a supported record container.")


@lru_cache(maxsize=None)
def _record_index(logical_name: str, id_field: str = "id") -> dict[str, dict[str, Any]]:
    data = _load_catalog(logical_name)
    index: dict[str, dict[str, Any]] = {}
    for record in _extract_records(data):
        record_id = record.get(id_field)
        if record_id is None:
            continue
        index[str(record_id)] = record
    return index


def _records(logical_name: str, id_field: str = "id") -> list[dict[str, Any]]:
    return list(_record_index(logical_name, id_field=id_field).values())


def _get_record(logical_name: str, record_id: str, id_field: str = "id") -> dict[str, Any]:
    try:
        return _record_index(logical_name, id_field=id_field)[record_id]
    except KeyError as exc:
        raise KeyError(f"Unknown {logical_name} id: {record_id}") from exc


def list_gpu_records() -> list[dict[str, Any]]:
    return _records("gpu_catalog")


def list_hardware_records() -> list[dict[str, Any]]:
    return _records("hardware_catalog")


def list_software_stack_records() -> list[dict[str, Any]]:
    return _records("software_stacks")


def list_deployment_profile_records() -> list[dict[str, Any]]:
    return _records("deployment_profiles")


def list_blueprint_records() -> list[dict[str, Any]]:
    return _records("nvidia_blueprints_catalog", id_field="blueprint_id")


def list_blueprint_template_records() -> list[dict[str, Any]]:
    return _records("nvidia_blueprint_templates", id_field="template_id")


def get_gpu_record(gpu_id: str) -> dict[str, Any]:
    return _get_record("gpu_catalog", gpu_id)


def get_hardware_record(hardware_id: str) -> dict[str, Any]:
    return _get_record("hardware_catalog", hardware_id)


def get_software_stack_record(stack_id: str) -> dict[str, Any]:
    return _get_record("software_stacks", stack_id)


def get_deployment_profile_record(profile_id: str) -> dict[str, Any]:
    return _get_record("deployment_profiles", profile_id)


def get_blueprint_record(blueprint_id: str) -> dict[str, Any]:
    return _get_record("nvidia_blueprints_catalog", blueprint_id, id_field="blueprint_id")


def get_blueprint_template_record(template_id: str) -> dict[str, Any]:
    return _get_record("nvidia_blueprint_templates", template_id, id_field="template_id")


def get_blueprint_bundle(blueprint_id: str) -> dict[str, Any]:
    blueprint = get_blueprint_record(blueprint_id)
    templates = [
        template
        for template in list_blueprint_template_records()
        if template.get("blueprint_id") == blueprint_id
    ]
    return {
        "blueprint": blueprint,
        "templates": templates,
    }


def _infer_interconnect(topology_class: str) -> str:
    topology = (topology_class or "").lower()
    if "nvswitch" in topology or "nvlink" in topology:
        return "nvlink"
    return "pcie5"


def default_tensor_parallel_degree_for_hardware(hardware_id: str) -> int:
    record = get_hardware_record(hardware_id)
    recommended = [int(v) for v in record.get("recommended_tp_values", []) if v]
    if recommended:
        return max(recommended)
    return int(record.get("gpu_count", 1))


def validate_catalog_selection(
    hardware_id: str,
    software_stack_id: str | None = None,
    deployment_profile_id: str | None = None,
) -> list[str]:
    record = get_hardware_record(hardware_id)
    warnings: list[str] = []

    if software_stack_id and software_stack_id not in record.get("software_stack_ids", []):
        warnings.append(
            f"Software stack '{software_stack_id}' is not listed as a preferred stack for '{hardware_id}'."
        )

    if deployment_profile_id and deployment_profile_id not in record.get("deployment_profile_ids", []):
        warnings.append(
            f"Deployment profile '{deployment_profile_id}' is not listed as a preferred mode for '{hardware_id}'."
        )

    return warnings


def resolve_hardware_profile(hardware_id: str) -> HardwareProfile:
    record = get_hardware_record(hardware_id)
    gpu = get_gpu_record(record["gpu_id"])

    notes = [record.get("notes", "").strip()]
    topology = record.get("topology_class")
    if topology:
        notes.append(f"Topology: {topology}.")
    if record.get("software_stack_ids"):
        notes.append(
            "Preferred stacks: " + ", ".join(record.get("software_stack_ids", [])) + "."
        )

    return HardwareProfile(
        name=record.get("display_name") or hardware_id,
        num_gpus=int(record.get("gpu_count", 1)),
        vram_per_gpu_gb=float(gpu.get("memory_gb", 0.0)),
        memory_bandwidth_gbps=float(gpu.get("memory_bandwidth_gbps") or 0.0),
        interconnect=_infer_interconnect(str(topology or "")),
        notes=" ".join(n for n in notes if n),
        catalog_id=hardware_id,
        vendor=record.get("vendor"),
        gpu_id=record.get("gpu_id"),
        topology_class=topology,
        software_stack_ids=list(record.get("software_stack_ids", [])),
        deployment_profile_ids=list(record.get("deployment_profile_ids", [])),
        source_urls=list(record.get("source_urls", [])),
    )


def get_workload_simulation_schema() -> dict[str, Any]:
    payload = _load_catalog("workload_simulation_schema")
    if not isinstance(payload, dict):
        raise ValueError("Workload simulation schema payload must be a JSON object.")
    return payload
