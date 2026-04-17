from __future__ import annotations

import copy
from typing import Any

import yaml

from .catalog_loader import (
    get_blueprint_bundle,
    get_deployment_profile_record,
    get_hardware_record,
    get_software_stack_record,
)

RESOURCE_PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "io_cpu_decode": {"stage_type": "preprocess", "resource_profile": {"primary_device": "cpu", "cpu_cores_per_work_item": 1.5, "service_time_model": {"mode": "linear", "base_ms": 10, "ms_per_input_unit": 0.05}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 8, "batch_timeout_ms": 20, "allow_mixed_lengths": True}},
    "cpu_decode_gpu_preprocess": {"stage_type": "preprocess", "resource_profile": {"primary_device": "hybrid", "cpu_cores_per_work_item": 1.2, "gpu_memory_gb_per_work_item": 0.12, "service_time_model": {"mode": "linear", "base_ms": 5, "ms_per_input_unit": 0.03}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 16, "batch_timeout_ms": 12, "allow_mixed_lengths": True}},
    "cpu_gpu_mixed": {"stage_type": "aggregation", "resource_profile": {"primary_device": "hybrid", "cpu_cores_per_work_item": 1.0, "gpu_memory_gb_per_work_item": 0.08, "service_time_model": {"mode": "linear", "base_ms": 7, "ms_per_input_unit": 0.02}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 16, "batch_timeout_ms": 10, "allow_mixed_lengths": True}},
    "gpu_embedding_batchable": {"stage_type": "embedding", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.12, "service_time_model": {"mode": "linear", "base_ms": 5, "ms_per_input_unit": 0.003}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 32, "batch_timeout_ms": 8, "allow_mixed_lengths": True}},
    "gpu_rerank_batchable": {"stage_type": "rerank", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.22, "service_time_model": {"mode": "linear", "base_ms": 10, "ms_per_input_unit": 0.002}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 16, "batch_timeout_ms": 10, "allow_mixed_lengths": True}},
    "gpu_parse_bursty": {"stage_type": "ocr", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.4, "service_time_model": {"mode": "linear", "base_ms": 18, "ms_per_input_unit": 0.006}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 8, "batch_timeout_ms": 25, "allow_mixed_lengths": True}},
    "gpu_vlm_optional": {"stage_type": "encoder", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 1.0, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "default_vlm_stage"}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 8, "batch_timeout_ms": 20, "allow_mixed_lengths": True}},
    "gpu_vlm_batchable": {"stage_type": "encoder", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.8, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "default_vlm_stage"}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 12, "batch_timeout_ms": 15, "allow_mixed_lengths": True}},
    "gpu_vlm_bursty": {"stage_type": "encoder", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 1.4, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "default_vlm_stage"}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 6, "batch_timeout_ms": 30, "allow_mixed_lengths": True}},
    "gpu_vision_realtime": {"stage_type": "detector", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.3, "service_time_model": {"mode": "linear", "base_ms": 14, "ms_per_input_unit": 0.02}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 8, "batch_timeout_ms": 6, "allow_mixed_lengths": False}},
    "gpu_multicam_heavy": {"stage_type": "detector", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.9, "service_time_model": {"mode": "linear", "base_ms": 30, "ms_per_input_unit": 0.04}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 4, "batch_timeout_ms": 8, "allow_mixed_lengths": False}},
    "gpu_or_cpu_retrieval_optional": {"stage_type": "retrieval", "resource_profile": {"primary_device": "hybrid", "cpu_cores_per_work_item": 0.7, "gpu_memory_gb_per_work_item": 0.1, "service_time_model": {"mode": "linear", "base_ms": 8, "ms_per_input_unit": 0.002}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 24, "batch_timeout_ms": 10, "allow_mixed_lengths": True}},
    "gpu_llm_prefill_decode": {"stage_type": "generator", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 1.8, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "default_llm_stage"}}, "batching_profile": {"batching_mode": "continuous", "max_batch_size": 64, "batch_timeout_ms": 15, "max_batched_tokens": 32768, "allow_mixed_lengths": True}},
    "gpu_llm_interactive": {"stage_type": "generator", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 1.2, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "interactive_llm_stage"}}, "batching_profile": {"batching_mode": "continuous", "max_batch_size": 24, "batch_timeout_ms": 10, "max_batched_tokens": 12288, "allow_mixed_lengths": True}},
    "gpu_llm_bursty": {"stage_type": "generator", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 1.4, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "default_llm_stage"}}, "batching_profile": {"batching_mode": "inflight", "max_batch_size": 32, "batch_timeout_ms": 25, "max_batched_tokens": 16384, "allow_mixed_lengths": True}},
    "gpu_llm_long_context": {"stage_type": "generator", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 2.4, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "long_context_llm_stage"}}, "batching_profile": {"batching_mode": "continuous", "max_batch_size": 8, "batch_timeout_ms": 20, "max_batched_tokens": 65536, "allow_mixed_lengths": True}},
    "gpu_llm_optional": {"stage_type": "generator", "resource_profile": {"primary_device": "gpu", "gpu_memory_gb_per_work_item": 0.8, "service_time_model": {"mode": "reference_scaled", "reference_profile_id": "interactive_llm_stage"}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 8, "batch_timeout_ms": 25, "allow_mixed_lengths": True}},
    "componentized_rag_optional": {"stage_type": "retrieval", "resource_profile": {"primary_device": "hybrid", "cpu_cores_per_work_item": 0.9, "gpu_memory_gb_per_work_item": 0.35, "service_time_model": {"mode": "linear", "base_ms": 15, "ms_per_input_unit": 0.004, "ms_per_output_unit": 0.001}}, "batching_profile": {"batching_mode": "dynamic", "max_batch_size": 16, "batch_timeout_ms": 18, "allow_mixed_lengths": True}},
}

ROLE_DEFAULTS: dict[str, dict[str, Any]] = {
    "llm_role": {"default_model_id": "Qwen/Qwen2.5-32B-Instruct", "override_model_id": "mistralai/Mistral-Small-3.1-24B-Instruct-2503", "model_source": "huggingface", "language_sensitive": True},
    "orchestrator_llm_role": {"default_model_id": "Qwen/Qwen2.5-32B-Instruct", "override_model_id": "mistralai/Mistral-Small-3.1-24B-Instruct-2503", "model_source": "huggingface", "language_sensitive": True},
    "deep_research_role": {"default_model_id": "Qwen/Qwen2.5-72B-Instruct", "override_model_id": "Qwen/Qwen2.5-32B-Instruct", "model_source": "huggingface", "language_sensitive": True},
    "shallow_research_role": {"default_model_id": "Qwen/Qwen2.5-14B-Instruct", "override_model_id": "mistralai/Mistral-7B-Instruct-v0.3", "model_source": "huggingface", "language_sensitive": True},
    "embedding_role": {"default_model_id": "nvidia/nv-embedqa-e5-v5", "override_model_id": "intfloat/multilingual-e5-large", "model_source": "huggingface", "language_sensitive": True},
    "reranker_role": {"default_model_id": "nvidia/llama-3.2-nv-rerankqa-1b-v2", "override_model_id": "BAAI/bge-reranker-v2-m3", "model_source": "huggingface", "language_sensitive": True},
    "vlm_role": {"default_model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "override_model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "model_source": "huggingface", "language_sensitive": True},
    "detector_role": {"default_model_id": "nvidia/visual-detector-reference", "override_model_id": "nvidia/visual-detector-reference", "model_source": "catalog_seed", "language_sensitive": False},
    "tracking_role": {"default_model_id": "nvidia/tracking-analytics-reference", "override_model_id": "nvidia/tracking-analytics-reference", "model_source": "catalog_seed", "language_sensitive": False},
    "reporting_role": {"default_model_id": "Qwen/Qwen2.5-14B-Instruct", "override_model_id": "mistralai/Mistral-7B-Instruct-v0.3", "model_source": "huggingface", "language_sensitive": True},
    "event_reasoning_role": {"default_model_id": "Qwen/Qwen2.5-14B-Instruct", "override_model_id": "mistralai/Mistral-7B-Instruct-v0.3", "model_source": "huggingface", "language_sensitive": True},
    "rag_role": {"default_model_id": "nvidia/rag-service-reference", "override_model_id": "nvidia/rag-service-reference", "model_source": "catalog_seed", "language_sensitive": True},
    "parse_role": {"default_model_id": "nvidia/parse-service-reference", "override_model_id": "nvidia/parse-service-reference", "model_source": "catalog_seed", "language_sensitive": False},
    "multicam_perception_role": {"default_model_id": "nvidia/sparse4d-reference", "override_model_id": "nvidia/sparse4d-reference", "model_source": "catalog_seed", "language_sensitive": False},
    "video_io_role": {"default_model_id": "VIOS", "override_model_id": "VIOS", "model_source": "service", "language_sensitive": False},
    "retrieval_role": {"default_model_id": "nvidia/rag-service-reference", "override_model_id": "intfloat/multilingual-e5-large", "model_source": "mixed", "language_sensitive": True},
}

FAMILY_DEFAULTS: dict[str, dict[str, Any]] = {
    "enterprise_rag": {"workload_class": "retrieval_augmented", "unit_type": "request", "modalities": ["text"], "arrival_mode": "bursty_poisson", "mean_arrival_rate_per_sec": 3.0, "size_distribution": {"distribution": "lognormal", "p50": 1800, "p95": 12000}, "complexity_distribution": {"distribution": "triangular", "mean": 1.0, "stddev": 0.25, "p95": 1.5}, "sla": {"latency_target_ms_p95": 2200, "throughput_target_per_sec": 2.5, "deadline_per_item_ms": 4000, "availability_target": 0.999, "max_drop_rate": 0.01, "max_queue_wait_ms": 800}},
    "agentic_research": {"workload_class": "multistage_agentic", "unit_type": "agent_task", "modalities": ["text"], "arrival_mode": "bursty_poisson", "mean_arrival_rate_per_sec": 0.6, "size_distribution": {"distribution": "lognormal", "p50": 6000, "p95": 48000}, "complexity_distribution": {"distribution": "triangular", "mean": 1.4, "stddev": 0.35, "p95": 2.2}, "sla": {"latency_target_ms_p95": 180000, "throughput_target_per_sec": 0.4, "deadline_per_item_ms": 300000, "availability_target": 0.995, "max_drop_rate": 0.03, "max_queue_wait_ms": 15000}},
    "multimodal_video_summary": {"workload_class": "vision_processing", "unit_type": "video_chunk", "modalities": ["video", "text"], "arrival_mode": "scheduled_batch", "mean_arrival_rate_per_sec": 0.08, "size_distribution": {"distribution": "lognormal", "p50": 4000, "p95": 20000}, "complexity_distribution": {"distribution": "triangular", "mean": 1.2, "stddev": 0.3, "p95": 1.8}, "sla": {"latency_target_ms_p95": 45000, "throughput_target_per_sec": 0.05, "deadline_per_item_ms": 90000, "availability_target": 0.99, "max_drop_rate": 0.05, "max_queue_wait_ms": 5000}},
    "streaming_video_detection": {"workload_class": "stream_processing", "unit_type": "image", "modalities": ["video"], "arrival_mode": "streaming_fixed_rate", "mean_arrival_rate_per_sec": 12.0, "size_distribution": {"distribution": "fixed", "value": 1.0}, "complexity_distribution": {"distribution": "triangular", "mean": 1.0, "stddev": 0.2, "p95": 1.4}, "sla": {"latency_target_ms_p95": 250, "throughput_target_per_sec": 10.0, "deadline_per_item_ms": 800, "availability_target": 0.999, "max_drop_rate": 0.01, "max_queue_wait_ms": 120}},
    "agentic_video_analytics": {"workload_class": "multistage_agentic", "unit_type": "event", "modalities": ["video", "text"], "arrival_mode": "bursty_poisson", "mean_arrival_rate_per_sec": 1.2, "size_distribution": {"distribution": "lognormal", "p50": 900, "p95": 8000}, "complexity_distribution": {"distribution": "triangular", "mean": 1.1, "stddev": 0.25, "p95": 1.7}, "sla": {"latency_target_ms_p95": 3500, "throughput_target_per_sec": 0.9, "deadline_per_item_ms": 7000, "availability_target": 0.999, "max_drop_rate": 0.02, "max_queue_wait_ms": 1000}},
    "multi_camera_3d_video_analytics": {"workload_class": "stream_processing", "unit_type": "image", "modalities": ["video"], "arrival_mode": "streaming_fixed_rate", "mean_arrival_rate_per_sec": 4.0, "size_distribution": {"distribution": "fixed", "value": 1.2}, "complexity_distribution": {"distribution": "triangular", "mean": 1.4, "stddev": 0.3, "p95": 2.0}, "sla": {"latency_target_ms_p95": 600, "throughput_target_per_sec": 3.5, "deadline_per_item_ms": 1500, "availability_target": 0.999, "max_drop_rate": 0.02, "max_queue_wait_ms": 180}},
}

RUNTIME_PRESETS: dict[str, dict[str, Any]] = {
    "vllm": {"runtime_family": "vllm", "scheduler_model": {"mode": "vllm_continuous_batching", "chunked_prefill": True, "decode_priority": True, "max_num_batched_tokens": 32768, "max_num_seqs": 64, "prefix_cache_enabled": True, "prefix_cache_hit_rate": 0.25, "preemption_penalty_ms": 12, "speculative_decode_enabled": False}, "runtime_penalties": {"small_batch_efficiency_penalty": 1.08, "mixed_length_batch_penalty": 1.06, "queue_timeout_penalty": 1.03}},
    "tensorrt_llm": {"runtime_family": "tensorrt_llm", "scheduler_model": {"mode": "trtllm_inflight_batching", "inflight_batching": True, "chunked_context": True, "scheduler_policy": "MAX_UTILIZATION", "speculative_decode_enabled": False, "max_num_batched_tokens": 32768}, "runtime_penalties": {"small_batch_efficiency_penalty": 1.05, "mixed_length_batch_penalty": 1.04, "queue_timeout_penalty": 1.02}},
    "triton": {"runtime_family": "triton", "scheduler_model": {"mode": "triton_dynamic_batching", "max_queue_delay_microseconds": 8000, "preferred_batch_sizes": [1, 2, 4, 8, 16], "priority_levels": 2, "preserve_ordering": False}, "runtime_penalties": {"small_batch_efficiency_penalty": 1.12, "mixed_length_batch_penalty": 1.08, "queue_timeout_penalty": 1.05}},
}


PLANNING_PROFILES: dict[str, dict[str, Any]] = {
    "baseline": {
        "reserved_capacity_fraction": 0.08,
        "target_max_gpu_utilization": 0.82,
        "target_max_cpu_utilization": 0.80,
        "n_plus_one_enabled": False,
        "throughput_tuning_bias": 1.0,
    },
    "safe_24x7": {
        "reserved_capacity_fraction": 0.20,
        "target_max_gpu_utilization": 0.70,
        "target_max_cpu_utilization": 0.72,
        "n_plus_one_enabled": True,
        "throughput_tuning_bias": 0.9,
    },
    "high_throughput": {
        "reserved_capacity_fraction": 0.03,
        "target_max_gpu_utilization": 0.90,
        "target_max_cpu_utilization": 0.88,
        "n_plus_one_enabled": False,
        "throughput_tuning_bias": 1.08,
    },
}


def list_bindable_roles(blueprint_id: str) -> list[dict[str, Any]]:
    return copy.deepcopy(get_blueprint_bundle(blueprint_id)["blueprint"].get("pipeline_roles", []))


def build_workload_from_blueprint(*, blueprint_id: str, template_id: str, scenario_name: str, hardware_catalog_id: str, software_stack_id: str, deployment_profile_id: str, language_code: str = "hu", language_share: float = 0.8, model_overrides: dict[str, str] | None = None, mean_arrival_rate_per_sec: float | None = None, sla_latency_p95_ms: float | None = None, monte_carlo_trials: int = 40, time_horizon_sec: int = 300, planning_profile: str = "baseline") -> dict[str, Any]:
    model_overrides = model_overrides or {}
    bundle = get_blueprint_bundle(blueprint_id)
    blueprint = bundle["blueprint"]
    template = next((t for t in bundle["templates"] if t.get("template_id") == template_id), None)
    if template is None:
        raise KeyError(f"Template not found in blueprint bundle: {template_id}")
    hardware = get_hardware_record(hardware_catalog_id)
    stack = get_software_stack_record(software_stack_id)
    deployment_seed = get_deployment_profile_record(deployment_profile_id)
    family_defaults = copy.deepcopy(FAMILY_DEFAULTS.get(template.get("workload_family"), FAMILY_DEFAULTS["enterprise_rag"]))
    workload = {
        "workload_id": _slug(template_id),
        "workload_class": family_defaults["workload_class"],
        "input_profile": {
            "arrival_pattern": {"mode": family_defaults["arrival_mode"], "mean_arrival_rate_per_sec": float(mean_arrival_rate_per_sec or family_defaults["mean_arrival_rate_per_sec"]), "burst_multiplier_p95": 2.0, "business_cycle": {"enabled": True, "daily_peak_multiplier": 1.5, "weekly_peak_multiplier": 1.15}},
            "work_item": {"unit_type": family_defaults["unit_type"], "modalities": family_defaults["modalities"], "size_distribution": family_defaults["size_distribution"], "complexity_distribution": family_defaults["complexity_distribution"], "language_mix": [{"language": language_code, "share": float(language_share)}, {"language": "en", "share": float(max(0.0, 1.0 - float(language_share)))}]},
        },
        "pipeline": {"topology": "linear", "stages": [_build_stage(s, model_overrides, language_code) for s in template.get("stages", [])]},
        "sla_policy": copy.deepcopy(family_defaults["sla"]),
    }
    if sla_latency_p95_ms is not None:
        workload["sla_policy"]["latency_target_ms_p95"] = float(sla_latency_p95_ms)
    deployment_profile = _build_deployment_profile(hardware, software_stack_id, deployment_seed, planning_profile=planning_profile)
    runtime_profile = _build_runtime_profile(stack, template)
    if planning_profile == "high_throughput":
        runtime_profile["runtime_penalties"]["small_batch_efficiency_penalty"] *= 0.96
    elif planning_profile == "safe_24x7":
        runtime_profile["runtime_penalties"]["queue_timeout_penalty"] *= 1.02
    return {
        "schema_version": "1.0",
        "name": scenario_name,
        "description": f"Blueprint-alapú workload szimuláció: {blueprint.get('name')} / {template.get('template_id')}",
        "metadata": {"source_blueprint_id": blueprint_id, "source_template_id": template_id, "blueprint_name": blueprint.get("name"), "reference_perf_anchor": template.get("reference_perf_anchor"), "supports_model_substitution": blueprint.get("supports_model_substitution", False), "visualization_defaults": template.get("visualization_defaults", {}), "planning_profile": planning_profile},
        "workload_definition": workload,
        "runtime_profile": runtime_profile,
        "deployment_profile": deployment_profile,
        "simulation_profile": {"monte_carlo_trials": int(monte_carlo_trials), "warmup_sec": 30, "time_horizon_sec": int(time_horizon_sec), "time_step_ms": 10, "random_variables": [{"name": "arrival_noise", "applies_to": "input", "distribution": "lognormal", "parameters": {"mean": 0, "sigma": 0.22}, "target_path": "workload_definition.input_profile.arrival_pattern.mean_arrival_rate_per_sec"}, {"name": "size_noise", "applies_to": "input", "distribution": "lognormal", "parameters": {"sigma": 0.30}, "target_path": "workload_definition.input_profile.work_item.size_distribution"}, {"name": "runtime_jitter", "applies_to": "deployment", "distribution": "normal", "parameters": {"mean": deployment_profile["overhead_model"]["latency_jitter_stddev_ms"], "stddev": max(1.0, deployment_profile["overhead_model"]["latency_jitter_stddev_ms"] * 0.25)}, "target_path": "deployment_profile.overhead_model.latency_jitter_stddev_ms"}]},
    }


def build_blueprint_workload_yaml(**kwargs: Any) -> str:
    return yaml.safe_dump(build_workload_from_blueprint(**kwargs), sort_keys=False, allow_unicode=True)


def _build_runtime_profile(stack: dict[str, Any], template: dict[str, Any]) -> dict[str, Any]:
    family = str(stack.get("runtime_family") or stack.get("framework") or "vllm").lower()
    if "trt" in family or "tensorrt" in family:
        preset = copy.deepcopy(RUNTIME_PRESETS["tensorrt_llm"])
    elif "triton" in family:
        preset = copy.deepcopy(RUNTIME_PRESETS["triton"])
    else:
        preset = copy.deepcopy(RUNTIME_PRESETS["vllm"])
    batching_mode = str(template.get("batching_mode", ""))
    if "interactive" in batching_mode:
        preset["scheduler_model"]["max_num_batched_tokens"] = min(16384, int(preset["scheduler_model"].get("max_num_batched_tokens", 16384)))
    if "asynchronous" in batching_mode:
        preset["runtime_penalties"]["queue_timeout_penalty"] = 1.06
    preset["runtime_id"] = f"{preset['runtime_family']}_{_slug(template.get('template_id', 'template'))}"
    return preset


def _build_deployment_profile(hardware: dict[str, Any], software_stack_id: str, deployment_seed: dict[str, Any], *, planning_profile: str = "baseline") -> dict[str, Any]:
    mode = str(deployment_seed.get("mode") or deployment_seed.get("id") or "bare_metal")
    throughput_hint = float(deployment_seed.get("throughput_adjustment_hint") or 1.0)
    is_virtualized = bool(deployment_seed.get("is_virtualized", False))
    gpu_partitioning = str(deployment_seed.get("gpu_partitioning") or "none")
    latency_jitter = 4.0 + (8.0 if is_virtualized else 0.0) + (10.0 if "time" in gpu_partitioning else 4.0 if "mig" in gpu_partitioning else 0.0)
    throughput_penalty = max(0.5, 1.0 / throughput_hint) if throughput_hint > 0 else 1.0
    if "time" in gpu_partitioning:
        throughput_penalty *= 1.18
    elif "mig" in gpu_partitioning:
        throughput_penalty *= 1.08
    planning = copy.deepcopy(PLANNING_PROFILES.get(planning_profile, PLANNING_PROFILES["baseline"]))
    return {"deployment_id": deployment_seed.get("id", mode), "execution_mode": mode, "hardware_binding": {"hardware_catalog_id": hardware["id"], "gpu_count": int(hardware.get("gpu_count", 1)), "tp_size": max(1, min(int(hardware.get("gpu_count", 1)), max((hardware.get("recommended_tp_values") or [1])))), "software_stack_id": software_stack_id}, "partitioning": {"mode": gpu_partitioning, "mig_profile": deployment_seed.get("default_mig_profile"), "isolation_level": "hard" if "mig" in gpu_partitioning or not is_virtualized else "soft"}, "overhead_model": {"static_latency_overhead_ms": 4.0 if is_virtualized else 0.0, "throughput_penalty_factor": throughput_penalty / max(0.5, planning.get("throughput_tuning_bias", 1.0)), "latency_jitter_stddev_ms": latency_jitter}, "availability": {"reserved_capacity_percent": round(planning.get("reserved_capacity_fraction", 0.08) * 100), "n_plus_one_enabled": bool(planning.get("n_plus_one_enabled", False)), "max_safe_gpu_utilization": planning.get("target_max_gpu_utilization", 0.82)}, "operational_policy": {"planning_profile": planning_profile, "reserved_capacity_fraction": planning.get("reserved_capacity_fraction", 0.08), "target_max_gpu_utilization": planning.get("target_max_gpu_utilization", 0.82), "target_max_cpu_utilization": planning.get("target_max_cpu_utilization", 0.80), "n_plus_one_enabled": bool(planning.get("n_plus_one_enabled", False))}}


def _build_stage(stage_seed: dict[str, Any], model_overrides: dict[str, str], language_code: str) -> dict[str, Any]:
    preset = copy.deepcopy(RESOURCE_PROFILE_PRESETS.get(stage_seed.get("resource_profile"), RESOURCE_PROFILE_PRESETS["gpu_llm_prefill_decode"]))
    role_id = str(stage_seed.get("role_id") or stage_seed.get("stage_id"))
    role_defaults = copy.deepcopy(ROLE_DEFAULTS.get(role_id, {"default_model_id": f"reference/{role_id}", "override_model_id": f"reference/{role_id}", "model_source": "catalog_seed", "language_sensitive": False}))
    stage = {"stage_id": stage_seed.get("stage_id"), "display_name": str(stage_seed.get("stage_id", "stage")).replace("_", " ").title(), "stage_type": preset["stage_type"], "language_sensitive": bool(role_defaults.get("language_sensitive", False)), "model_binding": {"role_id": role_id, "default_model_id": role_defaults.get("default_model_id"), "override_model_id": model_overrides.get(role_id) or role_defaults.get("override_model_id"), "model_source": role_defaults.get("model_source", "huggingface")}, "resource_profile": preset["resource_profile"], "batching_profile": preset["batching_profile"]}
    if stage["stage_type"] in {"generator", "decoder"}:
        stage["failure_policy"] = {"retry_on_failure": False, "drop_on_overload": True}
    if stage_seed.get("stage_id", "").startswith("optional_"):
        stage["optional"] = True
    if stage["language_sensitive"] and language_code.lower().startswith("hu"):
        stage["model_binding"]["requires_manual_validation"] = True
    return stage


def _slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")
