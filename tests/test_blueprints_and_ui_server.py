import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import threading
import time
import urllib.request
from unittest import TestCase

from src.catalog_loader import (
    get_blueprint_bundle,
    list_blueprint_records,
    list_blueprint_template_records,
)
from src.blueprint_adapter import build_workload_from_blueprint
from ui_server import UIServerHandler, ThreadingHTTPServer


class TestBlueprintCatalog(TestCase):
    def test_blueprint_records_load_from_new_structure(self):
        records = list_blueprint_records()
        self.assertGreaterEqual(len(records), 5)
        self.assertTrue(any(r["blueprint_id"] == "nvidia_rag_blueprint" for r in records))

    def test_blueprint_bundle_contains_templates(self):
        bundle = get_blueprint_bundle("nvidia_vss_warehouse_2d")
        self.assertEqual(bundle["blueprint"]["blueprint_id"], "nvidia_vss_warehouse_2d")
        self.assertGreaterEqual(len(bundle["templates"]), 1)
        self.assertEqual(bundle["templates"][0]["blueprint_id"], "nvidia_vss_warehouse_2d")

    def test_blueprint_templates_load_from_new_structure(self):
        templates = list_blueprint_template_records()
        self.assertGreaterEqual(len(templates), 5)
        self.assertTrue(any(t["template_id"] == "bp_template_rag" for t in templates))


class TestUIServerCatalogEndpoints(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), UIServerHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def _get_json(self, path: str) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_catalog_summary_endpoint(self):
        payload = self._get_json("/api/catalog/summary")
        self.assertTrue(payload["ok"])
        self.assertGreaterEqual(payload["counts"]["blueprints"], 5)
        self.assertGreaterEqual(payload["counts"]["hardware"], 5)

    def test_blueprint_detail_endpoint(self):
        payload = self._get_json("/api/catalog/blueprints/nvidia_rag_blueprint")
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["blueprint"]["blueprint_id"], "nvidia_rag_blueprint")
        self.assertGreaterEqual(len(payload["templates"]), 1)


class TestBlueprintAdapter(TestCase):
    def test_build_workload_from_blueprint_supports_role_overrides(self):
        spec = build_workload_from_blueprint(
            blueprint_id="nvidia_rag_blueprint",
            template_id="bp_template_rag",
            scenario_name="rag_hu",
            hardware_catalog_id="nvidia_dgx_h200_8gpu",
            software_stack_id="nvidia_vllm_cuda",
            deployment_profile_id="bare_metal_container",
            language_code="hu",
            language_share=0.9,
            model_overrides={"llm_role": "mistralai/Mistral-Small-3.1-24B-Instruct-2503"},
            mean_arrival_rate_per_sec=4.5,
            planning_profile="safe_24x7",
        )
        self.assertEqual(spec["workload_definition"]["workload_class"], "retrieval_augmented")
        self.assertEqual(spec["runtime_profile"]["runtime_family"], "vllm")
        stages = spec["workload_definition"]["pipeline"]["stages"]
        llm_stage = next(s for s in stages if s["model_binding"]["role_id"] == "llm_role")
        self.assertEqual(llm_stage["model_binding"]["override_model_id"], "mistralai/Mistral-Small-3.1-24B-Instruct-2503")
        self.assertEqual(spec["workload_definition"]["input_profile"]["work_item"]["language_mix"][0]["language"], "hu")
        self.assertEqual(spec["deployment_profile"]["operational_policy"]["planning_profile"], "safe_24x7")
        self.assertTrue(spec["deployment_profile"]["operational_policy"]["n_plus_one_enabled"])


class TestUIServerBlueprintEndpoints(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), UIServerHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def test_blueprint_roles_endpoint(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/catalog/blueprint-roles/nvidia_rag_blueprint") as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertTrue(any(r["role_id"] == "llm_role" for r in payload["records"]))

    def test_compose_blueprint_workload_endpoint(self):
        body = json.dumps({
            "blueprint_id": "nvidia_rag_blueprint",
            "template_id": "bp_template_rag",
            "scenario_name": "rag_blueprint_test",
            "hardware_catalog_id": "nvidia_dgx_h200_8gpu",
            "software_stack_id": "nvidia_vllm_cuda",
            "deployment_profile_id": "bare_metal_container",
            "language_code": "hu",
            "language_share": 0.8,
            "planning_profile": "high_throughput",
            "model_overrides": {"llm_role": "mistralai/Mistral-Small-3.1-24B-Instruct-2503"}
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/compose-blueprint-workload",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertIn("workload_definition:", payload["yaml"])
        self.assertIn("mistralai/Mistral-Small-3.1-24B-Instruct-2503", payload["yaml"])
        self.assertIn("planning_profile: high_throughput", payload["yaml"])
