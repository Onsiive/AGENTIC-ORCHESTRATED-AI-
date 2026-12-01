"""Tests use simulated responses only; no real Ollama model is required."""
import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from agents.local_llm_agent import LocalLLMAgent
from agents.llm_planner_agent import DEFAULT_AGENT_SLM_MODELS, LLMPlannerAgent
from agents.structured_output import (
    StructuredOutputError, request_json, PRECHECK_SCHEMA, CONTRIBUTION_SCHEMA,
)
from utils.human_readable_report import _print_next_steps


GOOD_PRECHECK = {"summary": "Review the supplied dataset structure.",
                 "risk_focus": [], "recommended_control": "Verify target visibility."}


class Replies:
    backend = "test"
    model_name = "simulated-model"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"raw": reply if isinstance(reply, str) else json.dumps(reply)}


class StrictSLMTests(unittest.TestCase):
    def test_default_specialist_models_match_supported_local_setup(self):
        self.assertEqual(DEFAULT_AGENT_SLM_MODELS, {
            "perception_agent": "qwen2.5-coder:1.5b",
            "preprocessing_agent": "qwen3:1.7b",
            "analysis_agent": "phi4-mini:latest",
            "optimization_recommendation_agent": "qwen3:4b",
        })

    def test_invalid_json_stops_without_canned_output(self):
        records = []
        model = Replies(["not JSON"] * 3)
        with self.assertRaisesRegex(StructuredOutputError, "no fallback used"):
            request_json(model, "precheck", PRECHECK_SCHEMA,
                         phase="test.precheck", on_attempt=records.append)
        self.assertEqual(len(model.calls), 3)
        self.assertEqual([r["status"] for r in records], ["failed"] * 3)
        self.assertEqual(records[0]["raw_response"], "not JSON")

    def test_empty_or_wrong_role_json_is_rejected(self):
        for response in ({}, {"agent": "analysis_agent", "reason": "Ready"},
                         {**GOOD_PRECHECK, "summary": "   "}):
            with self.subTest(response=response), self.assertRaises(StructuredOutputError):
                request_json(Replies([response]), "precheck", PRECHECK_SCHEMA,
                             phase="test", attempts=1)

    def test_retry_uses_actual_corrected_model_response(self):
        model = Replies([{}, GOOD_PRECHECK])
        parsed, attempts = request_json(model, "precheck", PRECHECK_SCHEMA, phase="test")
        self.assertEqual(parsed, GOOD_PRECHECK)
        self.assertEqual(attempts, 2)
        self.assertIn("failed validation", model.calls[1][0])
        self.assertGreater(model.calls[1][1]["max_tokens"], model.calls[0][1]["max_tokens"])

    def test_backend_failure_is_not_converted_to_success(self):
        with self.assertRaisesRegex(StructuredOutputError, "model not found"):
            request_json(Replies([RuntimeError("model not found")] * 3), "precheck",
                         PRECHECK_SCHEMA, phase="test")

    def test_contribution_requires_findings(self):
        incomplete = {"role_output": "Done", "final_contribution": "Done",
                      "decision_impact": "Ready", "risk_notes": [], "key_findings": []}
        with self.assertRaises(StructuredOutputError):
            request_json(Replies([incomplete]), "contribution", CONTRIBUTION_SCHEMA,
                         phase="test", attempts=1)

    def test_guidance_does_not_fall_back_to_static_or_baseline_actions(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _print_next_steps(pd.DataFrame({"Recommended_Action": ["BASELINE ACTION"]}), None)
        self.assertNotIn("BASELINE ACTION", out.getvalue())
        self.assertNotIn("MONITORING & EVALUASI", out.getvalue())
        self.assertIn("Panduan SLM tidak tersedia", out.getvalue())

    def make_planner(self):
        return LLMPlannerAgent("not-used.csv", ["x"], "target", "classification",
                               llm_agent=LocalLLMAgent("mock"))

    def test_all_recommendation_rows_are_refined_with_original_index_preserved(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), \
             patch.dict(os.environ, {"AGENT_SLM_BACKEND": "mock", "SLM_REWRITE_BATCH_SIZE": "5"}):
            planner = self.make_planner()
            rows = pd.DataFrame({"Recommended_Action": ["Baseline"] * 12,
                                 "Decision_Area": ["Targeting"] * 12,
                                 "Priority_Level": ["High"] * 12},
                                index=["duplicate"] * 12)
            refined, result = planner._refine_recommendations_with_slm(rows)
            self.assertEqual(result["rows_refined"], 12)
            self.assertEqual(refined.index.tolist(), rows.index.tolist())
            self.assertTrue((refined["Recommendation_Source"] == "Mock-test").all())
            self.assertEqual(rows["Recommended_Action"].unique().tolist(), ["Baseline"])
            self.assertEqual(len(planner.reporter.report_data["model_calls"]), 4)

    def test_duplicate_row_rewrite_rejected_and_baseline_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), \
             patch.dict(os.environ, {"AGENT_SLM_BACKEND": "mock", "SLM_MAX_ATTEMPTS": "1"}):
            planner = self.make_planner()
            bad = {"action_rewrites": [{"row_index": 0, "enhanced_action": "A"},
                                       {"row_index": 0, "enhanced_action": "B"}]}
            planner.agent_slms["optimization_recommendation_agent"] = Replies([bad])
            rows = pd.DataFrame({"Recommended_Action": ["Baseline1", "Baseline2"]})
            with self.assertRaisesRegex(StructuredOutputError, "exactly once"):
                planner._refine_recommendations_with_slm(rows)
            self.assertEqual(rows["Recommended_Action"].tolist(), ["Baseline1", "Baseline2"])
            self.assertIsNone(planner.recommendations)

    def test_precheck_failure_prevents_python_execution_and_saves_failed_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), \
             patch.dict(os.environ, {"AGENT_SLM_BACKEND": "mock", "SLM_MAX_ATTEMPTS": "1"}):
            planner = self.make_planner()
            planner.agent_slms["perception_agent"] = Replies([{}])
            with patch.dict(planner.agents["perception_agent"], {"execute": lambda: self.fail("executed")}):
                with self.assertRaises(StructuredOutputError):
                    planner.run_workflow_with_llm("Analyze campaigns")
            self.assertEqual(planner.reporter.report_data["workflow_status"], "failed")
            self.assertFalse(planner.agent_slm_contributions)
            self.assertTrue(list(Path("logs").glob("*.json")))

    def test_contribution_failure_does_not_count_as_completed_agent(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), \
             patch.dict(os.environ, {"AGENT_SLM_BACKEND": "mock", "SLM_MAX_ATTEMPTS": "1"}):
            planner = self.make_planner()
            planner.agent_slms["perception_agent"] = Replies([GOOD_PRECHECK, {}])
            with patch.dict(planner.agents["perception_agent"], {"execute": lambda: (True, "Data loaded")}):
                with self.assertRaises(StructuredOutputError):
                    planner.run_workflow_with_llm("Analyze campaigns")
            self.assertEqual(planner._latest_workflow_context["completed_steps"], [])
            self.assertEqual(planner.reporter.report_data["workflow_status"], "failed")

    def test_orchestrator_cannot_finish_early_or_use_deterministic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), \
             patch.dict(os.environ, {"AGENT_SLM_BACKEND": "mock"}):
            planner = self.make_planner()
            planner.llm_agent = Replies([{"agent": None, "finish": True, "reason": "done"}] * 3)
            with self.assertRaises(StructuredOutputError):
                planner.run_workflow_with_llm("Analyze campaigns")
            self.assertEqual(planner._fallback_count, 0)
            self.assertEqual(planner._llm_call_total, 3)

    def test_orchestrator_prompt_and_schema_require_current_next_agent(self):
        planner = self.make_planner()
        planner.raw_data = pd.DataFrame({"x": [1]})
        prompt = planner._build_workflow_prompt({
            "goal": "Analyze campaigns",
            "available_agents": list(planner.agents),
            "agent_capabilities": planner.agents,
            "current_step": 1,
            "completed_steps": [],
        })
        self.assertIn("MANDATORY NEXT AGENT: preprocessing_agent", prompt)
        planner.llm_agent = Replies([{
            "agent": "preprocessing_agent",
            "finish": False,
            "reason": "Preprocessing is required.",
        }])
        decision = planner._get_llm_decision(prompt)
        self.assertEqual(decision["agent"], "preprocessing_agent")
        schema = planner.llm_agent.calls[0][1]["json_schema"]
        self.assertEqual(schema["properties"]["agent"]["enum"], ["preprocessing_agent"])
        self.assertEqual(schema["properties"]["finish"]["enum"], [False])

    def test_ollama_http_uses_schema_and_parses_outer_nested_object(self):
        requests = []
        nested = {"action_rewrites": [{"row_index": 0, "enhanced_action": "Uji CTA"}]}
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                body = json.dumps({"response": json.dumps(nested), "done": True, "done_reason": "stop"}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {"OLLAMA_HOST": f"http://127.0.0.1:{server.server_port}"}):
                adapter = LocalLLMAgent("ollama", "qwen3:1.7b")
                result = adapter.generate("SPECIALIST_RECOMMENDATION_REFINEMENT", max_tokens=2048,
                                          json_schema=PRECHECK_SCHEMA)
            self.assertEqual(result["parsed"], nested)
            self.assertEqual(requests[0]["format"], PRECHECK_SCHEMA)
            self.assertFalse(requests[0]["stream"])
            self.assertFalse(requests[0]["think"])
            self.assertEqual(requests[0]["options"]["num_predict"], 2048)
            self.assertNotIn('"agent":"perception_agent"', requests[0]["prompt"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
