"""
Local LLM adapter for the MAS framework.

Supports:
- mock backend for testing
- transformers backend
- ollama backend

This version is adjusted for:
- Windows UTF-8 subprocess handling
- Ollama HTTP JSON schema requests without transport fallback
- cleaner JSON extraction
- local LLM structured output support
"""

from typing import Optional, Dict, Any
import json
import logging
import re
import os
import urllib.request
import urllib.error

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] - %(message)s'
)


class LocalLLMAgent:
    def __init__(
        self,
        backend: str = 'mock',
        model_name: Optional[str] = None
    ):
        """
        backend:
            one of 'mock', 'transformers', 'ollama'

        model_name:
            local model identifier.
            Example for Ollama:
                llama3:8b
                qwen3:4b
                phi3
        """

        self.backend = backend
        self.model_name = model_name

        logging.info(
            f"Initializing LocalLLMAgent "
            f"with backend={backend}, model_name={model_name}"
        )

        if backend == 'transformers':
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(model_name)

            except Exception as e:
                raise RuntimeError(
                    f"Failed to initialize transformers backend: {e}"
                )

        elif backend == 'ollama':
            # One explicit transport: Ollama's local HTTP API, no CLI/client fallback.
            if not model_name:
                raise ValueError("An Ollama model name is required")
            host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
            if "://" not in host:
                host = "http://" + host
            self.ollama_host = host.rstrip("/")
            self.ollama_timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
            if self.ollama_timeout <= 0:
                raise ValueError("OLLAMA_TIMEOUT_SECONDS must be positive")
            logging.info("Using Ollama HTTP API at %s", self.ollama_host)

        elif backend == 'mock':
            logging.info(
                "Using mock backend - useful for testing without a model."
            )

        else:
            raise ValueError(
                "Unsupported backend for LocalLLMAgent. "
                "Choose 'mock', 'transformers', or 'ollama'."
            )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generate a response for the given prompt.

        Returns dictionary:
            {
                'raw': raw_text,
                'agent': parsed workflow agent if available,
                'tool': parsed legacy capability if available,
                'reason': parsed reason if available,
                'parsed': parsed JSON if available
            }
        """

        if self.backend == 'mock':
            return self._generate_mock(prompt)

        if self.backend == 'transformers':
            return self._generate_transformers(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature
            )

        if self.backend == 'ollama':
            return self._generate_ollama(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_schema=json_schema
            )

        raise RuntimeError(
            f"Unsupported backend: {self.backend}"
        )

    # =========================================================
    # MOCK BACKEND
    # =========================================================
    def _generate_mock(
        self,
        prompt: str
    ) -> Dict[str, Any]:

        lower = prompt.lower()

        if "specialist_next_steps" in lower:
            context = json.loads(prompt.split("CONTEXT:", 1)[1].split("\n\nReturn ONLY", 1)[0])
            actions = context["slm_recommendations"]
            resp = {
                "strategy_summary": "Mock strategy for testing only.",
                "governance_note": "Mock: review recommendations before execution.",
                "next_steps": [{"title": "Mock campaign actions", "timeframe": "Mock review window",
                                "actions": [row["Recommended_Action"] for row in actions[:3]]}]
            }
            return {"raw": json.dumps(resp), "parsed": resp}

        if "specialist_recommendation_refinement" in lower:
            original_actions = []
            try:
                marker = "CONTEXT:"
                context_start = prompt.find(marker)
                context_end = prompt.find("\n\nReturn ONLY", context_start)

                if context_start >= 0 and context_end > context_start:
                    payload_text = prompt[
                        context_start + len(marker):context_end
                    ].strip()
                    payload = json.loads(payload_text)
                    original_actions = (
                        payload.get("baseline_recommendations", [])
                        if isinstance(payload, dict) else []
                    )
            except Exception:
                original_actions = []

            rewrites = []
            for item in original_actions:
                if not isinstance(item, dict):
                    continue

                original = item.get("Recommended_Action", "")
                area = item.get("Decision_Area", "")
                priority = item.get("Priority_Level", "")
                channel = item.get("CampaignChannel", "campaign")
                engagement = item.get("Engagement_Status", "performance signals")
                timeframe = item.get("Timeframe", "the next review window")

                enhanced = (
                    f"Prioritas {priority.lower()} untuk kanal {channel}: "
                    f"sesuaikan rencana {area.lower()} berdasarkan sinyal "
                    f"{engagement}, lalu validasi hasil dalam {timeframe}."
                )

                rewrites.append({
                    "row_index": item.get("row_index"),
                    "decision_area": area,
                    "priority_level": priority,
                    "original_action": original,
                    "enhanced_action": enhanced
                })

            resp = {"action_rewrites": [
                {"row_index": item["row_index"], "enhanced_action": item["enhanced_action"]}
                for item in rewrites
            ]}

            return {
                'raw': json.dumps(resp),
                'agent': 'optimization_recommendation_agent',
                'tool': None,
                'reason': '',
                'parsed': resp
            }

        if "specialist_agent_output_contribution" in lower:
            agent_name = "specialist_agent"
            explicit_agent = re.search(
                r'"agent"\s*:\s*"(perception_agent|preprocessing_agent|analysis_agent|optimization_recommendation_agent)"',
                prompt
            )

            if explicit_agent:
                agent_name = explicit_agent.group(1)

            role_outputs = {
                "perception_agent": "Dataset structure and target readiness were validated before downstream processing.",
                "preprocessing_agent": "The raw campaign fields were transformed into model-ready features with data-quality controls.",
                "analysis_agent": "The model benchmark and feature drivers were interpreted for conversion prediction.",
                "optimization_recommendation_agent": "The prediction results were converted into governed marketing actions and HITL-ready priorities.",
            }

            resp = {
                "role_output": role_outputs.get(
                    agent_name,
                    "Specialist agent produced a stage contribution."
                ),
                "key_findings": [
                    "stage output is available",
                    "agent reasoning is recorded"
                ],
                "decision_impact": (
                    "This contribution is included in the final report and "
                    "audit trail."
                ),
                "risk_notes": [
                    "Use deterministic metrics as evidence",
                    "Keep HITL review for final marketing decisions"
                ],
                "final_contribution": role_outputs.get(
                    agent_name,
                    "Specialist agent produced a stage contribution."
                )
            }

            return {
                'raw': json.dumps(resp),
                'agent': agent_name,
                'tool': None,
                'reason': resp.get('final_contribution'),
                'parsed': resp
            }

        if "specialist_agent_precheck" in lower:
            agent_name = "specialist_agent"
            explicit_agent = re.search(
                r'"agent"\s*:\s*"(perception_agent|preprocessing_agent|analysis_agent|optimization_recommendation_agent)"',
                prompt
            )

            if explicit_agent:
                agent_name = explicit_agent.group(1)

            else:
                for candidate in [
                    "perception_agent",
                    "preprocessing_agent",
                    "analysis_agent",
                    "optimization_recommendation_agent"
                ]:
                    if candidate in lower:
                        agent_name = candidate
                        break

            resp = {
                "summary": f"{agent_name} SLM precheck completed.",
                "risk_focus": [
                    "data validity",
                    "workflow precondition"
                ],
                "recommended_control": (
                    "Proceed with the deterministic agent action and record "
                    "the result for audit."
                )
            }

            return {
                'raw': json.dumps(resp),
                'agent': agent_name,
                'tool': None,
                'reason': resp.get('summary'),
                'parsed': resp
            }

        step_match = re.search(
            r'current step:\s*(\d+)',
            lower
        )

        if step_match:
            step_num = int(step_match.group(1))

            if step_num == 1:
                resp = {
                    'agent': 'perception_agent',
                    'tool': 'load_and_inspect_data',
                    'reason': 'Starting workflow by loading the dataset.',
                    'finish': False
                }

            elif step_num == 2:
                resp = {
                    'agent': 'preprocessing_agent',
                    'tool': 'preprocess_data',
                    'reason': 'Dataset has been loaded and must be preprocessed before analysis.',
                    'finish': False
                }

            elif step_num == 3:
                resp = {
                    'agent': 'analysis_agent',
                    'tool': 'analyze_data',
                    'reason': 'Preprocessed data is ready for model analysis.',
                    'finish': False
                }

            elif step_num == 4:
                resp = {
                    'agent': 'optimization_recommendation_agent',
                    'tool': 'generate_recommendations',
                    'reason': 'Model analysis is complete and recommendations are needed.',
                    'finish': False
                }

            else:
                resp = {
                    'agent': None,
                    'tool': None,
                    'reason': 'Workflow complete.',
                    'finish': True
                }

        else:
            resp = {
                'agent': 'perception_agent',
                'tool': 'load_and_inspect_data',
                'reason': 'Starting workflow by loading data.',
                'finish': False
            }

        return {
            'raw': json.dumps(resp),
            'agent': resp.get('agent'),
            'tool': resp.get('tool'),
            'reason': resp.get('reason'),
            'parsed': resp
        }

    # =========================================================
    # TRANSFORMERS BACKEND
    # =========================================================
    def _generate_transformers(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2
    ) -> Dict[str, Any]:

        input_ids = self.tokenizer(
            prompt,
            return_tensors='pt'
        ).input_ids

        outputs = self.model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature
        )

        text = self.tokenizer.decode(
            outputs[0][input_ids.shape[1]:],
            skip_special_tokens=True
        )

        parsed = self._extract_json_from_text(text)

        if parsed:
            return {
                'raw': text,
                'agent': parsed.get('agent'),
                'tool': parsed.get('tool'),
                'reason': parsed.get('reason'),
                'parsed': parsed
            }

        return {
            'raw': text,
            'agent': None,
            'tool': None,
            'reason': '',
            'parsed': None
        }

    # =========================================================
    # OLLAMA BACKEND
    # =========================================================
    def _generate_ollama(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        payload = {
            "model": self.model_name,
            "prompt": self._add_json_instruction(prompt),
            "stream": False,
            "format": json_schema if json_schema is not None else "json",
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        # Qwen3 supports disabling thinking. Do not send this option to models
        # which do not support it (Qwen2.5 / Phi4).
        if self.model_name.split(":")[0].lower().startswith("qwen3"):
            payload["think"] = False
        request = urllib.request.Request(
            self.ollama_host + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            # Local inference must not accidentally go through an HTTP proxy.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.ollama_timeout) as result:
                response = json.load(result)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.ollama_host}: {exc}. "
                "Start Ollama and verify the configured model with ollama list."
            ) from exc
        if not isinstance(response, dict) or response.get("error"):
            raise RuntimeError(f"Invalid Ollama API response: {response}")
        text = response.get("response")
        if not isinstance(text, str):
            raise RuntimeError("Ollama API did not return a response text field")
        # Keep exact model text for auditing; schema users parse this whole text.
        parsed = self._extract_json_from_text(text)
        return {
            "raw": text, "parsed": parsed,
            "agent": parsed.get("agent") if parsed else None,
            "tool": parsed.get("tool") if parsed else None,
            "reason": parsed.get("reason", "") if parsed else "",
            "generation": {key: response.get(key) for key in
                           ("model", "done", "done_reason", "eval_count")},
        }

    # =========================================================
    # PROMPT / OUTPUT HELPERS
    # =========================================================
    def _add_json_instruction(
        self,
        prompt: str
    ) -> str:

        return (prompt + "\nReturn ONLY one complete valid JSON object matching "
                "the requested fields. No markdown or explanation outside JSON.")

    def _clean_output(
        self,
        text: str
    ) -> str:

        if text is None:
            return ""

        cleaned = str(text).strip()

        cleaned = cleaned.replace("```json", "")
        cleaned = cleaned.replace("```", "")
        cleaned = cleaned.replace("`", "")

        # Remove common reasoning tags
        cleaned = re.sub(
            r"<think>.*?</think>",
            "",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE
        )

        cleaned = cleaned.replace("Thinking...", "")
        cleaned = cleaned.replace("...done thinking.", "")

        return cleaned.strip()

    def _extract_json_from_text(self, text: str):
        """Read the outer object, preserving nested recommendation structures."""
        cleaned = self._clean_output(text)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except (ValueError, TypeError):
            return None


if __name__ == '__main__':
    agent = LocalLLMAgent(backend='mock')

    result = agent.generate(
        "Start a workflow to analyze digital marketing campaign data "
        "and recommend advertising decisions."
    )

    print(result)
