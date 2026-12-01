"""Small, dependency-free validator for the JSON schemas used by our agents.

Only the keywords below are supported; this is not a general JSON Schema engine.
Schema validity checks the output structure, not the truth of model statements.
"""
import json


class StructuredOutputError(RuntimeError):
    """A required model response remained unusable after bounded retries."""


TEXT = {"type": "string", "minLength": 1}


def object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def text_list(min_items=0, max_items=5):
    return {"type": "array", "items": TEXT,
            "minItems": min_items, "maxItems": max_items}


PRECHECK_SCHEMA = object_schema({
    "summary": TEXT, "risk_focus": text_list(), "recommended_control": TEXT,
})
CONTRIBUTION_SCHEMA = object_schema({
    "role_output": TEXT, "key_findings": text_list(1),
    "decision_impact": TEXT, "risk_notes": text_list(),
    "final_contribution": TEXT,
})
NEXT_STEPS_SCHEMA = object_schema({
    "strategy_summary": TEXT, "governance_note": TEXT,
    "next_steps": {"type": "array", "minItems": 1, "maxItems": 5,
                   "items": object_schema({"title": TEXT, "timeframe": TEXT,
                                           "actions": text_list(1, 3)})},
})


def rewrite_schema(row_ids):
    return object_schema({
        "action_rewrites": {
            "type": "array", "minItems": len(row_ids), "maxItems": len(row_ids),
            "items": object_schema({
                "row_index": {"type": "integer", "enum": row_ids},
                "enhanced_action": TEXT,
            }),
        },
    })


def validate_schema(value, schema, path="output"):
    """Reject missing, empty, incorrectly typed or unexpected fields."""
    supported = {"type", "enum", "minLength", "properties", "required",
                 "additionalProperties", "items", "minItems", "maxItems"}
    if set(schema) - supported:
        raise ValueError("Unsupported schema keywords")
    checks = {"object": lambda v: isinstance(v, dict),
              "array": lambda v: isinstance(v, list),
              "string": lambda v: isinstance(v, str),
              "integer": lambda v: type(v) is int,
              "boolean": lambda v: type(v) is bool,
              "null": lambda v: v is None}
    types = schema["type"]
    types = types if isinstance(types, list) else [types]
    if not any(checks[t](value) for t in types):
        raise ValueError(f"{path}: expected {types}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: value is outside the allowed choices")
    if isinstance(value, str) and len(value.strip()) < schema.get("minLength", 0):
        raise ValueError(f"{path}: text must not be empty")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{path}: missing {key}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False and set(value) - set(props):
            raise ValueError(f"{path}: unexpected fields {sorted(set(value) - set(props))}")
        for key, item in value.items():
            if key in props:
                validate_schema(item, props[key], f"{path}.{key}")
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", float("inf")):
            raise ValueError(f"{path}: invalid item count")
        for idx, item in enumerate(value):
            validate_schema(item, schema["items"], f"{path}[{idx}]")


def request_json(adapter, prompt, schema, *, phase, max_tokens=1024,
                 attempts=3, on_attempt=None, validate=None):
    """Retry the actual model; never invent a replacement response."""
    original = prompt + "\nRequired JSON schema:\n" + json.dumps(schema)
    retry_prompt = original
    last_error = "No attempt made"
    for attempt in range(1, attempts + 1):
        token_budget = min(max_tokens * (2 ** (attempt - 1)), 8192)
        record = {"phase": phase, "attempt": attempt,
                  "backend": getattr(adapter, "backend", None),
                  "model": getattr(adapter, "model_name", None),
                  "status": "failed", "raw_response": "",
                  "max_tokens": token_budget}
        try:
            if adapter is None:
                raise RuntimeError("Required model adapter was not initialized")
            response = adapter.generate(retry_prompt, max_tokens=token_budget,
                                        temperature=0.1, json_schema=schema)
            record["raw_response"] = response.get("raw", "")
            record["generation"] = response.get("generation", {})
            if record["generation"].get("done") is False:
                raise ValueError("Model generation did not finish")
            if record["generation"].get("done_reason") == "length":
                raise ValueError("Model response reached the token limit")
            # Parse the complete object, never an inner fragment or guessed decision.
            parsed = json.loads(record["raw_response"])
            validate_schema(parsed, schema)
            if validate:
                validate(parsed)
            record["status"] = "ok"
            if on_attempt:
                on_attempt(record)
            return parsed, attempt
        except Exception as exc:
            last_error = str(exc)
            record["error"] = last_error
            if on_attempt:
                on_attempt(record)
            retry_prompt = (original + "\nYour previous response failed validation: "
                            + last_error + "\nReturn a corrected complete JSON object.")
    raise StructuredOutputError(
        f"{phase}: model {getattr(adapter, 'model_name', None)} failed after "
        f"{attempts} attempts: {last_error}. Workflow stopped; no fallback used."
    )
