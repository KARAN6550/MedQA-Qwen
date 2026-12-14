
"""OpenAI frontier-model baseline evaluation using the Responses API."""

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from medqa_project.evaluation.parse import parse_prediction_records
from medqa_project.evaluation.metrics import (
    bootstrap_accuracy_ci,
    compute_classification_metrics,
)


DEFAULT_MODEL_ID = "gpt-6.3-astra"

DEFAULT_PRICING = {
    "gpt-6.3-astra": {
        "input_price_per_million_usd": 8.0,
        "output_price_per_million_usd": 40.0,
    }
}

TASK_SCHEMAS = {
    "medqa_mcq": {
        "name": "medqa_answer",
        "schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "enum": ["A", "B", "C", "D"],
                }
            },
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
    "pubmedqa_evidence": {
        "name": "pubmedqa_decision",
        "schema": {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["yes", "no", "maybe"],
                }
            },
            "required": ["decision"],
            "additionalProperties": False,
        },
    },
}


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)
        file.write("\n")

    temporary_path.replace(path)


def _atomic_write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    """Write JSONL atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )

    temporary_path.replace(path)


def _prompt_hash(messages: list[dict[str, Any]]) -> str:
    """Calculate a stable hash of the exact input messages."""
    serialized = json.dumps(
        messages,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_records(
    records: list[dict[str, Any]],
    task_name: str,
) -> None:
    """Validate evaluation inputs before making paid requests."""

    if task_name not in TASK_SCHEMAS:
        raise ValueError(f"Unsupported task: {task_name}")

    if not records:
        raise ValueError("Evaluation records cannot be empty.")

    seen_ids = set()

    for index, record in enumerate(records):
        if record.get("task_name") != task_name:
            raise ValueError(
                f"Record {index} has an unexpected task_name."
            )

        example_id = record.get("example_id")
        if not example_id:
            raise ValueError(f"Record {index} has no example_id.")

        if example_id in seen_ids:
            raise ValueError(f"Duplicate example ID: {example_id}")

        seen_ids.add(example_id)

        if not isinstance(record.get("messages"), list):
            raise ValueError(
                f"Record {example_id} has no valid messages."
            )

        for message in record["messages"]:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {
                    "system", "user", "assistant"
                }
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(
                    f"Record {example_id} contains an invalid message."
                )

        if record.get("messages")[-1]["role"] != "user":
            raise ValueError(
                f"Record {example_id} must end with a user message."
            )

        if "label" not in record and "gold_label" not in record:
            raise ValueError(
                f"Record {example_id} has no gold label."
            )


def _estimate_input_tokens(
    messages: list[dict[str, Any]],
    model_id: str,
) -> int:
    """
    Estimate input tokens for a conservative pre-request budget check.

    Uses tiktoken when available, otherwise a conservative character
    approximation. Actual API usage remains the source of cost reporting.
    """
    serialized = json.dumps(messages, ensure_ascii=False)

    try:
        import tiktoken

        encoding = tiktoken.encoding_for_model(model_id)
        token_count = len(encoding.encode(serialized))
    except Exception:
        token_count = math.ceil(len(serialized) / 3)

    # Account conservatively for message framing and formatting.
    return max(1, int(token_count * 1.2) + 16 * len(messages))


def _calculate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    input_price: float,
    output_price: float,
) -> float | None:
    """Calculate estimated API cost in USD from reported usage."""
    if input_tokens is None or output_tokens is None:
        return None

    return (
        input_tokens * input_price
        + output_tokens * output_price
    ) / 1_000_000


def _extract_usage(response: Any) -> dict[str, int | None]:
    """Extract token usage from a Responses API response."""
    usage = getattr(response, "usage", None)

    if usage is None:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

    return {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def _extract_refusal(response: Any) -> str | None:
    """Extract a refusal message when one is present."""
    output_items = getattr(response, "output", None) or []

    for item in output_items:
        for content in getattr(item, "content", None) or []:
            if getattr(content, "type", None) == "refusal":
                return getattr(content, "refusal", None)

    return None


def _request_with_retry(
    client: OpenAI,
    model_id: str,
    messages: list[dict[str, Any]],
    task_name: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    max_retries: int,
) -> tuple[Any, float]:
    """Call the Responses API with bounded retries and backoff."""

    schema_config = TASK_SCHEMAS[task_name]

    request_args = {
        "model": model_id,
        "input": messages,
        "max_output_tokens": max_output_tokens,
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema_config["name"],
                "strict": True,
                "schema": schema_config["schema"],
            }
        },
    }

    if reasoning_effort:
        request_args["reasoning"] = {
            "effort": reasoning_effort
        }

    for attempt in range(max_retries + 1):
        start_time = perf_counter()

        try:
            response = client.responses.create(**request_args)
            elapsed = round(perf_counter() - start_time, 4)
            return response, elapsed

        except (
            AuthenticationError,
            PermissionDeniedError,
            NotFoundError,
            BadRequestError,
        ):
            # These errors are configuration/access problems, not transient.
            raise

        except (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
        ) as exc:
            if attempt >= max_retries:
                raise

            delay = min(2 ** attempt, 16)
            print(
                f"Transient OpenAI API error. "
                f"Retrying in {delay} seconds "
                f"({attempt + 1}/{max_retries})."
            )
            time.sleep(delay)

        except APIStatusError as exc:
            if exc.status_code >= 500 and attempt < max_retries:
                delay = min(2 ** attempt, 16)
                time.sleep(delay)
                continue
            raise

    raise RuntimeError("OpenAI request failed after all retries.")


def _make_error_record(
    record: dict[str, Any],
    model_id: str,
    run_name: str,
    error: Exception,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Preserve an attempted request that failed at the API layer."""

    return {
        "example_id": record["example_id"],
        "task_name": record["task_name"],
        "source": record.get("source"),
        "gold_label": record.get(
            "label",
            record.get("gold_label"),
        ),
        "raw_generation": "",
        "prompt_hash": _prompt_hash(record["messages"]),
        "model_id": model_id,
        "run_name": run_name,
        "run_id": None,
        "request_id": getattr(error, "request_id", None),
        "api_response_id": None,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "estimated_cost_usd": None,
        "generation_time_seconds": elapsed_seconds,
        "request_error": type(error).__name__,
        "request_error_message": str(error),
    }


def evaluate_openai(
    records: list[dict[str, Any]],
    task_name: str,
    output_dir: str | Path,
    run_name: str,
    config: dict[str, Any],
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """
    Evaluate an OpenAI model using the same prompts and strict parser.

    Execution protocol:
      1. Verify configured model access.
      2. Run a 10-example smoke test.
      3. Estimate full-run cost from actual usage.
      4. Continue only when estimated cost is below MAX_OPENAI_USD.
      5. Enforce an additional per-request budget guard.
      6. Preserve all attempted responses and API failures.

    A budget-limited result is explicitly marked as a partial subset.
    Do not compare it against local predictions on a different subset.
    """

    _validate_records(records, task_name)

    model_id = config.get("openai_model_id", DEFAULT_MODEL_ID)

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("openai_model_id must be a non-empty string.")

    max_output_tokens = int(config.get("max_output_tokens", 64))

    if not 1 <= max_output_tokens <= 64:
        raise ValueError("max_output_tokens must be between 1 and 64.")

    smoke_count = int(config.get("openai_smoke_examples", 10))

    if smoke_count < 1:
        raise ValueError("openai_smoke_examples must be positive.")

    max_retries = int(config.get("max_retries", 3))

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    reasoning_effort = config.get("reasoning_effort", "low")

    # The plan requires a configured spending cap.
    max_openai_usd = config.get("max_openai_usd")

    env_budget = os.getenv("MAX_OPENAI_USD")
    if env_budget is not None:
        max_openai_usd = float(env_budget)

    if max_openai_usd is None or float(max_openai_usd) <= 0:
        raise ValueError(
            "Set max_openai_usd in the config or MAX_OPENAI_USD "
            "in the environment before making paid API requests."
        )

    max_openai_usd = float(max_openai_usd)

    # Use the current published pricing snapshot for the plan's model.
    pricing = DEFAULT_PRICING.get(model_id, {})

    input_price = config.get(
        "input_price_per_million_usd",
        pricing.get("input_price_per_million_usd"),
    )

    output_price = config.get(
        "output_price_per_million_usd",
        pricing.get("output_price_per_million_usd"),
    )

    if input_price is None or output_price is None:
        raise ValueError(
            "Provide input_price_per_million_usd and "
            "output_price_per_million_usd for this model."
        )

    input_price = float(input_price)
    output_price = float(output_price)

    if input_price < 0 or output_price < 0:
        raise ValueError("Token prices cannot be negative.")

    if client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError(
                "OPENAI_API_KEY is not set."
            )

        client = OpenAI(
            max_retries=0,
            timeout=float(config.get("timeout_seconds", 90)),
        )

    # Verify that the configured model is actually available to the account.
    try:
        verified_model = client.models.retrieve(model_id)
    except Exception as exc:
        raise RuntimeError(
            f"Could not verify API access to configured model {model_id!r}. "
            "Check the model ID and account permissions. "
            "No alternative model was selected."
        ) from exc

    if verified_model.id != model_id:
        raise RuntimeError(
            f"Requested model {model_id!r}, "
            f"but API verified {verified_model.id!r}."
        )

    print(f"Verified OpenAI model: {verified_model.id}")
    print(f"Maximum API budget: ${max_openai_usd:.4f}")

    run_name_safe = "".join(
        char if char.isalnum() or char in "._-" else "_"
        for char in run_name
    ).strip("._-")

    if not run_name_safe:
        raise ValueError("run_name cannot be empty.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    actual_spend = 0.0
    attempted_count = 0
    unpriced_responses = 0

    safety_multiplier = float(
        config.get("budget_safety_multiplier", 1.5)
    )

    if safety_multiplier < 1.0:
        raise ValueError(
            "budget_safety_multiplier must be at least 1."
        )

    def make_request(record):
        """Run one paid request and record its response or API failure."""

        nonlocal actual_spend, attempted_count, unpriced_responses

        started = perf_counter()
        attempted_count += 1

        try:
            response, elapsed = _request_with_retry(
                client=client,
                model_id=model_id,
                messages=record["messages"],
                task_name=task_name,
                max_output_tokens=max_output_tokens,
                reasoning_effort=reasoning_effort,
                max_retries=max_retries,
            )

            usage = _extract_usage(response)
            cost = _calculate_cost(
                usage["input_tokens"],
                usage["output_tokens"],
                input_price,
                output_price,
            )

            if cost is None:
                unpriced_responses += 1
            else:
                actual_spend += cost

            status = getattr(response, "status", None)
            raw_generation = getattr(response, "output_text", "") or ""

            if status and status != "completed":
                raw_generation = ""

            return {
                "example_id": record["example_id"],
                "task_name": task_name,
                "source": record.get("source"),
                "gold_label": record.get(
                    "label",
                    record.get("gold_label"),
                ),
                "raw_generation": raw_generation,
                "prompt_hash": _prompt_hash(record["messages"]),
                "model_id": getattr(response, "model", model_id),
                "run_name": run_name,
                "run_id": config.get("mlflow_run_id"),
                "request_id": getattr(response, "_request_id", None),
                "api_response_id": getattr(response, "id", None),
                **usage,
                "estimated_cost_usd": cost,
                "generation_time_seconds": elapsed,
                "refusal": _extract_refusal(response),
                "response_status": status,
                "request_error": (
                    None if status in (None, "completed")
                    else f"response_status_{status}"
                ),
            }

        except (
            AuthenticationError,
            PermissionDeniedError,
            NotFoundError,
            BadRequestError,
        ):
            raise

        except Exception as exc:
            elapsed = round(perf_counter() - started, 4)
            return _make_error_record(
                record=record,
                model_id=model_id,
                run_name=run_name,
                error=exc,
                elapsed_seconds=elapsed,
            )

    # ---------------------------------------------------------------
    # Phase 1: mandatory smoke test
    # ---------------------------------------------------------------
    smoke_records = records[:smoke_count]

    for index, record in enumerate(smoke_records, start=1):
        estimated_input = _estimate_input_tokens(
            record["messages"], model_id
        )

        reserve = safety_multiplier * (
            estimated_input * input_price
            + max_output_tokens * output_price
        ) / 1_000_000

        if actual_spend + reserve > max_openai_usd:
            print("Budget guard prevented the next smoke-test request.")
            break

        prediction = make_request(record)
        all_predictions.append(prediction)

        print(
            f"OpenAI smoke test: {index}/{len(smoke_records)} | "
            f"{record['example_id']} | "
            f"spent approximately ${actual_spend:.5f}"
        )

    if not all_predictions:
        raise RuntimeError(
            "No OpenAI evaluation requests could be completed."
        )

    # ---------------------------------------------------------------
    # Phase 2: estimate whether the full run fits the budget
    # ---------------------------------------------------------------
    smoke_usage_available = all(
        prediction.get("estimated_cost_usd") is not None
        for prediction in all_predictions
    )

    status = "smoke_test_only"
    projected_total_cost = None

    if len(all_predictions) == len(smoke_records) and smoke_records:
        if smoke_usage_available:
            observed_average = actual_spend / len(smoke_records)

            projected_total_cost = (
                observed_average
                * len(records)
                * safety_multiplier
            )

            print(
                f"Estimated full-run cost with safety margin: "
                f"${projected_total_cost:.5f}"
            )

            if projected_total_cost <= max_openai_usd:
                status = "running_full_evaluation"
            else:
                status = "budget_limited_smoke_only"
                print(
                    "Full evaluation stopped: estimated cost "
                    "exceeds MAX_OPENAI_USD."
                )
        else:
            status = "usage_unavailable_smoke_only"
            print(
                "Full evaluation stopped because complete token "
                "usage was unavailable for the smoke test."
            )

    # ---------------------------------------------------------------
    # Phase 3: remaining evaluation, with per-request budget guard
    # ---------------------------------------------------------------
    if status == "running_full_evaluation":
        stopped_by_budget = False

        for index, record in enumerate(
            records[len(all_predictions):],
            start=len(all_predictions) + 1,
        ):
            estimated_input = _estimate_input_tokens(
                record["messages"], model_id
            )

            reserve = safety_multiplier * (
                estimated_input * input_price
                + max_output_tokens * output_price
            ) / 1_000_000

            if actual_spend + reserve > max_openai_usd:
                stopped_by_budget = True
                print(
                    "Per-request budget guard stopped the remaining "
                    "evaluation."
                )
                break

            prediction = make_request(record)
            all_predictions.append(prediction)

            print(
                f"OpenAI evaluation: {index}/{len(records)} | "
                f"{record['example_id']} | "
                f"spent approximately ${actual_spend:.5f}"
            )

        if stopped_by_budget:
            status = "budget_limited_partial"
        else:
            status = "completed"

    # ---------------------------------------------------------------
    # Phase 4: parse all attempted records and calculate metrics
    # ---------------------------------------------------------------
    parsed_predictions = parse_prediction_records(all_predictions)

    metrics = compute_classification_metrics(
        records=parsed_predictions,
        task_name=task_name,
    )

    if config.get("compute_bootstrap", True):
        metrics["accuracy_confidence_interval"] = bootstrap_accuracy_ci(
            records=parsed_predictions,
            task_name=task_name,
            n_resamples=int(config.get("bootstrap_resamples", 2000)),
            confidence_level=float(
                config.get("confidence_level", 0.95)
            ),
            seed=int(config.get("seed", 42)),
        )

    errors = [
        record
        for record in parsed_predictions
        if (
            not record["is_valid"]
            or record["prediction"] != record["gold_label"]
        )
    ]

    attempted_ids = {
        str(record["example_id"])
        for record in parsed_predictions
    }

    not_attempted_ids = [
        record["example_id"]
        for record in records
        if str(record["example_id"]) not in attempted_ids
    ]

    prediction_path = output_dir / (
        f"openai_{run_name_safe}_{task_name}.jsonl"
    )

    error_path = output_dir / (
        f"openai_errors_{run_name_safe}_{task_name}.jsonl"
    )

    summary_path = output_dir / (
        f"openai_metrics_{run_name_safe}_{task_name}.json"
    )

    _atomic_write_jsonl(prediction_path, parsed_predictions)
    _atomic_write_jsonl(error_path, errors)

    summary = {
        "run_name": run_name,
        "model_id": verified_model.id,
        "task_name": task_name,
        "evaluation_status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_examples": len(records),
        "attempted_examples": len(parsed_predictions),
        "not_attempted_example_ids": not_attempted_ids,
        "api_failed_examples": sum(
            bool(record.get("request_error"))
            for record in parsed_predictions
        ),
        "unpriced_responses": unpriced_responses,
        "actual_cost_usd_from_reported_usage": round(actual_spend, 8),
        "projected_full_run_cost_usd": (
            round(projected_total_cost, 8)
            if projected_total_cost is not None
            else None
        ),
        "max_openai_usd": max_openai_usd,
        "pricing_snapshot": {
            "input_price_per_million_usd": input_price,
            "output_price_per_million_usd": output_price,
            "source": (
                "https://developers.openai.com/api/docs/models"
            ),
            "snapshot_date": config.get(
                "pricing_snapshot_date",
                "2026-12-14",
            ),
        },
        "generation_config": {
            "max_output_tokens": max_output_tokens,
            "reasoning_effort": reasoning_effort,
            "structured_outputs": True,
            "max_retries": max_retries,
        },
        "metrics": metrics,
        "artifacts": {
            "predictions": str(prediction_path),
            "errors": str(error_path),
        },
    }

    _atomic_write_json(summary_path, summary)

    print("\nOpenAI evaluation summary")
    print(f"Status: {status}")
    print(f"Attempted examples: {len(parsed_predictions)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Invalid outputs: {metrics['invalid_output_count']}")
    print(f"Reported usage cost: ${actual_spend:.5f}")
    print(f"Summary: {summary_path}")

    return summary
