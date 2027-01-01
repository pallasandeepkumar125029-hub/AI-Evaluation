"""Run the bug-report-to-ticket evaluation suite against the Gemini API."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (  # noqa: E402
    _extract_retry_delay_s,
    _is_transient_error,
    score_faithfulness,
    score_fix_actionability,
    score_schema_compliance,
    score_severity_accuracy,
)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "eval_dataset.jsonl"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets"

METRIC_NAMES = (
    "schema_compliance",
    "severity_accuracy",
    "faithfulness",
    "fix_actionability",
)

DIFFICULTY_LEVELS = ("easy", "medium", "hard")

PASS_THRESHOLDS: dict[str, float] = {
    "schema_compliance": 1.0,
    "severity_accuracy": 1.0,
    "faithfulness": 0.75,
    "fix_actionability": 0.75,
}

APP_SYSTEM_PROMPT = """Convert the developer bug report into a single JSON ticket object.

Output rules:
- Return ONLY bare JSON (no markdown code fences, no prose before or after).
- Include exactly these 5 keys: severity, component, summary, repro_steps, suggested_fix.
- severity: one lowercase string from ["low", "medium", "high", "critical"].
- component: concise lowercase component name string.
- summary: short factual description based strictly on the report.
- repro_steps: JSON array of step strings. Use [] if the report gives no reproduction steps; do not invent steps.
- suggested_fix: non-empty string with concrete root-cause remediation guidance.
- Do not invent facts, file paths, line numbers, versions, error codes, or counts not present in the report."""


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc.msg}") from exc
    return rows


def generate_ticket(
    client: genai.Client,
    model_name: str,
    input_report: str,
    max_retries: int = 4,
    base_delay_s: float = 5.0,
) -> str:
    """Call the target app model without forcing response_schema so formatting is tested."""
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=f"Bug report:\n{input_report}",
                config=types.GenerateContentConfig(
                    system_instruction=APP_SYSTEM_PROMPT,
                    temperature=0.0,
                ),
            )
            return response.text or ""
        except Exception as exc:
            last_err = exc
            if attempt < max_retries and _is_transient_error(exc):
                delay_s = _extract_retry_delay_s(exc, base_delay_s * (2 ** (attempt - 1)))
                time.sleep(delay_s)
                continue
            raise
    assert last_err is not None
    raise last_err


def _compute_numeric_stats(values: list[float], pass_threshold: float, total_count: int) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "error_count": total_count,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "pass_threshold": pass_threshold,
            "pass_rate": None,
        }
    passed = sum(1 for v in values if v >= pass_threshold)
    return {
        "count": len(values),
        "error_count": total_count - len(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "pass_threshold": pass_threshold,
        "pass_rate": round(passed / len(values), 4),
    }


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics_summary: dict[str, Any] = {}
    for metric in METRIC_NAMES:
        scores = [
            row["metrics"][metric]["score"]
            for row in rows
            if row["metrics"][metric]["score"] is not None
        ]
        metrics_summary[metric] = _compute_numeric_stats(
            values=scores,
            pass_threshold=PASS_THRESHOLDS[metric],
            total_count=len(rows),
        )

    overall_scores = [row["overall_score"] for row in rows if row["overall_score"] is not None]
    passed_all = sum(1 for row in rows if row["overall_passed"])
    return {
        "num_examples": len(rows),
        "overall_mean_score": round(statistics.mean(overall_scores), 4) if overall_scores else None,
        "overall_pass_rate": round(passed_all / len(rows), 4) if rows else None,
        "metrics": metrics_summary,
    }


def build_summary(
    eval_results: list[dict[str, Any]],
    target_model: str,
    judge_model: str,
) -> dict[str, Any]:
    by_difficulty = {
        level: _summarize_subset([row for row in eval_results if row["difficulty"] == level])
        for level in DIFFICULTY_LEVELS
    }
    return {
        "target_model": target_model,
        "judge_model": judge_model,
        "total_examples": len(eval_results),
        "pass_thresholds": PASS_THRESHOLDS,
        "overall": _summarize_subset(eval_results),
        "by_difficulty": by_difficulty,
    }


def save_distribution_chart(eval_results: list[dict[str, Any]], output_path: Path) -> None:
    """Save a 2x2 matplotlib chart of score distributions for all four metrics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins_by_metric: dict[str, list[float]] = {
        "schema_compliance": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "severity_accuracy": [0.0, 0.5, 1.0],
        "faithfulness": [0.0, 0.25, 0.5, 0.75, 1.0],
        "fix_actionability": [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    titles: dict[str, str] = {
        "schema_compliance": "Schema Compliance",
        "severity_accuracy": "Severity Accuracy",
        "faithfulness": "Faithfulness (Judge)",
        "fix_actionability": "Fix Actionability (Judge)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle("Score Distributions by Metric (n={})".format(len(eval_results)), fontsize=13)

    for ax, metric in zip(axes.flat, METRIC_NAMES):
        values = [
            row["metrics"][metric]["score"]
            for row in eval_results
            if row["metrics"][metric]["score"] is not None
        ]
        ticks = bins_by_metric[metric]
        counts = [sum(1 for v in values if abs(v - t) < 1e-6) for t in ticks]
        bar_width = 0.14 if len(ticks) >= 5 else 0.22

        bars = ax.bar(ticks, counts, width=bar_width, color="#2f6f8f", edgecolor="#1e495e", zorder=3)
        for bar, count in zip(bars, counts):
            if count > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    count + 0.15,
                    str(count),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        if values:
            mean_val = statistics.mean(values)
            ax.axvline(
                mean_val,
                color="#b33a3a",
                linestyle="--",
                linewidth=1.5,
                label=f"mean={mean_val:.2f}",
                zorder=4,
            )
            ax.legend(loc="upper left", fontsize=8, frameon=False)

        ax.set_title(titles[metric], fontsize=11)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.2f}".rstrip("0").rstrip(".") if t not in (0.0, 1.0) else f"{t:.1f}" for t in ticks])
        ax.set_xlim(-0.15, 1.15)
        ymax = max(counts) if counts else 1
        ax.set_ylim(0, ymax + max(2, int(ymax * 0.2)))
        ax.set_xlabel("Score (0.0 - 1.0)")
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_lowest_failures(eval_results: list[dict[str, Any]], top_n: int = 3) -> None:
    scored_rows = [row for row in eval_results if row["overall_score"] is not None]
    ranked = sorted(scored_rows, key=lambda r: (r["overall_score"], r["id"]))[:top_n]

    print(f"\nTop {len(ranked)} lowest-scoring cases:")
    print("-" * 60)
    for idx, row in enumerate(ranked, start=1):
        print(
            f"{idx}. {row['id']} [{row['difficulty']}] "
            f"overall={row['overall_score']:.2f} "
            f"(expected severity={row['expected_severity']})"
        )
        for metric in METRIC_NAMES:
            info = row["metrics"][metric]
            score_str = f"{info['score']:.2f}" if info["score"] is not None else "ERR"
            print(f"   - {metric}: {score_str} | {info['rationale']}")
            hallucinations = info.get("hallucinations")
            if hallucinations:
                print(f"     hallucinations: {hallucinations}")
    print("-" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run automated AI evaluation for bug ticket generation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument(
        "--target-model",
        type=str,
        default=os.getenv("TARGET_MODEL", "gemini-3.5-flash-lite"),
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite"),
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=float(os.getenv("REQUEST_DELAY_S", "4.2")),
        help="Seconds to pause between Gemini API calls to stay under free-tier RPM limits.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        print(
            "Error: GEMINI_API_KEY is missing or still set to the placeholder in .env. "
            "Copy .env.example to .env and add a valid Gemini API key.",
            file=sys.stderr,
        )
        return 1

    dataset = load_dataset(args.dataset)
    print(f"Loaded {len(dataset)} examples from {args.dataset}.")
    print(f"Target model: {args.target_model} | Judge model: {args.judge_model}")

    client = genai.Client(api_key=api_key)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Run target app model on all bug reports
    model_outputs: list[dict[str, Any]] = []
    for idx, example in enumerate(dataset, start=1):
        print(f"[{idx:02d}/{len(dataset)}] Generating ticket for {example['id']} ({example['difficulty']})...")
        try:
            raw_output = generate_ticket(
                client=client,
                model_name=args.target_model,
                input_report=example["input_report"],
            )
            error_msg = None
        except Exception as exc:
            raw_output = ""
            error_msg = str(exc)
            print(f"    Warning: generation failed for {example['id']}: {exc}")

        model_outputs.append(
            {
                "id": example["id"],
                "difficulty": example["difficulty"],
                "expected_severity": example["expected_severity"],
                "expected_component": example["expected_component"],
                "target_model": args.target_model,
                "raw_output": raw_output,
                "error": error_msg,
            }
        )
        if args.request_delay > 0:
            time.sleep(args.request_delay)

    outputs_path = args.results_dir / "model_outputs.json"
    outputs_path.write_text(json.dumps(model_outputs, indent=2), encoding="utf-8")
    print(f"Saved raw model outputs to {outputs_path}.")

    # Step 2: Score all outputs across the 4 metrics
    eval_results: list[dict[str, Any]] = []
    for idx, (example, output_row) in enumerate(zip(dataset, model_outputs), start=1):
        print(f"[{idx:02d}/{len(dataset)}] Scoring {example['id']}...")
        raw_output = output_row["raw_output"]

        schema_res = score_schema_compliance(raw_output)
        severity_res = score_severity_accuracy(raw_output, example["expected_severity"])
        faith_res = score_faithfulness(
            client=client,
            model_name=args.judge_model,
            input_report=example["input_report"],
            ticket_output=raw_output,
        )
        if args.request_delay > 0:
            time.sleep(args.request_delay)
        fix_res = score_fix_actionability(
            client=client,
            model_name=args.judge_model,
            input_report=example["input_report"],
            reference_fix_criteria=example["reference_fix_criteria"],
            ticket_output=raw_output,
        )
        if args.request_delay > 0 and idx < len(dataset):
            time.sleep(args.request_delay)

        metric_results = {
            "schema_compliance": {
                "score": schema_res["score"],
                "checks": schema_res["checks"],
                "rationale": schema_res["rationale"],
            },
            "severity_accuracy": severity_res,
            "faithfulness": faith_res,
            "fix_actionability": fix_res,
        }

        numeric_scores = [
            metric_results[m]["score"]
            for m in METRIC_NAMES
            if metric_results[m]["score"] is not None
        ]
        overall_score = round(statistics.mean(numeric_scores), 4) if numeric_scores else None
        overall_passed = all(
            metric_results[m]["score"] is not None
            and metric_results[m]["score"] >= PASS_THRESHOLDS[m]
            for m in METRIC_NAMES
        )

        eval_results.append(
            {
                "id": example["id"],
                "difficulty": example["difficulty"],
                "expected_severity": example["expected_severity"],
                "expected_component": example["expected_component"],
                "generation_error": output_row["error"],
                "metrics": metric_results,
                "overall_score": overall_score,
                "overall_passed": overall_passed,
            }
        )

    results_path = args.results_dir / "eval_results.json"
    results_path.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
    print(f"Saved per-example scores to {results_path}.")

    # Step 3: Aggregate summary stats
    summary = build_summary(
        eval_results=eval_results,
        target_model=args.target_model,
        judge_model=args.judge_model,
    )
    summary_path = args.results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary statistics to {summary_path}.")

    # Step 4: Save score distribution chart
    chart_path = args.assets_dir / "metric_distribution.png"
    save_distribution_chart(eval_results=eval_results, output_path=chart_path)
    print(f"Saved metric distribution chart to {chart_path}.")

    # Step 5: Print overall metrics and top 3 lowest-scoring failures
    print("\nOverall summary:")
    for metric in METRIC_NAMES:
        stats = summary["overall"]["metrics"][metric]
        mean_str = f"{stats['mean']:.3f}" if stats["mean"] is not None else "N/A"
        pass_str = f"{stats['pass_rate'] * 100:.1f}%" if stats["pass_rate"] is not None else "N/A"
        print(f"  {metric:20s} mean={mean_str} pass_rate={pass_str} (threshold>={stats['pass_threshold']})")

    print_lowest_failures(eval_results, top_n=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
