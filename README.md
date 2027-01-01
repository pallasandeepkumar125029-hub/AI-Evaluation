# Bug Ticket JSON Evaluation

Automated evaluation suite for an LLM feature that converts messy developer bug reports into strict 5-field JSON tickets:

```json
{
  "severity": "high",
  "component": "auth",
  "summary": "Password reset requests return HTTP 500 after deploy v2.14.0.",
  "repro_steps": ["Click Forgot Password", "Submit POST /api/v1/auth/reset"],
  "suggested_fix": "Align the SMTP sender environment variable name between app/auth/mailer.py and Helm values."
}
```

It combines two deterministic checks with two Gemini-based LLM-as-a-judge scorers across a 20-case JSONL dataset covering easy, medium, and hard bug reports.

## Project Structure

```text
.
├── data/
│   └── eval_dataset.jsonl       # 20 labeled bug reports (easy / medium / hard)
├── eval/
│   ├── __init__.py
│   ├── metrics.py               # 2 deterministic + 2 Gemini judge metrics
│   └── run_eval.py              # End-to-end generation, scoring, stats, and plot
├── scripts/
│   └── validate_dataset.py      # Dataset schema, enum, and uniqueness checks
├── results/                     # Created when run_eval.py executes
│   ├── model_outputs.json       # Raw LLM outputs for each report
│   ├── eval_results.json        # Per-example scores, checks, and rationales
│   └── summary.json             # Aggregate stats and difficulty breakdown
├── assets/
│   └── metric_distribution.png  # Score histogram per metric (created on run)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

1. Create and activate a virtual environment (recommended), then install dependencies:

```bash
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and set your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_key_here
```

3. Validate the evaluation dataset before running API calls:

```bash
python scripts/validate_dataset.py
```

## Running the Evaluation

```bash
python eval/run_eval.py
```

Optional flags:

- `--target-model` (default: `gemini-3.5-flash-lite`, or `TARGET_MODEL` env var)
- `--judge-model` (default: `gemini-3.5-flash-lite`, or `JUDGE_MODEL` env var)
- `--request-delay` (default: `4.2` seconds between API calls, or `REQUEST_DELAY_S` env var, to stay under the free-tier 15 RPM limit)
- `--dataset` (default: `data/eval_dataset.jsonl`)
- `--results-dir` (default: `results`)
- `--assets-dir` (default: `assets`)

During ticket generation, `run_eval.py` does not force `response_schema` on the target model. That keeps `schema_compliance` meaningful as a real test of prompt adherence rather than guaranteed JSON structure.

Judge calls use `temperature=0.0` with Pydantic structured outputs and retries that honor server-returned retry delays on transient rate-limit or server errors. If a judge call still fails after retries, its score is recorded as `null` with the error message instead of being coerced to `0.0`.

## Dataset Schema

Each line in `data/eval_dataset.jsonl` contains:

- `id`: unique identifier (`BUG-001` through `BUG-020`)
- `difficulty`: `easy` (7), `medium` (7), or `hard` (6)
- `input_report`: messy bug report text (logs, Slack threads, terse reports, missing repro steps, or red herrings)
- `expected_severity`: `low`, `medium`, `high`, or `critical`
- `expected_component`: target component name
- `key_facts_must_include`: list of facts grounded in the input report
- `reference_fix_criteria`: root-cause fix requirements used by the `fix_actionability` judge

## Metrics

All metrics output scores on a `0.0` to `1.0` scale.

| Metric | Type | Scoring Rule | Pass Threshold |
| --- | --- | --- | --- |
| `schema_compliance` | Deterministic | 5 checks x 0.2: bare JSON object (no fences or extra prose), exact 5 keys, lowercase severity enum, string-list `repro_steps` (`[]` allowed when input has no steps), non-empty string `suggested_fix`. | `1.00` |
| `severity_accuracy` | Deterministic | Ordered tiers (`low`, `medium`, `high`, `critical`). Exact match = `1.0`, off by 1 tier = `0.5`, off by 2+ or invalid = `0.0`. Case is normalized so casing errors only penalize `schema_compliance`. | `1.00` |
| `faithfulness` | LLM Judge (Gemini) | Rubric 1-5 scaled linearly via `(score - 1) / 4`. Flags invented paths, versions, metrics, error codes, or steps not supported by the input report. | `0.75` |
| `fix_actionability` | LLM Judge (Gemini) | Rubric 1-5 scaled linearly via `(score - 1) / 4`. Checks whether `suggested_fix` addresses the real root cause in `reference_fix_criteria` instead of generic or wrong advice. | `0.75` |

## Results

Latest run (`results/summary.json`): 20/20 examples completed with zero API errors using `gemini-3.5-flash-lite` as both the target and judge model.

- Overall mean score across all 4 metrics: `0.8625`
- Overall pass rate (all 4 metrics meeting threshold simultaneously): `35.0%` (`7/20`)

### Overall Metrics

| Metric | Mean | Median | Min | Max | Pass Rate | Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| `schema_compliance` | `1.000` | `1.000` | `1.000` | `1.000` | `100.0%` | `>= 1.00` |
| `severity_accuracy` | `0.675` | `0.500` | `0.000` | `1.000` | `45.0%` | `>= 1.00` |
| `faithfulness` | `1.000` | `1.000` | `1.000` | `1.000` | `100.0%` | `>= 0.75` |
| `fix_actionability` | `0.775` | `0.750` | `0.500` | `1.000` | `75.0%` | `>= 0.75` |

### Breakdown by Difficulty

| Difficulty | Count | Overall Mean | Overall Pass Rate | Schema Compliance | Severity Accuracy | Faithfulness | Fix Actionability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `easy` | 7 | `0.9018` | `42.9%` | `1.000` | `0.786` | `1.000` | `0.821` |
| `medium` | 7 | `0.8571` | `28.6%` | `1.000` | `0.643` | `1.000` | `0.786` |
| `hard` | 6 | `0.8229` | `33.3%` | `1.000` | `0.583` | `1.000` | `0.708` |

### Score Distribution Chart

![Score Distributions by Metric](assets/metric_distribution.png)

All 20 outputs hit `1.0` on both `schema_compliance` and `faithfulness`, with no formatting slips or flagged hallucinations. `severity_accuracy` is the main bottleneck, splitting into 9 exact matches (`1.0`), 9 off-by-one predictions (`0.5`), and 2 off-by-two misses (`0.0`). `fix_actionability` spreads across `0.5` (5 cases), `0.75` (8 cases), and `1.0` (7 cases), dropping steadily from `easy` (`0.821`) to `hard` (`0.708`). Note: both the target model and judge used `gemini-3.5-flash-lite`, so `faithfulness` scores may reflect slight self-evaluation bias; re-running with a stronger separate judge model is recommended for stricter review.

### Notable Failure Cases

Top 3 lowest-scoring examples from `results/eval_results.json`:

1. **`BUG-015` (`hard`, overall `0.625`)** — expected severity `critical`, predicted `medium`
   - Scores: `schema_compliance=1.00`, `severity_accuracy=0.00`, `faithfulness=1.00`, `fix_actionability=0.50`
   - Severity rationale: Off by 2 tiers (`medium` vs `critical`).
   - Actionability rationale: "The suggested fix correctly points to validating invite tokens in the accept endpoint, but remains vague and misses key aspects of the reference criteria such as durable database storage for revocation state and addressing the Redis eviction policy."
   - Root-cause note: The model anchored on the casual opening phrasing ("not a huge deal maybe?") instead of the actual security and billing impact of revoked invites creating paid seats, and treated the Redis `allkeys-lru` eviction note as unrelated noise rather than a likely cause.

2. **`BUG-014` (`medium`, overall `0.6875`)** — expected severity `low`, predicted `high`
   - Scores: `schema_compliance=1.00`, `severity_accuracy=0.00`, `faithfulness=1.00`, `fix_actionability=0.75`
   - Severity rationale: Off by 2 tiers (`high` vs `low`).
   - Actionability rationale: "The suggested fix correctly targets the root cause involving datetime comparison issues in analytics/daily_rollup.py, though it lacks the specific recommendation to surface stale state instead of rendering 0."
   - Root-cause note: The model over-weighted the temporary `0` display on an analytics widget as a `high`-severity outage, and left out replacing the silent `0` fallback with a stale/error state (also hedging between timezone-aware and naive normalization).

3. **`BUG-012` (`medium`, overall `0.750`)** — expected severity `high`, predicted `medium`
   - Scores: `schema_compliance=1.00`, `severity_accuracy=0.50`, `faithfulness=1.00`, `fix_actionability=0.50`
   - Severity rationale: Off by 1 tier (`medium` vs `high`).
   - Actionability rationale: "The suggested fix correctly identifies the keep-alive socket reuse and ALB idle timeout as the root cause, but remains vague and fails to provide concrete remediation steps or mention retry handling as required by the criteria."
   - Root-cause note: Because the report said retries succeeded 99% of the time, the model downgraded 15% burst webhook failures from `high` to `medium`, and wrote "investigate ... and check DNS" instead of concrete timeout tuning and `ECONNRESET` retry guidance.
