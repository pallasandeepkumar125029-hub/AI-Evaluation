# Bug Ticket AI Evaluation

This repo tests an LLM feature that turns messy developer bug reports into strict 5-field JSON tickets (`severity`, `component`, `summary`, `repro_steps`, `suggested_fix`). Spot-checking two or three outputs makes a model look better than it is. On this 20-report run, formatting and faithfulness both hit `1.0`, yet only 7 of 20 tickets passed every threshold (`35%`).

## Test set

`data/eval_dataset.jsonl` holds 20 synthetic bug reports modeled on the kind of text engineers actually paste into tickets: Slack threads, partial stack traces, pager alerts, missing repro steps, and red herrings.

- **Difficulty:** `easy` = 7, `medium` = 7, `hard` = 6
- **Expected severity:** `low` = 4, `medium` = 6, `high` = 6, `critical` = 4

Each line has `id`, `difficulty`, `input_report`, `expected_severity`, `expected_component`, `key_facts_must_include`, and `reference_fix_criteria`. Run `python scripts/validate_dataset.py` to check JSONL syntax, row count, unique IDs, enums, and empty fields before making API calls.

## Metrics

Every metric outputs a score from `0.0` to `1.0`. The ticket generator runs without `response_schema`, so formatting actually gets tested against the prompt rather than forced by the SDK.

- **`schema_compliance` (deterministic, pass >= `1.0`):** Five checks worth `0.2` each: bare JSON object (no markdown fences or surrounding text), exact 5 required keys, lowercase severity in `{low, medium, high, critical}`, `repro_steps` is a list of non-empty strings (`[]` allowed when the report gives no steps), and `suggested_fix` is a non-empty string.
- **`severity_accuracy` (deterministic, pass >= `1.0`):** Compares predicted severity against `expected_severity` along the ordered scale `low < medium < high < critical`. Exact match = `1.0`, off by 1 tier = `0.5`, off by 2+ tiers or invalid = `0.0`. Case is normalized first so uppercase mistakes only hit `schema_compliance`.
- **`faithfulness` (Gemini judge, pass >= `0.75`):** Scored 1-5 and scaled via `(score - 1) / 4`. Flags invented file paths, line numbers, versions, counts, or claims not backed by `input_report`.
- **`fix_actionability` (Gemini judge, pass >= `0.75`):** Scored 1-5 and scaled the same way. Checks whether `suggested_fix` targets the actual root cause in `reference_fix_criteria` instead of generic advice like "check logs."

Both judge calls use `temperature=0.0` and structured Pydantic output. If a judge call fails after retries, it logs `null` and an error string instead of silently writing `0.0`.

## Results

Run against `gemini-3.5-flash-lite` for both generation and judging (`20/20` completed, `0` errors). Overall mean score across the four metrics was `0.8625`. Because a ticket only passes overall when every metric clears its threshold, the overall pass rate landed at `0.35` (`7/20`).

| Metric | Mean | Median | Min | Max | Pass Rate | Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| `schema_compliance` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` (100%) | `>= 1.0` |
| `severity_accuracy` | `0.675` | `0.5` | `0.0` | `1.0` | `0.45` (45%) | `>= 1.0` |
| `faithfulness` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` (100%) | `>= 0.75` |
| `fix_actionability` | `0.775` | `0.75` | `0.5` | `1.0` | `0.75` (75%) | `>= 0.75` |

### Breakdown by difficulty

| Difficulty | Count | Overall Mean | Overall Pass Rate | Schema Compliance | Severity Accuracy | Faithfulness | Fix Actionability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `easy` | 7 | `0.9018` | `0.4286` | `1.0` | `0.7857` | `1.0` | `0.8214` |
| `medium` | 7 | `0.8571` | `0.2857` | `1.0` | `0.6429` | `1.0` | `0.7857` |
| `hard` | 6 | `0.8229` | `0.3333` | `1.0` | `0.5833` | `1.0` | `0.7083` |

![Metric Distribution](assets/metric_distribution.png)

`schema_compliance` and `faithfulness` are flat walls at `1.0` (all 20 tickets). The actual spread sits in the other two panels: `severity_accuracy` split into 2 misses at `0.0`, 9 off-by-one scores at `0.5`, and 9 exact matches at `1.0`. `fix_actionability` landed mostly at `0.75` (8) and `1.0` (7), with 5 tickets stuck at `0.5`.

## Where it fell short

Here are the three lowest-scoring tickets from `results/eval_results.json`.

**1. `BUG-015` (`hard`, overall `0.625`)** — `schema_compliance=1.0`, `severity_accuracy=0.0`, `faithfulness=1.0`, `fix_actionability=0.5`
Expected `critical`, predicted `medium`.
- Severity rationale: `Off by 2 tiers: predicted medium, expected critical.`
- Actionability rationale (raw `3/5`): `The suggested fix correctly points to validating invite tokens in the accept endpoint, but remains vague and misses key aspects of the reference criteria such as durable database storage for revocation state and addressing the Redis eviction policy.`
- What went wrong: The report opened with "Hey team, not a huge deal maybe?" and mentioned switching Redis to `allkeys-lru` near the end as a possible aside. The model bought the casual tone, missed the security/billing impact of revoked invites still adding paid seats, and never connected Redis eviction to lost revocations.

**2. `BUG-014` (`medium`, overall `0.6875`)** — `schema_compliance=1.0`, `severity_accuracy=0.0`, `faithfulness=1.0`, `fix_actionability=0.75`
Expected `low`, predicted `high`.
- Severity rationale: `Off by 2 tiers: predicted high, expected low.`
- Actionability rationale (raw `4/5`): `The suggested fix correctly targets the root cause involving datetime comparison issues in analytics/daily_rollup.py, though it lacks the specific recommendation to surface stale state instead of rendering 0.`
- What went wrong: Seeing a dashboard widget drop to `0` tripped the model into calling this `high` even though it was a temporary reporting rollup issue. Its fix also hedged between making datetimes timezone-aware or naive instead of picking UTC and fixing the silent `0` fallback.

**3. `BUG-012` (`medium`, overall `0.75`)** — `schema_compliance=1.0`, `severity_accuracy=0.5`, `faithfulness=1.0`, `fix_actionability=0.5`
Expected `high`, predicted `medium`.
- Severity rationale: `Off by 1 tier: predicted medium, expected high.`
- Actionability rationale (raw `3/5`): `The suggested fix correctly identifies the keep-alive socket reuse and ALB idle timeout as the root cause, but remains vague and fails to provide concrete remediation steps or mention retry handling as required by the criteria.`
- What went wrong: Because the report noted that retries succeeded 99% of the time, the model downplayed 15% burst failures on customer webhooks. Its fix told the engineer to "investigate" and even repeated the report's throwaway DNS guess instead of giving timeout-tuning and `ECONNRESET` retry steps.

## Caveats

Both the target model and the judge used `gemini-3.5-flash-lite` (the API returned `404` for `gemini-2.5-flash` on this key and pointed to `gemini-3.5-flash-lite`), so `faithfulness = 1.0` across all 20 cases probably reflects some self-evaluation bias. Re-running the judge with a stronger separate model is the next obvious sanity check. Also, the free tier caps `gemini-3.5-flash-lite` at 15 requests per minute, so `eval/run_eval.py` paces calls with a `4.2s` delay by default (`--request-delay`) and reads the server's retry delay on `429` responses; a full run takes around 7 minutes.

## Repo layout & how to run

```text
.
├── data/
│   └── eval_dataset.jsonl
├── eval/
│   ├── __init__.py
│   ├── metrics.py
│   └── run_eval.py
├── scripts/
│   └── validate_dataset.py
├── results/
│   ├── model_outputs.json
│   ├── eval_results.json
│   └── summary.json
├── assets/
│   └── metric_distribution.png
├── requirements.txt
├── .env.example
└── .gitignore
```

```bash
pip install -r requirements.txt
cp .env.example .env
# add your GEMINI_API_KEY in .env
python scripts/validate_dataset.py
python eval/run_eval.py
```

On Windows PowerShell, use `Copy-Item .env.example .env` instead of `cp`. Optional flags on `eval/run_eval.py` include `--target-model`, `--judge-model`, `--request-delay`, `--dataset`, `--results-dir`, and `--assets-dir`.
