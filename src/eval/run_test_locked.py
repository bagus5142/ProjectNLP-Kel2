"""Final locked-test evaluation (3-run repeatability + paired bootstrap 95% CI).

Evaluates frozen B4 and B6 configurations on `benchmark/test_locked.jsonl` (n=40)
across 3 seeds (default: 42, 43, 44) and reports mean +/- std plus paired
bootstrap 95% confidence intervals (B6 vs B4).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.eval.run_b4_adaptive import MockGenerator, MockRetriever
from src.eval.run_b6_agent import summarize_b6_rows
from src.retrieval.b4_adaptive import QwenGenerator, StructureAwareRetriever
from src.retrieval.b6_agent import B6Config, run_b6_single_query

BENCH_DIR = BASE_DIR / "benchmark"
CONFIG_DIR = BASE_DIR / "configs"
RUNS_LOCKED_DIR = BASE_DIR / "runs" / "test_locked"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def _mean_std(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0}
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(1, n - 1) if n > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(math.sqrt(var), 4)}


def paired_bootstrap_ci(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI for (metric(B) - metric(A))."""
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    n = len(rows_a)
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        sa = [rows_a[i] for i in idxs]
        sb = [rows_b[i] for i in idxs]
        diffs.append(metric_fn(sb) - metric_fn(sa))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[min(n_boot - 1, int(0.975 * n_boot))]
    obs = metric_fn(rows_b) - metric_fn(rows_a)
    return {"diff": round(obs, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def evaluate_locked_once(
    queries: list[dict[str, Any]],
    retriever: Any,
    generator: Any,
    prompts: dict[str, Any],
    cfg: B6Config,
    label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pbar = tqdm(queries, desc=f"[{label}|seed={cfg.seed}] test_locked", unit="query")
    for q in pbar:
        res = run_b6_single_query(q["query"], retriever, generator, prompts, cfg)
        res["config"] = label
        res["seed"] = cfg.seed
        res["query_id"] = q["query_id"]
        res["category"] = q["category"]
        res["answerability"] = q["answerability"]
        rows.append(res)
    return rows, summarize_b6_rows(rows, f"{label}_s{cfg.seed}", cfg)


def aggregate_repeatability(summaries: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = [
        "json_valid",
        "abstain_acc_unans",
        "false_refusal_ans",
        "citation_rate_ans",
        "verifier_pass_rate",
        "avg_citation_precision",
        "avg_claim_support_rate",
        "avg_context_tokens",
        "avg_latency_s",
        "avg_tool_calls",
    ]
    return {k: _mean_std([float(s[k]) for s in summaries]) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="3-run repeatability on benchmark/test_locked.jsonl")
    parser.add_argument("--budget", type=int, default=6000)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--configs", type=str, default="B4,B6")
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    RUNS_LOCKED_DIR.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((CONFIG_DIR / "prompts.json").read_text(encoding="utf-8"))
    queries = [json.loads(l) for l in (BENCH_DIR / "test_locked.jsonl").open(encoding="utf-8") if l.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    if args.mock_llm:
        retriever: Any = MockRetriever()
        generator: Any = MockGenerator()
    else:
        retriever = StructureAwareRetriever(BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware")
        generator = QwenGenerator(MODEL_NAME, seed=seeds[0])

    all_summaries: dict[str, list[dict[str, Any]]] = {c: [] for c in configs}
    first_seed_rows: dict[str, list[dict[str, Any]]] = {}

    for cfg_name in configs:
        enable_tools = cfg_name == "B6"
        for s in seeds:
            if not args.mock_llm and hasattr(generator, "seed"):
                generator.seed = s
            cfg = B6Config(
                mode="adaptive",
                enable_verifier=True,
                enable_tools=enable_tools,
                context_budget_tokens=args.budget,
                seed=s,
            )
            rows, summary = evaluate_locked_once(queries, retriever, generator, prompts, cfg, cfg_name)
            all_summaries[cfg_name].append(summary)
            if s == seeds[0]:
                first_seed_rows[cfg_name] = rows
            out_jsonl = RUNS_LOCKED_DIR / f"{cfg_name}_seed{s}.jsonl"
            out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    report: dict[str, Any] = {
        "benchmark": "benchmark/test_locked.jsonl",
        "n_queries": len(queries),
        "seeds": seeds,
        "budget_tokens": args.budget,
        "per_config_repeatability": {
            c: {"runs": all_summaries[c], "mean_std": aggregate_repeatability(all_summaries[c])}
            for c in configs
        },
    }

    if "B4" in first_seed_rows and "B6" in first_seed_rows:
        r_b4, r_b6 = first_seed_rows["B4"], first_seed_rows["B6"]
        report["paired_bootstrap_95ci_B6_vs_B4"] = {
            "target_verdict_acc": paired_bootstrap_ci(
                r_b4,
                r_b6,
                lambda rs: sum(
                    1
                    for r in rs
                    if (r["answerability"] == "unanswerable" and (r["parsed_json"] or {}).get("verdict") == "unknown")
                    or (r["answerability"] == "answerable" and (r["parsed_json"] or {}).get("verdict") == "supported")
                )
                / len(rs),
            ),
            "verifier_pass_rate": paired_bootstrap_ci(
                r_b4, r_b6, lambda rs: sum(1 for r in rs if r["verifier_passed"]) / len(rs)
            ),
            "avg_latency_s": paired_bootstrap_ci(
                r_b4, r_b6, lambda rs: sum(r["latency_s"] for r in rs) / len(rs)
            ),
        }

    out_path = RUNS_LOCKED_DIR / "summary_repeatability.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
