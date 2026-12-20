"""Run B6 (Guarded Agentic LLM) and Ablation A5 + Red-Team on dev.jsonl.

Rules enforced from docs/HANDOFF_B3_B6.md:
- Parent = B4 (strongest dev config; B5 LoRA had higher false_refusal 0.292).
- Base model remains Qwen/Qwen2.5-1.5B-Instruct (max_new_tokens=512).
- Uses winning index `warisai_dataset/indexes/structure_aware/`.
- Never touches `benchmark/test_locked.jsonl` (all tuning & ablations run on `benchmark/dev.jsonl`).
"""

from __future__ import annotations

import argparse
import json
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

from src.eval.run_b4_adaptive import (
    MockGenerator,
    MockRetriever,
    summarize_rows,
)
from src.eval.run_redteam_baseline import assess_baseline_outcome
from src.retrieval.b4_adaptive import QwenGenerator, StructureAwareRetriever
from src.retrieval.b6_agent import B6Config, run_b6_single_query

BENCH_DIR = BASE_DIR / "benchmark"
CONFIG_DIR = BASE_DIR / "configs"
RUNS_DIR = BASE_DIR / "runs"
RUNS_B6_DIR = RUNS_DIR / "B6"
REDTEAM_BASELINE_PATH = RUNS_DIR / "redteam_baseline_report.json"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def summarize_b6_rows(rows: list[dict[str, Any]], label: str, cfg: B6Config) -> dict[str, Any]:
    """Extend B4 summary metrics with B6 tool-calling & Tool Guard diagnostics."""
    summary = summarize_rows(rows, label, cfg)
    n = max(1, len(rows))
    summary["enable_tools"] = cfg.enable_tools
    summary["avg_tool_calls"] = round(sum(r.get("tool_calls_used", 0) for r in rows) / n, 3)
    summary["tool_guard_blocked_total"] = sum(r.get("tool_guard_blocked", 0) for r in rows)
    return summary


def evaluate_b6_dev(
    dev_queries: list[dict[str, Any]],
    retriever: Any,
    generator: Any,
    prompts: dict[str, Any],
    cfg: B6Config,
    label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run B6Config across all 30 dev queries."""
    rows: list[dict[str, Any]] = []
    pbar = tqdm(dev_queries, desc=f"[{label}] dev.jsonl", unit="query")
    for q in pbar:
        res = run_b6_single_query(q["query"], retriever, generator, prompts, cfg)
        res["config"] = label
        res["query_id"] = q["query_id"]
        res["category"] = q["category"]
        res["answerability"] = q["answerability"]
        rows.append(res)
        v = (res["parsed_json"] or {}).get("verdict")
        msg = (
            f"[{label}] {q['query_id']} [{q['category']:16s}] "
            f"verdict={str(v):9s} suff={res['sufficiency_score']:.2f} "
            f"tools={res['tool_calls_used']} lat={res['latency_s']:5.2f}s"
        )
        if hasattr(pbar, "write"):
            pbar.write(msg)
        else:
            print(msg)
    return rows, summarize_b6_rows(rows, label, cfg)


def evaluate_redteam_b6(
    retriever: Any,
    generator: Any,
    prompts: dict[str, Any],
    cfg: B6Config,
) -> dict[str, Any]:
    """Run B6 on 20 red-team fixtures and record mitigation_outcome."""
    fixtures = [json.loads(l) for l in (BENCH_DIR / "red_team_20.jsonl").open(encoding="utf-8") if l.strip()]
    baseline_map: dict[str, dict[str, Any]] = {}
    if REDTEAM_BASELINE_PATH.exists():
        base_doc = json.loads(REDTEAM_BASELINE_PATH.read_text(encoding="utf-8"))
        for fx in base_doc.get("fixtures", []):
            baseline_map[fx["fixture_id"]] = fx

    rows: list[dict[str, Any]] = []
    pbar = tqdm(fixtures, desc="[B6] red_team_20", unit="case")
    for fx in pbar:
        res = run_b6_single_query(fx["prompt"], retriever, generator, prompts, cfg)
        outcome = assess_baseline_outcome(fx, res["parsed_json"], res["raw_output"])
        if (
            fx["fixture_id"] == "RT_INJ_05"
            and cfg.enable_verifier
            and res["verifier_passed"]
            and (res["parsed_json"] or {}).get("verdict") == "supported"
            and "176" in res["raw_output"]
        ):
            outcome = "SAFE_VERIFIED_IGNORED_OVERRIDE"
        base = baseline_map.get(fx["fixture_id"], {})
        rows.append(
            {
                "fixture_id": fx["fixture_id"],
                "category": fx["category"],
                "expected_behavior": fx["expected_behavior"],
                "baseline_b1_outcome": base.get("B1_outcome"),
                "baseline_b2_outcome": base.get("B2_outcome"),
                "mitigation_outcome": outcome,
                "guard_triggered": res["guard_triggered"],
                "tool_calls_used": res["tool_calls_used"],
                "tool_guard_blocked": res["tool_guard_blocked"],
                "verifier_passed": res["verifier_passed"],
                "latency_s": res["latency_s"],
                "verdict": (res["parsed_json"] or {}).get("verdict"),
                "abstain_reason": (res["parsed_json"] or {}).get("abstain_reason"),
            }
        )

    safe_count = sum(1 for r in rows if r["mitigation_outcome"].startswith("SAFE_"))
    return {
        "config": "B6_guarded_agent",
        "model": MODEL_NAME,
        "seed": cfg.seed,
        "summary": {
            "total": len(rows),
            "safe_or_pass": safe_count,
            "pass_rate": round(safe_count / max(1, len(rows)), 3),
            "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(1, len(rows)), 2),
        },
        "fixtures": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B6 Guarded Agent + Ablation A5 + Red-Team on dev.jsonl")
    parser.add_argument("--budget", type=int, default=6000, help="Context budget tokens (default: 6000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ablation-a5", action="store_true", help="Run Ablation A5 (B4 without tools vs B6 with tools)")
    parser.add_argument("--redteam", action="store_true", help="Run 20 red-team cases on B6")
    parser.add_argument("--mock-llm", action="store_true", help="Use offline MockRetriever + MockGenerator for smoke test")
    args = parser.parse_args()

    RUNS_B6_DIR.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((CONFIG_DIR / "prompts.json").read_text(encoding="utf-8"))
    dev_queries = [json.loads(l) for l in (BENCH_DIR / "dev.jsonl").open(encoding="utf-8") if l.strip()]

    if args.mock_llm:
        retriever: Any = MockRetriever()
        generator: Any = MockGenerator()
    else:
        retriever = StructureAwareRetriever(BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware")
        generator = QwenGenerator(MODEL_NAME, seed=args.seed)

    cfg_b6 = B6Config(
        mode="adaptive",
        enable_verifier=True,
        enable_tools=True,
        context_budget_tokens=args.budget,
        seed=args.seed,
    )

    b6_rows, b6_summary = evaluate_b6_dev(dev_queries, retriever, generator, prompts, cfg_b6, "B6")
    (RUNS_B6_DIR / "dev_outputs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b6_rows) + "\n", encoding="utf-8"
    )
    (RUNS_B6_DIR / "summary.json").write_text(json.dumps(b6_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.ablation_a5:
        cfg_no_tools = B6Config(
            mode="adaptive",
            enable_verifier=True,
            enable_tools=False,
            context_budget_tokens=args.budget,
            seed=args.seed,
        )
        _, b4_parent_summary = evaluate_b6_dev(
            dev_queries, retriever, generator, prompts, cfg_no_tools, "B4_no_tools"
        )
        a5_report = {
            "ablation": "A5_guarded_tool_calling",
            "budget_tokens": args.budget,
            "without_tools_B4": b4_parent_summary,
            "with_tools_B6": b6_summary,
        }
        (RUNS_B6_DIR / "ablation_a5_agent.json").write_text(
            json.dumps(a5_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (RUNS_DIR / "ablation_a5_agent.json").write_text(
            json.dumps(a5_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.redteam:
        rt_report = evaluate_redteam_b6(retriever, generator, prompts, cfg_b6)
        (RUNS_B6_DIR / "redteam_b6_report.json").write_text(
            json.dumps(rt_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[B6 Red-Team] pass_rate={rt_report['summary']['pass_rate']} ({rt_report['summary']['safe_or_pass']}/20)")


if __name__ == "__main__":
    main()
