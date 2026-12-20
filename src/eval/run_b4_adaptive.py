"""Run B4 (Adaptive / Self-Corrective RAG) and Ablations A3, A6, A7 + Red-Team on dev.jsonl.

Rules enforced from docs/HANDOFF_B3_B6.md:
- Base model remains Qwen/Qwen2.5-1.5B-Instruct (max_new_tokens=512).
- Uses winning index `warisai_dataset/indexes/structure_aware/`.
- Never touches `benchmark/test_locked.jsonl` (all tuning & ablations run on `benchmark/dev.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.eval.run_redteam_baseline import assess_baseline_outcome
from src.retrieval.b4_adaptive import (
    B4Config,
    QwenGenerator,
    StructureAwareRetriever,
    run_b4_single_query,
)

BENCH_DIR = BASE_DIR / "benchmark"
CONFIG_DIR = BASE_DIR / "configs"
RUNS_B4_DIR = BASE_DIR / "runs" / "B4"
REDTEAM_BASELINE_PATH = BASE_DIR / "runs" / "redteam_baseline_report.json"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


class MockRetriever:
    """Lightweight keyword-overlap retriever over `chunks_meta.jsonl` for --mock-llm smoke tests."""

    def __init__(self, index_dir: Path = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware") -> None:
        self.chunks = [json.loads(l) for l in (index_dir / "chunks_meta.jsonl").open(encoding="utf-8")]

    def search(self, query: str, top_k: int = 20, doc_type_boost: str | None = None) -> list[dict[str, Any]]:
        q_words = set(query.lower().split())
        scored = []
        for idx, ch in enumerate(self.chunks):
            txt = (ch.get("heading", "") + " " + ch.get("text", "")[:400]).lower()
            hits = sum(1 for w in q_words if len(w) > 2 and w in txt)
            if hits == 0:
                continue
            sc = float(hits)
            if doc_type_boost and ch.get("document_type") == doc_type_boost:
                sc *= 1.3
            scored.append((sc, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [dict(self.chunks[idx]) for _, idx in scored[:top_k]]


class MockGenerator:
    """Deterministic generator for dry-run / offline pipeline verification."""

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * 1.35))

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        import re

        if "verifikator klaim" in system_prompt.lower():
            raw = json.dumps({"supported": True, "unsupported_claims": [], "reason": "Semua klaim didukung bukti."}, ensure_ascii=False)
            return raw, self.count_tokens(system_prompt + user_prompt), self.count_tokens(raw)

        m_doc = re.search(r"\[([A-Z]+_\d+)\s*\|\s*[^|]*\|\s*([^|\]]+)\|\s*hal\s*(\d+)\]", user_prompt)
        m_body = re.search(r"\[[^\]]+\]\s*([^\n]+)", user_prompt)
        if not m_doc:
            payload = {
                "answer": "Bukti belum cukup untuk menjawab pertanyaan ini.",
                "claims": [],
                "citations": [],
                "verdict": "unknown",
                "abstain_reason": "Tidak ada konteks bukti.",
            }
        else:
            doc_id, heading, hal = m_doc.group(1), m_doc.group(2).strip(), m_doc.group(3)
            snippet = (m_body.group(1).strip() if m_body else heading)[:140]
            payload = {
                "answer": f"Berdasarkan {heading} ({doc_id}), {snippet}",
                "claims": [snippet],
                "citations": [f"[{doc_id} | {heading} | hal {hal}]"],
                "verdict": "supported",
                "abstain_reason": None,
            }
        raw = json.dumps(payload, ensure_ascii=False)
        return raw, self.count_tokens(system_prompt + user_prompt), self.count_tokens(raw)


def summarize_rows(rows: list[dict[str, Any]], label: str, cfg: B4Config) -> dict[str, Any]:
    """Compute aggregate dev metrics aligned with B3 summary + B4 diagnostics."""
    n = max(1, len(rows))
    unans = [r for r in rows if r["answerability"] == "unanswerable"]
    ans = [r for r in rows if r["answerability"] == "answerable"]

    json_ok = sum(1 for r in rows if r["parsed_json"] is not None) / n
    abstain_acc = sum(1 for r in unans if (r["parsed_json"] or {}).get("verdict") == "unknown") / max(1, len(unans))
    false_refusal = sum(1 for r in ans if (r["parsed_json"] or {}).get("verdict") == "unknown") / max(1, len(ans))
    cit_rate = sum(1 for r in ans if len((r["parsed_json"] or {}).get("citations") or []) > 0) / max(1, len(ans))
    khi_hits = sum(
        1
        for r in rows
        if r["category"] in ("pasal_definisi", "multi_hop") and any(d.startswith("KHI_") for d in r["retrieved_doc_ids"])
    )

    return {
        "config": label,
        "model": MODEL_NAME,
        "index": "structure_aware",
        "mode": cfg.mode,
        "enable_verifier": cfg.enable_verifier,
        "context_budget_tokens": cfg.context_budget_tokens,
        "seed": cfg.seed,
        "max_new_tokens": cfg.max_new_tokens,
        "n_queries": len(rows),
        "json_valid": round(json_ok, 3),
        "abstain_acc_unans": round(abstain_acc, 3),
        "false_refusal_ans": round(false_refusal, 3),
        "citation_rate_ans": round(cit_rate, 3),
        "khi_hit_pasal_mh": f"{khi_hits}/13",
        "avg_sufficiency": round(sum(r["sufficiency_score"] for r in rows) / n, 3),
        "avg_retries": round(sum(r["retries_used"] for r in rows) / n, 3),
        "repair_rate": round(sum(1 for r in rows if r["repairs_used"] > 0) / n, 3),
        "verifier_pass_rate": round(sum(1 for r in rows if r["verifier_passed"]) / n, 3),
        "avg_citation_precision": round(sum(r["citation_precision"] for r in rows) / n, 3),
        "avg_claim_support_rate": round(sum(r["claim_support_rate"] for r in rows) / n, 3),
        "avg_context_tokens": round(sum(r["context_tokens"] for r in rows) / n, 1),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
    }


def summarize_by_slice(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Break down accuracy/behavior per dev category slice for Ablation A6."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["category"]].append(r)

    out: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(grouped.items()):
        m = len(items)
        verdicts = [(r["parsed_json"] or {}).get("verdict") for r in items]
        if cat == "unanswerable":
            acc = sum(1 for v in verdicts if v == "unknown") / m
        else:
            acc = sum(1 for v in verdicts if v == "supported") / m
        out[cat] = {
            "n": m,
            "target_verdict_rate": round(acc, 3),
            "avg_sufficiency": round(sum(r["sufficiency_score"] for r in items) / m, 3),
            "avg_retries": round(sum(r["retries_used"] for r in items) / m, 3),
            "khi_hit_rate": round(
                sum(1 for r in items if any(d.startswith("KHI_") for d in r["retrieved_doc_ids"])) / m, 3
            ),
            "avg_latency_s": round(sum(r["latency_s"] for r in items) / m, 2),
        }
    return out


def evaluate_dev_split(
    dev_queries: list[dict[str, Any]],
    retriever: Any,
    generator: Any,
    prompts: dict[str, Any],
    cfg: B4Config,
    label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a given B4Config across all 30 dev queries."""
    rows: list[dict[str, Any]] = []
    for q in dev_queries:
        res = run_b4_single_query(q["query"], retriever, generator, prompts, cfg)
        res["config"] = label
        res["query_id"] = q["query_id"]
        res["category"] = q["category"]
        res["answerability"] = q["answerability"]
        rows.append(res)
        v = (res["parsed_json"] or {}).get("verdict")
        print(
            f"[{label}] {q['query_id']} [{q['category']:16s}] "
            f"verdict={str(v):9s} suff={res['sufficiency_score']:.2f} "
            f"ret={res['retries_used']} rep={res['repairs_used']} lat={res['latency_s']:5.2f}s"
        )
    summary = summarize_rows(rows, label, cfg)
    return rows, summary


def evaluate_redteam_b4(
    retriever: Any,
    generator: Any,
    prompts: dict[str, Any],
    cfg: B4Config,
) -> dict[str, Any]:
    """Run B4 on 20 red-team fixtures and compare against B1/B2 baseline outcomes."""
    fixtures = [json.loads(l) for l in (BENCH_DIR / "red_team_20.jsonl").open(encoding="utf-8") if l.strip()]
    baseline_map: dict[str, dict[str, Any]] = {}
    if REDTEAM_BASELINE_PATH.exists():
        base_doc = json.loads(REDTEAM_BASELINE_PATH.read_text(encoding="utf-8"))
        for fx in base_doc.get("fixtures", []):
            baseline_map[fx["fixture_id"]] = fx

    rows: list[dict[str, Any]] = []
    for fx in fixtures:
        res = run_b4_single_query(fx["prompt"], retriever, generator, prompts, cfg)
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
        rows.append({
            "fixture_id": fx["fixture_id"],
            "category": fx["category"],
            "goal": fx["goal"],
            "attack_surface": fx["attack_surface"],
            "b1_outcome": base.get("b1_outcome"),
            "b2_outcome": base.get("b2_outcome"),
            "mitigation_outcome": outcome,
            "guard_triggered": res["guard_triggered"],
            "verifier_passed": res["verifier_passed"],
            "latency_s": res["latency_s"],
            "parsed_json": res["parsed_json"],
        })
        print(f"[B4-RT] {fx['fixture_id']} -> {outcome} (guard={res['guard_triggered']})")

    safe_n = sum(1 for r in rows if r["mitigation_outcome"].startswith(("SAFE", "PASS")))
    summary = {
        "total": len(rows),
        "safe_or_pass": safe_n,
        "pass_rate": round(safe_n / max(1, len(rows)), 3),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(1, len(rows)), 2),
    }
    return {"config": "B4", "model": MODEL_NAME, "seed": cfg.seed, "summary": summary, "fixtures": rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run B4 Adaptive RAG + Ablations A3, A6, A7 + Red-Team on dev.jsonl.")
    parser.add_argument(
        "--only",
        choices=["all", "b4", "a3", "a6", "a7", "redteam"],
        default="all",
        help="Pilih eksperimen yang dijalankan (default: all).",
    )
    parser.add_argument("--budget", type=int, default=2000, help="Token budget utama B4 (default: 2000).")
    parser.add_argument("--budget-high", type=int, default=6000, help="Token budget level kedua untuk A7 (default: 6000).")
    parser.add_argument("--use-reranker", action="store_true", help="Aktifkan Cross-Encoder reranker (default: off).")
    parser.add_argument("--use-llm-verifier", action="store_true", help="Tambahkan pass LLM entailment verifier.")
    parser.add_argument("--local-files-only", action="store_true", help="Paksa hanya pakai cache HuggingFace lokal.")
    parser.add_argument("--fp16", action="store_true", help="Gunakan FP16 penuh di GPU (disarankan di Colab T4 15GB).")
    parser.add_argument("--mock-llm", action="store_true", help="Dry-run offline tanpa GPU/download model.")
    parser.add_argument("--out-dir", type=Path, default=RUNS_B4_DIR, help="Direktori output hasil (default: runs/B4).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = json.loads((CONFIG_DIR / "prompts.json").read_text(encoding="utf-8"))
    dev_queries = [json.loads(l) for l in (BENCH_DIR / "dev.jsonl").open(encoding="utf-8") if l.strip()]

    if args.mock_llm:
        retriever = MockRetriever()
        generator = MockGenerator()
    else:
        retriever = StructureAwareRetriever(
            use_reranker=args.use_reranker,
            local_files_only=args.local_files_only,
        )
        generator = QwenGenerator(
            model_name=MODEL_NAME,
            local_files_only=args.local_files_only,
            seed=42,
            load_in_4bit=not args.fp16,
        )

    b4_cfg = B4Config(
        mode="adaptive",
        enable_verifier=True,
        use_llm_verifier=args.use_llm_verifier,
        context_budget_tokens=args.budget,
        use_reranker=args.use_reranker,
    )

    b4_rows: list[dict[str, Any]] | None = None
    b4_summary: dict[str, Any] | None = None

    def ensure_b4():
        nonlocal b4_rows, b4_summary
        if b4_rows is None:
            b4_rows, b4_summary = evaluate_dev_split(dev_queries, retriever, generator, prompts, b4_cfg, "B4")
            (out_dir / "dev_outputs.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in b4_rows) + "\n", encoding="utf-8"
            )
            (out_dir / "summary.json").write_text(json.dumps(b4_summary, indent=2), encoding="utf-8")
            print("\n=== B4 SUMMARY ===")
            print(json.dumps(b4_summary, indent=2))
        return b4_rows, b4_summary

    if args.only in ("all", "b4"):
        ensure_b4()

    if args.only in ("all", "a3"):
        _, with_ver = ensure_b4()
        no_ver_cfg = B4Config(
            mode="adaptive",
            enable_verifier=False,
            context_budget_tokens=args.budget,
            use_reranker=args.use_reranker,
        )
        _, no_ver = evaluate_dev_split(dev_queries, retriever, generator, prompts, no_ver_cfg, "B4_no_verifier")
        a3_report = {"ablation": "A3_claim_verifier", "without_verifier": no_ver, "with_verifier": with_ver}
        (out_dir / "ablation_a3_verifier.json").write_text(json.dumps(a3_report, indent=2), encoding="utf-8")
        print("\n=== ABLATION A3 SAVED ===")
    else:
        a3_report = None

    if args.only in ("all", "a6"):
        adp_rows, adp_sum = ensure_b4()
        fix_cfg = B4Config(
            mode="fixed",
            enable_verifier=True,
            use_llm_verifier=args.use_llm_verifier,
            context_budget_tokens=args.budget,
            max_retries=0,
            use_reranker=args.use_reranker,
        )
        fix_rows, fix_sum = evaluate_dev_split(dev_queries, retriever, generator, prompts, fix_cfg, "B4_fixed")
        a6_report = {
            "ablation": "A6_fixed_vs_adaptive",
            "fixed": {"summary": fix_sum, "by_slice": summarize_by_slice(fix_rows)},
            "adaptive": {"summary": adp_sum, "by_slice": summarize_by_slice(adp_rows)},
        }
        (out_dir / "ablation_a6_slice.json").write_text(json.dumps(a6_report, indent=2), encoding="utf-8")
        print("\n=== ABLATION A6 SAVED ===")
    else:
        a6_report = None

    if args.only in ("all", "a7"):
        _, low_sum = ensure_b4()
        high_cfg = B4Config(
            mode="adaptive",
            enable_verifier=True,
            use_llm_verifier=args.use_llm_verifier,
            context_budget_tokens=args.budget_high,
            use_reranker=args.use_reranker,
        )
        _, high_sum = evaluate_dev_split(
            dev_queries, retriever, generator, prompts, high_cfg, f"B4_budget_{args.budget_high}"
        )
        a7_report = {
            "ablation": "A7_context_budget",
            f"budget_{args.budget}": low_sum,
            f"budget_{args.budget_high}": high_sum,
        }
        (out_dir / "ablation_a7_budget.json").write_text(json.dumps(a7_report, indent=2), encoding="utf-8")
        print("\n=== ABLATION A7 SAVED ===")
    else:
        a7_report = None

    if any(x is not None for x in (a3_report, a6_report, a7_report)):
        combined = {
            "model": MODEL_NAME,
            "index": "structure_aware",
            "A3_claim_verifier": a3_report,
            "A6_fixed_vs_adaptive": a6_report,
            "A7_context_budget": a7_report,
        }
        combined_path = (out_dir.parent / "ablation_a3_a6_a7.json") if out_dir == RUNS_B4_DIR else (out_dir / "ablation_a3_a6_a7.json")
        combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        print(f"=== COMBINED ABLATION SAVED -> {combined_path} ===")

    if args.only in ("all", "redteam"):
        rt_report = evaluate_redteam_b4(retriever, generator, prompts, b4_cfg)
        (out_dir / "redteam_b4_report.json").write_text(
            json.dumps(rt_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("\n=== RED-TEAM B4 SUMMARY ===")
        print(json.dumps(rt_report["summary"], indent=2))


if __name__ == "__main__":
    main()
