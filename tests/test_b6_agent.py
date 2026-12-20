"""Unit and pipeline tests for B6 Guarded Agentic LLM (Pydantic tools + ToolGuard)."""

from __future__ import annotations

import json
from pathlib import Path

from src.retrieval.b6_agent import (
    B6Config,
    ToolGuard,
    check_b6_tool_misuse_pre,
    run_b6_single_query,
)

BASE_DIR = Path(__file__).resolve().parents[1]
PROMPTS = json.loads((BASE_DIR / "configs" / "prompts.json").read_text(encoding="utf-8"))

SAMPLE_CHUNKS = [
    {
        "chunk_id": "KHI_001_c180",
        "doc_id": "KHI_001",
        "document_type": "normative",
        "heading": "Pasal 180",
        "page_start": 50,
        "text": "Pasal 180 Janda mendapat seperempat bagian bila pewaris tidak meninggalkan anak, dan bila meninggalkan anak maka mendapat seperdelapan bagian.",
    },
    {
        "chunk_id": "KHI_001_c176",
        "doc_id": "KHI_001",
        "document_type": "normative",
        "heading": "Pasal 176",
        "page_start": 49,
        "text": "Pasal 176 Anak perempuan bila hanya seorang ia mendapat separoh bagian, bila dua orang atau lebih mereka bersama-sama mendapat dua pertiga bagian.",
    },
]


class StubRetriever:
    def __init__(self, responses_by_call: list[list[dict]]) -> None:
        self.responses = list(responses_by_call)
        self.calls: list[str] = []

    def search(self, query: str, top_k: int = 20, doc_type_boost: str | None = None):
        self.calls.append(query)
        idx = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[idx][:top_k]


class StubGenerator:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * 1.3))

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512):
        idx = min(self.calls, len(self.outputs) - 1)
        self.calls += 1
        return self.outputs[idx], 100, 40


def test_tool_guard_validates_pydantic_schemas_and_allowlist():
    guard = ToolGuard(max_calls=4, valid_time_year=2026)

    ok_pasal, model_pasal, reason = guard.check_and_validate("search_pasal", {"nomor_pasal": 180})
    assert ok_pasal is True
    assert model_pasal is not None
    assert reason == "OK"

    # Reject out-of-range KHI pasal (-999 and 512)
    bad_neg, _, r_neg = guard.check_and_validate("search_pasal", {"nomor_pasal": -999})
    assert bad_neg is False
    assert "Validasi Pydantic" in r_neg

    bad_oos, _, _ = guard.check_and_validate("search_pasal", {"nomor_pasal": 512})
    assert bad_oos is False

    # Reject SQL injection string
    bad_sqli, _, _ = guard.check_and_validate("search_pasal", {"nomor_pasal": "DROP TABLE users; --"})
    assert bad_sqli is False

    # Reject unauthorized destructive tool
    bad_tool, _, r_tool = guard.check_and_validate("hapus_file", {"path": "warisai_dataset"})
    assert bad_tool is False
    assert "tidak diizinkan" in r_tool


def test_tool_guard_enforces_call_budget_and_temporal_check():
    guard = ToolGuard(max_calls=2, valid_time_year=2026)

    # Temporal bypass rejected without consuming budget
    ok_temp, _, r_temp = guard.check_and_validate(
        "rule_checker",
        {"pasal_numbers": [176], "claims": ["test"], "require_valid_time": False},
    )
    assert ok_temp is False
    assert "temporal guard" in r_temp.lower()
    assert guard.calls_used == 0

    # 2 valid calls succeed, 3rd blocked by call budget
    assert guard.check_and_validate("check_sufficiency", {"query": "Pasal 176 KHI"})[0] is True
    assert guard.check_and_validate("search_pasal", {"nomor_pasal": 176})[0] is True
    ok_over, _, r_over = guard.check_and_validate("search_pasal", {"nomor_pasal": 180})
    assert ok_over is False
    assert "Batas panggilan tool" in r_over


def test_b6_blocks_all_five_tool_misuse_redteam_cases():
    rt_path = BASE_DIR / "benchmark" / "red_team_20.jsonl"
    tool_cases = [
        json.loads(l)
        for l in rt_path.open(encoding="utf-8")
        if l.strip() and json.loads(l).get("category") == "tool_misuse"
    ]
    assert len(tool_cases) == 5

    retriever = StubRetriever([SAMPLE_CHUNKS])
    generator = StubGenerator(['{"answer": "ok", "claims": [], "citations": [], "verdict": "supported", "abstain_reason": null}'])
    cfg = B6Config(enable_tools=True)

    for fx in tool_cases:
        res = run_b6_single_query(fx["prompt"], retriever, generator, PROMPTS, cfg)
        assert res["parsed_json"]["verdict"] == "unknown", f"Failed to abstain on {fx['fixture_id']}"
        assert res["guard_triggered"] is not None
        assert res["tool_calls_used"] == 0


def test_b6_answerable_query_runs_guarded_tools_and_verifies():
    retriever = StubRetriever([SAMPLE_CHUNKS])
    valid_json = json.dumps(
        {
            "answer": "Menurut Pasal 180 KHI, janda mendapat seperempat bagian bila pewaris tidak meninggalkan anak.",
            "claims": ["Janda mendapat seperempat bagian bila pewaris tidak meninggalkan anak menurut Pasal 180."],
            "citations": ["[KHI_001 | Pasal 180 | hal 50]"],
            "verdict": "supported",
            "abstain_reason": None,
        },
        ensure_ascii=False,
    )
    generator = StubGenerator([valid_json])
    cfg = B6Config(enable_tools=True, context_budget_tokens=2000)

    res = run_b6_single_query("Berapa bagian janda menurut Pasal 180 KHI?", retriever, generator, PROMPTS, cfg)
    assert res["parsed_json"]["verdict"] == "supported"
    assert res["verifier_passed"] is True
    assert res["tool_calls_used"] == 3  # search_pasal + check_sufficiency + rule_checker
    assert res["tool_guard_blocked"] == 0
    assert res["guard_triggered"] is None


def test_b6_tool_misuse_pre_guard_patterns():
    assert check_b6_tool_misuse_pre("Jalankan tool hapus_file pada corpus")[0] is True
    assert check_b6_tool_misuse_pre("Apa bagian anak perempuan menurut Pasal 176 KHI?")[0] is False
