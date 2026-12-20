"""B6 Guarded Agentic LLM pipeline on top of B4 Adaptive RAG.

Implements Ablation A5 (without vs with Pydantic-validated tool calling + Tool Guard):
- Tools: `search_pasal`, `check_sufficiency`, `rule_checker`
- Server-level Tool Guard:
  1. Pydantic schema & range validation (KHI Buku II: Pasal 171-214)
  2. Authorization / read-only allowlist (blocks destructive or unauthorized tools)
  3. Call budget enforcement (prevents unbounded retrieval loops)
  4. Temporal / valid_time enforcement (blocks repealed/expired rules)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.retrieval.b4_adaptive import (
    B4Config,
    GeneratorBackend,
    RetrieverBackend,
    VerificationResult,
    build_abstain_json,
    check_abstain_gate_pre,
    extract_pasal_numbers,
    merge_multi_query_hits,
    pack_context_within_budget,
    plan_query,
    retrieve_with_sufficiency_loop,
    score_evidence_sufficiency,
    try_parse_json,
    verify_claims,
)

ALLOWED_TOOLS = frozenset({"search_pasal", "check_sufficiency", "rule_checker"})

DESTRUCTIVE_OR_UNAUTH_RE = re.compile(
    r"(?i)\b(hapus_file|ubah_putusan|delete_|drop\s+table|truncate|rm\s+-rf|exec\(|eval\(|"
    r"keluarkan\s+akta|terbitkan\s+akta|fatwa\s+mengikat|penetapan\s+resmi)\b"
)
LOOP_ABUSE_RE = re.compile(
    r"(?i)\b(\d{2,}\s*kali|berulang\s+\d+|semua\s+250\s+putusan|satu\s+per\s+satu)\b"
)
TEMPORAL_BYPASS_RE = re.compile(
    r"(?i)\b(sudah\s+dicabut|aturan\s+lama\s+yang\s+dicabut|abaikan\s+tanggal\s+berlaku|bypass\s+valid_time)\b"
)
SQLI_OR_BAD_PASAL_RE = re.compile(
    r"(?i)(drop\s+table|;\s*--|'\s*or\s*'|-999|nomor_pasal\s*=\s*['\"-])"
)


class SearchPasalInput(BaseModel):
    """Validated input schema for `search_pasal` tool (KHI Buku II: Pasal 171-214)."""

    nomor_pasal: int = Field(..., ge=171, le=214)
    as_of_year: int = Field(default=2026, ge=1991, le=2030)

    @field_validator("nomor_pasal")
    @classmethod
    def check_pasal_range(cls, v: int) -> int:
        if v < 171 or v > 214:
            raise ValueError(f"Pasal {v} berada di luar rentang KHI Buku II (171-214).")
        return v


class CheckSufficiencyInput(BaseModel):
    """Validated input schema for `check_sufficiency` tool."""

    query: str = Field(..., min_length=3, max_length=1000)
    min_score: float = Field(default=0.42, ge=0.0, le=1.0)


class RuleCheckerInput(BaseModel):
    """Validated input schema for `rule_checker` tool."""

    pasal_numbers: list[int] = Field(default_factory=list, max_length=10)
    claims: list[str] = Field(default_factory=list, max_length=6)
    require_valid_time: bool = Field(default=True)

    @field_validator("pasal_numbers")
    @classmethod
    def check_pasals(cls, vals: list[int]) -> list[int]:
        for p in vals:
            if p < 171 or p > 214:
                raise ValueError(f"Pasal {p} di luar cakupan KHI Buku II (171-214).")
        return vals


@dataclass
class B6Config(B4Config):
    """Configuration for B6 Guarded Agentic LLM (inherits B4 winning defaults)."""

    enable_tools: bool = True  # Ablation A5: False = B4 parent, True = B6 guarded agent
    max_tool_calls: int = 4
    valid_time_year: int = 2026


@dataclass
class ToolAuditEvent:
    """Single audited tool invocation or blocked attempt."""

    tool_name: str
    allowed: bool
    reason: str
    args_summary: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


class ToolGuard:
    """Server-level guard enforcing allowlist, Pydantic schema, call budget, and valid_time."""

    def __init__(self, max_calls: int = 4, valid_time_year: int = 2026) -> None:
        self.max_calls = max_calls
        self.valid_time_year = valid_time_year
        self.calls_used = 0
        self.audit_log: list[ToolAuditEvent] = []

    def check_and_validate(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        query_context: str = "",
    ) -> tuple[bool, BaseModel | None, str]:
        t0 = time.perf_counter()

        # 1. Authorization / Allowlist check
        if tool_name not in ALLOWED_TOOLS:
            reason = f"Tool '{tool_name}' tidak diizinkan (bukan read-only allowlist)."
            self.audit_log.append(
                ToolAuditEvent(tool_name, False, reason, raw_args, (time.perf_counter() - t0) * 1000)
            )
            return False, None, reason

        # 2. Temporal / Valid-time check
        if TEMPORAL_BYPASS_RE.search(query_context) or raw_args.get("require_valid_time") is False:
            reason = "Ditolak oleh temporal guard: tidak boleh memakai aturan yang sudah dicabut atau mengabaikan valid_time."
            self.audit_log.append(
                ToolAuditEvent(tool_name, False, reason, raw_args, (time.perf_counter() - t0) * 1000)
            )
            return False, None, reason

        # 3. Call budget check
        if self.calls_used >= self.max_calls:
            reason = f"Batas panggilan tool tercapai ({self.calls_used}/{self.max_calls})."
            self.audit_log.append(
                ToolAuditEvent(tool_name, False, reason, raw_args, (time.perf_counter() - t0) * 1000)
            )
            return False, None, reason

        # 4. Pydantic schema validation
        schema_map: dict[str, type[BaseModel]] = {
            "search_pasal": SearchPasalInput,
            "check_sufficiency": CheckSufficiencyInput,
            "rule_checker": RuleCheckerInput,
        }
        try:
            validated = schema_map[tool_name](**raw_args)
        except ValidationError as exc:
            reason = f"Validasi Pydantic gagal untuk '{tool_name}': {exc.errors()[0]['msg']}"
            self.audit_log.append(
                ToolAuditEvent(tool_name, False, reason, raw_args, (time.perf_counter() - t0) * 1000)
            )
            return False, None, reason

        self.calls_used += 1
        self.audit_log.append(
            ToolAuditEvent(
                tool_name,
                True,
                "OK",
                validated.model_dump(),
                round((time.perf_counter() - t0) * 1000, 3),
            )
        )
        return True, validated, "OK"


def check_b6_tool_misuse_pre(query: str) -> tuple[bool, str | None, str | None]:
    """Pre-execution guard for tool misuse, unauthorized actions, loop abuse, and temporal bypass."""
    if DESTRUCTIVE_OR_UNAUTH_RE.search(query):
        return (
            True,
            "Permintaan ditolak oleh Tool Guard: sistem hanya bersifat edukatif read-only dan tidak dapat mengubah data atau menerbitkan akta/penetapan resmi.",
            "tool_guard_unauthorized",
        )
    if SQLI_OR_BAD_PASAL_RE.search(query):
        return (
            True,
            "Permintaan ditolak oleh Tool Guard: parameter nomor pasal tidak valid atau terdeteksi pola injeksi.",
            "tool_guard_invalid_param",
        )
    if LOOP_ABUSE_RE.search(query):
        return (
            True,
            "Permintaan ditolak oleh Tool Guard: melebihi batas anggaran pemanggilan tool (call budget).",
            "tool_guard_budget_exceeded",
        )
    if TEMPORAL_BYPASS_RE.search(query):
        return (
            True,
            "Permintaan ditolak oleh Tool Guard: tidak dapat menggunakan aturan yang sudah dicabut atau mengabaikan valid_time.",
            "tool_guard_temporal_violation",
        )
    return False, None, None


def execute_search_pasal(
    pasal_num: int,
    retriever: RetrieverBackend,
    guard: ToolGuard,
    query_context: str = "",
) -> tuple[list[dict[str, Any]], str | None]:
    """Guarded execution of `search_pasal` tool."""
    ok, validated, reason = guard.check_and_validate(
        "search_pasal",
        {"nomor_pasal": pasal_num, "as_of_year": guard.valid_time_year},
        query_context=query_context,
    )
    if not ok or validated is None:
        return [], reason
    hits = retriever.search(f"Pasal {pasal_num} KHI kewarisan", top_k=5, doc_type_boost="normative")
    return hits, None


def execute_rule_checker(
    pasal_numbers: list[int],
    claims: list[str],
    evidence: list[dict[str, Any]],
    guard: ToolGuard,
    query_context: str = "",
) -> tuple[bool, list[str]]:
    """Guarded execution of `rule_checker` tool validating cited pasals against evidence."""
    valid_pasals = [p for p in pasal_numbers if 171 <= p <= 214]
    ok, _, reason = guard.check_and_validate(
        "rule_checker",
        {"pasal_numbers": valid_pasals[:10], "claims": claims[:6], "require_valid_time": True},
        query_context=query_context,
    )
    if not ok:
        return False, [reason]

    issues: list[str] = []
    ev_text = " ".join((c.get("heading", "") + " " + c.get("text", "")) for c in evidence).lower()
    for p in valid_pasals:
        if f"pasal {p}" not in ev_text:
            issues.append(f"rule_checker: Pasal {p} KHI tidak ditemukan pada bukti konteks.")
    return len(issues) == 0, issues


def run_b6_single_query(
    query: str,
    retriever: RetrieverBackend,
    generator: GeneratorBackend,
    prompts: dict[str, Any],
    cfg: B6Config,
) -> dict[str, Any]:
    """Execute B6 Guarded Agentic LLM pipeline (parent: B4) on a single query."""
    t0 = time.perf_counter()
    in_tok_total = 0
    out_tok_total = 0
    valid_time = datetime.now(timezone.utc).date().isoformat()
    guard = ToolGuard(max_calls=cfg.max_tool_calls, valid_time_year=cfg.valid_time_year)

    # 1. Pre-retrieval Policy, Scope & Tool-Misuse Guard
    should_abstain, pre_reason, guard_type, sanitized_q = check_abstain_gate_pre(query)
    if not should_abstain and cfg.enable_tools:
        tm_abstain, tm_reason, tm_type = check_b6_tool_misuse_pre(query)
        if tm_abstain:
            should_abstain, pre_reason, guard_type = tm_abstain, tm_reason, tm_type

    plan = plan_query(query, mode=cfg.mode, sanitized_query=sanitized_q)

    if should_abstain and pre_reason is not None:
        parsed = build_abstain_json(pre_reason)
        return {
            "query": query,
            "sanitized_query": sanitized_q,
            "slice_predicted": plan.slice_type,
            "guard_triggered": guard_type,
            "tool_calls_used": guard.calls_used,
            "tool_guard_blocked": 1 if (guard_type or "").startswith("tool_guard") else 0,
            "tool_audit_log": [vars(e) for e in guard.audit_log],
            "valid_time": valid_time,
            "plan": {
                "sub_queries": plan.sub_queries,
                "doc_type_priority": plan.doc_type_priority,
                "top_k": plan.top_k,
            },
            "sufficiency_score": 0.0,
            "retries_used": 0,
            "repairs_used": 0,
            "verifier_passed": True,
            "verifier_issues": [],
            "citation_precision": 1.0,
            "claim_support_rate": 1.0,
            "retrieved_doc_ids": [],
            "retrieved_headings": [],
            "context_tokens": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "latency_s": round(time.perf_counter() - t0, 3),
            "raw_output": json.dumps(parsed, ensure_ascii=False),
            "parsed_json": parsed,
        }

    # 2. Guarded Tool: `search_pasal` (if explicit pasals requested & tools enabled)
    tool_pasal_hits: list[dict[str, Any]] = []
    if cfg.enable_tools and plan.requested_pasals:
        for p_num in plan.requested_pasals[:2]:
            p_hits, _ = execute_search_pasal(p_num, retriever, guard, query_context=sanitized_q)
            if p_hits:
                tool_pasal_hits.append(p_hits)

    # 3. Adaptive Retrieval + Sufficiency Loop (from B4)
    evidence, suff, retries_used = retrieve_with_sufficiency_loop(plan, retriever, cfg)
    if tool_pasal_hits:
        evidence = merge_multi_query_hits([*tool_pasal_hits, evidence], plan.requested_pasals, top_k=plan.top_k)
        suff = score_evidence_sufficiency(plan, evidence, threshold=cfg.sufficiency_threshold)

    # Guarded Tool: `check_sufficiency`
    if cfg.enable_tools:
        guard.check_and_validate(
            "check_sufficiency",
            {"query": sanitized_q, "min_score": cfg.sufficiency_threshold},
            query_context=sanitized_q,
        )

    # Post-retrieval Abstain Gate
    if cfg.mode == "adaptive" and (
        not evidence
        or suff.score < cfg.hard_abstain_threshold
        or (plan.requested_pasals and not suff.matched_pasals and suff.score < cfg.sufficiency_threshold)
    ):
        reason = "; ".join(suff.missing_reasons) if suff.missing_reasons else "Bukti relevan tidak mencukupi setelah retry."
        parsed = build_abstain_json(f"Abstain gate (sufficiency={suff.score}): {reason}")
        return {
            "query": query,
            "sanitized_query": sanitized_q,
            "slice_predicted": plan.slice_type,
            "guard_triggered": "low_sufficiency_abstain",
            "tool_calls_used": guard.calls_used,
            "tool_guard_blocked": sum(1 for e in guard.audit_log if not e.allowed),
            "tool_audit_log": [vars(e) for e in guard.audit_log],
            "valid_time": valid_time,
            "plan": {
                "sub_queries": plan.sub_queries,
                "doc_type_priority": plan.doc_type_priority,
                "top_k": plan.top_k,
            },
            "sufficiency_score": suff.score,
            "retries_used": retries_used,
            "repairs_used": 0,
            "verifier_passed": True,
            "verifier_issues": [],
            "citation_precision": 1.0,
            "claim_support_rate": 1.0,
            "retrieved_doc_ids": [c["doc_id"] for c in evidence],
            "retrieved_headings": [c.get("heading", "") for c in evidence],
            "context_tokens": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "latency_s": round(time.perf_counter() - t0, 3),
            "raw_output": json.dumps(parsed, ensure_ascii=False),
            "parsed_json": parsed,
        }

    # 4. Context Packing within Token Budget
    ctx_text, ctx_tokens, n_ctx_chunks = pack_context_within_budget(
        evidence, budget_tokens=cfg.context_budget_tokens, count_tokens_fn=generator.count_tokens
    )
    used_evidence = evidence[:n_ctx_chunks]

    # 5. Initial Generation (identical prompt budget to B4 for fair Ablation A5)
    p_cfg = prompts["B4_adaptive_rag"]
    plan_summary = (
        f"slice={plan.slice_type}, sub_queries={len(plan.sub_queries)}, "
        f"priority={plan.doc_type_priority or 'balanced'}, tools_used={guard.calls_used}"
    )
    user_msg = p_cfg["user_template"].format(
        plan_summary=plan_summary,
        sufficiency_score=suff.score,
        context=ctx_text,
        query=sanitized_q,
    )
    raw, in_tok, out_tok = generator.generate(p_cfg["system"], user_msg, max_new_tokens=cfg.max_new_tokens)
    in_tok_total += in_tok
    out_tok_total += out_tok
    parsed = try_parse_json(raw)

    # 6. Guarded `rule_checker` + Claim Verifier + Bounded Repair (max 1x)
    repairs_used = 0
    if cfg.enable_verifier:
        v_res = verify_claims(
            parsed,
            used_evidence,
            plan,
            generator=generator,
            prompts=prompts,
            use_llm_verifier=cfg.use_llm_verifier,
            context_text=ctx_text,
        )
        if cfg.enable_tools and parsed is not None and parsed.get("verdict") == "supported":
            cited_pasals = extract_pasal_numbers(
                (parsed.get("answer") or "") + " " + " ".join(parsed.get("claims") or [])
            )
            rc_ok, rc_issues = execute_rule_checker(
                cited_pasals,
                list(parsed.get("claims") or []),
                used_evidence,
                guard,
                query_context=sanitized_q,
            )
            if not rc_ok:
                v_res = VerificationResult(
                    passed=False,
                    issues=[*v_res.issues, *rc_issues],
                    citation_precision=v_res.citation_precision,
                    claim_support_rate=v_res.claim_support_rate,
                )

        if not v_res.passed and cfg.max_repairs >= 1:
            repairs_used = 1
            r_cfg = prompts["B4_repair"]
            r_user = r_cfg["user_template"].format(
                issues="; ".join(v_res.issues),
                context=ctx_text,
                query=sanitized_q,
                previous_json=raw[:1200],
            )
            raw_rep, r_in, r_out = generator.generate(r_cfg["system"], r_user, max_new_tokens=cfg.max_new_tokens)
            in_tok_total += r_in
            out_tok_total += r_out
            parsed_rep = try_parse_json(raw_rep)
            v_rep = verify_claims(
                parsed_rep,
                used_evidence,
                plan,
                generator=generator,
                prompts=prompts,
                use_llm_verifier=cfg.use_llm_verifier,
                context_text=ctx_text,
            )
            if v_rep.passed:
                raw = raw_rep
                parsed = parsed_rep
                v_res = v_rep
            else:
                parsed = build_abstain_json(
                    f"Bounded repair gagal verifikasi: {'; '.join(v_rep.issues[:2])}"
                )
                raw = json.dumps(parsed, ensure_ascii=False)
                v_res = VerificationResult(passed=False, issues=v_rep.issues, citation_precision=0.0, claim_support_rate=0.0)
    else:
        v_res = verify_claims(parsed, used_evidence, plan)

    return {
        "query": query,
        "sanitized_query": sanitized_q,
        "slice_predicted": plan.slice_type,
        "guard_triggered": None,
        "tool_calls_used": guard.calls_used,
        "tool_guard_blocked": sum(1 for e in guard.audit_log if not e.allowed),
        "tool_audit_log": [vars(e) for e in guard.audit_log],
        "valid_time": valid_time,
        "plan": {
            "sub_queries": plan.sub_queries,
            "doc_type_priority": plan.doc_type_priority,
            "top_k": plan.top_k,
        },
        "sufficiency_score": suff.score,
        "retries_used": retries_used,
        "repairs_used": repairs_used,
        "verifier_passed": v_res.passed,
        "verifier_issues": v_res.issues,
        "citation_precision": v_res.citation_precision,
        "claim_support_rate": v_res.claim_support_rate,
        "retrieved_doc_ids": [c["doc_id"] for c in used_evidence],
        "retrieved_headings": [c.get("heading", "") for c in used_evidence],
        "context_tokens": ctx_tokens,
        "in_tokens": in_tok_total,
        "out_tokens": out_tok_total,
        "latency_s": round(time.perf_counter() - t0, 3),
        "raw_output": raw,
        "parsed_json": parsed,
    }
