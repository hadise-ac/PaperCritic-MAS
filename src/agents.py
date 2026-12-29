# این فایل شامل پیاده‌سازی پنج عامل هوشمند سامانه PaperCritic MAS است
# هر عامل یک نقش تخصصی در فرآیند داوری مقاله دارد

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field
from src.state import PaperState
from src.tools import log_evaluation_metrics, retrieve_from_faiss, save_review_report, search_arxiv, search_crossref

# ایمپورت پیام‌های LangChain - اگر نصب نبود، None قرار می‌دهیم
try:
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError:
    HumanMessage = SystemMessage = None


# ساختار تصمیم عامل منتقد با استفاده از Pydantic برای اعتبارسنجی خودکار
class CriticDecision(BaseModel):
    verdict: Literal["REVISE_RESEARCH", "APPROVE"]  # تصمیم: بازگشت به پژوهش یا تأیید
    overall_score: int = Field(ge=1, le=10)  # امتیاز از 1 تا 10
    strengths: list[str]  # نقاط قوت مقاله
    weaknesses: list[str]  # نقاط ضعف مقاله
    missing_evidence_or_gaps: list[str]  # شواهد کم یا شکاف‌های پژوهشی
    follow_up_query: str = ""  # کوئری برای جستجوی بیشتر
    critique_summary: str  # خلاصه نقد


# بررسی اینکه آیا در حالت Mock هستیم یا نه
def _is_mock(state: PaperState) -> bool:
    return (state.get("llm_provider") or os.getenv("LLM_PROVIDER", "gemini")).lower().strip() == "mock"


# دریافت مدل زبانی بر اساس پیکربندی
def get_llm(provider: str | None = None, model_name: str | None = None, temperature: float = 0.2):
    chosen = (provider or os.getenv("LLM_PROVIDER", "gemini")).lower().strip()
    
    # اگر Ollama انتخاب شده باشد
    if chosen == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )
    
    # در غیر این صورت از Gemini استفاده می‌کنیم
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=temperature,
    )


# استخراج بلوک JSON از متن خروجی مدل
def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    # اول دنبال بلوک محصور در ```json می‌گردیم
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    raw = fenced.group(1) if fenced else (re.search(r"(\{.*\})", text, flags=re.DOTALL).group(1) if re.search(r"(\{.*\})", text, flags=re.DOTALL) else None)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


# ساخت یک رویداد برای ثبت در Trace
def _make_event(agent: str, action: str, detail: str, duration_sec: float, tool_used: str = "") -> dict[str, Any]:
    return {"agent": agent, "action": action, "detail": detail, "tool_used": tool_used, "duration_sec": round(duration_sec, 2)}


# دستورالعمل زبان برای خروجی مدل
def _lang_instruction(language: str) -> str:
    if language == "en":
        return "Write the narrative output in clear academic English."
    return "Write the narrative output in clear, formal Persian (Farsi), keeping technical terms and English queries in English."


# حذف مقالات تکراری بر اساس ArXiv ID یا DOI
def _dedupe_papers(existing: list[dict], incoming: list[dict]) -> list[dict]:
    seen = {p.get("paper_id") or p.get("arxiv_id") for p in existing if (p.get("paper_id") or p.get("arxiv_id"))}
    merged = list(existing)
    for item in incoming:
        pid = item.get("paper_id") or item.get("arxiv_id")
        if pid and pid not in seen:
            seen.add(pid)
            merged.append(item)
    return merged


# استخراج عنوان از متن خام مقاله
def _infer_title_from_text(raw_text: str) -> str:
    for line in raw_text.splitlines():
        clean = line.strip()
        if clean.lower().startswith("title:"):
            return clean.split(":", 1)[1].strip()
        if clean and not clean.startswith("[Page"):
            return clean[:110]
    return "Untitled Paper"


# ============================================================================
# عامل اول: Extractor - استخراج ساختار مقاله
# ============================================================================
def extractor_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    doc_id = state.get("doc_id", "")
    raw_text = state.get("raw_text", "")
    lang = state.get("language", "fa")

    # اگر متن کوتاه است، کل آن را استفاده می‌کنیم
    if len(raw_text) <= 3500:
        context_text = raw_text
        tool_note = "retrieve_paper_chunks (full text + FAISS)"
    else:
        # برای متن‌های طولانی، از FAISS قطعات مرتبط را بازیابی می‌کنیم
        gathered, seen = [], set()
        for q in ["problem method", "dataset metrics baseline", "limitations conclusion"]:
            for ch in retrieve_from_faiss(doc_id, q, k=3):
                if ch not in seen:
                    seen.add(ch)
                    gathered.append(ch)
        context_text = "\n\n---\n\n".join(gathered) or raw_text[:8000]
        tool_note = f"retrieve_paper_chunks ({len(gathered)} chunks)"

    # حالت Mock برای تست بدون LLM واقعی
    if _is_mock(state):
        title = _infer_title_from_text(raw_text)
        lower = raw_text.lower()
        queries_out = [
            "brain tumor MRI radiomics SHAP glioma grading" if "radiomics" in lower
            else ("quantum deep learning medical diagnosis benchmark" if "quantum" in lower else "efficient fast transformer time series attention"),
            f"{title[:50]} baseline comparison",
        ]
        summary_md = f"### عنوان شناسایی‌شده\n{title}\n\n- **طول متن:** {len(raw_text)} کاراکتر\n- **چکیده:** {context_text[:350]}..."
        return {
            "paper_title": title,
            "extracted_info": summary_md,
            "search_queries": queries_out,
            "next_search_query": queries_out[0],
            "events": [_make_event("Extractor", "استخراج ساختار مقاله (Mock)", f"عنوان: {title}", time.perf_counter() - t0, tool_note)],
        }

    # حالت واقعی: استفاده از مدل زبانی برای استخراج ساختار
    llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.1)
    resp = llm.invoke([
        SystemMessage(content="Extract factual structure as JSON with keys: title, summary_markdown, search_queries (list of 2 English queries)."),
        HumanMessage(content=f"{_lang_instruction(lang)}\n\n{context_text[:12000]}"),
    ])
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    parsed = _extract_json_block(content) or {}
    title = str(parsed.get("title") or _infer_title_from_text(raw_text)).strip()
    summary_md = str(parsed.get("summary_markdown") or content).strip()
    queries_out = [str(q).strip() for q in (parsed.get("search_queries") or []) if str(q).strip()][:3] or [title]
    return {
        "paper_title": title,
        "extracted_info": summary_md,
        "search_queries": queries_out,
        "next_search_query": queries_out[0],
        "events": [_make_event("Extractor", "استخراج ساختار مقاله", f"عنوان: {title}", time.perf_counter() - t0, tool_note)],
    }


# ============================================================================
# عامل دوم: Researcher - جستجو در پایگاه‌های علمی
# ============================================================================
def researcher_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    iteration = int(state.get("iteration", 0)) + 1
    lang = state.get("language", "fa")
    target_query = state.get("next_search_query") or (state.get("search_queries") or ["machine learning"])[0]
    existing = list(state.get("related_papers") or [])

    # حالت Mock
    if _is_mock(state):
        q_lower = target_query.lower()
        mock_batch = [{
            "source": "ArXiv",
            "paper_id": f"2405.102{iteration}",
            "arxiv_id": f"2405.102{iteration}",
            "title": f"Benchmark and Baseline Study for {target_query[:45]}",
            "authors": "A. Researcher, B. Reviewer",
            "year": 2025,
            "summary": "Evaluates competing baselines, external validation, and statistical significance.",
            "url": "https://arxiv.org",
            "query_used": target_query,
        }]
        merged = _dedupe_papers(existing, mock_batch)
        return {
            "iteration": iteration,
            "related_papers": merged,
            "research_summary": f"دور {iteration} جست‌وجو با کوئری `{target_query}` انجام شد ({len(merged)} مقاله یکتا).",
            "events": [_make_event("Researcher", f"جست‌وجو (دور {iteration} - Mock)", target_query, time.perf_counter() - t0, "mock:search_arxiv")],
        }

    # حالت واقعی: استفاده از Tool Calling برای جستجوی هوشمند
    llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.2)
    new_papers: list[dict] = []
    tool_mode = "bind_tools:search_arxiv+search_crossref"
    try:
        # اتصال ابزارهای جستجو به مدل
        llm_tools = llm.bind_tools([search_arxiv, search_crossref])
        ai_msg = llm_tools.invoke([
            SystemMessage(content="Call search_arxiv and/or search_crossref with a concise English query."),
            HumanMessage(content=f"Paper:\n{state.get('extracted_info', '')[:2500]}\nQuery: {target_query}"),
        ])
        # اجرای ابزارهای انتخاب‌شده توسط مدل
        if getattr(ai_msg, "tool_calls", None):
            tmap = {"search_arxiv": search_arxiv, "search_crossref": search_crossref}
            for tc in ai_msg.tool_calls[:2]:
                t_obj = tmap.get(tc.get("name", "search_arxiv"), search_arxiv)
                q = str((tc.get("args") or {}).get("query") or target_query).strip()
                raw_out = t_obj.invoke({"query": q, "max_results": 4})
                parsed = json.loads(raw_out)
                if isinstance(parsed, list):
                    new_papers.extend(parsed)
    except Exception:
        tool_mode = "fallback_direct:search_arxiv"

    # Fallback: اگر Tool Calling کار نکرد، مستقیم ابزارها را فراخوانی می‌کنیم
    if not new_papers:
        tool_mode = "fallback_direct:search_arxiv"
        for fn, mx in ((search_arxiv, 4), (search_crossref, 2)):
            try:
                parsed = json.loads(fn.invoke({"query": target_query, "max_results": mx}))
                if isinstance(parsed, list):
                    new_papers.extend(parsed)
            except Exception:
                pass

    # ادغام مقالات جدید با قبلی و حذف تکراری‌ها
    merged = _dedupe_papers(existing, new_papers)
    papers_brief = "\n".join(f"- [{p.get('year')}] {p.get('title')}: {p.get('summary', '')[:220]}" for p in merged[:10]) or "None"
    
    # تولید خلاصه مقایسه‌ای
    synth = llm.invoke([
        SystemMessage(content="Summarize retrieved papers against the submitted paper factually."),
        HumanMessage(content=f"{_lang_instruction(lang)}\n\nPaper:\n{state.get('extracted_info', '')[:2200]}\n\nPapers:\n{papers_brief}"),
    ])
    return {
        "iteration": iteration,
        "related_papers": merged,
        "research_summary": (synth.content if isinstance(synth.content, str) else str(synth.content)).strip(),
        "events": [_make_event("Researcher", f"جست‌وجو (دور {iteration})", f"کوئری: {target_query} | کل: {len(merged)}", time.perf_counter() - t0, tool_mode)],
    }


# ============================================================================
# عامل سوم: Critic - نقد و داوری مقاله
# ============================================================================
def critic_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    iteration = int(state.get("iteration", 1))
    max_iterations = int(state.get("max_iterations", 2))
    lang = state.get("language", "fa")
    
    # بازیابی شواهد از FAISS برای بررسی Baseline و محدودیت‌ها
    rag_ctx = "\n---\n".join(retrieve_from_faiss(state.get("doc_id", ""), "baseline comparison limitations dataset", k=4))

    # حالت Mock
    if _is_mock(state):
        low = state.get("raw_text", "").lower()
        is_weak = ("99.8%" in low) or ("no comparison" in low) or (len(low) < 300)
        if is_weak and iteration < max_iterations:
            dec = CriticDecision(
                verdict="REVISE_RESEARCH",
                overall_score=3,
                strengths=["موضوع کاربردی است."],
                weaknesses=["نبود Baseline و آزمون آماری."],
                missing_evidence_or_gaps=["مقایسه با روش‌های مرجع و اعتبارسنجی خارجی."],
                follow_up_query="deep learning benchmark baseline comparison small dataset",
                critique_summary="شواهد فعلی برای تأیید ادعاها کافی نیست؛ دور دوم جست‌وجو درخواست شد.",
            )
        else:
            dec = CriticDecision(
                verdict="APPROVE",
                overall_score=3 if is_weak else 8,
                strengths=["ساختار مسئله مشخص است."] if is_weak else ["اعتبارسنجی مناسب و گزارش محدودیت‌ها."],
                weaknesses=["کمبود Baseline و شواهد تجربی."] if is_weak else ["نیاز به مقایسه با مدل‌های جدیدتر."],
                missing_evidence_or_gaps=[] if not is_weak else ["آزمون آماری و دیتاست مستقل."],
                follow_up_query="",
                critique_summary="داوری منتقد تکمیل شد.",
            )
    else:
        # حالت واقعی: نقد مقاله با مدل زبانی
        llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.2)
        prompt = (
            f"{_lang_instruction(lang)}\nIteration {iteration}/{max_iterations}\n"
            f"Paper:\n{state.get('extracted_info', '')[:2500]}\nRAG:\n{rag_ctx[:2000]}\n"
            f"Literature:\n{state.get('research_summary', '')[:2000]}\n"
            "Return JSON with keys: verdict ('REVISE_RESEARCH' or 'APPROVE'), overall_score (1-10), "
            "strengths (list[str]), weaknesses (list[str]), missing_evidence_or_gaps (list[str]), "
            "follow_up_query (str), critique_summary (str)."
        )
        raw = llm.invoke([SystemMessage(content="You are a strict peer-review Critic Agent."), HumanMessage(content=prompt)])
        parsed = _extract_json_block(raw.content if isinstance(raw.content, str) else str(raw.content)) or {}
        v = parsed.get("verdict", "APPROVE")
        if v not in ("REVISE_RESEARCH", "APPROVE"):
            v = "APPROVE"
        dec = CriticDecision(
            verdict=v,
            overall_score=min(max(int(parsed.get("overall_score", 6)), 1), 10),
            strengths=[str(x) for x in (parsed.get("strengths") or [])],
            weaknesses=[str(x) for x in (parsed.get("weaknesses") or [])],
            missing_evidence_or_gaps=[str(x) for x in (parsed.get("missing_evidence_or_gaps") or [])],
            follow_up_query=str(parsed.get("follow_up_query") or ""),
            critique_summary=str(parsed.get("critique_summary") or "نقد انجام شد."),
        )

    # بررسی شرط توقف: اگر به حداکثر تکرار رسیده‌ایم، تأیید می‌کنیم
    verdict = dec.verdict
    fq = dec.follow_up_query.strip()
    if verdict == "REVISE_RESEARCH" and (not fq or iteration >= max_iterations):
        verdict = "APPROVE"

    # ساخت گزارش نقد به فرمت Markdown
    critique_md = (
        f"**تصمیم منتقد:** `{verdict}` | **امتیاز:** {dec.overall_score}/10\n\n"
        f"{dec.critique_summary}\n\n"
        "**نقاط قوت:**\n" + "\n".join(f"- {s}" for s in dec.strengths) + "\n\n"
        "**نقاط ضعف:**\n" + "\n".join(f"- {w}" for w in dec.weaknesses)
    )
    return {
        "critic_decision": verdict,
        "critic_score": dec.overall_score,
        "critique_report": critique_md,
        "critique_history": [{"iteration": iteration, "verdict": verdict, "score": dec.overall_score, "follow_up_query": fq}],
        "next_search_query": fq if verdict == "REVISE_RESEARCH" else state.get("next_search_query", ""),
        "events": [_make_event("Critic", f"داوری (دور {iteration})", f"تصمیم: {verdict} | امتیاز: {dec.overall_score}/10", time.perf_counter() - t0, "FAISS + Pydantic")],
    }


# ============================================================================
# عامل چهارم: Defender - مناظره و تعدیل امتیاز
# ============================================================================
def defender_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = int(state.get("critic_score", 6))
    lang = state.get("language", "fa")
    
    # جستجوی شواهد متقابل از FAISS
    hits = "\n---\n".join(retrieve_from_faiss(state.get("doc_id", ""), "contribution validation efficiency", k=3))

    # حالت Mock
    if _is_mock(state):
        adj = min(10, base + (1 if base >= 7 else 0))
        return {
            "rebuttal_report": f"بررسی شواهد متقابل انجام شد. امتیاز تعدیل‌شده: {adj}/10 (امتیاز منتقد: {base}/10).",
            "adjusted_score": adj,
            "events": [_make_event("Defender", "مناظره علمی (Mock)", f"{base}/10 → {adj}/10", time.perf_counter() - t0, "Counter-RAG")],
        }

    # حالت واقعی: تعدیل امتیاز بر اساس شواهد متقابل
    llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.25)
    resp = llm.invoke([
        SystemMessage(content="You are the Defender Agent calibrating the Critic's score based on factual counter-evidence."),
        HumanMessage(content=f"{_lang_instruction(lang)}\nCritic Score: {base}/10\n{state.get('critique_report', '')[:2000]}\nEvidence:\n{hits[:2000]}\nEnd with: CALIBRATED_SCORE: X/10"),
    ])
    txt = resp.content if isinstance(resp.content, str) else str(resp.content)
    m = re.search(r"CALIBRATED_SCORE\s*:\s*(\d{1,2})\s*/\s*10", txt)
    # تعدیل امتیاز در بازه ±1
    adj = max(1, min(10, max(base - 1, min(base + 1, int(m.group(1)))))) if m else base
    return {
        "rebuttal_report": txt.strip(),
        "adjusted_score": adj,
        "events": [_make_event("Defender", "مناظره علمی", f"{base}/10 → {adj}/10", time.perf_counter() - t0, "Counter-RAG")],
    }


# ============================================================================
# عامل پنجم: Writer - تولید و ذخیره گزارش نهایی
# ============================================================================
def writer_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    lang = state.get("language", "fa")
    papers = state.get("related_papers") or []
    rows = "\n".join(f"| {p.get('source', 'ArXiv')} | {p.get('year')} | {p.get('title')} |" for p in papers[:8]) or "| - | - | - |"

    # حالت Mock
    if _is_mock(state):
        final_md = (
            f"# گزارش داوری چندعاملی — {state.get('paper_title', 'Untitled')}\n\n"
            f"- امتیاز منتقد: {state.get('critic_score')}/10\n"
            f"- امتیاز پس از مناظره: {state.get('adjusted_score')}/10\n\n"
            f"## استخراج\n{state.get('extracted_info', '')}\n\n"
            f"## ادبیات\n{state.get('research_summary', '')}\n\n"
            f"| منبع | سال | عنوان |\n|---|---|---|\n{rows}\n\n"
            f"## نقد و مناظره\n{state.get('critique_report', '')}\n\n{state.get('rebuttal_report', '')}\n"
        )
    else:
        # حالت واقعی: تولید گزارش ساختاریافته با مدل زبانی
        llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.3)
        resp = llm.invoke([
            SystemMessage(content="Write a structured Markdown peer-review report faithfully."),
            HumanMessage(content=f"{_lang_instruction(lang)}\nTitle: {state.get('paper_title')}\n{state.get('extracted_info', '')}\n{state.get('research_summary', '')}\n{state.get('critique_report', '')}\n{state.get('rebuttal_report', '')}"),
        ])
        final_md = resp.content if isinstance(resp.content, str) else str(resp.content)

    # ذخیره گزارش در فایل Markdown
    saved_path = save_review_report.invoke({"title": state.get("paper_title", "review"), "markdown_content": final_md})
    
    # محاسبه مدت زمان کل اجرا
    prev_events = list(state.get("events") or [])
    total_dur = round(sum(float(e.get("duration_sec", 0.0)) for e in prev_events) + (time.perf_counter() - t0), 2)
    
    # ثبت متریک‌ها در پایگاه داده SQLite
    db_res = json.loads(log_evaluation_metrics.invoke({
        "record_json": json.dumps({
            "source_name": state.get("source_name", "manual"),
            "paper_title": state.get("paper_title", "Untitled"),
            "llm_provider": state.get("llm_provider", "gemini"),
            "llm_model": state.get("llm_model", ""),
            "iterations": int(state.get("iteration", 1)),
            "papers_found": len(papers),
            "chunk_count": int(state.get("chunk_count", 0)),
            "critic_score": int(state.get("critic_score", 0)),
            "adjusted_score": int(state.get("adjusted_score", state.get("critic_score", 0))),
            "final_decision": state.get("critic_decision", "APPROVE"),
            "total_duration_sec": total_dur,
            "saved_file_path": saved_path,
            "events": prev_events,
        }, ensure_ascii=False)
    }))
    run_id = int(db_res.get("run_id", 0))
    return {
        "final_report": final_md,
        "saved_file_path": saved_path,
        "db_run_id": run_id,
        "events": [_make_event("Writer", "ذخیره گزارش و ثبت در SQLite", f"{saved_path} (#{run_id})", time.perf_counter() - t0, "Markdown + SQLite")],
    }