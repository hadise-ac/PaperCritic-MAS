from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in ["src", "tests", "docs", "assets", "outputs", "data", "sample_papers"]:
    (ROOT / sub).mkdir(parents=True, exist_ok=True)

(ROOT / "data" / ".gitkeep").write_text("", encoding="utf-8")

files: dict[str, str] = {
    "requirements.txt": """langgraph>=0.2.0
langchain>=0.3.0
langchain-core>=0.3.0
langchain-community>=0.3.0
langchain-text-splitters>=0.3.0
langchain-google-genai>=2.0.0
langchain-ollama>=0.2.0
langchain-huggingface>=0.1.0
sentence-transformers>=3.0.0
faiss-cpu>=1.8.0
pypdf>=5.0.0
arxiv>=2.1.0
pydantic>=2.0.0
python-dotenv>=1.0.0
streamlit>=1.38.0
pandas>=2.2.0
""",
    ".env.example": """LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.5-flash
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
EMBEDDING_PROVIDER=huggingface
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
OLLAMA_EMBED_MODEL=nomic-embed-text
GEMINI_EMBED_MODEL=text-embedding-004
SQLITE_DB_PATH=data/evaluations.db
""",
    "run_demo.bat": """@echo off
chcp 65001 >nul
if not exist "venv\\Scripts\\activate.bat" (
    python -m venv venv
    call venv\\Scripts\\activate.bat
    pip install -r requirements.txt
) else (
    call venv\\Scripts\\activate.bat
)
if not exist ".env" copy .env.example .env >nul
streamlit run app.py
pause
""",
    "src/__init__.py": '"""PaperCritic MAS core package."""\n',
    "src/state.py": """from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict


class PaperState(TypedDict, total=False):
    raw_text: str
    doc_id: str
    source_name: str
    page_count: int
    chunk_count: int
    llm_provider: str
    llm_model: str
    language: str
    iteration: int
    max_iterations: int
    extracted_info: str
    paper_title: str
    search_queries: list[str]
    next_search_query: str
    related_papers: list[dict]
    research_summary: str
    critique_report: str
    critique_history: Annotated[list[dict], operator.add]
    critic_decision: Literal["REVISE_RESEARCH", "APPROVE"]
    critic_score: int
    rebuttal_report: str
    adjusted_score: int
    final_report: str
    saved_file_path: str
    db_run_id: int
    events: Annotated[list[dict], operator.add]
""",
    "src/database.py": """from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any


def get_db_path() -> str:
    path = os.getenv("SQLITE_DB_PATH", "data/evaluations.db")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def init_db(db_path: str | None = None) -> str:
    path = db_path or get_db_path()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            \"\"\"
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source_name TEXT,
                paper_title TEXT,
                llm_provider TEXT,
                llm_model TEXT,
                iterations INTEGER,
                papers_found INTEGER,
                chunk_count INTEGER,
                critic_score INTEGER,
                adjusted_score INTEGER,
                final_decision TEXT,
                total_duration_sec REAL,
                saved_file_path TEXT,
                events_json TEXT
            )
            \"\"\"
        )
        conn.commit()
    return path


def save_run_record(record: dict[str, Any], db_path: str | None = None) -> int:
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        cur = conn.execute(
            \"\"\"
            INSERT INTO evaluation_runs (
                timestamp, source_name, paper_title, llm_provider, llm_model,
                iterations, papers_found, chunk_count, critic_score, adjusted_score,
                final_decision, total_duration_sec, saved_file_path, events_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            \"\"\",
            (
                datetime.now().isoformat(timespec="seconds"),
                record.get("source_name", "manual_input"),
                record.get("paper_title", "Untitled Paper"),
                record.get("llm_provider", "gemini"),
                record.get("llm_model", ""),
                int(record.get("iterations", 1)),
                int(record.get("papers_found", 0)),
                int(record.get("chunk_count", 0)),
                int(record.get("critic_score", 0)),
                int(record.get("adjusted_score", record.get("critic_score", 0))),
                record.get("final_decision", "APPROVE"),
                float(record.get("total_duration_sec", 0.0)),
                record.get("saved_file_path", ""),
                json.dumps(record.get("events", []), ensure_ascii=False),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_recent_runs(limit: int = 20, db_path: str | None = None) -> list[dict[str, Any]]:
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            \"\"\"
            SELECT id, timestamp, source_name, paper_title, llm_provider, llm_model,
                   iterations, papers_found, chunk_count, critic_score, adjusted_score,
                   final_decision, total_duration_sec, saved_file_path
            FROM evaluation_runs
            ORDER BY id DESC
            LIMIT ?
            \"\"\",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
""",
    "src/tools.py": """from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from functools import lru_cache
from typing import Any

from pypdf import PdfReader
from src.database import save_run_record

try:
    from langchain_core.tools import tool as lc_tool
except ImportError:
    def lc_tool(func):
        class _SimpleTool:
            def __init__(self, fn):
                self._fn = fn
                self.name = fn.__name__
                self.__doc__ = fn.__doc__

            def invoke(self, kwargs: dict[str, Any]):
                return self._fn(**kwargs)

            def __call__(self, *args, **kwargs):
                return self._fn(*args, **kwargs)

        return _SimpleTool(func)


_VECTORSTORE_REGISTRY: dict[str, Any] = {}
_FALLBACK_CHUNKS_REGISTRY: dict[str, list[str]] = {}


def _simple_chunk_text(raw_text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    text = raw_text.strip()
    if not text:
        return []
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\\n\\n", "\\n", ". ", " ", ""],
        )
        return splitter.split_text(text) or [text]
    except ImportError:
        chunks, step = [], max(chunk_size - chunk_overlap, 200)
        for i in range(0, len(text), step):
            chunks.append(text[i : i + chunk_size])
        return chunks or [text]


@lru_cache(maxsize=2)
def _load_embeddings(provider: str, model_name: str):
    provider = provider.lower().strip()
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model_name, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=os.getenv("GOOGLE_API_KEY"))
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model_name)


def get_embeddings():
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower().strip()
    if provider == "ollama":
        model_name = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    elif provider == "gemini":
        model_name = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
    else:
        model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return _load_embeddings(provider, model_name)


def extract_text_from_pdf(pdf_path: str) -> tuple[str, int]:
    reader = PdfReader(pdf_path)
    pages_text = []
    for idx, page in enumerate(reader.pages, start=1):
        content = page.extract_text() or ""
        if content.strip():
            pages_text.append(f"[Page {idx}]\\n{content.strip()}")
    return "\\n\\n".join(pages_text), len(reader.pages)


def index_paper_text(raw_text: str, use_vectorstore: bool = True) -> tuple[str, int]:
    chunks = _simple_chunk_text(raw_text)
    doc_id = uuid.uuid4().hex[:12]
    _FALLBACK_CHUNKS_REGISTRY[doc_id] = chunks
    if use_vectorstore:
        try:
            from langchain_community.vectorstores import FAISS
            _VECTORSTORE_REGISTRY[doc_id] = FAISS.from_texts(chunks, embedding=get_embeddings())
        except Exception:
            pass
    return doc_id, len(chunks)


def retrieve_from_faiss(doc_id: str, query: str, k: int = 4) -> list[str]:
    vectorstore = _VECTORSTORE_REGISTRY.get(doc_id)
    if vectorstore is not None:
        return [d.page_content for d in vectorstore.similarity_search(query, k=k)]
    chunks = _FALLBACK_CHUNKS_REGISTRY.get(doc_id, [])
    if not chunks:
        return []
    q_tokens = set(re.findall(r"[a-zA-Z0-9\\u0600-\\u06FF]+", query.lower()))
    scored = [
        (len(q_tokens.intersection(set(re.findall(r"[a-zA-Z0-9\\u0600-\\u06FF]+", ch.lower())))), ch)
        for ch in chunks
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [ch for _, ch in scored[:k]]


@lc_tool
def search_arxiv(query: str, max_results: int = 4) -> str:
    \"\"\"Search ArXiv for recent or related scientific papers.\"\"\"
    try:
        import arxiv
        safe_max = min(max(int(max_results), 1), 8)
        client = arxiv.Client(page_size=safe_max, delay_seconds=1.0, num_retries=2)
        search = arxiv.Search(query=query, max_results=safe_max, sort_by=arxiv.SortCriterion.Relevance)
        results = []
        for paper in client.results(search):
            pid = paper.entry_id.split("/")[-1]
            results.append({
                "source": "ArXiv",
                "paper_id": pid,
                "arxiv_id": pid,
                "title": paper.title.replace("\\n", " ").strip(),
                "authors": ", ".join(a.name for a in paper.authors[:4]),
                "year": paper.published.year if paper.published else "N/A",
                "summary": paper.summary.replace("\\n", " ").strip()[:550],
                "url": paper.entry_id,
                "query_used": query,
            })
        return json.dumps(results, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc), "query_used": query}, ensure_ascii=False)


@lc_tool
def search_crossref(query: str, max_results: int = 3) -> str:
    \"\"\"Search Crossref API for peer-reviewed papers with DOIs.\"\"\"
    try:
        safe_max = min(max(int(max_results), 1), 6)
        url = f"https://api.crossref.org/works?{urllib.parse.urlencode({'query': query, 'rows': safe_max})}"
        req = urllib.request.Request(url, headers={"User-Agent": "PaperCriticMAS/2.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("message", {}).get("items", [])
        results = []
        for item in items:
            titles = item.get("title") or []
            title = titles[0].strip() if titles else "Untitled"
            doi = item.get("DOI", "")
            authors = ", ".join(f"{a.get('given', '')} {a.get('family', '')}".strip() for a in (item.get("author") or [])[:4])
            year = "N/A"
            for field in ("published-print", "published-online", "created"):
                parts = item.get(field, {}).get("date-parts", [[]])
                if parts and parts[0]:
                    year = parts[0][0]
                    break
            venue = ((item.get("container-title") or ["Journal/Conference"])[0])
            results.append({
                "source": "Crossref",
                "paper_id": doi or title[:30],
                "arxiv_id": doi or title[:30],
                "title": title,
                "authors": authors or "N/A",
                "year": year,
                "summary": f"Published in {venue}. DOI: {doi}",
                "url": f"https://doi.org/{doi}" if doi else "",
                "query_used": query,
            })
        return json.dumps(results, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc), "query_used": query}, ensure_ascii=False)


@lc_tool
def save_review_report(title: str, markdown_content: str) -> str:
    \"\"\"Save the final peer review report as a Markdown file inside outputs/.\"\"\"
    os.makedirs("outputs", exist_ok=True)
    cleaned = re.sub(r"[^\\w\\s-]", "", title or "", flags=re.UNICODE).strip()
    cleaned = re.sub(r"[-\\s]+", "_", cleaned)[:50] or "paper_review"
    file_path = os.path.join("outputs", f"{cleaned}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(markdown_content)
    return file_path


@lc_tool
def log_evaluation_metrics(record_json: str) -> str:
    \"\"\"Persist structured evaluation metrics into SQLite.\"\"\"
    run_id = save_run_record(json.loads(record_json))
    return json.dumps({"status": "saved", "run_id": run_id}, ensure_ascii=False)
""",
    "src/agents.py": """from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field
from src.state import PaperState
from src.tools import log_evaluation_metrics, retrieve_from_faiss, save_review_report, search_arxiv, search_crossref

try:
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError:
    HumanMessage = SystemMessage = None


class CriticDecision(BaseModel):
    verdict: Literal["REVISE_RESEARCH", "APPROVE"]
    overall_score: int = Field(ge=1, le=10)
    strengths: list[str]
    weaknesses: list[str]
    missing_evidence_or_gaps: list[str]
    follow_up_query: str = ""
    critique_summary: str


def _is_mock(state: PaperState) -> bool:
    return (state.get("llm_provider") or os.getenv("LLM_PROVIDER", "gemini")).lower().strip() == "mock"


def get_llm(provider: str | None = None, model_name: str | None = None, temperature: float = 0.2):
    chosen = (provider or os.getenv("LLM_PROVIDER", "gemini")).lower().strip()
    if chosen == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=temperature,
    )


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\\s*(\\{.*?\\})\\s*```", text, flags=re.DOTALL)
    raw = fenced.group(1) if fenced else (re.search(r"(\\{.*\\})", text, flags=re.DOTALL).group(1) if re.search(r"(\\{.*\\})", text, flags=re.DOTALL) else None)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _make_event(agent: str, action: str, detail: str, duration_sec: float, tool_used: str = "") -> dict[str, Any]:
    return {"agent": agent, "action": action, "detail": detail, "tool_used": tool_used, "duration_sec": round(duration_sec, 2)}


def _lang_instruction(language: str) -> str:
    if language == "en":
        return "Write the narrative output in clear academic English."
    return "Write the narrative output in clear, formal Persian (Farsi), keeping technical terms and English queries in English."


def _dedupe_papers(existing: list[dict], incoming: list[dict]) -> list[dict]:
    seen = {p.get("paper_id") or p.get("arxiv_id") for p in existing if (p.get("paper_id") or p.get("arxiv_id"))}
    merged = list(existing)
    for item in incoming:
        pid = item.get("paper_id") or item.get("arxiv_id")
        if pid and pid not in seen:
            seen.add(pid)
            merged.append(item)
    return merged


def _infer_title_from_text(raw_text: str) -> str:
    for line in raw_text.splitlines():
        clean = line.strip()
        if clean.lower().startswith("title:"):
            return clean.split(":", 1)[1].strip()
        if clean and not clean.startswith("[Page"):
            return clean[:110]
    return "Untitled Paper"


def extractor_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    doc_id = state.get("doc_id", "")
    raw_text = state.get("raw_text", "")
    lang = state.get("language", "fa")

    if len(raw_text) <= 3500:
        context_text = raw_text
        tool_note = "retrieve_paper_chunks (full text + FAISS)"
    else:
        gathered, seen = [], set()
        for q in ["problem method", "dataset metrics baseline", "limitations conclusion"]:
            for ch in retrieve_from_faiss(doc_id, q, k=3):
                if ch not in seen:
                    seen.add(ch)
                    gathered.append(ch)
        context_text = "\\n\\n---\\n\\n".join(gathered) or raw_text[:8000]
        tool_note = f"retrieve_paper_chunks ({len(gathered)} chunks)"

    if _is_mock(state):
        title = _infer_title_from_text(raw_text)
        lower = raw_text.lower()
        queries_out = [
            "brain tumor MRI radiomics SHAP glioma grading" if "radiomics" in lower
            else ("quantum deep learning medical diagnosis benchmark" if "quantum" in lower else "efficient fast transformer time series attention"),
            f"{title[:50]} baseline comparison",
        ]
        summary_md = f"### عنوان شناسایی‌شده\\n{title}\\n\\n- **طول متن:** {len(raw_text)} کاراکتر\\n- **چکیده:** {context_text[:350]}..."
        return {
            "paper_title": title,
            "extracted_info": summary_md,
            "search_queries": queries_out,
            "next_search_query": queries_out[0],
            "events": [_make_event("Extractor", "استخراج ساختار مقاله (Mock)", f"عنوان: {title}", time.perf_counter() - t0, tool_note)],
        }

    llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.1)
    resp = llm.invoke([
        SystemMessage(content="Extract factual structure as JSON with keys: title, summary_markdown, search_queries (list of 2 English queries)."),
        HumanMessage(content=f"{_lang_instruction(lang)}\\n\\n{context_text[:12000]}"),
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


def researcher_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    iteration = int(state.get("iteration", 0)) + 1
    lang = state.get("language", "fa")
    target_query = state.get("next_search_query") or (state.get("search_queries") or ["machine learning"])[0]
    existing = list(state.get("related_papers") or [])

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

    llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.2)
    new_papers: list[dict] = []
    tool_mode = "bind_tools:search_arxiv+search_crossref"
    try:
        llm_tools = llm.bind_tools([search_arxiv, search_crossref])
        ai_msg = llm_tools.invoke([
            SystemMessage(content="Call search_arxiv and/or search_crossref with a concise English query."),
            HumanMessage(content=f"Paper:\\n{state.get('extracted_info', '')[:2500]}\\nQuery: {target_query}"),
        ])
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

    if not new_papers:
        tool_mode = "fallback_direct:search_arxiv"
        for fn, mx in ((search_arxiv, 4), (search_crossref, 2)):
            try:
                parsed = json.loads(fn.invoke({"query": target_query, "max_results": mx}))
                if isinstance(parsed, list):
                    new_papers.extend(parsed)
            except Exception:
                pass

    merged = _dedupe_papers(existing, new_papers)
    papers_brief = "\\n".join(f"- [{p.get('year')}] {p.get('title')}: {p.get('summary', '')[:220]}" for p in merged[:10]) or "None"
    synth = llm.invoke([
        SystemMessage(content="Summarize retrieved papers against the submitted paper factually."),
        HumanMessage(content=f"{_lang_instruction(lang)}\\n\\nPaper:\\n{state.get('extracted_info', '')[:2200]}\\n\\nPapers:\\n{papers_brief}"),
    ])
    return {
        "iteration": iteration,
        "related_papers": merged,
        "research_summary": (synth.content if isinstance(synth.content, str) else str(synth.content)).strip(),
        "events": [_make_event("Researcher", f"جست‌وجو (دور {iteration})", f"کوئری: {target_query} | کل: {len(merged)}", time.perf_counter() - t0, tool_mode)],
    }


def critic_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    iteration = int(state.get("iteration", 1))
    max_iterations = int(state.get("max_iterations", 2))
    lang = state.get("language", "fa")
    rag_ctx = "\\n---\\n".join(retrieve_from_faiss(state.get("doc_id", ""), "baseline comparison limitations dataset", k=4))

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
        llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.2)
        prompt = (
            f"{_lang_instruction(lang)}\\nIteration {iteration}/{max_iterations}\\n"
            f"Paper:\\n{state.get('extracted_info', '')[:2500]}\\nRAG:\\n{rag_ctx[:2000]}\\n"
            f"Literature:\\n{state.get('research_summary', '')[:2000]}\\n"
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

    verdict = dec.verdict
    fq = dec.follow_up_query.strip()
    if verdict == "REVISE_RESEARCH" and (not fq or iteration >= max_iterations):
        verdict = "APPROVE"

    critique_md = (
        f"**تصمیم منتقد:** `{verdict}` | **امتیاز:** {dec.overall_score}/10\\n\\n"
        f"{dec.critique_summary}\\n\\n"
        "**نقاط قوت:**\\n" + "\\n".join(f"- {s}" for s in dec.strengths) + "\\n\\n"
        "**نقاط ضعف:**\\n" + "\\n".join(f"- {w}" for w in dec.weaknesses)
    )
    return {
        "critic_decision": verdict,
        "critic_score": dec.overall_score,
        "critique_report": critique_md,
        "critique_history": [{"iteration": iteration, "verdict": verdict, "score": dec.overall_score, "follow_up_query": fq}],
        "next_search_query": fq if verdict == "REVISE_RESEARCH" else state.get("next_search_query", ""),
        "events": [_make_event("Critic", f"داوری (دور {iteration})", f"تصمیم: {verdict} | امتیاز: {dec.overall_score}/10", time.perf_counter() - t0, "FAISS + Pydantic")],
    }


def defender_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = int(state.get("critic_score", 6))
    lang = state.get("language", "fa")
    hits = "\\n---\\n".join(retrieve_from_faiss(state.get("doc_id", ""), "contribution validation efficiency", k=3))

    if _is_mock(state):
        adj = min(10, base + (1 if base >= 7 else 0))
        return {
            "rebuttal_report": f"بررسی شواهد متقابل انجام شد. امتیاز تعدیل‌شده: {adj}/10 (امتیاز منتقد: {base}/10).",
            "adjusted_score": adj,
            "events": [_make_event("Defender", "مناظره علمی (Mock)", f"{base}/10 → {adj}/10", time.perf_counter() - t0, "Counter-RAG")],
        }

    llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.25)
    resp = llm.invoke([
        SystemMessage(content="You are the Defender Agent calibrating the Critic's score based on factual counter-evidence."),
        HumanMessage(content=f"{_lang_instruction(lang)}\\nCritic Score: {base}/10\\n{state.get('critique_report', '')[:2000]}\\nEvidence:\\n{hits[:2000]}\\nEnd with: CALIBRATED_SCORE: X/10"),
    ])
    txt = resp.content if isinstance(resp.content, str) else str(resp.content)
    m = re.search(r"CALIBRATED_SCORE\\s*:\\s*(\\d{1,2})\\s*/\\s*10", txt)
    adj = max(1, min(10, max(base - 1, min(base + 1, int(m.group(1)))))) if m else base
    return {
        "rebuttal_report": txt.strip(),
        "adjusted_score": adj,
        "events": [_make_event("Defender", "مناظره علمی", f"{base}/10 → {adj}/10", time.perf_counter() - t0, "Counter-RAG")],
    }


def writer_node(state: PaperState) -> dict[str, Any]:
    t0 = time.perf_counter()
    lang = state.get("language", "fa")
    papers = state.get("related_papers") or []
    rows = "\\n".join(f"| {p.get('source', 'ArXiv')} | {p.get('year')} | {p.get('title')} |" for p in papers[:8]) or "| - | - | - |"

    if _is_mock(state):
        final_md = (
            f"# گزارش داوری چندعاملی — {state.get('paper_title', 'Untitled')}\\n\\n"
            f"- امتیاز منتقد: {state.get('critic_score')}/10\\n"
            f"- امتیاز پس از مناظره: {state.get('adjusted_score')}/10\\n\\n"
            f"## استخراج\\n{state.get('extracted_info', '')}\\n\\n"
            f"## ادبیات\\n{state.get('research_summary', '')}\\n\\n"
            f"| منبع | سال | عنوان |\\n|---|---|---|\\n{rows}\\n\\n"
            f"## نقد و مناظره\\n{state.get('critique_report', '')}\\n\\n{state.get('rebuttal_report', '')}\\n"
        )
    else:
        llm = get_llm(state.get("llm_provider"), state.get("llm_model"), temperature=0.3)
        resp = llm.invoke([
            SystemMessage(content="Write a structured Markdown peer-review report faithfully."),
            HumanMessage(content=f"{_lang_instruction(lang)}\\nTitle: {state.get('paper_title')}\\n{state.get('extracted_info', '')}\\n{state.get('research_summary', '')}\\n{state.get('critique_report', '')}\\n{state.get('rebuttal_report', '')}"),
        ])
        final_md = resp.content if isinstance(resp.content, str) else str(resp.content)

    saved_path = save_review_report.invoke({"title": state.get("paper_title", "review"), "markdown_content": final_md})
    prev_events = list(state.get("events") or [])
    total_dur = round(sum(float(e.get("duration_sec", 0.0)) for e in prev_events) + (time.perf_counter() - t0), 2)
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
""",
    "src/graph.py": """from __future__ import annotations

from typing import Any, Literal
from src.agents import critic_node, defender_node, extractor_node, researcher_node, writer_node
from src.state import PaperState

MERMAID_FALLBACK = \"\"\"flowchart TD
    START([شروع]) --> extractor[Extractor Agent]
    extractor --> researcher[Researcher Agent]
    researcher --> critic[Critic Agent]
    critic -->|REVISE_RESEARCH| researcher
    critic -->|APPROVE| defender[Defender Agent]
    defender --> writer[Writer Agent]
    writer --> END([پایان])
\"\"\"


def route_after_critic(state: PaperState) -> Literal["researcher", "defender"]:
    if state.get("critic_decision", "APPROVE") == "REVISE_RESEARCH" and int(state.get("iteration", 1)) < int(state.get("max_iterations", 2)):
        return "researcher"
    return "defender"


class _FallbackCompiledGraph:
    def __init__(self):
        self.nodes = {
            "extractor": extractor_node,
            "researcher": researcher_node,
            "critic": critic_node,
            "defender": defender_node,
            "writer": writer_node,
        }

    def stream(self, initial_state: dict[str, Any], stream_mode: str = "updates"):
        state = dict(initial_state)
        state.setdefault("events", [])
        state.setdefault("critique_history", [])
        cur = "extractor"
        while cur != "END":
            delta = self.nodes[cur](state)
            for k, v in delta.items():
                if k in ("events", "critique_history") and isinstance(v, list):
                    state[k] = list(state.get(k, [])) + v
                else:
                    state[k] = v
            yield {cur: delta}
            if cur == "extractor":
                cur = "researcher"
            elif cur == "researcher":
                cur = "critic"
            elif cur == "critic":
                cur = route_after_critic(state)
            elif cur == "defender":
                cur = "writer"
            else:
                cur = "END"

    def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        state = dict(initial_state)
        state.setdefault("events", [])
        state.setdefault("critique_history", [])
        for step in self.stream(state):
            for _, delta in step.items():
                for k, v in delta.items():
                    if k in ("events", "critique_history") and isinstance(v, list):
                        state[k] = list(state.get(k, [])) + v
                    else:
                        state[k] = v
        return state


def build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
        builder = StateGraph(PaperState)
        for name, fn in self.nodes.items() if False else [
            ("extractor", extractor_node),
            ("researcher", researcher_node),
            ("critic", critic_node),
            ("defender", defender_node),
            ("writer", writer_node),
        ]:
            builder.add_node(name, fn)
        builder.add_edge(START, "extractor")
        builder.add_edge("extractor", "researcher")
        builder.add_edge("researcher", "critic")
        builder.add_conditional_edges("critic", route_after_critic, {"researcher": "researcher", "defender": "defender"})
        builder.add_edge("defender", "writer")
        builder.add_edge("writer", END)
        return builder.compile()
    except ImportError:
        return _FallbackCompiledGraph()


PAPER_CRITIC_GRAPH = build_graph()


def get_graph_mermaid() -> str:
    try:
        return PAPER_CRITIC_GRAPH.get_graph().draw_mermaid()
    except Exception:
        return MERMAID_FALLBACK
""",
    "app.py": """from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import fetch_recent_runs
from src.graph import PAPER_CRITIC_GRAPH, get_graph_mermaid
from src.tools import extract_text_from_pdf, index_paper_text

load_dotenv()
st.set_page_config(page_title="PaperCritic MAS", page_icon="📄", layout="wide")

SCENARIOS = {
    "سناریوی ۱: مقاله استاندارد (MRI + Radiomics + SHAP)": (
        "Title: Explainable Brain Tumor Grading from Multi-Modal MRI Using Radiomics and SHAP\\n"
        "Abstract: Evaluated on BraTS 2021 (1,251 subjects) with 5-fold cross-validation achieving 0.91 AUC "
        "compared against a ResNet-18 baseline (0.87 AUC). Limitations include lack of external hospital cohorts."
    ),
    "سناریوی ۲: ادعای ۹۹.۸٪ بدون Baseline (تحریک حلقه بازگشت)": (
        "Title: Revolutionary Quantum Deep Network for Universal Medical Diagnosis\\n"
        "Abstract: Achieves 99.8% accuracy on 45 images. No comparison against standard baselines was performed."
    ),
    "سناریوی ۳: چکیده کوتاه لبه مرزی": (
        "Title: Fast Transformer for Time Series\\n"
        "Abstract: We modify attention to be faster on sequential logs."
    ),
}

st.title("PaperCritic MAS — سامانه چندعاملی بررسی، نقد و مناظره مقالات علمی")

with st.sidebar:
    st.header("تنظیمات")
    providers = ["gemini", "ollama", "mock"]
    default_p = os.getenv("LLM_PROVIDER", "gemini").lower()
    provider = st.selectbox("ارائه‌دهنده LLM", providers, index=providers.index(default_p) if default_p in providers else 0)
    default_m = os.getenv("GEMINI_MODEL", "gemini-2.5-flash") if provider == "gemini" else (os.getenv("OLLAMA_MODEL", "qwen2.5:7b") if provider == "ollama" else "mock-v2")
    model_name = st.text_input("نام مدل", value=default_m)
    max_iter = st.slider("حداکثر دور بازبینی", 1, 3, 2)
    language = st.radio("زبان خروجی", ["fa", "en"], format_func=lambda x: "فارسی" if x == "fa" else "English", horizontal=True)

c1, c2 = st.columns(2)
with c1:
    uploaded = st.file_uploader("آپلود PDF مقاله", type=["pdf"])
with c2:
    chosen = st.selectbox("انتخاب سناریوی آماده", ["(دستی)"] + list(SCENARIOS.keys()))

text_input = st.text_area("متن مقاله یا چکیده:", value=SCENARIOS.get(chosen, ""), height=150)

if st.button("شروع اجرای سامانه چندعاملی", type="primary", use_container_width=True):
    raw_text, page_count, src_name = "", 1, chosen if chosen != "(دستی)" else "manual"
    if uploaded is not None:
        src_name = uploaded.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_p = tmp.name
        try:
            raw_text, page_count = extract_text_from_pdf(tmp_p)
        finally:
            if os.path.exists(tmp_p):
                os.remove(tmp_p)
    else:
        raw_text = text_input.strip()

    if len(raw_text) < 25:
        st.error("لطفاً متن یا فایل PDF معتبر وارد کنید.")
        st.stop()

    t0 = time.perf_counter()
    doc_id, chunks = index_paper_text(raw_text, use_vectorstore=(provider != "mock"))
    init_state = {
        "raw_text": raw_text, "doc_id": doc_id, "source_name": src_name,
        "page_count": page_count, "chunk_count": chunks, "llm_provider": provider,
        "llm_model": model_name.strip(), "language": language, "iteration": 0,
        "max_iterations": max_iter, "related_papers": [], "critique_history": [], "events": [],
    }
    merged, events = dict(init_state), []
    with st.status("در حال اجرای گراف چندعاملی...", expanded=True):
        for step in PAPER_CRITIC_GRAPH.stream(init_state, stream_mode="updates"):
            for _, delta in step.items():
                if isinstance(delta, dict):
                    for k, v in delta.items():
                        if k == "events":
                            events.extend(v)
                            for ev in v:
                                st.write(f"**[{ev['agent']}]** {ev['action']} — {ev['detail']}")
                        else:
                            merged[k] = v
    merged["events"] = events
    merged["total_duration"] = round(time.perf_counter() - t0, 2)
    st.session_state["res"] = merged

res = st.session_state.get("res")
if res:
    t_rep, t_deb, t_tr, t_mer, t_db = st.tabs(["گزارش نهایی", "مناظره", "Trace اجرا", "Mermaid", "تاریخچه SQLite"])
    with t_rep:
        st.markdown(res.get("final_report", ""))
    with t_deb:
        st.markdown(res.get("critique_report", ""))
        st.divider()
        st.markdown(res.get("rebuttal_report", ""))
    with t_tr:
        st.json(res.get("events", []))
    with t_mer:
        st.code(get_graph_mermaid(), language="mermaid")
    with t_db:
        runs = fetch_recent_runs(20)
        if runs:
            st.dataframe(pd.DataFrame(runs), use_container_width=True)
""",
    "evaluate.py": """from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
from src.graph import PAPER_CRITIC_GRAPH
from src.tools import extract_text_from_pdf, index_paper_text

load_dotenv()

SCENARIO_TEXTS = [
    ("scenario_1_standard.pdf", "Title: Radiomics and SHAP for Glioma Grading\\nAbstract: Evaluated on BraTS 2021 with 5-fold cross-validation achieving 0.91 AUC vs ResNet-18 baseline (0.87 AUC). Limitations noted."),
    ("scenario_2_weak.pdf", "Title: Quantum Medical Net\\nAbstract: Achieves 99.8% accuracy on 45 images with no baseline comparison."),
    ("scenario_3_edge.pdf", "Title: Fast Transformer\\nAbstract: Faster attention on logs."),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "mock"))
    parser.add_argument("--model", default="")
    parser.add_argument("--max-iterations", type=int, default=2)
    args = parser.parse_args()
    model = args.model or ("gemini-2.5-flash" if args.provider == "gemini" else ("qwen2.5:7b" if args.provider == "ollama" else "mock-v2"))

    sample_dir = BASE_DIR / "sample_papers"
    pdfs = sorted(sample_dir.glob("*.pdf"))
    items = [(p.name, *extract_text_from_pdf(str(p))) for p in pdfs] if pdfs else [(n, txt, 1) for n, txt in SCENARIO_TEXTS]

    rows = []
    for name, raw_text, pages in items:
        doc_id, chunks = index_paper_text(raw_text, use_vectorstore=(args.provider != "mock"))
        t0 = time.perf_counter()
        out = PAPER_CRITIC_GRAPH.invoke({
            "raw_text": raw_text, "doc_id": doc_id, "source_name": name,
            "page_count": pages, "chunk_count": chunks, "llm_provider": args.provider,
            "llm_model": model, "language": "fa", "iteration": 0,
            "max_iterations": args.max_iterations, "related_papers": [],
            "critique_history": [], "events": [],
        })
        rows.append({
            "scenario": name,
            "iterations": out.get("iteration", 1),
            "papers_found": len(out.get("related_papers") or []),
            "critic_score": out.get("critic_score", 0),
            "adjusted_score": out.get("adjusted_score", 0),
            "duration_sec": round(time.perf_counter() - t0, 3),
        })
    out_csv = BASE_DIR / "outputs" / "evaluation_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
""",
    "tests/test_mas.py": """from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.graph import PAPER_CRITIC_GRAPH, route_after_critic
from src.tools import index_paper_text


class TestMAS(unittest.TestCase):
    def test_routing(self):
        self.assertEqual(route_after_critic({"critic_decision": "REVISE_RESEARCH", "iteration": 1, "max_iterations": 2}), "researcher")
        self.assertEqual(route_after_critic({"critic_decision": "REVISE_RESEARCH", "iteration": 2, "max_iterations": 2}), "defender")

    def test_loop_on_weak_paper(self):
        with tempfile.TemporaryDirectory() as td:
            os.environ["SQLITE_DB_PATH"] = os.path.join(td, "t.db")
            txt = "Title: Weak Paper\\nAbstract: 99.8% accuracy on 45 images with no baseline comparison."
            doc_id, chunks = index_paper_text(txt, use_vectorstore=False)
            res = PAPER_CRITIC_GRAPH.invoke({
                "raw_text": txt, "doc_id": doc_id, "source_name": "weak",
                "chunk_count": chunks, "llm_provider": "mock", "llm_model": "mock-v2",
                "language": "fa", "iteration": 0, "max_iterations": 2,
                "related_papers": [], "critique_history": [], "events": [],
            })
            self.assertEqual(res["iteration"], 2)
            self.assertTrue(os.path.exists(res["saved_file_path"]))


if __name__ == "__main__":
    unittest.main()
""",
    "docs/Demo_Script_FA.md": "# راهنمای ارائه ۵ دقیقه‌ای\n۱. معرفی ۵ عامل و حافظه مشترک.\n۲. اجرای سناریوی ۲ در Streamlit و نمایش بازگشت به Researcher.\n۳. نمایش تب مناظره، Trace و تاریخچه SQLite.\n",
    "README.md": "# PaperCritic MAS\n\nاجرا در ویندوز:\n`run_demo.bat`\n\nاجرای تست‌ها:\n`python -m unittest discover -s tests -v`\n",
}

for rel_path, content in files.items():
    target = ROOT / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

print("All project files created successfully.")