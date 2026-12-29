# فایل tools.py - تعریف ابزارهای کاربردی سامانه PaperCritic MAS
# این فایل شامل ابزارهای جستجو، بازیابی، ذخیره‌سازی و ثبت متریک‌هاست

from __future__ import annotations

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

# ایمپورت decorator ابزار LangChain - اگر نصب نبود، یک wrapper ساده می‌سازیم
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


# رجیستری برای ذخیره vectorstore های FAISS و chunks های fallback
# این دیکشنری‌ها در حافظه نگه داشته می‌شوند تا در طول اجرای یک مقاله قابل دسترسی باشند
_VECTORSTORE_REGISTRY: dict[str, Any] = {}
_FALLBACK_CHUNKS_REGISTRY: dict[str, list[str]] = {}


# تقسیم متن به قطعات کوچک‌تر برای پردازش بهتر
# اگر LangChain نصب نباشد، یک تقسیم‌کننده ساده دستی استفاده می‌کنیم
def _simple_chunk_text(raw_text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    text = raw_text.strip()
    if not text:
        return []
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text) or [text]
    except ImportError:
        # Fallback: تقسیم ساده بر اساس اندازه ثابت
        chunks, step = [], max(chunk_size - chunk_overlap, 200)
        for i in range(0, len(text), step):
            chunks.append(text[i : i + chunk_size])
        return chunks or [text]


# بارگذاری مدل Embedding با کش کردن برای جلوگیری از بارگذاری مکرر
# از lru_cache استفاده می‌کنیم تا هر مدل فقط یک بار بارگذاری شود
@lru_cache(maxsize=2)
def _load_embeddings(provider: str, model_name: str):
    provider = provider.lower().strip()
    # اگر Ollama انتخاب شده باشد
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model_name, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    # اگر Gemini انتخاب شده باشد
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=os.getenv("GOOGLE_API_KEY"))
    # پیش‌فرض: HuggingFace
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model_name)


# دریافت مدل Embedding بر اساس پیکربندی فعلی
# این تابع تعیین می‌کند کدام provider و model استفاده شود
def get_embeddings():
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower().strip()
    if provider == "ollama":
        model_name = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    elif provider == "gemini":
        model_name = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
    else:
        model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return _load_embeddings(provider, model_name)


# استخراج متن از فایل PDF با استفاده از PyPDF
# برای هر صفحه، شماره صفحه را به عنوان prefix اضافه می‌کنیم
def extract_text_from_pdf(pdf_path: str) -> tuple[str, int]:
    reader = PdfReader(pdf_path)
    pages_text = []
    for idx, page in enumerate(reader.pages, start=1):
        content = page.extract_text() or ""
        if content.strip():
            pages_text.append(f"[Page {idx}]\n{content.strip()}")
    return "\n\n".join(pages_text), len(reader.pages)


# نمایه‌سازی متن مقاله: تقسیم به chunks و ساخت FAISS index
# یک doc_id یکتا تولید می‌کنیم و chunks را در رجیستری ذخیره می‌کنیم
def index_paper_text(raw_text: str, use_vectorstore: bool = True) -> tuple[str, int]:
    chunks = _simple_chunk_text(raw_text)
    doc_id = uuid.uuid4().hex[:12]
    _FALLBACK_CHUNKS_REGISTRY[doc_id] = chunks
    if use_vectorstore:
        try:
            from langchain_community.vectorstores import FAISS
            _VECTORSTORE_REGISTRY[doc_id] = FAISS.from_texts(chunks, embedding=get_embeddings())
        except Exception:
            # اگر FAISS کار نکرد، از fallback استفاده می‌کنیم
            pass
    return doc_id, len(chunks)


# بازیابی قطعات مرتبط از FAISS بر اساس شباهت معنایی با کوئری
# اگر FAISS در دسترس نباشد، از روش Fallback مبتنی بر همپوشانی واژگانی استفاده می‌کنیم
def retrieve_from_faiss(doc_id: str, query: str, k: int = 4) -> list[str]:
    vectorstore = _VECTORSTORE_REGISTRY.get(doc_id)
    if vectorstore is not None:
        return [d.page_content for d in vectorstore.similarity_search(query, k=k)]
    # Fallback: استفاده از همپوشانی واژگان بین کوئری و chunks
    chunks = _FALLBACK_CHUNKS_REGISTRY.get(doc_id, [])
    if not chunks:
        return []
    q_tokens = set(re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", query.lower()))
    scored = [
        (len(q_tokens.intersection(set(re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", ch.lower())))), ch)
        for ch in chunks
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [ch for _, ch in scored[:k]]


# ============================================================================
# ابزار اول: جستجو در ArXiv
# ============================================================================
@lc_tool
def search_arxiv(query: str, max_results: int = 4) -> str:
    """Search ArXiv for recent or related scientific papers."""
    try:
        import arxiv
        # محدود کردن تعداد نتایج بین 1 و 8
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
                "title": paper.title.replace("\n", " ").strip(),
                "authors": ", ".join(a.name for a in paper.authors[:4]),
                "year": paper.published.year if paper.published else "N/A",
                "summary": paper.summary.replace("\n", " ").strip()[:550],
                "url": paper.entry_id,
                "query_used": query,
            })
        return json.dumps(results, ensure_ascii=False, indent=2)
    except Exception as exc:
        # در صورت خطا، پیام خطا را برمی‌گردانیم
        return json.dumps({"error": str(exc), "query_used": query}, ensure_ascii=False)


# ============================================================================
# ابزار دوم: جستجو در Crossref
# ============================================================================
@lc_tool
def search_crossref(query: str, max_results: int = 3) -> str:
    """Search Crossref API for peer-reviewed papers with DOIs."""
    try:
        # محدود کردن تعداد نتایج بین 1 و 6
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
            # پیدا کردن سال انتشار از فیلدهای مختلف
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


# ============================================================================
# ابزار سوم: ذخیره گزارش نهایی در فایل Markdown
# ============================================================================
@lc_tool
def save_review_report(title: str, markdown_content: str) -> str:
    """Save the final peer review report as a Markdown file inside outputs/."""
    os.makedirs("outputs", exist_ok=True)
    # پاک‌سازی عنوان برای استفاده در نام فایل
    cleaned = re.sub(r"[^\w\s-]", "", title or "", flags=re.UNICODE).strip()
    cleaned = re.sub(r"[-\s]+", "_", cleaned)[:50] or "paper_review"
    file_path = os.path.join("outputs", f"{cleaned}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(markdown_content)
    return file_path


# ============================================================================
# ابزار چهارم: ثبت متریک‌های ارزیابی در پایگاه داده SQLite
# ============================================================================
@lc_tool
def log_evaluation_metrics(record_json: str) -> str:
    """Persist structured evaluation metrics into SQLite."""
    run_id = save_run_record(json.loads(record_json))
    return json.dumps({"status": "saved", "run_id": run_id}, ensure_ascii=False)