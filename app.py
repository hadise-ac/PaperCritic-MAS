# فایل app.py - رابط کاربری Streamlit سامانه PaperCritic MAS
# این فایل رابط گرافیکی سامانه را می‌سازد و کاربر می‌تواند مقاله آپلود کند و نتیجه را ببیند

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# اضافه کردن مسیر پروژه به sys.path تا بتوانیم ماژول‌های src را ایمپورت کنیم
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# ایمپورت توابع مورد نیاز از ماژول‌های پروژه
from src.database import fetch_recent_runs
from src.graph import PAPER_CRITIC_GRAPH, get_graph_mermaid
from src.tools import extract_text_from_pdf, index_paper_text

# بارگذاری متغیرهای محیطی از فایل .env
load_dotenv()
st.set_page_config(page_title="PaperCritic MAS", page_icon="📄", layout="wide")

# تعریف سه سناریوی آزمایشی برای تست سریع سامانه
SCENARIOS = {
    "سناریوی ۱: مقاله استاندارد (MRI + Radiomics + SHAP)": (
        "Title: Explainable Brain Tumor Grading from Multi-Modal MRI Using Radiomics and SHAP\n"
        "Abstract: Evaluated on BraTS 2021 (1,251 subjects) with 5-fold cross-validation achieving 0.91 AUC "
        "compared against a ResNet-18 baseline (0.87 AUC). Limitations include lack of external hospital cohorts."
    ),
    "سناریوی ۲: ادعای ۹۹.۸٪ بدون Baseline (تحریک حلقه بازگشت)": (
        "Title: Revolutionary Quantum Deep Network for Universal Medical Diagnosis\n"
        "Abstract: Achieves 99.8% accuracy on 45 images. No comparison against standard baselines was performed."
    ),
    "سناریوی ۳: چکیده کوتاه لبه مرزی": (
        "Title: Fast Transformer for Time Series\n"
        "Abstract: We modify attention to be faster on sequential logs."
    ),
}

# عنوان اصلی صفحه
st.title("PaperCritic MAS — سامانه چندعاملی بررسی، نقد و مناظره مقالات علمی")

# سایدبار سمت چپ برای تنظیمات
with st.sidebar:
    st.header("تنظیمات")
    # لیست ارائه‌دهندگان مدل زبانی (فقط ollama و mock)
    providers = ["ollama", "mock"]
    default_p = os.getenv("LLM_PROVIDER", "ollama").lower()
    provider = st.selectbox("ارائه‌دهنده LLM", providers, index=providers.index(default_p) if default_p in providers else 0)
    # انتخاب مدل پیش‌فرض بر اساس ارائه‌دهنده
    default_m = os.getenv("OLLAMA_MODEL", "qwen2.5:7b") if provider == "ollama" else "mock-v2"
    model_name = st.text_input("نام مدل", value=default_m)
    # اسلایدر برای تنظیم حداکثر تعداد دور بازبینی
    max_iter = st.slider("حداکثر دور بازبینی", 1, 3, 2)
    # انتخاب زبان خروجی
    language = st.radio("زبان خروجی", ["fa", "en"], format_func=lambda x: "فارسی" if x == "fa" else "English", horizontal=True)

# دو ستون برای آپلود PDF و انتخاب سناریو
c1, c2 = st.columns(2)
with c1:
    uploaded = st.file_uploader("آپلود PDF مقاله", type=["pdf"])
with c2:
    chosen = st.selectbox("انتخاب سناریوی آماده", list(SCENARIOS.keys()), index=0)

# کادر متن برای وارد کردن متن مقاله یا چکیده
# اگر PDF آپلود شده باشد، کادر متن نمایش داده نمی‌شود تا صفحه تمیز بماند
if uploaded is not None:
    st.caption(f"📄 متن از فایل PDF '{uploaded.name}' استخراج خواهد شد.")
    text_input = ""
else:
    text_input = st.text_area("متن مقاله یا چکیده:", value=SCENARIOS.get(chosen, ""), height=150)

# دکمه شروع اجرای سامانه
if st.button("شروع اجرای سامانه چندعاملی", type="primary", use_container_width=True):
    raw_text, page_count, src_name = "", 1, chosen
    # اگر کاربر فایل PDF آپلود کرده باشد
    if uploaded is not None:
        src_name = uploaded.name
        # ذخیره موقت فایل PDF در فایل موقت سیستم
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_p = tmp.name
        try:
            # استخراج متن از PDF
            raw_text, page_count = extract_text_from_pdf(tmp_p)
        finally:
            # پاک کردن فایل موقت
            if os.path.exists(tmp_p):
                os.remove(tmp_p)
    else:
        # استفاده از متن واردشده در کادر
        raw_text = text_input.strip()

    # بررسی اعتبار متن ورودی
    if len(raw_text) < 25:
        st.error("لطفاً متن یا فایل PDF معتبر وارد کنید.")
        st.stop()

    # شروع تایمر برای محاسبه مدت زمان کل اجرا
    t0 = time.perf_counter()
    # نمایه‌سازی متن مقاله (ساخت FAISS index) - در حالت Mock این کار انجام نمی‌شود
    doc_id, chunks = index_paper_text(raw_text, use_vectorstore=(provider != "mock"))
    # ساخت حالت اولیه گراف
    init_state = {
        "raw_text": raw_text, "doc_id": doc_id, "source_name": src_name,
        "page_count": page_count, "chunk_count": chunks, "llm_provider": provider,
        "llm_model": model_name.strip(), "language": language, "iteration": 0,
        "max_iterations": max_iter, "related_papers": [], "critique_history": [], "events": [],
    }
    merged, events = dict(init_state), []
    # نمایش وضعیت اجرا به کاربر
    with st.status("در حال اجرای گراف چندعاملی...", expanded=True):
        # اجرای گراف به صورت stream - هر مرحله را جداگانه دریافت می‌کنیم
        for step in PAPER_CRITIC_GRAPH.stream(init_state, stream_mode="updates"):
            for _, delta in step.items():
                if isinstance(delta, dict):
                    for k, v in delta.items():
                        # رویدادها را جداگانه جمع‌آوری می‌کنیم تا در UI نمایش دهیم
                        if k == "events":
                            events.extend(v)
                            for ev in v:
                                st.write(f"**[{ev['agent']}]** {ev['action']} — {ev['detail']}")
                        else:
                            merged[k] = v
    merged["events"] = events
    merged["total_duration"] = round(time.perf_counter() - t0, 2)
    # ذخیره نتیجه در session_state برای نمایش در تب‌ها
    st.session_state["res"] = merged

# نمایش نتایج اگر اجرا شده باشد
res = st.session_state.get("res")
if res:
    # پنج تب برای نمایش خروجی‌های مختلف
    t_rep, t_deb, t_tr, t_mer, t_db = st.tabs(["گزارش نهایی", "مناظره", "Trace اجرا", "Mermaid", "تاریخچه SQLite"])
    # تب گزارش نهایی
    with t_rep:
        st.markdown("""
        <style>
        .stMarkdown {
            direction: rtl !important;
            text-align: right !important;
        }
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            text-align: right !important;
        }
        .stMarkdown ol, .stMarkdown ul {
            padding-right: 2rem !important;
            padding-left: 0 !important;
        }
        .stMarkdown li {
            text-align: right !important;
        }
        </style>
        """, unsafe_allow_html=True)
        st.markdown(res.get("final_report", ""))
    # تب مناظره (نقد و دفاع)
    with t_deb:
        st.markdown(res.get("critique_report", ""))
        st.divider()
        st.markdown(res.get("rebuttal_report", ""))
    # تب Trace - نمایش رویدادهای ثبت‌شده توسط هر عامل
    with t_tr:
        st.json(res.get("events", []))
    # تب نمودار Mermaid - نمایش گراف اجرایی
    with t_mer:
        st.code(get_graph_mermaid(), language="mermaid")
    # تب تاریخچه SQLite - نمایش اجراهای قبلی
    with t_db:
        runs = fetch_recent_runs(20)
        if runs:
            st.dataframe(pd.DataFrame(runs), use_container_width=True)