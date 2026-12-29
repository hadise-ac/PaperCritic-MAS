# فایل state.py - تعریف ساختار داده مشترک (Blackboard) بین عوامل
# این فایل وضعیت کلی سامانه را در یک دیکشنری TypedDict تعریف می‌کند
# تا همه عوامل بتوانند اطلاعات مورد نیاز خود را از آن بخوانند و بنویسند

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict


# تعریف ساختار حالت مشترک PaperState
# total=False یعنی همه فیلدها اختیاری هستند و در ابتدا ممکن است خالی باشند
class PaperState(TypedDict, total=False):
    raw_text: str  # متن خام مقاله ورودی
    doc_id: str  # شناسه یکتای سند برای بازیابی از FAISS
    source_name: str  # نام منبع یا فایل ورودی
    page_count: int  # تعداد صفحات مقاله
    chunk_count: int  # تعداد قطعات متن بعد از تقسیم‌بندی
    llm_provider: str  # نام ارائه‌دهنده مدل زبانی (مثل ollama یا gemini)
    llm_model: str  # نام مدل زبانی استفاده‌شده
    language: str  # زبان خروجی (fa برای فارسی، en برای انگلیسی)
    iteration: int  # شمارنده دور فعلی چرخه بازخورد
    max_iterations: int  # حداکثر تعداد دورهای مجاز برای جلوگیری از حلقه بی‌نهایت
    extracted_info: str  # اطلاعات استخراج‌شده از مقاله توسط عامل Extractor
    paper_title: str  # عنوان مقاله
    search_queries: list[str]  # لیست کوئری‌های جستجو برای عامل Researcher
    next_search_query: str  # کوئری جستجوی بعدی (معمولاً از طرف عامل Critic)
    related_papers: list[dict]  # لیست مقالات مرتبط پیدا شده توسط Researcher
    research_summary: str  # خلاصه تحقیق و مقایسه با مقالات پیدا شده
    critique_report: str  # گزارش نقد عامل Critic
    
    # استفاده از operator.add باعث می‌شود مقادیر جدید به لیست اضافه شوند نه جایگزین
    # این برای حفظ تاریخچه نقدها در دورهای مختلف خیلی مهم است
    critique_history: Annotated[list[dict], operator.add]
    
    critic_decision: Literal["REVISE_RESEARCH", "APPROVE"]  # تصمیم نهایی منتقد
    critic_score: int  # امتیاز داده‌شده توسط عامل Critic
    rebuttal_report: str  # گزارش دفاعیه عامل Defender
    adjusted_score: int  # امتیاز تعدیل‌شده توسط عامل Defender
    final_report: str  # گزارش نهایی تولید شده توسط عامل Writer
    saved_file_path: str  # مسیر فایل ذخیره‌شده گزارش نهایی
    db_run_id: int  # شناسه رکورد ثبت‌شده در پایگاه داده SQLite
    
    # این هم با operator.add تعریف شده تا تاریخچه رویدادها (Trace) حفظ شود
    events: Annotated[list[dict], operator.add]