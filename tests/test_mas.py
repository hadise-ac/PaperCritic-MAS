# فایل test_mas.py - تست‌های واحد برای بررسی صحت عملکرد سامانه چندعاملی
# این فایل دو تست اصلی دارد: یکی برای مسیریابی شرطی و دیگری برای چرخه بازگشتی

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

# اضافه کردن مسیر پروژه به sys.path تا بتوانیم ماژول‌های src را ایمپورت کنیم
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# ایمپورت گراف اصلی و تابع مسیریابی برای تست
from src.graph import PAPER_CRITIC_GRAPH, route_after_critic
from src.tools import index_paper_text


class TestMAS(unittest.TestCase):
    # تست اول: بررسی صحت تابع مسیریابی route_after_critic
    # این تابع تعیین می‌کند بعد از عامل Critic، جریان به کجا برود
    def test_routing(self):
        # اگر تصمیم REVISE_RESEARCH باشد و iteration کمتر از max_iterations باشد، باید به researcher برگردد
        self.assertEqual(route_after_critic({"critic_decision": "REVISE_RESEARCH", "iteration": 1, "max_iterations": 2}), "researcher")
        # اگر به حداکثر تکرار رسیده باشیم، حتی با تصمیم REVISE هم باید به defender برود (جلوگیری از حلقه بی‌نهایت)
        self.assertEqual(route_after_critic({"critic_decision": "REVISE_RESEARCH", "iteration": 2, "max_iterations": 2}), "defender")

    # تست دوم: بررسی فعال‌سازی چرخه بازگشتی برای مقاله ضعیف
    # مقاله‌ای با ادعای 99.8% بدون Baseline باید باعث فعال‌شدن چرخه Critic→Researcher شود
    def test_loop_on_weak_paper(self):
        # استفاده از TemporaryDirectory برای اینکه فایل‌های تست بعد از اتمام پاک شوند
        with tempfile.TemporaryDirectory() as td:
            # تغییر مسیر پایگاه داده به پوشه موقت برای ایزوله کردن تست
            os.environ["SQLITE_DB_PATH"] = os.path.join(td, "t.db")
            # متن مقاله ضعیف - دقیقاً همان سناریوی چالشی که در evaluate.py هم داریم
            txt = "Title: Weak Paper\nAbstract: 99.8% accuracy on 45 images with no baseline comparison."
            # نمایه‌سازی متن بدون FAISS (فقط chunks ساده) چون در حالت Mock هستیم
            doc_id, chunks = index_paper_text(txt, use_vectorstore=False)
            # اجرای کامل گراف با حالت Mock
            res = PAPER_CRITIC_GRAPH.invoke({
                "raw_text": txt, "doc_id": doc_id, "source_name": "weak",
                "chunk_count": chunks, "llm_provider": "mock", "llm_model": "mock-v2",
                "language": "fa", "iteration": 0, "max_iterations": 2,
                "related_papers": [], "critique_history": [], "events": [],
            })
            # بررسی اینکه چرخه بازگشتی فعال شده و iteration به 2 رسیده است
            self.assertEqual(res["iteration"], 2)
            # بررسی اینکه گزارش نهایی واقعاً در فایل ذخیره شده است
            self.assertTrue(os.path.exists(res["saved_file_path"]))


# اجرای تست‌ها وقتی فایل مستقیماً اجرا می‌شود
if __name__ == "__main__":
    unittest.main()