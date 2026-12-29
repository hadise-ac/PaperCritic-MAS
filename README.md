# PaperCritic MAS

## سامانه چندعاملی هوشمند بررسی، نقد و مناظره مقالات علمی

**PaperCritic MAS: A LangGraph and FAISS-Based Multi-Agent Architecture for Automated Academic Peer Review and Debate**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-red.svg)](https://streamlit.io)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green.svg)](https://langchain-ai.github.io/langgraph/)

---

## 📖 معرفی

**PaperCritic MAS** یک سامانه چندعاملی هوشمند (Multi-Agent System) است که با هدف خودکارسازی فرآیند داوری علمی مقالات پژوهشی طراحی و پیاده‌سازی شده است. این سامانه بر پایه چارچوب **LangGraph** و پایگاه برداری **FAISS** ساخته شده و از پنج عامل هوشمند با نقش‌های تخصصی متمایز بهره می‌برد.

### 🎯 اهداف پروژه

- خودکارسازی فرآیند داوری علمی مقالات
- کاهش بار کاری داوران انسانی
- ارائه نقد ساختاریافته و مبتنی بر شواهد
- امکان اجرای کاملاً محلی بدون نیاز به سرویس‌های ابری

### ✨ ویژگی‌های کلیدی

- 🤖 **پنج عامل هوشمند مستقل:** Extractor، Researcher، Critic، Defender، Writer
- 🔄 **چرخه بازخورد پویا:** امکان بازگشت به پژوهشگر در صورت نیاز به شواهد بیشتر
- ⚖️ **مناظره علمی:** عامل Defender برای تعدیل امتیاز بر اساس شواهد متقابل
- 🔍 **جستجوی زنده:** اتصال به ArXiv و Crossref برای یافتن مقالات مرتبط
- 📊 **پایگاه برداری FAISS:** بازیابی معنایی قطعات مقاله با مدل‌های Embedding محلی
- 💾 **ذخیره‌سازی نتایج:** ثبت کامل متریک‌ها در SQLite
- 🌐 **رابط کاربری Streamlit:** رابط گرافیکی ساده و کاربرپسند
- 🔒 **حریم خصوصی:** قابلیت اجرای کاملاً محلی با Ollama

---

## 🏗️ معماری سامانه

```
START → [FAISS RAG Indexing] → Extractor → Researcher → Critic
                                                ↑              ↓
                                    REVISE_RESEARCH    APPROVE (or max_iterations)
                                                         ↓
                                                      Defender → Writer → END
```

### عوامل هوشمند

| عامل | نقش | ابزارهای مورد استفاده |
|------|-----|----------------------|
| **Extractor** | استخراج ساختار مقاله | FAISS RAG، Qwen 2.5 |
| **Researcher** | جستجو در پایگاه‌های علمی | ArXiv API، Crossref API |
| **Critic** | نقد سخت‌گیرانه مقاله | FAISS RAG، Pydantic |
| **Defender** | مناظره و تعدیل امتیاز | Counter-Evidence RAG |
| **Writer** | تولید گزارش نهایی | Markdown، SQLite |

---

## 🛠️ پیش‌نیازها

- **Python:** نسخه 3.10 یا بالاتر (3.11/3.12 نیز پشتیبانی می‌شود)
- **سیستم‌عامل:** Windows، macOS یا Linux
- **Ollama:** برای اجرای محلی مدل‌های زبانی (اختیاری اما توصیه‌شده)
- **حافظه RAM:** حداقل 8 گیگابایت (16 گیگابایت توصیه می‌شود)
- **GPU:** اختیاری (برای سرعت بیشتر در پردازش محلی)

---

## 📥 نصب و راه‌اندازی

### روش اول: نصب خودکار (توصیه‌شده)

```bash
# کلون یا استخراج پروژه
cd PaperCritic_MAS

# اجرای اسکریپت راه‌اندازی
python setup_project.py
```

### روش دوم: نصب دستی

#### 1. ساخت محیط مجازی

```bash
cd PaperCritic_MAS
python -m venv venv
```

#### 2. فعال‌سازی محیط مجازی

**در ویندوز (CMD):**
```bash
venv\Scripts\activate
```

**در ویندوز (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**در macOS/Linux:**
```bash
source venv/bin/activate
```

#### 3. نصب وابستگی‌ها

```bash
pip install -r requirements.txt
```

#### 4. پیکربندی فایل محیطی

```bash
# در ویندوز
copy .env.example .env

# در macOS/Linux
cp .env.example .env
```

---

## ⚙️ پیکربندی

فایل `.env` را با ویرایشگر متن باز کنید و تنظیمات مورد نظر خود را اعمال کنید:

### پیکربندی پیش‌فرض (Ollama - محلی)

```env
# ارائه‌دهنده اصلی: Ollama (محلی)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b

# ارائه‌دهنده Embedding: Ollama
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBED_MODEL=nomic-embed-text

# مسیر پایگاه داده SQLite
SQLITE_DB_PATH=data/evaluations.db
```

### پیکربندی جایگزین (Gemini API - ابری)

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_PROVIDER=gemini
GEMINI_EMBED_MODEL=text-embedding-004
```

### پیکربندی آزمایشی (Mock - بدون LLM)

```env
LLM_PROVIDER=mock
```

---

## 🚀 نصب Ollama و مدل‌ها (برای حالت محلی)

### نصب Ollama

**در ویندوز (PowerShell با دسترسی Admin):**
```powershell
irm https://ollama.com/install.ps1 | iex
```

**در macOS/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### دانلود مدل‌های مورد نیاز

```bash
# مدل زبانی اصلی (حدود 4.7 گیگابایت)
ollama pull qwen2.5:7b

# مدل Embedding (حدود 274 مگابایت)
ollama pull nomic-embed-text
```

### بررسی نصب

```bash
ollama list
```

خروجی مورد انتظار:
```
NAME                ID              SIZE
qwen2.5:7b          abc123...       4.7 GB
nomic-embed-text    def456...       274 MB
```

---

## ▶️ اجرای سامانه

### روش اول: رابط کاربری Streamlit

```bash
python -m streamlit run app.py
```

پس از اجرا، رابط کاربری در آدرس زیر باز می‌شود:
```
http://localhost:8501/
```

### روش دوم: اجرای سریع در ویندوز

```bash
run_demo.bat
```

### روش سوم: ارزیابی خودکار

```bash
# ارزیابی با Ollama (پیش‌فرض)
python evaluate.py --provider ollama --model qwen2.5:7b --max-iterations 2

# ارزیابی با Gemini
python evaluate.py --provider gemini --max-iterations 2

# ارزیابی با حالت Mock
python evaluate.py --provider mock --max-iterations 2
```

نتایج در فایل `outputs/evaluation_results.csv` ذخیره می‌شوند.

---

## 🧪 اجرای تست‌ها

```bash
python -m unittest discover -s tests -v
```

خروجی مورد انتظار:
```
test_loop_on_weak_paper (tests.test_mas.TestMAS) ... ok
test_routing (tests.test_mas.TestMAS) ... ok

----------------------------------------------------------------------
Ran 2 tests in 0.XXXs

OK
```

---

## 📁 ساختار پروژه

```
PaperCritic_MAS/
├── app.py                      # رابط کاربری Streamlit
├── evaluate.py                 # اسکریپت ارزیابی خودکار
├── run_demo.bat                # اجرای سریع در ویندوز
├── setup_project.py            # اسکریپت راه‌اندازی خودکار
├── requirements.txt            # وابستگی‌های پروژه
├── .env.example                # الگوی پیکربندی
├── .env                        # فایل پیکربندی (باید ساخته شود)
│
├── src/                        # کدهای اصلی سامانه
│   ├── __init__.py
│   ├── agents.py               # پیاده‌سازی 5 عامل هوشمند
│   ├── graph.py                # معماری گراف LangGraph
│   ├── state.py                # حالت مشترک (Blackboard)
│   ├── tools.py                # ابزارهای کاربردی
│   └── database.py             # مدیریت پایگاه SQLite
│
├── tests/                      # تست‌های واحد
│   └── test_mas.py
│
├── data/                       # داده‌ها
│   └── evaluations.db          # پایگاه داده نتایج
│
├── outputs/                    # گزارش‌های تولیدشده
├── sample_papers/              # مقالات نمونه
├── assets/                     # فایل‌های رسانه‌ای
└── docs/                       # مستندات
    └── Demo_Script_FA.md       # راهنمای ارائه
```

---

## 🎯 سناریوهای آزمایشی

سامانه با سه سناریوی از پیش تعریف‌شده قابل آزمایش است:

### سناریوی 1: مقاله استاندارد
**موضوع:** طبقه‌بندی تومور مغزی با MRI + Radiomics + SHAP
**ویژگی:** دارای Baseline، اعتبارسنجی 5-fold، بیان محدودیت‌ها
**نتیجه مورد انتظار:** تأیید با امتیاز بالا (8-9/10)

### سناریوی 2: مقاله چالشی
**موضوع:** ادعای دقت 99.8% بدون Baseline
**ویژگی:** ادعای اغراق‌آمیز، بدون مقایسه، نمونه کوچک
**نتیجه مورد انتظار:** فعال‌سازی چرخه بازگشت، امتیاز پایین (3/10)

### سناریوی 3: مقاله لبه‌ای
**موضوع:** چکیده بسیار کوتاه
**ویژگی:** اطلاعات ناکافی، فاقد جزئیات
**نتیجه مورد انتظار:** فعال‌سازی چرخه بازگشت، امتیاز پایین (4/10)

---

## 📊 خروجی‌های سامانه

### رابط کاربری

پس از اجرای سامانه، پنج تب در رابط کاربری در دسترس است:

1. **گزارش نهایی:** گزارش کامل داوری به فرمت Markdown
2. **مناظره:** نقد عامل Critic و پاسخ عامل Defender
3. **Trace اجرا:** لاگ کامل رویدادهای هر عامل
4. **Mermaid:** نمودار گراف اجرایی
5. **تاریخچه SQLite:** جدول اجراهای قبلی

### فایل‌های خروجی

- `outputs/*.md`: گزارش‌های Markdown
- `data/evaluations.db`: پایگاه داده SQLite
- `outputs/evaluation_results.csv`: نتایج ارزیابی

---

## 🔧 عیب‌یابی

### خطای `'streamlit' is not recognized`

```bash
python -m streamlit run app.py
```

### خطای `'ollama' is not recognized`

1. Ollama را نصب کنید
2. PowerShell را ببندید و دوباره باز کنید

### خطای `403 Forbidden` (Gemini)

- VPN روشن کنید
- یا از Ollama (محلی) استفاده کنید

### خطای `no such host` در دانلود مدل Ollama

- DNS را به `8.8.8.8` تغییر دهید
- یا از VPN استفاده کنید

---

## 📚 مستندات بیشتر

- [گزارش فنی پروژه](docs/technical_report.pdf)
- [راهنمای ارائه](docs/Demo_Script_FA.md)
- [مستندات LangGraph](https://langchain-ai.github.io/langgraph/)
- [مستندات Ollama](https://ollama.com)
- [مستندات FAISS](https://faiss.ai)

---

## 🤝 مشارکت

این پروژه برای درس **سیستم‌های چندعاملی** طراحی شده است. برای مشارکت:

1. Fork کردن مخزن
2. ساخت Branch جدید (`git checkout -b feature/AmazingFeature`)
3. Commit تغییرات (`git commit -m 'Add some AmazingFeature'`)
4. Push به Branch (`git push origin feature/AmazingFeature`)
5. باز کردن Pull Request
