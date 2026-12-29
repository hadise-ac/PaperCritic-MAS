# فایل graph.py - تعریف گراف اجرایی LangGraph و جریان اجرای عوامل
# این فایل معماری کلی سامانه را می‌سازد و ترتیب اجرای عوامل را مشخص می‌کند

from __future__ import annotations

from typing import Any, Literal
from src.agents import critic_node, defender_node, extractor_node, researcher_node, writer_node
from src.state import PaperState

# نمودار Mermaid پیش‌فرض برای نمایش گراف در رابط کاربری
# اگر LangGraph نصب نباشد، از این نمودار استفاده می‌شود
MERMAID_FALLBACK = """flowchart TD
    START([شروع]) --> extractor[Extractor Agent]
    extractor --> researcher[Researcher Agent]
    researcher --> critic[Critic Agent]
    critic -->|REVISE_RESEARCH| researcher
    critic -->|APPROVE| defender[Defender Agent]
    defender --> writer[Writer Agent]
    writer --> END([پایان])
"""


# تابع تصمیم‌گیری مسیر بعد از عامل Critic
# اگر تصمیم REVISE_RESEARCH باشد و هنوز به حداکثر تکرار نرسیده‌ایم، به Researcher برمی‌گردیم
# در غیر این صورت به Defender می‌رویم
def route_after_critic(state: PaperState) -> Literal["researcher", "defender"]:
    if state.get("critic_decision", "APPROVE") == "REVISE_RESEARCH" and int(state.get("iteration", 1)) < int(state.get("max_iterations", 2)):
        return "researcher"
    return "defender"


# کلاس جایگزین برای زمانی که LangGraph نصب نیست
# این کلاس همان منطق گراف را به صورت دستی پیاده‌سازی می‌کند
class _FallbackCompiledGraph:
    def __init__(self):
        self.nodes = {
            "extractor": extractor_node,
            "researcher": researcher_node,
            "critic": critic_node,
            "defender": defender_node,
            "writer": writer_node,
        }

    # اجرای گراف به صورت stream - هر مرحله را جداگانه برمی‌گرداند
    def stream(self, initial_state: dict[str, Any], stream_mode: str = "updates"):
        state = dict(initial_state)
        state.setdefault("events", [])
        state.setdefault("critique_history", [])
        cur = "extractor"
        while cur != "END":
            delta = self.nodes[cur](state)
            for k, v in delta.items():
                # لیست‌ها را الحاق می‌کنیم، بقیه فیلدها را جایگزین می‌کنیم
                if k in ("events", "critique_history") and isinstance(v, list):
                    state[k] = list(state.get(k, [])) + v
                else:
                    state[k] = v
            yield {cur: delta}
            # تعیین گره بعدی بر اساس گره فعلی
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

    # اجرای کامل گراف و برگرداندن حالت نهایی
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


# ساخت گراف اصلی - ابتدا سعی می‌کنیم از LangGraph استفاده کنیم
# اگر نصب نبود، از کلاس جایگزین استفاده می‌کنیم
def build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
        builder = StateGraph(PaperState)
        # اضافه کردن پنج عامل به عنوان گره‌های گراف
        for name, fn in self.nodes.items() if False else [
            ("extractor", extractor_node),
            ("researcher", researcher_node),
            ("critic", critic_node),
            ("defender", defender_node),
            ("writer", writer_node),
        ]:
            builder.add_node(name, fn)
        # تعریف یال‌های گراف - ترتیب اجرای عوامل
        builder.add_edge(START, "extractor")
        builder.add_edge("extractor", "researcher")
        builder.add_edge("researcher", "critic")
        # یال شرطی - مهم‌ترین بخش: تصمیم‌گیری پویا بین بازگشت به Researcher یا رفتن به Defender
        builder.add_conditional_edges("critic", route_after_critic, {"researcher": "researcher", "defender": "defender"})
        builder.add_edge("defender", "writer")
        builder.add_edge("writer", END)
        return builder.compile()
    except ImportError:
        # اگر LangGraph نصب نبود، از گراف دستی استفاده می‌کنیم
        return _FallbackCompiledGraph()


# نمونه گراف ساخته‌شده - در app.py و evaluate.py استفاده می‌شود
PAPER_CRITIC_GRAPH = build_graph()


# دریافت نمودار Mermaid برای نمایش در رابط کاربری
def get_graph_mermaid() -> str:
    try:
        return PAPER_CRITIC_GRAPH.get_graph().draw_mermaid()
    except Exception:
        return MERMAID_FALLBACK