from __future__ import annotations

from typing import Any, Literal
from src.agents import critic_node, defender_node, extractor_node, researcher_node, writer_node
from src.state import PaperState

MERMAID_FALLBACK = """flowchart TD
    START([شروع]) --> extractor[Extractor Agent]
    extractor --> researcher[Researcher Agent]
    researcher --> critic[Critic Agent]
    critic -->|REVISE_RESEARCH| researcher
    critic -->|APPROVE| defender[Defender Agent]
    defender --> writer[Writer Agent]
    writer --> END([پایان])
"""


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
