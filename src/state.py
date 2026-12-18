from __future__ import annotations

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
