import pytest

from ul_rag_assistant.ul_rag.config import get_settings

pytestmark = pytest.mark.skipif(
    not get_settings().index_path.exists(),
    reason="needs a built index: run `make crawl index` first",
)


def test_run_ul_rag_returns_answer_citations_meta_and_plan():
    from ul_rag_assistant.ul_rag.graph.graph import run_ul_rag

    resp = run_ul_rag("When do spring exams start?")
    assert {"answer", "citations", "meta", "plan"} <= resp.keys()
