"""Fast unit tests: no index, no model download, no API key."""
import pytest

from ul_rag_assistant.ul_rag.ingest.web import is_ul_url
from ul_rag_assistant.ul_rag.retrieval.retriever import Retriever


@pytest.mark.parametrize(
    "url, allowed",
    [
        ("https://www.ul.ie/registrar", True),
        ("https://ul.ie/", True),
        ("https://pure.ul.ie/en/", True),
        ("https://lero.ie/about", True),
        ("https://evil-ul.ie/", False),
        ("https://example.com/?next=ul.ie", False),
    ],
)
def test_crawler_only_follows_whitelisted_domains(url, allowed):
    assert is_ul_url(url) is allowed


def test_reciprocal_rank_fusion_rewards_agreement_between_retrievers():
    retriever = Retriever.__new__(Retriever)  # no index or models needed for fusion
    dense = [(0, 0.91), (1, 0.85), (3, 0.40)]
    sparse = [(1, 7.2), (2, 6.9), (0, 1.1)]
    fused = retriever._rrf_fuse(dense, sparse)
    assert fused[0] == 1  # ranked high by both
    assert set(fused) == {0, 1, 2, 3}
