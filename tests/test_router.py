from ul_rag_assistant.ul_rag.config import get_settings
from ul_rag_assistant.ul_rag.graph.router import Router


def test_router_without_api_key_falls_back_to_default_plan(monkeypatch):
    # The key is read once into the settings object, so clear it there (not in os.environ).
    monkeypatch.setattr(get_settings(), "openai_api_key", "")
    plan = Router().route("hi")
    assert plan.query_type in {"general", "chitchat", "nonsense"}
    assert 1 <= plan.max_chunks <= 20
