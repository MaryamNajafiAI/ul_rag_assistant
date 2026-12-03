# Imports use the package name `ul_rag_assistant`, so the checkout folder must have that name
# and every command runs from its parent folder.
PKG := $(notdir $(CURDIR))
PY  ?= python
RUN := cd .. && $(PY) -m $(PKG)

.PHONY: help check crawl index chat ask ui api eval-ragas eval-deepeval test

help:
	@echo "make crawl | index | chat | ask Q=\"...\" | ui | api | eval-ragas | eval-deepeval | test"

check:
	@test "$(PKG)" = "ul_rag_assistant" || { echo "Clone into a folder named ul_rag_assistant"; exit 1; }

crawl: check     ## crawl UL pages listed in data/ul/ul_seeds.jsonl
	$(RUN).ul_rag.scripts.ingest_ul_web

index: check     ## build the dense + BM25 index
	$(RUN).ul_rag.ingest.build_index

chat: check      ## interactive chat in the terminal
	$(RUN).ul_rag.scripts.chat_cli

ask: check       ## one question: make ask Q="When do spring exams start?"
	$(RUN).ul_rag.scripts.inferencer --show-plan $(Q)

ui: check        ## Streamlit app
	cd .. && PYTHONPATH=. streamlit run $(PKG)/ul_rag/scripts/run_streamlit.py

api: check       ## FastAPI on http://0.0.0.0:8300
	$(RUN).ul_rag.scripts.run_api

eval-ragas: check
	$(RUN).ul_rag.evaluation.eval_ragas

eval-deepeval: check
	$(RUN).ul_rag.evaluation.eval_deepeval

test: check
	cd .. && $(PY) -m pytest $(PKG)/tests -q
