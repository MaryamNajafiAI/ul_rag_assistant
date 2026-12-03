#!/usr/bin/env python
import json
from typing import List, Dict, Any

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import AnswerRelevancy, Faithfulness, ContextRecall, ContextPrecision
from tqdm import tqdm
from ul_rag_assistant.ul_rag.graph.graph import run_ul_rag_debug

from itertools import islice
def load_eval_data(path: str, max_rows:int=20) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in islice(f, max_rows):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q = obj["question"].strip()
            gt = obj["ground_truth"].strip()
            data.append({"question": q, "ground_truth": gt})
    return data


def build_ragas_dataset(eval_data: List[Dict[str, Any]]) -> Dataset:
    """Run My UL RAG pipeline on each question and prepare HF Dataset for RAGAS."""
    records = []

    for row in tqdm(eval_data):
        q = row["question"]
        gt = row["ground_truth"]

        # Call My debug pipeline to get answer + contexts
        resp = run_ul_rag_debug(q, mode="student", locale="IE")

        answer = resp["answer"]
        contexts = resp.get("contexts", [])

        records.append(
            {
                "question": q,
                "answer": answer,
                "contexts": contexts,
                "ground_truths": [gt],  # RAGAS expects a list
            }
        )

    return Dataset.from_list(records)


def main():
    import argparse
    from pathlib import Path

    from ul_rag_assistant.ul_rag.config import get_settings

    default_eval = get_settings().eval_path
    parser = argparse.ArgumentParser(description="RAGAS evaluation of the UL RAG pipeline.")
    parser.add_argument("--eval_path", type=Path, default=default_eval,
                        help="JSONL with {question, ground_truth} per line (default: EVAL_PATH).")
    parser.add_argument("--max_rows", type=int, default=20, help="Number of questions to evaluate.")
    parser.add_argument("--out", type=Path, default=default_eval.with_name("ragas_result.xlsx"))
    args = parser.parse_args()

    eval_data = load_eval_data(str(args.eval_path), max_rows=args.max_rows)
    ragas_ds = build_ragas_dataset(eval_data)

    metrics = [
        ContextPrecision(),
        ContextRecall(),
        Faithfulness(),
        AnswerRelevancy(),
    ]

    result = evaluate(ragas_ds, metrics=metrics)
    df = result.to_pandas()
    print(df)
    print("\n--- Averages ---")
    print(df.mean(numeric_only=True))


    df.to_excel(args.out)
    print(f"Saved per-question scores to {args.out}")


if __name__ == "__main__":
    main()
