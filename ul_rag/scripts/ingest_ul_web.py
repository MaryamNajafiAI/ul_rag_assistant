#!/usr/bin/env python
"""Crawl University of Limerick pages into a JSONL corpus ({url, title, text} per line)."""
import argparse

from ul_rag_assistant.ul_rag.config import get_settings
from ul_rag_assistant.ul_rag.ingest.web import crawl_ul


def main() -> None:
    ul_data = get_settings().data_dir / "ul"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=str, default=str(ul_data / "ul_seeds.jsonl"),
                        help="Seed URLs, one JSON object with a 'url' field per line.")
    parser.add_argument("--out_jsonl", type=str, default=str(ul_data / "ul_data.jsonl"),
                        help="Output JSONL corpus.")
    parser.add_argument("--max_depth", type=int, default=3)
    parser.add_argument("--max_pages", type=int, default=2000)
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between requests.")
    args = parser.parse_args()

    crawl_ul(
        seeds_path=args.seeds,
        out_path=args.out_jsonl,
        max_depth=args.max_depth,
        max_pages=args.max_pages,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
