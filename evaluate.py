#!/usr/bin/env python3
"""
Offline RAGAS-style evaluation.

Usage:
    python evaluate.py                 # uses the built-in default question set
    python evaluate.py my_eval.json    # JSON list of {"question","reference"}

Requires content already ingested into the knowledge base.
"""

import os
import sys
import json

from dotenv import load_dotenv

load_dotenv()

from self_healing_rag import SelfHealingRAGSystem
from evaluation import RagasStyleEvaluator, DEFAULT_DATASET


def main():
    rag = SelfHealingRAGSystem(openai_api_key=os.getenv("OPENAI_API_KEY"))
    if not rag.has_documents():
        print("No documents in the knowledge base. Ingest content first.")
        sys.exit(1)

    dataset = DEFAULT_DATASET
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            dataset = json.load(f)

    report = RagasStyleEvaluator(rag).evaluate(dataset)

    print("\n" + "=" * 60)
    print("RAGAS-STYLE EVALUATION")
    print("=" * 60)
    for metric, value in report["averages"].items():
        label = metric.replace("_", " ").title()
        print(f"  {label:<22}: {value if value is not None else 'n/a'}")
    print(f"  Samples evaluated     : {report['count']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
