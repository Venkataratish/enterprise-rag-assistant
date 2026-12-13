"""Command-line interface for the RAG assistant."""

from __future__ import annotations

import argparse
import json

from .core import TfidfIndex, answer_question, evaluate_recall_at_k, load_documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask questions over local documents.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask = subparsers.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    ask.add_argument("--data", default="data/sample")
    ask.add_argument("--top-k", type=int, default=3)

    evaluate = subparsers.add_parser("eval", help="Run retrieval evaluation")
    evaluate.add_argument("--data", default="data/sample")
    evaluate.add_argument("--eval-file", default="data/eval.jsonl")
    evaluate.add_argument("--top-k", type=int, default=3)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    index = TfidfIndex(load_documents(args.data))

    if args.command == "ask":
        answer = answer_question(index, args.question, top_k=args.top_k)
        print(answer.text)
        if answer.citations:
            print("\nSources:", ", ".join(answer.citations))
    elif args.command == "eval":
        result = evaluate_recall_at_k(index, args.eval_file, top_k=args.top_k)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
