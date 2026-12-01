import argparse
import json
from pathlib import Path
from .data import import_squad
from .experiment import run
from .report import build_report


def main():
    parser = argparse.ArgumentParser(description="RAG retrieval under equal context budgets")
    sub = parser.add_subparsers(dest="command", required=True)
    experiment = sub.add_parser("run", help="Run a reproducible experiment")
    experiment.add_argument("--config", required=True, type=Path)
    experiment.add_argument("--output", required=True, type=Path)
    experiment.add_argument("--root", type=Path, default=Path.cwd())
    experiment.add_argument("--resume-from", type=Path, help="Reuse chunks and completed vector indexes from an identical run")
    squad = sub.add_parser("import-squad", help="Convert a local official SQuAD JSON file")
    squad.add_argument("--source", required=True, type=Path)
    squad.add_argument("--output", required=True, type=Path)
    squad.add_argument("--articles", type=int, default=8)
    squad.add_argument("--questions", type=int, default=200)
    squad.add_argument("--seed", type=int, default=42)
    report = sub.add_parser("report", help="Rebuild the portable HTML report")
    report.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        print(run(config, args.root, args.output, args.resume_from).resolve())
    elif args.command == "import-squad":
        if args.articles <= 0 or args.questions <= 0:
            parser.error("articles and questions must be positive")
        documents, queries = import_squad(args.source, args.output, args.articles, args.questions, args.seed)
        print(f"Imported {documents} documents, {queries} answerable queries")
    else:
        print(build_report(args.directory).resolve())


if __name__ == "__main__":
    main()
