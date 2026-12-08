"""CLI:  python -m copilot.cli {generate | sql | ask | eval}"""
import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="copilot", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="(re)build the synthetic dataset")
    s = sub.add_parser("sql", help="run guarded SQL directly (no LLM needed)")
    s.add_argument("query")
    a = sub.add_parser("ask", help="ask the copilot a question (needs OPENROUTER_API_KEY)")
    a.add_argument("question")
    a.add_argument("--show-sql", action="store_true")
    e = sub.add_parser("eval", help="run the evaluation set")
    e.add_argument("--gold-only", action="store_true", help="only check gold SQL (no LLM, no cost)")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--only", default=None, help="comma-separated question ids, e.g. Q05,Q06")
    args = p.parse_args(argv)

    if args.cmd == "generate":
        from .synthetic import generate
        generate()
    elif args.cmd == "sql":
        from .sqlguard import GuardError, SqlError, run_query
        try:
            r = run_query(args.query)
        except (GuardError, SqlError) as ex:
            print(f"BLOCKED/ERROR: {getattr(ex, 'message', ex)}", file=sys.stderr)
            return 2
        print(json.dumps({"columns": r.columns, "rows": r.rows[:50], "row_count": r.row_count,
                          "truncated": r.truncated}, indent=2, default=str))
    elif args.cmd == "ask":
        from .agent import Copilot, LLMError, MissingApiKey
        try:
            r = Copilot().ask(args.question)
        except (MissingApiKey, LLMError) as ex:
            print(ex, file=sys.stderr)
            return 2
        print(r.answer)
        if args.show_sql:
            for q in r.queries:
                print(f"\n[{q['status']}] {q['sql']}")
        print(f"\n(audit {r.audit_id} | {r.latency_s:.1f}s | tokens in/out "
              f"{r.usage['input_tokens']}/{r.usage['output_tokens']})")
    elif args.cmd == "eval":
        from evals.runner import run_eval, run_gold_check
        return run_gold_check() if args.gold_only else run_eval(limit=args.limit, only=args.only.split(',') if args.only else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
