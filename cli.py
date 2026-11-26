"""Interactive & single-shot CLI for the IPL Dataset Q&A Agent (Ollama + Offline)."""

from __future__ import annotations

import argparse
import sys
import time

from ipl_agent import DEFAULT_CSV_PATH, EXAMPLE_QUESTIONS, IPLDatasetAgent
from ollama_client import DEFAULT_OLLAMA_URL, OllamaClient


def print_response(agent_resp) -> None:
    print()
    print(agent_resp.answer)
    if agent_resp.table is not None and not agent_resp.table.empty:
        print()
        print(agent_resp.table.to_string(index=False))
    if agent_resp.sql_or_logic:
        print(f"\n[Logic: {agent_resp.sql_or_logic}]")
    print("-" * 60)


def run_repl(
    agent: IPLDatasetAgent,
    use_ollama: bool,
    model: str | None,
    ollama_url: str,
) -> None:
    mode_label = f"Ollama ({model})" if use_ollama and model else "Offline Rule Engine"
    print("=" * 60)
    print(f"  IPL Dataset Q&A Agent [{mode_label}]")
    print("=" * 60)
    print(
        f"Loaded {len(agent.df):,} deliveries across {agent.df['match_id'].nunique()} matches "
        f"({min(agent.seasons)}-{max(agent.seasons)})."
    )
    print("Type a question, 'examples', 'sql: SELECT ...', or 'exit' to quit.\n")

    while True:
        try:
            q = input("Ask IPL Agent > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if q.lower() in {"help", "examples"}:
            print("\nExample questions:")
            for idx, ex in enumerate(EXAMPLE_QUESTIONS, 1):
                print(f"  {idx:2d}. {ex}")
            print(
                "  -- Or run custom SQL: sql: SELECT striker, SUM(runs_off_bat) AS runs "
                "FROM deliveries GROUP BY striker ORDER BY runs DESC LIMIT 5\n"
            )
            continue

        t0 = time.perf_counter()
        if use_ollama:
            resp = agent.ask_with_ollama(q, model=model, ollama_url=ollama_url)
        else:
            resp = agent.ask(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print_response(resp)
        print(f"(Answered in {elapsed_ms:.1f} ms)\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="IPL Dataset Q&A Agent CLI (Ollama + Offline)")
    parser.add_argument(
        "question",
        nargs="*",
        help="Optional single question to ask (omit for interactive mode).",
    )
    parser.add_argument(
        "--csv",
        default=DEFAULT_CSV_PATH,
        help="Path to IPL Dataset CSV file.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model name (e.g. llama3.2:1b, neolinschen/llama-coding:1b).",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help="Ollama server URL (default: http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline rule-based engine without calling Ollama.",
    )
    args = parser.parse_args()

    agent = IPLDatasetAgent(args.csv)
    use_ollama = not args.offline
    chosen_model = args.model

    if use_ollama and not chosen_model:
        client = OllamaClient(base_url=args.ollama_url)
        chosen_model = client.pick_default_model()
        if not chosen_model:
            use_ollama = False

    if args.question:
        query = " ".join(args.question)
        resp = (
            agent.ask_with_ollama(query, model=chosen_model, ollama_url=args.ollama_url)
            if use_ollama
            else agent.ask(query)
        )
        print_response(resp)
        return 0

    run_repl(agent, use_ollama=use_ollama, model=chosen_model, ollama_url=args.ollama_url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
