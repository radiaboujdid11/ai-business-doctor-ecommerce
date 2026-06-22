"""Phase 9 — demonstrates the rule-based AI Business Consultant against the
4 canonical questions from the project spec, plus a couple of paraphrases to
show the keyword router isn't just matching exact strings, and the fallback.
"""
from src.consultant.context import load_context
from src.consultant.qa import ask


QUESTIONS = [
    "Why are sales decreasing?",
    "Which customers should we target?",
    "What products should we promote?",
    "Which sellers perform best?",
    "Is our revenue dropping this quarter?",  # paraphrase -> sales_trend
    "What's the weather like today?",  # no match -> general fallback
]


def main() -> None:
    ctx = load_context()

    for question in QUESTIONS:
        print("=" * 80)
        print(f"Q: {question}")
        answer = ask(question, ctx)
        print(f"\n{answer['headline']}\n")
        for d in answer["details"]:
            print(f"  - {d}")
        if answer["recommendation"]:
            print(f"\n  Recommendation: {answer['recommendation']}")
        print()


if __name__ == "__main__":
    main()
