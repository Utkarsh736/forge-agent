import argparse
import sys

from dotenv import load_dotenv

from forge_agent.providers.groq import ask_groq


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(prog="forge")
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the model")
    args = parser.parse_args()

    prompt = " ".join(args.prompt) or input("You: ").strip()
    if not prompt:
        print("Enter a prompt.", file=sys.stderr)
        return 2

    try:
        print(ask_groq(prompt))
    except RuntimeError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 1

    return 0
