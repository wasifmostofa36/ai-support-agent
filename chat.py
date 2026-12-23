"""Talk to the agent in your terminal.

    python chat.py --offline                              free, no key
    python chat.py --email omar@peachtreegym.example      uses OPENROUTER_API_KEY
"""
import argparse
import os
import sys

from langgraph.types import Command

import tools
from agent import build_agent, new_message
from llm import DEFAULT_MODEL, OfflineModel, OnlineModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", default="maya@brightdental.example", help="who is signed in")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--db-failures", type=int, default=0, help="make the account lookup fail N times")
    args = parser.parse_args()
    tools.reset(failures=args.db_failures)
    if not args.offline and not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY, or add --offline. See README.md.")

    agent = build_agent(OfflineModel() if args.offline else OnlineModel(args.model))
    config = {"configurable": {"thread_id": "terminal"}}
    print(f"Signed in as {args.email}. Press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            break
        if not question:
            break
        result = agent.invoke(new_message(question, args.email), config)
        while "__interrupt__" in result:
            print(f"\nAgent: {result['update']}")
            print("\n--- A PERSON MUST DECIDE ---")
            for key, value in result["__interrupt__"][0].value.items():
                print(f"{key}: {value}")
            approved = input("Approve? (yes/no): ").strip().lower() == "yes"
            by = input("Reviewer name: ").strip() if approved else ""
            result = agent.invoke(Command(resume={"approved": approved, "by": by}), config)
        print(f"\nAgent: {result['reply']}")
        print(f"[{result['outcome']}: {' > '.join(result['steps'])}]")
    if tools.tickets:
        print("\nTickets opened:")
        for ticket in tools.tickets:
            print(f"\n{ticket['number']} ({ticket['priority']})\n{ticket['summary']}")


if __name__ == "__main__":
    main()
