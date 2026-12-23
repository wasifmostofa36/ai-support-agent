"""The things the agent can do. All data is fake and resets each time you run it."""
import json
import re
from pathlib import Path

DATA = Path(__file__).parent / "data"
REFUND_WINDOW_DAYS = 30
REFUND_RULES = f"admin, annual plan, within {REFUND_WINDOW_DAYS} days, not refunded before, no open dispute"

accounts = {}
tickets = []
refund_log = []  # who approved what
failures_left = 0  # tests set this to make the account database fail a few times


class LookupFailed(Exception):
    """The account database did not answer. Trying again may work."""


def reset(failures=0):
    """Put the fake data back to its starting state."""
    global failures_left
    accounts.clear()
    for account in json.loads((DATA / "accounts.json").read_text(encoding="utf-8")):
        accounts[account["email"]] = account
    tickets.clear()
    refund_log.clear()
    failures_left = failures


def get_account(email):
    """Return a copy of the account, or None if there isn't one. May raise LookupFailed."""
    global failures_left
    if failures_left > 0:
        failures_left -= 1
        raise LookupFailed("account database timed out")
    account = accounts.get(email)
    return dict(account) if account else None


def refund_problem(account):
    """Return why a refund is not allowed, or None if it is. Policy lives in code, not in a prompt."""
    # Role comes first, so nobody else learns anything about the payment.
    if account["role"] != "admin":
        return "Only an account admin can ask for a refund."
    if account["refunded"]:
        return "This account was already refunded."
    if account["open_dispute"]:  # refunding a disputed payment could pay the money back twice
        return "This payment has an open dispute with the bank, which has to be settled first."
    if account["billing"] != "annual":
        return "Monthly plans are not refunded after the billing date."
    if account["days_since_purchase"] > REFUND_WINDOW_DAYS:
        return f"Annual plans can only be refunded within {REFUND_WINDOW_DAYS} days of purchase."
    return None


def exception_possible(account):
    """An annual plan past the window. The answer is no, but a person may review a rare exception."""
    return (account["role"] == "admin" and account["billing"] == "annual"
            and not account["refunded"] and not account["open_dispute"]
            and account["days_since_purchase"] > REFUND_WINDOW_DAYS)


def unused_value(account):
    """What the unused part of an annual plan is worth. For reviewers only."""
    days_left = max(0, 365 - account["days_since_purchase"])
    return round(account["amount_paid"] * days_left / 365, 2)


def issue_refund(email, approved_by):
    """Refund an account. Checks everything again, so no caller can skip the rules."""
    if not approved_by:
        raise PermissionError("A refund needs a person's approval.")
    account = accounts[email]
    problem = refund_problem(account)
    if problem:
        raise ValueError(problem)
    account["refunded"] = True
    refund_log.append({"email": email, "amount": account["amount_paid"],
                       "payment_id": account["payment_id"], "approved_by": approved_by})
    return account["amount_paid"]


def create_ticket(email, summary, priority):
    """Open a ticket for a person to handle and return its number."""
    number = f"T-{1001 + len(tickets)}"
    tickets.append({"number": number, "email": email, "summary": summary, "priority": priority})
    return number


STOP_WORDS = set("a an and any are at be can do does for from get have how i in is it me my of on or "
                 "our please that the this to we what when where why will with you your".split())


def words(text):
    """Lowercase words with a trailing 's' removed, so 'webhooks' matches 'webhook'."""
    found = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found} - STOP_WORDS


def help_notes():
    """Return the help center as {title: full note}."""
    lines = (DATA / "help_center.md").read_text(encoding="utf-8").splitlines()
    return {line[2:].split(":")[0]: line[2:] for line in lines if line.startswith("- ")}


def search_help(question, topics=(), limit=4):
    """Return the most useful notes: topics the model picked first, then notes that share words."""
    notes = help_notes()
    picked = [notes[title] for title in topics if title in notes]
    wanted = words(question)
    scored = [(len(wanted & words(note)), note) for note in notes.values() if note not in picked]
    scored = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])
    return (picked + [note for _, note in scored])[:limit]


reset()
