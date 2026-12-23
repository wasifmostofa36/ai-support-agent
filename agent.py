"""The agent: which step runs, and what happens next.

Run `python -m unittest` to check it.
"""
import time
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

import tools


class State(TypedDict, total=False):
    """Everything the agent knows during one message. Each step returns only what it changes."""
    question: str     # what the customer wrote
    email: str        # who is signed in. Comes from the app, never from the message text
    history: list     # earlier messages in this chat
    intent: str       # what they want. The full list is INTENTS in llm.py
    category: str     # billing, api, compliance, access or other
    mood: str         # green, yellow or red. Can bring in a person, but never changes what is allowed
    sign: str         # a quiet warning sign, such as "leaving". Like mood, it can only bring in a person
    account: dict     # the account record, once looked up
    topics: list      # help center titles the model picked
    also_asked: str   # a second question that came with a refund request
    update: str       # what the customer sees while a person reviews their refund
    notes: list       # help center notes that were found
    language: str     # the language they wrote in
    sources: list     # which notes or records the answer came from. For the team, not the customer
    decision: str     # a rule the answer must state, such as why a refund is not allowed
    error: str        # set when a step failed
    reply: str        # what the customer sees
    outcome: str      # answered, asked, refunded, handed_off or closed
    steps: list       # names of the steps that ran, in order


# The only account details the model may see. Payment details stay out of its reach.
MODEL_FIELDS = ("company", "role", "plan", "billing", "days_since_purchase", "amount_paid",
                "messages_used", "messages_included")


def did(state, step, **changes):
    """Record that a step ran, along with whatever it changed."""
    return {"steps": state["steps"] + [step], **changes}


def finish(state, step, reply, outcome):
    """Record the last step and add this exchange to the chat history."""
    said = "\n\n".join(part for part in (state["update"], reply) if part)
    history = state.get("history", []) + ["Customer: " + state["question"], "Agent: " + said]
    return did(state, step, reply=reply, outcome=outcome, history=history)


BOOKING_LINK = "https://pingwell.example/book"  # the support manager's calendar (made up)

# Requests that go straight to a person: why, what to do next, what the customer sees, and priority.
PERSON_NOW = {
    "urgent": (
        "Possible outage, break-in or lost data.",
        ["Check system status and recent logins for this account.",
         "Find out who is affected and since when.",
         "Contact the customer, even if there is no fix yet."],
        "This needs a person right away, so I've sent it to our on-call engineer.", "urgent"),
    "legal_threat": (
        "The customer mentioned legal action or a regulator.",
        ["Tell the support manager now.", "Find the open problem behind this and get it moving.",
         "Do not discuss fault or legal claims. Leave that to the manager."],
        "I understand how serious this is. I've sent it to a person on our team as a priority.", "urgent"),
    "wants_person": (
        "The customer asked for a person.",
        ["Read the chat so far.", "Reply, or call if they booked a time."],
        "Of course. I've asked a person on our team to help you. Feel free to write what it's about "
        f"here, so they can read it first. You can also book a call: {BOOKING_LINK}.", "normal"),
    "disputes_answer": (
        "The customer says our answer was wrong.",
        ["Check the answer against the help center.",
         "If it was wrong, correct it with the customer and fix the help article.",
         "If it was right, explain it a different way."],
        "I'm sorry about that. I don't want to guess a second time, so I've asked a person to check it.",
        "high"),
}

# Quiet warning signs. The customer may be perfectly polite: what a person should know, and do next.
WARNING_SIGNS = {
    "canceling": ("The customer wants to cancel. Customer success should reach out.",
                  ["Pass this to their CSM or sales rep today.",
                   "Check their recent tickets first, so you know what went wrong.",
                   "Ask what led to this. Offer a fix only if there is a real one.",
                   "They already have the steps to cancel. Do not make it harder or argue."]),
    "leaving": ("The customer may be thinking of leaving, though they did not say so.",
                ["Tell the account manager today.", "Ask what prompted the question before talking price.",
                 "Check their recent tickets for an open problem."]),
    "repeat_contact": ("The customer keeps having to come back about this.",
                       ["Read all of their recent tickets together, not just this one.",
                        "Own it until it is solved. Do not pass it on.",
                        "Offer a short call to walk through it."]),
    "workarounds": ("The customer has been given one workaround too many.",
                    ["List the workarounds they are using.", "Ask engineering about a real fix.",
                     "Tell the customer what will happen, without promising a date."]),
    "pressure": ("The customer has a problem and someone is waiting on them for an answer.",
                 ["Reply before their deadline, even if the answer is not complete.",
                  "Help them explain it to the person who is asking."]),
    "exception": ("A loyal customer asked for a small billing exception.",
                  ["Check how long they have been with us and their payment history.",
                   "Decide on the exception, and explain why either way."]),
}


# ===================== Routing =====================
def route_after_triage(state):
    """Decide the first step after a message is sorted."""
    if state["error"]:
        return "hand_off"

    # These should never wait for an AI answer: an outage or break-in, a legal threat, someone who
    # asked for a person, or someone we may already have told something wrong.
    if state["intent"] in PERSON_NOW:
        return "hand_off"

    # A quiet warning sign with nothing to answer: a list of questions or a cheerful goodbye would miss it.
    if state["sign"] and state["intent"] in ("unclear", "resolved"):
        return "hand_off"

    # Very upset and we can't tell why: a person should ask, not a list of questions from us.
    if state["intent"] == "unclear" and state["mood"] == "red":
        return "hand_off"

    # Too vague to act on, so ask before sending it to a person.
    if state["intent"] == "unclear":
        return "ask_customer"

    # Their problem is solved, so thank them and close the chat.
    if state["intent"] == "resolved":
        return "close_chat"

    # Plan, role and purchase date decide a refund, so check the account first.
    if state["intent"] in ("refund", "refund_exception", "delete_account"):
        return "look_up_account"

    # Bill totals depend on their plan and usage. Other questions only need the help center.
    if state["intent"] == "question" and state["category"] == "billing":
        return "look_up_account"

    return "search_help"


# ===================== Refund approval =====================
def refund_card(state):
    """What a reviewer needs to decide in about 10 seconds. Money first, then risk, then why."""
    account = state["account"]
    return {
        "action": "Refund",
        "amount": account["amount_paid"],
        "originally_paid": account["amount_paid"],
        "goes_back_to": f"{account['paid_with']} (payment {account['payment_id']})",
        "open_dispute": "YES" if account["open_dispute"] else "no",
        "company": account["company"],
        "email": account["email"],
        "plan": f"{account['plan']}, {account['billing']}, bought {account['days_since_purchase']} days ago",
        "usage": f"{account['messages_used']} of {account['messages_included']} messages",
        "history": f"${account['lifetime_paid']} paid, ${account['lifetime_refunded']} refunded before",
        "rules_passed": tools.REFUND_RULES,
        "customer_said": state["question"],
        "customer_mood": state["mood"],
    }


def approve_refund(state):
    """Pause for a person before any money moves. Only eligible refunds reach this step."""
    # The graph stops at interrupt() and waits. When it resumes, this function runs again from
    # the top, so nothing above this line may change data.
    answer = interrupt(refund_card(state))

    # Only an exact yes with a name counts. Anything else is treated as a no.
    approved = isinstance(answer, dict) and answer.get("approved") is True and answer.get("by")
    if not approved:
        return open_ticket(
            state, "approve_refund", "The reviewer did not approve this refund.",
            ["Ask the reviewer why.", "Explain the decision to the customer."],
            "Your refund request needs a closer look, so I've passed it to our support team.")
    try:
        amount = tools.issue_refund(state["email"], approved_by=answer["by"])
    except ValueError as problem:  # something changed while the request was waiting
        return open_ticket(
            state, "approve_refund", f"Approved, but blocked: {problem}",
            ["Check what changed on the account since the request.", "Update the customer."],
            "Your refund request needs a closer look, so I've passed it to our support team.")
    if state["sign"]:  # the refund is done, but someone still needs to hear about the warning sign
        tools.create_ticket(state["email"], write_ticket(state, *WARNING_SIGNS[state["sign"]]), "high")
    reply = f"Your refund of ${amount:,} was approved. It goes back to your {state['account']['paid_with']}."
    return finish(state, "approve_refund", reply, "refunded")


# ===================== Account lookup =====================
RETRY_WAITS = (1, 2)  # seconds before the 2nd and 3rd try. A customer is waiting in the chat.
DATABASE_DOWN = "The account database did not respond after 3 tries."
NO_ACCOUNT = "No account was found for this email."
MODEL_DOWN = "The AI service did not respond."


def look_up_account(state):
    """Get the account record. A timeout is worth retrying. A missing account is not."""
    for wait in (0, *RETRY_WAITS):
        time.sleep(wait)
        try:
            account = tools.get_account(state["email"])
        except tools.LookupFailed:
            continue
        if account is None:
            return did(state, "look_up_account", error=NO_ACCOUNT)
        return did(state, "look_up_account", account=account)
    return did(state, "look_up_account", error=DATABASE_DOWN)


# ===================== Handing off to a person =====================
STEP_NOTES = {  # what each step means to someone reading a ticket
    "triage": "Sorted the message",
    "look_up_account": "Tried to look up the account",
    "check_refund": "Checked the refund rules",
    "search_help": "Searched the help center",
    "write_answer": "Sent an answer",
}


def write_ticket(state, reason, next_steps):
    """A short brief, so the person who picks this up needn't start over."""
    account = state["account"]
    known = (f"{account['company']}, {account['role']}, {account['plan']} plan, {account['billing']}"
             if account else "Account details not available")
    done = [f"{STEP_NOTES[step]} ({state['intent']}, {state['category']})" if step == "triage"
            else STEP_NOTES[step] for step in state["steps"] if step in STEP_NOTES]
    return "\n".join([
        f"WHY THIS CAME TO YOU: {reason}",
        f"CUSTOMER MOOD: {state['mood'].upper()}",
        *([f"WARNING SIGN: {WARNING_SIGNS[state['sign']][0]}"] if state["sign"] else []),
        f"THEY WROTE: {state['question']}",
        f"ACCOUNT: {state['email']}. {known}",
        *([f"EARLIER IN THE CHAT: {' / '.join(state['history'][-4:])}"] if state.get("history") else []),
        "DONE SO FAR: " + "; ".join(done),
        "NEXT STEPS:",
        *(f"  {number}. {step}" for number, step in enumerate(next_steps, 1)),
    ])


def open_ticket(state, step, reason, next_steps, reply, priority="normal"):
    """Send the conversation to a person and tell the customer what happens next."""
    number = tools.create_ticket(state["email"], write_ticket(state, reason, next_steps), priority)
    return finish(state, step, f"{reply} Your ticket number is {number}.", "handed_off")


def model_down(state, step):
    return {**open_ticket(
        state, step, MODEL_DOWN, ["Answer the customer directly.", "Check the AI service."],
        "I'm having trouble on our side right now, so I've passed your message to our support team."),
        "error": MODEL_DOWN}


def hand_off(state):
    if state["error"] == MODEL_DOWN:
        return model_down(state, "hand_off")
    if state["intent"] in PERSON_NOW:
        return open_ticket(state, "hand_off", *PERSON_NOW[state["intent"]])
    if state["sign"] and state["intent"] in ("unclear", "resolved") and state["mood"] != "red":
        return open_ticket(
            state, "hand_off", *WARNING_SIGNS[state["sign"]],
            "Thanks for telling us. I've asked a person on our team to look at this and follow up with "
            f"you. If you'd rather talk now, you can book a call: {BOOKING_LINK}.", "high")
    if state["intent"] == "unclear":
        return open_ticket(
            state, "hand_off", "The customer is very upset, and it isn't clear what went wrong.",
            ["Reach out personally and ask what happened.", "Check their recent tickets."],
            "I'm sorry this has been so frustrating. I've asked a person on our team to contact you. "
            f"If you'd rather talk now, you can book a call: {BOOKING_LINK}.", "high")
    if state["intent"] == "delete_account" and not state["error"]:
        return open_ticket(
            state, "hand_off", "An admin asked us to delete the whole account and its data.",
            ["Confirm the request with the admin. This cannot be undone.",
             "Offer a chat export first if their plan includes it.", "Ask why they are leaving."],
            "Deleting an account is permanent, so a person will confirm it with you first. Nothing has "
            "been deleted.", "high")
    finish_request = ("Check the refund rules, then get approval." if state["intent"].startswith("refund")
                      else "Confirm the deletion request with an admin."
                      if state["intent"] == "delete_account" else "Answer their billing question.")
    if state["error"] == NO_ACCOUNT:
        return open_ticket(
            state, "hand_off", NO_ACCOUNT,
            ["Ask which email or company name the account is under.", finish_request],
            "I couldn't find an account for the email you're signed in with, so I've asked our "
            "support team to help.")
    return open_ticket(
        state, "hand_off", state["error"] or "The agent could not finish this.",
        ["Check that the account database is back up.", f"Look up {state['email']}.",
         finish_request, "Reply to the customer on this ticket."],
        "I tried to look up your account, but our system is having trouble right now. I've passed "
        "your request to our support team with the details, so you won't need to repeat yourself.")


# ===================== The other steps =====================
def ask_customer(state):
    reply = ("Sorry about that. So I can look into it: what were you trying to do, and what "
             "happened? Is it only you or your whole team, and when did it start? "
             "If you saw an error message, please paste it here.")
    return finish(state, "ask_customer", reply, "asked")


def close_chat(state):
    return finish(state, "close_chat", "I'm glad that's sorted. Thank you for your patience, and "
                  "write back any time if you need us.", "closed")


def route_after_answer(state):
    """Angry, or showing a quiet warning sign: they get the answer, and a person follows up too."""
    if state["outcome"] == "answered":  # the model already wrote this in the customer's language
        return "follow_up" if state["mood"] == "red" or state["sign"] else END
    return route_to_language(state)


def route_to_language(state):
    return "translate" if state["language"] != "English" else END


def follow_up(state):
    reason, next_steps = "The customer is very upset, so a person should follow up.", [
        "Read the answer they were given (below).", "Reach out personally.",
        "Do not promise anything the rules do not allow."]
    opening = "I can tell this has been frustrating, so I've also asked"
    if state["mood"] != "red":  # polite on the surface, so don't tell them how they feel
        reason, next_steps = WARNING_SIGNS[state["sign"]]
        opening = "I've also asked"
    ticket = write_ticket(state, reason, next_steps)
    number = tools.create_ticket(state["email"], f"{ticket}\nTHE AGENT SAID: {state['reply']}", "high")
    if state["sign"] == "canceling" and state["mood"] != "red":
        # Let them leave without a hurdle. One optional question, asked once.
        if any("what led to this" in line for line in state["history"]):
            reply = (f"{state['reply']}\n\nThanks for telling us. I've passed that to our customer success "
                     f"team. Your ticket number is {number}.")
            history = state["history"][:-1] + ["Agent: " + reply]
            return did(state, "follow_up", reply=reply, outcome="handed_off", history=history)
        reply = (f"{state['reply']}\n\nYou don't need to wait for us. I've let our customer success team "
                 "know, and they may reach out in case there's something we can fix. If you'd like to share "
                 f"what led to this, just reply here. Your ticket number is {number}.")
        history = state["history"][:-1] + ["Agent: " + reply]
        return did(state, "follow_up", reply=reply, outcome="handed_off", history=history)
    reply = (f"{state['reply']}\n\n{opening} a person on "
             f"our support team to follow up with you. Your ticket number is {number}. If you'd rather "
             f"talk now, you can book a call: {BOOKING_LINK}.")
    history = state["history"][:-1] + ["Agent: " + reply]
    return did(state, "follow_up", reply=reply, outcome="handed_off", history=history)


def check_refund(state):
    problem = tools.refund_problem(state["account"])
    return did(state, "check_refund", decision=f"Refund not allowed. {problem}" if problem else "")


def search_help(state):
    query = state["question"]
    if state.get("account"):  # so billing questions also find the note about their plan
        query += f" {state['account']['plan']} plan messages cost"
    changes = {"notes": tools.search_help(query, state["topics"])}
    if state["intent"] == "mfa_reset":
        changes["decision"] = "Support never resets MFA. Only an admin on their account can do it."
    if state["intent"] == "other_company":
        changes["decision"] = ("We only share account details with an admin of that company. One of their "
                               "admins can ask us while signed in, or add this person as a user.")
    if state["account"] and state["account"]["role"] != "admin":
        # Remove the record for every kind of request, so the model never sees what it must not share.
        changes["account"] = {}
        if state["intent"] == "delete_account":  # admins were already sent to a person
            changes["decision"] = "Only an admin on the account can ask for it to be deleted."
        elif not state["decision"]:
            changes["decision"] = ("This person is not an account admin, so do not share their company's "
                                   "billing or usage details. An admin can ask. General pricing is fine.")
    return did(state, "search_help", **changes)


def route_after_lookup(state):
    if state.get("error"):
        return "hand_off"
    if state["intent"] == "delete_account":
        return "hand_off" if state["account"]["role"] == "admin" else "search_help"
    return "check_refund" if state["intent"].startswith("refund") else "search_help"


def route_after_refund_check(state):
    if not state["decision"]:
        return "tell_customer"
    if state["intent"] == "refund_exception" and tools.exception_possible(state["account"]):
        return "review_exception"
    return "search_help"


def review_exception(state):
    """A person decides. The customer is never told an amount or that an exception is likely."""
    account = state["account"]
    return open_ticket(
        state, "review_exception", "Asked for an exception on an annual plan past the refund window.",
        ["The standard answer is no. Annual plans are prepaid.",
         f"If you make an exception, the unused part is worth about ${tools.unused_value(account):,.2f}.",
         "Tell the customer the decision and the reason."],
        f"Annual plans can only be refunded within {tools.REFUND_WINDOW_DAYS} days of purchase, so I can't "
        "approve this. I've asked a person to review your request, but I can't promise a different answer.")


def checked_sources(result, notes, facts, decision):
    """Keep only sources the model was really given. No real source means we don't trust the answer."""
    given = {note.split(":")[0] for note in notes}
    given |= {"ACCOUNT"} if facts else set()
    given |= {"DECISION"} if decision else set()
    return [source for source in result["sources"] if source in given] if result["answer"] else []


def gap_ticket(state, what):
    """Nobody has written this answer yet, so ask a person and flag the missing article."""
    return tools.create_ticket(state["email"], write_ticket(
        state, f"The help center does not answer this: {what}",
        ["Find the right answer and reply to the customer.", "Add it to the help center."]),
        "high" if state["sign"] else "normal")


def build_agent(model):
    """Connect the steps. `model` does the sorting and writing (see llm.py)."""
    def triage(state):
        try:
            return did(state, "triage", **model.triage(state["question"], state.get("history", [])))
        except Exception:  # whatever went wrong, the customer still needs a person
            return did(state, "triage", intent="unclear", category="other", mood="unknown",
                       error=MODEL_DOWN)

    def write_answer(state):
        facts = {name: state["account"][name] for name in MODEL_FIELDS} if state["account"] else {}
        try:
            result = model.answer(state["question"], state.get("history", []), state["notes"],
                                  facts, state["decision"])
        except Exception:
            return model_down(state, "write_answer")
        sources = checked_sources(result, state["notes"], facts, state["decision"])
        missing = result["missing"]
        if "DECISION" in sources and not state["also_asked"]:
            missing = ""  # a rule settled it. The details we held back are not a gap in the help center
        if sources and not missing:
            return {**finish(state, "write_answer", result["answer"], "answered"), "sources": sources}
        number = gap_ticket(state, missing or state["question"])
        reply = ("I don't have a confirmed answer to that, so I've passed it to our support team rather "
                 f"than guess. They'll reply to you. Your ticket number is {number}.")
        if sources:
            reply = (f"{result['answer']}\n\nI don't have a confirmed answer to the rest, so I've passed "
                     f"it to our support team. Your ticket number is {number}.")
        return {**finish(state, "write_answer", reply, "handed_off"), "sources": sources}

    def in_their_language(state, text):
        if state["language"] == "English":
            return text
        try:
            return model.translate(text, state["language"]) or text
        except Exception:
            return text  # English is better than nothing

    def tell_customer(state):
        """Don't leave them waiting: say the refund is in review, and answer anything else now."""
        update, error = "Your refund request is with a person on our team for review.", ""
        if state["also_asked"]:
            notes = tools.search_help(state["also_asked"], state["topics"])
            try:
                result = model.answer(state["also_asked"], [], notes, {}, "")
            except Exception:
                result, error = {"answer": "", "sources": [], "missing": ""}, MODEL_DOWN
            sourced = checked_sources(result, notes, {}, "")
            if sourced:
                update += "\n\n" + result["answer"]
            if not sourced or result["missing"]:
                number = gap_ticket(state, result["missing"] or state["also_asked"])
                what = "the rest" if sourced else "your other question"
                update += (f"\n\nI don't have a confirmed answer to {what}, so I've passed it to our "
                           f"support team. Your ticket number is {number}.")
        return did(state, "tell_customer", update=in_their_language(state, update), error=error)

    def translate(state):
        """Fixed messages are written in English, so put them in the customer's language."""
        return did(state, "translate", reply=in_their_language(state, state["reply"]))

    graph = StateGraph(State)
    for step in (triage, look_up_account, check_refund, approve_refund, search_help, write_answer,
                 ask_customer, hand_off, close_chat, follow_up, tell_customer,
                 review_exception, translate):
        graph.add_node(step.__name__, step)
    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", route_after_triage,
                                ["hand_off", "ask_customer", "look_up_account", "search_help",
                                 "close_chat"])
    graph.add_conditional_edges("look_up_account", route_after_lookup,
                                ["hand_off", "check_refund", "search_help"])
    graph.add_conditional_edges("check_refund", route_after_refund_check,
                                ["search_help", "tell_customer", "review_exception"])
    graph.add_edge("tell_customer", "approve_refund")
    graph.add_edge("search_help", "write_answer")
    graph.add_conditional_edges("write_answer", route_after_answer,
                                ["follow_up", "translate", END])
    for last in ("ask_customer", "hand_off", "approve_refund", "close_chat", "follow_up",
                 "review_exception"):
        graph.add_conditional_edges(last, route_to_language, ["translate", END])
    graph.add_edge("translate", END)
    return graph.compile(checkpointer=InMemorySaver())  # the saver is what lets it pause and resume


def new_message(question, email):
    """Input for one message. Clears everything from the last one except the chat history."""
    return {"question": question, "email": email, "intent": "", "category": "", "mood": "", "sign": "",
            "account": {}, "topics": [], "also_asked": "", "update": "", "language": "English",
            "notes": [], "sources": [], "decision": "", "error": "", "reply": "", "outcome": "",
            "steps": []}
