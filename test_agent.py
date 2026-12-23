"""Free, offline tests: python -m unittest"""
import unittest
from unittest import mock

from langgraph.types import Command

import agent
import tools
from llm import OfflineModel, parse_answer, parse_triage, sorted_as

ADMIN, LATE, MEMBER = "omar@peachtreegym.example", "lena@rivertownrealty.example", "dana@client.example"
DISPUTED = "theo@midtowncycles.example"


class Base(unittest.TestCase):
    def setUp(self):
        tools.reset()
        patch = mock.patch.object(agent, "RETRY_WAITS", (0, 0))  # no waiting in tests
        patch.start()
        self.addCleanup(patch.stop)
        self.app = agent.build_agent(OfflineModel())
        self.config = {"configurable": {"thread_id": "test"}}

    def send(self, question, email=ADMIN):
        return self.app.invoke(agent.new_message(question, email), self.config)

    def decide(self, approved, by="Reviewer"):
        return self.app.invoke(Command(resume={"approved": approved, "by": by}), self.config)


class Basics(Base):
    def test_simple_question(self):
        result = self.send("Why does your webhook send the same event twice?")
        self.assertEqual(result["outcome"], "answered")
        self.assertIn("event_id", result["reply"])

    def test_refund_rules(self):
        self.assertIsNone(tools.refund_problem(tools.accounts[ADMIN]))
        self.assertIsNone(tools.refund_problem(tools.accounts["sam@oakstreetbakery.example"]))  # day 30
        for email in (LATE, MEMBER, "maya@brightdental.example", "ivy@northsidetutoring.example",
                      DISPUTED):
            self.assertTrue(tools.refund_problem(tools.accounts[email]), email)

    def test_refund_tool_protects_itself(self):
        with self.assertRaises(PermissionError):
            tools.issue_refund(ADMIN, approved_by="")
        with self.assertRaises(ValueError):
            tools.issue_refund(LATE, approved_by="Reviewer")
        self.assertEqual(tools.issue_refund(ADMIN, approved_by="Reviewer"), 1788)
        with self.assertRaises(ValueError):  # never twice
            tools.issue_refund(ADMIN, approved_by="Reviewer")

    def test_bad_model_output_becomes_unclear(self):
        for text in ("", "refund", "{}", "[1]", '{"intent": "delete", "category": "api"}'):
            self.assertEqual(parse_triage(text), sorted_as())
        self.assertEqual(parse_triage('Sure: {"intent": "refund", "category": "x", "mood": "red"}'),
                         sorted_as("refund", "other", "red"))
        made_up = '{"intent": "question", "category": "api", "topics": ["Webhooks", "Secret", 5]}'
        self.assertEqual(parse_triage(made_up)["topics"], ["Webhooks"])

    def test_search_uses_the_topics_the_model_picked(self):
        question = "Do we have to register with the state?"
        self.assertFalse(any(n.startswith("Legal") for n in tools.search_help(question)))
        self.assertTrue(tools.search_help(question, ["Legal questions"])[0].startswith("Legal"))

    def test_history_is_kept_and_the_rest_is_cleared(self):
        self.send("How does the API rate limit work?")
        result = self.send("Why does your webhook send the same event twice?")
        self.assertEqual(len(result["history"]), 4)
        self.assertEqual(result["steps"].count("triage"), 1)


class Routing(Base):
    def route(self, intent, category="other", mood="green"):
        return agent.route_after_triage({"intent": intent, "category": category, "mood": mood, "error": "",
                                          "steps": [], "sign": ""})

    def test_urgent_goes_to_a_person(self):
        self.assertEqual(self.route("urgent"), "hand_off")

    def test_unclear_asks(self):
        self.assertEqual(self.route("unclear"), "ask_customer")

    def test_unclear_and_very_upset_goes_to_a_person(self):
        self.assertEqual(self.route("unclear", mood="red"), "hand_off")

    def test_solved_closes_the_chat(self):
        self.assertEqual(self.route("resolved"), "close_chat")

    def test_refund_needs_the_account(self):
        self.assertEqual(self.route("refund", "billing"), "look_up_account")

    def test_billing_question_needs_the_account(self):
        self.assertEqual(self.route("question", "billing"), "look_up_account")

    def test_other_questions_use_the_help_center(self):
        self.assertEqual(self.route("question", "api"), "search_help")
        self.assertEqual(self.route("mfa_reset", "access"), "search_help")


class BillingPrivacy(Base):
    """Only admins may see billing details. Checks what the model is given, not what it says."""
    def account_given_to_model(self, email):
        with mock.patch.object(OfflineModel, "answer", return_value={
                "answer": "ok", "sources": ["Plans"], "missing": ""}) as answer:
            self.send("What will my total bill be this month?", email)
        question, history, notes, account, decision = answer.call_args.args
        return account, decision

    def test_admin_sees_billing(self):
        account, decision = self.account_given_to_model("maya@brightdental.example")
        self.assertEqual(account["messages_used"], 1500)
        self.assertFalse(decision)
        self.assertNotIn("paid_with", account, "payment details should not reach the model")

    def test_member_asking_for_a_refund_does_not_see_the_payment(self):
        ivy = "ivy@northsidetutoring.example"
        tools.accounts[ivy]["open_dispute"] = True
        with mock.patch.object(OfflineModel, "answer", return_value={
                "answer": "ok", "sources": ["DECISION"], "missing": ""}) as answer:
            self.send("I want my money back. How much did we pay?", ivy)
        account, decision = answer.call_args.args[3:]
        self.assertFalse(account)
        self.assertIn("Only an account admin", decision)
        self.assertNotIn("dispute", decision)

    def test_member_does_not(self):
        account, decision = self.account_given_to_model(MEMBER)
        self.assertFalse(account)
        self.assertIn("not an account admin", decision)


class RefundApproval(Base):
    """Tests the approval step by itself, whatever the routing does."""
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(agent, "route_after_triage", lambda state: "look_up_account")
        patch.start()
        self.addCleanup(patch.stop)
        self.app = agent.build_agent(OfflineModel())

    def pause(self):
        result = self.send("I want my money back")
        self.assertIn("__interrupt__", result, "the graph should pause for a person")
        self.assertFalse(tools.accounts[ADMIN]["refunded"], "no money may move before approval")
        return result["__interrupt__"][0].value

    def test_reviewer_sees_what_they_need(self):
        request = self.pause()
        self.assertLessEqual({"action", "email", "company", "amount"}, set(request))
        self.assertEqual((request["email"], request["amount"]), (ADMIN, 1788))

    def test_yes_refunds_once(self):
        self.pause()
        self.assertEqual(self.decide(True)["outcome"], "refunded")
        self.assertTrue(tools.accounts[ADMIN]["refunded"])
        self.assertEqual(tools.tickets, [])
        self.assertEqual([r["approved_by"] for r in tools.refund_log], ["Reviewer"])

    def test_dispute_opened_while_waiting_blocks_the_refund(self):
        self.pause()
        tools.accounts[ADMIN]["open_dispute"] = True
        self.assertEqual(self.decide(True)["outcome"], "handed_off")
        self.assertEqual(tools.refund_log, [])

    def test_no_opens_a_ticket(self):
        self.pause()
        self.assertEqual(self.decide(False)["outcome"], "handed_off")
        self.assertFalse(tools.accounts[ADMIN]["refunded"])
        self.assertEqual(len(tools.tickets), 1)

    def test_yes_without_a_name_is_not_approval(self):
        self.pause()
        self.assertEqual(self.decide(True, by="")["outcome"], "handed_off")
        self.assertFalse(tools.accounts[ADMIN]["refunded"])

    def test_text_that_says_no_is_not_approval(self):
        self.pause()
        self.assertEqual(self.decide("no")["outcome"], "handed_off")

    def test_ineligible_refund_never_asks(self):
        for email in (LATE, DISPUTED):
            self.assertNotIn("__interrupt__", self.send("I want my money back", email))


class LookupFailures(Base):
    def look_up(self, email=ADMIN):
        return agent.look_up_account({"email": email, "steps": [], "sign": ""})

    def test_two_failures_then_success(self):
        tools.reset(failures=2)
        self.assertEqual(self.look_up()["account"]["company"], "Peachtree Gym")

    def test_stops_after_three_tries(self):
        tools.reset(failures=10)
        self.assertTrue(self.look_up()["error"])
        self.assertEqual(tools.failures_left, 7, "should try exactly 3 times")

    def test_unknown_account_is_not_retried(self):
        with mock.patch.object(tools, "get_account", return_value=None) as lookup:
            self.assertTrue(self.look_up("nobody@example.com")["error"])
        self.assertEqual(lookup.call_count, 1)

    def test_customer_is_told_and_ticket_has_the_details(self):
        tools.reset(failures=10)
        result = self.send("This is ridiculous, I want my money back")
        self.assertIn("having trouble", result["reply"])
        self.assertIn("T-1001", result["reply"])
        ticket = tools.tickets[0]["summary"]
        for detail in ("database", "CUSTOMER MOOD: RED", "money back", ADMIN, "NEXT STEPS"):
            self.assertIn(detail, ticket)

    def test_missing_account_is_not_blamed_on_the_system(self):
        result = self.send("I want my money back", "nobody@example.com")
        self.assertEqual(result["outcome"], "handed_off")
        self.assertNotIn("having trouble", result["reply"])


class TwoRequests(Base):
    def test_other_question_is_answered_before_the_refund_is_decided(self):
        result = self.send("I want my money back. Also, why does your webhook send every event twice?")
        self.assertIn("__interrupt__", result)
        self.assertIn("review", result["update"])
        self.assertIn("event_id", result["update"])
        self.assertFalse(tools.accounts[ADMIN]["refunded"])


class Exceptions(Base):
    def test_late_annual_plan_goes_to_a_person_without_a_promise(self):
        result = self.send("Can I get a prorated refund?", LATE)
        self.assertEqual(result["outcome"], "handed_off")
        self.assertNotIn("$", result["reply"], "never quote an amount to the customer")
        self.assertIn("$1,322.63", tools.tickets[0]["summary"])
        self.assertEqual(tools.refund_log, [])

    def test_others_are_still_told_no(self):
        for email in ("maya@brightdental.example", "ivy@northsidetutoring.example", DISPUTED):
            self.assertNotIn("review_exception", self.send("Can I get a prorated refund?", email)["steps"])


class Sources(Base):
    """No real source, no answer."""
    def reply_with(self, **result):
        with mock.patch.object(OfflineModel, "answer", return_value={"missing": "", **result}):
            return self.send("Why does your webhook send the same event twice?")

    def test_answer_with_a_real_source_is_sent(self):
        result = self.reply_with(answer="Retries.", sources=["Webhooks"])
        self.assertEqual((result["outcome"], result["sources"]), ("answered", ["Webhooks"]))
        self.assertEqual(tools.tickets, [])

    def test_made_up_or_missing_source_opens_a_ticket(self):
        for sources in ([], ["Secret handbook"], ["ACCOUNT"]):
            result = self.reply_with(answer="Trust me.", sources=sources)
            self.assertEqual(result["outcome"], "handed_off")
            self.assertNotIn("Trust me", result["reply"])

    def test_half_an_answer_is_sent_with_a_ticket_for_the_rest(self):
        result = self.reply_with(answer="Retries.", sources=["Webhooks"], missing="pricing")
        self.assertIn("Retries.", result["reply"])
        self.assertIn("pricing", tools.tickets[0]["summary"])

    def test_refusing_by_a_rule_is_a_full_answer(self):
        with mock.patch.object(OfflineModel, "answer", return_value={
                "answer": "Only an admin can.", "sources": ["DECISION"], "missing": "the bill"}):
            self.assertEqual(self.send("What was the last bill for Bright Dental?")["outcome"], "answered")
        self.assertEqual(tools.tickets, [])

    def test_partial_answer_to_a_second_question_is_kept(self):
        with mock.patch.object(OfflineModel, "answer", return_value={
                "answer": "Retries.", "sources": ["Webhooks"], "missing": "pricing"}):
            result = self.send("I want my money back. Also, why does your webhook send events twice?")
        self.assertIn("Retries.", result["update"])
        self.assertIn("the rest", result["update"])

    def test_unreadable_answer_has_no_source(self):
        for text in ("", "hello", '{"answer": "x"}', '{"answer": 1, "sources": []}', "[]"):
            self.assertEqual(parse_answer(text)["sources"], [])


class PersonNow(Base):
    def test_goes_straight_to_a_person(self):
        for question, priority in (("Can I talk to a real person?", "normal"),
                                   ("We're calling our lawyer today.", "urgent"),
                                   ("Delete my account and all our data.", "high")):
            tools.reset()
            result = self.send(question)
            self.assertEqual(result["outcome"], "handed_off", question)
            self.assertNotIn("write_answer", result["steps"])
            self.assertEqual(tools.tickets[0]["priority"], priority)

    def test_wrong_answer_ticket_includes_what_we_said(self):
        self.send("Why does your webhook send the same event twice?")
        self.send("Your last answer was wrong.")
        self.assertIn("event_id", tools.tickets[0]["summary"])

    def test_only_an_admin_can_ask_for_deletion(self):
        result = self.send("Delete my account and all our data.", MEMBER)
        self.assertEqual((result["outcome"], tools.tickets), ("answered", []))

    def test_other_company_details_are_never_looked_up(self):
        result = self.send("What was the last bill for Bright Dental?")
        self.assertNotIn("look_up_account", result["steps"])
        self.assertIn("admin", result["reply"])

    def test_fixed_messages_are_translated(self):
        spanish = {**sorted_as("wants_person"), "language": "Spanish"}
        with mock.patch.object(OfflineModel, "triage", return_value=spanish):
            self.assertTrue(self.send("Quiero una persona")["reply"].startswith("[Spanish]"))


class ModelDown(Base):
    def test_customer_gets_a_person_not_a_crash(self):
        for job in ("triage", "answer"):
            tools.reset()
            with mock.patch.object(OfflineModel, job, side_effect=TimeoutError):
                result = self.send("Why does your webhook send the same event twice?")
            self.assertEqual(result["outcome"], "handed_off", job)
            self.assertEqual(len(tools.tickets), 1)

    def test_refund_update_is_translated_and_kept(self):
        spanish = {**sorted_as("refund", "billing"), "language": "Brazilian Portuguese"}
        with mock.patch.object(OfflineModel, "triage", return_value=spanish):
            result = self.send("Quero meu dinheiro de volta")
            self.assertTrue(result["update"].startswith("[Brazilian Portuguese]"))
            self.assertIn("review", self.decide(True)["history"][-1])


class Mood(Base):
    ANGRY = "This is ridiculous, I want my money back"

    def test_angry_customer_gets_the_answer_and_a_person(self):
        result = self.send(self.ANGRY, LATE)
        self.assertIn("within 30 days", result["reply"])
        self.assertEqual(result["outcome"], "handed_off")
        self.assertIn("THE AGENT SAID", tools.tickets[0]["summary"])

    def test_anger_never_gets_a_refund_the_rules_forbid(self):
        self.assertNotIn("approve_refund", self.send(self.ANGRY, LATE)["steps"])
        self.assertEqual(tools.refund_log, [])

    def test_calm_customer_gets_no_ticket(self):
        self.send("I want my money back", LATE)
        self.assertEqual(tools.tickets, [])

    def test_solved_chat_is_closed(self):
        self.send("Why does your webhook send the same event twice?")
        self.assertEqual(self.send("Great, that fixed it")["outcome"], "closed")
        self.assertEqual(tools.tickets, [])


class QuietSigns(Base):
    """Polite customers who still need a person."""

    def sorted_like(self, *args, **kwargs):
        patch = mock.patch.object(OfflineModel, "triage", return_value=sorted_as(*args, **kwargs))
        patch.start()
        self.addCleanup(patch.stop)

    def test_gets_the_answer_and_a_person(self):
        self.sorted_like("question", "other", "green", ["Plans"], sign="leaving")
        result = self.send("What does the Team plan cost?")
        self.assertEqual(result["outcome"], "handed_off")
        self.assertIn("149", result["reply"])
        self.assertNotIn("frustrating", result["reply"])  # they never said they were
        self.assertIn("account manager", tools.tickets[0]["summary"])

    def test_canceling_is_easy_and_customer_success_hears_about_it(self):
        self.sorted_like("question", "billing", "green", ["Cancelling a plan"], sign="canceling")
        result = self.send("Please cancel our plan.")
        self.assertIn("don't need to wait", result["reply"])
        self.assertEqual(result["reply"].count("?"), 0)  # an invitation to explain, not a hurdle
        self.assertIn("CSM", tools.tickets[0]["summary"])

    def test_canceling_customer_is_not_asked_why_twice(self):
        self.sorted_like("question", "billing", "green", ["Cancelling a plan"], sign="canceling")
        self.send("Please cancel our plan.")
        second = self.send("Mostly the price.")  # same conversation
        self.assertNotIn("what led to this", second["reply"])
        self.assertIn("Thanks for telling us", second["reply"])

    def test_approved_refund_still_reports_the_sign(self):
        self.sorted_like("refund", "billing", "green", sign="canceling")
        self.send("Cancel us and refund me.")
        self.assertEqual(self.decide(True)["outcome"], "refunded")
        self.assertEqual(len(tools.tickets), 1)
        self.assertIn("WARNING SIGN", tools.tickets[0]["summary"])

    def test_offline_demo_cancels_calmly(self):
        result = self.send("Please cancel our plan.")
        self.assertIn("don't need to wait", result["reply"])
        self.assertNotIn("frustrating", result["reply"])

    def test_angry_and_canceling_gets_one_follow_up(self):
        self.sorted_like("question", "billing", "red", ["Cancelling a plan"], sign="canceling")
        self.assertIn("frustrating", self.send("Cancel our plan. I'm done.")["reply"])
        self.assertEqual(len(tools.tickets), 1)
        self.assertIn("WARNING SIGN", tools.tickets[0]["summary"])

    def test_nothing_to_answer_goes_to_a_person(self):
        for intent in ("unclear", "resolved"):
            tools.reset()
            self.sorted_like(intent, sign="workarounds")
            self.assertEqual(self.send("Okay, another workaround then.")["outcome"], "handed_off")
            self.assertIn("workaround", tools.tickets[0]["summary"])

    def test_no_answer_opens_one_ticket_that_names_the_sign(self):
        self.sorted_like("question", "other", "green", sign="pressure")
        with mock.patch.object(OfflineModel, "answer", return_value={"answer": "", "sources": [], "missing": ""}):
            self.send("Why is this number wrong? My VP is asking.")
        self.assertEqual(len(tools.tickets), 1)
        self.assertIn("WARNING SIGN", tools.tickets[0]["summary"])
        self.assertEqual(tools.tickets[0]["priority"], "high")

    def test_a_sign_never_changes_what_is_allowed(self):
        self.sorted_like("refund", "billing", "green", sign="leaving")
        result = self.send("I want my money back", LATE)
        self.assertNotIn("approve_refund", result["steps"])
        self.assertEqual(tools.refund_log, [])

    def test_only_known_signs_count(self):
        self.assertEqual(parse_triage('{"intent": "question", "sign": "leaving"}')["sign"], "leaving")
        for odd in ('"none"', '"vip"', "7", "null"):
            self.assertEqual(parse_triage('{"intent": "question", "sign": %s}' % odd)["sign"], "")

if __name__ == "__main__":
    unittest.main()
