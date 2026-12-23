# Pingwell support agent

An AI support agent that answers routine questions, refuses to guess, and brings in a person when it should. Built with Python and LangGraph.

Pingwell is a made-up business texting company. All accounts, payments and tickets are fake.

## What it does

- **No source, no answer.** Every answer the AI writes to a question must name the help article, account record or rule it came from. Code checks that the agent was really given that source. If not, it opens a ticket.
- **People approve refunds.** The agent checks the rules, then stops and shows a reviewer the amount, card, dispute status and history. No money moves until a named person says yes.
- **Knows when to step aside.** Outages, break-ins, legal threats and disputed answers go to a person with a short brief, so the customer doesn't start over.
- **Notices quiet warning signs.** A polite customer can still be about to leave. If someone hints at leaving, keeps coming back about the same thing or is under pressure from a boss, they get an answer when there is one, and a person follows up.
- **Makes canceling easy.** Customers get the steps right away. Customer success hears about it at the same time, without holding them up.
- **Private by design.** Only admins can see billing. For anyone else, code removes the company's record before the AI writes its answer, so the AI has no numbers to leak.
- **Handles failure.** If the account lookup fails three times, or the AI service is down, the customer is told and a ticket opens.

```mermaid
flowchart TD
    A[Customer message] --> B[Sort the request]
    B -->|outage, break-in, legal threat, disputed answer, asked for a person, very upset and unclear| H[Hand off to a person]
    B -->|too vague| Q[Ask for details]
    B -->|problem solved| X[Close the chat]
    B -->|refund, billing, delete account| L[Look up account]
    B -->|other questions| S[Search help center]
    L -->|lookup failed, or admin wants account deleted| H
    L -->|billing question, or deletion not allowed| S
    L -->|refund| C[Check refund rules]
    C -->|allowed| P[Person approves or declines]
    C -->|late annual plan, asked for an exception| E[Person reviews it]
    C -->|not allowed| S
    S --> W[Write answer]
    W --> V{Real source?}
    V -->|yes| R[Send answer]
    V -->|no| K[Open a ticket]
    B -->|quiet warning sign, nothing to answer| H
    R -->|customer very upset, canceling or quiet warning sign| F[A person follows up too]
```

## Results

### Building it

Scored on written test conversations with a real model (`openai/gpt-6-luna`), one run per score.

| Stage | Test set | Passed |
|---|---|---|
| First version | 29 starting cases | 25 |
| After three fixes | Same 29 | 29 |
| Same version | 12 cases on new topics | 12 |
| Same version | 7 cases needing judgment | 2 |
| After adding the source rule | 10 new cases | 8 |
| After cutting needless tickets | 8 new cases | 8 |
| Same version | All 62 earlier cases | 61 |
| **First published version** | **All 70 cases** | **67** |

The rows marked "new" are the fairest check, because the agent hadn't been adjusted for those messages. These are small sets. When a rule changed, such as "open a ticket instead of offering to find out", I updated the expected result for the cases it affected.

That version added privacy and crash fixes found in a final review. Two cases that had passed the run before failed in this one. In both, the agent gave a correct answer, then opened a ticket it didn't need.

### Choosing a model

I ran the same 70 tests on four low-cost models, three times each. I set the order of priorities first: fewest missed handoffs, then fewest needless tickets, then cost.

| Model | Passed, of 210 | Missed handoffs | Needless tickets | AI cost per 1,000 chats |
|---|---|---|---|---|
| `mistral-5-flash` | 206 | 3 | 1 | $0.22 |
| `gpt-6-luna` | 203 | 2 | 5 | $0.19 |
| `deepseek-v4.1-flash-1214` | 202 | 3 | 2 | $0.13 |
| `claude-haiku-5.5` | 198 | 2 | 10 | $0.34 |

These tests couldn't separate the models. Every missed handoff came from the same question, and all four caught every outage, break-in, legal threat and request for a person in these 70 tests.

So I wrote 19 harder ones: 11 polite messages that need a person, such as "Please confirm the exact date our current contract term ends", and 8 that sound similar but don't. Before running them, I decided one missed handoff counts as much as 15 needless tickets.

| Model | Reached a person, before the new rule | Reached a person, after | Similar messages left alone, after |
|---|---|---|---|
| **`gpt-6-luna`** | 6 of 11 | **33 of 33** | 24 of 24 |
| `mistral-5-flash` | 4 of 11 | **33 of 33** | 24 of 24 |
| `deepseek-v4.1-flash-1214` | 5 of 11 | 29 of 33 | 24 of 24 |
| `claude-haiku-5.5` | 4 of 11 | 29 of 33 | 24 of 24 |

"Before" is one run and "after" is three. "Reached a person" means a ticket opened, not that the agent named the warning sign. For `gpt-6-luna`, 18 of the 33 were ordinary "I don't have a confirmed answer" tickets. The gap between models came from two of the 11 messages. On the other nine, every model scored 27 of 27.

The new rule didn't hurt the original 70 tests: the four models passed 67 or 68.

**I kept `gpt-6-luna`.** Across the 19 new tests and a rerun of the original 70, it tied with `mistral-5-flash` on missed handoffs and needless tickets, and cost a little less ($0.25 against $0.30 per 1,000 chats). It's a narrow win, and the instructions were written and adjusted using that model, which gives it an advantage. Costs are higher than in the first table because the instructions got longer and the mix of messages changed.

## What I learned

- **Read the failures, not just the score.** The first version paged the on-call engineer for ordinary questions. Adding the question I'd teach a new rep, "did anything change right before it broke?", fixed that without missing the real emergencies in the test set.
- **A perfect score can mean the test is too easy.** After 29 of 29, the agent passed only 2 of 7 harder messages. It even offered to help find another company's bill.
- **Safer can also mean more annoying.** Requiring sources stopped the guessing, but at first it opened tickets for questions the agent had already answered. Fixing that took another round.
- **Get a second reviewer.** When 69 of 70 cases were passing, a separate review still found that a non-admin asking for a refund could expose their company's payment details to the AI. I fixed it and added a test.
- **The price of the AI is the small part.** The cheapest and most expensive models were about $2 apart per 10,000 chats. One needless ticket costs about $7 of a rep's time, assuming 17.5 minutes at $24.50 an hour.
- **Read the passes too.** One model passed a test while suggesting a customer reword their texts to avoid a phone carrier's block. The score didn't show it.

## Try it

Needs Python 3.11 or newer.

```
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m unittest               # 58 free tests, no key needed
python chat.py --offline         # try it free, with keyword rules in place of the AI
```

Offline mode only notices one warning sign: canceling.

To use a real model, set `OPENROUTER_API_KEY` in your terminal, then:

```
python chat.py --email omar@peachtreegym.example
python run_evals.py              # all 89 cases, about 20 minutes
python compare_models.py --limit 3   # a quick trial on four models
```

## Known limits

- With the current rules and `gpt-6-luna`, 2 of the original 70 cases fail. Once, it answered correctly but also opened a needless ticket. Once, asked about an integration that isn't in the help center, it said so instead of opening a ticket. All four models failed that second one.
- I wrote both the warning-sign rule and its tests, so a perfect score there shows those messages reached a person, not that the rule will work for every customer.
- A calmly worded outage can be missed. When a customer wrote "No rush on this, but none of our appointment reminders went out this morning", `gpt-6-luna` opened an ordinary ticket all three times instead of paging the on-call engineer.
- It sees one chat at a time. It can't notice three customers reporting the same outage, or a customer's older tickets unless they mention them.
- When I added the cancellation rule, I changed the expected result for three older tests, before running them.
- After the last run, I made three small changes that haven't been scored with a real model: warning-sign tickets with no answer are now high priority, a refund no longer hides a warning sign from the team, and a customer who has already explained why they're canceling isn't asked again.
- A pass doesn't mean the reply was perfect. In some runs of `refund-ok`, the refund went through correctly, but the agent also opened a ticket for a second question the customer never asked. The test doesn't check for that yet.
- A real source doesn't prove the AI read it correctly.
- AI answers vary from run to run. Small gaps between models could be luck.
- It answers a refund request plus one other question. In other combinations, a second question can be missed, especially when the first one is refused.
- The refund reviewer types a name. There is no real login behind it.
- I haven't tested it against someone determined to trick the AI.
- Paused refunds are kept in memory, so they are lost if the program closes.
- It has never been used with real customers.

## Files

| File | What's in it |
|---|---|
| `agent.py` | The steps, the rules and how they connect |
| `llm.py` | Prompts and model calls |
| `tools.py` | Accounts, refunds, tickets and help search |
| `chat.py` | Chat in the terminal |
| `run_evals.py`, `cases/` | Scoring and the 89 test conversations |
| `compare_models.py` | Runs the tests on several models and compares them |
| `results/published.csv` | Every reply from the first published run |
| `results/model-comparison.csv` | Every reply from the model comparison, four sets of runs in one file |
| `test_agent.py` | Free offline tests |

## About this project

By Wasif Mostofa. The support rules come from my work leading technical support teams: what goes to a person, what a refund reviewer needs to see, when to refuse and what a ticket should say. The quiet warning signs started from a general list of cues that support teams miss. Some test conversations are based on topics in a texting company's public help center.
