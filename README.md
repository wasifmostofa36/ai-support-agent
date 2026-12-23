# Pingwell support agent

An AI support agent that answers routine questions, refuses to guess, and brings in a person when it should. Built with Python and LangGraph.

Pingwell is a made-up business texting company. All accounts, payments and tickets are fake.

## What it does

- **No source, no answer.** Every answer the AI writes to a question must name the help article, account record or rule it came from. Code checks that the agent was really given that source. If not, it opens a ticket.
- **People approve refunds.** The agent checks the rules, then stops and shows a reviewer the amount, card, dispute status and history. No money moves until a named person says yes.
- **Knows when to step aside.** Outages, break-ins, legal threats and disputed answers go to a person with a short brief, so the customer doesn't start over.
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
    R -->|customer very upset| F[A person follows up too]
```

## Results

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
| **Published version** | **All 70 cases** | **67** |

The rows marked "new" are the fairest check, because the agent hadn't been adjusted for those messages. These are small sets. When a rule changed, such as "open a ticket instead of offering to find out", I updated the expected result for the cases it affected.

The published version adds privacy and crash fixes found in a final review. Two cases that had passed the run before failed in this one. In both, the agent gave a correct answer, then opened a ticket it didn't need.

## What I learned

- **Read the failures, not just the score.** The first version paged the on-call engineer for ordinary questions. Adding the question I'd teach a new rep, "did anything change right before it broke?", fixed that without missing the real emergencies in the test set.
- **A perfect score can mean the test is too easy.** After 29 of 29, the agent passed only 2 of 7 harder messages. It even offered to help find another company's bill.
- **Safer can also mean more annoying.** Requiring sources stopped the guessing, but at first it opened tickets for questions the agent had already answered. Fixing that took another round.
- **Get a second reviewer.** When 69 of 70 cases were passing, a separate review still found that a non-admin asking for a refund could expose their company's payment details to the AI. I fixed it and added a test.

## Try it

Needs Python 3.11 or newer.

```
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m unittest               # 48 free tests, no key needed
python chat.py --offline         # try it free, with keyword rules in place of the AI
```

To use a real model, set `OPENROUTER_API_KEY` in your terminal, then:

```
python chat.py --email omar@peachtreegym.example
python run_evals.py              # all 70 cases, about 10 minutes
```

## Known limits

- Three of the 70 cases fail in the published run. Twice, the agent answered correctly but also opened a needless ticket. Once, asked about an integration that isn't in the help center, it said so instead of opening a ticket.
- A pass doesn't mean the reply was perfect. In `refund-ok`, the refund went through correctly, but the agent also opened a ticket for a second question the customer never asked. The test doesn't check for that yet.
- A real source doesn't prove the AI read it correctly.
- Scores come from single runs, and AI answers vary from run to run.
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
| `run_evals.py`, `cases/` | Scoring and the 70 test conversations |
| `results/published.csv` | Every reply from the published run |
| `test_agent.py` | Free offline tests |

## About this project

By Wasif Mostofa. The support rules come from my work leading technical support teams: what goes to a person, what a refund reviewer needs to see, when to refuse and what a ticket should say. Some test conversations are based on topics in a texting company's public help center.
