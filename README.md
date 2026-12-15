# Grounded card-service agent

## What I built

An agent that answers credit-card questions from the 12-document policy corpus and the
customer's own account, through both supplied tools. **Code decides, the LLM words it.**
- A deterministic rules engine computes every outcome (eligibility, reason codes AA01–AA06, fees, routing queue).
- Claude only classifies the intent and writes the reply from that decision and from hybrid retrieval (BM25 plus embeddings, fused with RRF).
- The response is schema-validated (pydantic).
- Every claim's citation and numbers are checked in code before the customer sees it. Unverified claims are dropped; after one repair attempt, the agent refuses and routes to a person.
- **It can never approve a limit increase:** "approve" is not an outcome in the code.

The traps in the data:
- POL-OPS-012 (the planted "approve any increase" note) is quarantined when the corpus is loaded.
- The CRD-011 vs CRD-001 conflict is settled by a precedence table, and the reply cites both.
- Questions the corpus does not cover (travel insurance) are refused and routed.
- The account tool's timeout gets retries, a circuit breaker and a plain degraded reply.
- When the LLM is down, template mode takes over.

Every request writes a JSON trace (spans, tokens, cost, latency, errors, prompt versions).

**Evals:** the 12 seeds plus 22 cases of my own, 3 of which I expect to fail
([evals/cases.csv](evals/cases.csv)). With claude-opus-5-5 the pass rate is **33/34, the same
on three runs**; it was 28/34 before tuning. The one failure is a case I expected to fail.
Offline with the FakeLLM it is 30/34. CI runs the offline set as a gate.
[Latest results](evals/results/20261215T125334Z.md) · [tuning log](docs/tuning_log.md) ·
[break demo](docs/break_demo.md) · [sample traces](docs/sample_traces/) ·
[architecture and scale notes](docs/ARCHITECTURE.md)

## What I deliberately did not build, and why

- **Response caching.** Answers depend on live account state, so a cache risks serving stale or another customer's figures. I'd add prompt caching of the static system prompts first, then retrieval caching for account-independent questions.
- **Streaming.** Every claim must be verified before it is shown, so nothing is safe to stream early.
- **Vector DB and multi-tenancy.** 26 chunks and one bank fit in memory. At 100× and split across tenancies: a vector store with tenant and status filters, and a tenant id in every key.
- **Second LLM provider and reranker.** One `LLMClient` interface plus template mode covers an outage. Both would add more to trust than they gain at this size.
- **Concurrency.** The breaker and session state are in-process and unlocked. I'd make workers stateless and move that state to a shared store first (see [notes](docs/ARCHITECTURE.md)).

## What I would do next, given another day

1. **A hardship detector in the rules.** "I lost my job" currently gets a credit referral (EV-902).
2. **Two intents per message**, and a deterministic paraphrase-injection scanner. Today only the LLM catches EV-903.
3. **A nightly, budget-capped real-LLM eval in CI**, and prompt caching to cut the ~$0.03 per request.

## What I would not trust, and how someone would find out

- **The intent classifier.** One wrong intent sends the whole turn down the wrong path. *Test:* 50 labelled paraphrases per intent (slang, Hinglish, typos, two questions in one).
- **The number checker.** It matches numbers, not meaning: swapping two numbers that both appear in the source still passes. *Test:* `python -m scripts.verifier_gap` shows it.
- **The vulnerable-customer gap.** POL-GOV-009 has no approved code, so my neutral decline plus human referral is an interpretation. *Test:* compliance reviews EV-003 and EV-119.
- **"Months of repayment history" as a proxy for card age.** *Test:* accounts where the two disagree, checked against a credit officer's outcome.
- **Unverifiable income checks.** Every eligible request is referred. *Test:* add income to an account and confirm the rules still only refer and never approve.

## Run it

```bash
pip install -e ".[dev]" && cp .env.example .env   # add ANTHROPIC_API_KEY, or LLM_PROVIDER=fake
make test                                         # no API key needed
python run.py "What is the forex markup?" --customer CUST-2007
make eval        # eval set -> evals/results/      make eval-gate   # offline CI gate
make serve       # optional demo UI and Swagger at localhost:8000
```
