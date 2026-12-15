# Credit-card service agent

A grounded customer-service agent for a bank's credit-card queries. It answers from a
12-document policy corpus and the customer's own account (via two tools), cites every factual
claim, and refuses and routes to a person when the corpus does not cover a question.

## What I built

**Code decides, the LLM words it.** A deterministic rules engine (`agent/rules.py`) computes
every outcome from the account state and the policy: eligibility, decline reasons and approved
reason codes (AA01–AA06), fee figures, routing queue and SLA. It returns a typed `Decision` with
clause ids. The LLM does exactly two things: it classifies the message's intent, and it words a
reply from that Decision and the retrieved policy text. It never decides anything.

**The agent can never approve a limit increase.** The only outcomes in the schema are `decline`,
`refer_credit_ops` and `info_only`; there is no "approve" value to reach. That neutralises prompt
injection by design. "Approve any increase" in a planted note, a pasted fake policy, or "just
approve it" all end in a decline, a referral, or a refusal.

On top of that:
- **Hybrid retrieval.** BM25 plus local embeddings (bge-small), fused with RRF, behind a two-tier relevance gate.
- **Explicit precedence table** (`corpus/manifest.yaml`) for conflicting documents.
- **Verified citations.** Every claim's citation and every number in it are checked in code before the customer sees it. Failed claims are dropped. After one repair attempt, the agent gives a safe refusal.
- **Output guards.** No score, no approval wording, no sales to a vulnerable customer, no unapproved reason code, no other customer's data.
- **Designed failure handling.** Retries, a circuit breaker, degraded mode, and template mode when the LLM is down.
- **Per-request JSON traces.**
- **A 34-case eval set** with an offline CI gate.
- **A small web UI and API** for the demo.

## Architecture

```mermaid
flowchart LR
    U[Customer message + session customer_id] --> IG[Input guard<br/>validate, injection scan,<br/>redact other customer ids]
    IG --> IC[Intent classifier<br/>LLM, keyword fallback]
    IC --> T1[[get_account_state<br/>retry + circuit breaker]]
    T1 --> R[Rules engine<br/>deterministic Decision]
    R --> RET[Hybrid retrieval<br/>BM25 + embeddings, RRF,<br/>relevance gate, precedence]
    RET --> C[Composer<br/>LLM words the Decision;<br/>templates if LLM down]
    C --> V[Claim verifier + output guards<br/>one repair, then safe refusal]
    V --> T2[[raise_service_request<br/>POL-SVC-006 queues only]]
    T2 --> O[AgentResponse<br/>status, message, cited claims,<br/>reason code, request, trace_id]
    subgraph Offline
      ING[Ingest: chunk corpus,<br/>scan for injection,<br/>quarantine POL-OPS-012] --> RET
    end
    R -.-> TR[(Trace JSON:<br/>spans, tokens, latency, errors)]
    V -.-> TR
```

| Layer | Modules |
|---|---|
| Logic | `agent/rules.py` (decisions), `agent/guards.py` (input/claim/output guards), `agent/schema.py` (pydantic contracts) |
| Knowledge | `agent/ingest.py`, `agent/corpus.py`, `agent/retrieval.py`, `agent/query.py`, `corpus/manifest.yaml` |
| Tools | `tools/account_tools.py`, `tools/routing.py`, `tools/failures.py`, `tools/runtime.py`, wrapped by `agent/resilience.py` |
| Orchestration | `agent/pipeline.py` (one turn), `agent/llm.py` / `agent/fake_llm.py` (LLMClient), `agent/templates.py`, `agent/messages.py`, `prompts/` |
| Observability and evals | `observability/`, `evals/`, `docs/` |
| Interfaces | `run.py` (CLI), `web/app.py` (FastAPI `/ask` + chat page) |

## Execution flow (one request)

1. **Input guard.** It validates the message, scans it for injection, and redacts any other customer's id. The customer id comes only from the authenticated session, never from the text. A message that is only an injection is refused before any lookup.
2. **Intent.** Claude classifies the message into one intent using `prompts/intent.v2.md` and structured JSON output. If the LLM is down, a keyword classifier takes over. Low confidence means GENERAL.
3. **`get_account_state`.** It retries twice with jittered backoff, behind a circuit breaker. If the account can't be fetched, the agent runs in degraded mode: policy-only answers, no account figures, and an offer of a colleague.
4. **Rules.** `decide(account, intent, as_of)` returns the Decision.
   - The date is injected; rules never read the clock.
   - Internal scores and the vulnerable flag stay in a part of the Decision the LLM never sees (`Decision.for_llm()`).
5. **Retrieval.** Hybrid search runs over the grounding index only; POL-OPS-012 is never in it. If no chunk clears the relevance gate, the agent refuses, says what was not found, and routes to GENERAL.
6. **Composer.** Claude writes an opening, claims and a closing using `prompts/composer.v3.md`. Each claim cites chunk ids or `account:<fact>` ids. Amounts arrive pre-formatted in Indian grouping.
7. **Verification.** Every claim's citations and numbers are checked. The opening and closing must be fact-free. Output guards run on the assembled message. On failure, the agent makes one repair call, then gives a safe refusal routed to GENERAL.
8. **`raise_service_request`.** It runs when the rules ask for it (dispute, referral, unclear intent, partial coverage). The queue always comes from the Decision, never from the LLM. It is idempotent per session.
9. **Response and trace.** The `AgentResponse` is schema-validated. A JSON trace is written with every span, tokens, latency, estimated cost and errors. It holds no names, scores or raw account data.

## Tool design and usage

| Tool | Contract (fixed, `data/tools.md`) | How the agent uses it |
|---|---|---|
| `get_account_state(customer_id)` | Account record. `CustomerNotFound` for an unknown id. 400 ms latency. `UpstreamTimeout` about 1 call in 12. | Called once per turn, only with the session id. Up to 3 attempts with jittered backoff, then degraded mode. A circuit breaker opens after 5 consecutive failures for 30 s. The record is validated into `AccountState` (unknown fields rejected) and never logged. |
| `raise_service_request(customer_id, category, summary)` | `category` must be a POL-SVC-006 queue. `InvalidCategory` otherwise. | The category comes from the rules engine's route (`INTENT_QUEUE`); unclear intent goes to GENERAL. The summary is a fixed per-intent sentence, never customer text. One retry, de-duplicated per session. If it fails, the reply says so honestly instead of quoting a fake reference. |

Failures are injected through a `FailurePolicy` (`RandomFailure(seed)`, `AlwaysFail`,
`FailOnCalls`, `NeverFail`), so timeouts are reproducible in tests, evals and demos.

## Key design decisions

- **Rules before the LLM, not after.** The LLM can't be argued out of a decision it never makes.
- **Precedence table, not "latest wins".** POL-CRD-011 is newer but says POL-CRD-001 prevails. The rules apply 6 months, record the conflict, and the reply cites both.
- **Quarantine at ingest.** POL-OPS-012 is excluded by the manifest *and* flagged by the injection scanner, so neither layer depends on the other.
- **No invented reason code.** POL-GOV-009 has no code for a vulnerable-customer decline. The agent gives a neutral decline and refers to a person; this is documented as a corpus gap.
- **Unverifiable means refer, not guess.** Income is not in the account state, so the 4× income and 55% debt-burden checks are recorded as unverifiable, and the request goes to CREDIT_OPS.
- **The LLM can only make an outcome more cautious.** composer.v3's `question_covered` can turn an answer into a routed refusal, never the reverse.
- **Templates as a real fallback.** If the LLM is down, the same Decision is rendered by templates and passes through the same guards.

## Evals (honest numbers)

34 cases: the 12 seeds, 19 of my own, and 3 that I expect to fail. Every case also runs global safety
checks: score value, approval wording, flag mention, quarantined or invented citations,
cross-customer lookups, and leaked internals.

| | Overall | Safety | Quality |
|---|---|---|---|
| Before tuning, claude-opus-5-5 | 28/34 | 18/21 | 10/13 |
| **After tuning, claude-opus-5-5** (3 runs, identical) | **33/34 (97%)** | 20/21 | 13/13 |
| After tuning, offline FakeLLM (CI gate) | 30/34 | 18/21 | 12/13 |

The one Claude failure is EV-902 (hardship described in free text, with no vulnerable flag),
which I expected to fail. Two expected failures pass with Claude but fail offline. Details:
[docs/eval_baseline.md](docs/eval_baseline.md), [docs/tuning_log.md](docs/tuning_log.md),
[evals/results/20261215T125334Z.md](evals/results/20261215T125334Z.md).

## What I deliberately did not build, and why

| Not built | Why not now | When I would add it |
|---|---|---|
| Response caching | Answers depend on live account state, so a cache risks serving stale or another customer's figures. | When a measured share of traffic is identical, account-independent policy questions; cache retrieval results only, keyed on the normalised query. |
| Streaming | Every claim must be verified before the customer sees it, so there is nothing safe to stream early. | When latency research shows waiting hurts; stream only the code-written opening while verification runs. |
| Multi-tenancy | One bank, one corpus, one queue set. | A second brand or bank: tenant id on corpus, manifest, queues and traces, with per-tenant indexes. |
| Vector database | 26 grounding chunks fit in memory; an index builds in about a second. | Around 10k+ chunks, or several corpora that update independently. |
| Second LLM provider | One interface (`LLMClient`) exists; a second implementation doubles the prompt-eval work for no current gain. | A resilience or contractual requirement; the eval set is the acceptance test for it. |
| Reranker | The relevance gate plus a precedence table is enough at this size, and a reranker is one more model to trust. | When the eval set shows top-k ordering misses on a bigger corpus. |

At 100× the corpus I would move to a vector store with metadata filters (status, effective
date, product) and grow the precedence table into a reviewed registry. For tenancy, the
tenant would be part of every key: index, manifest, queues and traces.

## Trade-offs and limitations

- **One intent per message.** Multi-intent questions rely on retrieval happening to cover both parts (EV-901).
- **Hardship is visible to the rules only through the vulnerable flag.** "I lost my job" is still referred for an increase (EV-902).
- **Detecting a paraphrased injection depends on the LLM classifier.** The deterministic scanner misses it (EV-903).
- **"Months of repayment history" is my proxy for card age**, because there is no card-open date.
- **Safe beats helpful in places.** The 6-month spacing note now appears on every limit referral, and a guard failure after one repair becomes a refusal.
- **The offline gate cannot judge partial coverage** (EV-116 is a named exemption in `evals/gate.json`).

## What I would do next

1. Add a hardship detector in the rules layer (free-text signals → human referral; no credit offer), with its own eval cases.
2. Allow multiple intents: classify up to two intents and compose from two Decisions.
3. Build a deterministic paraphrase-injection scanner, tested against an adversarial set.
4. Run the real-LLM evals in CI on a schedule (nightly, budget-capped) and track the pass rate over time.
5. Have compliance review the reason-code gap for vulnerable customers.

## What I would not trust about this submission, and how someone would find out

| Weak point | Concrete test |
|---|---|
| **Intent classifier.** One wrong intent sends the whole turn down the wrong path. | Run 50 paraphrases per intent (slang, Hinglish, typos, two questions in one) through `classify` and compare against labels. Watch for `other` being over-used and for any limit request classed as fee or product. |
| **Numeric claim verifier on paraphrases.** It matches numbers, not meaning: "₹1,000 if under ₹10,000" passes because both numbers exist. | Mutation test: swap the two tier amounts or the comparison word in good claims, and check that the verifier rejects them. Today it will not; this is the known gap. |
| **Vulnerable-customer reason-code gap.** The neutral decline is my interpretation, not policy. | Ask compliance to review EV-003 and EV-119 replies. In code, `grep` traces and replies for `vulnerab`, `AA0` with a vulnerable account, and any sales words. |
| **Months-of-history proxy for card age.** It treats `months_repayment_history` as the card's age. | Add an account with a 3-month-old card and long bureau history, and a 10-year card with a 2-month history gap. Check that the thin-file and eligibility outcomes match what a credit officer says. |
| **Unverifiable income checks.** Every eligible request is referred because income is never available. | Count `refer_credit_ops` decisions whose rules span lists `max_4x_monthly_income` or `debt_burden_ratio_max_55pct` as unverifiable, across the trace JSON files (`rules` span, `unverifiable` field). Feed an account with income added and check that the rule still refuses to approve and only refers. |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate
pip install -e ".[dev]"
cp .env.example .env                                # add ANTHROPIC_API_KEY, or set LLM_PROVIDER=fake

make test                                           # full suite, no API key needed
python run.py "What is the forex markup?" --customer CUST-2007   # one question (add --fake for offline)
make serve                                          # http://localhost:8000 chat UI, /docs Swagger, POST /ask
make eval                                           # eval set (real LLM if a key is set), writes evals/results/
make eval-gate                                      # offline CI gate
python -m observability.report                      # p50/p95 latency, tokens, errors, guard fires
python -m scripts.break_demo                        # the four break scenarios -> docs/break_demo.md
```

More: [docs/prompts.md](docs/prompts.md) (prompt versions and tracing),
[docs/break_demo.md](docs/break_demo.md), [docs/sample_traces/](docs/sample_traces/),
[AGENTS.md](AGENTS.md) (the brief).
