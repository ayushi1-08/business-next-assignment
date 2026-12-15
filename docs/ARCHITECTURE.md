# Architecture and design notes

Detail behind the one-page [README](../README.md).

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
[docs/eval_baseline.md](eval_baseline.md), [docs/tuning_log.md](tuning_log.md),
[evals/results/20261215T125334Z.md](../evals/results/20261215T125334Z.md).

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

## Scale: cost, concurrency, 100× corpus and tenancy

**Cost per conversation.** Measured on the final eval run (34 single-turn requests,
claude-opus-5-5 at $4 / $20 per million tokens):
- about 4,400 input and 620 output tokens per request;
- about **$0.03 per request**, $1.02 for the whole set;
- a median latency of about 7.8 s, mostly the two LLM calls (classify and compose), plus a third when a repair is needed.

A typical 3–4 turn conversation is roughly $0.10–0.12. Every trace carries its own token count
and estimated cost, and `python -m observability.report` aggregates them.

The levers, in order:
1. prompt caching of the static system prompts (a near-free win, not yet enabled);
2. a smaller model for intent classification, checked against the eval set;
3. skipping the composer for pure template answers.

**Concurrency.** Not designed for yet, and this is a real gap:
- The web layer (`web/app.py`) runs `/ask` in FastAPI's thread pool.
- The circuit breaker and the per-customer agent cache are shared, unlocked, in-process state.
- Service-request de-duplication is per process.

At bank volume, I would:
- run stateless workers;
- move the breaker and de-duplication state to a shared store (Redis), with atomic operations;
- make the LLM client async with a concurrency limit per provider rate limit;
- put a queue in front of `raise_service_request` with idempotency keys.

**100× corpus, split across tenancies.** What changes:
- **Retrieval.** In-memory BM25 plus an embedding matrix becomes a vector store with metadata filters (tenant, document status, effective date, product). Ingest becomes an incremental pipeline, and the injection scanner runs on every new version.
- **Precedence.** The hand-written `corpus/manifest.yaml` becomes a reviewed registry with owners. Conflicts between documents are detected at ingest, not only at question time.
- **Tenancy.** The tenant id becomes part of every key: index or namespace, manifest, queue names, prompts, traces and eval sets. A tenancy test then proves that a query for tenant A can never retrieve tenant B's chunks.
- **Evals.** One eval set per tenant, with the CI gate run per tenant.
