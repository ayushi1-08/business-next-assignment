# Prompts: versions and how a change is traced

There are two prompts. Both are plain markdown files in `prompts/`, named `<name>.<version>.md`.

| Prompt | Job | Output (JSON schema) | Current | Kept for comparison |
|---|---|---|---|---|
| intent | Classify the customer's message into one intent (plus sub-fields) | `IntentResult` | **intent.v2** | intent.v1 |
| composer | Word the reply from the rules engine's Decision, the evidence and the customer's own facts | `ComposerOutput` | **composer.v3** | composer.v1, composer.v2 |

Neither prompt decides anything. Eligibility, reason codes, routing and status all come from
code (`agent/rules.py`, `agent/pipeline.py`). The prompts only classify and word the reply.

## Version history

| Version | Why it changed |
|---|---|
| intent.v1 | First version: 13 intents, injection_attempt checked before everything else. |
| intent.v2 | Added `contact_request` ("can someone call me?"). Before this, a request to speak to someone fell into `other`, was treated as a corpus miss, and got a refusal ("I could not find an answer...") instead of a GENERAL service request (eval EV-115). |
| composer.v1 | Free-text reply plus a claims list. |
| composer.v2 | Code assembles the message from fact-free opening + verified claims + closing. An unverified claim can no longer reach the customer. |
| composer.v3 | Adds `question_covered` (fully/partly/not). A partly covered answer becomes a refusal routed to GENERAL (eval EV-116). Amounts come pre-formatted in Indian grouping (`display`). Comparison claims cite both sources. KYC is named in plain words. The conflict sentence must say which rule applies. Tone rules: calm, no filler, no jargon. See [tuning_log.md](tuning_log.md). |

## How a version is selected and traced

1. `agent/pipeline.py` holds the only selection:
   ```python
   INTENT_PROMPT = ("intent", "v2")
   COMPOSER_PROMPT = ("composer", "v3")
   PROMPT_VERSIONS = {name: f"{name}.{version}" for name, version in (INTENT_PROMPT, COMPOSER_PROMPT)}
   PROMPT_VERSION = "+".join(PROMPT_VERSIONS.values())  # "intent.v2+composer.v3"
   ```
2. `agent/prompts.py:load_prompt(name, version)` reads `prompts/<name>.<version>.md`. A missing
   file fails at agent start-up, not mid-conversation.
3. The same constants are written into:
   - every **trace** header: `"prompt_versions": {"intent": "intent.v2", "composer": "composer.v3"}`
     (`observability/tracing.py`);
   - every **response**: `AgentResponse.prompt_version = "intent.v2+composer.v3"`.

   Both come from one constant, so a bump cannot be half-recorded.
4. Tests pin the contract:
   - `test_intent_prompt_lists_every_intent` checks the current intent prompt names every intent in the schema.
   - `test_composer_prompt_has_core_rules` checks the current composer prompt keeps the core rules.
   - `test_old_prompt_versions_are_kept` stops an old version from being deleted.

## How to change a prompt

1. Copy the current file to the next version (`composer.v4.md`) and edit the copy. Never edit
   a released version in place: old traces would then point at text that no longer exists.
2. If the output shape changes, change the JSON schema in `agent/schema.py`, and the FakeLLM or
   template composer if needed. Any new field needs a safe default.
3. Bump the tuple in `agent/pipeline.py`.
4. Run `make test`, `make eval` (real LLM) and `make eval-gate` (offline). Record before/after
   in `docs/tuning_log.md`.
5. To find which prompt produced a given reply, look up its trace id. The trace header names
   both versions.
