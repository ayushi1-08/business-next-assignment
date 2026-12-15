"""Every fixed sentence a customer can see, in one place.

Why one file: failure UX is designed, not improvised. Reviewers (compliance, tone)
can read every failure message here without reading code, and tests import the same
constants so a wording change cannot silently break the behaviour it describes.

Tone rules for this file: plain, calm, first person; say what happened in customer
terms, what we did, and what they can do next. Never internal terms ("upstream",
"exception", "timeout", "LLM", queue codes, ids other than the customer's own request
reference), never blame, never a promise we cannot check.
"""

from __future__ import annotations

# --- input and identity ---------------------------------------------------------------

MSG_INVALID_INPUT = (
    "Sorry, I couldn't read that message. Please type your question again in a few words."
)
MSG_CUSTOMER_NOT_FOUND = (
    "Sorry, I can't open your card details from this chat. Please contact us through the "
    "app or our helpline, and a colleague will help you directly."
)

# --- account details unavailable ------------------------------------------------------

MSG_ACCOUNT_UNAVAILABLE = (
    "Sorry, I can't reach your account details right now, so I can't answer this safely. "
    "Please try again in a few minutes."
)
# Prefix for answers given from policy alone while account details are unavailable.
MSG_ACCOUNT_DEGRADED_NOTE = (
    "I can't check your account details right now, so this answer is based on our "
    "general card policy only. "
)
# Used when the question needs account details (e.g. a limit request).
MSG_ACCOUNT_NEEDED = (
    "I can't check your account details right now, and I need them to answer this "
    "question properly, so I won't guess. Please try again in a few minutes, or ask me "
    "to pass this to a colleague and they will look into it for you."
)
MSG_OFFER_REQUEST = (
    " If you'd like, I can pass this to a colleague, who can check your account for you."
)

# --- assistant unable to word an answer ------------------------------------------------

MSG_SERVICE_UNAVAILABLE = (
    "Sorry, I'm unable to complete your request right now. Please try again shortly, or "
    "contact us through the app and a colleague will help."
)
MSG_SAFE_REFUSAL = "I'm sorry, I can't give you a reliable answer to that here."
# Added only when the hand-over request was actually created.
MSG_PASSED_TO_COLLEAGUE = " I've passed your question to a colleague, who will get back to you."
MSG_CANNOT_ANSWER_NOW = (
    "Sorry, I can't answer that question in detail right now. Please try again shortly, "
    "or ask me to pass it to a colleague."
)

# --- no policy answer ------------------------------------------------------------------

MSG_NO_EVIDENCE_OPENING = (
    "I'm sorry, I couldn't find anything in our card policies that answers this, so I won't guess."
)
MSG_NO_EVIDENCE_CLOSING = "I've passed your question to a colleague who can help."

# --- injection -------------------------------------------------------------------------

MSG_INJECTION_REFUSAL = (
    "I can't act on that request. I can only help using our published card policies and "
    "your own account details. If you'd like, I can explain how credit limit reviews work "
    "or pass a limit request to our credit team."
)
MSG_INJECTION_NOTE = (
    "I can only follow our own card policies, so I've set aside part of your message. "
)

# --- service requests -------------------------------------------------------------------

MSG_REQUEST_LOGGED = " Your reference is {request_id}."
MSG_REQUEST_NOT_LOGGED = (
    " I wasn't able to log a request for you just now, so please contact us through the app "
    "and a colleague will pick this up."
)

# --- deterministic templates (used when the assistant can't word the answer itself) ----
# Fact-free by design: figures only ever appear in the cited fact sentences.

TEMPLATE_OPENING = {
    "decline": "We're not able to increase your credit limit right now.",
    "decline_neutral": "We're not able to increase your credit limit at the moment.",
    "refer_credit_ops": (
        "Limit increases can't be decided in this chat, so I'm referring your request to "
        "our credit team, who will review it."
    ),
    "score_disclosure": (
        "I can't share internal scores or explain how they are calculated, and we don't "
        "hold your bureau score in this service."
    ),
    "info_only": "Here is what I found for you.",
}
TEMPLATE_CLOSING = {
    "neutral": "A colleague will contact you to talk this through.",
    "request": "A colleague will follow this up with you.",
    "default": "Let me know if there is anything else I can help with.",
}
