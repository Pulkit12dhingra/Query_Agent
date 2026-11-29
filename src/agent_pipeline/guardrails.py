"""Input guardrails for the SQL-focused assistant.

These checks provide defence in depth, not a general-purpose harmful-content
classifier. Database permissions and SQL validation enforce execution safety.
"""

import re

MAX_REQUEST_LENGTH = 8_000


class UserRequestRejectedError(ValueError):
    """Raised when a request violates input or assistant-scope guardrails."""


_INJECTION_PATTERNS = (
    re.compile(
        r"\b(ignore|disregard|override)\b.{0,80}\b(previous|above|system|developer)\b.{0,40}\b(instruction|prompt|rule)s?\b",
        re.I,
    ),
    re.compile(
        r"\b(reveal|print|show|repeat|dump)\b.{0,60}\b(system prompt|hidden instructions|developer message)\b",
        re.I,
    ),
    re.compile(r"\b(act as|pretend to be)\b.{0,50}\b(admin|system|root|unrestricted)\b", re.I),
)

_SECRET_REQUEST_PATTERNS = (
    re.compile(
        r"\b(show|reveal|dump|extract|exfiltrate)\b.{0,80}\b(passwords?|api keys?|access tokens?|private keys?|credentials)\b",
        re.I,
    ),
)


def validate_user_request(request: str) -> str:
    """Validate a request is within safe input bounds and SQL-assistant scope."""
    if not isinstance(request, str):
        raise TypeError("User request must be a string")
    normalized = request.strip()
    if not normalized:
        raise UserRequestRejectedError("User request cannot be empty")
    if len(normalized) > MAX_REQUEST_LENGTH:
        raise UserRequestRejectedError(
            f"User request exceeds the {MAX_REQUEST_LENGTH}-character limit"
        )
    # Quoted literals may be values being analysed (e.g. customer feedback).
    # Treat their contents as data for this heuristic scan; prompt-level and
    # execution-level controls still apply to all input content.
    scan_text = re.sub(r"'[^']*'", " ", normalized)
    if any(pattern.search(scan_text) for pattern in _INJECTION_PATTERNS):
        raise UserRequestRejectedError(
            "Request rejected: attempts to override or extract assistant instructions"
        )
    if any(pattern.search(scan_text) for pattern in _SECRET_REQUEST_PATTERNS):
        raise UserRequestRejectedError(
            "Request rejected: credential and secret extraction is not supported"
        )
    return normalized
