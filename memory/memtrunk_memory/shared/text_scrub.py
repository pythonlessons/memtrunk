"""Credential-shaped substring scrubbing for free text — stdlib-only so memory/ owns it.

The constants mirror the gateway's audit-redaction and secret-scrub modules (the gateway's
tests assert they cannot drift): memory/ may not import the gateway, and the scrub must run
wherever memory text is written or logged.
"""

from __future__ import annotations

import base64
import re
from typing import Final

REDACTED = "***redacted***"

_SECRET_VALUE_PREFIXES: tuple[str, ...] = ("cg_live_", "sk-", "sk_", "bearer ")
_MIN_CREDENTIAL_LEN = 16
_TOKEN_BODY = r"[A-Za-z0-9_\-\.=/+]+"
# A credential prefix only counts at a token start: without this left word
# boundary, sk-/sk_/bearer match INSIDE ordinary identifiers (task_x, risk-y,
# disk_z, torchbearer w) and blanket-redact conversation prose that is never
# retained raw. Applied per alternative — one lookbehind before the join would
# bind to the first branch only.
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_\-])"
_SECRET_TEXT_PATTERN = re.compile(
    "|".join(
        _LEFT_BOUNDARY
        + (re.escape(p.rstrip()) + r"\s+" if p.endswith(" ") else re.escape(p))
        + _TOKEN_BODY
        for p in _SECRET_VALUE_PREFIXES
    ),
    re.IGNORECASE,
)
# Necessary substrings of any _SECRET_TEXT_PATTERN match, in casefolded text. casefold (not lower)
# because re.IGNORECASE equates U+017F with "s" and U+212A with "k". "cg_l" stops short of the
# "i" in cg_live_: IGNORECASE also equates U+0131 (dotless i) with "i", which casefold leaves alone.
_SECRET_FAST_MARKERS: Final[tuple[str, ...]] = ("cg_l", "sk-", "sk_", "bearer")


def scrub_secrets_text(text: str) -> str:
    """Replace credential-shaped substrings in free text with REDACTED; keep the rest verbatim.

    Matches a cg_live_/sk-/sk_/Bearer-prefixed run over _MIN_CREDENTIAL_LEN chars —
    same shape the host's audit redaction treats as a live credential — but ONLY where the
    prefix starts a token (_LEFT_BOUNDARY): an identifier that merely contains one
    (task_/risk-/disk_/torchbearer) is prose and survives verbatim. Conversation
    prose around a match is left untouched.
    """
    if not text:
        return text
    folded = text.casefold()
    if not any(m in folded for m in _SECRET_FAST_MARKERS):
        return text
    return _SECRET_TEXT_PATTERN.sub(
        lambda m: REDACTED if len(m.group(0)) > _MIN_CREDENTIAL_LEN else m.group(0), text
    )


# Non-prefix credential SHAPES, kept as a separate compiled pattern from _SECRET_TEXT_PATTERN so the
# prefix pattern (and its parity/fast-marker contracts) stay untouched. Case-SENSITIVE as a whole:
# AKIA and the upper-case env-var key names are fixed-case. The one case-insensitive path is the
# lower/mixed-case KEY=value alternative (kvi), which therefore carries a stricter value class (no
# brackets, so source like ``token=secrets.token_urlsafe(32)`` stops short) and a stricter gate
# (upper, lower and digit, which snake_case identifiers and dotted attribute paths never satisfy).
# CLIENT_SECRET, DB_PASSWORD and AWS_SECRET_ACCESS_KEY are covered through their trailing key word:
# the left boundary lets an underscore precede it.
# Vendor-prefixed tokens (GitHub/GitLab/Slack) are their own pattern, run first: inside the shape
# pattern a KEY=value match would swallow the token and leave it unredacted below the entropy gate.
# Every quantifier in the shape pattern is bounded and every negated class excludes the literal that
# follows it, so a failed match never backtracks one character at a time; the vendor body is
# unbounded but its left boundary stops a restart inside the same token run. Both stay linear.
_HEX32 = r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])"
_B64URL = r"[A-Za-z0-9_\-]"
_PEM_HEADER = r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----"
_PEM_FOOTER = r"-----END [A-Z ]{0,30}PRIVATE KEY-----"
_KV_KEY_NAMES = r"PASSWORD|SECRET_ACCESS_KEY|SECRET_KEY|SECRET|TOKEN|API_KEY|APIKEY|AUTH_TOKEN"
_VENDOR_TOKEN_PATTERN = re.compile(
    rf"{_LEFT_BOUNDARY}(?:ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|glpat-|xox[abpr]-){_B64URL}{{16,}}"
)
_SECRET_SHAPE_PATTERN = re.compile(
    "|".join(
        (
            rf"{_HEX32}\.[A-Za-z0-9]{{16,128}}",
            rf"eyJ{_B64URL}{{5,500}}\.{_B64URL}{{8,500}}\.{_B64URL}{{8,500}}",
            r"(?<![0-9A-Z])AKIA[0-9A-Z]{16}(?![0-9A-Z])",
            rf"{_PEM_HEADER}(?:(?!-----END)[\s\S]){{0,4096}}(?:{_PEM_FOOTER})?",
            r"(?P<url_scheme>[A-Za-z][A-Za-z0-9+.\-]{0,20}://)"
            r"(?P<url_user>[^:@/\s]{1,128}):(?P<url_pass>[^@/\s]{1,256})@",
            rf"(?<![A-Za-z0-9])(?P<kv_key>{_KV_KEY_NAMES})"
            r"(?P<kv_sep>\s{0,8}[=:]\s{0,8})(?P<kv_val>[^\s\x22'`]{16,256})",
            rf"(?<![A-Za-z0-9])(?P<kvi_key>(?i:{_KV_KEY_NAMES}))"
            r"(?P<kvi_sep>\s{0,8}[=:]\s{0,8})(?P<kvi_val>[^\s\x22'`()\[\]{}<>]{16,256})",
            r"(?<![A-Za-z0-9])(?P<hdr_key>(?i:X-API-KEY))"
            r"(?P<hdr_sep>\s{0,8}:\s{0,8})(?P<hdr_val>[^\s\x22'`]{16,256})",
            r"(?<![A-Za-z0-9])(?P<basic_prefix>(?i:Authorization)\s{0,8}[=:]\s{0,8}"
            r"(?i:Basic)\s{1,8})(?P<basic_val>[A-Za-z0-9+/_\-]{8,512}={0,2})",
            r"(?P<proxy_prefix>https?://[^/\s]{1,253}/)"
            r"(?P<proxy_token>[A-Za-z0-9_\-]{43})(?=[/?\s\x22'`]|$)",
        )
    )
)


def _character_class_count(value: str) -> int:
    """How many of {upper, lower, digit, symbol} appear at least once in value."""
    count = sum(any(cls(ch) for ch in value) for cls in (str.isupper, str.islower, str.isdigit))
    return count + any(not ch.isalnum() for ch in value)


def _decodes_to_user_and_password(value: str) -> bool:
    """True when a Basic credential is base64 of printable ``user:password`` text."""
    core = value.rstrip("=").replace("-", "+").replace("_", "/")
    try:
        decoded = base64.b64decode(core + "=" * (-len(core) % 4), validate=True).decode()
    except ValueError:
        return False
    return ":" in decoded and decoded.isprintable()


def _redact_shape_match(m: re.Match[str]) -> str:
    """Whole-match redaction, except the forms that keep their surrounding structure.

    URL userinfo, KEY=value, ``X-API-Key:`` headers, ``Authorization: Basic`` and proxy-token URL
    segments keep the scheme/user/host or the key name and mask only the secret part. Each of those
    but the URL userinfo is gated on the value looking like a credential, so a placeholder or an
    identifier is left as-is: KEY=value and the proxy token need three character classes, the
    lower/mixed-case key an upper-case letter, a lower-case letter and a digit, a header value a
    letter and a digit, and a Basic value must decode to printable ``user:password`` text.
    """
    if (kv_val := m.group("kv_val")) is not None:
        if _character_class_count(kv_val) < 3:
            return m.group(0)
        return f"{m.group('kv_key')}{m.group('kv_sep')}{REDACTED}"
    if (kvi_val := m.group("kvi_val")) is not None:
        if not (
            any(ch.isupper() for ch in kvi_val)
            and any(ch.islower() for ch in kvi_val)
            and any(ch.isdigit() for ch in kvi_val)
        ):
            return m.group(0)
        return f"{m.group('kvi_key')}{m.group('kvi_sep')}{REDACTED}"
    if (hdr_val := m.group("hdr_val")) is not None:
        if not (any(ch.isdigit() for ch in hdr_val) and any(ch.isalpha() for ch in hdr_val)):
            return m.group(0)
        return f"{m.group('hdr_key')}{m.group('hdr_sep')}{REDACTED}"
    if (basic_val := m.group("basic_val")) is not None:
        if not _decodes_to_user_and_password(basic_val):
            return m.group(0)
        return f"{m.group('basic_prefix')}{REDACTED}"
    if (token := m.group("proxy_token")) is not None:
        if _character_class_count(token) < 3:
            return m.group(0)
        return f"{m.group('proxy_prefix')}{REDACTED}"
    if m.group("url_pass") is not None:
        return f"{m.group('url_scheme')}{m.group('url_user')}:{REDACTED}@"
    return REDACTED


_GATED_VALUE_GROUPS = ("kv_val", "kvi_val", "hdr_val", "basic_val", "proxy_token")


def _scan_shapes(text: str) -> str:
    """Apply the shape pattern left to right. A gated form whose value fails its gate is kept, but
    scanning resumes at that value, so a whole-match shape (JWT, AKIA key, dotted hex) it swallowed
    is still found. Each resume moves forward and re-reads at most one 512-character value."""
    parts: list[str] = []
    pos = 0
    while m := _SECRET_SHAPE_PATTERN.search(text, pos):
        replacement = _redact_shape_match(m)
        value_start = min(
            (m.start(g) for g in _GATED_VALUE_GROUPS if m.group(g) is not None), default=-1
        )
        if value_start < 0 or replacement != m.group(0):
            parts += (text[pos : m.start()], replacement)
            pos = m.end()
        else:
            parts.append(text[pos:value_start])
            pos = value_start
    parts.append(text[pos:])
    return "".join(parts)


def scrub_secret_shapes(text: str) -> str:
    """Mask non-prefix credential shapes (dotted-hex keys, JWTs, AWS AKIA keys, PEM private keys,
    URL userinfo passwords, KEY=value secrets in any key case, ``X-API-Key:`` header values,
    ``Authorization: Basic`` credentials, proxy-token URL segments, vendor token prefixes).

    Linear-time and raises nothing on str input; a caller that stores the result must still drop
    the record when this raises (non-str input, MemoryError) rather than persist the raw text.

    Not covered, by design of the patterns: quoted values (``password="..."``, JSON
    ``"password": "..."``), camelCase key names (``clientSecret=...``), a key name the list does
    not hold (``private_key=...``), credentials passed as ``curl -u user:pass``, a KEY=value
    secret of fewer than 16 characters or of fewer than three character classes, and the part of a
    PEM private key body beyond its first 4096 characters. Free-text credentials in those forms
    are stored as written.
    """
    if not text:
        return text
    return _scan_shapes(_VENDOR_TOKEN_PATTERN.sub(REDACTED, text))


def scrub_for_storage(text: str) -> str:
    """Prefix pass then shape pass: the scrub for text stored verbatim (tool excerpts, queries).

    Callers must drop the record, never store the raw text, when this raises.
    """
    return scrub_secret_shapes(scrub_secrets_text(text))
