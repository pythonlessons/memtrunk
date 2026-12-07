"""At-rest sealing for the LLM endpoint keys a user stores (same envelope as the host's key
encryption).

Memory-owned and keyed by ``MEMORY_ENDPOINT_ENCRYPTION_KEY``, never the host's
``PROXY_KEY_ENCRYPTION_KEY``: a standalone memory has no host secret to borrow. The envelope is
``v1:<key fingerprint>:<Fernet token>``; a ciphertext sealed under another key fails closed.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken

from .platform.logs import logger
from .runtime_config import get_settings


class EndpointCipherError(Exception):
    """A ciphertext cannot be opened; carries no key material."""


class EndpointCipherUnavailable(EndpointCipherError):
    """The memory endpoint encryption key is unset or malformed."""

    def __init__(self) -> None:
        super().__init__("MEMORY_ENDPOINT_ENCRYPTION_KEY is not configured")


class EndpointCipher:
    def __init__(self, key: str) -> None:
        try:
            raw = base64.b64decode(key.encode("ascii"), altchars=b"-_", validate=True)
            if len(raw) != 32 or base64.urlsafe_b64encode(raw).decode() != key:
                raise ValueError("invalid encoding")
            self._fernet = Fernet(key)
        except (ValueError, UnicodeError, binascii.Error):
            raise EndpointCipherUnavailable() from None
        self._kid = hashlib.sha256(raw).hexdigest()[:8]

    def encrypt(self, plaintext: str) -> str:
        return f"v1:{self._kid}:{self._fernet.encrypt(plaintext.encode()).decode()}"

    def decrypt(self, ciphertext: str) -> str:
        try:
            version, kid, token = ciphertext.split(":")
            if version != "v1" or kid != self._kid:
                raise ValueError("unsupported envelope")
            return self._fernet.decrypt(token).decode()
        except (ValueError, UnicodeError, InvalidToken):
            raise EndpointCipherError("endpoint key cannot be decrypted") from None


@lru_cache(maxsize=4)
def _cipher_for(key: str) -> EndpointCipher | None:
    try:
        return EndpointCipher(key)
    except EndpointCipherUnavailable:
        logger.warn("[MemorySummarizer] ignoring malformed MEMORY_ENDPOINT_ENCRYPTION_KEY")
        return None


def endpoint_cipher() -> EndpointCipher | None:
    """The configured cipher, or None when the secret is unset or malformed (a malformed one is
    reported once and treated as unset, as the host does for its own key)."""
    key = get_settings().memory_endpoint_encryption_key.get_secret_value()
    return _cipher_for(key) if key else None


def require_endpoint_cipher() -> EndpointCipher:
    if (cipher := endpoint_cipher()) is None:
        raise EndpointCipherUnavailable()
    return cipher
