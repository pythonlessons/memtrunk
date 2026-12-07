"""How a vector is stored in a SQLite column: float32 bytes of unit length.

A new value is a float32 BLOB. An old row holds the vector as JSON text. A TEXT column keeps both
side by side, so ``unpack_vector`` reads either form and no row needs a conversion to stay readable.

Every stored BLOB has unit length, so the cosine of two stored vectors equals their dot product.
A vector of any length is scaled at write, and the query vector is scaled at search time. A zero
vector stays zero and scores 0.0, as the cosine of a zero vector does.
"""

from __future__ import annotations

import json
import math
import sys
from array import array
from collections.abc import Sequence

FLOAT32_BYTES = 4
_BIG_ENDIAN = sys.byteorder == "big"


def unit_vector(values: Sequence[float]) -> list[float]:
    """*values* scaled to length one, or unchanged when its length is zero or not finite."""
    norm = math.sqrt(math.sumprod(values, values))
    return [value / norm for value in values] if 0.0 < norm < math.inf else list(values)


def pack_vector(values: Sequence[float]) -> bytes:
    """The little-endian float32 bytes of *values* scaled to unit length."""
    packed = array("f", unit_vector(values))
    if _BIG_ENDIAN:
        packed.byteswap()
    return packed.tobytes()


def float32_view(blob: bytes | memoryview) -> array[float]:
    """The float32 values held by *blob*."""
    values: array[float] = array("f")
    values.frombytes(blob)
    if _BIG_ENDIAN:
        values.byteswap()
    return values


def decode_json_vector(text: str) -> list[float]:
    """The numbers of a JSON list. Raises ``ValueError`` for any other text."""
    try:
        values = json.loads(text)
    except RecursionError as exc:
        raise ValueError("the text nests too deeply to be a vector") from exc
    if not isinstance(values, list) or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in values
    ):
        raise ValueError("the text is not a JSON list of numbers")
    return values


def unpack_vector(stored: bytes | memoryview | str) -> list[float]:
    """The vector held by a stored value: float32 bytes, or JSON text from an older row.

    Raises ``ValueError`` or ``TypeError`` for a value that is no vector, such as a byte string
    whose length is not a multiple of four.
    """
    if isinstance(stored, str):
        return decode_json_vector(stored)
    return float32_view(stored).tolist()
