"""Text analysis: the tokenizer shared by indexing and querying.

Pipeline: Unicode NFKC normalisation -> lowercase -> split on anything that is
not a letter or digit -> drop a fixed stopword list -> light plural stemming
(Harman's 1991 "S-stemmer").

The same function must be used at index time and query time; the index
manifest records ``TOKENIZER_VERSION`` and refuses to load if it changes.
"""

from __future__ import annotations

import re
import unicodedata

TOKENIZER_VERSION = "nfkc-lower-alnum-lucene33stop-sstem-v1"

# Letters and digits only (``[^\W_]`` = word characters minus underscore).
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Lucene's classic English stopword set (EnglishAnalyzer.ENGLISH_STOP_WORDS_SET).
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)


def s_stem(token: str) -> str:
    """Harman's S-stemmer: strip common English plural endings.

    Only the first matching rule applies. Tokens of length <= 3 ("gas", "has")
    and tokens ending in a digit ("covid19") are left alone.
    """
    if len(token) <= 3 or token[-1].isdigit():
        return token
    if token.endswith("ies") and not token.endswith(("eies", "aies")):
        return token[:-3] + "y"
    if token.endswith("es") and not token.endswith(("aes", "ees", "oes")):
        return token[:-1]
    if token.endswith("s") and not token.endswith(("us", "ss")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Return the analysed tokens of ``text`` in order (duplicates kept)."""
    if not text:
        return []
    text = unicodedata.normalize("NFKC", text).lower()
    return [s_stem(t) for t in _TOKEN_RE.findall(text) if t not in STOPWORDS]
