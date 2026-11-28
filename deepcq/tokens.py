"""Query tokenizer and suffix-strip stemmer. No external dependencies."""
from __future__ import annotations
import re
from functools import lru_cache

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "it", "its",
    "this", "that", "these", "those", "i", "me", "my", "we", "our",
    "you", "your", "he", "she", "him", "her", "his", "hers", "they",
    "them", "their", "what", "which", "who", "whom", "how", "when",
    "where", "why", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "not", "only", "same", "so", "than",
    "too", "very", "just", "about", "up", "down", "out", "if", "then",
    "as", "also", "into", "through", "during", "before", "after",
    "above", "below", "between", "while", "although", "because", "since",
    "until", "unless", "however", "therefore", "there", "here", "now",
    "show", "tell", "get", "give", "let", "make", "see", "know", "go",
    "come", "think", "say", "want", "look", "use", "find", "take",
    "much", "many", "lot", "like", "new", "good", "right", "old",
    "long", "little", "own", "first", "last", "next", "back", "over",
    "again", "once", "am", "s", "re", "ve", "ll", "d", "please",
})

# Ordered longest-first so greedier matches win.
# "es" is intentionally omitted: "spikes"→"spike" via "s" rule is correct;
# "es" would give "spik" which is worse for content matching.
_SUFFIX_RULES: list[tuple[str, str]] = [
    ("ational", "ate"), ("tional", "tion"), ("izing", "ize"),
    ("ising", "ise"), ("ization", "ize"), ("isation", "ise"),
    ("nesses", "ness"), ("iness", "y"), ("ations", "ate"),
    ("tion", ""), ("ions", ""), ("ing", ""), ("ous", ""),
    ("ive", ""), ("ful", ""), ("ness", ""), ("less", ""),
    ("able", ""), ("ible", ""), ("ment", ""), ("ance", ""),
    ("ence", ""), ("ion", ""), ("ies", "y"), ("ves", "f"),
    ("ed", ""), ("er", ""), ("ly", ""), ("s", ""),
]

_MIN_ROOT = 3
# A word: a letter, then letters/digits — any script, so "Kündigungen" stays
# one word instead of the fragment "ndigungen". Underscores split words.
_WORD = re.compile(r"[^\W\d_][^\W_]*")
_VOWELS = frozenset("aeiou")


def _dedouble(root: str) -> str:
    """Remove a doubled terminal consonant produced by suffix stripping.

    e.g. "runn" (from running) → "run", "bugg" (from bugged) → "bug".
    """
    if len(root) >= 2 and root[-1] == root[-2] and root[-1] not in _VOWELS:
        return root[:-1]
    return root


def stem(token: str) -> str:
    """Return a suffix-stripped root form with doubled-consonant cleanup."""
    for suffix, replacement in _SUFFIX_RULES:
        if token.endswith(suffix) and len(token) - len(suffix) >= _MIN_ROOT:
            root = token[: len(token) - len(suffix)] + replacement
            if replacement == "":
                root = _dedouble(root)
            return root
    return token


# Words the family rules would merge with an unrelated word: kept whole.
_FAMILY_EXCEPTIONS = frozenset({
    "question", "questions", "conference", "conferences", "bearing", "bearings",
})
_NO_DEDOUBLE = frozenset("lsz")


def _cut(word: str, suffix: str, min_root: int) -> str | None:
    if word.endswith(suffix) and len(word) - len(suffix) >= min_root:
        return word[: len(word) - len(suffix)]
    return None


def _derive(word: str) -> str:
    """Strip one derivational suffix of each kind, keeping a root of at
    least 5 letters: -ion, then -ence/-ance, then -ate/-at."""
    root = _cut(word, "ion", 5)
    if root:
        word = root
    for group in (("ence", "ance", "enc", "anc"), ("ate", "at")):
        for suffix in group:
            root = _cut(word, suffix, 5)
            if root:
                word = root
                break
    return word


@lru_cache(maxsize=65536)
def family_keys(token: str) -> frozenset[str]:
    """
    The word-family keys of a token. Two words are forms of one word when
    their keys overlap: "concentrated", "concentrate", "concentrating" and
    "concentration" all have the key "concentr". Separate from stem(),
    which scoring keeps using for direct matches; families only add matches
    (see intent.py).

    A base word is never shortened by a final -e, so two different words
    such as "plan" and "plane", "cast" and "caste" or "rat" and "rate" never
    share a key. Only an -ed/-ing form, whose -e was dropped by spelling,
    gets the -e back as a candidate:

      - root of 4+ letters: both readings ("traded" -> trad, trade); a
        doubled final consonant means no -e ("planned" -> plan only)
      - root of 3 letters: a consonant-vowel-consonant root without
        doubling must have had an -e ("rated" -> rate, "caring" -> care),
        since a short word without one doubles ("barred" -> bar); any
        other root is the word itself ("added" -> add, "asked" -> ask)

    Before that: -ies/-ied -> y, and a plural -s (not -ss/-us/-is). After
    it: -ion, -ence/-ance, -ate (root of at least 5 letters, so "state" and
    "station" or "section" and "sect" stay apart). A few listed words are
    kept whole ("question" is not "quest", "bearing" is not "bear").
    """
    w = token
    if w in _FAMILY_EXCEPTIONS or not w.isalpha():
        return frozenset({w})
    for suffix in ("ies", "ied"):
        root = _cut(w, suffix, 3)
        if root:
            return frozenset({_derive(root + "y")})
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) - 1 >= 4:
        w = w[:-1]
    for suffix in ("ing", "ed"):
        root = _cut(w, suffix, 3)
        if not root:
            continue
        if len(root) == 3:
            cvc = (root[0] not in _VOWELS and root[1] in _VOWELS
                   and root[2] not in _VOWELS and root[2] not in "wxy")
            return frozenset({root + "e" if cvc else root})
        if root[-1] == root[-2] and root[-1] not in _VOWELS and root[-1] not in _NO_DEDOUBLE:
            return frozenset({_derive(root[:-1])})
        return frozenset({_derive(root), _derive(root + "e")})
    return frozenset({_derive(w)})


def same_family(a: str, b: str) -> bool:
    """True when `a` and `b` are forms of one word (family_keys overlap)."""
    return bool(family_keys(a) & family_keys(b))


def tokenize(text: str, include_stems: bool = True) -> list[str]:
    """
    Lowercase, strip punctuation, drop stopwords.
    With include_stems=True each unique token is followed by its stemmed
    form (if different), giving the caller both surface and root forms.
    """
    words = _WORD.findall(text.lower())
    seen: set[str] = set()
    result: list[str] = []
    for w in words:
        if w in _STOPWORDS or len(w) < 2:
            continue
        if w not in seen:
            seen.add(w)
            result.append(w)
        if include_stems:
            s = stem(w)
            if s and s != w and s not in seen and len(s) >= _MIN_ROOT:
                seen.add(s)
                result.append(s)
    return result


def content_words(text: str) -> list[str]:
    """Lowercase, stopword-filtered words in original order — no stemming,
    no dedup. The adjacency-preserving counterpart to tokenize(); phrase
    and multi-word-synonym matching depend on that adjacency."""
    return [
        w for w in _WORD.findall(text.lower())
        if w not in _STOPWORDS and len(w) >= 2
    ]
