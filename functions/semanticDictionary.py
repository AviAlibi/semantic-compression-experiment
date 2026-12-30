"""The shorthand used to compress context. Edit these tables to extend it.

Semantic compression gives SEMANTIC_SYMBOLS to the model. Dictionary compression
applies the rules directly, without a model.

Add an entry only if it uses fewer tokens, not fewer letters. Common words are
already one token each, so "database" -> "db" saves nothing, and "k8s", "w/"
and "psql" cost more than the words they replace.

Rules run from top to bottom and ignore case. Keep names, numbers and negations
intact: "not", "never" and "must" are never dropped.
"""

# No arrows: the model used them for additions and changes alike, which made a new
# item look like a replacement. No != or ~ either: it wrote "Keycloak != Auth.js" for
# a replacement, and used ~ as a bullet point.
SEMANTIC_SYMBOLS = "= is, + added, < under, > over"

SYMBOLS = (
    "-> becomes/to, => causes, = is, != is not, ~ about, < under, > over, "
    "eg for example"
)

# Sent to the model with the stored memory, so it can read the symbols.
LEGEND = (
    "Shorthand notes, oldest first; later lines override earlier ones. "
    f"u: user said, a: assistant replied, {SYMBOLS}, "
    "? user asked about."
)

# Sentences that open with a request, such as "Explain how to ...".
REQUESTS = [
    (
        r"(?:^|(?<=[.!?] ))(?:please )?(?:explain|describe|discuss|suggest|propose|compare)"
        r"(?: (?:how to|how|why|what|the differences? between|the pros and cons of))?\b",
        "?",
    ),
]

# (pattern, shorthand). X -> Y is only used where something really changes.
CHANGES = [
    (r"\bfrom ([^.\n]{1,40}?) to (?=\$?\d|under \d|over \d|[A-Z])", r"\1 -> "),
    (r"\b(migrat\w+|convert\w+|switch\w+|upgrad\w+) ([^.\n]{1,60}?) to ", r"\1 \2 -> "),
    (r"\breplac(?:e|es|ed|ing) ([^.\n]{1,40}?) with ", r"replace \1 -> "),
    (r"\b(?:has |have )?(?:changed|increased|decreased|risen|dropped) to\b", "->"),
]

COMPARISONS = [
    (r"\b(?:at least|no less than|a minimum of) (?=\$?\d)", ">="),
    (r"\b(?:at most|no more than|a maximum of) (?=\$?\d)", "<="),
    (r"\b(?:more than|greater than|over|above) (?=\$?\d)", ">"),
    (r"\b(?:less than|fewer than|under|below) (?=\$?\d)", "<"),
    (r"\b(?:approximately|about|around|roughly) (?=\$?\d)", "~"),
]

PHRASES = [
    (r"\b(?:leads to|results in)\b", "=>"),
    (r"\b(?:is|are) (?:called|named)\b", "="),
    (r"\b(?:is|are) responsible for\b", "handles"),
    (r"\bam responsible for\b", "handle"),
    (r"\b(?:is|are) able to\b", "can"),
    (r"\bdepends on\b", "needs"),
    (r"\b(?:does|do) not\b", "not"),
    (r"\b(?:due to|because of)\b", "because"),
    (r"\b(?:for example|such as),?", "eg"),
    (r"\bin order to\b", "to"),
    (r"\bas well as\b", "and"),
    (r"\bas soon as possible\b", "asap"),
    (r"\bat the moment\b", "now"),
    (r"\bin the event that\b", "if"),
    (r"\bmake sure (?:that )?", "ensure "),
    (r"\b(?:I|we) would like to\b", "want"),
    (r"\b(?:I|we) (?:need|have) to\b", "must"),
]

# Runs last: grammar words that carry no information of their own.
FILLER = [
    (r"\b(?:has|have) been\b", ""),
    (r"\b(?:has|have) (?=(?:changed|increased|decreased|moved|left|decided|chosen|added)\b)", ""),
    # "is migrating" -> "migrating", but "is ready" -> "= ready".
    (r"\b(?:is|are|am) (?=(?!during|nothing|something|everything)[a-z]{2,}ing\b)", ""),
    (r"(?<=\w )(?:is|are) not\b", "!="),
    (r"(?<=\w )(?<!\bas )(?:is|are)\b", "="),
    (r"\b(?:just|really|very|basically|actually|simply|please)\b(?! ?[-.])", ""),
    # Case matters here, so that "Plan A" keeps its letter.
    (r"(?-i:\b(?:a|an|the)\b|(?:^|(?<=[.!?:] ))(?:A|An|The)\b)(?! ?[-.])", ""),
]

RULES = REQUESTS + CHANGES + COMPARISONS + PHRASES + FILLER

# Reading the shorthand back. Dropped filler words cannot be restored.
READ_BACK = [
    (r"(^u: |[.!?] )\? ", r"\1Asked about: "),
    (r"^u: ", "User: "),
    (r"^a: ", "Assistant: "),
    (r" -> ", " to "),
    (r" => ", " causes "),
    (r" != ", " is not "),
    (r" = ", " is "),
    (r">=(?=\$?\d)", "at least "),
    (r"<=(?=\$?\d)", "at most "),
    (r">(?=\$?\d)", "over "),
    (r"<(?=\$?\d)", "under "),
    (r"~(?=\$?\d)", "about "),
    (r"\beg\b", "for example"),
]
