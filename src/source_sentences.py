"""Split source prose without changing the benchmark's claim boundaries."""

import re


END = re.compile(r"""[.!?]+["'”’»)}\]]*(?=\s|$)""")
TITLE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|Rev|St|Mt|Gen|Sen|Rep|Gov|Lt|Sgt|Capt)\.$",
    re.IGNORECASE,
)
MONTH = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)
INLINE = re.compile(r"\b(?:e\.g|i\.e|vs|v)\.$", re.IGNORECASE)
INITIALS = re.compile(r"\b(?:[A-Z]\.)+$")
TIME = re.compile(r"\b[ap]\.m\.$", re.IGNORECASE)
SUFFIX = re.compile(r"\b(?:Inc|Ltd|Corp|Co|Jr|Sr|etc)\.$", re.IGNORECASE)
ZONE = re.compile(r"^(?:ET|EST|EDT|CT|CST|CDT|MT|MST|MDT|PT|PST|PDT|UTC|GMT)\b")
NEW_SENTENCE = re.compile(
    r"^(?:A|An|The|He|She|It|They|We|I|You|This|That|These|Those|"
    r"Then|But|However|Meanwhile|Next|Afterward|There|Here)\b"
)


def split_source_sentences(paragraph):
    """Yield sentence candidates from a single prose block with wrapped lines joined."""
    text = " ".join(paragraph.split())
    start = 0
    for match in END.finditer(text):
        stop = match.end()
        # A closing quote can mark the end of an abbreviation as well as a sentence.
        if match.group()[0] == "." and stop < len(text):
            prefix = text[start:match.start() + 1].strip()
            following = text[stop:].lstrip().lstrip("\"'“‘([")
            cont = bool(following and following[0].islower())
            if (
                re.fullmatch(r"(?:\*\*)?\d+\.", prefix)
                or TITLE.search(prefix)
                or INLINE.search(prefix)
                or (MONTH.search(prefix) and following[:1].isdigit())
                or (TIME.search(prefix) and (cont or ZONE.match(following)))
                or (SUFFIX.search(prefix) and cont)
                or (INITIALS.search(prefix) and following and not NEW_SENTENCE.match(following))
            ):
                continue
        yield text[start:stop].strip()
        start = stop
    tail = text[start:].strip()
    if tail:
        yield tail
