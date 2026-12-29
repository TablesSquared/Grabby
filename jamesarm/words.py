import re

NUM = r"(\d+(?:\.\d+)?)"
# [cheesecake] Answers to "something is in the way"
NOTHING = re.compile(r"\b(?:ignore|(?:pick|take|grab|do|go) (?:it )?anyway|there(?:'?s| is) nothing|nothing(?:'?s| is)?(?: there)?(?: in| on)? (?:the|my|its) way|(?:it'?s|it is|way is|path is) clear)\b")
PICK = re.compile(r"\b(?:pick up|pick|grab|get|take|fetch|bring|hand me|give me)\b\s*(?:me\b)?\s*(.+)")
FILLER = re.compile(r"\b(?:please|for me|now|thanks|thank you)\b")


def parse(text):
    """Spoken or typed text to (action, argument)."""
    t = re.sub(r"[^\w\s.\-+']", " ", text.lower().replace("’", "'"))
    t = re.sub(r"\s+", " ", t).strip(" .")
    if re.search(r"\b(stop|halt|freeze|emergency)\b", t):
        return "stop", None
    if NOTHING.search(t) and not re.search(r"\b(?:don'?t|do not|never)\b", t):
        return "ignore", None
    if re.match(r"(?:please )?(?:no\b|cancel|never mind|nevermind|don'?t|do not)", t):
        return "cancel", None
    if re.fullmatch(r"(?:yes|yeah|yep|ok|okay|confirm|go ahead|do it)(?: please)?", t):
        return "confirm", None
    if re.search(r"\b(?:open|release)\b.*\bhand\b|\blet go\b", t):
        return "hand", 0.0
    if re.search(r"\bclose\b.*\bhand\b", t):
        return "hand", 1.0
    if re.fullmatch(r"(?:please )?(?:go |move |return )?(?:to )?home(?: please)?", t):
        return "home", None
    m = re.search(rf"\b(?:move |go )?(up|down)\s*(?:by )?{NUM}", t)
    if m:
        return "step", ("z", float(m[2]) * (1 if m[1] == "up" else -1))
    m = re.search(rf"\b(?:move|step) ([xyzr]) (?:by )?([+-]?){NUM}", t)
    if m:
        return "step", (m[1], float(m[2] + m[3]))
    m = PICK.search(t)
    if m:
        item = re.sub(r"\s+", " ", FILLER.sub("", m[1])).strip(" .")
        item = re.sub(r"^(?:up )?(?:the|a|an|that|this|my) ", "", item)
        if item and item not in ("it", "that", "this", "up"):
            return "pick", item
    return "unknown", None
