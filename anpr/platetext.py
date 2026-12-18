"""Plate text clean-up and (optional) Indian-format validation / correction."""
import re

INDIAN_STATES = set(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ "
    "NL OD OR PB PY RJ SK TN TR TS UK UP WB".split()
)

# Look-alike maps used for positional correction
_DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
_LETTER_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
                    "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}

_STD = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{0,3}\d{4}$")
_BH = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")


def clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def is_valid_indian(p: str) -> bool:
    if _BH.match(p):
        return True
    return bool(_STD.match(p)) and p[:2] in INDIAN_STATES


def fix_indian(p: str) -> str:
    """Fix O/0, I/1, S/5, B/8 ... confusions using the fixed layout
    SS DD [A-Z]{0,3} DDDD. Returns the original string if no valid fix exists."""
    if is_valid_indian(p):
        return p
    n = len(p)
    if not 8 <= n <= 11:
        return p
    series_len = n - 8
    to_l = lambda c: _DIGIT_TO_LETTER.get(c, c) if c.isdigit() else c
    to_d = lambda c: _LETTER_TO_DIGIT.get(c, c) if c.isalpha() else c
    ch = list(p)
    for i in (0, 1):
        ch[i] = to_l(ch[i])
    for i in (2, 3):
        ch[i] = to_d(ch[i])
    for i in range(4, 4 + series_len):
        ch[i] = to_l(ch[i])
    for i in range(n - 4, n):
        ch[i] = to_d(ch[i])
    fixed = "".join(ch)
    return fixed if is_valid_indian(fixed) else p


def format_plate(p: str, fmt: str = "indian") -> str:
    """Pretty-print for display, e.g. MP09AB1234 -> MP 09 AB 1234."""
    if fmt == "indian" and _STD.match(p):
        series = p[4:-4]
        return " ".join(x for x in (p[:2], p[2:4], series, p[-4:]) if x)
    return p
