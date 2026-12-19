"""Conservative checks for preference labels. No model or dataset code is run."""

import json
import re
from fractions import Fraction


def valid_json(text):
    try:
        json.loads(text)
        return True
    except (ValueError, RecursionError):
        return False


def instruction_rule(prompt, answer):
    """Return the first explicit rule we recognize and whether the answer follows it."""
    p = prompt.lower()
    text = answer.strip()
    if "no capital letters are allowed" in p:
        return "lowercase", text.islower()
    if "capital letters only" in p:
        return "uppercase", text.isupper()
    if "refrain from the use of any commas" in p:
        return "no_commas", "," not in text
    if "entire output should be wrapped in json format" in p:
        return "json", valid_json(text)
    if "wrap your entire response with double quotation marks" in p:
        return "quotes", len(text) > 2 and text[0] == text[-1] == '"'
    if "a title, wrapped in double angular brackets" in p:
        return "title", bool(re.search(r"<<[^<>\n]+>>", text))
    match = re.search(r"exactly (\d{1,3}) bullet points", p)
    if match:
        count = len(re.findall(r"(?m)^[ \t]*[-*+][ \t]+\S", text))
        return "bullets", count == int(match[1])
    match = re.search(r"at least (\d{1,3}) placeholders represented by square brackets", p)
    if match:
        return "placeholders", len(re.findall(r"\[[^\[\]\n]+\]", text)) >= int(match[1])
    match = re.search(r"highlight at least (\d{1,3}) sections .*?markdown", p)
    if match:
        return "highlights", len(re.findall(r"(?<!\*)\*[^*\n]+\*(?!\*)", text)) >= int(match[1])
    return None, False


def checked_instruction(prompt, chosen, rejected):
    rule, passes = instruction_rule(prompt, chosen)
    if rule and passes and not instruction_rule(prompt, rejected)[1]:
        return rule
    return None


# Only check plain numeric equalities. Avoid evaluating arbitrary text from answers.
NUMBER = r"\d{1,9}(?:\.\d{1,6})?"
EQUATION = re.compile(
    rf"(?<![\w.,+\-*/^])({NUMBER})\s*([+×*/÷-])\s*({NUMBER})\s*=\s*"
    rf"(-?{NUMBER})(?![\w%]|[.,]\d|\s*[+*/^×÷-])"
)


def arithmetic_checks(answer):
    """Count correct and incorrect simple arithmetic steps on their own lines."""
    good = bad = 0
    for line in answer.splitlines():
        match = EQUATION.fullmatch(line.strip().rstrip("."))
        if not match:
            continue
        left, op, right, expected = match.groups()
        a, b = Fraction(left), Fraction(right)
        if op in "/÷" and not b:
            bad += 1
            continue
        if op == "+":
            result = a + b
        elif op == "-":
            result = a - b
        elif op in "*×":
            result = a * b
        else:
            result = a / b
        if result == Fraction(expected):
            good += 1
        else:
            bad += 1
    return good, bad
