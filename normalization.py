import re
from metric import extract_edits, TOKEN, normalize

# these tokens were elicited with the help of claude
STYLE = str.maketrans({"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "’": "'", "ʼ": "'", "…": "..."})
INVISIBLE = "\u2800\u200b\ufe0f"
VY = set("ви вас вам вами ваш ваша ваше ваші вашого вашої вашою вашому вашим вашій ваших вашими вашу".split())
SWAPS = {("в", "у"), ("у", "в"), ("та", "і"), ("і", "та")}
FORCE = [
    (r"(?<!\S)(?:--|- -|-)VI(?!\S)", "—"),
    (r"(?m)^-(?=\S)", "— "),
    (r"(?<!\d)–|–(?!\d)", "—"),
]
# end of tokens elicited by claude

def revert(src, prd, start):
    source, prediction = "".join(src), "".join(prd)
    if source.translate(STYLE) == prediction.translate(STYLE):
        return True
    if source != prediction and source.lower() == prediction.lower() and source.lower() in VY and not (start and prediction[0].isupper()):
        return True
    if any(source.count(c) != prediction.count(c) for c in INVISIBLE):
        return True
    if not prd and any(t.isdigit() for t in src):
        return True
    if max(len(src), len(prd)) > 5:
        return True
    return (source.lower(), prediction.lower()) in SWAPS


def fix(source, prediction):
    text = normalize(source)
    token_matches = list(TOKEN.finditer(text))
    words = [m.group() for m in token_matches]
    pieces = [text[(token_matches[k - 1].end() if k else 0):m.end()] for k, m in enumerate(token_matches)]
    out, i = [], 0
    for a, b, rep in sorted(extract_edits(words, TOKEN.findall(normalize(prediction)))):
        out += pieces[i:a]
        start = a == 0 or words[a - 1] in ".!?…" or (a < len(pieces) and "\n" in pieces[a])
        if revert(tuple(words[a:b]), rep, start):
            out += pieces[a:b]
        else:
            new = "".join(" " + t for t in rep)
            new = re.match(r"\s*", pieces[a]).group() + new.lstrip() if a < b and pieces[a][0].isspace() else new
            out.append(new + " " if not new.strip() or new[-1].isalnum() else new)
        i = b
    out += pieces[i:]
    out = "".join(out)
    for pattern, repl in FORCE:
        out = re.sub(pattern, repl, out)
    return out