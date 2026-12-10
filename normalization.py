import re
from metric import extract_edits, TOKEN, normalize

# these tokens were elicited with the help of claude
STYLE = str.maketrans({"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "’": "'", "ʼ": "'", "…": "..."})
INVISIBLE = "\u2800\u200b\ufe0f"
FORCE = [
    (r"(?<!\S)(?:--|- -|-)(?!\S)", "—"),
    (r"(?m)^-(?=\S)", "— "),
    (r"(?<!\d)–|–(?!\d)", "—"),
]
# end of tokens elicited by claude

def revert(src, prd, start):
    source, prediction = "".join(src), "".join(prd)
    if source.translate(STYLE) == prediction.translate(STYLE):
        return True
    if any(source.count(c) != prediction.count(c) for c in INVISIBLE):
        return True
    if not prd and any(t.isdigit() for t in src):
        return True


def fix(source, prediction):
    text = normalize(source)
    token_matches = list(TOKEN.finditer(text))
    words = [m.group() for m in token_matches]
    pieces = [text[(token_matches[k - 1].end() if k else 0):m.end()] for k, m in enumerate(token_matches)]
    out, i = [], 0
    
    for s_idx, e_idx, edit in sorted(extract_edits(words, TOKEN.findall(normalize(prediction)))):
        out += pieces[i:s_idx]
        start = s_idx == 0 or words[s_idx - 1] in ".!?…" or (s_idx < len(pieces) and "\n" in pieces[s_idx])
        
        if revert(tuple(words[s_idx:e_idx]), edit, start):
            out += pieces[s_idx:e_idx]
        else:
            new = "".join(" " + t for t in edit)
            new = re.match(r"\s*", pieces[s_idx]).group() + new.lstrip() if s_idx < e_idx and pieces[s_idx][0].isspace() else new
            out.append(new + " " if not new.strip() or new[-1].isalnum() else new)
        i = e_idx
    out += pieces[i:]
    out = "".join(out)
    
    for pattern, repl in FORCE:
        out = re.sub(pattern, repl, out)
    return out