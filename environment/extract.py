import re   
import ast
import html

PY_STRONG = [
    r"\bpython[23]?\b", 
    r"\bpip3? install\b",
    r"\bconda (install|create)\b",
    r"\.py\b",  # file extension
    r"\b__init__\b", r"\b__name__\b", r"\b__main__\b",
    r"\bdef \w+\s*\(",  # func def.
    r"^\s*from [\w.]+ import \w", # from x import y
    r"^\s*import [\w.]+(\s+as \w+)?\s*$", # import x/import x as y
    r"\belif\b", # elif
    r"\bself\.\w+",
]

PY_LIBS = [
    r"\bnumpy\b", r"\bpandas\b", r"\bmatplotlib\b", r"\bseaborn\b", r"\bscipy\b",
    r"\bsklearn\b", r"\bscikit-learn\b", r"\btensorflow\b", r"\bkeras\b",
    r"\bpytorch\b", r"\btorch\b", r"\bdjango\b", r"\bflask\b", r"\bfastapi\b",
    r"\bjupyter\b", r"\bpytest\b", r"\btkinter\b", r"\bpyqt\d?\b",
    r"\bbs4\b", r"\bbeautifulsoup\b", r"\basyncio\b", r"\bcv2\b",
]

PY_RE = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in PY_STRONG + PY_LIBS]

def extract_code(html_text):
    # Have to clean up stuff like &lt;, &gt; and &quot
    """Pull the code tags out of a post and unescape the HTML."""
    parsed = re.findall(r"<code>(.*?)</code>", html_text, re.DOTALL)
    parsed = [p.strip() for p in parsed if p.strip()]
    result = "\n".join(parsed)
    result = html.unescape(result)
    return result

def python_score(text):
    """How many Python markers show up in a snippet."""
    return sum(bool(p.search(text)) for p in PY_RE)



def strip_tests(answer):
    # Remove assert statements:
    """Drop assert and print calls so the answer is what remains."""
    cleaned = re.sub(
        r'assert\s+.*?\s*==\s*(?:(?!</code>|\n).)*', 
        '', 
        answer, 
        flags=re.DOTALL
    )
    # Remove print statements:
    cleaned = re.sub(
        r'print\((?:[^()]+|\([^()]*\))*\)', 
        '', 
        cleaned
    )
    return cleaned

def replace_empty_code_xmls(answer):
    """Remove code tags that have nothing in them."""
    return re.sub(r'<code>\s*</code>', '', answer)

def format_answer(answer):
    """Turn Stack Overflow code tags into markdown fences."""
    cleaned_answer = html.unescape(answer.strip())
    empty_code_xmls_removed = replace_empty_code_xmls(cleaned_answer)
    stripped_answer = "".join(empty_code_xmls_removed.replace("<pre><code>", "```python\n").replace("</code></pre>", "\n```").replace("<code>", "```").replace("</code>", "```").replace("<pre>", "").replace("</pre>", ""))
    return stripped_answer

# The reward model always reads a question and an answer in this one layout: when it is trained on Stack Overflow
# pairs and when it scores a student's reply to an MBPP prompt.
RM_TEMPLATE = "Question: {question}\n\nAnswer: {answer}"

def format_rm_input(question, answer):
    """Question and answer in the one layout the reward model was trained on."""
    return RM_TEMPLATE.format(question=question.strip(), answer=answer.strip())


# code is in ``` fences. an unclosed one still counts, the reply got cut off
FENCE_RE = re.compile(r"```[ \t]*([\w+#.-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)

def extract_student_code(reply):
    """The Python block from a reply. An unclosed fence still counts."""
    blocks = FENCE_RE.findall(reply)
    # No fence at all -> the whole reply "should" be thecode
    if not blocks:
        return reply.strip()
    # want the python block that has a def. else any python block, else one with no language
    python_blocks = [body for lang, body in blocks if lang.lower() in ("python", "py", "python3")]
    plain_blocks = [body for lang, body in blocks if lang == ""]
    with_def = [body for body in python_blocks if re.search(r"^\s*def \w+\s*\(", body, re.MULTILINE)]
    for found in (with_def, python_blocks, plain_blocks):
        if found:
            return found[0].strip()
    return ""
