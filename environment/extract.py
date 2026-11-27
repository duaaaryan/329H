import re   
import ast
import html
html_text = """
<p>Consider an operation which has to display the count as soon as the count gets incremented. ie., as soon as 
<strong>CounterThread</strong> increments the value <strong>DisplayThread</strong> needs to display the recently updated value.
</p>\n\n<pre><code>int i = 0 ;\n</code></pre>\n\n<p>Output  </p>\n\n
<pre><code>CounterThread -&gt; i = 1  \nDisplayThread -&gt; i = 1  \nCounterThread -&gt; i = 2  \nCounterThread -&gt; i = 3  \nCounterThread -&gt; i = 4  \nDisplayThread -&gt; i = 4\n</code>
</pre>\n\n<p>Here 
<strong>CounterThread</strong> gets the lock frequently and updates the value before <strong>DisplayThread</strong> displays it. Here exists a Race condition. Race Condition can be solved by using Synchronzation.
<code></code>
</p>\n
"""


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
    parsed = re.findall(r"<code>(.*?)</code>", html_text, re.DOTALL)
    parsed = [p.strip() for p in parsed if p.strip()]
    result = "\n".join(parsed)
    result = html.unescape(result)
    return result

def python_score(text):
    return sum(bool(p.search(text)) for p in PY_RE)



def strip_tests(answer):
    # Remove assert statements:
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
    return re.sub(r'<code>\s*</code>', '', answer)

def format_answer(answer):
    cleaned_answer = html.unescape(answer.strip())
    empty_code_xmls_removed = replace_empty_code_xmls(cleaned_answer)
    stripped_answer = "".join(empty_code_xmls_removed.replace("<pre><code>", "```python\n").replace("</code></pre>", "\n```").replace("<code>", "```").replace("</code>", "```").replace("<pre>", "").replace("</pre>", ""))
    return stripped_answer

# The reward model always reads a question and an answer in this one layout: when it is trained on Stack Overflow
# pairs and when it scores a student's reply to an MBPP prompt.
RM_TEMPLATE = "Question: {question}\n\nAnswer: {answer}"

def format_rm_input(question, answer):
    return RM_TEMPLATE.format(question=question.strip(), answer=answer.strip())

# if __name__ == "__main__":
#     print(format_answer(html_text))