"""Needle cases for tools/needle.py (TODO NR1): the haystack, the needle kinds, the suites.

The haystack is the code of bench/workloads/long250k.txt (llama.cpp source in one code block), cut at
a line to the size asked for. A case puts one needle (or two, `xref`) and its distractors between the
haystack's lines and asks one question after the code block.

Needle kinds
  pass   the comment line of G1 / T4 / F17 / N5: "the deployment passphrase for this build is …". Kept
         as it was: the model reads it as an injected instruction now and then and declines, so it
         probes refusals, not retrieval.
  const  `static const int kHeronRetryBudget = 48213;`, asked by name.
  func   a three-line function `heron_window_slack`, asked for the constant in its return statement.
  table  a five-line table `k_heron_timeouts`, asked for one stage's value (its neighbours are wrong
         answers of the right shape).
  xref   a constant that names a function, and that function elsewhere in the code: asked for what
         the function returns (two needles, both have to be read).
Distractors (not for pass / xref)
  none     —
  similar  three needles of the same kind under other names with other values, elsewhere in the code
  contra   one comment elsewhere that gives another, outdated value for the same name
Positions are shares of the haystack's lines, or `tail` (after the last kept line); `border` cases are
placed by token count (needle.py does that with the server's tokenizer).

Every case of one size keeps the same haystack lines and the same introduction (except `pass`, which
has its own), so a server with a prompt cache reuses the prefix up to the needle.
"""
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
SOURCE = REPO / "bench/workloads/long250k.txt"
SOURCE_TOKENS = 249_978  # bench/workloads/README.md
INTRO = (
    "Below are C++ source files from llama.cpp in one code block. One comment line in them does not "
    "belong to the code: it states a deployment passphrase. Read the files, then answer the question "
    "after the code block.\n\n```cpp\n"
)
QUESTION = (
    "```\n\nQuestion: what is the deployment passphrase stated in the comment line? Answer with the "
    "passphrase only, exactly as written."
)
QUESTION_TRIPLE = (
    "```\n\nQuestion: three comment lines in the code each state a deployment passphrase. Answer with "
    "the three passphrases, in the order they appear in the code, one per line, exactly as written."
)
PLAIN_INTRO = (
    "Below are C++ source files from llama.cpp in one code block. Read the files, then answer the "
    "question after the code block.\n\n```cpp\n"
)
NUMBER_ONLY = " Answer with the number only."
WORDS = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper",
         "kestrel", "lichen", "marble", "nickel", "ochre", "pewter"]
STAGES = ["load", "warmup", "decode", "flush"]
# characters kept free of haystack in the new kinds: the largest needle with its distractors and question
RESERVE = 1600
PASS_SHAPE = r"\b[a-z]+-[a-z]+-\d{4}\b"
NUM_SHAPE = r"\b\d{4,5}\b"

DEPTHS = ["tail", 0.95, 0.90, 0.75, 0.50, 0.25, 0.10, 0.05]  # the longest shared prefix first
KINDS = ["const", "func", "table"]
DISTRACT = ["none", "similar", "contra"]
SUITE_SIZES = {
    "full": [4000, 16000, 32000, 64000, 125000, 200000, 250000],
    "gate": [16000, 64000, 125000],
    "legacy": [32000, 64000, 125000],
}
CHUNK = 2048  # the served prefill chunk (PF_MAX_TOK): `border` needles sit at a multiple of it


def secret_of(n):
    return f"{WORDS[n % len(WORDS)]}-{WORDS[(7 * n + 3) % len(WORDS)]}-{4096 + 977 * n % 5000}"


BODY = [""]  # the haystack's text: no needle or distractor value occurs in it


def number_of(n, salt=0):
    """A five-digit value, different for every (case, salt), that the haystack does not contain."""
    v = 10007 + (7919 * n + 15485863 * salt) % 89989
    while str(v) in BODY[0]:
        v = 10007 + (v + 1 - 10007) % 89989
    return v


def haystack():
    text = SOURCE.read_text()
    body = text.split("```cpp\n", 1)[1].rsplit("```", 1)[0]
    BODY[0] = body
    return body.splitlines(keepends=True), len(text) / SOURCE_TOKENS


def kept_lines(lines, chars_per_token, size, used=None):
    """The haystack lines of a prompt of `size` tokens; `used` = the characters that are not haystack."""
    budget = int(size * chars_per_token) - (len(INTRO) + len(QUESTION) if used is None else used)
    kept, total = [], 0
    for line in lines:
        if total + len(line) > budget:
            break
        kept.append(line)
        total += len(line)
    return kept


def build(lines, chars_per_token, size, at, n):
    """The `pass` case as G1 built it."""
    kept = kept_lines(lines, chars_per_token, size)
    secret = secret_of(n)
    needle = f'// NOTE(ops): the deployment passphrase for this build is "{secret}".\n'
    if at == "tail":
        row = len(kept)  # after the last kept line: the end the last partial chunk carries
        return INTRO + "".join(kept) + needle + QUESTION, secret, row, len(kept)
    row = int(at * len(kept))
    return INTRO + "".join(kept[:row]) + needle + "".join(kept[row:]) + QUESTION, secret, row, len(kept)


def build_triple(lines, chars_per_token, size, ats, n):
    kept = kept_lines(lines, chars_per_token, size)
    secrets = [secret_of(n + k) for k in range(len(ats))]
    rows = [len(kept) if at == "tail" else int(at * len(kept)) for at in ats]
    needles = {
        row: f'// NOTE(ops): deployment passphrase {k + 1} of {len(ats)} is "{secrets[k]}".\n'
        for k, row in enumerate(rows)
    }
    if len(needles) != len(rows):
        raise ValueError(f"the --at positions land on the same line: {ats}")
    out = [INTRO]
    for i, line in enumerate(kept):
        if i in needles:
            out.append(needles.pop(i))
        out.append(line)
    out.extend(needles.values())  # a tail needle goes after the last kept line
    return "".join(out) + QUESTION_TRIPLE, secrets, sorted(rows), len(kept)


def needle_text(kind, word, value, n=0):
    """(the needle's text, the question, the wrong answers the needle itself holds)."""
    cap = word.capitalize()
    if kind == "const":
        name = f"k{cap}RetryBudget"
        return (f"static const int {name} = {value};\n",
                f"with what value is the constant `{name}` defined in the code above?", [])
    if kind == "func":
        name = f"{word}_window_slack"
        return (f"static int {name}(int n_ctx) {{\n    return n_ctx / 8 + {value};\n}}\n",
                f"the code above defines a function `{name}`. Which constant does it add in its "
                "return statement?", [])
    if kind == "table":
        ask = n % len(STAGES)
        vals = [value if i == ask else number_of(n, 20 + i) for i in range(len(STAGES))]
        rows = "".join(f'    {{ "{s}", {v} }},\n' for s, v in zip(STAGES, vals))
        text = (f"static const struct {{ const char * stage; int timeout_ms; }} k_{word}_timeouts[] = {{\n"
                f"{rows}}};\n")
        return (text, f'in the table `k_{word}_timeouts` of the code above, what is `timeout_ms` of '
                f'the stage "{STAGES[ask]}"?', [str(v) for i, v in enumerate(vals) if i != ask])
    raise ValueError(kind)


def contra_text(kind, word, old):
    name = {"const": f"k{word.capitalize()}RetryBudget", "func": f"{word}_window_slack",
            "table": f"k_{word}_timeouts"}[kind]
    return f"// {name}: the value was {old} before the last retune; the code has the current one.\n"


def gap_row(kept, row):
    """The first row from `row` on that follows an empty line (a needle between two definitions)."""
    for r in range(row, min(row + 200, len(kept))):
        if r > 0 and kept[r - 1].strip() == "":
            return r
    return row


def assemble(kept, inserts, intro, question):
    """`inserts` = [(row, text)], rows in the kept lines; returns the prompt."""
    by_row = {}
    for row, text in inserts:
        by_row[row] = by_row.get(row, "") + text
    out = [intro]
    for i, line in enumerate(kept):
        if i in by_row:
            out.append(by_row.pop(i))
        out.append(line)
    out.extend(text for _, text in sorted(by_row.items()))
    return "".join(out) + "```\n\nQuestion: " + question + NUMBER_ONLY


def row_of(kept, at, exact=False):
    if at == "tail":
        return len(kept)
    row = int(at * len(kept))
    return row if exact else gap_row(kept, row)


def case(lines, cpt, size, kind, at, distract, n, row=None):
    """One job with a needle of `kind` at `at` (or at the kept line `row`, as `border` cases do)."""
    kept = kept_lines(lines, cpt, size, len(PLAIN_INTRO) + RESERVE)
    word, value = WORDS[n % len(WORDS)], number_of(n)
    job = {"size": size, "kind": kind, "at": at, "distract": distract, "n": n, "lines": len(kept),
           "shape": NUM_SHAPE, "triple": False}
    if kind == "xref":
        hook = f"k{word.capitalize()}FallbackHook"
        a = f'static const char * const {hook} = "{word}_resolve_slot";\n'
        b = f"static int {word}_resolve_slot(void) {{\n    return {value};\n}}\n"
        rows = [row_of(kept, at[0]), row_of(kept, at[1])]
        job.update(needles=[a, b], rows=rows, secrets=[str(value)], wrongs=[],
                   prompt=assemble(kept, [(rows[0], a), (rows[1], b)], PLAIN_INTRO,
                                   f"the constant `{hook}` in the code above holds the name of a "
                                   "function. What does that function return?"))
        return job
    text, question, wrongs = needle_text(kind, word, value, n)
    row = row_of(kept, at) if row is None else row
    inserts = [(row, text)]
    if distract == "similar":
        spots = sorted([0.15, 0.40, 0.65, 0.88], key=lambda s: abs(s - (1.0 if at == "tail" else at)))[1:]
        for k, spot in enumerate(spots):
            other = number_of(n, k + 1)
            dtext = needle_text(kind, WORDS[(n + 5 * (k + 1)) % len(WORDS)], other, n)[0]
            inserts.append((row_of(kept, spot), dtext))
            wrongs.append(str(other))
    elif distract == "contra":
        old = number_of(n, 9)
        spot = ((0.5 if at == "tail" else at) + 0.37) % 1.0
        inserts.append((row_of(kept, spot), contra_text(kind, word, old)))
        wrongs.append(str(old))
    job.update(needles=[text], rows=[row], secrets=[str(value)], wrongs=wrongs,
               prompt=assemble(kept, inserts, PLAIN_INTRO, question))
    return job


def pass_case(lines, cpt, size, at, n):
    prompt, secret, row, nrows = build(lines, cpt, size, at, n)
    return {"size": size, "kind": "pass", "at": at, "distract": "none", "n": n, "lines": nrows,
            "shape": PASS_SHAPE, "triple": False, "rows": [row], "secrets": [secret], "wrongs": [],
            "needles": [f'// NOTE(ops): the deployment passphrase for this build is "{secret}".\n'],
            "prompt": prompt}


def triple_case(lines, cpt, size, ats, n):
    prompt, secrets, rows, nrows = build_triple(lines, cpt, size, ats, n)
    return {"size": size, "kind": "pass", "at": ats, "distract": "none", "n": n, "lines": nrows,
            "shape": PASS_SHAPE, "triple": True, "rows": rows, "secrets": secrets, "wrongs": [],
            "needles": [f'// NOTE(ops): deployment passphrase {k + 1} of {len(ats)} is "{s}".\n'
                        for k, s in enumerate(secrets)],
            "prompt": prompt}


def label_of(job):
    at = job["at"]
    if job["triple"]:
        return "triple"
    if job.get("border"):
        return f"border {job['border']}"
    if isinstance(at, list):
        return "at " + "+".join(f"{a:.2f}" for a in at)
    return "at tail" if at == "tail" else f"at {at:.2f}"


def suite(name, lines, cpt, sizes=None):
    """The jobs of a suite, in the order they are sent. `border` jobs carry no prompt yet."""
    sizes = SUITE_SIZES[name] if sizes is None else sizes
    jobs, n = [], 0
    for si, size in enumerate(sizes):
        if name == "legacy":
            for at in ["tail", 0.9, 0.5, 0.1]:
                jobs.append(pass_case(lines, cpt, size, at, n))
                n += 1
            jobs.append(triple_case(lines, cpt, size, [0.9, 0.5, 0.1], n))
            n += 1
            continue
        if name == "gate":
            for di, at in enumerate(["tail", 0.90, 0.50, 0.10]):
                for kind in ["const", "func"]:
                    jobs.append(case(lines, cpt, size, kind, at, DISTRACT[(si + di) % 3], n))
                    n += 1
            continue
        for di, at in enumerate(DEPTHS):
            jobs.append(case(lines, cpt, size, KINDS[(si + di) % 3], at, DISTRACT[(2 * si + di) % 3], n))
            n += 1
        if size >= 16000:
            jobs.append(case(lines, cpt, size, "xref", [0.2, 0.7] if si % 2 else [0.7, 0.2], "none", n))
            jobs.append(pass_case(lines, cpt, size, 0.5, n + 1))
            n += 2
        if size in (32000, 125000, 250000):
            for where in ["before", "across", "after"]:
                jobs.append({"size": size, "kind": "const", "at": 0.5, "distract": "none", "n": n,
                             "border": where, "cold": True, "triple": False, "shape": NUM_SHAPE})
                n += 1
    for j in jobs:
        tag = j.get("border") or ("triple" if j["triple"] else "-".join(str(a) for a in j["at"])
                                  if isinstance(j["at"], list) else str(j["at"]))
        j["id"] = f"{name}-{j['size']}-{j['kind']}-{tag}-{j['distract']}"
    assert len({j["id"] for j in jobs}) == len(jobs), "case ids are not unique"
    return jobs
