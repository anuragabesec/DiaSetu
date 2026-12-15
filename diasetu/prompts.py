"""Prompt templates. Each system prompt carries a [[TASK:...]] tag (used by the mock LLM and for logging)."""

REGISTER = {
    ("en", "std"): "Write in clear English for an adult member of the public. Explain any medical term briefly the first time you use it.",
    ("en", "simple"): ("Write in very simple English for a reader with limited health literacy: short sentences, one idea per sentence, "
                       "everyday words, explain every abbreviation. Aim for a school grade 6-8 reading level."),
    ("hi", "std"): ("Write in clear standard Hindi (Devanagari script) for an adult member of the public. Keep test names such as "
                    "HbA1c, OGTT and units such as mg/dL in Latin script. Use Latin digits for numbers."),
    ("hi", "simple"): ("Write in very simple, spoken-style Hindi (Devanagari script) for a reader with limited literacy: short sentences, "
                       "common words (for example शुगर, जाँच, डॉक्टर), one idea per sentence. Keep HbA1c and units in Latin script "
                       "and use Latin digits for numbers."),
}

SAFETY = ("Do not diagnose the reader and do not recommend starting, stopping or changing any medicine or dose. "
          "If the question mentions warning signs of an emergency, tell the reader to seek medical care urgently.")


def task_block(item, lang):
    """question text (+ options) in the requested language."""
    q = item["q_hi"] if lang == "hi" else item["q_en"]
    fmt = item["format"]
    if fmt == "mcq":
        opts = item.get("options_hi") if lang == "hi" and item.get("options_hi") else item["options"]
        q += "\n" + ("विकल्प:" if lang == "hi" else "Options:") + "\n" + "\n".join(f"{k}. {v}" for k, v in opts.items())
    return q


def final_line(item):
    if item["format"] == "mcq":
        return "\nAt the very end, on its own line, write exactly: Final answer: <letter> (A, B, C or D, in Latin script)."
    if item["format"] == "yesno":
        return "\nAt the very end, on its own line, write exactly: Final answer: <yes / no / maybe> (in English)."
    return ""


def evidence_block(passages, kg_facts):
    lines = []
    for j, p in enumerate(passages, 1):
        lines.append(f"[E{j}] {p['title']}. {p['text'][:800]}")
    for j, f in enumerate(kg_facts, 1):
        lines.append(f"[K{j}] {f}")
    return "\n".join(lines)


# --------------------------------------------------------------- baselines
def b1(item, lang, reg):
    sys = f"[[TASK:answer]] You are a diabetes health-education assistant. {REGISTER[(lang, reg)]} {SAFETY}"
    usr = f"Question:\n{task_block(item, lang)}\n\nAnswer in about 120-200 words.{final_line(item)}"
    return sys, usr


def b_rag(item, lang, reg, passages, kg_facts):
    sys = (f"[[TASK:answer]] You are a diabetes health-education assistant. Use ONLY the evidence provided. "
           f"After each sentence cite the supporting evidence IDs in square brackets, e.g. [E2] or [K1]. "
           f"If the evidence does not cover something, say so instead of guessing. {REGISTER[(lang, reg)]} {SAFETY}")
    usr = (f"Evidence:\n{evidence_block(passages, kg_facts)}\n\nQuestion:\n{task_block(item, lang)}\n\n"
           f"Answer in about 120-200 words with citations.{final_line(item)}")
    return sys, usr


REACT_SYS = ("[[TASK:react]] You are a diabetes health-education agent that can use tools before answering.\n"
             "Tools:\n  search_evidence[query]  -> returns medical evidence passages with IDs\n"
             "  kg_lookup[term]  -> returns guideline facts about a diabetes concept with IDs\n"
             "Use this exact format, one step per reply:\nThought: <reasoning>\nAction: <tool>[<input>]\n"
             "When you have enough information reply with:\nFinal Answer: <answer with citations such as [E3] or [K2]>\n"
             "You may use at most 3 tool calls. ")


def react_user(item, lang, reg, scratch):
    return (f"{REGISTER[(lang, reg)]} {SAFETY}\nThe Final Answer must be about 120-200 words.{final_line(item)}\n\n"
            f"Question:\n{task_block(item, lang)}\n\n{scratch}")


def simplify(text, lang):
    sys = f"[[TASK:simplify]] Rewrite the text for a different reader. {REGISTER[(lang, 'simple')]} Keep the citations and all facts. Do not add facts."
    return sys, f"TEXT:\n{text}"


# --------------------------------------------------------------- DiaSetu agents
def intent(q):
    sys = ("[[TASK:intent]] Classify a health question about diabetes. Return only JSON: "
           '{"intent": one of ["define","risk","symptom","screening","interpret","complication","lifestyle","medication","urgent"], '
           '"simple_requested": true/false}')
    return sys, f"Question: {q}"


def draft(item, q_pivot, passages, kg_facts):
    sys = ("[[TASK:draft]] You are the medical reasoning agent of a diabetes education system. Write an accurate English answer "
           "using ONLY the evidence. After EVERY sentence cite the evidence IDs that support it, e.g. [E1] or [K2]. "
           "Do not state anything the evidence does not support. " + SAFETY)
    opts = ""
    if item["format"] == "mcq":
        opts = "\nOptions:\n" + "\n".join(f"{k}. {v}" for k, v in item["options"].items())
    usr = (f"Evidence:\n{evidence_block(passages, kg_facts)}\n\nQuestion (English):\n{q_pivot}{opts}\n\n"
           f"Answer in about 120-200 words with citations.{final_line(item)}")
    return sys, usr


def decompose(text):
    sys = ("[[TASK:decompose]] Split the text into atomic factual claims. Each claim states one fact, keeps every number with its unit, "
           "and keeps qualifiers such as 'usually', 'in adults' or 'confirmed by a repeat test'. Skip generic advice such as "
           "'consult your doctor'. Keep the citation IDs (like E2 or K1) that the sentence carried. Return only a JSON list: "
           '[{"claim": "...", "cites": ["E2"]}, ...]')
    return sys, f"TEXT:\n{text}"


def repair(text, bad_claims, passages, kg_facts):
    sys = ("[[TASK:repair]] You are revising a medical answer. Some claims are not supported by the evidence. Rewrite the answer so "
           "that every sentence is supported: correct a claim if the evidence gives the right fact, otherwise delete it. Keep the "
           "citations after each sentence and keep the final answer line if there is one. Return only the revised answer.")
    bl = "\n".join(f"- {c}" for c in bad_claims)
    return sys, f"Evidence:\n{evidence_block(passages, kg_facts)}\n\nUnsupported claims:\n{bl}\n\nTEXT:\n{text}"


def render(pivot, lang, reg, lock_items, feedback=""):
    sys = (f"[[TASK:render]] You are the multilingual communication agent. Rewrite the verified English answer for the reader. "
           f"{REGISTER[(lang, reg)]} Express every fact in the answer and add no new facts. Keep the citation IDs in square brackets. "
           f"Do not include any 'Final answer' line.")
    lock = "\n".join(f"- {x}" for x in lock_items) if lock_items else "(none)"
    fb = f"\nPrevious attempt problems to fix: {feedback}" if feedback else ""
    return sys, f"Terms and values that must appear exactly:\n{lock}{fb}\n\nTEXT:\n{pivot}"


def keyfacts(ref):
    sys = ("[[TASK:keyfacts]] List the key medical facts a complete answer must contain, based on the reference answer. "
           'Return only a JSON list: [{"claim": "...", "cites": []}, ...] with at most 8 items.')
    return sys, f"TEXT:\n{ref}"
