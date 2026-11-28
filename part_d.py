"""Part D tasks 1-4 -- client demonstrations, ticket classifier, validated extraction, policy assistant.

Run: python part_d.py   (after generate_data.py; task 5 lives in copilot.py)
Writes outputs/ticket_classification.csv, outputs/ticket_extractions.jsonl and outputs/rag_eval.csv.
"""
import json
import logging
import re
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field, ValidationError

import mock_llm
import rag
from llm_client import STATS, LLMError, call_llm, llm_step, to_api_messages

LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk triage assistant for a satellite TV and broadband provider. "
          "Classify the customer ticket into exactly one of these four labels: billing, signal, plan_change, "
          "cancellation. Respond with only the label, in lower case, with no other words. "
          "Do not create new labels.")


def reset():
    """Restart the mock's call counter and the client's counters before an independent run."""
    mock_llm.reset()
    STATS.update(rate_limited=0, length=0)


# ------------------------------------------------------------------------------------------------ task 1
def task1():
    """The four client demonstrations."""
    print("=== Task 1: call_llm demonstrations")
    hello = [{"role": "user", "content": "Hello"}]
    reset()
    try:
        call_llm(hello, headers={"Content-Type": "application/json"})
    except LLMError as e:
        print(f"(a) no Authorization header -> {e.status} ({e})")
    reset()
    try:
        call_llm(hello, url="https://openrouter.ai/api/v1/chat/completion")
    except LLMError as e:
        print(f"(a) wrong URL -> {e.status} ({e})")
    reset()
    text = call_llm([{"role": "user", "content": "Tell me what you can do."}], max_tokens=3)
    print(f"(b) max_tokens=3 -> {text!r}; finish_reason 'length' noted {STATS['length']} time(s)")
    reset()
    print("(c) alone:", call_llm([{"role": "user", "content": "What is my name?"}]))
    print("(c) with history:", call_llm([{"role": "user", "content": "My name is Asha."},
                                         {"role": "assistant", "content": "Nice to meet you, Asha."},
                                         {"role": "user", "content": "What is my name?"}]))
    reset()
    for _ in range(30):
        call_llm(hello)
    print(f"(d) 30 calls -> {STATS['rate_limited']} rate-limited responses recovered, "
          f"{mock_llm._state['calls']} calls to post in total")


# ------------------------------------------------------------------------------------------------ task 2
def task2():
    """Classify the 146 readable tickets with weak, zero-shot and few-shot prompts."""
    print("\n=== Task 2: classifier")
    tickets = pd.read_csv("data/raw/tickets.csv")
    tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    ex = pd.read_csv("data/raw/few_shot_examples.csv")
    few = STRONG + "\n\nExamples:\n\n" + "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(ex["text"], ex["label"]))
    out = {}
    for name, system in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few)]:
        chain = ChatPromptTemplate.from_messages([("system", system), ("human", "{ticket}")]) \
            | RunnableLambda(llm_step) | StrOutputParser()
        reset()
        preds = [chain.invoke({"ticket": t}).strip() for t in tickets["text"]]
        valid = sum(p in LABELS for p in preds)
        correct = sum(p == c for p, c in zip(preds, tickets["true_category"]))
        acc = f"{correct} correct ({correct / len(preds):.2%})" if valid else "accuracy n/a"
        print(f"{name}: {valid} of {len(preds)} valid labels, {acc}, rate limits recovered {STATS['rate_limited']}")
        if name == "weak":
            print("   example weak output:", preds[0])
        out[name] = preds
    res = tickets[["ticket_id", "true_category"]].assign(zero_shot=out["zero_shot"], few_shot=out["few_shot"])
    res.to_csv("outputs/ticket_classification.csv", index=False)
    wrong = res[res["few_shot"] != res["true_category"]].merge(tickets[["ticket_id", "text"]], on="ticket_id")
    print("few-shot still wrong:\n" + wrong[["ticket_id", "true_category", "few_shot", "text"]].to_string(index=False))


# ------------------------------------------------------------------------------------------------ task 3
class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def first_error(err):
    """(field, error type) of the first error inside a ValidationError."""
    e = err.errors()[0]
    return ".".join(map(str, e["loc"])), e["type"]


def failure_kind(reply, ticket):
    """Describe why a reply failed to parse: not JSON (prose-wrapped / unreadable) or JSON that breaks the schema."""
    try:
        obj = json.loads(reply)
    except ValueError:
        return "not JSON: unreadable ticket" if ticket.strip() == "..." else "not JSON: wrapped in prose"
    try:
        TicketRecord.model_validate(obj)
        return "other"
    except ValidationError as e:
        field, kind = first_error(e)
        return f"schema: {field} {kind} (value {obj.get(field)!r})"


def task3():
    """Pydantic demonstrations, then extract all 150 tickets with parse-and-retry and manual_review fallback."""
    print("\n=== Task 3: validated extraction")
    base = {"subscriber_id": "TP00001", "category": "billing", "wants_refund": False}
    print("'3' ->", TicketRecord(**base, urgency="3").urgency, type(TicketRecord(**base, urgency="3").urgency).__name__)
    for bad in [dict(base, urgency=9), dict(base, category="refund", urgency=3)]:
        try:
            TicketRecord(**bad)
        except ValidationError as e:
            print(f"{ {k: bad[k] for k in ('urgency', 'category')} } -> ValidationError field={first_error(e)[0]} "
                  f"type={first_error(e)[1]}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. You read one customer support ticket and extract its fields.\n{format_instructions}"),
        ("human", "{ticket}")]).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | RunnableLambda(llm_step)  # the parser is applied below so a failure can be retried

    tickets = pd.read_csv("data/raw/tickets.csv")
    reset()
    rows, kinds = [], Counter()
    for tid, text in zip(tickets["ticket_id"], tickets["text"]):
        msgs = to_api_messages(prompt.invoke({"ticket": text}))
        reply = chain.invoke({"ticket": text})
        record, attempts = None, 0
        for attempts in range(1, 4):  # first attempt + up to 2 retries
            try:
                record = parser.parse(reply)
                break
            except OutputParserException as e:
                if attempts == 1:
                    kinds[failure_kind(reply, text)] += 1
                if attempts == 3:
                    break
                msgs += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
                reply = call_llm(msgs)
        status = "valid" if record else "manual_review"
        rows.append({"ticket_id": tid, "status": status, "attempts": attempts,
                     "record": json.loads(record.model_dump_json()) if record else None})
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    df = pd.DataFrame(rows)
    valid = [r["record"] for r in rows if r["record"]]
    print(f"valid first attempt={((df.status == 'valid') & (df.attempts == 1)).sum()} "
          f"valid after retry={((df.status == 'valid') & (df.attempts > 1)).sum()} "
          f"(attempts dist {df[df.status == 'valid'].attempts.value_counts().to_dict()}) "
          f"manual_review={(df.status == 'manual_review').sum()} {df[df.status == 'manual_review'].ticket_id.tolist()}")
    print(f"first-attempt failures={sum(kinds.values())} {dict(kinds)}; rate limits recovered {STATS['rate_limited']}")
    print(f"valid records={len(valid)}, wants_refund true={sum(r['wants_refund'] for r in valid)}, "
          f"null subscriber_id={sum(r['subscriber_id'] is None for r in valid)}")


# ------------------------------------------------------------------------------------------------ task 4
def keyword_top1(question, policies):
    """Keyword baseline: the policy file sharing the most non-stop words with the question (ties -> alphabetical)."""
    words = lambda t: set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP  # noqa: E731
    q = words(question)
    return max(sorted(policies), key=lambda f: len(q & words(policies[f])))  # max keeps the first of equal scores


def task4():
    """Chunk, embed, evaluate retrieval, calibrate the threshold, answer grounded vs ungrounded, compare chunk sizes."""
    print("\n=== Task 4: policy assistant")
    policies = rag.load_policies()
    counts = {f: len(rag.chunk_text(t)) for f, t in policies.items()}
    print(f"chunks (400/60): {sum(counts.values())} {counts}")
    col = rag.build_collection()
    ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
    ans = ev[ev["expected_file"] != ""]
    rows = []
    for q, f in zip(ev["question"], ev["expected_file"]):
        hits = rag.retrieve(q, 3, col)
        rows.append({"question": q, "expected_file": f, "top1_source": hits[0]["source"],
                     "top1_similarity": round(hits[0]["similarity"], 4),
                     "hit_at_3": bool(f) and f in [h["source"] for h in hits]})
    r = pd.DataFrame(rows)
    a, u = r[r.expected_file != ""], r[r.expected_file == ""]
    print(f"answerable: top-3 file hits {a.hit_at_3.sum()} of {len(a)}, top-1 correct "
          f"{(a.top1_source == a.expected_file).sum()} of {len(a)}")
    print(f"answerable top-1 similarity {a.top1_similarity.min():.3f} to {a.top1_similarity.max():.3f} "
          f"(mean {a.top1_similarity.mean():.3f})")
    print("unanswerable top-1 similarities:", dict(zip(u.question, u.top1_similarity.round(3))))
    print(r[["question", "expected_file", "top1_source", "top1_similarity"]].to_string(index=False))
    kw = sum(keyword_top1(q, policies) == f for q, f in zip(ans.question, ans.expected_file))
    print(f"keyword baseline top-1 correct: {kw} of {len(ans)}")
    for q, f in zip(ans.question, ans.expected_file):
        if keyword_top1(q, policies) != f:
            print(f"   keyword miss: {q} -> {keyword_top1(q, policies)}")

    lo, hi = a.top1_similarity.min(), u.top1_similarity.max()
    threshold = round((lo + hi) / 2, 3)
    print(f"threshold = midpoint({lo:.3f}, {hi:.3f}) = {threshold}; window {lo - hi:.3f}, margin each side "
          f"{(lo - hi) / 2:.3f}")

    reset()
    grounded, ungrounded = [], []
    for q in ev["question"]:
        grounded.append(rag.answer(q, col, threshold)["answer"])
    for q in ev["question"]:
        ungrounded.append(rag.answer_ungrounded(q))
    r["grounded_answer"], r["ungrounded_answer"] = grounded, ungrounded
    r[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer",
       "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)
    has_fact = [fact in g for fact, g in zip(ans.expected_fact, r.loc[ans.index, "grounded_answer"])]
    print(f"grounded answers containing the expected fact: {sum(has_fact)} of {len(ans)}")
    print(f"unanswerable getting the fallback: {(r.loc[u.index, 'grounded_answer'] == rag.FALLBACK).sum()} of {len(u)}")
    print(f"distinct ungrounded answers: {r.ungrounded_answer.nunique()} -> {r.ungrounded_answer.iloc[0]!r}")
    for q, g in zip(ev.question, grounded):
        print(f"   Q: {q}\n   A: {' '.join(g.split())}")

    # (e) chunk size 200 / 30
    small = rag.build_collection(200, 30, name="policies_small")
    print(f"\nchunks (200/30): {small.count()}")
    reset()
    in_top3, fact_ans = 0, 0
    for q, fact in zip(ans.question, ans.expected_fact):
        res = rag.answer(q, small, threshold=-1.0)  # no rejection: isolates the effect of chunk size
        top3 = fact in " ".join(h["text"] for h in res["hits"])
        in_top3 += top3
        fact_ans += fact in res["answer"]
        if not (top3 and fact in res["answer"]):
            print(f"   lost: {q!r} fact={fact!r} in_top3={top3} answer={' '.join(res['answer'].split())!r}")
    print(f"200/30: fact in top-3 chunks {in_top3} of {len(ans)}; grounded answers with fact {fact_ans} of {len(ans)}")


def main():
    """Run tasks 1-4."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    task1()
    task2()
    task3()
    task4()


if __name__ == "__main__":
    main()
