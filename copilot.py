"""copilot.py -- Part D task 5: the Retention Copilot.

Run: python copilot.py   (after part_a.py, part_b.py, part_c.py)
For each subscriber in outputs/retention_priority.csv: facts from SQLite, re-score with the saved model,
segment from Part C, policy chunks from the Chroma store, one validated JSON brief from the model.
Writes outputs/retention_briefs.jsonl.
"""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
import rag
from features import build_table
from llm_client import STATS, call_llm

DB = "data/tataplay.db"
POLICY_FILES = set(rag.load_policies())
OFFERS = {"setup": "Offer an auto-renew setup call and a 7 day grace extension.",
          "loyalty": "Offer a loyalty discount of 15 percent on the next three recharges.",
          "addon": "Offer a free add-on pack for 2 months.",
          "none": "No retention offer applies; keep monitoring the account."}


class RetentionBrief(BaseModel):
    """One retention recommendation for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM = ("RETENTION BRIEF. You write a short retention brief for one subscriber for the retention desk. "
          "Reply with one JSON object only, with no other text. Use only the policy context below to choose the "
          "recommended action and name the policy file it comes from.\n" + PARSER.get_format_instructions())
_STATE = {}


def risk_band(p):
    """High at 0.40 or more, Medium at 0.20 or more, otherwise Low."""
    return "High" if p >= 0.40 else "Medium" if p >= 0.20 else "Low"


def expected_offer(band, tenure, n_failed):
    """The rule from retention_offers_policy.txt, used to verify every brief."""
    if band != "High":
        return OFFERS["none"]
    if n_failed >= 3:
        return OFFERS["setup"]
    return OFFERS["loyalty"] if tenure >= 12 else OFFERS["addon"]


def _load():
    """Load the model, priority list, segments and policy store once."""
    if not _STATE:
        _STATE["model"] = joblib.load("outputs/churn_model.joblib")
        _STATE["prio"] = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
        _STATE["seg"] = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
        _STATE["col"] = rag.build_collection()
    return _STATE


def read_facts(conn, sid):
    """tenure_months and n_failed_6m with SQL, plus the full feature row built by the Part B feature function."""
    tenure, n_failed = conn.execute(
        """SELECT s.tenure_months, COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0)
           FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id
           WHERE s.subscriber_id = ? GROUP BY s.subscriber_id""", (sid,)).fetchone()
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(sid,))
    row = build_table(subs, rech)
    assert int(row["n_failed_6m"].iloc[0]) == n_failed
    return int(tenure), int(n_failed), row


def check(brief, sid, band):
    """Consistency checks on a schema-valid brief; raises ValueError with a readable reason."""
    problems = []
    if brief.subscriber_id != sid:
        problems.append(f"subscriber_id must be {sid}")
    if brief.risk_band != band:
        problems.append(f"risk_band must be {band}")
    if brief.policy_source not in POLICY_FILES:
        problems.append(f"policy_source must be one of {sorted(POLICY_FILES)}")
    if problems:
        raise ValueError("; ".join(problems))


def build_brief(subscriber_id):
    """Build, validate and return the retention brief record for one subscriber in the priority list."""
    st = _load()
    with sqlite3.connect(DB) as conn:
        tenure, n_failed, row = read_facts(conn, subscriber_id)
    p_file = float(st["prio"].loc[subscriber_id, "churn_probability"])
    p_new = float(st["model"].predict_proba(row)[0, 1])
    assert round(p_file, 4) == round(p_new, 4), (subscriber_id, p_file, p_new)
    band = risk_band(p_file)
    segment = st["seg"].loc[subscriber_id]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = rag.retrieve(query, 3, st["col"])
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": n_failed, "segment": segment}
    user = ("FACTS:\n" + "\n".join(f"{k}: {v}" for k, v in facts.items())
            + "\n\nPOLICY CONTEXT:\n" + rag.format_context(hits))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    reply, brief, attempts = call_llm(msgs), None, 0
    for attempts in range(1, 4):  # first attempt + up to 2 retries, as in task 3
        try:
            brief = PARSER.parse(reply)
            check(brief, subscriber_id, band)
            break
        except (OutputParserException, ValueError) as e:
            brief = None
            if attempts == 3:
                break
            msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
            reply = call_llm(msgs)
    return {"facts": facts, "churn_probability": round(p_file, 4), "rescored_probability": round(p_new, 4),
            "retrieved_sources": [h["source"] for h in hits], "status": "valid" if brief else "manual_review",
            "attempts": attempts, "brief": brief.model_dump() if brief else None}


def main():
    """Write one brief per priority subscriber and print the README summary."""
    mock_llm.reset()
    STATS.update(rate_limited=0, length=0)
    ids = _load()["prio"].index.tolist()
    out = [build_brief(sid) for sid in ids]
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/retention_briefs.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    rule_ok = 0
    print("subscriber | prob | band | tenure | failed | segment | action | source")
    for r in out:
        fa, b = r["facts"], r["brief"]
        ok = b is not None and b["recommended_action"] == expected_offer(fa["risk_band"], fa["tenure_months"],
                                                                         fa["failed_recharges_6m"]) \
            and b["policy_source"] == "retention_offers_policy.txt"
        rule_ok += ok
        print(f"{fa['subscriber_id']} | {r['churn_probability']:.4f} | {fa['risk_band']} | {fa['tenure_months']} | "
              f"{fa['failed_recharges_6m']} | {fa['segment']} | {b and b['recommended_action']} | "
              f"{b and b['policy_source']} | attempts {r['attempts']}")
    valid = [r for r in out if r["brief"]]
    print(f"valid briefs: {len(valid)} of {len(out)}; follow the offer rule: {rule_ok} of {len(out)}")
    print("per risk_band:", dict(Counter(r["facts"]["risk_band"] for r in out)))
    print("per action:", dict(Counter(r["brief"]["recommended_action"] for r in valid)))
    print(f"rate limits recovered: {STATS['rate_limited']}")
    assert len(valid) == len(out) == rule_ok


if __name__ == "__main__":
    main()
