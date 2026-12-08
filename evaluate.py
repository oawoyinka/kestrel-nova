"""Run the 15 supplied assessment questions against the local API."""
from __future__ import annotations
import csv
import sys
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
# Expected facts are intentionally explicit and auditable rather than inferred from model confidence.
EXPECTED = {
 1: (True, ["20 working days", "25 working days"], "01_annual_leave_policy#3"),
 2: (True, ["5", "31 March"], "01_annual_leave_policy#5"),
 3: (True, ["more than 2 consecutive working days"], "02_sick_leave_policy#3"),
 4: (True, ["Tuesday", "Thursday"], "03_remote_hybrid_work_policy#1"),
 5: (True, ["21 days"], "04_business_travel_policy#2"),
 6: (True, ["30 days"], "05_expense_reimbursement_policy#2"),
 7: (True, ["24 hours", "IT Support"], "06_it_equipment_security_policy#2"),
 8: (True, ["NGN 400,000"], "07_learning_development_policy#1"),
 9: (True, ["10 working days", "full pay"], "08_parental_leave_policy#2"),
 10: (True, ["5 working days", "Compliance"], "09_gifts_hospitality_policy#2"),
 11: (True, ["NGN 80,000", "line manager and Finance"], "04_business_travel_policy#4;05_expense_reimbursement_policy#3"),
 12: (True, ["NGN 150,000", "basic daily rate"], "07_learning_development_policy#4;01_annual_leave_policy#6"),
 13: (False, [], ""), 14: (False, [], ""), 15: (False, [], ""),
}

def main():
    questions = list(csv.DictReader((ROOT / "data/test_questions.csv").open(encoding="utf-8")))
    rows = []
    for item in questions:
        qid, question = int(item["id"]), item["question"]
        expected_answered, required, _ = EXPECTED[qid]
        try:
            response = requests.post(f"{BASE_URL}/ask", json={"question": question}, timeout=55)
            response.raise_for_status()
            payload = response.json()
            citations = ";".join(f'{c["doc_id"]}#{c["section"]}' for c in payload["citations"])
            if not payload["answered"] and not expected_answered:
                outcome, notes = "correct_refusal", "The supplied policy set does not cover this topic."
            elif not payload["answered"] and expected_answered:
                outcome, notes = "wrong_refusal", "The question is covered by the supplied policy documents, but the assistant refused."
            elif payload["answered"] and not expected_answered:
                outcome, notes = "missed_refusal", "The supplied policy set does not contain the requested information, but the assistant answered."
            else:
                missing = [fact for fact in required if fact.lower() not in payload["answer"].lower()]
                if missing or not payload["citations"]:
                    outcome = "partially_correct" if payload["citations"] else "incorrect"
                    notes = "Missing expected fact(s): " + ", ".join(missing) if missing else "Answered without a citation."
                else:
                    outcome, notes = "correct", ""
            rows.append({"id": qid, "question": question, "answered": str(payload["answered"]).lower(), "answer": payload["answer"], "citations": citations, "outcome": outcome, "notes": notes})
        except Exception as exc:
            rows.append({"id": qid, "question": question, "answered": "", "answer": "", "citations": "", "outcome": "incorrect", "notes": f"Request failed: {type(exc).__name__}: {exc}"})
    out = ROOT / "results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        writer.writeheader(); writer.writerows(rows)
    counts = {key: sum(r["outcome"] == key for r in rows) for key in ["correct", "correct_refusal", "partially_correct", "incorrect", "wrong_refusal", "missed_refusal"]}
    print(f"Wrote {out}")
    print("Summary:", counts)
    print(f"Failures: {len(rows) - counts['correct'] - counts['correct_refusal']} / {len(rows)}")

if __name__ == "__main__":
    main()
