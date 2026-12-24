"""Measure retrieval on your own manuals. Start the API first (uvicorn main:app), then: python evaluate.py

questions.csv columns:
  question        text to ask
  source          expected PDF file name; leave empty if the assistant should decline
  page            page number as shown in the PDF viewer (first page = 1);
                  several acceptable pages are separated by |, e.g. 344|345
"""
import csv
import sys

import requests

API = "http://127.0.0.1:8000/retrieve-debug"
path = sys.argv[1] if len(sys.argv) > 1 else "questions.csv"

hit1 = hit5 = answerable = declined = unanswerable = 0
with open(path, encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        r = requests.post(API, json={"query": row["question"]}, timeout=180)
        r.raise_for_status()
        docs = [(d["source"], d["page"]) for d in r.json()["documents"]]
        if not row["source"].strip():
            unanswerable += 1
            ok = not docs
            declined += ok
        else:
            answerable += 1
            targets = {(row["source"].strip(), int(p) - 1) for p in row["page"].split("|")}
            pages = list(dict.fromkeys(docs))[:5]
            hit1 += bool(pages) and pages[0] in targets
            ok = any(p in targets for p in pages)
            hit5 += ok
        print("OK  " if ok else "MISS", row["question"])

if answerable:
    print(f"\nCorrect page ranked first: {hit1}/{answerable} ({hit1 / answerable:.0%})")
    print(f"Correct page in top 5:     {hit5}/{answerable} ({hit5 / answerable:.0%})")
if unanswerable:
    print(f"Correctly declined:        {declined}/{unanswerable} ({declined / unanswerable:.0%})")
