"""What has come in from the site, newest first.

    .venv/bin/python scripts/leads.py            # the last 20 enquiries
    .venv/bin/python scripts/leads.py --all      # every one of them
    .venv/bin/python scripts/leads.py --ref 02c1 # one enquiry in full

Reads the lakehouse directly, because the lakehouse is where a lead becomes a
fact. The service is not asked, so this works whether or not it is running.
"""

from __future__ import annotations

import argparse
import os
import sys

import lancedb

URI = os.getenv("ASK_LAKEHOUSE_URI",
                "/mnt/projects/Deathstar-Lakehouse/lance/RealtimeData")


def main() -> int:
    ap = argparse.ArgumentParser(description="List enquiries from realtimedata.ai")
    ap.add_argument("--all", action="store_true", help="every enquiry, not the last 20")
    ap.add_argument("--ref", default="", help="show one enquiry in full by its reference")
    args = ap.parse_args()

    db = lancedb.connect(URI)
    names = db.list_tables()
    if "ask_contacts" not in list(getattr(names, "tables", names)):
        print("No enquiries yet: the table does not exist.")
        return 0

    df = db.open_table("ask_contacts").to_pandas().sort_values("created", ascending=False)
    if args.ref:
        hit = df[df["key"].str.startswith(args.ref)]
        if hit.empty:
            print(f"No enquiry with reference {args.ref}")
            return 1
        r = hit.iloc[0]
        print(f"{r['created_iso']}  reference {r['key'][:8]}  {r['status']}")
        print(f"From      {r['name'] or 'not given'} <{r['email']}>")
        print(f"Company   {r['organisation'] or 'not given'}")
        print(f"Page      {r['source']}   email to the studio: {r['send_status']}")
        print()
        print(r["message"])
        return 0

    if df.empty:
        print("No enquiries yet.")
        return 0

    rows = df if args.all else df.head(20)
    print(f"{len(df)} enquiries, showing {len(rows)}\n")
    for _, r in rows.iterrows():
        first = (r["message"] or "").strip().splitlines()[0][:78]
        who = f"{r['name'] or 'unnamed'} <{r['email']}>"
        print(f"{r['created_iso']}  {r['key'][:8]}  {who}")
        print(f"    {r['organisation'] or 'no organisation'}   mail: {r['send_status']}")
        print(f"    {first}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
