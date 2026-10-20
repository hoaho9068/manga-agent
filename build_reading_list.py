"""
Build reading_list.json from a hand-written CSV of ratings.

Input  reading_list.csv with columns:  title,rating[,mangadex_id]
       rating is 1-10. mangadex_id is optional: fill it in to force a match
       (copy it from the series URL: mangadex.org/title/<id>/...).
Output reading_list.json: one entry per series with id, titles, tags, rating.

Each title is searched on MangaDex. The first result whose title or alt
title matches what you wrote is used ("exact"). If none matches, the top
result is used but marked "REVIEW" - check those by hand and add the right
mangadex_id to the CSV, then rerun.

Run:  .venv\\Scripts\\python build_reading_list.py [reading_list.csv] [reading_list.json]
"""

import csv
import sys

import mangadex
from mangadex import MangaDexError
from taste_profile import save_reading_list

sys.stdout.reconfigure(encoding="utf-8")


def read_rows(csv_path):
    """Rows as dicts with lowercase keys. Accepts , ; or tab as the separator
    (spreadsheet exports often use ;) and headers like "Title" or "Rating "."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        reader = csv.DictReader(f, dialect=dialect)
        return [{key.strip().lower(): (value or "").strip() for key, value in row.items() if key}
                for row in reader if any((v or "").strip() for v in row.values())]


def main(csv_path="reading_list.csv", out_path="reading_list.json"):
    rows = read_rows(csv_path)

    entries, problems = [], []
    for row in rows:
        query = row["title"].strip()
        rating = float(row["rating"]) if row.get("rating", "").strip() else None
        manga_id = (row.get("mangadex_id") or "").strip()

        if manga_id:
            try:
                summary = mangadex.summarize_manga(mangadex.get(f"/manga/{manga_id}")["data"])
                match = "id"
            except MangaDexError:
                summary, match = None, None
        else:
            summary, match = mangadex.find_series(query)

        if summary is None:
            problems.append(f"NOT FOUND  {query}")
            continue
        if match == "review":
            problems.append(f"REVIEW     {query!r} -> {mangadex.describe(summary)}")
        if match == "ambiguous":
            options = "\n".join("               " + mangadex.describe(c)
                                for c in mangadex.same_title_candidates(query))
            problems.append(f"AMBIGUOUS  several series are titled {query!r}; using the first. "
                            f"Put the right id in the CSV:\n{options}")
        entries.append({**summary, "rating": rating, "query": query, "match": match})
        print(f"{match:9} {query} -> {summary['title']}")

    # Two CSV rows resolving to one id is almost always a wrong match.
    seen = {}
    for entry in entries:
        if entry["id"] in seen:
            problems.append(f"DUPLICATE  {seen[entry['id']]!r} and {entry['query']!r} -> same id {entry['id']}")
        seen[entry["id"]] = entry["query"]

    save_reading_list(entries, out_path)
    print(f"\nSaved {len(entries)} of {len(rows)} series to {out_path}")
    rated = [e for e in entries if e["rating"] is not None]
    print(f"Rated: {len(rated)}   rated 9+: {sum(e['rating'] >= 9 for e in rated)}")
    if problems:
        print("\nCheck these by hand (add mangadex_id to the CSV to fix):")
        for line in problems:
            print("  " + line)


if __name__ == "__main__":
    main(*sys.argv[1:])
