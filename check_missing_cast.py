"""
Check how much of the pre/post-2014 difference comes from missing cast data.

A film with no matched Muslim character gets a sentiment signal of 0, which
lowers its score. This repeats the comparison in analyze_results.py on only the
films where at least one character name was matched.

Usage:
    python check_missing_cast.py
"""

import pandas as pd
from scipy import stats

results = pd.read_csv("final_riz_test_results_hybrid.csv")
cast = pd.read_csv("movie_characters.csv")
names = set(pd.read_csv("muslim_names.csv")["Name"].str.lower())

# Same matching rule as run_hybrid_pipeline.py
is_match = cast["Character"].fillna("").map(
    lambda c: any(part.strip(" '\"").lower() in names for part in c.split())
)
has_match = results["Movie Title"].isin(cast.loc[is_match, "Movie Title"])
post = results["Year"] >= 2014

print(f"Films with no matched character: {(~has_match & ~post).sum()} before 2014, "
      f"{(~has_match & post).sum()} from 2014 on")

for label, keep in [("All films", results["Year"] > 0), ("Matched films only", has_match)]:
    before = results.loc[keep & ~post, "riz_score_weighted"]
    after = results.loc[keep & post, "riz_score_weighted"]
    t, p = stats.ttest_ind(after, before)
    print(f"{label}: {before.mean():.3f} (n={len(before)}) -> {after.mean():.3f} (n={len(after)}), "
          f"t = {t:.2f}, p = {p:.4f}")
