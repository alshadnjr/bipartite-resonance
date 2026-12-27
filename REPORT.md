# Verification Report: bipartite-resonance

Branch: `chore/pro-readme`

## Summary of Changes

1. **Extracted pure recommendation module (`recommender.py`):** Moved `build_graph()` and `get_recommendations()` out of `app.py` so the logic can be tested without running Streamlit.
2. **Deterministic tie-breaking & empty-user guard:**
   - Added early return for empty datasets and unknown/empty users.
   - Updated similar-user sorting to `(-Common Items, -similarity, User_ID)` for deterministic tie-breaking.
   - Updated recommendation sorting to `(-round(score, 10), item_id)` instead of `Counter.most_common()`, which previously depended on Python `set` insertion order.
3. **Unit tests (`tests/test_recommender.py`):** Added 7 pytest tests covering empty dataset, unknown user, isolated user, full-catalog user, `Like` vs `Listen` weighting, deterministic tie-breaking, and `interactions.csv`.
4. **Hygiene & CI:** Added `.gitignore` and `.github/workflows/ci.yml`.
5. **README:** Rewritten without emojis or TODOs; preserved link to `docs/Graph_Recommendation_Project_Report.docx`.

## Verification Results

- `pytest -v` -> see CI and run output (7 tests).
- Secret scan -> no matches.
- `app.py` updated to import `recommender.py` cleanly.

## What Is Unverified

- **Full-scale performance:** Only tested with the 13-row `interactions.csv` sample and small synthetic DataFrames.
- **UI copy discrepancy:** Expander wording inside `app.py` describes scores as counts rather than weighted Jaccard similarity; left unchanged to avoid altering UI text without `DESIGN.md`.
- **Docx report content:** `docs/Graph_Recommendation_Project_Report.docx` was preserved untouched and not re-audited.
- **No dependency pin lockfile:** `requirements.txt` uses unpinned `pandas`, `networkx`, and `matplotlib`.

---

# Explanations and evaluation

Branch: `feat/explain-and-evaluate`

## Changes

- `explain_recommendation()` lists the similar listeners behind each suggestion; contributions add up to the score.
- `evaluate.py` measures Precision, Recall, NDCG, hit rate, and coverage on Last.fm data, against two baselines.
- New `focus` setting. Precision@10 went from 0.132 to 0.166 on the final splits.

## Bugs fixed

- The app described scores as "similar user connection(s)" and "the number of similar users". They are weighted similarity.
- A user and an item with the same ID became one graph node. This is now rejected with a clear error.

## Checked

- 23 tests pass. Evaluation run in GitHub Actions on the real dataset.
- Demo re-recorded from the running app.

## Unverified

- The effect of the like weight, because the Last.fm data has no likes.
- The tuning and final splits use the same listeners with different hidden artists, so results may be slightly optimistic for new listeners.
- `docs/Graph_Recommendation_Project_Report.docx` still describes the earlier scoring formula and was not changed.
