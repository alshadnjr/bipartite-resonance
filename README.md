# Bipartite Resonance

![CI](https://github.com/alshadnjr/bipartite-resonance/actions/workflows/ci.yml/badge.svg)

Graph-based music recommendation system built with Python, NetworkX, Pandas, Matplotlib, and Streamlit. It models user-item interactions as a bipartite graph and recommends unseen items using weighted Jaccard similarity across shared neighbors.

## Demo

![Bipartite Resonance Demo](demo/demo.gif)

[Watch full MP4 demo](demo/demo.mp4)

## Features

- Bipartite user-item graph construction with interaction-type weights (`Like`: `2.0x`, `Listen`: `1.0x`).
- Pairwise Jaccard similarity between users sharing common item interactions.
- Weighted affinity scoring for candidate unseen items with deterministic tie-breaking (score descending, item ID ascending).
- Safe handling of empty datasets, unknown users, isolated users with no shared items, and users who have consumed all items.
- Five-page Streamlit interface: Home, Discover, User Insights, Network Explorer, and Analytics.
- Bipartite network visualization and item/user popularity bar charts via Matplotlib and NetworkX.
- Pure recommendation module (`recommender.py`) decoupled from Streamlit for unit testing.

## Architecture

```mermaid
flowchart LR
    CSV[interactions.csv] -->|pandas.read_csv| BG[recommender.build_graph]
    BG -->|users, items, user_items_map, NetworkX graph| REC[recommender.get_recommendations]
    REC -->|Jaccard similarity and weighted scores| UI[Streamlit App app.py]
    UI --> P1[Home / Discover]
    UI --> P2[User Insights]
    UI --> P3[Network Explorer / Analytics]
```

## Quick Start

```bash
git clone https://github.com/alshadnjr/bipartite-resonance.git
cd bipartite-resonance
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

## File Layout

```text
bipartite-resonance/
|-- .github/workflows/ci.yml
|-- .gitignore
|-- README.md
|-- REPORT.md
|-- app.py
|-- recommender.py
|-- interactions.csv
|-- requirements.txt
|-- style.css
|-- demo/
|   |-- demo.gif
|   `-- demo.mp4
|-- tests/
|   `-- test_recommender.py
`-- docs/
    `-- Graph_Recommendation_Project_Report.docx
```

## Dataset

`interactions.csv` contains 13 sample interactions across 5 users (`U01` - `U05`) and 5 items (`Song_A` - `Song_E`) with columns:

- `User_ID`
- `Item_ID`
- `Interaction` (`Like` or `Listen`)

## Tech Stack

- **Language:** Python 3
- **Graph / Data:** NetworkX, Pandas
- **Visualization:** Matplotlib
- **UI:** Streamlit (`>=1.28`)
- **Testing / CI:** pytest, GitHub Actions

## Tests

```bash
pip install -r requirements.txt pytest
pytest -v
```

`tests/test_recommender.py` verifies:

- Empty dataset handling.
- Unknown/empty user handling.
- Isolated user with no shared items.
- User who has already interacted with every item.
- `Like` (2.0x) vs `Listen` (1.0x) interaction weighting.
- Deterministic alphabetical tie-breaking for equal scores.
- Jaccard similarity and ranking on `interactions.csv`.

## Limitations

- **Small sample dataset:** `interactions.csv` has only 5 users, 5 items, and 13 interactions; it is intended to demonstrate the algorithm rather than evaluate recommendation quality at scale.
- **Cold-start users:** Users with no recorded interactions receive no recommendations.
- **In-memory static data:** No database backend or live interaction logging; updates require editing `interactions.csv`.
- **Minor UI copy mismatch:** Some expander text in `app.py` refers to "number of similar users" while the underlying score uses weighted Jaccard similarity.

## Roadmap

- Add dataset upload support in the Streamlit UI.
- Support cold-start fallback recommendations (e.g., top popular items).
- Add offline evaluation metrics (Precision@K, Recall@K) on a larger public dataset.
- Align UI expander explanation copy with the weighted Jaccard formula.

## Project Report

[Project report](docs/Graph_Recommendation_Project_Report.docx)

## Author

- **S. Alshadh** ([alshadnjr](https://github.com/alshadnjr))
