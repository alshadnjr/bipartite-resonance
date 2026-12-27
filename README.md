# Bipartite Resonance

![CI](https://github.com/alshadnjr/bipartite-resonance/actions/workflows/ci.yml/badge.svg)

Graph-based music recommendation system built with Python, NetworkX, Pandas, Matplotlib, and Streamlit. It finds listeners with similar taste, recommends what they played, and explains every suggestion. On real Last.fm data it gets more than twice as many of its top 10 right as a most-popular list.

## Demo

![Choosing a user, seeing recommendations with reasons, opening the working behind a score, and exploring the network](demo/demo.gif)

[Watch full MP4 demo](demo/demo.mp4)

## Results on real listening data

Tested on the public Last.fm data from HetRec 2011: 1,892 listeners, 17,632 artists, 92,834 interactions. For each listener, 20% of their artists are hidden, each method suggests 10, and the score counts how many hidden artists come back.

| Method | Precision@10 | Recall@10 | NDCG@10 | Listeners with at least one hit | Catalogue shown |
| --- | --- | --- | --- | --- | --- |
| Random | 0.000 | 0.000 | 0.000 | 0.4% | 70.5% |
| Most popular | 0.068 | 0.070 | 0.078 | 39.5% | 0.2% |
| MelodyMap, plain Jaccard (`focus=1`) | 0.132 | 0.134 | 0.163 | 65.6% | 2.1% |
| **MelodyMap (`focus=3`, default)** | **0.166** | **0.168** | **0.204** | **75.5%** | **6.7%** |

Average of three random splits. The `focus` setting was chosen on a separate split. Run it yourself:

```bash
python evaluate.py          # results above, about 5 minutes
python evaluate.py --tune   # compare focus values
```

The data is for non-commercial use, so it is downloaded from GroupLens when needed and is not stored in this repository.

## How a score works

Each similar listener adds `similarity ^ 3 x weight` to a song's score:

- **similarity** is Jaccard: songs you share divided by all songs either of you played
- **weight** is 2 for a like and 1 for a listen
- cubing makes close matches count far more than loose ones

In graph terms, each reason is a path: you, a shared song, a similar listener, the new song. The app shows these paths, and their contributions add up to the score.

## Features

- **A reason for every recommendation**, such as "U02 also played Song_A and Song_B, and listened to this", with the full working one click away.
- **Offline evaluation** against random and most-popular baselines, run in GitHub Actions on real data.
- Bipartite user-item graph construction with interaction-type weights (`Like`: `2.0x`, `Listen`: `1.0x`).
- Deterministic ranking: equal scores are ordered by item ID.
- Safe handling of empty datasets, unknown users, isolated users with no shared items, and users who have consumed all items.
- Five-page Streamlit interface: Home, Discover, User Insights, Network Explorer, and Analytics.
- Bipartite network visualization and item/user popularity bar charts via Matplotlib and NetworkX.
- Pure recommendation module (`recommender.py`) decoupled from Streamlit for unit testing.

## Architecture

```mermaid
flowchart LR
    CSV[interactions.csv] -->|pandas.read_csv| BG[recommender.build_graph]
    BG -->|users, items, user_items_map, NetworkX graph| REC[recommender.get_recommendations]
    REC -->|ranked songs| UI[Streamlit App app.py]
    BG --> EXP[recommender.explain_recommendation]
    EXP -->|reasons| UI
    LFM[Last.fm data] --> EV[evaluate.py]
    REC --> EV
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
|-- .github/workflows/
|   |-- ci.yml
|   `-- evaluate.yml
|-- .gitignore
|-- README.md
|-- REPORT.md
|-- app.py
|-- recommender.py
|-- evaluate.py
|-- DESIGN.md
|-- interactions.csv
|-- requirements.txt
|-- style.css
|-- demo/
|   |-- demo.gif
|   `-- demo.mp4
|-- tests/
|   |-- test_app_html.py
|   |-- test_evaluate.py
|   |-- test_explanations.py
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
- **Evaluation data:** [HetRec 2011 Last.fm dataset](https://grouplens.org/datasets/hetrec-2011/), from [Last.fm](https://www.last.fm)

## Tests

```bash
pip install -r requirements.txt pytest
pytest -v
```

The 23 tests cover ranking, ties, and empty or unknown users; that the reasons shown add up to each score; the metrics against values worked out by hand; that hidden artists never reach the training data; and that the app pages render.

## Limitations

- **The app uses a small sample:** `interactions.csv` has 5 users and 5 songs. The Last.fm data is used for evaluation only.
- **Likes are untested:** the Last.fm data has listens only, so the 2x weight for likes has not been measured.
- **Offline results are not user satisfaction:** a good suggestion the listener never played counts as a miss.
- **Favours popular artists:** only 6.7% of the catalogue is ever suggested in the top 10.
- **New users:** someone with no interactions gets no recommendations.
- **Speed:** each request compares one user with every other user, which suits thousands of users, not millions.

## Roadmap

- Fall back to popular items for new users.
- Upload your own dataset in the app.
- Compare with matrix factorisation in the evaluation.

## Project Report

[Project report](docs/Graph_Recommendation_Project_Report.docx)

## Author

- **S. Alshadh** ([alshadnjr](https://github.com/alshadnjr))
