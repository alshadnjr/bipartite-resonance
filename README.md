# Bipartite Resonance — Graph-Based Music Recommendation System

## Project Description
This project recommends items to users based on their interactions with similar users using a bipartite graph.

## Technologies Used
- Python
- Pandas
- NetworkX
- Streamlit
- Matplotlib

## How It Works
1. Loads user-item interaction data from a CSV file (`interactions.csv`).
2. Creates a bipartite graph connecting users and items with interaction types (e.g. Like, Listen).
3. Identifies users with common item interactions and computes pairwise Jaccard similarity.
4. Finds candidate items from similar users, weighted by user similarity and interaction weights (Like: 2.0x, Listen: 1.0x).
5. Ranks and displays the top recommendations based on weighted affinity scores.

## File Layout

```text
bipartite-resonance/
├─ .gitignore
├─ README.md
├─ app.py
├─ interactions.csv
├─ requirements.txt
├─ style.css
└─ docs/
   └─ Graph_Recommendation_Project_Report.docx
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Dataset
The dataset (`interactions.csv`) contains User IDs, Item IDs, and interaction types (`Like` and `Listen`).

## Project Report
[Project report](docs/Graph_Recommendation_Project_Report.docx)
