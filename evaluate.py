"""Measure recommendation quality on real listening data.

Hides 20% of each listener's artists, asks each method for 10 artists, and counts how
many hidden artists come back. Uses the Last.fm data from HetRec 2011 (GroupLens), which
is for non-commercial use and is downloaded when needed, never stored in this repository.

    python evaluate.py           # final results
    python evaluate.py --tune    # compare settings on a separate split
"""
import argparse
import io
import json
import math
import random
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import pandas as pd

from recommender import DEFAULT_FOCUS, build_graph, get_recommendations

DATA_URL = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"
DATA_PATH = Path(__file__).parent / "data" / "user_artists.dat"
HIDDEN_SHARE = 0.2
MIN_ITEMS = 10
TUNING_SEED = 1
FINAL_SEEDS = (42, 43, 44)


def download_lastfm(path=DATA_PATH):
    if not path.exists():
        # Some systems do not list this host's certificate authority; Mozilla's list does
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(DATA_URL, timeout=60, context=context) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(archive.read("user_artists.dat"))
    return path


def load_lastfm(path):
    raw = pd.read_csv(path, sep="\t")
    # The data has listens only, no likes. Prefixes keep user 2 and artist 2 apart.
    return pd.DataFrame({
        "User_ID": "u" + raw["userID"].astype(str),
        "Item_ID": "a" + raw["artistID"].astype(str),
        "Interaction": "Listen",
    })


def split(df, seed):
    """Return (training rows, {user: hidden items})."""
    rng = random.Random(seed)
    hidden = {}
    for user, items in df.groupby("User_ID")["Item_ID"]:
        if len(items) >= MIN_ITEMS:
            hidden[user] = set(rng.sample(sorted(items), int(len(items) * HIDDEN_SHARE)))
    is_hidden = [item in hidden.get(user, ()) for user, item in zip(df["User_ID"], df["Item_ID"])]
    return df[[not h for h in is_hidden]], hidden


def score_list(recommended, relevant, k):
    hits = [item in relevant for item in recommended[:k]]
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {
        "precision": sum(hits) / k,
        "recall": sum(hits) / len(relevant),
        "hit": int(any(hits)),
        "ndcg": dcg / ideal,
    }


def summarize(recommend, hidden, catalogue_size, k):
    totals = {"precision": 0, "recall": 0, "hit": 0, "ndcg": 0}
    shown = set()
    for user, relevant in hidden.items():
        items = recommend(user)[:k]
        shown.update(items)
        for name, value in score_list(items, relevant, k).items():
            totals[name] += value
    return {name: value / len(hidden) for name, value in totals.items()} | {
        "coverage": len(shown) / catalogue_size
    }


def melodymap(train, focus):
    users, _, user_items_map, graph = build_graph(train)

    def recommend(user):
        return [r["Item"] for r in get_recommendations(user, users, user_items_map, graph, focus=focus)[2]]

    return recommend


def run(df, seed, k=10, focus=DEFAULT_FOCUS):
    train, hidden = split(df, seed)
    known = train.groupby("User_ID")["Item_ID"].apply(set).to_dict()
    popular = train["Item_ID"].value_counts().sort_index().sort_values(ascending=False, kind="stable").index
    catalogue = sorted(train["Item_ID"].unique())
    rng = random.Random(seed)

    def most_popular(user):
        picks = (item for item in popular if item not in known[user])
        return [item for item, _ in zip(picks, range(k))]

    def at_random(user):
        return rng.sample([item for item in catalogue if item not in known[user]], min(k, len(catalogue) - len(known[user])))

    methods = {"Random": at_random, "Most popular": most_popular, "MelodyMap": melodymap(train, focus)}
    return {name: summarize(method, hidden, len(catalogue), k) for name, method in methods.items()}


def average(results):
    return {
        name: {metric: sum(r[name][metric] for r in results) / len(results) for metric in results[0][name]}
        for name in results[0]
    }


def as_table(rows, k):
    lines = [f"| Method | Precision@{k} | Recall@{k} | NDCG@{k} | Listeners with a hit | Catalogue shown |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [
        f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['ndcg']:.3f} | {r['hit']:.1%} | {r['coverage']:.1%} |"
        for name, r in rows.items()
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true", help="compare focus values on a separate split")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, help="also write results as JSON")
    args = parser.parse_args()

    df = load_lastfm(download_lastfm())
    print(f"Last.fm: {df['User_ID'].nunique()} listeners, {df['Item_ID'].nunique()} artists, {len(df)} interactions\n")

    if args.tune:
        train, hidden = split(df, TUNING_SEED)
        size = train["Item_ID"].nunique()
        rows = {f"focus = {f}": summarize(melodymap(train, f), hidden, size, args.k) for f in (1, 1.5, 2, 3, 4)}
    else:
        rows = average([run(df, seed, args.k) for seed in FINAL_SEEDS])

    print(as_table(rows, args.k))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
