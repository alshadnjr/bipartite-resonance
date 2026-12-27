import os
import sys
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recommender import build_graph, get_recommendations


def test_empty_dataset_returns_empty_results():
    df = pd.DataFrame(columns=["User_ID", "Item_ID", "Interaction"])
    users, items, user_items_map, graph = build_graph(df)
    user_items, similar_users, recs = get_recommendations("U01", users, user_items_map, graph)
    assert user_items == set()
    assert similar_users == []
    assert recs == []


def test_unknown_or_empty_user_returns_empty_results():
    df = pd.DataFrame([
        {"User_ID": "U01", "Item_ID": "Song_A", "Interaction": "Like"},
        {"User_ID": "U02", "Item_ID": "Song_A", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Song_B", "Interaction": "Like"},
    ])
    users, items, user_items_map, graph = build_graph(df)
    user_items, similar_users, recs = get_recommendations("U99", users, user_items_map, graph)
    assert user_items == set()
    assert similar_users == []
    assert recs == []


def test_isolated_user_with_no_shared_items():
    df = pd.DataFrame([
        {"User_ID": "U01", "Item_ID": "Song_X", "Interaction": "Like"},
        {"User_ID": "U02", "Item_ID": "Song_A", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Song_B", "Interaction": "Like"},
    ])
    users, items, user_items_map, graph = build_graph(df)
    user_items, similar_users, recs = get_recommendations("U01", users, user_items_map, graph)
    assert user_items == {"Song_X"}
    assert similar_users == []
    assert recs == []


def test_user_who_consumed_all_items_gets_no_recommendations():
    df = pd.DataFrame([
        {"User_ID": "U01", "Item_ID": "Song_A", "Interaction": "Like"},
        {"User_ID": "U01", "Item_ID": "Song_B", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Song_A", "Interaction": "Listen"},
    ])
    users, items, user_items_map, graph = build_graph(df)
    user_items, similar_users, recs = get_recommendations("U01", users, user_items_map, graph)
    assert user_items == {"Song_A", "Song_B"}
    assert len(similar_users) == 1
    assert similar_users[0]["User"] == "U02"
    assert recs == []


def test_like_weight_ranks_above_listen_weight():
    df = pd.DataFrame([
        {"User_ID": "U01", "Item_ID": "Shared", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Shared", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Liked_Song", "Interaction": "Like"},
        {"User_ID": "U02", "Item_ID": "Listened_Song", "Interaction": "Listen"},
    ])
    users, items, user_items_map, graph = build_graph(df)
    _, _, recs = get_recommendations("U01", users, user_items_map, graph, focus=1)
    assert len(recs) == 2
    assert recs[0]["Item"] == "Liked_Song"
    assert recs[1]["Item"] == "Listened_Song"
    assert recs[0]["Score"] == 0.6667
    assert recs[1]["Score"] == 0.3333


def test_tie_breaking_is_deterministic_alphabetical():
    # Both Song_Z and Song_A receive identical similarity * weight scores.
    df = pd.DataFrame([
        {"User_ID": "U01", "Item_ID": "Common", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Common", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Song_Z", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Song_A", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "Song_M", "Interaction": "Listen"},
    ])
    users, items, user_items_map, graph = build_graph(df)
    _, _, recs = get_recommendations("U01", users, user_items_map, graph)
    assert [r["Item"] for r in recs] == ["Song_A", "Song_M", "Song_Z"]
    assert len({r["Score"] for r in recs}) == 1


def test_jaccard_similarity_and_scoring_on_sample_csv():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "interactions.csv")
    df = pd.read_csv(csv_path)
    users, items, user_items_map, graph = build_graph(df)
    user_items, similar_users, recs = get_recommendations("U01", users, user_items_map, graph)
    assert user_items == {"Song_A", "Song_B"}
    assert similar_users[0]["User"] == "U02"
    assert similar_users[0]["Common Items"] == 2
    # All recommended items must be unseen by U01
    assert all(r["Item"] not in user_items for r in recs)
    # Scores must be descending
    scores = [r["Score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
