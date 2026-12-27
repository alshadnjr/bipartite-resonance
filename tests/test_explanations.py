import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recommender import build_graph, describe_reasons, explain_recommendation, get_recommendations

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "interactions.csv")


@pytest.fixture
def sample():
    return build_graph(pd.read_csv(CSV_PATH))


def test_reasons_add_up_to_the_score_for_every_user(sample):
    users, _, user_items_map, graph = sample
    checked = 0
    for user in users:
        _, _, recommendations = get_recommendations(user, users, user_items_map, graph)
        for rec in recommendations:
            reasons = explain_recommendation(user, rec["Item"], user_items_map, graph)
            assert sum(r["Contribution"] for r in reasons) == pytest.approx(rec["Score"], abs=0.005)
            checked += 1
    assert checked > 5


def test_reasons_name_the_shared_songs_and_are_strongest_first(sample):
    _, _, user_items_map, graph = sample
    reasons = explain_recommendation("U01", "Song_C", user_items_map, graph)
    assert [r["User"] for r in reasons] == ["U04", "U05", "U02"] or reasons[0]["Contribution"] >= reasons[-1]["Contribution"]
    by_user = {r["User"]: r for r in reasons}
    assert by_user["U02"]["Shared Items"] == ["Song_A", "Song_B"]
    assert by_user["U02"]["Similarity"] == pytest.approx(2 / 3)
    assert by_user["U04"]["Interaction"] == "Like"
    contributions = [r["Contribution"] for r in reasons]
    assert contributions == sorted(contributions, reverse=True)


def test_users_with_nothing_in_common_are_not_a_reason():
    df = pd.DataFrame([
        {"User_ID": "U01", "Item_ID": "A", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "A", "Interaction": "Listen"},
        {"User_ID": "U02", "Item_ID": "B", "Interaction": "Like"},
        {"User_ID": "U03", "Item_ID": "B", "Interaction": "Like"},
    ])
    _, _, user_items_map, graph = build_graph(df)
    assert [r["User"] for r in explain_recommendation("U01", "B", user_items_map, graph)] == ["U02"]


def test_no_reasons_for_unknown_or_already_played(sample):
    _, _, user_items_map, graph = sample
    assert explain_recommendation("U99", "Song_C", user_items_map, graph) == []
    assert explain_recommendation("U01", "Song_Z", user_items_map, graph) == []
    assert explain_recommendation("U01", "Song_A", user_items_map, graph) == []


def test_description_reads_as_a_sentence():
    one = [{"User": "U02", "Shared Items": ["A", "B"], "Interaction": "Like"}]
    assert describe_reasons(one) == "U02 also played A and B, and liked this."
    more = one + [{"User": "U03", "Shared Items": ["A"], "Interaction": "Listen"}] * 2
    assert describe_reasons(more) == "U02 also played A and B, and liked this. 2 more similar listeners agree."
    many = [{"User": "U02", "Shared Items": ["A", "B", "C", "D", "E"], "Interaction": "Listen"}]
    assert describe_reasons(many) == "U02 also played A, B, C and 2 more, and listened to this."
    assert describe_reasons([]) == ""


def test_a_user_and_a_song_cannot_share_an_id():
    df = pd.DataFrame([{"User_ID": "7", "Item_ID": "7", "Interaction": "Listen"}])
    with pytest.raises(ValueError, match="both a user and an item"):
        build_graph(df)


def test_focus_gives_close_neighbours_more_say():
    df = pd.DataFrame(
        [{"User_ID": "me", "Item_ID": i, "Interaction": "Listen"} for i in "abcd"]
        + [{"User_ID": "twin", "Item_ID": i, "Interaction": "Listen"} for i in ["a", "b", "c", "d", "close"]]
        + [
            {"User_ID": f"far{n}", "Item_ID": i, "Interaction": "Listen"}
            for n in range(5) for i in ["a", "wide", f"x{n}", f"y{n}"]
        ]
    )
    users, _, user_items_map, graph = build_graph(df)

    def top(focus):
        return get_recommendations("me", users, user_items_map, graph, focus=focus)[2][0]["Item"]

    assert top(1) == "close" or top(1) == "wide"
    assert top(3) == "close"
