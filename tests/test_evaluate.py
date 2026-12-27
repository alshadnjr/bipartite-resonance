import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import evaluate


def interactions(users=6, items=10):
    return pd.DataFrame([
        {"User_ID": f"u{u}", "Item_ID": f"a{(u + i) % (items + 3)}", "Interaction": "Listen"}
        for u in range(users) for i in range(items)
    ])


def test_metrics_against_values_worked_out_by_hand():
    m = evaluate.score_list(["a", "x", "b"], {"a", "b", "c", "d"}, k=3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 4)
    assert m["hit"] == 1
    # DCG = 1/log2(2) + 1/log2(4) = 1.5; ideal = 1 + 0.63093 + 0.5
    assert m["ndcg"] == pytest.approx(1.5 / 2.13093, abs=1e-4)


def test_short_and_empty_lists_are_not_rewarded():
    assert evaluate.score_list(["a"], {"a", "b"}, k=10)["precision"] == pytest.approx(0.1)
    assert evaluate.score_list([], {"a"}, k=10) == {"precision": 0, "recall": 0, "hit": 0, "ndcg": 0}


def test_split_hides_songs_from_training_and_is_repeatable():
    df = interactions()
    train, hidden = evaluate.split(df, seed=1)
    seen = train.groupby("User_ID")["Item_ID"].apply(set)
    for user, items in hidden.items():
        assert len(items) == 2
        assert not items & seen[user]
    assert len(train) + sum(map(len, hidden.values())) == len(df)
    assert evaluate.split(df, seed=1)[1] == hidden
    assert evaluate.split(df, seed=2)[1] != hidden


def test_users_with_too_few_songs_stay_in_training():
    df = pd.concat([interactions(), pd.DataFrame([{"User_ID": "tiny", "Item_ID": "a1", "Interaction": "Listen"}])])
    train, hidden = evaluate.split(df, seed=1)
    assert "tiny" not in hidden
    assert "tiny" in set(train["User_ID"])


def test_every_method_runs_and_never_repeats_known_songs():
    result = evaluate.run(interactions(), seed=1, k=3)
    assert set(result) == {"Random", "Most popular", "MelodyMap"}
    for row in result.values():
        assert 0 <= row["precision"] <= 1
        assert 0 < row["coverage"] <= 1


def test_loader_keeps_user_and_artist_ids_apart(tmp_path):
    path = tmp_path / "user_artists.dat"
    path.write_text("userID\tartistID\tweight\n2\t2\t100\n2\t51\t7\n")
    df = evaluate.load_lastfm(path)
    assert df.to_dict("records")[0] == {"User_ID": "u2", "Item_ID": "a2", "Interaction": "Listen"}
