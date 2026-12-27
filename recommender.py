from collections import Counter

import networkx as nx
import pandas as pd

INTERACTION_WEIGHTS = {"Like": 2.0, "Listen": 1.0}
# Chosen with `python evaluate.py --tune`: most of the gain over 1, little more beyond 3
DEFAULT_FOCUS = 3.0


def build_graph(df: pd.DataFrame):
    """Build bipartite user-item graph and index maps from interaction rows."""
    if df is None or df.empty:
        return [], [], {}, nx.Graph()

    users = sorted(df["User_ID"].unique())
    items = sorted(df["Item_ID"].unique())
    shared_ids = set(users) & set(items)
    if shared_ids:
        # One graph node would stand for both, which breaks the bipartite structure
        raise ValueError(f"These IDs are used for both a user and an item: {sorted(shared_ids)[:5]}")

    user_items_map = df.groupby("User_ID")["Item_ID"].apply(set).to_dict()

    graph = nx.Graph()
    graph.add_nodes_from(users, node_type="user")
    graph.add_nodes_from(items, node_type="item")
    graph.add_edges_from(
        (user, item, {"interaction": interaction})
        for user, item, interaction in zip(df["User_ID"], df["Item_ID"], df["Interaction"])
    )

    return users, items, user_items_map, graph


def _similarity(items_a, items_b):
    """Jaccard similarity: shared items divided by all items either user has."""
    shared = len(items_a & items_b)
    return shared / (len(items_a) + len(items_b) - shared) if shared else 0.0


def _vote(similarity, interaction, weights, focus):
    """How much one similar user adds to an item's score."""
    return similarity ** focus * weights.get(interaction, 1.0)


def get_recommendations(selected_user, users, user_items_map, graph, weights=None, focus=DEFAULT_FOCUS):
    """Compute weighted collaborative-filtering recommendations for selected_user.

    `focus` above 1 gives very similar users more say and loosely similar users less.
    Ties in similar-user ranking break by Jaccard similarity descending, then User_ID ascending.
    Ties in recommendation scores break deterministically by item ID ascending.
    """
    interaction_weights = weights if weights is not None else INTERACTION_WEIGHTS
    user_items = user_items_map.get(selected_user, set())
    if not user_items:
        return set(), [], []

    similar_users = []
    recommendation_scores = Counter()
    for other_user in users:
        if other_user == selected_user:
            continue
        other_items = user_items_map.get(other_user, set())
        similarity = _similarity(user_items, other_items)
        if not similarity:
            continue

        shared = sorted(user_items & other_items)
        similar_users.append((-len(shared), -similarity, str(other_user), {
            "User": other_user,
            "Common Items": len(shared),
            "Shared Items": shared,
        }))
        for item in other_items - user_items:
            interaction = graph[other_user][item].get("interaction", "Listen")
            recommendation_scores[item] += _vote(similarity, interaction, interaction_weights, focus)

    similar_users.sort(key=lambda entry: entry[:3])
    ranked = sorted(recommendation_scores.items(), key=lambda kv: (-round(kv[1], 10), str(kv[0])))
    return (
        user_items,
        [entry[3] for entry in similar_users],
        [{"Item": item, "Score": round(score, 4)} for item, score in ranked],
    )


def explain_recommendation(selected_user, item, user_items_map, graph, weights=None, focus=DEFAULT_FOCUS):
    """List the similar users behind a recommendation, strongest first.

    Contributions add up to the item's score. In graph terms, each reason is a path
    selected_user -> shared item -> similar user -> recommended item.
    """
    interaction_weights = weights if weights is not None else INTERACTION_WEIGHTS
    user_items = user_items_map.get(selected_user, set())
    if not user_items or item in user_items or item not in graph:
        return []

    reasons = []
    for other_user in graph[item]:
        other_items = user_items_map[other_user]
        similarity = _similarity(user_items, other_items)
        if not similarity:
            continue
        interaction = graph[other_user][item].get("interaction", "Listen")
        reasons.append({
            "User": other_user,
            "Shared Items": sorted(user_items & other_items),
            "Similarity": similarity,
            "Interaction": interaction,
            "Contribution": _vote(similarity, interaction, interaction_weights, focus),
        })
    return sorted(reasons, key=lambda r: (-r["Contribution"], str(r["User"])))


def describe_reasons(reasons):
    """Turn reasons into one short, readable sentence."""
    if not reasons:
        return ""
    top, others = reasons[0], len(reasons) - 1
    shared = [str(item) for item in top["Shared Items"]]
    if len(shared) > 4:
        shared = [", ".join(shared[:3]), f"{len(shared) - 3} more"]
    names = " and ".join(filter(None, [", ".join(shared[:-1]), shared[-1]]))
    action = "liked this" if top["Interaction"] == "Like" else "listened to this"
    text = f"{top['User']} also played {names}, and {action}."
    if others:
        text += f" {others} more similar listener{'s agree' if others > 1 else ' agrees'}."
    return text
