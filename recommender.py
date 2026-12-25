from collections import Counter
import networkx as nx
import pandas as pd

INTERACTION_WEIGHTS = {"Like": 2.0, "Listen": 1.0}


def build_graph(df: pd.DataFrame):
    """Build bipartite user-item graph and index maps from interaction rows."""
    if df is None or df.empty:
        return [], [], {}, nx.Graph()

    users = sorted(df["User_ID"].unique())
    items = sorted(df["Item_ID"].unique())
    user_items_map = df.groupby("User_ID")["Item_ID"].apply(set).to_dict()

    graph = nx.Graph()
    for user in users:
        graph.add_node(user, node_type="user")
    for item in items:
        graph.add_node(item, node_type="item")
    for _, row in df.iterrows():
        graph.add_edge(
            row["User_ID"],
            row["Item_ID"],
            interaction=row["Interaction"],
        )

    return users, items, user_items_map, graph


def get_recommendations(selected_user, users, user_items_map, graph, weights=None):
    """Compute weighted collaborative-filtering recommendations for selected_user.

    Ties in similar-user ranking break by Jaccard similarity descending, then User_ID ascending.
    Ties in recommendation scores break deterministically by item ID ascending.
    """
    interaction_weights = weights if weights is not None else INTERACTION_WEIGHTS
    user_items = user_items_map.get(selected_user, set())
    if not user_items:
        return set(), [], []

    similar_users = []
    for other_user in users:
        if other_user == selected_user:
            continue

        other_items = user_items_map.get(other_user, set())
        common_items = user_items.intersection(other_items)
        if common_items:
            union_items = user_items.union(other_items)
            jaccard = len(common_items) / len(union_items) if union_items else 0.0
            similar_users.append({
                "User": other_user,
                "Common Items": len(common_items),
                "Shared Items": sorted(common_items),
                "_similarity": jaccard,
            })

    similar_users.sort(
        key=lambda x: (-x["Common Items"], -x["_similarity"], str(x["User"]))
    )

    recommendation_scores = Counter()
    for similar_user in similar_users:
        other_user = similar_user["User"]
        other_items = user_items_map.get(other_user, set())
        new_items = other_items - user_items
        similarity = similar_user["_similarity"]

        for item in new_items:
            interaction_type = graph[other_user][item].get("interaction", "Listen")
            weight = interaction_weights.get(interaction_type, 1.0)
            recommendation_scores[item] += similarity * weight

    sorted_items = sorted(
        recommendation_scores.items(),
        key=lambda kv: (-round(kv[1], 10), str(kv[0])),
    )
    recommendations = [
        {
            "Item": item,
            "Score": round(score, 2),
        }
        for item, score in sorted_items
    ]

    clean_similar_users = [
        {
            "User": u["User"],
            "Common Items": u["Common Items"],
            "Shared Items": u["Shared Items"],
        }
        for u in similar_users
    ]

    return user_items, clean_similar_users, recommendations
