
import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MelodyMap | Music Discovery",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "interactions.csv"
CSS_PATH = BASE_DIR / "style.css"

# --------------------------------------------------
# 2. LOAD CSS
# --------------------------------------------------

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )

# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    required_columns = {"User_ID", "Item_ID", "Interaction"}

    if not required_columns.issubset(data.columns):
        raise ValueError(
            "Dataset must contain User_ID, Item_ID and Interaction columns."
        )

    return data


try:
    df = load_data()
except FileNotFoundError:
    st.error("interactions.csv was not found. Keep it in the same folder as app.py.")
    st.stop()
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

users = sorted(df["User_ID"].unique())
items = sorted(df["Item_ID"].unique())

@st.cache_data
def get_user_items_map(data):
    return data.groupby("User_ID")["Item_ID"].apply(set).to_dict()

user_items_map = get_user_items_map(df)
INTERACTION_WEIGHTS = {"Like": 2.0, "Listen": 1.0}

# --------------------------------------------------
# 4. BUILD USER-ITEM BIPARTITE GRAPH
# --------------------------------------------------

G = nx.Graph()

for user in users:
    G.add_node(user, node_type="user")

for item in items:
    G.add_node(item, node_type="item")

for _, row in df.iterrows():
    G.add_edge(
        row["User_ID"],
        row["Item_ID"],
        interaction=row["Interaction"]
    )

# --------------------------------------------------
# 5. RECOMMENDATION FUNCTION
# --------------------------------------------------

def get_recommendations(selected_user):

    user_items = user_items_map.get(selected_user, set())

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
                "_similarity": jaccard
            })

    similar_users.sort(
        key=lambda x: (x["Common Items"], x["_similarity"]),
        reverse=True
    )

    recommendation_scores = Counter()

    for similar_user in similar_users:
        other_user = similar_user["User"]
        other_items = user_items_map.get(other_user, set())
        new_items = other_items - user_items
        similarity = similar_user["_similarity"]

        for item in new_items:
            interaction_type = G[other_user][item].get("interaction", "Listen")
            weight = INTERACTION_WEIGHTS.get(interaction_type, 1.0)
            recommendation_scores[item] += similarity * weight

    recommendations = [
        {
            "Item": item,
            "Score": round(score, 2)
        }
        for item, score in recommendation_scores.most_common()
    ]

    clean_similar_users = [
        {
            "User": u["User"],
            "Common Items": u["Common Items"],
            "Shared Items": u["Shared Items"]
        }
        for u in similar_users
    ]

    return user_items, clean_similar_users, recommendations


# --------------------------------------------------
# 6. NAVIGATION
# --------------------------------------------------

pages = [
    "Home",
    "Discover",
    "User Insights",
    "Network Explorer",
    "Analytics"
]


def navigate_to(target):
    st.session_state.page = target


if "page" not in st.session_state or st.session_state.page not in pages:
    st.session_state.page = "Home"


st.sidebar.title("🎧 MelodyMap")
st.sidebar.caption("Discover music through connections")
st.sidebar.divider()

page = st.sidebar.radio(
    "EXPLORE",
    pages,
    key="page"
)

st.sidebar.divider()

st.sidebar.markdown("### About MelodyMap")
st.sidebar.caption(
    "A graph-based recommendation system that uses "
    "user-item networks to discover new items."
)

st.sidebar.markdown("---")
st.sidebar.caption("Built using Python • Streamlit • NetworkX")


# --------------------------------------------------
# 7. HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #F8DDEB, #E8DDF8);
        padding: 45px;
        border-radius: 25px;
        margin-bottom: 30px;
    ">
        <p style="
            color: #8064B5;
            font-size: 14px;
            font-weight: 700;
            letter-spacing: 3px;
        ">YOUR MUSIC. YOUR CONNECTIONS.</p>

        <h1 style="
            color: #382B45;
            font-size: 43px;
            margin-bottom: 10px;
        ">Discover music beyond the ordinary.</h1>

        <p style="
            color: #66556F;
            font-size: 17px;
        ">
            Find your next favourite through shared interests,
            meaningful connections and the power of networks.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Your network at a glance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Users", len(users))
    col2.metric("Total Items", len(items))
    col3.metric("Interactions", len(df))
    col4.metric("Network Nodes", G.number_of_nodes())

    st.write("")
    st.subheader("Explore MelodyMap")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 💗 Discover recommendations")
        st.write(
            "Find new items based on what you and similar users "
            "have interacted with."
        )

        st.button(
            "Explore Recommendations",
            key="home_discover",
            use_container_width=True,
            on_click=navigate_to,
            args=("Discover",)
        )

    with col2:
        st.markdown("### 🔮 Explore the network")
        st.write(
            "See how users and items connect in the "
            "bipartite recommendation graph."
        )

        st.button(
            "Explore Network",
            key="home_network",
            use_container_width=True,
            on_click=navigate_to,
            args=("Network Explorer",)
        )

    st.divider()

    st.subheader("How does MelodyMap work?")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("### 01. Select a user")
        st.write("Choose a user and view their existing interactions.")

    with step2:
        st.markdown("### 02. Find connections")
        st.write("Identify other users who share common items.")

    with step3:
        st.markdown("### 03. Discover items")
        st.write("Recommend new items based on those shared connections.")


# --------------------------------------------------
# 8. DISCOVER PAGE
# --------------------------------------------------

elif page == "Discover":

    st.title("Discover")
    st.write("Find new items through the power of shared connections.")

    col1, col2 = st.columns([1, 2])

    with col1:
        selected_user = st.selectbox(
            "Select a user",
            users,
            key="discover_user"
        )

    user_items, similar_users, recommendations = get_recommendations(
        selected_user
    )

    with col2:
        st.info(
            f"Showing recommendations for **{selected_user}**"
        )

    st.divider()

    st.subheader("Your listening history")

    if user_items:
        history_cols = st.columns(min(len(user_items), 5))

        for index, item in enumerate(sorted(user_items)):
            with history_cols[index % len(history_cols)]:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg,#F8E5F0,#EEE7FA);
                        padding: 18px;
                        border-radius: 15px;
                        text-align: center;
                        margin-bottom: 10px;
                    ">
                        <div style="font-size:25px;">🎵</div>
                        <b>{item}</b>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()

    st.subheader("Recommended for you")

    top_choice = st.radio(
        "Number of recommendations",
        ["Top 3", "Top 5"],
        horizontal=True,
        key="recommendation_count"
    )

    search_term = st.text_input(
        "🔍 Search recommendations",
        placeholder="Search for an item..."
    )

    limit = 3 if top_choice == "Top 3" else 5

    filtered_recommendations = [
        rec for rec in recommendations
        if search_term.lower() in rec["Item"].lower()
    ]

    displayed_recommendations = filtered_recommendations[:limit]

    if displayed_recommendations:

        for index, recommendation in enumerate(displayed_recommendations):

            item = recommendation["Item"]
            score = recommendation["Score"]

            with st.container(border=True):
                col1, col2 = st.columns([4, 1])

                with col1:
                    st.markdown(f"### 🎧 {item}")
                    st.caption(
                        "Recommended through similar users in your network"
                    )

                with col2:
                    st.metric("Score", score)

                max_score = max([r["Score"] for r in recommendations] or [1])
                progress_val = min(1.0, max(0.0, float(score / max_score))) if max_score > 0 else 0.0
                st.progress(progress_val)

                st.caption(
                    f"{score} similar user connection(s) support this recommendation."
                )

    else:
        if len(user_items) >= len(items):
            st.info(
                "You've already interacted with the entire catalog, so there is nothing new to recommend."
            )
        else:
            st.info(
                "No new recommendations found for this user and search."
            )

    st.divider()

    with st.expander("See how these recommendations were generated"):

        st.write(
            "The system identifies users who have interacted with "
            "the same items as the selected user."
        )

        st.write(
            "It then finds items those similar users interacted with "
            "that the selected user has not interacted with."
        )

        st.write(
            "The recommendation score is the number of similar users "
            "who interacted with each new item."
        )

        st.write("### Similar users")

        if similar_users:
            st.dataframe(
                pd.DataFrame(similar_users),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No similar users were found.")


# --------------------------------------------------
# 9. USER INSIGHTS PAGE
# --------------------------------------------------

elif page == "User Insights":

    st.title("User Insights")
    st.write("Explore individual users and their network connections.")

    selected_user = st.selectbox(
        "Choose a user to analyse",
        users,
        key="insights_user"
    )

    user_items, similar_users, recommendations = get_recommendations(
        selected_user
    )

    user_interactions = df[df["User_ID"] == selected_user]

    col1, col2, col3 = st.columns(3)

    col1.metric("Items Interacted With", len(user_items))
    col2.metric("Similar Users", len(similar_users))
    col3.metric("Potential Recommendations", len(recommendations))

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Existing interactions")
        st.dataframe(
            user_interactions[["Item_ID", "Interaction"]].rename(
                columns={
                    "Item_ID": "Item",
                    "Interaction": "Interaction Type"
                }
            ),
            use_container_width=True,
            hide_index=True
        )

    with right:
        st.subheader("Similar users")

        if similar_users:
            st.dataframe(
                pd.DataFrame(similar_users),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No similar users found.")

    st.divider()

    st.subheader("Recommendation results")

    if recommendations:
        st.dataframe(
            pd.DataFrame(recommendations).rename(
                columns={
                    "Item": "Recommended Item",
                    "Score": "Recommendation Score"
                }
            ),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No recommendations available for this user.")

    st.caption(
        "A higher recommendation score indicates that more similar "
        "users interacted with the recommended item."
    )


# --------------------------------------------------
# 10. NETWORK EXPLORER PAGE
# --------------------------------------------------

elif page == "Network Explorer":

    st.title("Network Explorer")
    st.write(
        "Visualise the relationship between users and items "
        "using a bipartite graph."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Nodes", G.number_of_nodes())
    col2.metric("Total Edges", G.number_of_edges())
    col3.metric("Graph Type", "Bipartite")

    st.divider()

    st.subheader("User-Item Network")

    fig, ax = plt.subplots(figsize=(12, 7))

    user_nodes = [node for node in G.nodes if node in users]
    item_nodes = [node for node in G.nodes if node in items]

    pos = {}

    for index, user in enumerate(user_nodes):
        pos[user] = (0, -index)

    for index, item in enumerate(item_nodes):
        pos[item] = (2, -index)

    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=user_nodes,
        node_color="#E9A6C1",
        node_size=1900,
        edgecolors="#C96F98",
        linewidths=1.5,
        ax=ax
    )

    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=item_nodes,
        node_color="#B8A4E8",
        node_size=1900,
        edgecolors="#8064B5",
        linewidths=1.5,
        ax=ax
    )

    nx.draw_networkx_edges(
        G,
        pos,
        edge_color="#C5B6D1",
        width=1.8,
        alpha=0.8,
        ax=ax
    )

    nx.draw_networkx_labels(
        G,
        pos,
        font_size=10,
        font_weight="bold",
        font_color="#382B45",
        ax=ax
    )

    min_y = min(-len(user_nodes) + 1, -len(item_nodes) + 1, 0)
    ax.set_ylim(min_y - 0.6, 0.9)
    ax.set_xlim(-0.6, 2.6)

    ax.set_title(
        "Bipartite User-Item Graph",
        fontsize=16,
        fontweight="bold",
        color="#382B45"
    )

    ax.text(
        0,
        0.4,
        "USERS",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color="#C96F98"
    )

    ax.text(
        2,
        0.4,
        "ITEMS",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color="#8064B5"
    )

    ax.axis("off")
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Graph Theory Concepts")

    concept1, concept2 = st.columns(2)

    with concept1:
        st.markdown("### 🔵 Vertices")
        st.write(
            "Each user and each item represents a vertex (node) "
            "in the graph."
        )

        st.markdown("### 🟣 Edges")
        st.write(
            "An edge connects a user to an item when an interaction exists."
        )

        st.markdown("### 🔗 Neighbours")
        st.write(
            "The neighbours of a user are the items they interacted with."
        )

    with concept2:
        st.markdown("### 📊 Degree")
        st.write(
            "The degree of a node is the number of edges connected to it."
        )

        st.markdown("### 🕸️ Bipartite Graph")
        st.write(
            "The graph has two separate sets of nodes: users and items. "
            "Edges connect nodes from opposite sets."
        )

        st.markdown("### 🤝 Common Connections")
        st.write(
            "Users sharing item neighbours can be identified as similar users."
        )

    st.divider()

    st.subheader("Node Degree Analysis")

    degree_data = pd.DataFrame({
        "Node": list(G.nodes()),
        "Degree": [G.degree(node) for node in G.nodes()]
    }).sort_values("Degree", ascending=False)

    st.dataframe(
        degree_data,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# 11. ANALYTICS PAGE
# --------------------------------------------------

elif page == "Analytics":

    st.title("Network Analytics")
    st.write("Understand the activity and structure of your dataset.")

    total_users = len(users)
    total_items = len(items)
    total_interactions = len(df)
    average_interactions = (
        total_interactions / total_users if total_users else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Users", total_users)
    col2.metric("Items", total_items)
    col3.metric("Interactions", total_interactions)
    col4.metric("Average per User", f"{average_interactions:.2f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Item Popularity")

        item_popularity = (
            df.groupby("Item_ID")
            .size()
            .reset_index(name="Interactions")
            .sort_values("Interactions", ascending=False)
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            item_popularity["Item_ID"],
            item_popularity["Interactions"],
            color="#B8A4E8"
        )

        ax.set_xlabel("Items")
        ax.set_ylabel("Number of Interactions")
        ax.set_title("Item Popularity")
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("User Activity")

        user_activity = (
            df.groupby("User_ID")
            .size()
            .reset_index(name="Interactions")
            .sort_values("Interactions", ascending=False)
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            user_activity["User_ID"],
            user_activity["Interactions"],
            color="#E9A6C1"
        )

        ax.set_xlabel("Users")
        ax.set_ylabel("Number of Interactions")
        ax.set_title("User Activity")
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("Interaction Type Distribution")

    interaction_counts = (
        df["Interaction"]
        .value_counts()
        .reset_index()
    )

    interaction_counts.columns = ["Interaction Type", "Count"]

    st.dataframe(
        interaction_counts,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Complete Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="⬇️ Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="interactions.csv",
        mime="text/csv",
        use_container_width=True
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#897C91;
        padding:10px;
        font-size:13px;
    ">
        MelodyMap · Graph-Based Recommendation System Using User-Item Networks
    </div>
    """,
    unsafe_allow_html=True
)
