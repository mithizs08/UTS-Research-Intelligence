"""
nlp_topics.py — Module 3: Research Topic Discovery
BERTopic-based topic modeling on UTS research abstracts, with an LDA
baseline for comparison, and a helper to link topics back to Module 2's
network communities.
"""
import pandas as pd
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


def prepare_corpus(df: pd.DataFrame, min_year: int = 2018) -> pd.DataFrame:
    """
    Restrict to works with real abstracts, from min_year onward.
    Abstract coverage is lower for older works (~60% for 2022 vs much
    lower pre-2010) — restricting the window keeps topic quality high.
    """
    d = df[(df["has_abstract"]) & (df["year"] >= min_year)].copy()
    d = d[d["abstract"].str.split().str.len() > 15]  # drop near-empty abstracts
    return d.reset_index(drop=True)


def run_bertopic(abstracts: list[str], min_topic_size: int = 10, seed: int = 42):
    """
    Fit BERTopic on abstracts. Returns (model, topics, probs).
    Uses default MiniLM embeddings via sentence-transformers.

    min_topic_size=10 (a reasonable default around ~5k documents) is too small
    for tens of thousands of documents: HDBSCAN's excess-of-mass cluster
    selection tends to collapse most of the corpus into one dominant,
    incoherent cluster instead of many fine-grained topics. Scale it with
    corpus size (roughly 0.15% of documents, floor of 10) unless the caller
    explicitly overrides it.
    """
    from umap import UMAP
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                       metric="cosine", random_state=seed)

    if min_topic_size == 10 and len(abstracts) > 8000:
        min_topic_size = max(10, round(len(abstracts) * 0.0015))

    vectorizer_model = CountVectorizer(stop_words="english", min_df=5)

    topic_model = BERTopic(
        umap_model=umap_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=min_topic_size,
        nr_topics="auto",
        calculate_probabilities=False,
        verbose=True,
    )
    topics, probs = topic_model.fit_transform(abstracts)
    return topic_model, topics, probs


def run_lda_baseline(abstracts: list[str], n_topics: int = 10, seed: int = 42):
    """Simple LDA baseline for comparison against BERTopic."""
    vectorizer = CountVectorizer(max_df=0.9, min_df=5, stop_words="english")
    X = vectorizer.fit_transform(abstracts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed)
    lda.fit(X)

    feature_names = vectorizer.get_feature_names_out()
    topics = []
    for idx, topic in enumerate(lda.components_):
        top_words = [feature_names[i] for i in topic.argsort()[-10:][::-1]]
        topics.append({"topic_id": idx, "top_words": top_words})
    return lda, vectorizer, topics


def topics_over_time(topic_model: BERTopic, abstracts: list[str],
                      years: list[int], topics: list[int]) -> pd.DataFrame:
    """Wraps BERTopic's built-in topics_over_time for trend charts."""
    timestamps = [str(y) for y in years]
    return topic_model.topics_over_time(abstracts, timestamps, nr_bins=len(set(years)))


def link_topics_to_communities(df_with_topics: pd.DataFrame,
                                 author_partition: dict) -> pd.DataFrame:
    """
    Cross-tabulate BERTopic topic assignment against Module 2's Louvain
    community assignment (via each work's first-listed author), to see
    whether collaboration clusters correspond to research topic clusters.
    Expects df_with_topics to have columns: 'bertopic_id', 'authorships'.
    """
    rows = []
    for _, row in df_with_topics.iterrows():
        authors = row["authorships"]
        if authors is None or len(authors) == 0:
            continue
        first_author = authors[0].get("author", {}).get("display_name")
        comm_id = author_partition.get(first_author)
        if comm_id is not None:
            rows.append({"topic": row["bertopic_id"], "community": comm_id})
    cross = pd.DataFrame(rows)
    return pd.crosstab(cross["topic"], cross["community"])
