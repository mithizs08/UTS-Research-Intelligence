"""
metrics.py — Module 1: Research KPI Analytics
Computes bibliometric KPIs from the tidy works DataFrame produced by
openalex_client.fetch_uts_works().
"""
import pandas as pd
import numpy as np


def h_index(citation_counts: list[int]) -> int:
    """Standard h-index: largest h such that h papers have >= h citations each."""
    sorted_counts = sorted(citation_counts, reverse=True)
    h = 0
    for i, c in enumerate(sorted_counts, start=1):
        if c >= i:
            h = i
        else:
            break
    return h


def i10_index(citation_counts: list[int]) -> int:
    """Number of papers with at least 10 citations."""
    return sum(1 for c in citation_counts if c >= 10)


def works_per_year(df: pd.DataFrame) -> pd.Series:
    return df.groupby("year").size().sort_index()


def citations_per_year(df: pd.DataFrame) -> pd.Series:
    return df.groupby("year")["cited_by_count"].sum().sort_index()


def international_collaboration_rate(df: pd.DataFrame) -> float:
    return df["is_international"].mean()


def open_access_rate(df: pd.DataFrame) -> float:
    return df["is_oa"].mean()


def top_topics(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Most common primary research topics (OpenAlex topic taxonomy)."""
    primary_topics = df["topics"].apply(
        lambda ts: ts[0]["display_name"] if ts is not None and len(ts) > 0 else None
    )
    return primary_topics.value_counts().head(n)


def fwci_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate Field-Weighted Citation Impact.
    True FWCI (SciVal) normalizes by field + year + type with a fixed
    citation window. This proxy normalizes by (primary topic, year) using
    the mean citation count of the SAME dataset — it is a relative measure
    WITHIN this dataset, not a true world-average benchmark. Label it as
    such in any report.
    """
    d = df.copy()
    d["primary_topic"] = d["topics"].apply(
        lambda ts: ts[0]["display_name"] if ts is not None and len(ts) > 0 else "Unknown"
    )
    field_year_mean = d.groupby(["primary_topic", "year"])["cited_by_count"].transform("mean")
    d["fwci_proxy"] = d["cited_by_count"] / field_year_mean.replace(0, np.nan)
    return d


def top_10pct_excellence_rate(df: pd.DataFrame) -> float:
    """Share of papers in the dataset's own top 10% by citations for their (topic, year)."""
    d = fwci_proxy(df)
    return (d["fwci_proxy"] >= d["fwci_proxy"].quantile(0.90)).mean()


def kpi_summary(df: pd.DataFrame, institution_summary: dict | None = None) -> dict:
    """One-shot KPI dict for the dashboard / README."""
    citation_counts = df["cited_by_count"].tolist()
    summary = {
        "total_works": len(df),
        "total_citations": int(df["cited_by_count"].sum()),
        "mean_citations_per_work": round(df["cited_by_count"].mean(), 2),
        "h_index_computed": h_index(citation_counts),
        "i10_index_computed": i10_index(citation_counts),
        "international_collaboration_rate": round(international_collaboration_rate(df), 3),
        "open_access_rate": round(open_access_rate(df), 3),
        "abstract_coverage": round(df["has_abstract"].mean(), 3),
    }
    if institution_summary:
        summary["h_index_openalex_reported"] = institution_summary.get("h_index")
        summary["i10_index_openalex_reported"] = institution_summary.get("i10_index")
    return summary
