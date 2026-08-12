"""
openalex_client.py
Thin wrapper around pyalex for pulling UTS (University of Technology Sydney)
research output from OpenAlex, with local JSON caching so repeated runs
don't re-spend API budget.

UTS OpenAlex ID: I114017466
UTS ROR:         https://ror.org/03f0f6041
"""
import os
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import pyalex
from pyalex import Works, Institutions

load_dotenv()

UTS_OPENALEX_ID = "I114017466"
DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)


def configure():
    """Set the API key from .env. Required as of Feb 2026 — see README."""
    api_key = os.getenv("OPENALEX_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENALEX_API_KEY not set. Copy .env.example to .env and add your "
            "free key from https://openalex.org/settings/api"
        )
    pyalex.config.api_key = api_key
    # Optional: identify yourself for support purposes (not the old polite pool)
    pyalex.config.max_retries = 3
    pyalex.config.retry_backoff_factor = 0.5


def reconstruct_abstract(inverted_index: dict | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}. Rebuild plaintext."""
    if not inverted_index:
        return ""
    position_word = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            position_word[pos] = word
    return " ".join(position_word[i] for i in sorted(position_word))


def fetch_uts_works(
    start_year: int = 2015,
    end_year: int = 2025,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Pull all UTS-affiliated works between start_year and end_year (inclusive),
    cache raw JSON per year in data/raw/, and return a tidy DataFrame.
    """
    configure()
    cache_file = DATA_RAW / f"uts_works_{start_year}_{end_year}.json"

    if cache_file.exists() and not force_refresh:
        print(f"Loading cached data from {cache_file}")
        with open(cache_file) as f:
            raw_works = json.load(f)
    else:
        print(f"Fetching UTS works {start_year}-{end_year} from OpenAlex...")
        raw_works = []
        query = (
            Works()
            .filter(institutions={"id": UTS_OPENALEX_ID})
            .filter(publication_year=f"{start_year}-{end_year}")
            .select([
                "id", "title", "publication_year", "publication_date", "type",
                "cited_by_count", "counts_by_year", "authorships",
                "abstract_inverted_index", "topics", "concepts",
                "open_access", "primary_location", "referenced_works",
            ])
        )
        page_count = 0
        for page in query.paginate(per_page=200, n_max=None):
            raw_works.extend(page)
            page_count += 1
            if page_count % 10 == 0:
                print(f"  ...{len(raw_works)} works fetched so far")

        print(f"Done. Total works: {len(raw_works)}")
        with open(cache_file, "w") as f:
            json.dump(raw_works, f)

    return _works_to_dataframe(raw_works)


def _works_to_dataframe(raw_works: list[dict]) -> pd.DataFrame:
    rows = []
    for w in raw_works:
        rows.append({
            "id": w.get("id"),
            "title": w.get("title"),
            "year": w.get("publication_year"),
            "date": w.get("publication_date"),
            "type": w.get("type"),
            "cited_by_count": w.get("cited_by_count", 0),
            "abstract": reconstruct_abstract(w.get("abstract_inverted_index")),
            "is_oa": (w.get("open_access") or {}).get("is_oa"),
            "oa_status": (w.get("open_access") or {}).get("oa_status"),
            "authorships": w.get("authorships", []),
            "topics": w.get("topics", []),
            "referenced_works": w.get("referenced_works", []),
            "n_authors": len(w.get("authorships", [])),
            "countries": sorted({
                c for a in w.get("authorships", []) for c in a.get("countries", [])
            }),
        })
    df = pd.DataFrame(rows)
    df["has_abstract"] = df["abstract"].str.len() > 0
    df["is_international"] = df["countries"].apply(lambda cs: len(cs) > 1)
    return df


def get_uts_institution_summary() -> dict:
    """Pull UTS's pre-computed summary stats (h-index, works_count, etc.)."""
    configure()
    inst = Institutions()[UTS_OPENALEX_ID]
    return {
        "display_name": inst["display_name"],
        "works_count": inst["works_count"],
        "cited_by_count": inst["cited_by_count"],
        "h_index": inst["summary_stats"]["h_index"],
        "i10_index": inst["summary_stats"]["i10_index"],
        "2yr_mean_citedness": inst["summary_stats"]["2yr_mean_citedness"],
        "counts_by_year": inst["counts_by_year"],
    }


if __name__ == "__main__":
    df = fetch_uts_works(2015, 2025)
    df.to_parquet(DATA_PROCESSED / "uts_works.parquet")
    print(df.shape)
    print(df.head())
