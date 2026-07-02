#!/usr/bin/env python3
"""
auto_ranker.py
AI-powered candidate ranking for hackathon submission.

Automatically detects text columns in candidates.csv and train.csv (or job_descriptions.csv),
computes semantic embeddings with sentence-transformers (all-MiniLM-L6-v2),
calculates cosine similarity, ranks candidates, and exports ranked_candidates.xlsx.

Usage:
    python auto_ranker.py
    python auto_ranker.py --candidates candidates.csv --jobs train.csv --out ranked_candidates.xlsx
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def find_text_columns(df, preferred_names):
    """Return columns that likely contain free-text data."""
    matches = []
    cols_lower = [c.lower().strip().replace(" ", "_") for c in df.columns]
    for preferred in preferred_names:
        for idx, col in enumerate(cols_lower):
            if preferred in col and df.columns[idx] not in matches:
                matches.append(df.columns[idx])
    # Fallback: pick object-type columns with longest average text
    if not matches:
        best_col = None
        best_len = 0
        for col in df.columns:
            if df[col].dtype == object:
                avg_len = df[col].fillna("").astype(str).str.len().mean()
                if avg_len > best_len:
                    best_len = avg_len
                    best_col = col
        if best_col:
            matches.append(best_col)
    return matches


def combine_text_fields(row, text_cols):
    """Join multiple text columns into one document, skipping missing values."""
    parts = []
    for col in text_cols:
        if col and col in row.index:
            val = str(row[col]).strip()
            if val and val.lower() not in {"nan", "none", ""}:
                parts.append(val)
    return " ".join(parts)


def normalize_column_name(name):
    """Normalize column name for fuzzy matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_dataframe(path, name):
    """Load a CSV with robust error handling."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read {name} ({path}): {exc}") from exc
    if df.empty:
        raise ValueError(f"{name} ({path}) is empty.")
    print(f"[auto_ranker] Loaded {name}: {len(df)} rows x {len(df.columns)} columns")
    print(f"[auto_ranker] Columns: {list(df.columns)}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Rank candidates by semantic fit to job descriptions.")
    parser.add_argument("--candidates", default="candidates.csv", help="Path to candidates CSV")
    parser.add_argument("--jobs", default="train.csv", help="Path to jobs/train CSV")
    parser.add_argument("--out", default="ranked_candidates.xlsx", help="Output Excel file")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name")
    parser.add_argument("--batch", type=int, default=256, help="Embedding batch size")
    args = parser.parse_args()

    print("=" * 60)
    print("AI Candidate Ranker — Automation Mode")
    print("=" * 60)

    # Load data
    candidates = load_dataframe(args.candidates, "candidates")
    jobs = load_dataframe(args.jobs, "jobs/train")

    # Detect text columns
    candidate_text_cols = find_text_columns(
        candidates,
        ["skill", "experience", "summary", "about", "profile", "headline",
         "title", "education", "qualification", "project", "certification"]
    )
    job_text_cols = find_text_columns(
        jobs,
        ["description", "job_description", "desc", "requirements", "role",
         "title", "responsibilities", "summary"]
    )

    print(f"[auto_ranker] Candidate text columns detected: {candidate_text_cols}")
    print(f"[auto_ranker] Job text columns detected: {job_text_cols}")

    if not candidate_text_cols:
        raise ValueError("No usable text columns found in candidates CSV.")
    if not job_text_cols:
        raise ValueError("No usable text columns found in jobs/train CSV.")

    # Build unified text
    candidates["candidate_text"] = candidates.apply(
        lambda row: combine_text_fields(row, candidate_text_cols), axis=1
    )
    jobs["job_text"] = jobs.apply(
        lambda row: combine_text_fields(row, job_text_cols), axis=1
    )

    # Drop rows with empty text
    candidates = candidates[candidates["candidate_text"].str.strip() != ""].reset_index(drop=True)
    jobs = jobs[jobs["job_text"].str.strip() != ""].reset_index(drop=True)

    print(f"[auto_ranker] Candidates with non-empty text: {len(candidates)}")
    print(f"[auto_ranker] Jobs with non-empty text: {len(jobs)}")

    # Load model
    print(f"[auto_ranker] Loading SentenceTransformer model: {args.model}")
    model = SentenceTransformer(args.model)

    # Encode jobs
    print("[auto_ranker] Encoding job descriptions...")
    job_embeddings = model.encode(
        jobs["job_text"].tolist(),
        batch_size=args.batch,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # Encode candidates
    print("[auto_ranker] Encoding candidate profiles...")
    candidate_embeddings = model.encode(
        candidates["candidate_text"].tolist(),
        batch_size=args.batch,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # Rank candidates against each job
    print("[auto_ranker] Ranking candidates...")
    similarity_matrix = cosine_similarity(candidate_embeddings, job_embeddings)

    output_rows = []
    num_jobs = len(jobs)
    for job_idx in range(num_jobs):
        job_title_col = find_text_columns(jobs, ["title", "job_title", "role", "position"])
        job_title = jobs.iloc[job_idx].get(
            job_title_col[0] if job_title_col else jobs.columns[0],
            f"Job {job_idx + 1}"
        )
        scores = similarity_matrix[:, job_idx]
        ranked_indices = np.argsort(scores)[::-1]

        print(f"\n[auto_ranker] Top 5 for: {job_title}")
        for rank, cand_idx in enumerate(ranked_indices[:5], start=1):
            name_cols = find_text_columns(candidates, ["name", "candidate_name", "full_name"])
            name = candidates.iloc[cand_idx].get(
                name_cols[0] if name_cols else candidates.columns[0],
                f"Candidate {cand_idx + 1}"
            )
            print(f"  {rank}. {name} — Fit Score: {scores[cand_idx]:.4f}")

        for rank, cand_idx in enumerate(ranked_indices, start=1):
            row = candidates.iloc[cand_idx].copy()
            row["matched_job_id"] = jobs.iloc[job_idx].get(
                find_text_columns(jobs, ["id", "job_id"])[0]
                if find_text_columns(jobs, ["id", "job_id"]) else jobs.columns[0],
                job_idx
            )
            row["matched_job_title"] = job_title
            row["fit_score"] = round(float(scores[cand_idx]), 4)
            row["rank"] = rank
            output_rows.append(row)

    ranked_df = pd.DataFrame(output_rows)
    first_cols = ["rank", "matched_job_title", "fit_score"]
    other_cols = [c for c in ranked_df.columns if c not in first_cols]
    ranked_df = ranked_df[first_cols + other_cols]

    # Save
    ranked_df.to_excel(args.out, index=False, engine="openpyxl")
    print("\n" + "=" * 60)
    print(f"SUCCESS! Saved ranked candidates to: {args.out}")
    print(f"Total rows: {len(ranked_df)}")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
