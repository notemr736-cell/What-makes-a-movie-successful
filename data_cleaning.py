"""
Data inspection + cleaning pipeline for the TMDB 5000 dataset.

Reads  : data/tmdb_5000_movies.csv, data/tmdb_5000_credits.csv   (never modified)
Writes : data/processed/movies_clean.csv
         data/processed/credits_clean.csv
         data/processed/movies_merged_clean.csv
         data_cleaning_report.md

Principles
- No row is dropped unless it is a true duplicate or unusable (no ID / no title).
- Zeros that mean "not recorded" become NaN (missing), never imputed with averages.
- Values that are physically implausible become NaN and are flagged; nothing is invented.
- Every change is counted and written to the report.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data"
OUT_DIR = RAW_DIR / "processed"
MOVIES_CSV = RAW_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = RAW_DIR / "tmdb_5000_credits.csv"
REPORT = ROOT / "data_cleaning_report.md"

# Budgets/revenues below this (USD) are not credible for a theatrical feature in
# this dataset; they are known TMDB entry errors (e.g. "1" meaning 1 million).
# We do NOT rescale them (that would be guessing) - we mark them missing.
MONEY_MIN_PLAUSIBLE = 1_000

JSON_COLS_MOVIES = ["genres", "keywords", "production_companies",
                    "production_countries", "spoken_languages"]
JSON_COLS_CREDITS = ["cast", "crew"]
TEXT_COLS = ["title", "original_title", "overview", "tagline", "homepage",
             "original_language", "status"]

log: dict = {}          # everything the report needs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 1. Load
# --------------------------------------------------------------------------- #
hash_before = {p.name: sha256(p) for p in (MOVIES_CSV, CREDITS_CSV)}
movies_raw = pd.read_csv(MOVIES_CSV)
credits_raw = pd.read_csv(CREDITS_CSV)
movies = movies_raw.copy()
credits = credits_raw.copy()
log["raw_shape"] = {"movies": movies_raw.shape, "credits": credits_raw.shape}


# --------------------------------------------------------------------------- #
# 2. Inspect (on the untouched raw data)
# --------------------------------------------------------------------------- #
def inspect(df: pd.DataFrame) -> dict:
    return {
        "dtypes": df.dtypes.astype(str).to_dict(),
        "nulls": df.isna().sum().to_dict(),
        "full_dup_rows": int(df.duplicated().sum()),
    }


log["inspect_movies"] = inspect(movies_raw)
log["inspect_credits"] = inspect(credits_raw)
log["dup_movie_id"] = int(movies_raw["id"].duplicated().sum())
log["dup_credits_id"] = int(credits_raw["movie_id"].duplicated().sum())
log["dup_title"] = movies_raw[movies_raw["title"].duplicated(keep=False)][
    ["id", "title", "release_date", "budget"]].sort_values("title")
log["dup_title_date"] = int(movies_raw.duplicated(["title", "release_date"]).sum())
log["ids_only_in_movies"] = len(set(movies_raw["id"]) - set(credits_raw["movie_id"]))
log["ids_only_in_credits"] = len(set(credits_raw["movie_id"]) - set(movies_raw["id"]))
_m = movies_raw.merge(credits_raw, left_on="id", right_on="movie_id")
log["title_mismatch"] = int((_m["title_x"] != _m["title_y"]).sum())

num_cols = ["budget", "revenue", "runtime", "popularity", "vote_average", "vote_count"]
log["zero_counts"] = {c: int((movies_raw[c] == 0).sum()) for c in num_cols}
log["negative_counts"] = {c: int((movies_raw[c] < 0).sum()) for c in num_cols}
log["both_money_zero"] = int(((movies_raw.budget == 0) & (movies_raw.revenue == 0)).sum())
log["raw_describe"] = movies_raw[num_cols].describe().T.round(2)
log["status_counts"] = movies_raw["status"].value_counts(dropna=False).to_dict()
log["empty_json"] = {c: int((movies_raw[c].str.strip() == "[]").sum()) for c in JSON_COLS_MOVIES}
log["empty_json"].update({c: int((credits_raw[c].str.strip() == "[]").sum()) for c in JSON_COLS_CREDITS})


# --------------------------------------------------------------------------- #
# 3. Clean - MOVIES
# --------------------------------------------------------------------------- #
changes: list[tuple[str, str, int]] = []   # (column, action, rows affected)

# 3.1 Rows with no identifier or title are unusable
bad_key = movies["id"].isna() | movies["title"].isna() | (movies["title"].astype(str).str.strip() == "")
log["rows_removed_no_key"] = int(bad_key.sum())
movies = movies[~bad_key]

# 3.2 Duplicates: exact rows, then duplicate IDs (keep first)
n = len(movies); movies = movies.drop_duplicates()
log["rows_removed_exact_dup"] = n - len(movies)
n = len(movies); movies = movies.drop_duplicates(subset="id", keep="first")
log["rows_removed_dup_id"] = n - len(movies)

# 3.3 Text: strip whitespace, empty strings -> NaN
for col in TEXT_COLS:
    s = movies[col]
    stripped = s.str.strip()
    ws = int(((s != stripped) & s.notna()).sum())
    empty = int((stripped == "").sum())
    movies[col] = stripped.replace("", np.nan)
    if ws:
        changes.append((col, "leading/trailing whitespace stripped", ws))
    if empty:
        changes.append((col, "empty / whitespace-only string -> NaN", empty))

# 3.4 Categorical consistency
movies["original_language"] = movies["original_language"].str.lower()
movies["status"] = movies["status"].astype("category")

# 3.5 Dates
raw_dates = movies["release_date"]
movies["release_date"] = pd.to_datetime(raw_dates, errors="coerce", format="%Y-%m-%d")
log["date_unparseable"] = int((movies["release_date"].isna() & raw_dates.notna()).sum())
log["date_missing"] = int(movies["release_date"].isna().sum())
log["date_range"] = (movies["release_date"].min().date(), movies["release_date"].max().date())
movies["release_year"] = movies["release_date"].dt.year.astype("Int64")
movies["release_month"] = movies["release_date"].dt.month.astype("Int64")
changes.append(("release_date", "parsed str -> datetime64 (+ release_year, release_month)", len(movies)))

# 3.6 Budget / revenue: 0 = "not recorded"; tiny values = entry errors -> NaN, flagged
for col in ["budget", "revenue"]:
    zero = movies[col] == 0
    tiny = (movies[col] > 0) & (movies[col] < MONEY_MIN_PLAUSIBLE)
    log[f"{col}_tiny_rows"] = movies_raw.loc[tiny[tiny].index, ["id", "title", "budget", "revenue"]].copy()  # raw values
    movies[f"{col}_was_zero"] = zero
    movies[f"{col}_implausible"] = tiny
    movies[col] = movies[col].where(~(zero | tiny)).astype("Int64")
    changes.append((col, "0 -> NaN (not recorded)", int(zero.sum())))
    changes.append((col, f"0 < value < {MONEY_MIN_PLAUSIBLE:,} -> NaN (implausible, flagged)", int(tiny.sum())))

# 3.7 Runtime: 0 minutes is not a real runtime
zero_rt = movies["runtime"] == 0
movies["runtime"] = movies["runtime"].where(~zero_rt)
changes.append(("runtime", "0 -> NaN (not recorded)", int(zero_rt.sum())))
log["long_runtime"] = movies.loc[movies["runtime"] > 240, ["title", "runtime"]]

# 3.8 Votes: an average over zero votes is undefined, not a score of 0
no_votes = movies["vote_count"] == 0
avg_zero_no_votes = no_votes & (movies["vote_average"] == 0)
movies.loc[no_votes, "vote_average"] = np.nan
changes.append(("vote_average", "set NaN where vote_count == 0 (undefined average)", int(no_votes.sum())))
log["vote_avg_zero_with_votes"] = int(((movies["vote_average"] == 0) & ~no_votes).sum())
log["vote_avg_out_of_range"] = int(((movies["vote_average"] < 0) | (movies["vote_average"] > 10)).sum())

# 3.9 Popularity: one 0 value. TMDB popularity can legitimately be ~0 -> kept, reported.
log["popularity_zero"] = movies.loc[movies["popularity"] == 0, ["title", "vote_count"]]

# 3.10 Release status flag (rows kept: they are valid records, filtering is a modelling choice)
movies["is_released"] = movies["status"].eq("Released")
log["future_vs_status"] = movies.loc[~movies["is_released"], ["title", "status", "release_date", "budget", "revenue", "vote_count"]]

# 3.11 JSON columns: validate, de-duplicate entries, extract readable name lists
def parse_json_list(s: str, col: str, bad: dict) -> list:
    if pd.isna(s):
        return []
    try:
        val = json.loads(s)
        return val if isinstance(val, list) else []
    except (json.JSONDecodeError, TypeError):
        bad[col] = bad.get(col, 0) + 1
        return []

bad_json: dict = {}
json_dups: dict = {}
for col in JSON_COLS_MOVIES:
    parsed = movies[col].apply(lambda s: parse_json_list(s, col, bad_json))
    key = "iso_639_1" if col == "spoken_languages" else ("iso_3166_1" if col == "production_countries" else "id")
    def dedupe(items, key=key):
        seen, out = set(), []
        for it in items:
            k = it.get(key)
            if k not in seen:
                seen.add(k); out.append(it)
        return out
    deduped = parsed.apply(dedupe)
    json_dups[col] = int((parsed.apply(len) != deduped.apply(len)).sum())
    movies[col] = deduped.apply(json.dumps)                      # keep normalised JSON
    movies[f"{col}_names"] = deduped.apply(lambda l: "|".join(str(d.get("name", "")).strip() for d in l))
    movies[f"{col}_count"] = deduped.apply(len).astype("int64")
    # empty list means "no information recorded" -> NaN in the readable column
    movies.loc[movies[f"{col}_count"] == 0, f"{col}_names"] = np.nan
log["bad_json"] = bad_json
log["json_dups_movies"] = json_dups

# 3.12 Presence flags for sparse optional text (missingness is informative, not imputed)
movies["has_homepage"] = movies["homepage"].notna()
movies["has_tagline"] = movies["tagline"].notna()


# --------------------------------------------------------------------------- #
# 4. Clean - CREDITS
# --------------------------------------------------------------------------- #
n = len(credits)
credits = credits.dropna(subset=["movie_id"]).drop_duplicates().drop_duplicates(subset="movie_id")
log["credits_rows_removed"] = n - len(credits)

# title duplicates movies.title exactly (verified above) -> redundant, dropped
credits = credits.drop(columns=["title"])

bad_json_c: dict = {}
cast = credits["cast"].apply(lambda s: parse_json_list(s, "cast", bad_json_c))
crew = credits["crew"].apply(lambda s: parse_json_list(s, "crew", bad_json_c))
log["bad_json_credits"] = bad_json_c

# cast: dedupe by credit_id, keep billing order
def dedupe_by(items, key):
    seen, out = set(), []
    for it in items:
        k = it.get(key)
        if k not in seen:
            seen.add(k); out.append(it)
    return out

cast_d = cast.apply(lambda l: sorted(dedupe_by(l, "credit_id"), key=lambda d: d.get("order", 1e9)))
crew_d = crew.apply(lambda l: dedupe_by(l, "credit_id"))
log["json_dups_credits"] = {"cast": int((cast.apply(len) != cast_d.apply(len)).sum()),
                            "crew": int((crew.apply(len) != crew_d.apply(len)).sum())}

credits["cast"] = cast_d.apply(json.dumps)
credits["crew"] = crew_d.apply(json.dumps)
credits["cast_count"] = cast_d.apply(len).astype("int64")
credits["crew_count"] = crew_d.apply(len).astype("int64")
credits["top_cast"] = cast_d.apply(lambda l: "|".join(d["name"] for d in l[:5]))
credits["directors"] = crew_d.apply(lambda l: "|".join(dict.fromkeys(d["name"] for d in l if d.get("job") == "Director")))
credits["writers"] = crew_d.apply(lambda l: "|".join(dict.fromkeys(
    d["name"] for d in l if d.get("department") == "Writing")))
credits["producers"] = crew_d.apply(lambda l: "|".join(dict.fromkeys(
    d["name"] for d in l if d.get("job") == "Producer")))
for c in ["top_cast", "directors", "writers", "producers"]:
    credits[c] = credits[c].replace("", np.nan)
log["no_director"] = int(credits["directors"].isna().sum())


# --------------------------------------------------------------------------- #
# 5. Final ordering, merge, save
# --------------------------------------------------------------------------- #
front = ["id", "title", "original_title", "original_language", "status", "is_released",
         "release_date", "release_year", "release_month", "runtime",
         "budget", "revenue", "popularity", "vote_average", "vote_count",
         "budget_was_zero", "budget_implausible", "revenue_was_zero", "revenue_implausible"]
movies = movies[front + [c for c in movies.columns if c not in front]].reset_index(drop=True)
credits = credits.reset_index(drop=True)

merged = movies.merge(credits, left_on="id", right_on="movie_id", how="left", validate="one_to_one")
merged = merged.drop(columns=["movie_id"])
log["merged_unmatched"] = int(merged["cast"].isna().sum())

OUT_DIR.mkdir(parents=True, exist_ok=True)
out_files = {
    "movies_clean.csv": movies,
    "credits_clean.csv": credits,
    "movies_merged_clean.csv": merged,
}
for name, df in out_files.items():
    df.to_csv(OUT_DIR / name, index=False, date_format="%Y-%m-%d")

hash_after = {p.name: sha256(p) for p in (MOVIES_CSV, CREDITS_CSV)}
assert hash_before == hash_after, "Raw files changed!"

# Round-trip check: reload and confirm shapes
for name, df in out_files.items():
    back = pd.read_csv(OUT_DIR / name)
    assert back.shape == df.shape, name


# --------------------------------------------------------------------------- #
# 6. Report
# --------------------------------------------------------------------------- #
im, ic = log["inspect_movies"], log["inspect_credits"]
raw_nulls = pd.DataFrame({"column": list(im["nulls"]), "missing": list(im["nulls"].values())})
raw_nulls = raw_nulls[raw_nulls.missing > 0]
raw_nulls["% of rows"] = (raw_nulls.missing / log["raw_shape"]["movies"][0] * 100).round(1)

zero_tbl = pd.DataFrame({"column": num_cols,
                         "zeros": [log["zero_counts"][c] for c in num_cols],
                         "negatives": [log["negative_counts"][c] for c in num_cols]})

chg = pd.DataFrame(changes, columns=["column", "action", "rows affected"])
chg = chg[chg["rows affected"] > 0]

def missing_table(df):
    s = df.isna().sum()
    s = s[s > 0].sort_values(ascending=False)
    t = pd.DataFrame({"column": s.index, "missing": s.values,
                      "% of rows": (s.values / len(df) * 100).round(1)})
    return t

notes_missing = {
    "homepage": "Optional field; not imputed. `has_homepage` flag added.",
    "tagline": "Optional field; not imputed. `has_tagline` flag added.",
    "revenue": "Unknown revenue (0 or implausible in source). Not imputed: modelling step must decide (drop or model separately).",
    "budget": "Unknown budget (0 or implausible in source). Not imputed.",
    "keywords_names": "Source had an empty keyword list `[]`.",
    "production_companies_names": "Source had an empty list `[]`.",
    "production_countries_names": "Source had an empty list `[]`.",
    "spoken_languages_names": "Source had an empty list `[]`.",
    "genres_names": "Source had an empty list `[]`.",
    "vote_average": "No votes -> average undefined.",
    "runtime": "Source had 0 or null.",
    "overview": "Missing or blank in source.",
    "release_date": "Missing in source (1 film); cannot be inferred.",
    "release_year": "Derived from release_date.",
    "release_month": "Derived from release_date.",
}
mm = missing_table(movies)
mm["note"] = mm["column"].map(notes_missing).fillna("")
mc = missing_table(credits)
mc["note"] = mc["column"].map({
    "writers": "No Writing-department crew listed.",
    "producers": "No crew member with job 'Producer'.",
    "directors": "No crew member with job 'Director'.",
    "top_cast": "Empty cast list in source.",
}).fillna("")

budget_known = movies["budget"].notna()
revenue_known = movies["revenue"].notna()
both_known = budget_known & revenue_known & movies["is_released"]

dtypes_tbl = pd.DataFrame({"column": movies.columns, "dtype (in memory)": movies.dtypes.astype(str).values})

rows_removed_movies = log["rows_removed_no_key"] + log["rows_removed_exact_dup"] + log["rows_removed_dup_id"]
rows_modified = int((movies["budget_was_zero"] | movies["budget_implausible"] | movies["revenue_was_zero"]
                     | movies["revenue_implausible"] | movies["runtime"].isna() & movies_raw["runtime"].eq(0).values
                     | movies["vote_count"].eq(0)).sum()) if rows_removed_movies == 0 else None

tiny_b = log["budget_tiny_rows"]; tiny_r = log["revenue_tiny_rows"]

R = []
w = R.append
w("# Data Cleaning Report: TMDB 5000 Movie Dataset\n")
w(f"_Generated by `data_cleaning.py` on {datetime.now():%Y-%m-%d %H:%M}._\n")
w("## 1. Summary\n")
w(f"- **Input:** `data/tmdb_5000_movies.csv` ({log['raw_shape']['movies'][0]:,} rows × {log['raw_shape']['movies'][1]} cols) "
  f"and `data/tmdb_5000_credits.csv` ({log['raw_shape']['credits'][0]:,} rows × {log['raw_shape']['credits'][1]} cols).")
w(f"- **Rows removed:** movies **{rows_removed_movies}**, credits **{log['credits_rows_removed']}**. "
  "No duplicate or unusable records were found, so every movie is kept.")
if rows_modified is not None:
    w(f"- **Movie rows with at least one numeric value set to missing (NaN):** {rows_modified:,} "
      f"({rows_modified / len(movies) * 100:.1f}%).")
w(f"- **Final dimensions:** `movies_clean.csv` {movies.shape[0]:,} × {movies.shape[1]}, "
  f"`credits_clean.csv` {credits.shape[0]:,} × {credits.shape[1]}, "
  f"`movies_merged_clean.csv` {merged.shape[0]:,} × {merged.shape[1]}.")
w(f"- **Main data-quality issue:** budgets and revenues recorded as `0`. "
  f"{log['zero_counts']['budget']:,} budgets and {log['zero_counts']['revenue']:,} revenues are 0, meaning *not recorded* (not \"$0\"). "
  "They are now NaN and flagged, and were **not** filled with averages.")
w(f"- **Released movies with both budget and revenue known:** {int(both_known.sum()):,}. "
  "This is the subset usable for a revenue- or ROI-based success target.")
w("- **Original CSVs unchanged:** verified by SHA-256 hash before and after the run.\n")
for k in hash_before:
    w(f"  - `{k}`: `{hash_before[k][:16]}…` (unchanged ✔)")
w("")

w("## 2. Problems Detected\n")
w("### 2.1 Structure and data types (raw)\n")
w(md_table(pd.DataFrame({"column": list(im["dtypes"]), "raw dtype": list(im["dtypes"].values())})))
w("\nIssues:")
w("- `release_date` is stored as text, not a date.")
w("- `genres`, `keywords`, `production_companies`, `production_countries`, `spoken_languages` (movies) and `cast`, `crew` (credits) "
  "are **JSON strings** containing nested lists, so they can't be used directly.")
w("- `budget`/`revenue` are integers in which `0` stands for \"missing\".")
w("- `credits.title` repeats `movies.title`.\n")

w("### 2.2 Missing values (raw `movies`)\n")
w(md_table(raw_nulls))
w(f"\nThe raw `credits` file has no null cells. However, {log['empty_json']['cast']} movies have an empty cast list `[]` "
  f"and {log['empty_json']['crew']} have an empty crew list.\n")
w("Empty JSON lists `[]` (hidden missing values, invisible to `isna()`):\n")
w(md_table(pd.DataFrame({"column": list(log["empty_json"]), "rows with []": list(log["empty_json"].values())})))
w("")

w("### 2.3 Duplicates\n")
w(f"- Exact duplicate rows: movies **{im['full_dup_rows']}**, credits **{ic['full_dup_rows']}**.")
w(f"- Duplicate IDs: movies **{log['dup_movie_id']}**, credits **{log['dup_credits_id']}**.")
w(f"- Same title *and* release date: **{log['dup_title_date']}**.")
w(f"- Same title only: {len(log['dup_title']) // 2} pairs. These are **different films**, with different IDs, years and budgets, so they are kept:\n")
w(md_table(log["dup_title"]))
w(f"\n- Cross-file integrity: IDs only in movies = {log['ids_only_in_movies']}, only in credits = {log['ids_only_in_credits']}; "
  f"title mismatches between the files = {log['title_mismatch']}.\n")

w("### 2.4 Zeros and invalid numeric values\n")
w(md_table(zero_tbl))
w(f"\n- {log['both_money_zero']:,} movies have **both** budget and revenue = 0.")
w("- A runtime of 0 minutes, or a vote average of 0 based on 0 votes, is not a real measurement.")
w(f"- **Implausibly small amounts** (> 0 and < ${MONEY_MIN_PLAUSIBLE:,}): {len(tiny_b)} budgets and {len(tiny_r)} revenues. "
  "Examples: *Modern Times* has a budget of $1 and *Chasing Liberty* has revenue of $12 on a $23M budget. "
  "These are TMDB entry errors, usually amounts typed in millions.")
w(f"- Out-of-range `vote_average` (< 0 or > 10): {log['vote_avg_out_of_range']}. Negative values in any numeric column: none.")
w(f"- `popularity == 0`: {len(log['popularity_zero'])} film ({', '.join(log['popularity_zero']['title'])}). "
  "This is a legitimate, very low TMDB score, so it is **kept**.")
w(f"- Very long runtimes (> 240 min): {', '.join(f'{t} ({int(r)} min)' for t, r in log['long_runtime'].values)}. "
  "These are genuine long-form films (e.g. *Carlos* is a 5.5-hour film, *Gettysburg* and *Cleopatra* are epics), so the values are **kept**.")
_vz = movies_raw[(movies_raw.vote_average == 0) & (movies_raw.vote_count > 0)]
w(f"- `vote_average == 0` with at least one vote: {len(_vz)} film(s) "
  f"({', '.join(f'{t} ({v} vote(s))' for t, v in _vz[['title', 'vote_count']].values)}). "
  "A score of 0 from real votes is a valid (if extreme) rating, so it is **kept**.\n")
w("Raw numeric summary:\n")
w(md_table(log["raw_describe"].reset_index().rename(columns={"index": "column"})))
w("")

w("### 2.5 Inconsistent and categorical values\n")
w(f"- `status`: {log['status_counts']}. Eight films are not yet released (`Rumored` or `Post Production`).")
w(f"- `release_date`: {log['date_missing']} missing, {log['date_unparseable']} unparseable; range {log['date_range'][0]} to {log['date_range'][1]}.")
w("- `overview`: one value is whitespace only.")
w("- `original_language`: both `zh` (Mandarin/Chinese) and `cn` appear. In TMDB, `cn` is the code for **Cantonese**, "
  "so these are different languages and the codes were **not merged**.")
w(f"- JSON parsing errors: {sum(log['bad_json'].values()) + sum(log['bad_json_credits'].values())}. "
  f"Duplicated entries inside JSON lists: movies {log['json_dups_movies']}, credits {log['json_dups_credits']}.\n")

w("## 3. Cleaning Methods Applied\n")
w("| # | Step | Method | Rationale |")
w("|---|---|---|---|")
w("| 1 | Unusable rows | Drop rows with no `id` or no `title` | None found, so no rows were removed |")
w("| 2 | Duplicates | Drop exact duplicates, then duplicate `id`s (keep first) | None found. Same-title films are distinct releases and kept |")
w("| 3 | Text whitespace | `str.strip()`; empty string → NaN | A blank string hides a missing value |")
w("| 4 | `release_date` | `pd.to_datetime(format='%Y-%m-%d')`; added `release_year`, `release_month` (nullable Int64) | Correct type; one genuinely missing date stays NaT |")
w(f"| 5 | `budget`, `revenue` = 0 | → NaN, plus `*_was_zero` flag | 0 means *unknown*. Imputing a mean would invent a financial value and distort the success target |")
w(f"| 6 | `budget`, `revenue` < ${MONEY_MIN_PLAUSIBLE:,} | → NaN, plus `*_implausible` flag | Entry errors; rescaling (×1M) would be a guess |")
w("| 7 | `budget`, `revenue` dtype | nullable `Int64` | Keeps integers exact while allowing NaN |")
w("| 8 | `runtime` = 0 | → NaN | Not a valid runtime |")
w("| 9 | `vote_average` when `vote_count` = 0 | → NaN | An average over zero votes is undefined |")
w("| 10 | `status` | category dtype; added `is_released` flag | **Rows kept**: whether to exclude unreleased films is a modelling decision |")
w("| 11 | `original_language` | lower-cased | Consistency (no values changed) |")
w("| 12 | JSON columns (movies) | Validated, de-duplicated, re-serialised; added `<col>_names` (pipe-separated) and `<col>_count` | Usable for analysis; empty list → `_names` NaN, `_count` 0 |")
w("| 13 | `cast`, `crew` | Parsed and de-duplicated by `credit_id`, cast sorted by billing order; added `cast_count`, `crew_count`, `top_cast` (top 5), `directors`, `writers`, `producers` | Readable, flat fields; raw JSON kept |")
w("| 14 | `credits.title` | Dropped | Identical to `movies.title` for all 4,803 IDs |")
w("| 15 | Sparse optional text (`homepage`, `tagline`) | **Not imputed**; added `has_homepage`, `has_tagline` | Whether a field is filled in may itself carry information |")
w("| 16 | Merge | `movies` ⟕ `credits` on `id` with `validate='one_to_one'` | One analysis-ready table |")
w("")

w("## 4. Rows Removed or Modified\n")
w(f"**Rows removed:** movies {rows_removed_movies} (no-key {log['rows_removed_no_key']}, exact-dup {log['rows_removed_exact_dup']}, "
  f"dup-id {log['rows_removed_dup_id']}); credits {log['credits_rows_removed']}.\n")
w("**Values modified, by column:**\n")
w(md_table(chg))
w(f"\nAll {len(tiny_b)} implausible budgets (raw values shown):\n")
w(md_table(tiny_b))
w(f"\nAll {len(tiny_r)} implausible revenues (raw values shown):\n")
w(md_table(tiny_r))
w("\nUnreleased films (kept, `is_released = False`):\n")
fv = log["future_vs_status"].copy(); fv["release_date"] = fv["release_date"].dt.date
w(md_table(fv))
w("")

w("## 5. Remaining Missing Values\n")
w("### `movies_clean.csv`\n")
w(md_table(mm))
w("\n### `credits_clean.csv`\n")
w(md_table(mc) if len(mc) else "No missing values.")
w(f"\n**Budget and revenue availability (all {len(movies):,} movies):**\n")
avail = pd.DataFrame({
    "subset": ["budget known", "revenue known", "both known", "both known & released", "neither known"],
    "movies": [int(budget_known.sum()), int(revenue_known.sum()), int((budget_known & revenue_known).sum()),
               int(both_known.sum()), int((~budget_known & ~revenue_known).sum())],
})
avail["%"] = (avail["movies"] / len(movies) * 100).round(1)
w(md_table(avail))
w("\nThese gaps are deliberately left as NaN. The modelling stage should decide how to handle them: for example, "
  "train a revenue- or ROI-based target only on the \"both known & released\" subset, or use median imputation "
  "*inside* a train-only pipeline to avoid leakage.\n")

w("## 6. Final Dataset Dimensions\n")
w(md_table(pd.DataFrame({
    "file": [f"data/processed/{k}" for k in out_files],
    "rows": [v.shape[0] for v in out_files.values()],
    "columns": [v.shape[1] for v in out_files.values()],
})))
w("\n### `movies_clean.csv` column types (in pandas after cleaning)\n")
w(md_table(dtypes_tbl))
w("\n> **Reloading note:** CSV does not store dtypes. Reload with "
  "`pd.read_csv(path, parse_dates=['release_date'], dtype={'budget': 'Int64', 'revenue': 'Int64'})`. "
  "JSON columns can be parsed with `json.loads`; `*_names` columns split on `|`.\n")
w("### `credits_clean.csv` columns\n")
w(", ".join(f"`{c}`" for c in credits.columns))
w("")

REPORT.write_text("\n".join(R), encoding="utf-8")

print("movies :", movies_raw.shape, "->", movies.shape)
print("credits:", credits_raw.shape, "->", credits.shape)
print("merged :", merged.shape)
print("both budget+revenue known & released:", int(both_known.sum()))
print("raw files unchanged:", hash_before == hash_after)
print("report :", REPORT)
