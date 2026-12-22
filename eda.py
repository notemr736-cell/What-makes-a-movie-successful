"""
Exploratory data analysis of data/processed/movies_merged_clean.csv.
Read-only on the dataset. Writes PNG charts to outputs/ and key stats to outputs/eda_stats.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "movies_merged_clean.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---- palette (reference dataviz palette, light mode) ----
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RED = "#ec4647"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight", "figure.facecolor": "white",
})
usd_m = mtick.FuncFormatter(lambda v, _: f"${v/1e9:,.0f}B" if v >= 1e9 else (f"${v/1e6:,.0f}M" if v >= 1e6 else (f"${v/1e3:,.0f}K" if v else "$0")))
stats = {}


def rho(a, b):
    """Spearman correlation via ranks (no scipy needed)."""
    m = a.notna() & b.notna()
    return a[m].astype(float).rank().corr(b[m].astype(float).rank())


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


# ---- load (read-only) ----
df = pd.read_csv(DATA, parse_dates=["release_date"], dtype={"budget": "Int64", "revenue": "Int64"})
df = df[df["is_released"]].copy()
fin = df.dropna(subset=["budget", "revenue"]).copy()          # films with both money values known
fin["budget"] = fin["budget"].astype(float)
fin["revenue"] = fin["revenue"].astype(float)
fin["roi"] = fin["revenue"] / fin["budget"]                   # revenue multiple
fin["profit"] = fin["revenue"] - fin["budget"]
stats["n_released"] = len(df)
stats["n_financial"] = len(fin)

# ---------------------------------------------------------------- 1. budget & revenue distribution
d = {}
for col in ["budget", "revenue"]:
    s = df[col].dropna().astype(float)
    d[col] = {"n": len(s), "median": s.median(), "mean": s.mean(), "p90": s.quantile(.9), "max": s.max(),
              "skew": float(s.skew())}
d["roi"] = {"median": fin.roi.median(), "share_gt1": float((fin.roi > 1).mean()),
            "share_gt2": float((fin.roi > 2).mean()), "share_gt2_5": float((fin.roi >= 2.5).mean())}
top_rev_share = fin.sort_values("revenue", ascending=False).head(int(len(fin) * .1)).revenue.sum() / fin.revenue.sum()
d["top10pct_revenue_share"] = float(top_rev_share)
stats["money"] = d

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
bins = np.logspace(3, 9.5, 45)
for ax, col, c in [(axes[0], "budget", BLUE), (axes[1], "revenue", BLUE)]:
    s = df[col].dropna().astype(float)
    ax.hist(s, bins=bins, color=c, edgecolor="white", linewidth=1)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(usd_m)
    ax.axvline(s.median(), color=INK, lw=1.2, ls="--")
    ax.text(s.median(), ax.get_ylim()[1] * .95, f" median {usd_m(s.median())} ", color=INK, va="top", ha="right", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_title(f"{col.title()} distribution (log scale, n={len(s):,})")
    ax.set_xlabel(f"{col.title()} (USD, nominal)"); ax.set_ylabel("Films")
save(fig, "01_budget_revenue_distribution.png")

# ---------------------------------------------------------------- 2. budget vs revenue
r_log = np.corrcoef(np.log10(fin.budget), np.log10(fin.revenue))[0, 1]
stats["budget_revenue_pearson_log"] = float(r_log)
stats["budget_revenue_spearman"] = float(rho(fin.budget, fin.revenue))
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.scatter(fin.budget, fin.revenue, s=10, color=BLUE, alpha=.35, edgecolors="none")
lim = [1e3, 4e9]
ax.plot(lim, lim, color=INK2, lw=1.2, ls="--")
ax.text(3e5, 1.3e5, "break-even\n(revenue = budget)", color=INK2, fontsize=9, ha="left", va="top")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.xaxis.set_major_formatter(usd_m); ax.yaxis.set_major_formatter(usd_m)
ax.set_xlabel("Budget (USD)"); ax.set_ylabel("Worldwide revenue (USD)")
ax.set_title(f"Budget vs revenue (n={len(fin):,}, log-log r = {r_log:.2f})")
save(fig, "02_budget_vs_revenue.png")

# budget tiers
tiers = pd.cut(fin.budget, [0, 5e6, 20e6, 50e6, 100e6, 1e10],
               labels=["<$5M", "$5–20M", "$20–50M", "$50–100M", "$100M+"])
tier_tbl = fin.groupby(tiers, observed=True).agg(
    films=("id", "size"), median_revenue=("revenue", "median"), median_roi=("roi", "median"),
    loss_rate=("roi", lambda r: float((r < 1).mean())), median_rating=("vote_average", "median"))
stats["budget_tiers"] = tier_tbl.round(3).reset_index().astype({"budget": str}).to_dict("records")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(tier_tbl)); lbl = tier_tbl.index.astype(str)
axes[0].bar(x, tier_tbl.median_roi, color=BLUE, width=.6)
axes[0].axhline(1, color=INK2, lw=1, ls="--")
axes[0].set_title("Median revenue multiple by budget tier"); axes[0].set_ylabel("Revenue ÷ budget")
axes[1].bar(x, tier_tbl.loss_rate * 100, color=BLUE, width=.6)
axes[1].set_title("Share of films earning less than budget"); axes[1].set_ylabel("% of films")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
for ax, vals, fmt in [(axes[0], tier_tbl.median_roi, "{:.1f}×"), (axes[1], tier_tbl.loss_rate * 100, "{:.0f}%")]:
    ax.set_xticks(x, lbl); ax.set_xlabel("Budget tier"); ax.grid(axis="x", visible=False)
    for i, v in enumerate(vals):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
save(fig, "03_budget_tiers.png")

# ---------------------------------------------------------------- 3. genres
g = df.assign(genre=df.genres_names.str.split("|")).explode("genre").dropna(subset=["genre"])
gf = fin.assign(genre=fin.genres_names.str.split("|")).explode("genre").dropna(subset=["genre"])
gt = gf.groupby("genre").agg(films=("id", "size"), median_revenue=("revenue", "median"),
                             median_roi=("roi", "median"), median_budget=("budget", "median"),
                             median_rating=("vote_average", "median"))
gt["all_films"] = g.groupby("genre").size()
gt = gt[gt.films >= 30].sort_values("median_revenue")
stats["genres"] = gt.round(2).reset_index().to_dict("records")
stats["genre_small_excluded"] = sorted(set(g.genre) - set(gt.index))

fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
y = np.arange(len(gt))
axes[0].barh(y, gt.median_revenue, color=BLUE, height=.65)
axes[0].xaxis.set_major_formatter(usd_m); axes[0].set_title("Median revenue")
o = gt.median_roi
axes[1].barh(y, o, color=BLUE, height=.65); axes[1].axvline(1, color=INK2, ls="--", lw=1)
axes[1].set_title("Median revenue multiple"); axes[1].xaxis.set_major_locator(mtick.MultipleLocator(1)); axes[1].xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.0f}×"))
axes[2].barh(y, gt.median_rating, color=BLUE, height=.65); axes[2].set_xlim(5, 7.5)
axes[2].set_title("Median rating (TMDB)")
axes[0].set_yticks(y, [f"{n}  ({c:,})" for n, c in zip(gt.index, gt.films)])
for ax in axes: ax.grid(axis="y", visible=False)
fig.suptitle("Genres: commercial vs critical success (films with budget & revenue known; genre n in brackets)",
             x=.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout()
save(fig, "04_genres.png")

# ---------------------------------------------------------------- 4. runtime
rt = fin.dropna(subset=["runtime"])
rbins = pd.cut(rt.runtime, [0, 90, 100, 110, 120, 135, 150, 400],
               labels=["<90", "90–99", "100–109", "110–119", "120–134", "135–149", "150+"], right=False)
rtt = rt.groupby(rbins, observed=True).agg(films=("id", "size"), median_revenue=("revenue", "median"),
                                           median_roi=("roi", "median"), median_rating=("vote_average", "median"))
stats["runtime"] = {"median": float(df.runtime.median()), "iqr": [float(df.runtime.quantile(.25)), float(df.runtime.quantile(.75))],
                    "spearman_revenue": float(rho(rt.runtime, rt.revenue)),
                    "spearman_rating": float(rho(df.runtime, df.vote_average)),
                    "bins": rtt.round(2).reset_index().astype({"runtime": str}).to_dict("records")}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(rtt))
axes[0].bar(x, rtt.median_revenue, color=BLUE, width=.6); axes[0].yaxis.set_major_formatter(usd_m)
axes[0].set_title("Median revenue by runtime")
axes[1].bar(x, rtt.median_rating, color=BLUE, width=.6); axes[1].set_ylim(5, 7.5)
axes[1].set_title("Median rating by runtime")
for ax in axes:
    ax.set_xticks(x, [f"{l}\n(n={n})" for l, n in zip(rtt.index.astype(str), rtt.films)], fontsize=8.5)
    ax.set_xlabel("Runtime (minutes)"); ax.grid(axis="x", visible=False)
save(fig, "05_runtime.png")

# ---------------------------------------------------------------- 5. release date
yr = df.groupby("release_year").agg(films=("id", "size"))
yrf = fin.groupby("release_year").agg(median_budget=("budget", "median"), median_revenue=("revenue", "median"))
stats["year"] = {"range": [int(df.release_year.min()), int(df.release_year.max())],
                 "share_since_2000": float((df.release_year >= 2000).mean()),
                 "peak_year": int(yr.films.idxmax()), "peak_count": int(yr.films.max())}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar(yr.index, yr.films, color=BLUE, width=.8)
axes[0].set_title("Films per release year"); axes[0].set_ylabel("Films")
y5 = yrf[yrf.index >= 1980].rolling(3, center=True, min_periods=1).median()
axes[1].plot(y5.index, y5.median_budget, color=BLUE, lw=2, label="Median budget")
axes[1].plot(y5.index, y5.median_revenue, color=ORANGE, lw=2, label="Median revenue")
axes[1].yaxis.set_major_formatter(usd_m)
axes[1].set_title("Median budget & revenue, 1980+ (3-yr rolling)")
axes[1].text(y5.index[-1] + .5, y5.median_budget.iloc[-1], "budget", color=INK, va="center", fontsize=9)
axes[1].text(y5.index[-1] + .5, y5.median_revenue.iloc[-1], "revenue", color=INK, va="center", fontsize=9)
axes[1].set_xlim(1979, 2021)
for ax in axes: ax.set_xlabel("Release year")
save(fig, "06_release_year.png")

mo = fin.groupby("release_month").agg(films=("id", "size"), median_revenue=("revenue", "median"),
                                      median_roi=("roi", "median"))
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
stats["month"] = mo.round(2).reset_index().to_dict("records")
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(np.arange(12), mo.median_revenue, color=BLUE, width=.6)
ax.set_xticks(np.arange(12), [f"{m}\n(n={n})" for m, n in zip(months, mo.films)], fontsize=8.5)
ax.yaxis.set_major_formatter(usd_m); ax.grid(axis="x", visible=False)
ax.set_title("Median revenue by release month")
save(fig, "07_release_month.png")

# ---------------------------------------------------------------- 6. correlations
fin["log_budget"] = np.log10(fin.budget); fin["log_revenue"] = np.log10(fin.revenue); fin["log_roi"] = np.log10(fin.roi)
cols = {"log_revenue": "Revenue (log)", "log_roi": "Revenue multiple (log)", "vote_average": "Rating",
        "log_budget": "Budget (log)", "vote_count": "Vote count", "popularity": "Popularity",
        "runtime": "Runtime", "release_year": "Release year", "cast_count": "Cast size",
        "crew_count": "Crew size", "genres_count": "No. of genres", "keywords_count": "No. of keywords",
        "production_companies_count": "No. of companies", "has_homepage": "Has homepage", "has_tagline": "Has tagline"}
cm = fin[list(cols)].astype(float).rank().corr().rename(index=cols, columns=cols)  # Spearman = Pearson on ranks
stats["corr_with_log_revenue"] = cm["Revenue (log)"].drop("Revenue (log)").sort_values(ascending=False).round(2).to_dict()
stats["corr_with_log_roi"] = cm["Revenue multiple (log)"].drop("Revenue multiple (log)").sort_values(ascending=False).round(2).to_dict()
stats["corr_with_rating"] = cm["Rating"].drop("Rating").sort_values(ascending=False).round(2).to_dict()

from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f49a9a", "#c42f30"])
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(cm.values, cmap=div, vmin=-1, vmax=1)
ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right"); ax.set_yticks(range(len(cm)), cm.index)
ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        v = cm.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > .6 else INK)
cb = fig.colorbar(im, ax=ax, shrink=.75); cb.set_label("Spearman ρ"); cb.outline.set_visible(False)
ax.set_title(f"Spearman correlations (films with budget & revenue known, n={len(fin):,})")
save(fig, "08_correlation_heatmap.png")

# ---------------------------------------------------------------- 7. popularity / votes vs revenue (audience reach)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(fin.vote_count.clip(lower=1), fin.revenue, s=9, color=BLUE, alpha=.3, edgecolors="none")
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].yaxis.set_major_formatter(usd_m)
axes[0].set_xlabel("TMDB vote count"); axes[0].set_ylabel("Revenue (USD)")
axes[0].set_title(f"Vote count vs revenue (ρ = {rho(fin.vote_count, fin.revenue):.2f})")
axes[1].scatter(fin.vote_average, fin.revenue, s=9, color=BLUE, alpha=.3, edgecolors="none")
axes[1].set_yscale("log"); axes[1].yaxis.set_major_formatter(usd_m)
axes[1].set_xlabel("TMDB rating (0–10)")
axes[1].set_title(f"Rating vs revenue (ρ = {rho(fin.vote_average, fin.revenue):.2f})")
save(fig, "09_votes_rating_vs_revenue.png")

# leakage note: vote_count / popularity are measured after release
top = fin.nlargest(10, "revenue")[["title", "release_year", "budget", "revenue"]]
stats["top10_revenue"] = top.astype({"release_year": int}).to_dict("records")
top_roi = fin[fin.budget >= 1e6].nlargest(5, "roi")[["title", "budget", "revenue", "roi"]]
stats["top_roi_budget_ge_1M"] = top_roi.round(1).to_dict("records")

(OUT / "eda_stats.json").write_text(json.dumps(stats, indent=2, default=float), encoding="utf-8")
print(json.dumps(stats, indent=1, default=float))
