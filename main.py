"""
Movie Success Predictor: local web app (Python standard library + CatBoost; no web framework).

    .venv314\\Scripts\\python.exe main.py            -> http://127.0.0.1:8000
    .venv314\\Scripts\\python.exe main.py --port 8080

Serves web/index.html and a small JSON API:
    GET  /api/meta      form options, model cards, thresholds
    POST /api/predict   pre-release film details -> two predictions with explanations

Uses the *evaluated* models (trained on films <= 2012, tested on 2013-2016), so the
performance shown in the UI is exactly what model_report.md documents.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
WEB_DIR = ROOT / "web"
ASSET_DIR = WEB_DIR / "assets"
# Image types only (no SVG/HTML/JS, so nothing served from assets/ can run script).
# .gif and animated .webp are used for the animated page background.
ASSET_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
               ".gif": "image/gif", ".avif": "image/avif"}
PRED_DIR = ROOT / "outputs" / "ml"
DATA = ROOT / "data" / "processed" / "movies_merged_clean.csv"
TASKS = ("commercial", "audience")
MAX_BODY = 20_000
UNSPECIFIED = "__unspecified__"      # never seen in training -> neutral prior

FRIENDLY = {
    "log_budget": "Budget", "budget_missing": "Budget unknown", "runtime": "Runtime",
    "release_year": "Release year", "release_month": "Release month", "release_dow": "Release weekday",
    "genres_count": "Number of genres", "production_companies_count": "Number of production companies",
    "production_countries_count": "Number of production countries",
    "spoken_languages_count": "Number of spoken languages", "has_homepage": "Official website",
    "has_tagline": "Marketing tagline", "original_language": "Original language", "country_1": "Main country",
    "company_1": "Lead production company", "company_2": "Second production company", "director": "Director",
    "writer_1": "Writer", "actor_1": "Lead actor", "actor_2": "Second-billed actor", "actor_3": "Third-billed actor",
}


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
class Predictor:
    def __init__(self):
        self.models, self.meta, self.ref_scores = {}, {}, {}
        for t in TASKS:
            meta = json.loads((MODEL_DIR / f"{t}_meta.json").read_text(encoding="utf-8"))
            m = CatBoostClassifier()
            m.load_model(str(MODEL_DIR / f"{t}_catboost.cbm"))
            assert list(m.feature_names_) == meta["features"], f"{t}: model/meta feature mismatch"
            self.models[t], self.meta[t] = m, meta
            p = pd.read_csv(PRED_DIR / f"{t}_predictions.csv")
            self.ref_scores[t] = np.sort(p.loc[p.split == "test", "proba"].to_numpy())
        self.genre_cols = self.meta["commercial"]["genre_features"]
        self.options = self._build_options()

    def _build_options(self) -> dict:
        df = pd.read_csv(DATA, usecols=["original_language", "production_countries_names",
                                        "production_companies_names", "directors", "writers", "top_cast",
                                        "genres_names"])
        def names(col, k=None, min_count=1, limit=3000):
            s = df[col].dropna().str.split("|")
            s = s.str[:k] if k else s
            vc = s.explode().str.strip().value_counts()
            return sorted(vc[vc >= min_count].index[:limit].tolist())
        langs = df.original_language.value_counts()
        return {
            "genres": [c.removeprefix("genre_").replace("_", " ").title().replace("Tv ", "TV ")
                       for c in self.genre_cols],
            "languages": langs.index.tolist(),
            "countries": names("production_countries_names", 1),
            "companies": names("production_companies_names", 2, min_count=2),
            "directors": names("directors"),
            "writers": names("writers", 1),
            "actors": names("top_cast", 3, min_count=2),
        }

    # -------------------------------------------------------------- features
    def build_row(self, f: dict) -> dict:
        d = date.fromisoformat(f["release_date"])
        genres = set(f.get("genres") or [])
        budget = f.get("budget")
        row = {
            "log_budget": math.log10(budget) if budget else np.nan,
            "budget_missing": int(not budget),
            "runtime": float(f["runtime"]) if f.get("runtime") else np.nan,
            "release_year": float(d.year), "release_month": float(d.month), "release_dow": float(d.weekday()),
            "genres_count": float(len(genres)),
            "production_companies_count": float(f.get("companies_count") or 0),
            "production_countries_count": float(f.get("countries_count") or 0),
            "spoken_languages_count": float(f.get("languages_count") or 0),
            "has_homepage": int(bool(f.get("has_homepage"))), "has_tagline": int(bool(f.get("has_tagline"))),
        }
        for col, label in zip(self.genre_cols, self.options["genres"]):
            row[col] = int(label in genres)
        # A blank form field means "not specified", NOT "absent from TMDB". In training, the
        # "__missing__" category marks poorly documented (mostly obscure, unsuccessful) films, so
        # mapping blanks to it would penalise the user. An unseen value makes CatBoost fall back
        # to the neutral prior, exactly as for a newcomer.
        for key in ["original_language", "country_1", "company_1", "company_2", "director", "writer_1",
                    "actor_1", "actor_2", "actor_3"]:
            v = (f.get(key) or "").strip()
            row[key] = v if v else UNSPECIFIED
        return row

    def predict(self, form: dict) -> dict:
        row = self.build_row(form)
        out = {}
        for t in TASKS:
            meta, model = self.meta[t], self.models[t]
            X = pd.DataFrame([{k: row[k] for k in meta["features"]}])
            pool = Pool(X, cat_features=meta["cat_features"])
            p = float(model.predict_proba(pool)[0, 1])
            shap = model.get_feature_importance(pool, type="ShapValues")[0, :-1]
            # merge genre one-hots into one "Genres" factor
            contrib = {}
            for name, v in zip(meta["features"], shap):
                key = "Genres" if name.startswith("genre_") else FRIENDLY.get(name, name)
                contrib[key] = contrib.get(key, 0.0) + float(v)
            factors = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]
            ref = self.ref_scores[t]
            out[t] = {
                "score": p, "threshold": meta["threshold"], "positive": p >= meta["threshold"],
                "percentile": float(np.searchsorted(ref, p, side="right") / len(ref) * 100),
                "factors": [{"name": n, "value": v} for n, v in factors],
                "unknown_people": [FRIENDLY[k] for k in ["director", "actor_1"]
                                   if row[k] != UNSPECIFIED and row[k] not in self._known(k)],
            }
        return out

    def _known(self, key):
        return set(self.options["directors"] if key == "director" else self.options["actors"])

    def meta_payload(self) -> dict:
        return {"options": self.options, "models": {
            t: {"target": m["target"], "threshold": m["threshold"], "test_metrics": m["test_metrics"],
                "train_years": m["train_years"], "base_rate_train": m["base_rate_train"]}
            for t, m in self.meta.items()}}


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(f: dict, genres: list[str]) -> list[str]:
    errs = []
    try:
        d = date.fromisoformat(str(f.get("release_date", "")))
        if not 1900 <= d.year <= 2035:
            errs.append("Release date must be between 1900 and 2035.")
    except ValueError:
        errs.append("A valid release date is required.")
    b = f.get("budget")
    if b is not None and (not isinstance(b, (int, float)) or not 1_000 <= b <= 1_000_000_000):
        errs.append("Budget must be between $1,000 and $1,000,000,000 (or left empty).")
    r = f.get("runtime")
    if r is not None and (not isinstance(r, (int, float)) or not 30 <= r <= 400):
        errs.append("Runtime must be between 30 and 400 minutes.")
    g = f.get("genres") or []
    if not isinstance(g, list) or not g or any(x not in genres for x in g):
        errs.append("Choose at least one genre from the list.")
    for k in ["companies_count", "countries_count", "languages_count"]:
        v = f.get(k)
        if v is not None and (not isinstance(v, (int, float)) or not 0 <= v <= 50):
            errs.append(f"{k.replace('_', ' ')} must be between 0 and 50.")
    for k in ["original_language", "country_1", "company_1", "company_2", "director", "writer_1",
              "actor_1", "actor_2", "actor_3"]:
        if f.get(k) is not None and (not isinstance(f[k], str) or len(f[k]) > 120):
            errs.append(f"{k} must be text (max 120 characters).")
    return errs


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
PREDICTOR: Predictor | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "MovieSuccess/1.0"

    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/meta":
            self._json(200, PREDICTOR.meta_payload())
        elif self.path.startswith("/assets/"):
            self._serve_asset(self.path.removeprefix("/assets/").split("?", 1)[0])
        else:
            self._json(404, {"error": "not found"})

    def _serve_asset(self, name: str):
        # Optional decorative images only: a plain file name (no folders, no "..") with an image
        # extension, inside web/assets/. A missing file is a quiet 404, and the page has a CSS fallback.
        ctype = ASSET_TYPES.get(Path(name).suffix.lower())
        path = ASSET_DIR / name
        if (not ctype or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.startswith(".")
                or not path.is_file()):
            return self._send(404, b"", "text/plain", {"Cache-Control": "no-store"})
        # Animated backgrounds can be several MB: let the browser cache them for an hour.
        self._send(200, path.read_bytes(), ctype, {"Cache-Control": "public, max-age=3600"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._json(400, {"errors": ["Invalid request size."]})
        try:
            form = json.loads(self.rfile.read(n))
            assert isinstance(form, dict)
        except Exception:
            return self._json(400, {"errors": ["Request body must be a JSON object."]})
        errs = validate(form, PREDICTOR.options["genres"])
        if errs:
            return self._json(422, {"errors": errs})
        try:
            self._json(200, PREDICTOR.predict(form))
        except Exception as e:                       # report, don't crash the server
            self._json(500, {"errors": [f"Prediction failed: {type(e).__name__}: {e}"]})

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main():
    global PREDICTOR
    ap = argparse.ArgumentParser(description="Movie Success Predictor web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print("Loading models ...")
    PREDICTOR = Predictor()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Movie Success Predictor running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
