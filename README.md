<<<<<<< HEAD
# Cinegraph — a movie recommender that shows its reasoning

A complete recommendation system: offline training pipeline, four ranking models,
a FastAPI service and a single-page interface. Every recommendation carries a
one-line reason, and the evaluation table is part of the product rather than a
footnote in a notebook.

No prebuilt recommender libraries. `surprise`, `lightfm` and `implicit` are not
used anywhere — the baseline, item-item CF, SVD and hybrid models are written on
top of pandas, numpy, scipy and scikit-learn primitives.

---

## Quickstart

```bash
git clone <this-repo> && cd movie-recommender
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.imdb              # optional: fetch the IMDb catalogue (~210 MB)
python train.py                 # downloads data, fits models, evaluates, writes artifacts/
uvicorn api.main:app --reload   # http://127.0.0.1:8000
```

Open <http://127.0.0.1:8000> for the interface and <http://127.0.0.1:8000/docs>
for the API reference. `train.py --quick` skips the hyper-parameter sweeps if you
just want artifacts fast.

Optional TMDB posters:

```bash
cp .env.example .env            # add TMDB_API_KEY=...
```

Without a key nothing breaks. Posters fall back to generated film-frame
placeholders and the detail drawer hides cast and synopsis.

### Docker

```bash
docker compose up --build       # trains during the image build, serves on :8000
```

### Tests

```bash
pytest                          # 295 tests, ~1.3s, no network, no artifacts needed
```

The suite generates its own synthetic dataset into a temporary directory, so it
never touches `data/` or the artifacts you trained.

---

## Data

There are two different things a recommender needs, and IMDb supplies exactly
one of them.

**IMDb supplies the catalogue.** IMDb publishes refreshed TSV dumps daily at
[datasets.imdbws.com](https://datasets.imdbws.com/), free for personal and
non-commercial use. `src/imdb.py` streams `title.basics` and `title.ratings`,
keeps feature films above a vote floor, and caches the result as
`data/imdb/catalogue.csv` — real titles, years, genres, runtimes, IMDb's average
score out of ten and its vote count.

```bash
python -m src.imdb                       # ~210 MB, a few minutes, cached after
python -m src.imdb --min-votes 50000 --max-titles 2000
python -m src.imdb --crew                # + director names (another ~300 MB)
```

**IMDb cannot supply the behaviour.** The dumps contain no per-user rows. There
is no `userId` anywhere in the IMDb corpus, so there is no user-item matrix, so
item-item CF and SVD have nothing to learn from. That is a property of the data,
not a gap in this code, and it is why the pipeline resolves its sources
separately:

| Layer | First choice | Fallback |
|---|---|---|
| Catalogue (titles, genres, scores) | IMDb dumps | MovieLens genres, else `src/catalogue.py` |
| Ratings (who liked what) | MovieLens ml-latest-small | Simulated on top of whatever catalogue loaded |

That gives four working combinations, and `/health` reports which one is live:

- **`movielens` + IMDb** — the best case. Real users rating real films, joined on
  the IMDb id MovieLens already stores in `links.csv`
  (`tconst = "tt" + str(imdbId).zfill(7)`), and described with IMDb's metadata
  rather than MovieLens's thinner genre strings. IMDb genres replace MovieLens
  genres wherever IMDb has them, which also rescues the `(no genres listed)` rows
  that are otherwise invisible to the content model.
- **`imdb-simulated`** — IMDb reachable, MovieLens not. Real catalogue, simulated
  users. Each film's item bias comes from its **real IMDb score** and the
  popularity skew from its **real log vote count**, so the two things the
  simulator would otherwise have to guess are measured instead.
- **`movielens`** — MovieLens only. Works exactly as it always did.
- **`synthetic`** — neither reachable. Falls back to `src/catalogue.py`: 173 real
  films (the MCU, Star Wars, LOTR, Pixar, Ghibli, the crime and war canon)
  written by hand with approximate regard scores. **The app always launches.**

Only the ratings are ever simulated. Titles, years and genres are real in every
mode.

### On scraping

This project never fetches `imdb.com` pages — IMDb's conditions of use prohibit
it. Only the published dumps are read. If you deploy this anywhere commercial,
the non-commercial licence on those dumps is the constraint to check first.

## Architecture

```
OFFLINE  (train.py — run once or on a schedule)
─────────────────────────────────────────────────────────────────────────────
  IMDb TSV dumps ─► imdb.py ──► filter · translate genres · cache catalogue
                  │                        │
  MovieLens zip ──┤                        │  (joined on tconst)
                  ├─► ingest.py ──► clean · merge · chronological split
  simulator ──────┘                        │
                                           ├─► content.py     TF-IDF ─► cosine top-k
                                           ├─► collaborative.py
                                           │     ├─ BaselineModel   mu + b_u + b_i
                                           │     ├─ ItemItemCF      adjusted cosine + shrinkage
                                           │     └─ SVDModel        TruncatedSVD on residuals
                                           └─► evaluate.py    RMSE · MAE · P@K · R@K · NDCG@K
                                                              coverage · diversity · popularity
                                                                       │
                                              artifacts/store.pkl  ◄───┘
                                              artifacts/metrics.json
                                              artifacts/plots/*.png

ONLINE  (per request)
─────────────────────────────────────────────────────────────────────────────
  store.pkl (loaded once at startup)
        │
        ▼
  engine.py ── 1 candidate generation ─► 2 scoring ─► 3 MMR re-rank ─► 4 filtering
        │            ~300 items          per-model      diversity      seen/year/
        │                                 predictions     slider        genre/rating
        ▼
  explain.py  ──► "Because you rated Inception 5 stars"
        │
        ▼
  api/main.py (FastAPI · Pydantic · LRU cache · CORS)  ◄──►  storage.py (SQLite)
        │                                                     live ratings, watchlist
        ▼
  app/ single-page interface
```

### The four stages

| Stage | Function | What it does |
|---|---|---|
| 1. Candidate generation | `engine.candidate_generation` | Seeds from the user's 20 best-rated movies, expands through content and co-rating neighbourhoods weighted by rating, tops up with damped-popularity titles. Caps at ~300. |
| 2. Scoring | `engine.score` | Predicts a rating for every candidate with each model, blends when the method is `hybrid`, applies the mood bonus. |
| 3. Re-ranking | `engine.rerank` | MMR over the strongest shortlist: `λ·relevance − (1−λ)·max similarity to what is already picked`. The UI slider *is* `1 − λ`. |
| 4. Filtering | `engine.filter_candidates` | Drops seen items and applies genre, decade and minimum-rating filters. Also run before scoring as an optimisation; stage 4 is the authoritative pass. |

### Folder layout

```
movie-recommender/
├── data/                  CSVs + imdb/ dumps + app.db, all gitignored
├── src/
│   ├── config.py          every path, hyper-parameter and threshold
│   ├── imdb.py            IMDb dumps: download, stream-parse, filter, join
│   ├── catalogue.py       173 real films, used only when IMDb is unreachable
│   ├── ingest.py          download / synthesise, clean, merge, chronological split
│   ├── content.py         TF-IDF over genres + tags, cosine similarity, taste profiles
│   ├── collaborative.py   sparse interactions, baseline, item-item CF, SVD, NMF
│   ├── hybrid.py          normalisation, alpha blending, MMR re-rank
│   ├── engine.py          the four stages + search, moods, surprise, comparison
│   ├── explain.py         "why this was recommended" strings
│   ├── evaluate.py        metrics, comparison table, sweeps, plots
│   ├── similarity.py      blocked top-k cosine (shared by content and CF)
│   ├── storage.py         SQLite: ratings and watchlist
│   ├── store.py           the pickled model artifact store
│   └── tmdb.py            optional poster/cast enrichment
├── artifacts/             store.pkl, metrics.json, plots/
├── api/main.py            FastAPI application
├── app/                   index.html · styles.css · js/{api,posters,components,pages,app}
├── notebooks/eda.ipynb    sparsity, popularity skew, genre checks, split sanity
├── tests/                 295 tests (173 parametrised over the catalogue)
├── train.py               the offline entry point
├── requirements.txt · Dockerfile · docker-compose.yml
```

---

## Algorithms, and when to prefer each

### Baseline — `mu + b_u + b_i`

Global mean plus a regularised user bias and item bias, each a damped mean so a
movie with two five-star ratings does not outrank one with two hundred.

This is the **floor**. It knows nothing about taste — only that some films are
better liked than others and some people rate more generously. Reported first in
every table because a model that cannot beat it is not learning anything.
*Prefer it* as a sanity check and as the residual base that SVD factorises.

### Content-based — TF-IDF + cosine

Each movie becomes a TF-IDF vector over its genres (weighted double), its user
tags when the dataset ships them, and a decade token. Similarity is cosine
between L2-normalised rows, pruned to the top 60 neighbours per film.

A user's taste profile is the **rating-weighted mean of the vectors of everything
they rated ≥ 4.0**. That profile is one vector, so scoring a brand-new user costs
a single sparse dot product — which is what makes instant onboarding possible.

*Prefer it* when the user is new, when the item is new, or when you need an
explanation a person will accept ("shares three genres with your top picks"). Its
weakness is real and visible in the table below: genres are a coarse description
of taste, so it ranks worse than collaborative filtering once there is history to
learn from.

### Item-item collaborative filtering — adjusted cosine + shrinkage

Ratings are centred by each user's mean before the cosine, which removes the
"this person rates everything a 4" effect. Each similarity is then multiplied by
`n_ij / (n_ij + 25)`, so a pair of films co-rated by three people cannot claim a
similarity of 1.0. Prediction is the bias baseline plus a similarity-weighted
mean of the user's residuals over the candidate's neighbours.

*Prefer it* as the default for users with history. It was the strongest model on
every metric in the run below, it is cheap to serve (one sparse row lookup per
candidate), and it explains itself naturally.

### Matrix factorisation — TruncatedSVD (and NMF)

SVD runs on the **residual** matrix (ratings minus the baseline), which is the
standard trick that stops the factors from re-learning the biases. Fold-in for an
unseen user is a single projection `residuals @ Vᵀ`, so live ratings change the
predictions with no refit.

NMF is implemented too (`--nmf`) but off by default: it cannot represent
"below average" and fits an order of magnitude slower.

*Prefer SVD* on denser data where it generalises past the neighbourhood model,
and when you want compact user vectors for downstream use.

### Hybrid

Both score sets are min-max normalised to `[0, 1]` and combined as
`α·content + (1−α)·collaborative`, where α is chosen from how much we know:

| User history | α (content weight) |
|---|---|
| < 5 ratings | 0.85 — lean content |
| 5–20 ratings | linear interpolation |
 # Cinegraph — a movie recommender that shows its reasoning
quietly — chiefly OMDb's `"N/A"` sentinel, which appears in *every* field
including `Poster`, and would render as a broken image on every card if treated
as a value — plus the cache round-trip and the gap-filling rule. The enrichment
chain was rehearsed end to end with a stubbed client. What is unverified is the
live response shape and how OMDb behaves at the quota boundary. *Next:* a
`scripts/warm_omdb.py` that walks the catalogue at the daily limit and fills the
cache over a few days.

**Scale.** Everything is single-process and in-memory: the pickle loads fully at
startup, and the LRU cache lives in one worker. Fine to roughly 10⁵ items;
past that the top-k similarity build and the candidate stage need an ANN index
(FAISS or ScaNN) and the artifacts want a shared store rather than a pickle.

**Single-node persistence.** SQLite with a process-level lock is right for a demo
and wrong for concurrent writers. *Next:* Postgres, plus a periodic job folding
live ratings back into the training set so the factor models eventually learn
from them instead of only folding them in.
=======
# Movie-Recommendation-System
>>>>>>> origin/main
