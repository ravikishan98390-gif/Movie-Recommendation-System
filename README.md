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
| > 20 ratings | 0.25 — lean collaborative |

Thresholds are constants in `config.py` (`COLD_START_MAX_RATINGS`,
`WARM_START_MIN_RATINGS`, `ALPHA_COLD`, `ALPHA_WARM`). The interpolation matters:
a hard switch at exactly five ratings makes a user's list lurch the moment they
cross it.

*Prefer it* as the production default across a mixed user base — it is the only
method that is never terrible, even if it is rarely the single best.

### The three problems, handled explicitly

**Cold start (users).** Under five ratings, α favours content and candidate
generation falls back to damped popularity. The onboarding modal serves ten
titles chosen by MMR over the popular head so they are recognisable *and*
spread across genres — ten action blockbusters would teach us nothing. Profiles
are built by dot product, so rating them takes effect on the next request.

**Cold start (items).** A movie with no ratings has no CF neighbours, but it does
have a TF-IDF vector, so it stays reachable through content similarity and
"more like this". `test_new_item_with_no_ratings_can_still_be_recommended`
covers this.

**Sparsity.** The user-item matrix is never densified. Similarities are computed
in row blocks and pruned to top-k (`similarity.topk_cosine`), user means are
subtracted from stored values only, and shrinkage discounts thin co-rating
evidence. The one dense array in the online path is the `k × k` similarity block
that MMR needs over a shortlist.

**Popularity bias.** Measured, not assumed. Every recommendation response
reports `long_tail_share`, the evaluation table reports `avg_popularity` and
`coverage`, and "Surprise me" samples the long tail with weights proportional to
predicted appeal and inversely to `log(rating count)`.

---

## Evaluation

Chronological split — the oldest 80% of interactions train, the most recent 20%
test. A random split lets a model see a user's later ratings while predicting
their earlier ones, which inflates every number.

Metrics: RMSE and MAE for rating prediction; Precision@10, Recall@10 and NDCG@10
for ranking; plus catalogue coverage, intra-list diversity and average
popularity percentile, which exist to catch a model that scores well by
recommending the same ten blockbusters to everybody.

Run on the fallback dataset (173 films / 320 users / 14,000 ratings),
`python train.py`:

```
             rmse      mae  precision@10  recall@10  ndcg@10  coverage  diversity  avg_popularity
baseline   0.6985   0.5527        0.0650     0.1702   0.1235    0.1272     0.7353          0.6338
content    0.7135   0.5652        0.0455     0.1207   0.0859    0.4104     0.5874          0.6143
item-cf    0.6132   0.4839        0.0695     0.1792   0.1310    0.8266     0.7778          0.5913
svd        0.6403   0.5068        0.0870     0.2420   0.1904    0.3873     0.7519          0.6915
hybrid     0.6317   0.5003        0.0795     0.2166   0.1592    0.5087     0.7259          0.6521
```

Reading it honestly:

- **Item-CF has the best rating accuracy** — 0.613 RMSE, 12% better than the
  baseline floor — *and* by far the best catalogue coverage at 0.83.
- **SVD has the best ranking** — 0.087 P@10 and 0.190 NDCG@10, roughly half
  again as good as item-CF on NDCG. Being accurate on the ratings you can check
  and being good at ordering the top ten are not the same skill, and this table
  is a clean example of the two coming apart.
- **Hybrid is second on both**, which is exactly the argument for shipping it as
  the default: it is never the worst thing to serve a stranger.
- **Content loses on accuracy and wins on breadth** (0.41 coverage against the
  baseline's 0.13). Genres are a blunt instrument for prediction, but they
  spread picks across the catalogue — the trade the hybrid exists to manage.
- **The baseline's coverage of 0.13 is the popularity-bias problem in a single
  number.** Its RMSE looks respectable while it recommends the same head to
  nearly everybody, which is why coverage and average popularity sit in this
  table at all.
- SVD pays for its ranking win with the highest average popularity (0.69) — it
  leans on the head more than item-CF does.

Two sweeps run during training and are saved to `artifacts/plots/`:
`rmse_vs_k.png` (item-CF neighbourhood size) and `rmse_vs_components.png`
(SVD factors). The best values found feed straight into the final fit — on this
dataset, k = 30 and 4 factors. The k curve is flat past 20 and the component
curve rises monotonically, which is what a small, dense matrix should look like.
Both plots are rendered on the Insights page.

---

## API

Served at `http://127.0.0.1:8000`. Interactive docs at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/movies/search?q=&limit=` | Fuzzy title search, with "did you mean" suggestions |
| GET | `/movies/{id}` | Detail + TMDB enrichment + "more like this" |
| GET | `/recommend/user/{id}` | `method`, `n`, `diversity`, `mood`, `genres`, `min_year`, `max_year`, `min_rating` |
| GET | `/recommend/similar/{movie_id}?n=` | More like this, by id |
| GET | `/recommend/title?title=&n=` | More like this, by fuzzy title |
| GET | `/recommend/genre?genres=&n=` | Best-of for one or more genres |
| GET | `/recommend/surprise/{user_id}` | Novelty-weighted long-tail pick |
| GET | `/recommend/compare/{user_id}?a=&b=` | Two methods side by side + overlap % |
| GET | `/onboarding?n=10` | Diverse popular titles for a new user |
| POST | `/ratings` | `{user_id, movie_id, rating}` |
| POST | `/ratings/bulk` | The onboarding batch |
| GET | `/users/{id}/ratings`, `/users/{id}/profile` | History and taste summary |
| POST | `/users/new` | Allocate an id for a new visitor |
| GET/POST/DELETE | `/watchlist/...` | Save and remove |
| GET | `/metrics` | The evaluation summary from the last training run |
| GET | `/health` | Liveness + what is loaded |

Implementation notes:

- Artifacts load **once** in the lifespan handler, never per request.
- `_cached_recommend` is an `lru_cache` keyed on a per-user version counter; a
  `POST /ratings` bumps that user's counter and invalidates only their entries.
- Unknown ids return `404` with `{"error": "not_found", "detail": ...}`; invalid
  enums and out-of-range ratings return `422` from Pydantic.
- CORS is open so the SPA can be served from any origin during development.

---

## Interface

Single-page app in `app/`, served by the same FastAPI process.

### Posters

The catalogue is real films, so real artwork should be showing. `app/js/posters.js`
resolves each poster through a chain, and every link in it is allowed to fail:

1. **TMDB or OMDb** — `movie.poster`, present in the detail drawer when either
   key is configured. Both are server-side, so no key ever reaches the browser.
2. **Wikipedia REST summary** for the article slug the API ships in `movie.wiki`.
   Keyless, CORS-enabled, and the lead image of a film article is its poster.
   The same call returns the intro paragraph, which the detail drawer uses as a
   synopsis when there is no TMDB overview.
3. **Wikipedia search** — one extra round trip, used when there is no slug (every
   MovieLens row) or the slug has gone stale.
4. **The drawn film frame** — perforated edges, title in the gate.

Lookups are memoised per session and mirrored into `localStorage`, *including
negative results*, and queued four at a time. The point of the chain is that a
wrong slug degrades to a designed placeholder rather than a broken-image icon.

### Screenshot description

Near-black page (`#08080A`). A hairline-ruled bar across the top holds the
Cinegraph mark — a small film strip drawn in CSS, sprocket holes top and bottom —
then Discover / Watchlist / Insights, a "Rate 10 films" button, a user-id field
and a moon/sun toggle. Below it a wide masthead: the eyebrow CINEGRAPH in
letterspaced caps, the line "Recommendations that tell you why.", a grey
paragraph, and a 46px search field that drops a live autocomplete after two
characters.

A sticky control bar follows, ruled top and bottom. The method picker is an
**underline strip** — Hybrid · Content · Item-CF · SVD · Baseline, the active one
carrying a 2px rule and white text — not a row of coloured pills. Then a Variety
slider (a 1px track with a small round thumb), three select menus for genre,
decade and minimum rating, and "Surprise me" pushed to the right edge. Mood chips
sit on the line beneath; the selected one inverts to a white fill with black
text.

Then the grid: six columns at 1360px, five at 1100, four at 820, three at 560,
two at 360. Each card is a 2:3 poster with a hairline border and a 4px radius,
the real artwork filling it edge to edge and fading in over 260ms. A translucent
black badge in the top-right shows the predicted rating for you. Under the poster:
the title in medium weight, the year in grey, then a five-star row with the
catalogue average and the number of ratings, then up to two genre pills. Hover
lifts the poster three pixels, underlines the title, and fades the explanation up
from the bottom of the poster over a dark gradient — "Because you rated District 9
3.5 stars".

Clicking opens a right-hand drawer: a 148px poster, the title, year and runtime,
the star line, genre pills, a five-star widget to rate it, the Wikipedia synopsis,
and a horizontal "more like this" carousel. Saving a rating drops a pill-shaped
white toast at the bottom centre.

### Design system

**Monochrome, deliberately.** Black `#08080A`, dark greys `#101012`/`#141417`/
`#1A1A1D`, hairlines at `#232327`, grey text `#9A9AA2`, light grey `#E6E6EA`.
There is no colour accent. Emphasis is carried by contrast, weight and inversion
— the active chip is a white block with black text — which is how print film
criticism has always done it, and it leaves the posters as the only saturated
thing on the page. Light mode is a nine-line token override.

Exactly three type sizes (`--fs-lead` for the masthead, `--fs-body`, `--fs-caption`)
and two weights (400, 500) of Inter. Section headings sit at body size in medium
weight; hierarchy comes from rules and whitespace rather than a fourth size.
Hairline borders instead of shadows, 4px radii, 170ms transitions.

**Interaction quality.** Skeletons shaped like the content they replace, never a
bare spinner. Empty states that say what to do next rather than "no data". Toast
confirmation on every write. Keyboard accessible throughout: visible focus rings,
arrow keys and Enter in the autocomplete, Escape closes the drawer and the modal.
`prefers-reduced-motion` is respected. The theme is restored from `localStorage`
in a blocking script in `<head>`, so there is no flash of the wrong palette.

### Two deviations from the brief

**Custom CSS instead of Tailwind.** Tailwind's CDN build is a runtime JIT: it
scans the DOM and injects styles after first paint, which flashes, and it makes
"exactly three sizes, two weights, one accent" a matter of discipline rather than
something the stylesheet enforces. In `styles.css` there are literally three
`--fs-*` variables and a nine-step greyscale ramp. The component tree in
`app/js/` maps onto utility classes with no structural changes if you prefer.

**React from a CDN, no build step.** `npm install` is not part of running this
project, which means the interface needs an internet connection the first time
it loads. If unpkg is unreachable the page says so plainly and points at `/docs`;
the API is unaffected.

## Configuration

Everything tunable lives in `src/config.py`: paths, TF-IDF settings,
neighbourhood sizes, shrinkage, regularisation, SVD factors, the α thresholds,
candidate-pool size, the default MMR λ, mood→genre weights, and the evaluation
sweeps. Nothing is hard-coded elsewhere.

`.env` holds only secrets and bind settings (`TMDB_API_KEY`, `API_HOST`,
`API_PORT`) and is optional.

Code quality: type hints and docstrings on every public function, `logging`
rather than `print` in library code, vectorised numpy over Python loops, sparse
matrices throughout.

---

## Limitations, and what I would do next

**Sparsity.** ml-latest-small is ~1.7% dense and the synthetic fallback is much
denser than any real catalogue. Item-item CF degrades as density drops: below a
few co-ratings the shrinkage term dominates and predictions collapse toward the
baseline. *Next:* implicit-feedback signals (views, watchlist adds, dwell) to
densify the matrix, and ALS with confidence weighting rather than explicit-rating
CF.

**Cold start.** Ten onboarding ratings is a thin profile, and content similarity
over genres is coarse — "Sci-Fi + Thriller" describes both *Blade Runner* and
*Independence Day*. *Next:* richer item text (plot embeddings from a sentence
model over TMDB overviews), and a contextual bandit for the onboarding set so the
ten titles are chosen for information gain rather than popularity spread.

**Popularity bias.** It is measured and partially mitigated (MMR, novelty
sampling, the long-tail report) but not solved. The candidate generator still
tops up from the popular head, which puts a floor under how obscure any list can
get. *Next:* inverse-propensity weighting during training and an explicit
exploration quota per list.

**Offline evaluation only.** Every number here is a proxy. Precision@10 against a
chronological hold-out cannot tell you whether a user would have *enjoyed* a film
they never saw — absence of a rating is not a negative signal, and the held-out
set is biased toward what the existing system already surfaced. *Next:*
interleaving experiments and an A/B harness measuring watch-through rate, with
the offline table used only for pre-screening.

**Hybrid blending is a fixed schedule.** α depends on rating count alone. A user
with forty ratings all in one genre is a different problem from one with forty
spread across twelve, and the current rule treats them identically. *Next:* learn
the blend weights per user with a small logistic model on held-out interactions.

**Poster sourcing is best-effort, and unverified.** The Wikipedia slugs in
`src/catalogue.py` were written by hand and the machine this was built on had no
route to `wikipedia.org`, so the lookups have never actually run end to end here.
The failure mode is designed for — a stale slug falls through to the search API
and then to the drawn frame — but expect a handful of films to show the
placeholder until someone corrects the slug. `test_catalogue.py` checks the shape
of all 173 entries, not that the articles exist. Hotlinking Wikipedia's images is
fine for a local project and wrong for anything with traffic; a real deployment
should fetch once, store the files itself, and honour TMDB's attribution terms if
it uses that path instead. *Next:* a build-time `scripts/fetch_posters.py` that
resolves every slug, reports the misses, and caches the images into `data/`.

**The IMDb path is implemented but unverified against the live dumps.** This
machine has no route to `datasets.imdbws.com`, so `src/imdb.py` has never run
against the real 210 MB `title.basics`. What *is* verified: 30 tests drive the
parser with fixture TSVs in the published schema, covering the `\N` null
sentinel, unescaped quotes in titles (`"Crocodile" Dundee` — with pandas'
default quoting that row parses as `Crocodile Dundee`, quietly wrong, so the test
asserts the exact string rather than merely that the row survived), the six
exclusion rules, genre translation, chunked-vs-whole equivalence, and the
id join. The full pipeline was then rehearsed end to end against a stand-in
`catalogue.csv` in the real schema — training, enrichment, API and UI all read
IMDb columns correctly. What could still bite is a schema change at IMDb's end,
or the vote floor being wrong for your taste. *Next:* pin a checksum per dump and
fail loudly on an unexpected header.

**IMDb ratings and this dataset's ratings are different things.** The stars on a
card are the mean rating from *the users in the matrix*, out of five. "IMDb 8.4"
is the world's opinion out of ten. They are shown side by side and never merged,
because averaging them would produce a number that means nothing. Note also that
IMDb's own average is not a neutral ground truth — it is skewed by who chooses to
vote on IMDb.

**Neither enrichment path has run against a live API here.** No key exists in
this sandbox and there is no route to `omdbapi.com`, so `src/omdb.py` has been
driven only by recorded-shape payloads. Twenty tests cover the parts that fail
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
