/* The three screens: Discover, Watchlist, Insights. */
(function () {
const { useState, useEffect, useCallback, useMemo } = React;
const { CardGrid, SkeletonGrid, EmptyState, SearchBox, BarChart, Poster } = window.UI;

const METHOD_LABELS = { hybrid: "Hybrid", content: "Content", cf: "Item-CF", svd: "SVD", baseline: "Baseline" };
const DECADES = [
  { label: "Any year", min: null, max: null },
  { label: "2010s onward", min: 2010, max: null },
  { label: "2000s", min: 2000, max: 2009 },
  { label: "1990s", min: 1990, max: 1999 },
  { label: "1980s", min: 1980, max: 1989 },
  { label: "Before 1980", min: null, max: 1979 },
];

function Billboard({ movie, onOpen }) {
  if (!movie) return null;
  return (
    <button className="billboard" onClick={() => onOpen(movie)} type="button">
      <div className="billboard-poster"><Poster movie={movie} /></div>
      <div className="billboard-copy">
        <p className="eyebrow">Tonight's feature</p>
        <h2 className="billboard-title">{movie.title}</h2>
        <p className="caption billboard-meta">
          {movie.year || "Year unknown"}
          {(movie.genres || []).length ? ` · ${(movie.genres || []).slice(0, 3).join(" · ")}` : ""}
        </p>
        {movie.reason && <p className="lede">{movie.reason}</p>}
        <span className="btn primary">Open the feature</span>
      </div>
    </button>
  );
}

/* ================================================================ Discover */
function Discover({ userId, version, onOpen, onToast }) {
  const [method, setMethod] = useState("hybrid");
  const [diversity, setDiversity] = useState(0.3);
  const [mood, setMood] = useState(null);
  const [genre, setGenre] = useState("");
  const [decade, setDecade] = useState(0);
  const [minRating, setMinRating] = useState(0);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [genres, setGenres] = useState([]);
  const [moods, setMoods] = useState([]);

  useEffect(() => {
    window.api.genres().then((d) => setGenres(d.genres)).catch(() => setGenres([]));
    window.api.moods().then((d) => setMoods(d.moods)).catch(() => setMoods([]));
  }, []);

  useEffect(() => {
    if (!userId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    const window_ = DECADES[decade];
    window.api.recommend(userId, {
      method, n: 24, diversity, mood,
      genres: genre ? [genre] : [],
      min_year: window_.min, max_year: window_.max,
      min_rating: minRating || null,
    })
      .then((res) => { if (!cancelled) setData(res); })
      .catch((e) => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [userId, version, method, diversity, mood, genre, decade, minRating]);

  const surprise = () => {
    window.api.surprise(userId)
      .then((res) => { if (res.items.length) onOpen(res.items[0]); })
      .catch((e) => onToast(e.message));
  };

  const resetFilters = () => { setGenre(""); setDecade(0); setMinRating(0); setMood(null); };

  return (
    <React.Fragment>
      <section className="hero shell">
        <div className="hero-inner">
          <p className="eyebrow">Now showing</p>
          <h1>The house lights are down. Your programme is ready.</h1>
          <p className="lede">
            Four projectionists — content, collaborative filtering, matrix factorisation,
            and a blend of all three. Every pick comes with the reason it made the reel.
          </p>
          <SearchBox onOpen={onOpen} placeholder="Search the marquee…" />
        </div>
      </section>

      <div className="shell">
        <div className="controlbar">
          <div className="segmented" role="group" aria-label="Recommendation method">
            {Object.entries(METHOD_LABELS).map(([key, label]) => (
              <button key={key} aria-pressed={method === key} onClick={() => setMethod(key)}>{label}</button>
            ))}
          </div>

          <label className="slider">
            <span className="caption" style={{ whiteSpace: "nowrap" }}>Variety</span>
            <input type="range" min="0" max="1" step="0.05" value={diversity}
                   aria-label="Diversity: how far the list strays from the highest predicted ratings"
                   onChange={(e) => setDiversity(Number(e.target.value))} />
            <span className="caption" style={{ width: 30 }}>{Math.round(diversity * 100)}%</span>
          </label>

          <select value={genre} onChange={(e) => setGenre(e.target.value)} aria-label="Filter by genre">
            <option value="">All genres</option>
            {genres.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>

          <select value={decade} onChange={(e) => setDecade(Number(e.target.value))} aria-label="Filter by decade">
            {DECADES.map((d, i) => <option key={d.label} value={i}>{d.label}</option>)}
          </select>

          <select value={minRating} onChange={(e) => setMinRating(Number(e.target.value))}
                  aria-label="Minimum catalogue rating">
            <option value="0">Any rating</option>
            <option value="3">3.0+</option>
            <option value="3.5">3.5+</option>
            <option value="4">4.0+</option>
          </select>

          <span className="spacer" />
          <button className="icon-btn" onClick={surprise}>Surprise me</button>
        </div>

        <div className="row wrap" style={{ padding: "18px 0 6px", gap: 8 }}>
          <span className="caption" style={{ marginRight: 4 }}>Mood</span>
          {moods.map((m) => (
            <button key={m.name} className="chip" aria-pressed={mood === m.name}
                    onClick={() => setMood(mood === m.name ? null : m.name)}>{m.name}</button>
          ))}
        </div>

        {!loading && !error && data && data.items.length > 0 && (
          <Billboard movie={data.items[0]} onOpen={onOpen} />
        )}

        <div className="row wrap" style={{ padding: "22px 0 16px" }}>
          <h2>{mood ? `Something ${mood}` : "Also on the programme"}</h2>
          <span className="spacer" />
          {data && !loading && (
            <span className="caption">
              {data.n_user_ratings} ratings · blend α {data.alpha} ·
              {" "}{Math.round(data.long_tail_share * 100)}% long tail
              {data.cold_start ? " · cold start" : ""}
            </span>
          )}
        </div>

        {loading && <SkeletonGrid count={12} />}

        {!loading && error && (
          <EmptyState title="Could not load recommendations"
                      body={error}
                      action={<button className="btn" onClick={() => setMethod(method)}>Try again</button>} />
        )}

        {!loading && !error && data && data.items.length === 0 && (
          <EmptyState title="Nothing survived those filters"
                      body="The genre, decade and rating filters are narrow enough that no unseen movie qualifies. Widen one of them and the grid will fill back up."
                      action={<button className="btn" onClick={resetFilters}>Clear filters</button>} />
        )}

        {!loading && !error && data && data.items.length > 1 && (
          <CardGrid items={data.items.slice(1)} onOpen={onOpen} />
        )}
      </div>
    </React.Fragment>
  );
}

/* =============================================================== Watchlist */
function Watchlist({ userId, version, onOpen, onGoDiscover }) {
  const [items, setItems] = useState(null);
  useEffect(() => {
    if (!userId) return;
    setItems(null);
    window.api.watchlist(userId).then(setItems).catch(() => setItems([]));
  }, [userId, version]);

  return (
    <div className="shell" style={{ paddingTop: 40 }}>
      <p className="eyebrow">Held tickets</p>
      <div className="row" style={{ padding: "10px 0 22px" }}>
        <h2>Your stub</h2>
        <span className="spacer" />
        {items && <span className="caption">{items.length} saved</span>}
      </div>
      {!items && <SkeletonGrid count={6} />}
      {items && items.length === 0 && (
        <EmptyState title="Nothing saved yet"
                    body="Open any movie and choose Save. Everything you keep here stays with this browser."
                    action={<button className="btn primary" onClick={onGoDiscover}>Find something to watch</button>} />
      )}
      {items && items.length > 0 && <CardGrid items={items} onOpen={onOpen} />}
    </div>
  );
}

/* ================================================================ Insights */
function MetricsTable({ rows, topK }) {
  const columns = [
    ["rmse", "RMSE", "min"], ["mae", "MAE", "min"],
    [`precision@${topK}`, `P@${topK}`, "max"], [`recall@${topK}`, `R@${topK}`, "max"],
    [`ndcg@${topK}`, `NDCG@${topK}`, "max"], ["coverage", "Coverage", "max"],
    ["diversity", "Diversity", "max"], ["avg_popularity", "Avg pop.", "min"],
  ];
  const best = {};
  columns.forEach(([key, , dir]) => {
    const values = rows.map((r) => r[key]).filter((v) => typeof v === "number" && !Number.isNaN(v));
    if (values.length) best[key] = dir === "min" ? Math.min(...values) : Math.max(...values);
  });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            {columns.map(([key, label]) => <th key={key}>{label}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.model}>
              <td className="medium">{row.model}</td>
              {columns.map(([key]) => (
                <td key={key} className={row[key] === best[key] ? "best" : ""}>
                  {typeof row[key] === "number" ? row[key].toFixed(4) : "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Comparison({ userId, onOpen }) {
  const [a, setA] = useState("cf");
  const [b, setB] = useState("content");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const run = useCallback(() => {
    if (!userId) return;
    setLoading(true);
    window.api.compare(userId, a, b, 8)
      .then(setResult).catch(() => setResult(null)).finally(() => setLoading(false));
  }, [userId, a, b]);

  useEffect(() => { run(); }, [run]);

  return (
    <div className="panel">
      <div className="row wrap" style={{ marginBottom: 18 }}>
        <div>
          <p className="eyebrow">Side by side</p>
          <h2 style={{ marginTop: 8 }}>Two methods, one user</h2>
        </div>
        <span className="spacer" />
        <select value={a} onChange={(e) => setA(e.target.value)} aria-label="First method">
          {Object.entries(METHOD_LABELS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
        <select value={b} onChange={(e) => setB(e.target.value)} aria-label="Second method">
          {Object.entries(METHOD_LABELS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
        {result && <span className="overlap"><span className="medium">{result.overlap_pct}%</span><span className="caption">overlap</span></span>}
      </div>

      {loading && <SkeletonGrid count={4} />}
      {!loading && result && (
        <div className="compare-grid">
          {[["a", a], ["b", b]].map(([side, key]) => (
            <div key={side}>
              <p className="caption medium" style={{ marginBottom: 10, color: "var(--text)" }}>{METHOD_LABELS[key]}</p>
              <div className="grid" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
                {result[side].items.slice(0, 6).map((m) => (
                  <window.UI.MovieCard key={m.movieId} movie={m} onOpen={onOpen} />
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
      {!loading && !result && (
        <EmptyState title="Comparison unavailable"
                    body="Rate a few movies first — with no history both methods fall back to the same popularity ordering." />
      )}
    </div>
  );
}

function Insights({ userId, version, onOpen }) {
  const [metrics, setMetrics] = useState(null);
  const [profile, setProfile] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => { window.api.metrics().then(setMetrics).catch(() => setFailed(true)); }, []);
  useEffect(() => {
    if (!userId) return;
    window.api.profile(userId).then(setProfile).catch(() => setProfile(null));
  }, [userId, version]);

  const histogram = useMemo(() => {
    if (!profile) return [];
    return Object.entries(profile.rating_histogram)
      .sort((x, y) => Number(x[0]) - Number(y[0]))
      .map(([label, value]) => ({ label: `${label} ★`, value }));
  }, [profile]);

  const affinity = useMemo(
    () => (profile ? profile.genre_affinity.map((g) => ({ label: g.genre, value: g.weight })) : []),
    [profile]
  );

  return (
    <div className="shell stack-l" style={{ paddingTop: 40 }}>
      <div>
        <p className="eyebrow">In the booth</p>
        <h2 style={{ marginTop: 10 }}>Projection notes</h2>
      </div>

      <div className="compare-grid">
        <div className="panel">
          <p className="eyebrow" style={{ marginBottom: 14 }}>Your ratings</p>
          {!profile && <div className="skeleton line" style={{ height: 120 }} />}
          {profile && histogram.length === 0 && (
            <EmptyState title="No ratings yet"
                        body="Rate a few movies and this chart will show how generous a rater you are." />
          )}
          {profile && histogram.length > 0 && <BarChart data={histogram} />}
        </div>
        <div className="panel">
          <p className="eyebrow" style={{ marginBottom: 14 }}>Genres you reward</p>
          {!profile && <div className="skeleton line" style={{ height: 120 }} />}
          {profile && affinity.length === 0 && (
            <EmptyState title="Nothing to break down"
                        body="Your genre mix appears once you have rated something." />
          )}
          {profile && affinity.length > 0 && <BarChart data={affinity} format={(v) => v.toFixed(0)} />}
        </div>
      </div>

      <Comparison userId={userId} onOpen={onOpen} />

      <div className="panel">
        <p className="eyebrow">Offline evaluation</p>
        <div className="row wrap" style={{ margin: "10px 0 6px" }}>
          <h2>Model comparison</h2>
          <span className="spacer" />
          {metrics && (
            <span className="caption">
              {metrics.dataset.source} · {metrics.dataset.movies} movies · {metrics.dataset.ratings} ratings ·
              {" "}{metrics.dataset.density_pct}% dense
            </span>
          )}
        </div>
        <p className="caption" style={{ maxWidth: "72ch", marginBottom: 18 }}>
          Chronological split, so nothing in training post-dates the test set. Best value in each
          column is highlighted. Coverage and average popularity are there to catch a model that
          scores well by recommending the same blockbusters to everyone.
        </p>
        {failed && (
          <EmptyState title="No metrics on disk"
                      body="Run python train.py to fit the models and write artifacts/metrics.json, then reload this page." />
        )}
        {!failed && !metrics && <div className="skeleton line" style={{ height: 160 }} />}
        {metrics && <MetricsTable rows={metrics.comparison} topK={metrics.top_k} />}
        {metrics && (
          <p className="caption" style={{ marginTop: 16 }}>
            Tuned on the training split: k = {metrics.tuning.best_k} neighbours,
            {" "}{metrics.tuning.best_components} SVD factors.
          </p>
        )}
        {metrics && metrics.plots && metrics.plots.length > 0 && (
          <div className="compare-grid" style={{ marginTop: 20 }}>
            {metrics.plots.map((name) => (
              <img key={name} src={`/plots/${name}`} alt={name.replace(/[_-]/g, " ").replace(".png", "")}
                   style={{ width: "100%", borderRadius: "var(--radius)", border: "1px solid var(--line)" }} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

window.Pages = { Discover, Watchlist, Insights };
})();
