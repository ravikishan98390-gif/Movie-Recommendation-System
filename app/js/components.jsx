/* Reusable presentation components.
   Wrapped in an IIFE because these files are plain scripts, not modules. */
(function () {
const { useState, useEffect, useRef, useCallback, useMemo } = React;

/* ---------------------------------------------------------------- posters */
const PERFS = Array.from({ length: 9 });

/** A poster.
 *
 *  Artwork is resolved lazily through window.posters: TMDB when the server has
 *  a key, otherwise Wikipedia. Until it arrives - and permanently, if nothing
 *  is found - we draw a film frame with perforated edges and the title in the
 *  gate, so a missing image still looks deliberate.
 */
function Poster({ movie, children }) {
  const [src, setSrc] = useState(movie.poster || null);
  const [loaded, setLoaded] = useState(false);
  const failedRef = useRef(false);

  useEffect(() => {
    let live = true;
    failedRef.current = false;
    setSrc(movie.poster || null);
    setLoaded(false);
    if (!movie.poster && window.posters) {
      window.posters.resolve(movie).then((url) => {
        if (live && url) setSrc(url);
      });
    }
    return () => { live = false; };
  }, [movie.movieId, movie.poster]);

  const onError = () => {
    if (failedRef.current) { setSrc(null); return; }
    failedRef.current = true;
    setLoaded(false);
    if (window.posters) {
      window.posters.resolve(movie, { skipPoster: true }).then((url) => {
        if (url) setSrc(url);
        else setSrc(null);
      });
    } else {
      setSrc(null);
    }
  };

  return (
    <div className={"poster" + (loaded ? " has-art" : "")}>
      <div className="frame" aria-hidden="true">
        <span className="perf left">{PERFS.map((_, i) => <i key={i} />)}</span>
        <span className="frame-title">
          {movie.title}
          <span className="frame-year caption">{movie.year || "\u2014"}</span>
        </span>
        <span className="perf right">{PERFS.map((_, i) => <i key={i} />)}</span>
      </div>
      {src && (
        <img
          src={src}
          alt={`${movie.title} poster`}
          loading="lazy"
          referrerPolicy="no-referrer"
          className={loaded ? "loaded" : ""}
          style={{ position: "absolute", inset: 0 }}
          onLoad={() => setLoaded(true)}
          onError={onError}
        />
      )}
      {children}
    </div>
  );
}

/** Format a vote count the way a person would say it: 1.4M, 82k, 940. */
function compactCount(n) {
  if (n == null) return "";
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
  return String(n);
}

/** Two ratings, kept visibly distinct.
 *
 *  The stars are *this dataset's* average out of five - what the users in the
 *  ratings matrix thought. "IMDb 8.4" is the world's opinion out of ten, which
 *  comes from the IMDb dumps and is not on the same scale, so it is labelled
 *  rather than merged into the stars.
 */
function RatingLine({ movie }) {
  const value = movie.avgRating || 0;
  const full = Math.round(value);
  return (
    <span className="ratings caption">
      <span title={`${value.toFixed(2)} average from ${movie.nRatings} ratings in this dataset`}>
        <span aria-hidden="true" style={{ letterSpacing: "0.04em", color: "var(--text)" }}>
          {"\u2605".repeat(full)}
          <span style={{ color: "var(--grey-600)" }}>{"\u2605".repeat(5 - full)}</span>
        </span>{" "}
        {value.toFixed(1)}
        <span style={{ color: "var(--text-dim)" }}> · {movie.nRatings}</span>
      </span>
      {movie.imdbRating != null && (
        <span className="imdb" title={`IMDb: ${movie.imdbRating}/10 from ${movie.imdbVotes || 0} votes`}>
          IMDb {movie.imdbRating.toFixed(1)}
          {movie.imdbVotes ? (
            <span style={{ color: "var(--text-dim)" }}> · {compactCount(movie.imdbVotes)}</span>
          ) : null}
        </span>
      )}
    </span>
  );
}

/* ------------------------------------------------------------------ cards */
function MovieCard({ movie, onOpen }) {
  return (
    <button className="card ticket" onClick={() => onOpen(movie)}
            aria-label={`${movie.title}${movie.year ? `, ${movie.year}` : ""}. Open details.`}>
      <Poster movie={movie}>
        {movie.predicted != null && (
          <span className="badge" title="Predicted rating for you">
            {movie.predicted.toFixed(1)} for you
          </span>
        )}
        {movie.reason && <span className="reason">{movie.reason}</span>}
      </Poster>
      <div>
        <div className="card-title">{movie.title}</div>
        <div className="caption">{movie.year || "Year unknown"}</div>
      </div>
      <RatingLine movie={movie} />
      <div className="pills">
        {(movie.genres || []).slice(0, 2).map((g) => <span className="pill" key={g}>{g}</span>)}
      </div>
    </button>
  );
}

function CardGrid({ items, onOpen }) {
  return (
    <div className="grid">
      {items.map((m) => <MovieCard key={m.movieId} movie={m} onOpen={onOpen} />)}
    </div>
  );
}

/** Skeletons keep the layout stable while a request is in flight. */
function SkeletonGrid({ count = 12 }) {
  return (
    <div className="grid" aria-hidden="true">
      {Array.from({ length: count }).map((_, i) => (
        <div className="card" key={i} style={{ cursor: "default" }}>
          <div className="skeleton poster-sk" />
          <div className="skeleton line" style={{ width: "80%" }} />
          <div className="skeleton line" style={{ width: "45%" }} />
          <div className="skeleton line" style={{ width: "60%" }} />
        </div>
      ))}
    </div>
  );
}

function EmptyState({ title, body, action }) {
  return (
    <div className="empty">
      <p className="medium" style={{ color: "var(--text)" }}>{title}</p>
      <p style={{ maxWidth: "44ch" }}>{body}</p>
      {action}
    </div>
  );
}

/* ------------------------------------------------------------------ stars */
function Stars({ value, onRate, size = 20 }) {
  const [hover, setHover] = useState(0);
  const shown = hover || value || 0;
  return (
    <div className="stars" role="group" aria-label="Rate this movie">
      {[1, 2, 3, 4, 5].map((star) => (
        <button
          key={star}
          className={star <= shown ? "on" : ""}
          style={{ fontSize: size }}
          aria-label={`${star} star${star > 1 ? "s" : ""}`}
          aria-pressed={value === star}
          onMouseEnter={() => setHover(star)}
          onMouseLeave={() => setHover(0)}
          onClick={(e) => { e.stopPropagation(); onRate(star); }}
        >★</button>
      ))}
    </div>
  );
}

/* ----------------------------------------------------------------- toasts */
function Toasts({ toasts }) {
  return (
    <div className="toasts" aria-live="polite">
      {toasts.map((t) => (
        <div className="toast" key={t.id}>
          <span className="dot" />
          <span>{t.message}</span>
        </div>
      ))}
    </div>
  );
}

/* -------------------------------------------------------------- searchbox */
function SearchBox({ onOpen, placeholder = "Search the catalogue" }) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [suggestions, setSuggestions] = useState([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [loading, setLoading] = useState(false);
  const debounced = window.useDebounced(query, 220);
  const boxRef = useRef(null);

  useEffect(() => {
    if (debounced.trim().length < 2) { setResults([]); setSuggestions([]); return; }
    let cancelled = false;
    setLoading(true);
    window.api.search(debounced, 8)
      .then((data) => {
        if (cancelled) return;
        setResults(data.results || []);
        setSuggestions(data.suggestions || []);
        setOpen(true);
        setActive(-1);
      })
      .catch(() => { if (!cancelled) { setResults([]); setSuggestions([]); } })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [debounced]);

  useEffect(() => {
    const away = (e) => { if (boxRef.current && !boxRef.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, []);

  const choose = (movie) => { setOpen(false); setQuery(""); onOpen(movie); };

  const onKeyDown = (event) => {
    if (!open || !results.length) return;
    if (event.key === "ArrowDown") { event.preventDefault(); setActive((i) => (i + 1) % results.length); }
    else if (event.key === "ArrowUp") { event.preventDefault(); setActive((i) => (i - 1 + results.length) % results.length); }
    else if (event.key === "Enter") { event.preventDefault(); choose(results[active >= 0 ? active : 0]); }
    else if (event.key === "Escape") { setOpen(false); }
  };

  return (
    <div className="searchbox" ref={boxRef}>
      <span className="icon" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="11" cy="11" r="7" /><path d="M20 20l-3-3" />
        </svg>
      </span>
      <input
        type="search"
        value={query}
        placeholder={placeholder}
        aria-label="Search movies by title"
        autoComplete="off"
        onChange={(e) => setQuery(e.target.value)}
        onFocus={() => (results.length || suggestions.length) && setOpen(true)}
        onKeyDown={onKeyDown}
      />
      <span className="hint caption">{loading ? "…" : "↵"}</span>
      {open && (results.length > 0 || suggestions.length > 0) && (
        <div className="autocomplete" role="listbox">
          {results.map((movie, i) => (
            <button key={movie.movieId} role="option" aria-selected={i === active}
                    className={i === active ? "active" : ""}
                    onMouseEnter={() => setActive(i)} onClick={() => choose(movie)}>
              <span className="medium">{movie.title}</span>
              <span className="caption">{movie.year || ""}</span>
              <span className="spacer" />
              <span className="caption">{(movie.genres || []).slice(0, 2).join(" · ")}</span>
            </button>
          ))}
          {results.length === 0 && suggestions.length > 0 && (
            <div style={{ padding: "12px 14px" }}>
              <p className="caption" style={{ marginBottom: 8 }}>
                Nothing matched. Did you mean:
              </p>
              {suggestions.map((s) => (
                <button key={s.movieId} onClick={() => choose({ movieId: s.movieId, title: s.title })}>
                  <span>{s.title}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/* ----------------------------------------------------------------- drawer */
function MovieDrawer({ movieId, userId, onClose, onOpen, onRated, onToast, watchlistIds, onWatchlist }) {
  const [detail, setDetail] = useState(null);
  const [rating, setRating] = useState(0);
  const [error, setError] = useState(null);
  const [synopsis, setSynopsis] = useState(null);
  const closeRef = useRef(null);
  window.useEscape(!!movieId, onClose);

  useEffect(() => {
    if (!movieId) return;
    setDetail(null);
    setError(null);
    setSynopsis(null);
    window.api.movie(movieId)
      .then((d) => {
        setDetail(d);
        // No TMDB key means no overview from the server; Wikipedia has one.
        if (!d.overview && window.posters) {
          window.posters.describe(d).then((text) => text && setSynopsis(text));
        }
      })
      .catch((e) => setError(e.message));
    window.api.userRatings(userId)
      .then((rated) => {
        const mine = rated.find((r) => r.movieId === movieId);
        setRating(mine ? Math.round(mine.userRating) : 0);
      })
      .catch(() => setRating(0));
  }, [movieId, userId]);

  useEffect(() => { if (closeRef.current) closeRef.current.focus(); }, [movieId]);

  if (!movieId) return null;
  const saved = watchlistIds.includes(movieId);

  const rate = (stars) => {
    setRating(stars);
    window.api.rate(userId, movieId, stars)
      .then((ack) => { onToast(`Rating saved · ${ack.n_user_ratings} rated`); onRated(); })
      .catch((e) => onToast(e.message));
  };

  return (
    <React.Fragment>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-modal="true"
             aria-label={detail ? detail.title : "Movie details"}>
        <div className="drawer-head">
          <button className="icon-btn" onClick={onClose} ref={closeRef} aria-label="Close details">✕</button>
          <span className="caption">Feature</span>
          <span className="spacer" />
          <button className="icon-btn" onClick={() => onWatchlist(movieId, saved)}>
            {saved ? "On the list" : "Hold a seat"}
          </button>
        </div>

        {error && (
          <div className="drawer-body">
            <EmptyState title="That movie is not in the catalogue"
                        body="It may have been removed since the artifacts were built. Try searching for another title."
                        action={<button className="btn" onClick={onClose}>Back to browsing</button>} />
          </div>
        )}

        {!detail && !error && (
          <div className="drawer-body">
            <div className="row" style={{ alignItems: "flex-start", gap: 18 }}>
              <div className="drawer-poster"><div className="skeleton poster-sk" /></div>
              <div style={{ flex: 1, display: "grid", gap: 10 }}>
                <div className="skeleton line" style={{ width: "70%", height: 16 }} />
                <div className="skeleton line" style={{ width: "40%" }} />
                <div className="skeleton line" style={{ width: "90%" }} />
              </div>
            </div>
          </div>
        )}

        {detail && (
          <div className="drawer-body">
            <div className="row" style={{ alignItems: "flex-start", gap: 18 }}>
              <div className="drawer-poster"><Poster movie={detail} /></div>
              <div style={{ flex: 1, display: "grid", gap: 10 }}>
                <h2>{detail.title}</h2>
                <p className="caption">
                  {detail.year || "Year unknown"}
                  {detail.runtime ? ` · ${detail.runtime} min` : ""}
                  {detail.imdbId ? (
                    <React.Fragment>
                      {" · "}
                      <a href={`https://www.imdb.com/title/tt${String(detail.imdbId).padStart(7, "0")}/`}
                         target="_blank" rel="noopener noreferrer">View on IMDb</a>
                    </React.Fragment>
                  ) : null}
                </p>
                <RatingLine movie={detail} />
                <div className="pills">
                  {detail.genres.map((g) => <span className="pill" key={g}>{g}</span>)}
                </div>
                <div className="row" style={{ marginTop: 4 }}>
                  <Stars value={rating} onRate={rate} />
                  <span className="caption">{rating ? `You rated this ${rating}` : "Rate to improve your picks"}</span>
                </div>
              </div>
            </div>

            <div>
              <p className="eyebrow" style={{ marginBottom: 8 }}>Synopsis</p>
              <p style={{ color: detail.overview || synopsis ? "var(--text)" : "var(--text-muted)" }}>
                {detail.overview || synopsis ||
                  "Looking for a synopsis\u2026 add a TMDB_API_KEY to .env for cast and crew as well."}
              </p>
              {!detail.overview && synopsis && (
                <p className="caption" style={{ marginTop: 6 }}>From Wikipedia</p>
              )}
              {(detail.rottenTomatoes || detail.metascore || detail.rated) && (
                <div className="pills" style={{ marginTop: 10 }}>
                  {detail.rated && <span className="pill">{detail.rated}</span>}
                  {detail.rottenTomatoes && <span className="pill">RT {detail.rottenTomatoes}</span>}
                  {detail.metascore && <span className="pill">Metascore {detail.metascore}</span>}
                </div>
              )}
              {detail.director && <p className="caption" style={{ marginTop: 10 }}>Directed by {detail.director}</p>}
              {detail.awards && <p className="caption" style={{ marginTop: 4 }}>{detail.awards}</p>}
              {detail.cast && detail.cast.length > 0 && (
                <p className="caption" style={{ marginTop: 4 }}>With {detail.cast.slice(0, 4).join(", ")}</p>
              )}
            </div>

            <div>
              <p className="eyebrow" style={{ marginBottom: 10 }}>Also playing</p>
              {detail.similar.length === 0 ? (
                <p className="caption">Nothing close enough to suggest yet.</p>
              ) : (
                <div className="carousel">
                  {detail.similar.map((m) => (
                    <button className="card" key={m.movieId} onClick={() => onOpen(m)} style={{ padding: 8 }}>
                      <Poster movie={m} />
                      <div className="caption medium" style={{ color: "var(--text)" }}>{m.title}</div>
                      <div className="caption">{m.year} · ★ {(m.avgRating || 0).toFixed(1)}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </aside>
    </React.Fragment>
  );
}

/* ------------------------------------------------------------- onboarding */
function OnboardingModal({ userId, onDone, onSkip, onToast }) {
  const [movies, setMovies] = useState(null);
  const [ratings, setRatings] = useState({});
  const [saving, setSaving] = useState(false);
  window.useEscape(true, onSkip);

  useEffect(() => { window.api.onboarding(10).then(setMovies).catch(() => setMovies([])); }, []);

  const count = Object.keys(ratings).length;
  const submit = () => {
    setSaving(true);
    window.api.rateBulk(userId, ratings)
      .then(() => { onToast(`Profile built from ${count} ratings`); onDone(); })
      .catch((e) => { onToast(e.message); setSaving(false); });
  };

  return (
    <React.Fragment>
      <div className="scrim" onClick={onSkip} />
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="onb-title">
        <div className="modal-head">
          <p className="eyebrow">Take your seat</p>
          <h2 id="onb-title" style={{ marginTop: 8 }}>Rate a few pictures to begin</h2>
          <p className="caption" style={{ marginTop: 8, maxWidth: "56ch" }}>
            Ten well-known films, as different from each other as possible. Rate any you have
            seen — three is enough, and the programme updates when you close this.
          </p>
        </div>
        <div className="modal-body">
          {!movies && (
            <div className="grid">
              {Array.from({ length: 10 }).map((_, i) => (
                <div key={i}><div className="skeleton poster-sk" /></div>
              ))}
            </div>
          )}
          {movies && movies.length === 0 && (
            <EmptyState title="No starter titles available"
                        body="The catalogue looks empty. Run python train.py to build the artifacts, then reload." />
          )}
          {movies && movies.length > 0 && (
            <div className="grid">
              {movies.map((m) => (
                <div key={m.movieId} style={{ display: "grid", gap: 8 }}>
                  <Poster movie={m} />
                  <div className="caption medium" style={{ color: "var(--text)" }}>{m.title}</div>
                  <Stars value={ratings[m.movieId] || 0} size={16}
                         onRate={(stars) => setRatings((r) => ({ ...r, [m.movieId]: stars }))} />
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="modal-foot">
          <button className="btn primary" disabled={count === 0 || saving} onClick={submit}>
            {saving ? "Saving…" : `Build my profile (${count})`}
          </button>
          <button className="btn" onClick={onSkip}>Skip for now</button>
          <span className="spacer" />
          <span className="caption">Ratings are stored locally in SQLite</span>
        </div>
      </div>
    </React.Fragment>
  );
}

/* ------------------------------------------------------------------ charts */
function BarChart({ data, format = (v) => v }) {
  const max = Math.max(...data.map((d) => d.value), 1);
  return (
    <div className="bars">
      {data.map((d) => (
        <div className="bar-row" key={d.label}>
          <span className="caption">{d.label}</span>
          <span className="bar-track"><span className="bar-fill" style={{ width: `${(d.value / max) * 100}%` }} /></span>
          <span className="caption" style={{ textAlign: "right" }}>{format(d.value)}</span>
        </div>
      ))}
    </div>
  );
}

window.UI = { Poster, RatingLine, compactCount, MovieCard, CardGrid, SkeletonGrid, EmptyState, Stars, Toasts, SearchBox, MovieDrawer, OnboardingModal, BarChart };
})();
