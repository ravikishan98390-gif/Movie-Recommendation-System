/* Application shell: navigation, theme, and the shared drawer / modal / toast layer. */
(function () {
const { useState, useEffect, useCallback } = React;
const { Toasts, MovieDrawer, OnboardingModal } = window.UI;
const { Discover, Watchlist, Insights } = window.Pages;

const PAGES = [
  { key: "discover", label: "Programme" },
  { key: "watchlist", label: "Ticket stub" },
  { key: "insights", label: "Projection" },
];

function App() {
  const [theme, toggleTheme] = window.useTheme();
  const [userId, switchUser] = window.useUserId();
  const [page, setPage] = useState("discover");
  const [openMovieId, setOpenMovieId] = useState(null);
  const [toasts, setToasts] = useState([]);
  const [version, setVersion] = useState(0);          // bumped to refetch after a write
  const [watchlistIds, setWatchlistIds] = useState([]);
  const [onboarding, setOnboarding] = useState(false);
  const [checked, setChecked] = useState(false);

  const toast = useCallback((message) => {
    const id = Math.random().toString(36).slice(2);
    setToasts((list) => [...list, { id, message }]);
    setTimeout(() => setToasts((list) => list.filter((t) => t.id !== id)), 2600);
  }, []);

  // A brand-new visitor with no ratings gets the onboarding modal once.
  useEffect(() => {
    if (!userId || checked) return;
    window.api.profile(userId)
      .then((p) => { if (p.n_ratings === 0 && !localStorage.getItem("cg-onboarded")) setOnboarding(true); })
      .catch(() => {})
      .finally(() => setChecked(true));
  }, [userId, checked]);

  useEffect(() => {
    if (!userId) return;
    window.api.watchlist(userId)
      .then((items) => setWatchlistIds(items.map((i) => i.movieId)))
      .catch(() => setWatchlistIds([]));
  }, [userId, version]);

  const onWatchlist = useCallback((movieId, saved) => {
    const action = saved
      ? window.api.removeWatchlist(userId, movieId)
      : window.api.addWatchlist(userId, movieId);
    action
      .then(() => { toast(saved ? "Removed from watchlist" : "Saved to watchlist"); setVersion((v) => v + 1); })
      .catch((e) => toast(e.message));
  }, [userId, toast]);

  const finishOnboarding = useCallback(() => {
    localStorage.setItem("cg-onboarded", "1");
    setOnboarding(false);
    setVersion((v) => v + 1);
  }, []);

  if (!userId) {
    return (
      <div className="shell" style={{ paddingTop: 120 }}>
        <div className="skeleton line" style={{ width: 220, height: 18, marginBottom: 14 }} />
        <div className="skeleton line" style={{ width: 380 }} />
      </div>
    );
  }

  return (
    <div className="site">
      <div className="grain" aria-hidden="true" />
      <div className="filmstrip-edge top" aria-hidden="true" />
      <header className="topbar">
        <div className="marquee-lights" aria-hidden="true">
          {Array.from({ length: 28 }).map((_, i) => <i key={i} />)}
        </div>
        <div className="shell">
        <span className="wordmark">
          <span className="reel" />
          <span>
            <span className="wordmark-name">Cinegraph</span>
            <span className="wordmark-sub">Grand cinema</span>
          </span>
        </span>
        <nav className="nav" aria-label="Sections">
          {PAGES.map((p) => (
            <button key={p.key} onClick={() => setPage(p.key)}
                    aria-current={page === p.key ? "page" : undefined}>{p.label}</button>
          ))}
        </nav>
        <span className="spacer" />
        <button className="icon-btn" onClick={() => setOnboarding(true)}>Rate 10 films</button>
        <label className="icon-btn" title="Switch dataset user" style={{ padding: "0 8px 0 12px" }}>
          <span className="caption">seat</span>
          <input
            type="number"
            min="1"
            value={userId}
            onChange={(e) => e.target.value && switchUser(e.target.value)}
            aria-label="Active user id"
            style={{ width: 68, background: "transparent", border: "none", outline: "none" }}
          />
        </label>
        <button className="icon-btn" onClick={toggleTheme}
                aria-label={`Switch to ${theme === "dark" ? "matinee" : "night"} mode`}>
          {theme === "dark" ? "☾" : "☀"}
        </button>
        </div>
      </header>

      <main className="house">
        {page === "discover" && (
          <Discover userId={userId} version={version} onOpen={(m) => setOpenMovieId(m.movieId)} onToast={toast} />
        )}
        {page === "watchlist" && (
          <Watchlist userId={userId} version={version} onOpen={(m) => setOpenMovieId(m.movieId)}
                     onGoDiscover={() => setPage("discover")} />
        )}
        {page === "insights" && (
          <Insights userId={userId} version={version} onOpen={(m) => setOpenMovieId(m.movieId)} />
        )}
      </main>

      <footer className="house-foot">
        <div className="shell row wrap" style={{ gap: 18 }}>
          <span className="caption">
            Cinegraph · a house of four models over one catalogue
          </span>
          <span className="spacer" />
          <a className="caption" href="/docs">API reference</a>
        </div>
      </footer>
      <div className="filmstrip-edge bottom" aria-hidden="true" />

      <MovieDrawer
        movieId={openMovieId}
        userId={userId}
        watchlistIds={watchlistIds}
        onWatchlist={onWatchlist}
        onClose={() => setOpenMovieId(null)}
        onOpen={(m) => setOpenMovieId(m.movieId)}
        onRated={() => setVersion((v) => v + 1)}
        onToast={toast}
      />

      {onboarding && (
        <OnboardingModal userId={userId} onDone={finishOnboarding}
                         onSkip={() => { localStorage.setItem("cg-onboarded", "1"); setOnboarding(false); }}
                         onToast={toast} />
      )}

      <Toasts toasts={toasts} />
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
})();
