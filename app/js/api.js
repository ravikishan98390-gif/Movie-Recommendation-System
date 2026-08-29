/* API client and small shared hooks.
   Everything talks to the FastAPI backend on the same origin by default; set
   window.API_BASE before this script to point the UI at a different host. */

(function () {
const API_BASE = window.API_BASE || "";

async function request(path, options = {}) {
  const res = await fetch(API_BASE + path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || body.error || detail;
    } catch (_) { /* non-JSON error body */ }
    const error = new Error(typeof detail === "string" ? detail : "Request failed");
    error.status = res.status;
    throw error;
  }
  return res.json();
}

const qs = (params) => {
  const search = new URLSearchParams();
  Object.entries(params || {}).forEach(([key, value]) => {
    if (value === null || value === undefined || value === "") return;
    if (Array.isArray(value)) value.forEach((v) => search.append(key, v));
    else search.append(key, value);
  });
  const str = search.toString();
  return str ? `?${str}` : "";
};

window.api = {
  health: () => request("/health"),
  genres: () => request("/genres"),
  moods: () => request("/moods"),
  search: (q, limit = 8) => request(`/movies/search${qs({ q, limit })}`),
  movie: (id) => request(`/movies/${id}`),
  similar: (id, n = 12) => request(`/recommend/similar/${id}${qs({ n })}`),
  recommend: (userId, params) => request(`/recommend/user/${userId}${qs(params)}`),
  byGenre: (genres, n = 24) => request(`/recommend/genre${qs({ genres, n })}`),
  surprise: (userId) => request(`/recommend/surprise/${userId}`),
  compare: (userId, a, b, n = 10) => request(`/recommend/compare/${userId}${qs({ a, b, n })}`),
  onboarding: (n = 10) => request(`/onboarding${qs({ n })}`),
  newUser: () => request("/users/new", { method: "POST" }),
  userRatings: (userId) => request(`/users/${userId}/ratings`),
  profile: (userId) => request(`/users/${userId}/profile`),
  rate: (user_id, movie_id, rating) =>
    request("/ratings", { method: "POST", body: JSON.stringify({ user_id, movie_id, rating }) }),
  rateBulk: (user_id, ratings) =>
    request("/ratings/bulk", { method: "POST", body: JSON.stringify({ user_id, ratings }) }),
  watchlist: (userId) => request(`/watchlist/${userId}`),
  addWatchlist: (user_id, movie_id) =>
    request("/watchlist", { method: "POST", body: JSON.stringify({ user_id, movie_id }) }),
  removeWatchlist: (userId, movieId) =>
    request(`/watchlist/${userId}/${movieId}`, { method: "DELETE" }),
  metrics: () => request("/metrics"),
};

/* ---------------------------------------------------------------- hooks */
const { useState, useEffect, useRef, useCallback, useMemo } = React;

/** Value that only updates after `delay` ms of quiet — used by the search box. */
window.useDebounced = function useDebounced(value, delay = 250) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
};

/** Theme toggle, persisted so a reload keeps the reader's choice. */
window.useTheme = function useTheme() {
  const [theme, setTheme] = useState(
    () => localStorage.getItem("cinegraph:theme") || "dark"
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("cinegraph:theme", theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = theme === "dark" ? "#12080a" : "#f3ead8";
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
};

/** Stable per-browser user id; allocated by the API on first visit. */
window.useUserId = function useUserId() {
  const [userId, setUserId] = useState(() => {
    const stored = localStorage.getItem("cg-user");
    return stored ? Number(stored) : null;
  });
  useEffect(() => {
    if (userId) return;
    window.api.newUser()
      .then(({ user_id }) => {
        localStorage.setItem("cg-user", String(user_id));
        setUserId(user_id);
      })
      .catch(() => setUserId(1)); // fall back to a dataset user rather than blocking
  }, [userId]);
  const switchUser = useCallback((id) => {
    localStorage.setItem("cg-user", String(id));
    setUserId(Number(id));
  }, []);
  return [userId, switchUser];
};

/** Escape-to-close, shared by the drawer and the onboarding modal. */
window.useEscape = function useEscape(active, onClose) {
  useEffect(() => {
    if (!active) return;
    const handler = (event) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [active, onClose]);
};
})();
