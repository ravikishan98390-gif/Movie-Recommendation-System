/* Poster resolution.
 *
 * Wikipedia's image API hides most film posters (fair-use), which is why many
 * cards used to render as empty frames. Sources, in order:
 *
 *   1. `movie.poster` — TMDB/OMDb, when the server has a key.
 *   2. Apple iTunes Search — keyless, CORS-enabled commercial artwork.
 *   3. Wikipedia REST / search — still useful for a synopsis, sometimes art.
 *   4. Same-origin `/artwork` — server-side iTunes lookup if the browser is blocked.
 *
 * Empty results are not written to localStorage, so a network blip does not
 * permanently hide a poster. Requests are queued to stay polite.
 */
(function () {
  const REST = "https://en.wikipedia.org/api/rest_v1/page/summary/";
  const API = "https://en.wikipedia.org/w/api.php";
  const ITUNES = "https://itunes.apple.com/search";
  const STORAGE_KEY = "cinegraph:posters:v3";
  const THUMB_WIDTH = 480;
  const MAX_PARALLEL = 6;
  const TIMEOUT_MS = 8000;

  /** movieId -> {u: url|"", x: extract|""} */
  const cache = new Map();
  const inFlight = new Map();

  let queue = [];
  let active = 0;

  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    Object.entries(saved).forEach(([k, v]) => {
      if (v && v.u) cache.set(k, v);
    });
  } catch (err) {
    /* corrupt storage should not blank the grid */
  }

  let flushTimer = null;
  function persist() {
    clearTimeout(flushTimer);
    flushTimer = setTimeout(() => {
      try {
        const keep = {};
        cache.forEach((v, k) => { if (v && v.u) keep[k] = v; });
        localStorage.setItem(STORAGE_KEY, JSON.stringify(keep));
      } catch (err) {
        /* quota / private mode */
      }
    }, 400);
  }

  function pump() {
    while (active < MAX_PARALLEL && queue.length) {
      const job = queue.shift();
      active += 1;
      job().finally(() => {
        active -= 1;
        pump();
      });
    }
  }

  function enqueue(job) {
    return new Promise((resolve) => {
      queue.push(() => job().then(resolve, () => resolve(null)));
      pump();
    });
  }

  async function getJSON(url) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
      const res = await fetch(url, { signal: controller.signal, credentials: "omit" });
      if (!res.ok) return null;
      return await res.json();
    } catch (err) {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  function upscaleWiki(url) {
    return url ? url.replace(/\/\d+px-/, `/${THUMB_WIDTH}px-`) : url;
  }

  function upscaleITunes(url) {
    return url ? url.replace(/\d+x\d+bb/g, "600x900bb") : url;
  }

  function shorten(text) {
    if (!text) return "";
    const clean = text.replace(/\s+/g, " ").trim();
    if (clean.length <= 420) return clean;
    const cut = clean.slice(0, 420);
    const stop = cut.lastIndexOf(". ");
    return (stop > 200 ? cut.slice(0, stop + 1) : cut.trim() + "\u2026");
  }

  function norm(s) {
    return String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  }

  function scoreITunes(row, title, year) {
    const name = norm(row.trackName || row.collectionName);
    const want = norm(title);
    if (!name || !row.artworkUrl100) return -1;
    let score = 0;
    if (name === want) score += 12;
    else if (name.includes(want) || want.includes(name)) score += 6;
    else {
      const overlap = want.split(" ").filter((w) => w.length > 2 && name.includes(w));
      if (overlap.length < 1) return -1;
      score += overlap.length;
    }
    if (year && row.releaseDate) {
      const y = Number(String(row.releaseDate).slice(0, 4));
      if (y === year) score += 8;
      else if (Math.abs(y - year) === 1) score += 3;
    }
    return score;
  }

  function pickITunes(data, title, year) {
    const rows = (data && data.results) || [];
    let best = null;
    let bestScore = 0;
    rows.forEach((row) => {
      const s = scoreITunes(row, title, year);
      if (s > bestScore) {
        bestScore = s;
        best = row;
      }
    });
    if (!best) best = rows.find((r) => r.artworkUrl100) || null;
    if (!best) return null;
    return { u: upscaleITunes(best.artworkUrl100), x: "" };
  }

  async function fromITunes(title, year) {
    const terms = [];
    if (year) terms.push(`${title} ${year}`);
    terms.push(title);
    const seen = new Set();
    for (const term of terms) {
      if (seen.has(term)) continue;
      seen.add(term);
      const url =
        `${ITUNES}?media=movie&entity=movie&limit=8&term=${encodeURIComponent(term)}`;
      const data = await getJSON(url);
      const picked = pickITunes(data, title, year);
      if (picked && picked.u) return picked;
    }
    return null;
  }

  async function fromSlug(slug) {
    const data = await getJSON(REST + encodeURIComponent(slug));
    if (!data) return null;
    return {
      u: data.thumbnail ? upscaleWiki(data.thumbnail.source) : "",
      x: shorten(data.extract),
    };
  }

  async function fromSearch(title, year) {
    const term = `${title} ${year || ""} film`.trim();
    const url =
      `${API}?action=query&format=json&origin=*&generator=search` +
      `&gsrsearch=${encodeURIComponent(term)}&gsrlimit=1` +
      `&prop=pageimages|extracts&piprop=thumbnail&pithumbsize=${THUMB_WIDTH}` +
      `&exintro=1&explaintext=1&exlimit=1`;
    const data = await getJSON(url);
    const pages = data && data.query && data.query.pages;
    if (!pages) return null;
    const page = Object.values(pages)[0];
    if (!page) return null;
    return {
      u: page.thumbnail ? page.thumbnail.source : "",
      x: shorten(page.extract),
    };
  }

  async function fromServer(title, year) {
    const qs = `title=${encodeURIComponent(title)}${year ? `&year=${year}` : ""}`;
    const data = await getJSON(`/artwork?${qs}`);
    if (data && data.url) return { u: data.url, x: "" };
    return null;
  }

  function lookup(movie) {
    const key = String(movie.movieId);
    if (cache.has(key) && cache.get(key).u) return Promise.resolve(cache.get(key));
    if (inFlight.has(key)) return inFlight.get(key);

    const task = enqueue(async () => {
      // Server endpoint tries iTunes + OMDb, so it is the fastest single call.
      let found = await fromServer(movie.title, movie.year);

      if (!found || !found.u) {
        found = await fromITunes(movie.title, movie.year);
      }

      // Wikipedia rarely returns fair-use posters; only ask when we still
      // have no image, so the grid is not blocked on a second round trip.
      if (!found || !found.u) {
        let wiki = movie.wiki ? await fromSlug(movie.wiki) : null;
        if (!wiki || !wiki.u) {
          const searched = await fromSearch(movie.title, movie.year);
          if (searched && (searched.u || !wiki)) wiki = searched;
        }
        if (wiki) found = { u: wiki.u || "", x: wiki.x || "" };
      }

      const record = { u: (found && found.u) || "", x: (found && found.x) || "" };
      if (record.u) {
        cache.set(key, record);
        persist();
      }
      return record;
    }).then((r) => r || { u: "", x: "" })
      .finally(() => inFlight.delete(key));

    inFlight.set(key, task);
    return task;
  }

  /**
   * @param {{movieId:number, title:string, year:?number, wiki:?string, poster:?string}} movie
   * @param {{skipPoster?: boolean}} [opts]
   */
  function resolve(movie, opts) {
    if (!movie) return Promise.resolve(null);
    if (!(opts && opts.skipPoster) && movie.poster) return Promise.resolve(movie.poster);
    return lookup(movie).then((r) => r.u || null);
  }

  function describe(movie) {
    if (!movie) return Promise.resolve(null);
    return lookup(movie).then(async (r) => {
      if (r.x) return r.x;
      let wiki = movie.wiki ? await fromSlug(movie.wiki) : null;
      if (!wiki || !wiki.x) wiki = await fromSearch(movie.title, movie.year);
      return (wiki && wiki.x) || null;
    });
  }

  function clear() {
    cache.clear();
    try {
      localStorage.removeItem(STORAGE_KEY);
      localStorage.removeItem("cinegraph:posters:v1");
      localStorage.removeItem("cinegraph:posters:v2");
    } catch (err) {
      /* nothing to do */
    }
  }

  window.posters = { resolve, describe, clear };
})();
