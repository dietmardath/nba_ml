// NBA Value Picks — Elo probabilities + market odds value detection.
// Model state comes from the repo's data/ratings.json (rebuilt nightly);
// schedules and results come from ESPN's public API; quotes via our
// serverless proxy (/api/odds) so the key never reaches the browser.

const RATINGS_URL =
  "https://raw.githubusercontent.com/dietmardath/nba_ml/main/data/ratings.json";
// Local dev: test-server.mjs serves captured scoreboard snapshots so the
// app can be developed without network access to ESPN.
const ESPN_URL = (d) =>
  ["localhost", "127.0.0.1"].includes(location.hostname)
    ? `/espn-stub?dates=${d}`
    : `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=${d}`;
const ODDS_URL = "/api/odds";

const EDGE_MIN = 0.03;        // flag a value bet at >=3% over de-vigged market prob
const MAX_PICKS_PER_DAY = 3;  // flat-stake discipline
const PICK_THRESHOLD = 0.67;  // high-confidence highlight
const BETS_KEY = "nba-bets-v1";
const SCORES_KEY = "nba-scores-v1";

// ---------------------------------------------------------------- state
let ratings = null;
let view = "games";
let dateET = todayET();
let teamFilter = "";
let games = [];
let quotaRemaining = null;
let bets = readJSON(BETS_KEY, []);
let scoreCache = readJSON(SCORES_KEY, {});

const $ = (sel) => document.querySelector(sel);
const viewEl = $("#view");

// ---------------------------------------------------------------- helpers
function readJSON(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
  catch { return fallback; }
}
function writeJSON(key, value) {
  localStorage.setItem(key, JSON.stringify(value));
}

function todayET() {
  return fmtET(new Date(), { year: "numeric", month: "2-digit", day: "2-digit" });
}

function fmtET(date, options) {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: "America/New_York", ...options,
  }).format(date);
}

function etDateOf(iso) {
  return fmtET(new Date(iso), { year: "numeric", month: "2-digit", day: "2-digit" });
}

function etTimeOf(iso) {
  return fmtET(new Date(iso), { hour: "numeric", minute: "2-digit", hour12: true });
}

function prettyDate(ymd) {
  const [y, m, d] = ymd.split("-").map(Number);
  return new Date(y, m - 1, d).toLocaleDateString("en-US", {
    weekday: "short", month: "short", day: "numeric",
  });
}

function shiftDate(ymd, days) {
  const [y, m, d] = ymd.split("-").map(Number);
  const dt = new Date(y, m - 1, d + days);
  return `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, "0")}-${String(dt.getDate()).padStart(2, "0")}`;
}

function eloProbHome(home, away) {
  const t = ratings.teams;
  const eloH = t[home]?.elo ?? ratings.initial_rating;
  const eloA = t[away]?.elo ?? ratings.initial_rating;
  const advH = t[home]?.home_advantage ?? 80;
  const diff = eloH + advH - eloA;
  return 1 / (1 + Math.pow(10, -diff / 400));
}

// Piecewise-linear recalibration from the backtested table:
// the raw model is overconfident below ~80%, so display honest numbers.
function calibrate(p) {
  const table = (ratings.calibration || [])
    .map((c) => [c.avg_model_prob, c.actual_win_rate])
    .sort((a, b) => a[0] - b[0]);
  if (p >= 0.5) {
    if (!table.length) return p;
    for (let i = 0; i < table.length; i++) {
      const [x0, y0] = table[i];
      if (p <= x0 || i === table.length - 1) {
        const [x1, y1] = table[Math.min(i + 1, table.length - 1)];
        const t = x1 > x0 ? (p - x0) / (x1 - x0) : 0;
        return clamp(y0 + t * (y1 - y0), 0.5, 0.97);
      }
    }
  }
  return 1 - calibrate(1 - p);
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const pct = (p, digits = 1) => `${(p * 100).toFixed(digits)}%`;
// ESPN returns competitor scores as plain strings ("119") or objects.
const scoreOf = (c) => {
  if (c.score == null) return "";
  if (typeof c.score === "object") return c.score.displayValue ?? String(c.score.value ?? "");
  return String(c.score);
};

// ---------------------------------------------------------------- loading
async function loadRatings(force = false) {
  if (ratings && !force) return ratings;
  const res = await fetch(RATINGS_URL);
  if (!res.ok) throw new Error(`ratings fetch failed: ${res.status}`);
  ratings = await res.json();
  populateTeamFilter();
  return ratings;
}

async function loadOdds() {
  try {
    const res = await fetch(ODDS_URL);
    if (!res.ok) throw new Error(String(res.status));
    quotaRemaining = res.headers.get("x-quota-remaining");
    const events = await res.json();
    const map = new Map();
    for (const ev of events) {
      const key = `${ev.away_team}|${ev.home_team}`;
      const best = {};
      for (const book of ev.bookmakers || []) {
        const market = (book.markets || []).find((m) => m.key === "h2h");
        for (const out of market?.outcomes || []) {
          if (!(out.name in best) || out.price > best[out.name]) {
            best[out.name] = out.price;
          }
        }
      }
      map.set(key, { best, commence: ev.commence_time });
    }
    return map;
  } catch {
    quotaRemaining = null;
    return new Map();
  }
}

async function loadDay() {
  const [espnRes, oddsMap] = await Promise.all([
    fetch(ESPN_URL(dateET.replaceAll("-", ""))).then((r) => r.json()),
    loadOdds(),
  ]);
  games = (espnRes.events || []).map((ev) => {
    const comp = ev.competitions[0];
    const home = comp.competitors.find((c) => c.homeAway === "home");
    const away = comp.competitors.find((c) => c.homeAway === "away");
    const state = ev.status?.type?.state ?? "pre";
    const quotes = oddsMap.get(`${away.team.displayName}|${home.team.displayName}`)?.best ?? {};

    const rawH = eloProbHome(home.team.displayName, away.team.displayName);
    const probH = calibrate(rawH);
    const probA = 1 - probH;

    const impH = quotes[home.team.displayName] ? 1 / quotes[home.team.displayName] : null;
    const impA = quotes[away.team.displayName] ? 1 / quotes[away.team.displayName] : null;
    const overround = impH != null && impA != null ? impH + impA : null;
    const fairH = overround ? impH / overround : null;
    const fairA = overround ? impA / overround : null;
    const edgeH = fairH != null ? probH - fairH : null;
    const edgeA = fairA != null ? probA - fairA : null;

    const value =
      state === "pre"
        ? [
            { team: home.team.displayName, prob: probH, odds: quotes[home.team.displayName], edge: edgeH },
            { team: away.team.displayName, prob: probA, odds: quotes[away.team.displayName], edge: edgeA },
          ]
            .filter((s) => s.odds && s.edge >= EDGE_MIN)
            .sort((a, b) => b.edge - a.edge)[0] ?? null
        : null;

    return {
      id: ev.id,
      date: dateET,
      home: home.team.displayName,
      away: away.team.displayName,
      time: etTimeOf(ev.date),
      state,
      statusText: ev.status?.type?.shortDetail ?? "",
      scoreH: state !== "pre" ? scoreOf(home) : "",
      scoreA: state !== "pre" ? scoreOf(away) : "",
      probH, probA, quotes, fairH, fairA, edgeH, edgeA, value,
      highConf: Math.max(probH, probA) >= PICK_THRESHOLD,
    };
  });
  if (teamFilter) {
    games = games.filter((g) => g.home === teamFilter || g.away === teamFilter);
  }
  render();
}

// ---------------------------------------------------------------- rendering
function render() {
  const quota = $("#quota");
  quota.textContent = quotaRemaining != null ? `${quotaRemaining} odds req left` : "";

  if (!games.length) {
    viewEl.innerHTML = "";
    const n = document.createElement("p");
    n.className = "notice";
    n.textContent = `No NBA games on ${prettyDate(dateET)}.`;
    viewEl.appendChild(n);
    return;
  }
  if (view === "track") return renderTrack();

  viewEl.innerHTML = "";
  const list = view === "value" ? games.filter((g) => g.value) : games;
  if (view === "value") {
    const label = document.createElement("p");
    label.className = "sectionlabel";
    label.textContent = `${list.length} value bet${list.length === 1 ? "" : "s"} · model ≥ market + ${pct(EDGE_MIN, 0)} · max ${MAX_PICKS_PER_DAY}/day`;
    viewEl.appendChild(label);
  }
  if (!list.length) {
    const n = document.createElement("p");
    n.className = "notice";
    n.textContent = view === "value" ? "No value bets on this date." : "Nothing here.";
    viewEl.appendChild(n);
    return;
  }
  for (const g of list) viewEl.appendChild(gameRow(g));
}

function gameRow(g) {
  const node = $("#game-row-tpl").content.firstElementChild.cloneNode(true);
  if (g.state === "post") node.classList.add("done");
  const probHomeWins = g.probH >= g.probA;
  node.querySelector(".team.away").textContent = g.away;
  node.querySelector(".team.home").textContent = g.home;
  node.querySelector(".team." + (probHomeWins ? "home" : "away")).classList.add("fav");
  const status = node.querySelector(".status");
  status.textContent = g.state === "pre" ? g.time : g.state === "in" ? "LIVE" : "Final";
  node.querySelector(".score").textContent =
    g.state !== "pre" ? `${g.scoreA} - ${g.scoreH}` : "";

  const sides = node.querySelector(".sides");
  for (const side of [
    { name: g.away, prob: g.probA, odds: g.quotes[g.away], edge: g.edgeA, fav: !probHomeWins },
    { name: g.home, prob: g.probH, odds: g.quotes[g.home], edge: g.edgeH, fav: probHomeWins },
  ]) {
    const row = document.createElement("div");
    row.className = "side" + (side.fav ? " favorite" : "");
    const flag =
      side.fav && g.highConf ? `<span class="pickflag">≥67%</span>` : "";
    const edgeHtml =
      side.edge != null
        ? side.edge >= EDGE_MIN
          ? `<span class="edgepill">+${pct(side.edge, 1)}</span>`
          : `<span class="edgepill neg">${pct(side.edge, 1)}</span>`
        : "";
    row.innerHTML = `
      <div class="side-label">
        <div>
          <div class="side-name">${side.name}${flag}</div>
          <div class="probwrap">
            <div class="probbar"><div class="probfill" style="width:${clamp(side.prob * 100, 2, 98)}%"></div></div>
            <span class="prob">${pct(side.prob)}</span>
          </div>
        </div>
      </div>
      <div class="side-quote">
        ${edgeHtml}
        <span class="odds">${side.odds ? side.odds.toFixed(2) : "—"}</span>
      </div>`;
    sides.appendChild(row);
  }

  const hint = node.querySelector(".hint");
  const logbtn = node.querySelector(".logbtn");
  if (g.state === "pre" && g.value) {
    const overround = 1 / g.quotes[g.home] + 1 / g.quotes[g.away];
    const fair = 1 / g.value.odds / overround;
    hint.textContent = `Model ${pct(g.value.prob)} vs market ${pct(fair, 0)} fair (de-vigged)`;
    wireLogButton(logbtn, g);
  } else if (g.state === "pre" && !Object.keys(g.quotes).length) {
    hint.textContent = "Odds unavailable (quota or network)";
  } else if (g.state === "pre") {
    hint.textContent = "No edge over market";
  }
  return node;
}

// ---------------------------------------------------------------- betting
function betsForDate(date) {
  return bets.filter((b) => b.date === date);
}

function wireLogButton(btn, g) {
  const existing = bets.find(
    (b) => b.date === g.date && b.team === g.value.team
  );
  const atCap = betsForDate(g.date).length >= MAX_PICKS_PER_DAY;
  if (existing) {
    btn.hidden = false;
    btn.disabled = true;
    btn.textContent = "Logged";
    return;
  }
  if (atCap) {
    btn.hidden = false;
    btn.disabled = true;
    btn.textContent = `Cap ${MAX_PICKS_PER_DAY}/day`;
    return;
  }
  btn.hidden = false;
  btn.textContent = `Log bet @ ${g.value.odds.toFixed(2)}`;
  btn.addEventListener("click", () => {
    bets.push({
      key: `${g.date}|${g.away}|${g.home}|${g.value.team}`,
      date: g.date, away: g.away, home: g.home,
      team: g.value.team, odds: g.value.odds,
      prob: g.value.prob, edge: g.value.edge,
      status: "open", profit: null,
    });
    writeJSON(BETS_KEY, bets);
    updateBadge();
    render();
  });
}

async function settleBets() {
  const open = bets.filter((b) => b.status === "open" && b.date < todayET());
  const dates = [...new Set(open.map((b) => b.date))];
  for (const d of dates) {
    // Refetch when there is no cache OR the cached day still has games
    // without a winner (fetched while in progress) — otherwise bets on
    // finished games would stay open forever.
    const stale = !scoreCache[d] || scoreCache[d].some((s) => !s.winner);
    if (stale) {
      try {
        const res = await fetch(ESPN_URL(d.replaceAll("-", "")));
        const data = await res.json();
        scoreCache[d] = (data.events || []).map((ev) => {
          const comp = ev.competitions[0];
          const winner = comp.competitors.find((c) => c.winner === true);
          return {
            away: comp.competitors.find((c) => c.homeAway === "away").team.displayName,
            home: comp.competitors.find((c) => c.homeAway === "home").team.displayName,
            winner: winner ? winner.team.displayName : null,
          };
        });
      } catch {
        if (!scoreCache[d]) continue;
      }
    }
    for (const b of open.filter((x) => x.date === d)) {
      const g = scoreCache[d].find((s) => s.away === b.away && s.home === b.home);
      if (g && g.winner) {
        b.status = g.winner === b.team ? "win" : "loss";
        b.profit = b.status === "win" ? b.odds - 1 : -1;
      }
    }
  }
  if (open.length) {
    writeJSON(BETS_KEY, bets);
    writeJSON(SCORES_KEY, scoreCache);
  }
}

function renderTrack() {
  viewEl.innerHTML = "";
  const settled = bets.filter((b) => b.status !== "open");
  const wins = settled.filter((b) => b.status === "win");
  const profit = settled.reduce((s, b) => s + (b.profit ?? 0), 0);
  const stats = document.createElement("div");
  stats.className = "stats";
  stats.innerHTML = `
    <div class="stat"><b>${settled.length}</b><span>Bets</span></div>
    <div class="stat"><b>${settled.length ? pct(wins.length / settled.length, 0) : "—"}</b><span>Hit rate</span></div>
    <div class="stat"><b class="${profit > 0 ? "pos" : profit < 0 ? "neg" : ""}">${settled.length ? (profit >= 0 ? "+" : "") + profit.toFixed(1) : "—"}</b><span>Units</span></div>
    <div class="stat"><b>${settled.length ? (profit >= 0 ? "+" : "") + ((profit / settled.length) * 100).toFixed(1) + "%" : "—"}</b><span>ROI</span></div>`;
  viewEl.appendChild(stats);

  if (!bets.length) {
    const n = document.createElement("p");
    n.className = "notice";
    n.textContent = "No bets logged yet. Flagged value bets appear in the Value Bets tab.";
    viewEl.appendChild(n);
    return;
  }
  const label = document.createElement("p");
  label.className = "sectionlabel";
  label.textContent = "Bet history (flat 1-unit stakes)";
  viewEl.appendChild(label);
  for (const b of [...bets].sort((a, b2) => b2.date.localeCompare(a.date))) {
    const row = document.createElement("div");
    row.className = "betrow";
    const resHtml =
      b.status === "win" ? `<span class="bet-result win">+${b.profit.toFixed(2)}</span>`
      : b.status === "loss" ? `<span class="bet-result loss">${b.profit.toFixed(2)}</span>`
      : `<span class="bet-result open">open</span>`;
    row.innerHTML = `
      <div>
        <div class="bet-main">${b.team} @ ${pct(b.prob, 0)} model · ${b.odds.toFixed(2)} odds</div>
        <div class="bet-sub">${prettyDate(b.date)} · ${b.away} @ ${b.home}</div>
      </div>
      ${resHtml}`;
    viewEl.appendChild(row);
  }
}

function updateBadge() {
  const open = bets.filter((b) => b.status === "open").length;
  const badge = $("#open-bets-badge");
  badge.hidden = open === 0;
  badge.textContent = open;
}

// ---------------------------------------------------------------- chrome
function populateTeamFilter() {
  const sel = $("#team-filter");
  const names = Object.keys(ratings.teams).sort();
  sel.innerHTML = `<option value="">All teams</option>` +
    names.map((n) => `<option value="${n}">${n}</option>`).join("");
}

function wireChrome() {
  $("#prev-day").addEventListener("click", () => { dateET = shiftDate(dateET, -1); refresh(); });
  $("#next-day").addEventListener("click", () => { dateET = shiftDate(dateET, 1); refresh(); });
  $("#date-label").addEventListener("click", () => { dateET = todayET(); refresh(); });
  $("#team-filter").addEventListener("change", (e) => { teamFilter = e.target.value; refresh(); });
  $("#date-label").textContent = prettyDate(dateET);
  document.querySelectorAll(".tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      view = tab.dataset.tab;
      refresh(); // refresh() settles open bets when landing on Track
    })
  );
}

async function refresh() {
  $("#date-label").textContent = prettyDate(dateET);
  viewEl.innerHTML = `<p class="notice">Loading ${prettyDate(dateET)}…</p>`;
  try {
    if (view === "track") {
      await settleBets();
      updateBadge();
      render();
    } else {
      await loadDay();
      if (view === "track") renderTrack();
    }
  } catch (err) {
    viewEl.innerHTML = "";
    const n = document.createElement("p");
    n.className = "notice error";
    n.textContent = `Could not load data (${err.message}). Check your connection and try another date.`;
    viewEl.appendChild(n);
  }
}

// ---------------------------------------------------------------- boot
async function boot() {
  wireChrome();
  updateBadge();
  viewEl.innerHTML = `<p class="notice">Loading model…</p>`;
  try {
    await loadRatings();
  } catch {
    viewEl.innerHTML = `<p class="notice error">Could not load the model (ratings.json). Try again in a moment.</p>`;
    return;
  }
  await refresh();
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
}

boot();
