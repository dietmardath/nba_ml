// Vercel serverless function: proxies The Odds API so the key never ships
// to the browser. Set ODDS_API_KEY in the Vercel project environment.
export default async function handler(req, res) {
  const key = process.env.ODDS_API_KEY;
  if (!key) {
    return res.status(500).json({ error: "ODDS_API_KEY is not configured" });
  }

  const upstream =
    "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/" +
    "?regions=eu&markets=h2h&oddsFormat=decimal&apiKey=" + key;

  try {
    const r = await fetch(upstream, { signal: AbortSignal.timeout(12000) });
    const remaining = r.headers.get("x-requests-remaining");
    if (remaining) res.setHeader("x-quota-remaining", remaining);
    // Cache 5 min at the edge; the app revalidates in the background.
    res.setHeader("Cache-Control", "s-maxage=300, stale-while-revalidate=600");
    res.status(r.status).json(await r.json());
  } catch (err) {
    res.status(502).json({ error: "odds upstream failed" });
  }
}
