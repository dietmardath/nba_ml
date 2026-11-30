// LOCAL TEST ONLY — serves web/ statically and proxies /api/odds with the key
// from the environment. Not committed for production (Vercel provides the
// real function in api/odds.js).
import { createServer } from "node:http";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";

const ROOT = new URL("./web/", import.meta.url).pathname;
const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".png": "image/png", ".webmanifest": "application/manifest+json",
};

createServer(async (req, res) => {
  if (req.url.startsWith("/api/odds")) {
    const key = process.env.ODDS_API_KEY;
    if (!key) { res.writeHead(500); res.end(JSON.stringify({ error: "no key" })); return; }
    const r = await fetch(
      "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?regions=eu&markets=h2h&oddsFormat=decimal&apiKey=" + key
    );
    if (r.headers.get("x-requests-remaining")) {
      res.setHeader("x-quota-remaining", r.headers.get("x-requests-remaining"));
    }
    res.writeHead(r.status, { "content-type": "application/json" });
    res.end(await r.text());
    return;
  }
  // LOCAL TEST ONLY: serve captured ESPN snapshots when present (the sandbox
  // browser cannot reach ESPN directly); otherwise fetch live server-side and
  // cache the snapshot under test-data/ for offline reuse.
  const espnMatch = req.url.match(/(?:espn-stub\?|scoreboard\?)dates=(\d{8})/);
  if (espnMatch) {
    const snap = new URL(`./test-data/espn-${espnMatch[1]}.json`, import.meta.url);
    let body;
    try {
      body = await readFile(snap);
    } catch {
      try {
        const r = await fetch(
          `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=${espnMatch[1]}`
        );
        body = Buffer.from(await r.arrayBuffer());
        await mkdir(new URL("./test-data/", import.meta.url), { recursive: true });
        await writeFile(snap, body);
      } catch {
        body = Buffer.from(JSON.stringify({ events: [] }));
      }
    }
    res.writeHead(200, {
      "content-type": "application/json",
      "access-control-allow-origin": "*",
    });
    res.end(body);
    return;
  }
  let path = req.url.split("?")[0];
  if (path === "/") path = "/index.html";
  try {
    const body = await readFile(join(ROOT, path));
    res.writeHead(200, { "content-type": MIME[extname(path)] ?? "application/octet-stream" });
    res.end(body);
  } catch {
    res.writeHead(404); res.end("not found");
  }
}).listen(4317, () => console.log("http://localhost:4317"));
