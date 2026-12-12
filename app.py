#!/usr/bin/env python3
"""Local web UI: enter chess.com username -> games -> review. Bot game URL also works.
Run: .venv/bin/python app.py  (http://localhost:8765)
"""
import html, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, quote
import review as R

CACHE = R.ROOT / "reports"
CACHE.mkdir(exist_ok=True)

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Chess Review</title>
<style>body{{font-family:system-ui;background:#161512;color:#eee;max-width:860px;margin:32px auto;padding:0 16px}}
input{{padding:10px;font-size:16px;border-radius:8px;border:1px solid #444;background:#262421;color:#eee;width:70%}}
button{{padding:10px 18px;font-size:16px;border-radius:8px;border:0;background:#81b64c;color:#fff;cursor:pointer}}
a{{color:#81b64c}} .game{{background:#262421;padding:12px;border-radius:8px;margin:8px 0}}</style></head>
<body><h1>♟ Chess Review</h1>
<p>Stockfish (ground truth) + Maia-3 (human findability) + Luna (coach)</p>
<form action="/games"><input name="username" placeholder="chess.com username" required>
<button>Find games</button></form>
<br>
<form action="/analyze"><input name="url" placeholder="or a game link: chess.com/analysis/game/computer/... or /game/live/...">
<input name="username" placeholder="username (optional)" style="width:25%">
<button>Analyze</button></form>
{body}</body></html>"""

class H(BaseHTTPRequestHandler):
    def send_html(self, body, code=200):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                self.send_html(PAGE.format(body=""))
            elif u.path == "/games":
                username = q["username"].strip()
                items = ""
                for g in R.list_games(username, 20):
                    s = R.game_summary(g, username)
                    link = f"/analyze?url={quote(s['url'])}&username={quote(username)}"
                    items += (f'<div class="game"><b>{s["time_class"]}</b> · {html.escape(s["me"])} ({s["my_rating"]}) '
                              f'vs {html.escape(s["opp"])} ({s["opp_rating"]}) · {s["color"]} · {s["my_result"]} '
                              f'<a href="{link}">Analyze →</a></div>')
                self.send_html(PAGE.format(body=f"<h2>{html.escape(username)} — recent games</h2>{items}"
                                                f'<p style="color:#999">Bot games are not in the chess.com archive — '
                                                f'analyze those via a direct link.</p>'))
            elif u.path == "/analyze":
                url, username = q["url"].strip(), q.get("username") or None
                slug = "game-" + url.rstrip("/").split("/")[-1]
                cached = CACHE / f"{slug}.json"
                luna_file = CACHE / f"{slug}.luna.txt"
                if cached.exists() and q.get("fresh") != "1":
                    rep = json.loads(cached.read_text())
                else:
                    pgn = R.fetch_url_pgn(url, username)
                    rep = R.analyze_pgn(pgn, username=username)
                    R.save_report(rep, slug)
                luna_text = luna_file.read_text() if luna_file.exists() else None
                if q.get("luna") == "1" and not luna_text:
                    luna_text = R.luna_explain(rep)
                    luna_file.write_text(luna_text)
                    R.save_report(rep, slug, luna_text)
                body = R.render_html(rep, luna_text)
                if not luna_text:
                    body = body.replace("</body>", f'<p><a href="/analyze?url={quote(url)}&username={quote(username or "")}&luna=1">'
                                                   f'Add Luna coach notes →</a></p></body>')
                self.send_html(body)
            else:
                self.send_html(PAGE.format(body="<p>404</p>"), 404)
        except Exception as e:
            self.send_html(PAGE.format(body=f"<p style='color:#ca3431'>Error: {html.escape(str(e))}</p>"), 500)

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    print("http://localhost:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
