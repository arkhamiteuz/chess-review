#!/usr/bin/env python3
"""Chess review: Stockfish (truth) + Maia-3 5M (human findability) + motif tags.
Usage:
  review.py games <username> [--limit 20]
  review.py analyze-url <chess.com url> [--username <chess.com username>] [--depth 16]
  review.py analyze-pgn <file.pgn> [--username <chess.com username>]
  review.py analyze-latest <username> [--index 0]
Outputs JSON + HTML report into reports/.
"""
import argparse, io, json, math, os, re, sys, time
from pathlib import Path
import chess, chess.pgn, chess.engine, chess.svg
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
STOCKFISH = Path(os.environ.get("STOCKFISH_PATH", ROOT / "stockfish" / "stockfish"))
MAIA_ONNX = Path(os.environ.get("MAIA_ONNX_PATH", ROOT / "models" / "maia3-5m.fp32.onnx"))
UA = {"User-Agent": "chess-review/0.1 (personal project)"}
ELO_OFFSET = 350  # chess.com rapid -> Lichess blitz scale approx, for Maia conditioning
LADDER = [800, 1200, 1600, 2000]

# ---------- Chess.com fetching ----------
def fetch_json(url):
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return r.json()

def list_games(username, limit=20):
    archives = fetch_json(f"https://api.chess.com/pub/player/{username.lower()}/games/archives")["archives"]
    games = []
    for url in reversed(archives):
        games.extend(reversed(fetch_json(url).get("games", [])))
        if len(games) >= limit:
            break
    return games[:limit]

def game_summary(g, username):
    me_white = g["white"]["username"].lower() == username.lower()
    me, opp = (g["white"], g["black"]) if me_white else (g["black"], g["white"])
    return {
        "url": g["url"], "end_time": g.get("end_time"), "time_class": g.get("time_class"),
        "color": "white" if me_white else "black",
        "me": me["username"], "my_rating": me.get("rating"), "my_result": me.get("result"),
        "opp": opp["username"], "opp_rating": opp.get("rating"), "opp_result": opp.get("result"),
        "eco": (re.search(r'\[ECOUrl "https://www\.chess\.com/openings/([^"]+)"\]', g.get("pgn", "")) or [None, None])[1],
    }

def fetch_computer_game(url):
    """Bot games are not in the public archive; the analysis page embeds the PGN."""
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    m = re.search(r"pgn:\s*'((?:[^'\\]|\\.)*)'", r.text)
    if not m:
        raise RuntimeError("PGN not found on analysis page")
    return json.loads('"' + m.group(1).replace('"', '\\"') + '"')

def fetch_live_game(url, username=None):
    gid = url.rstrip("/").split("/")[-1]
    # callback gives headers (white player + date); then match in monthly archive
    try:
        data = fetch_json(f"https://www.chess.com/callback/live/game/{gid}")
        headers = data.get("game", {}).get("pgnHeaders", {})
        white, date = headers.get("White"), headers.get("Date", "")
        if white and date:
            y, mo = date.split(".")[:2]
            month = fetch_json(f"https://api.chess.com/pub/player/{white.lower()}/games/{y}/{mo}")
            for g in month.get("games", []):
                if g["url"].rstrip("/").endswith(gid):
                    return g["pgn"]
    except Exception:
        pass
    if username:
        for g in list_games(username, 100):
            if g["url"].rstrip("/").endswith(gid):
                return g["pgn"]
    raise RuntimeError(f"Could not fetch live game {gid}")

def fetch_url_pgn(url, username=None):
    if "/computer/" in url:
        return fetch_computer_game(url)
    if "/live/" in url or "/daily/" in url or "/game/" in url:
        return fetch_live_game(url, username)
    raise ValueError(f"Unsupported chess.com URL: {url}")

# ---------- Maia-3 (ONNX) ----------
VOCAB = []
for _rank in range(8):
    for _file in range(8):
        for _tr in range(8):
            for _tf in range(8):
                VOCAB.append(chess.square_name(chess.square(_file, _rank)) + chess.square_name(chess.square(_tf, _tr)))
for _ff in "abcdefgh":
    for _tf in "abcdefgh":
        for _p in "qrbn":
            VOCAB.append(f"{_ff}7{_tf}8{_p}")
VOCAB_IDX = {m: i for i, m in enumerate(VOCAB)}

def mirror_uci(uci):
    s = lambda sq: sq[0] + str(9 - int(sq[1]))
    return s(uci[:2]) + s(uci[2:4]) + uci[4:]

class Maia:
    def __init__(self):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(MAIA_ONNX), providers=["CPUExecutionProvider"])

    @staticmethod
    def tokens(board):
        t = np.zeros((64, 12), dtype=np.float32)
        b = board.mirror() if board.turn == chess.BLACK else board
        for sq in chess.SQUARES:
            pc = b.piece_at(sq)
            if pc:
                t[sq][pc.piece_type - 1 + (6 if pc.color == chess.BLACK else 0)] = 1.0
        return t

    def probs(self, board, elo_self, elo_oppo):
        """Return {uci: prob} over legal moves at given ratings (Lichess scale)."""
        logits, _ = self.session.run(None, {
            "tokens": self.tokens(board)[None],
            "elo_self": np.array([elo_self], dtype=np.float32),
            "elo_oppo": np.array([elo_oppo], dtype=np.float32),
        })
        legal = [m.uci() for m in board.legal_moves]
        keys = [m if board.turn == chess.WHITE else mirror_uci(m) for m in legal]
        lg = np.array([logits[0, VOCAB_IDX[k]] for k in keys], dtype=np.float64)
        p = np.exp(lg - lg.max()); p /= p.sum()
        return dict(zip(legal, p.tolist()))

# ---------- Eval helpers ----------
def win_pct(cp):
    if cp is None:
        return 50.0
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)

def score_cp(score, board):
    """Centipawns from White perspective; mate mapped to +-10000ish."""
    s = score.white()
    if s.is_mate():
        mate = s.mate()
        return (10000 - abs(mate) * 10) * (1 if mate > 0 else -1)
    return s.score()

def classify(win_loss, is_best, is_sacrifice, win_before):
    if is_sacrifice and is_best and win_before < 90:
        return "brilliant"
    if is_best:
        return "best"
    if win_loss <= 2: return "excellent"
    if win_loss <= 5: return "good"
    if win_loss <= 10: return "inaccuracy"
    if win_loss <= 20: return "mistake"
    return "blunder"

PIECE_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

def material(board, color):
    return sum(PIECE_VAL[p.piece_type] for p in board.piece_map().values() if p.color == color)

def motif_tags(board_before, move, board_after, info):
    """Rule-based decision layer (Decision-1 plug-in point): structured tags per move."""
    tags = []
    piece = board_before.piece_at(move.from_square)
    captured = board_before.piece_at(move.to_square)
    if board_after.is_checkmate(): tags.append("checkmate")
    elif board_after.is_check(): tags.append("check")
    if captured: tags.append("capture")
    if move.promotion: tags.append("promotion")
    if board_before.is_castling(move): tags.append("castling")
    # sacrifice: moved piece can be captured by a cheaper/equal piece and is not defended enough
    if piece and piece.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        attackers = board_after.attackers(not board_before.turn, move.to_square)
        defenders = board_after.attackers(board_before.turn, move.to_square)
        if attackers and PIECE_VAL[piece.piece_type] >= 3 and len(attackers) > len(defenders):
            tags.append("sacrifice_or_hanging")
    # hanging pieces after the move (opponent can win material)
    for sq, pc in board_after.piece_map().items():
        if pc.color == board_before.turn and pc.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            atk = board_after.attackers(not board_before.turn, sq)
            dfn = board_after.attackers(board_before.turn, sq)
            if atk and not dfn:
                tags.append("leaves_piece_hanging"); break
    if info.get("mate_before") and not info.get("mate_after"):
        tags.append("missed_mate")
    if info.get("only_move"):
        tags.append("only_move_position")
    phase = "opening" if board_before.fullmove_number <= 10 else ("endgame" if len(board_before.piece_map()) <= 12 else "middlegame")
    tags.append(phase)
    return tags

# ---------- Analysis ----------
def analyze_pgn(pgn_text, username=None, depth=16, movetime=0.12):
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN")
    headers = dict(game.headers)
    white, black = headers.get("White", "?"), headers.get("Black", "?")
    def rating(name, key):
        try: return int(headers.get(key, ""))
        except Exception: return 1000 if "BOT" in name.upper() else 800
    ratings = {chess.WHITE: rating(white, "WhiteElo"), chess.BLACK: rating(black, "BlackElo")}
    if username and "WhiteElo" not in headers and "BlackElo" not in headers:
        try:
            stats = fetch_json(f"https://api.chess.com/pub/player/{username.lower()}/stats")
            r = stats.get("chess_rapid", {}).get("last", {}).get("rating")
            if r:
                if white.lower() == username.lower(): ratings[chess.WHITE] = r
                if black.lower() == username.lower(): ratings[chess.BLACK] = r
        except Exception:
            pass
    # archive PGNs carry ratings in headers; bot page may not -> patch later from summary if needed
    board = game.board()
    moves = list(game.mainline_moves())
    maia = Maia()
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    engine.configure({"Threads": 4, "Hash": 256})
    rows, evals = [], []
    try:
        # eval of start + after each move; best move/PV from position before each move
        analyses = []
        b = board.copy()
        for mv in moves:
            info = engine.analyse(b, chess.engine.Limit(depth=18, time=max(movetime,0.4)), multipv=2)
            analyses.append(info)
            b.push(mv)
        final_info = engine.analyse(b, chess.engine.Limit(depth=18, time=max(movetime,0.4)), multipv=1)
        analyses.append(final_info)
    finally:
        engine.quit()

    b = board.copy()
    for i, mv in enumerate(moves):
        color = b.turn
        san = b.san(mv)
        info_before = analyses[i]
        best = info_before[0]
        best_move = best["pv"][0] if best.get("pv") else None
        cp_before = score_cp(best["score"], b)          # white perspective, best line
        b_after = b.copy(); b_after.push(mv)
        cp_after = score_cp(analyses[i + 1][0]["score"], b_after)
        if b_after.is_checkmate():
            cp_after = 10000 if color == chess.WHITE else -10000
        elif b_after.is_stalemate() or b_after.is_insufficient_material():
            cp_after = 0
        # win% for mover before (if best) vs after played move
        sign = 1 if color == chess.WHITE else -1
        win_before = win_pct(sign * cp_before)
        win_after = win_pct(sign * cp_after)
        win_loss = max(0.0, win_before - win_after)
        is_best = best_move == mv
        # only-move: gap between best and second line
        only_move = False
        if len(info_before) > 1:
            gap = win_pct(sign * cp_before) - win_pct(sign * score_cp(info_before[1]["score"], b))
            only_move = gap > 15
        mat_before = material(b, color) - material(b, not color)
        mat_after = material(b_after, color) - material(b_after, not color)
        is_sacrifice = mat_after < mat_before - 1
        cls = classify(win_loss, is_best, is_sacrifice, win_before)
        # Maia at mover rating
        elo_self = max(600, ratings[color] + (0 if "BOT" in (white if color else black).upper() else ELO_OFFSET))
        elo_oppo = max(600, ratings[not color] + (0 if "BOT" in (black if color else white).upper() else ELO_OFFSET))
        probs = maia.probs(b, elo_self, elo_oppo)
        ranked = sorted(probs.items(), key=lambda x: -x[1])
        rank_played = [u for u, _ in ranked].index(mv.uci()) + 1
        entropy = -sum(p * math.log(p + 1e-12) for p in probs.values())
        tags = motif_tags(b, mv, b_after, {
            "mate_before": best["score"].white().is_mate() and (best["score"].white().mate() or 0) * sign > 0,
            "mate_after": analyses[i + 1][0]["score"].white().is_mate() and (analyses[i + 1][0]["score"].white().mate() or 0) * sign > 0,
            "only_move": only_move,
        })
        row = {
            "ply": i + 1, "move_no": b.fullmove_number, "color": "white" if color else "black",
            "san": san, "uci": mv.uci(), "fen_before": b.fen(),
            "eval_cp_white": cp_after, "win_before": round(win_before, 1), "win_after": round(win_after, 1),
            "win_loss": round(win_loss, 1), "class": cls,
            "best_san": b.san(best_move) if best_move else None,
            "best_uci": best_move.uci() if best_move else None,
            "pv_san": pv_to_san(b, best.get("pv", [])[:6]),
            "maia_elo": elo_self,
            "maia_prob_played": round(probs.get(mv.uci(), 0), 4),
            "maia_prob_best": round(probs.get(best_move.uci(), 0), 4) if best_move else None,
            "maia_rank_played": rank_played,
            "maia_top": [{"uci": u, "san": b.san(chess.Move.from_uci(u)), "prob": round(p, 4)} for u, p in ranked[:3]],
            "entropy": round(entropy, 2), "only_move": only_move, "tags": tags,
        }
        rows.append(row)
        evals.append(cp_after)
        b.push(mv)

    # key moments: biggest win losses + brilliants, per side focus = username if given
    focus = None
    if username:
        focus = "white" if white.lower() == username.lower() else ("black" if black.lower() == username.lower() else None)
    key = sorted([r for r in rows if r["win_loss"] >= 8 or r["class"] == "brilliant"],
                 key=lambda r: -r["win_loss"])[:8]
    # findability ladder for key moments
    for r in key:
        bb = chess.Board(r["fen_before"])
        ladder = {}
        for elo in LADDER:
            p = maia.probs(bb, elo, elo)
            ladder[str(elo)] = round(p.get(r["best_uci"], 0), 4) if r["best_uci"] else None
        r["findability_ladder"] = ladder

    def accuracy(color_name):
        losses = [r["win_loss"] for r in rows if r["color"] == color_name]
        if not losses: return None
        accs = [max(1.0, min(100.0, 103.1668 * math.exp(-0.04354 * l) - 3.1669)) for l in losses]
        harmonic = len(accs) / sum(1 / a for a in accs)
        return round((sum(accs) / len(accs) + harmonic) / 2, 1)

    def counts(color_name):
        c = {}
        for r in rows:
            if r["color"] == color_name:
                c[r["class"]] = c.get(r["class"], 0) + 1
        return c

    return {
        "headers": headers, "white": white, "black": black,
        "ratings": {"white": ratings[chess.WHITE], "black": ratings[chess.BLACK]},
        "result": headers.get("Result"), "focus": focus, "username": username,
        "accuracy": {"white": accuracy("white"), "black": accuracy("black")},
        "counts": {"white": counts("white"), "black": counts("black")},
        "moves": rows, "key_moments": sorted(key, key=lambda r: r["ply"]),
        "evals_cp_white": evals, "pgn": pgn_text,
        "meta": {"stockfish_movetime_s": movetime, "maia": "Maia-3 5M ONNX", "elo_offset": ELO_OFFSET},
    }

def pv_to_san(board, pv):
    b = board.copy(); out = []
    for mv in pv:
        try:
            out.append(b.san(mv)); b.push(mv)
        except Exception:
            break
    return out

# ---------- HTML report ----------
CLASS_COLOR = {"brilliant": "#1baca6", "best": "#81b64c", "excellent": "#81b64c", "good": "#95a5a6",
               "inaccuracy": "#f7c631", "mistake": "#e6912c", "blunder": "#ca3431"}
CLASS_MARK = {"brilliant": "!!", "best": "★", "excellent": "✓", "good": "✓",
              "inaccuracy": "?!", "mistake": "?", "blunder": "??"}

def eval_graph(evals, width=720, height=140):
    if not evals: return ""
    pts = []
    for i, cp in enumerate(evals):
        w = win_pct(cp)
        x = i / max(1, len(evals) - 1) * width
        y = height - (w / 100 * height)
        pts.append(f"{x:.1f},{y:.1f}")
    return (f'<svg width="{width}" height="{height}" style="background:#262421;border-radius:8px">'
            f'<line x1="0" y1="{height/2}" x2="{width}" y2="{height/2}" stroke="#555"/>'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="#81b64c" stroke-width="2"/></svg>')

def render_html(rep, luna_text=None):
    h = rep["headers"]
    rows_html = ""
    for r in rep["moves"]:
        c = CLASS_COLOR[r["class"]]
        find = ""
        if r.get("findability_ladder"):
            find = " · ".join(f"{e}: {int(p*100)}%" for e, p in r["findability_ladder"].items() if p is not None)
        rows_html += (f'<tr><td>{r["move_no"]}{"." if r["color"]=="white" else "..."}</td>'
                      f'<td><b style="color:{c}">{r["san"]}{CLASS_MARK[r["class"]]}</b></td>'
                      f'<td>{r["class"]}</td><td>{r["eval_cp_white"]/100:+.2f}</td>'
                      f'<td>{r["win_loss"]:.0f}%</td><td>{r["best_san"] or "-"}</td>'
                      f'<td>{int(r["maia_prob_played"]*100)}% (#{r["maia_rank_played"]})</td>'
                      f'<td>{int((r["maia_prob_best"] or 0)*100)}%</td><td>{find}</td>'
                      f'<td style="color:#999">{", ".join(r["tags"])}</td></tr>')
    key_html = ""
    for r in rep["key_moments"]:
        board = chess.Board(r["fen_before"])
        svg = chess.svg.board(board, size=260, lastmove=None,
                              arrows=[chess.svg.Arrow(chess.Move.from_uci(r["best_uci"]).from_square,
                                                      chess.Move.from_uci(r["best_uci"]).to_square, color="#81b64c")] if r["best_uci"] else [])
        ladder = " · ".join(f"{e}: {int(p*100)}%" for e, p in r.get("findability_ladder", {}).items() if p is not None)
        key_html += (f'<div style="display:flex;gap:16px;margin:16px 0;background:#262421;padding:12px;border-radius:8px">'
                     f'<div>{svg}</div><div><h3 style="margin:4px 0">{r["move_no"]}{"." if r["color"]=="white" else "..."} '
                     f'<span style="color:{CLASS_COLOR[r["class"]]}">{r["san"]}{CLASS_MARK[r["class"]]}</span> — {r["class"]}</h3>'
                     f'<p>Win% {r["win_before"]:.0f} → {r["win_after"]:.0f} (−{r["win_loss"]:.0f}) · Best: <b>{r["best_san"]}</b> '
                     f'({" ".join(r["pv_san"])})</p>'
                     f'<p>Maia ({r["maia_elo"]}): played move {int(r["maia_prob_played"]*100)}%, best move {int((r["maia_prob_best"] or 0)*100)}%</p>'
                     f'<p>Findability (probability a human finds the best move): {ladder}</p>'
                     f'<p style="color:#999">{", ".join(r["tags"])}</p>'
                     + (f'<p>Decision-1: <b>{r["decision"]["motif"]}</b> ({int(r["decision"]["motif_confidence"]*100)}%) · '
                        f'worth explaining {int(r["decision"]["needs_explanation"]*100)}% · '
                        f'typical for a beginner {int(r["decision"]["typical_for_beginner"]*100)}%</p>' if r.get("decision") else '')
                     + '</div></div>')
    luna_html = f'<div style="background:#1f2a1f;padding:16px;border-radius:8px;white-space:pre-wrap">{luna_text}</div>' if luna_text else ""
    def fmt_counts(c):
        order = ["brilliant","best","excellent","good","inaccuracy","mistake","blunder"]
        return " · ".join(f"{c[k]} {k}" for k in order if c.get(k)) or "—"
    coach_section = f"<h2>Coach notes</h2>{luna_html}" if luna_text else ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Review: {rep['white']} vs {rep['black']}</title>
<style>body{{font-family:system-ui;background:#161512;color:#eee;max-width:860px;margin:24px auto;padding:0 16px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:4px 8px;border-bottom:1px solid #333;text-align:left}}</style></head>
<body><h1>{rep['white']} ({rep['ratings']['white']}) vs {rep['black']} ({rep['ratings']['black']}) — {rep['result']}</h1>
<p>{h.get('Event','')} · {h.get('Date','')} · {h.get('ECO','')} {h.get('Opening','')}</p>
<p><b>Accuracy:</b> White {rep['accuracy']['white']}% · Black {rep['accuracy']['black']}% &nbsp;|&nbsp;
<b>White:</b> {fmt_counts(rep['counts']['white'])} &nbsp;|&nbsp; <b>Black:</b> {fmt_counts(rep['counts']['black'])}</p>
{eval_graph(rep['evals_cp_white'])}
{coach_section}
<h2>Turning points</h2>{key_html or '<p>No major mistakes.</p>'}
<h2>All moves</h2>
<table><tr><th>#</th><th>Move</th><th>Class</th><th>Eval</th><th>Win% loss</th><th>Best</th>
<th>Maia: played</th><th>Maia: best</th><th>Findability</th><th>Tags</th></tr>{rows_html}</table>
<p style="color:#777">Stockfish (ground truth) + Maia-3 5M (human findability, Lichess scale, chess.com rating +{ELO_OFFSET}) + rule-based tags / optional Decision-1.</p>
</body></html>"""

def save_report(rep, slug, luna_text=None):
    out = ROOT / "reports"; out.mkdir(exist_ok=True)
    (out / f"{slug}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (out / f"{slug}.html").write_text(render_html(rep, luna_text))
    return out / f"{slug}.html"

def summary(rep):
    lines = [f"{rep['white']} ({rep['ratings']['white']}) vs {rep['black']} ({rep['ratings']['black']}) — {rep['result']}",
             f"Accuracy: White {rep['accuracy']['white']}% | Black {rep['accuracy']['black']}%",
             f"Counts W {rep['counts']['white']} B {rep['counts']['black']}", "Key moments:"]
    for r in rep["key_moments"]:
        ladder = " ".join(f"{e}:{int(p*100)}%" for e, p in r.get("findability_ladder", {}).items() if p is not None)
        lines.append(f"  {r['move_no']}{'.' if r['color']=='white' else '...'} {r['san']} {r['class']} "
                     f"win {r['win_before']:.0f}->{r['win_after']:.0f} best {r['best_san']} "
                     f"maia_played {int(r['maia_prob_played']*100)}% maia_best {int((r['maia_prob_best'] or 0)*100)}% find[{ladder}] {r['tags']}"
                     + (f" decision={r['decision']['motif']}({r['decision']['motif_confidence']})" if r.get("decision") else ""))
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("games"); g.add_argument("username"); g.add_argument("--limit", type=int, default=20)
    a = sub.add_parser("analyze-url"); a.add_argument("url"); a.add_argument("--username"); a.add_argument("--movetime", type=float, default=0.12); a.add_argument("--luna", action="store_true"); a.add_argument("--decision", action="store_true")
    p = sub.add_parser("analyze-pgn"); p.add_argument("file"); p.add_argument("--username"); p.add_argument("--movetime", type=float, default=0.12); p.add_argument("--luna", action="store_true"); p.add_argument("--decision", action="store_true")
    l = sub.add_parser("analyze-latest"); l.add_argument("username"); l.add_argument("--index", type=int, default=0); l.add_argument("--movetime", type=float, default=0.12); l.add_argument("--luna", action="store_true"); l.add_argument("--decision", action="store_true")
    args = ap.parse_args()

    if args.cmd == "games":
        for i, gme in enumerate(list_games(args.username, args.limit)):
            s = game_summary(gme, args.username)
            print(i, s["time_class"], s["color"], f"{s['me']}({s['my_rating']}) vs {s['opp']}({s['opp_rating']})",
                  s["my_result"], s["url"])
        return
    if args.cmd == "analyze-url":
        pgn = fetch_url_pgn(args.url, args.username)
        slug = "game-" + args.url.rstrip("/").split("/")[-1]
        username = args.username
    elif args.cmd == "analyze-pgn":
        pgn = Path(args.file).read_text(); slug = Path(args.file).stem; username = args.username
    else:
        gme = list_games(args.username, args.index + 1)[args.index]
        pgn = gme["pgn"]; slug = "game-" + gme["url"].rstrip("/").split("/")[-1]; username = args.username
    t0 = time.time()
    rep = analyze_pgn(pgn, username=username, movetime=args.movetime)
    if getattr(args, "decision", False):
        rep = decision_tags(rep)
    luna_text = luna_explain(rep) if getattr(args, "luna", False) else None
    if luna_text:
        (ROOT / "reports").mkdir(exist_ok=True)
        (ROOT / "reports" / f"{slug}.luna.txt").write_text(luna_text)
        print("\n--- Luna ---\n" + luna_text)
    path = save_report(rep, slug, luna_text)
    print(summary(rep))
    print(f"\nReport: {path}  ({time.time()-t0:.1f}s)")


# ---------- Luna coach (optional external helper, public game data only) ----------
def luna_explain(rep):
    import subprocess
    facts = {
        "white": rep["white"], "black": rep["black"], "ratings": rep["ratings"],
        "result": rep["result"], "accuracy": rep["accuracy"], "counts": rep["counts"],
        "focus_player": rep["username"],
        "key_moments": [{
            "move": f"{r['move_no']}{'.' if r['color']=='white' else '...'} {r['san']}",
            "class": r["class"], "win_before": r["win_before"], "win_after": r["win_after"],
            "best": r["best_san"], "pv": r["pv_san"], "tags": r["tags"],
            "maia_prob_played": r["maia_prob_played"], "maia_prob_best": r["maia_prob_best"],
            "findability_ladder": r.get("findability_ladder"), "decision": r.get("decision"),
        } for r in rep["key_moments"]],
    }
    language = os.environ.get("COACH_LANGUAGE", "English")
    prompt = (
        "You are a chess coach. The JSON below contains Stockfish analysis and Maia-3 "
        "human-findability probabilities. Using only these facts, write a short review in "
        f"{language}: 1) the story of the game in 2-3 sentences, 2) the 3-4 most important "
        "turning points (move, what went wrong, the best alternative, and whether the mistake "
        "is typical at this level based on the findability numbers), 3) one concrete training "
        "exercise. Do not invent moves or numbers that are not in the JSON. "
        "Write directly, without excessive praise.\n\n" + json.dumps(facts, ensure_ascii=False)
    )
    helper = os.environ.get("LUNA_HELPER")
    if not helper:
        raise RuntimeError("Set LUNA_HELPER to a chat helper script that takes <model> <prompt> and prints JSON with a 'reply' field")
    out = subprocess.run([sys.executable, str(helper), "gpt-6-luna", prompt],
                         capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        raise RuntimeError(f"Luna helper failed: {out.stderr[-500:]}")
    data = json.loads(out.stdout[out.stdout.index("{"):])
    return data["reply"]


# ---------- Gemini Decision-1 motif layer ----------
def decision_tags(rep):
    import subprocess
    moments = rep["key_moments"]
    if not moments:
        return rep
    lines, questions = [], {}
    for i, r in enumerate(moments):
        lines.append(f"Moment {i}: FEN {r['fen_before']} | played {r['san']} ({r['class']}, "
                     f"win {r['win_before']:.0f}->{r['win_after']:.0f}) | best {r['best_san']} "
                     f"| PV {' '.join(r['pv_san'])} | rule tags {r['tags']}")
        questions[f"m{i}_motif"] = {
            "type": "choice",
            "instructions": f"For chess Moment {i} in the input, what is the main tactical/strategic motif of the played move's mistake (or strength if brilliant/best)?",
            "criteria": {"hanging_piece": "a piece is left undefended and can be won",
                         "fork": "a fork tactic", "pin": "a pin or skewer tactic",
                         "back_rank": "back-rank weakness or mate threat",
                         "king_safety": "king exposure / weakened king shelter",
                         "pawn_structure": "pawn structure damage or weak pawn",
                         "missed_tactic": "a winning tactic was missed",
                         "development": "slow development / opening principle",
                         "endgame_technique": "endgame technique error",
                         "none": "no clear motif"}}
        questions[f"m{i}_explain"] = {
            "type": "noul",
            "instructions": f"For chess Moment {i} in the input, is this moment instructive enough to explain to the player in a game review?"}
        questions[f"m{i}_typical"] = {
            "type": "noul",
            "instructions": f"For chess Moment {i} in the input, is this kind of mistake typical for a beginner (under 1000 rating)?"}
    helper = os.environ.get("GEMINI_HELPER")
    if not helper:
        raise RuntimeError("Set GEMINI_HELPER to a helper script that takes 'decision' <input> <questions_json> and prints the Decisions API JSON")
    out = subprocess.run([sys.executable, str(helper), "decision",
                          "\n".join(lines), json.dumps(questions)],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"Decision-1 failed: {out.stderr[-500:]}")
    answers = json.loads(out.stdout[out.stdout.index("{"):])["answers"]
    for i, r in enumerate(moments):
        motif = answers.get(f"m{i}_motif", {})
        r["decision"] = {
            "motif": motif.get("choice"), "motif_confidence": round(motif.get("confidence", 0), 3),
            "motif_probs": {k: round(v, 3) for k, v in motif.get("probabilities", {}).items()},
            "needs_explanation": round(answers.get(f"m{i}_explain", {}).get("noul", 0), 3),
            "typical_for_beginner": round(answers.get(f"m{i}_typical", {}).get("noul", 0), 3),
        }
    return rep

if __name__ == "__main__":
    main()
