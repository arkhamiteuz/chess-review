# chess-review

**Game review that knows what a human would find.**

Stockfish tells you the best move. It doesn't tell you whether a human at
your rating could ever have found it. chess-review runs both: Stockfish for
the truth, and [Maia-3](https://github.com/CSSLab/maia3) — a model of human
move choice — for **findability**: the probability that a player at 800 /
1200 / 1600 / 2000 actually plays the engine's move. So a "mistake" splits
into two very different lessons: *you should have seen that* vs. *only an
engine finds that*.

Free, local, no account, no daily limit — chess.com's free plan allows
one full Game Review a day; this reviews as many games as you have.
Your games never leave your machine (except the optional coach/motif
layers below, which you wire up yourself).

**[▶ Open the live demo](https://arkhamiteuz.github.io/chess-review/)** —
Stockfish review **and Maia-3 findability** in your browser, no install.
Import recent games by **chess.com or Lichess username**, paste a Lichess
game link, or drop in any PGN.
The demo scores findability at turning points; the full local version
below adds per-move human context, motif tags and coach notes.

![Demo report](docs/demo.gif)

*Report for a classic 1858 game: accuracy, eval graph, turning points with
findability ladders, and a per-move table.*

## What you get

- **Move classification** — brilliant / best / excellent / good / inaccuracy /
  mistake / blunder, from Stockfish evals converted to win% (Lichess formula),
  plus per-side accuracy and an eval graph.
- **Findability ladder** — for every turning point, the probability a human
  at 800 / 1200 / 1600 / 2000 finds the best move (Maia-3 5M, ONNX).
- **Human context per move** — how likely a player at your rating was to play
  the move you played, and where it ranked among human choices.
- **Turning-point boards** — position diagram with the best-move arrow, the
  principal variation, and rule-based motif tags (hanging piece, fork, pin,
  back rank, …).
- **Any chess.com game** — by username (latest game or pick from recent
  games), by game URL — including bot/computer games, which aren't in the
  public archive — or from a local PGN file. The web demo also imports
  **Lichess** games by username or game link.
- **Optional layers** — Gemini Decision-1 motif tags with calibrated
  probabilities, and LLM coach notes grounded strictly in the computed
  numbers. Both go through small helper scripts you provide; no API keys
  live in this repo.

## Quickstart

```bash
git clone https://github.com/arkhamiteuz/chess-review.git
cd chess-review
bash setup.sh         # venv + dependencies; checks for Stockfish and Maia
.venv/bin/python review.py analyze-latest <your-chess.com-username>
```

The report is written to `reports/` as HTML + JSON and cached, so
re-opening a game is instant. Prefer clicking? A small local web UI:

```bash
.venv/bin/python app.py    # http://localhost:8765
```

![Chess Review interface](docs/preview.jpg)

*The local web interface lists recent games by username and accepts
direct game links.*

Other entry points:

```bash
.venv/bin/python review.py games <username>                 # list recent games
.venv/bin/python review.py analyze-url "<chess.com game URL>" --username <username>
.venv/bin/python review.py analyze-pgn game.pgn
```

The [live demo](https://arkhamiteuz.github.io/chess-review/) runs
Stockfish and Maia-3 findability in your browser (the 10.8 MB fp16 Maia
weights load once from Hugging Face and are cached; they are not in this
repo). The full version — per-move human context, motif tags, coach
notes — is local; setup below is the honest cost of running it.

## Setup notes

`bash setup.sh` creates the virtualenv, installs `requirements.txt`
(python-chess, requests, numpy, onnxruntime), and checks for the two
external pieces it cannot bundle:

- **Stockfish** (GPL-3.0) — if a `stockfish` binary is on your PATH, the
  script links it in. Otherwise it can download an official release build
  (`bash setup.sh --download-stockfish`), or you can place a binary at
  `stockfish/stockfish` / set `STOCKFISH_PATH` yourself.
- **Maia-3 5M ONNX** (AGPL-3.0) — the model weights are not redistributed
  here. Export the fp32 ONNX from the
  [Maia-3 project](https://github.com/CSSLab/maia3) (weights on
  [Hugging Face](https://huggingface.co/collections/MaiaChess/maia3)) and
  place it at `models/maia3-5m.fp32.onnx`, or set `MAIA_ONNX_PATH`.

Optional layers (off by default):

- `GEMINI_HELPER` — a script taking `decision <input> <questions_json>` and
  printing the Gemini Decisions API JSON. Enables `--decision`.
- `LUNA_HELPER` — a script taking `<model> <prompt>` and printing JSON with
  a `reply` field. Enables `--luna` coach notes; `COACH_LANGUAGE` sets the
  language (default English).

## How it works

- Games come from the chess.com Published-Data API (`api.chess.com/pub`);
  bot/computer games are read from the analysis page's embedded PGN. The
  web demo's Lichess import uses the public Lichess API
  (`lichess.org/api/games/user/<username>`, NDJSON with `pgnInJson`).
- Each position is analyzed by Stockfish (depth 18, multipv 2 — the gap to
  the second line flags "only moves"). Win% uses the Lichess formula
  `50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1)`; classification is by
  win% loss, accuracy is the Lichess-style approximation.
- Maia-3 is conditioned on a Lichess-scale rating approximated as
  chess.com rating + 350. The ONNX export sees only the current position
  (no move history), which slightly reduces its human-move match versus
  the full model.

## Honest limitations

- Accuracy and classifications will **not** match chess.com's numbers
  exactly — different formula, different depth. The point is the
  findability layer, not a clone of their score.
- Findability is a model estimate, not a measurement of you. Treat
  "1200: 9%" as "players around 1200 rarely find this", not a verdict.
- Local setup is not one-click: Stockfish and the Maia ONNX export are
  external downloads with their own licenses. `setup.sh` gets you most of
  the way; the web demo needs no setup at all (it fetches the Maia weights
  from Hugging Face on first use).
- The web UI is a minimal local page, not a polished app. The HTML report
  is the main output.
- Analysis takes roughly half a second per move on a typical machine.

## License

MIT — see [LICENSE](LICENSE). Stockfish is GPL-3.0 and Maia-3 is
AGPL-3.0; their binaries and weights are not included in this
repository and keep their own licenses. Not affiliated with chess.com,
Lichess, or the Maia project.
