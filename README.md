# Chess Review

A personal chess game-review system, like chess.com Game Review, built from
four layers:

- **Stockfish** — the ground truth: evaluation, best move, principal
  variation, move classification (best / excellent / good / inaccuracy /
  mistake / blunder / brilliant) and accuracy.
- **Maia-3 5M** — the human layer: a rating-conditioned model of human move
  choice. For every position it estimates how likely a human at a given
  rating is to find the best move ("findability"), including a ladder at
  800 / 1200 / 1600 / 2000 that separates "you should have seen that" from
  "only an engine finds that".
- **Gemini Decision-1** (optional) — motif tags for the turning points
  (hanging piece, fork, pin, king safety, ...) with calibrated probabilities,
  in a single Decisions API call.
- **GPT-6 Luna** (optional) — coach notes grounded strictly in the computed
  facts: game story, turning points with findability context, one exercise.

## Preview

![Chess Review interface](docs/preview.jpg)

The local web interface lists recent games by username and accepts direct game links. See Usage and Setup notes to run a review.

## Usage

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# List a player's recent chess.com games
.venv/bin/python review.py games <username>

# Analyze the latest game of a player
.venv/bin/python review.py analyze-latest <username> [--decision] [--luna]

# Analyze any chess.com game URL, including bot/computer games
# (bot games are not in the public archive; their PGN is read from the
# analysis page)
.venv/bin/python review.py analyze-url "https://www.chess.com/analysis/game/computer/<id>" --username <username>

# Or use the local web UI
.venv/bin/python app.py   # http://localhost:8765
```

Reports are written to `reports/` as HTML + JSON and cached.

## Setup notes

- **Stockfish**: download a Stockfish binary and either place it at
  `stockfish/stockfish` or set `STOCKFISH_PATH`.
- **Maia-3**: place the fp32 ONNX export of Maia-3 5M at
  `models/maia3-5m.fp32.onnx` or set `MAIA_ONNX_PATH`. Maia-3 is AGPL-3.0;
  the model file is not redistributed here.
- **Decision-1 / Luna** are optional and go through small helper scripts you
  provide: set `GEMINI_HELPER` (takes `decision <input> <questions_json>`,
  prints the Decisions API JSON) and `LUNA_HELPER` (takes `<model> <prompt>`,
  prints JSON with a `reply` field). API keys stay in your own helper /
  secret store, never in this repo. Coach language: `COACH_LANGUAGE`
  (default English).

## How it works

- Username games come from the chess.com Published-Data API
  (`api.chess.com/pub`); a descriptive User-Agent is required.
- Bot/computer games are fetched from the analysis page's embedded PGN.
- Win% uses the Lichess formula
  `50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1)`; classification is by
  win% loss. Accuracy is the Lichess-style approximation, so it will not
  match chess.com's number exactly.
- Maia is conditioned on a Lichess-scale rating approximated as
  chess.com rating + 350 (`ELO_OFFSET`).
- The ONNX Maia export sees only the current position (no move history),
  which slightly reduces its human-move match versus the full model.

## License

Personal project. Stockfish is GPL-3.0 and Maia-3 is AGPL-3.0; their
binaries/weights are not included in this repository.
