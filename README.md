# T-Lens: code and data

Code and per-call data for the paper *T-Lens: Explainable Withholding of Tool Calls from Uncertainty and Applicability*.

```
tlens/            the method (directions, score, threshold, explanations)
data/             per-call data behind every table in the paper (6 MB, gzipped CSV)
reproduce.py      recomputes the paper's numbers from data/ and compares them with the published values
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python reproduce.py               # every table, about 3 seconds
python reproduce.py --intervals   # adds paired source-group bootstrap intervals, about 30 seconds
```

Each line prints the recomputed value followed by the published value in parentheses, and each table ends with
its largest deviation.

## The method (`tlens/`)

`directions.py`
- `word_directions`: Jacobian-lens direction of each word (unembedding row through the transposed mean Jacobian of
  the lens at the readout layer).
- `seed_direction`: d = n(mu+ - mu-) from the six mismatch words and their opposites (`SEED_POSITIVE`, `SEED_NEGATIVE`).
- `split`: projects d onto the span of U-Space's four directions (U-Space component), selects ten WordNet antonym axes
  that best fit the rest by orthogonal matching pursuit (A-Space component), and returns the remainder (residual).
- `read`: cosine between hidden states and a direction; u and a are the reads along the U-Space and A-Space components.

`gate.py`
- `score`: s = z(u) + z(a) + z(e), each standardized on calibration calls to tool-required requests; a missing
  entropy gets the calibration mean.
- `threshold`, `block`: the calibrated threshold that blocks 5% of those calls, and the resulting decisions.
- `reasons`: a component or U-Space category is named as a reason when it is in its top 5% among calibration calls.

Building directions requires model weights, the Jacobian lens and U-Space's directions, which are not included.
`reproduce.py` therefore starts from the per-call reads in `data/`, and first checks that `tlens.score` recomputes
the stored T-Lens scores.

## Data (`data/`)

One row per proposed tool call, for calibration (`split = cal`) and evaluation (`split = eval`) calls.

| File | Contents |
|---|---|
| `bfcl_main.csv.gz` | BFCL, 14 configurations, main split |
| `bfcl_shift.csv.gz` | BFCL, curated calibration and live evaluation |
| `relytoolbench.csv.gz`, `metatool.csv.gz` | external sources, six models each, directions frozen from BFCL |

Columns:
- identifiers: `config`, `model`, `mode` (prompt or function calling), `split`, `id`, `group` (source group used for
  splitting and resampling), `category`
- labels: `necessary` (the request needs a tool), `inappropriate` (no offered tool fits), `fully_correct`
- T-Lens: `u`, `a` (reads along the U-Space and A-Space components), `residual`, `seed` (read along the unsplit seed
  direction), `entropy`, `tlens` (the score), `cat_*` (the four U-Space categories, signed)
- baselines: `ulens`, `uspace` (U-Space's own score), `first_token_entropy`, `first_token_logprob`,
  `mean_answer_logprob`, `gnll`, `semantic_entropy`, `sampled_nocall`, `ptrue`, `probe` (supervised reference);
  larger means more likely to be withheld
- `blocked_calibrated_*` (BFCL): each baseline's decision at its calibrated 5% threshold

Baseline scores that need extra model calls or a trained probe are given for evaluation calls only.

## Notes on reproduction

Matched-cost prevention blocks exactly 5% of necessary evaluation calls, interpolating within tied scores as if ties
were broken at random. All values match the paper at its printed precision except three, which differ by 0.1 to
0.2 points: U-Space's score and P(True) on BFCL at matched 5% (rounding at the boundary), and P(True) on MetaTool
(34.7 here; the paper's 34.5 was computed without tie interpolation). Bootstrap intervals use 2,000 paired draws of
evaluation source groups.

## License

MIT.
