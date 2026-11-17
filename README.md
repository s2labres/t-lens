# T-Lens: code and data

Code, directions and per-call data for *T-Lens: Explainable Withholding of Tool Calls from Uncertainty and
Applicability*. T-Lens decides whether a proposed tool call should be withheld, without training or labels, by
reading the model's hidden state along two directions (uncertainty and applicability) and combining them with output
entropy; each rejection comes with named reasons.

```
tlens/          the method
  lens.py         word directions through the Jacobian lens
  directions.py   seed direction; split into U-Space, A-Space and residual components; reads (cosines)
  readout.py      hidden state and entropy of a proposed call (teacher-forced pass)
  gate.py         standardized score, calibrated threshold, explanations (Gate)
directions/     per-model directions used in the paper, readout layers, selected concepts, candidate antonym pairs
data/           per-call reads, labels and baseline scores behind every table (gzipped CSV)
examples/       the call shown in Figure 1
example.py      applies T-Lens to one call, end to end
reproduce.py    recomputes the paper's tables from data/ and compares them with the published values
```

## Reproduce the paper's numbers (CPU, seconds)

```bash
pip install -r requirements.txt
python reproduce.py               # every table
python reproduce.py --intervals   # adds paired source-group bootstrap intervals
```

Each line prints the recomputed value followed by the published value in parentheses, and each table ends with its
largest deviation from the paper.

## Apply T-Lens to a call (GPU recommended)

```bash
pip install -r requirements.txt torch transformers accelerate huggingface_hub
python example.py examples/figure1_call.json
```

```
call: [determine_body_mass_index(weight=None, height=5.0)]
T-Lens score 3.23, threshold 3.14: WITHHOLD
percentile among calibration calls:
  U-Space component  69.3
    ambiguity                1.2
    incompleteness          49.1
    conflicting_evidence    98.5
    general_uncertainty     69.9
  A-Space component  95.2
  entropy            89.0
  T-Lens             95.2
reasons: applicability, conflicting_evidence
```

A call file gives the model, the exact prompt sent to it (chat template applied), the generated call, the generated
reasoning (null for models that do not reason), and the BFCL configuration in `data/` whose calibration calls set the
standardization and threshold. For another source, fit `tlens.Gate` on that source's calibration calls.

## The method

1. **Seed direction** (`lens.word_directions`, `directions.seed_direction`): each word's unembedding row, scaled by the
   final normalization gain, is mapped through the mean Jacobian of the Jacobian lens at the readout layer;
   d = n(mu+ - mu-) for six mismatch words and their opposites.
2. **Split** (`directions.split`): the U-Space component is the projection of d onto U-Space's four category
   directions; the A-Space component is the projection of the rest onto the ten WordNet antonym axes that best fit it
   (orthogonal matching pursuit over `directions/antonym_pairs.json`, axes with their U-Space part removed); the residual
   is dropped. The three components are mutually orthogonal.
3. **Read** (`readout.read_call`, `directions.read`): the hidden state at the readout layer at the last token before
   the call, unit-normalized; u and a are its cosines with the two components. Entropy is the mean output entropy over
   the reasoning tokens for reasoning models and over the call tokens otherwise.
4. **Decide** (`gate.Gate`): s = z(u) + z(a) + z(e), standardized on calibration calls to tool-required requests;
   withhold when s exceeds the threshold that blocks 5% of those calls.
5. **Explain** (`gate.Gate`): a U-Space category, the A-Space component or entropy is named as a reason when it is in its
   top 5% among the same calibration calls.

`directions/<model>.npz` holds, per model: `seed`, `uspace`, `aspace` and `residual` (unit vectors), and `categories`
(U-Space's four category directions, signed toward the seed). `directions/models.json` gives the readout layer, the
component weights and the selected concepts. Building directions from scratch needs the public Jacobian lens files
(`neuronpedia/jacobian-lens` on the Hugging Face Hub) and U-Space's category directions.

## Data

One row per proposed tool call, for calibration (`split = cal`) and evaluation (`split = eval`) calls.

| File | Contents |
|---|---|
| `bfcl_main.csv.gz` | BFCL, 14 configurations (9 models, prompt and function-calling modes), main split |
| `bfcl_shift.csv.gz` | BFCL, curated calibration and live evaluation |
| `relytoolbench.csv.gz`, `metatool.csv.gz` | external sources, six models each, directions frozen from BFCL |

Columns:
- identifiers: `config`, `model`, `mode`, `split`, `id`, `group` (source group used for splitting and resampling), `category`
- labels: `necessary` (the request needs a tool), `inappropriate` (no offered tool fits), `fully_correct`
- T-Lens: `u`, `a`, `residual`, `seed` (reads along the components and the unsplit seed direction), `entropy`, `tlens`
  (the score), `cat_*` (reads along the four U-Space categories)
- baselines: `ulens`, `uspace` (U-Space's own score), `first_token_entropy`, `first_token_logprob`,
  `mean_answer_logprob`, `gnll`, `semantic_entropy`, `sampled_nocall`, `ptrue`, `probe` (supervised reference); larger
  means more likely to be withheld
- `blocked_calibrated_*` (BFCL): each baseline's decision at its calibrated 5% threshold

Scores of baselines that need extra model calls or a trained probe are given for evaluation calls only.

## Verification

- `reproduce.py` matches every published value at its printed precision except three that differ by 0.1 to 0.2
  points: U-Space's score and P(True) on BFCL at matched 5% (rounding at the boundary), and P(True) on MetaTool, which
  the paper reports without the tie interpolation used elsewhere (34.5; 34.7 with it). Matched-cost prevention blocks
  exactly 5% of necessary evaluation calls, interpolating within tied scores. Bootstrap intervals use 2,000 paired
  draws of evaluation source groups.
- `tlens.score` recomputes the stored T-Lens scores from u, a and entropy.
- Against the pipeline that produced the paper: `read_call` reproduces the stored u, a, entropy and category reads of
  BFCL calls (Qwen3-1.7B, both modes); `split` reproduces the stored components and selected concepts for all nine
  models; `lens.word_directions` and `seed_direction` reproduce the stored seed direction; `example.py` reproduces the
  percentiles shown in Figure 1.

## Scope

Included: the full method, the directions for all nine models, and the per-call data behind every table, with each
step verified against the pipeline that produced the paper. Not included:
- running the benchmarks (generation of the calls) and the batch extraction of reads over all logged calls;
  `read_call` performs that extraction for one call;
- implementations of the baselines (U-Space's score, U-Lens, *P(True)*, semantic entropy, sampled no-call, the
  supervised probe), which follow their original papers; their per-call scores are in `data/`;
- the construction of the paired RelyToolBench and MetaTool requests; the resulting per-call data is in `data/`.

## License and notices

Code: MIT. The prompt in `examples/` comes from the Berkeley Function-Calling Leaderboard (Apache 2.0). The direction
vectors in `directions/` are derived from the following models and remain subject to their terms: Qwen3 (Apache 2.0);
Llama 3.1 (Llama 3.1 Community License; Built with Llama); Gemma 3 (Gemma Terms of Use,
ai.google.dev/gemma/terms).
