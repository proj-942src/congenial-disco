# LGA MVP — code for the AAAI-27 proposal (E0/E1/E2/E5 minimal scope)

This is the trimmed-down, "must-do-before-deadline" scope agreed on:

```
E0: Naive sequential LoRA
E1: EWC-LoRA + InfLoRA           (AM-LoRA / I-LoRA deferred to phase 2)
E2: Localization-NSP (ours)       + LAS with 3 simple anchor strategies
E5: Fisher (diag + low-rank G^T G) vs Jacobian principal angle / CKA / Grassmann
```

E3 (vs. GUI-AiF) is intentionally code-free in this MVP: cite GUI-AiF's
reported numbers directly in the results table and label the column
"GUI-AiF (reported)"; only attempt a real RFT reproduction later if you have
spare time before the deadline, or as a rebuttal-stage addition.

## Step 0: run `inspect_env.py` first

I don't have access to your actual GUI-AiF clone or your ScreenSpot data
files, so `model_interface.py` / `data_interface.py` are filled in against
the MOST COMMON setup (plain HF `Qwen2.5-VL` + the standard ScreenSpot JSON
format used by SeeClick/ScreenSpot-v2/Pro), not your verified real files.

```bash
python inspect_env.py --model_path Qwen/Qwen2.5-VL-7B-Instruct \
                       --data_sample /path/to/one/train.json
```

Paste me the output (model config / transformers version / a real data
sample) and I'll correct the two files below to match exactly instead of you
guessing at field names.

## Two files that are filled in with a best guess — verify and adjust

1. **`model_interface.py`** — `build_model()`. Currently assumes a plain HF
   `Qwen2_5_VLForConditionalGeneration` checkpoint, LoRA attached via `peft`,
   plus a small auxiliary `GroundingHead` (hidden_size -> 4) added on top of
   the last hidden state, because most GUI grounding models decode
   coordinates as **text tokens**, not through a continuous head — and
   LG-NSP needs a genuinely differentiable `pred = f(x, theta)` to compute a
   Jacobian against. The head is trained once during task 0 and then frozen
   (`wrapper.freeze_head()`, called automatically in `train.py`) so that all
   later-measured forgetting is attributable to the LoRA parameters, not the
   head drifting too. If your local GUI-AiF checkpoint already exposes a
   continuous grounding head, use that instead — paste me what you find.
2. **`data_interface.py`** — `ScreenSpotTaskDataset` / `build_task_stream()`.
   Currently assumes the standard ScreenSpot JSON format (`img_filename`,
   `instruction`, `bbox` as `[x1,y1,x2,y2]` pixels) with images in a sibling
   `images/` folder, and guesses at `mobile/web/desktop` and `1080p/4k` as
   the domain-in-flux / resolution-in-flux stage names — confirm the exact
   stage order and file layout against GUI-AiF's actual released splits.

Nothing else in the repo should need to change for the MVP scope. Search for
`TODO` across the repo to find every place that needs your input:

```bash
grep -rn "TODO" .
```

## File map

| File | What it does | Used by |
|---|---|---|
| `cl_utils.py` | CL accuracy matrix `A[i][j]`, `final_acc`/`forgetting`/`retention` | all experiments |
| `model_interface.py` | **fill in** — model/LoRA/data glue | all experiments |
| `data_interface.py` | **fill in** — ScreenSpot loading, task stream | all experiments |
| `ewc.py` | E1: diagonal Fisher (standard EWC) + low-rank empirical Fisher `G^T G` | E1, E5 |
| `inflora.py` | E1: input-activation subspace + null-space projection | E1 |
| `lgnsp.py` | E2 (ours): localization-Jacobian subspace + null-space projection | E2, E5 |
| `las.py` | E2: anchor selection — `random` / `high_loss` / `high_jacobian_norm` | E2, E4 |
| `geometry_analysis.py` | E5: principal angles, CKA, Grassmann distance, correlation | E5 |
| `train.py` | main CLI: runs E0/E1/E2 depending on `--method` | E0, E1, E2 |
| `run_geometry_e5.py` | E5 driver, reads checkpoints from a `train.py --method ewc` run | E5 |
| `toy_verify.py` | numpy-only, no-GPU-needed sanity check of the core math (see caveat below) | dev-time only |

## Running on your remote GPU server

```bash
# one-time setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# E0
python train.py --method naive   --protocol domain --data_root /data/screenspot

# E1
python train.py --method ewc     --protocol domain --data_root /data/screenspot
python train.py --method inflora --protocol domain --data_root /data/screenspot \
    --inflora_layers model.layers.10.self_attn.q_proj model.layers.20.self_attn.q_proj

# E2 (ours)
python train.py --method lgnsp   --protocol domain --data_root /data/screenspot \
    --anchor_strategy high_jacobian_norm

# repeat all of the above with --protocol resolution

# E5 (after an EWC run and an LGNSP run have produced checkpoints —
# see the note in run_geometry_e5.py about adding a one-line
# torch.save(...) checkpoint call inside train.py's task_train_fn first)
python run_geometry_e5.py --protocol domain --data_root /data/screenspot \
    --checkpoint_dir ./checkpoints_ewc
```

Each `train.py` run prints the `CLResult.summary()` line (`final_acc`,
`forgetting`, per-task `retention`) and saves `results_<method>_<protocol>.npz`
containing the raw `A` matrix — collect these across methods into one table
for the paper's main results.

## About `toy_verify.py`

This is a **numpy-only, no-GPU, no-torch** synthetic sanity check — you can
run it anywhere, including a laptop with no ML environment at all:

```bash
python toy_verify.py
```

It builds a tiny linear model with a classification head and a localization
head sharing the same parameters, simulates 3 sequential domains, and checks
that the diagonal-Fisher / low-rank-Fisher / Jacobian computations and the
null-space projection all run without errors and produce sane numbers.

**Honest caveat, worth keeping in mind**: because the toy model is fully
linear, the intended effect (classification-Fisher and localization-Jacobian
being meaningfully misaligned, with LG-NSP retaining old-task performance
better) does not come out cleanly in every run — a linear model's Jacobian
is dominated by the shared input subspace regardless of which loss produced
the gradient, so the "misalignment" signal here is weak and unstable, and
LG-NSP does not consistently beat every baseline in this toy. This is
expected, not a bug: Kunstner et al. (NeurIPS 2019, *"Limitations of the
Empirical Fisher Approximation"*) show the empirical-Fisher-vs-Gauss-Newton
gap is most pronounced in **nonlinear** models and **away from convergence**
— exactly the real VLM + LoRA setting, not a linear toy. Treat `toy_verify.py`
purely as a check that the code runs and the shapes/math are wired correctly,
not as evidence for or against the paper's central claim — that evidence has
to come from the real E1/E2/E5 runs on the actual grounding model.

## Deferred to phase 2 (only build if the MVP results look promising)

- AM-LoRA, I-LoRA baselines for E1.
- Real GUI-AiF RFT reproduction for E3 (currently: cite their reported numbers only).
- The full "marginal contribution to the Jacobian subspace" greedy anchor
  selection for LAS (stub left at the bottom of `las.py`) — only build this
  once `high_jacobian_norm` has shown a clear win over `random`.
