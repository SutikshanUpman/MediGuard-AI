# MediGuard-AI

**Context-aware ICU patient monitoring — an OpenEnv-compliant RL environment and benchmark comparing rule-based heuristics, a zero-shot Groq LLM (`qwen/qwen3.8-27b`), and trained PyTorch PPO policies (frame-stacked MLP & permutation-equivariant DeepSets).**

> Built from the original Meta PyTorch × Scaler OpenEnv Hackathon 2026 submission (archived on branch `hackathon`), then refactored for causal integrity, reward-grader alignment, multi-seed domain randomization, and local RTX 4060 RL training.

---

## Architecture

Both the RL agents, the rule-based baseline, and the LLM observe the **exact same strictly causal, label-free feature summary** (`mediguard/features.py`) — rolling median baseline over the last 15 steps, signed deltas, scalar `baseline_delta`, OLS trend slopes over 8 steps, and activity context. No ground-truth labels, no future leakage, no elapsed-clock (`step_frac`) feature, and no patient slot index are exposed.

```mermaid
flowchart LR
    Sim["PatientSimulator<br/>(5 patient types, optional domain randomization)"] --> Feat["CausalPatientTracker<br/>(15-step rolling median + 8-step OLS slopes)"]
    Feat --> Env["MediGuardEnv<br/>(OpenEnv dict API + aligned graders)"]
    Feat --> Gym["MediGuardGymEnv<br/>(149-d causal K=8 frame stack, no step_frac)"]
    Feat --> Base["Rule-Based Baseline<br/>(agents/baseline.py)"]
    Feat --> LLM["Groq LLM Agent<br/>(httpx REST, qwen/qwen3.8-27b, paced)"]
    Gym --> PPO["PyTorch PPO (RTX 4060)<br/>MLP (T1/T2) · DeepSets (T3)"]
    Env --> Server["server/app.py<br/>FastAPI OpenEnv REST + Gradio Demo"]
    Base --> Server
    PPO --> Server
    LLM --> Server
```

---

## Three Tasks & Strict 3-Action Optimality

Every action has a **unique physiological regime** where it is strictly optimal — `VERIFY` never collapses into a dead action:

| Action | `STABLE` | `BORDERLINE` | `EMERGENCY` |
|---|:---:|:---:|:---:|
| `0` — **IGNORE** | **`+0.2`** | `-0.2` | `-1.0` |
| `1` — **VERIFY** | `-0.1` | **`+0.7`** | `+0.3` |
| `2` — **ALERT** | `-0.5` | `+0.2` | **`+1.0`** |

- **Activity multipliers:** eating (`0.40x`) and walking (`0.50x`) discount false-alarm penalties; distressed (`1.25x`) and falling (`1.60x`) amplify emergency rewards/misses.
- **Alarm fatigue fix:** triggers only on **false alerts** (`ALERT` on `STABLE`, `> 5` in the last 30 steps → `0.6x` multiplier on **positive** rewards only; negative penalties are never softened).
- **Personalization bonus:** `+0.2` for `IGNORE` on `STABLE` after step 20.
- **Domain randomization (`randomize=True`):** randomizes baselines, sepsis onset (`10–30`), crisis windows (`16–45`), and triage patient slot ordering so RL agents cannot memorize timestep 30 or patient index `P2`.

| Task | Ward Composition | Challenge | Grader Formula |
|---|---|---|---|
| **1. Suppression** (Easy) | 1 `hypertensive` | High baseline BP, strong benign eating/walking spikes, 1–2 step single-vital self-correcting sensor artifacts (`p=0.21`), softened coherent 6-vital crisis | F1 of sensitivity & specificity (`VERIFY` credited on `BORDERLINE`, penalized `0.7` FP on `STABLE`) |
| **2. Deterioration** (Medium) | 1 `deteriorating` | Gradual sepsis drift (temp/HR/RR up, SpO2/BP down) over 60 steps | `0.40 × borderline_detect` (`VERIFY`/`ALERT` ≥ `borderline_onset`) + `0.60 × emergency_escalate` (`ALERT` ≥ `emergency_onset`), 15-step window, minus false-`ALERT` penalty (`>8%` on `STABLE`) |
| **3. Triage** (Hard) | `healthy`, `hypertensive`, `post_op`, `deteriorating` (shuffled) | Rank 4 concurrent patients with false-alarm distractors (`hypertensive` crisis + artifacts, `post_op` benign single-vital excursions) | `0.50 × tie-aware NDCG@4` + `0.30 × ALERT-F1` + `0.20 × responsiveness` − concentration penalty (differentiable steps only) − hesitation penalty |

---

## Caught in the Act: Trajectory Plots Expose `VERIFY` Specification Gaming

During Phase 3, `train_ppo.py` originally saved `best.pt` by **`val_score_mean`**. On Task 2 (`deterioration`), **seed 2** peaked at `val_score = 0.9987` on **update 15** (while entropy was still high at `0.747` and `val_reward` lagged behind at `0.659`). Inspecting the trajectory plot revealed why: Task 2's onset-delay grader only penalizes false `ALERT`s on `STABLE` — not false `VERIFY`s — so the early checkpoint spammed `VERIFY` across healthy steps to catch onset immediately!

**Fix applied:** switched `best.pt` selection in [train_ppo.py](train/train_ppo.py) to **`val_reward_mean`** (tie-break by `val_score_mean`) and promoted the already-saved `upd=120` `last.pt` checkpoints across all 3 seeds — cutting false-`VERIFY` spam on `STABLE` steps by **10× (`33.2% → 3.3%`)** while keeping `seed=42` at **`1.000`** and `false_alert = 0.0%`:

| Seed | Old `best.pt` (`val_score` pick) | Promoted Clean `best.pt` (`upd=120`) | False-`VERIFY` Reduction |
|---:|---|---|---:|
| `0` | `score=0.9821`, `r=0.6844`, `false_verify=4.6%` | `score=0.9747`, `r=0.6853`, **`false_verify=2.1%`** | `2.2×` |
| `1` | `score=0.9816`, `r=0.6621`, `false_verify=40.3%` | **`score=0.9827`**, `r=0.6832`, **`false_verify=6.5%`** | `6.2×` |
| `2` | `score=0.9989`, `r=0.6592`, `false_verify=54.7%` | `score=0.9739`, `r=0.6845`, **`false_verify=1.2%`** | **`44.5×`** |
| **Mean** | `0.9876`, `false_verify=33.2%`, `false_alert=0.0%` | **`0.9771 ± 0.0040`**, **`false_verify=3.3%`**, **`false_alert=0.0%`** | **`10.0×`** |

---

## 50-Seed Held-Out Test Benchmark (`seeds 30000–30049`, `randomize=True`)

- **Tasks 1 & 2:** Frame-stacked MLP Actor-Critic (`8 × 18 + 5 = 149` causal dims, `128×128` Tanh), 3 RL seeds × 460,800 env steps each.
- **Task 3:** **Strictly permutation-equivariant DeepSets Actor-Critic** — shared per-patient encoder → symmetric leave-one-out `[mean, max]` ward pool → shared **3-logit** policy head (verified across all `4! = 24` permutations in [test_rl.py](tests/test_rl.py), `atol=1e-5`).

| Task | Rule-Based Baseline | Trained PPO (Clean Checkpoints) | Gain | Omniscient Oracle | `seed=42` PPO |
|---|---:|---:|---:|---:|---:|
| **Suppression** (3 seeds) | `0.6449 ± 0.1159` | **`0.8051 ± 0.0172`** | **`+0.1602`** | `1.0000` | `0.850–0.916` |
| **Deterioration** (3 seeds) | `0.5800 ± 0.1303` | **`0.9771 ± 0.0040`** | **`+0.3971`** | `1.0000` | **`1.000`** |
| **Triage DeepSets** (2 complete seeds*) | `0.7325 ± 0.0641` | **`0.9022 ± 0.0041`** | **`+0.1697`** | `1.0000` | `0.935–0.946` |

*\*A 3rd `triage` seed was canceled at update 75 (partial local checkpoint `test50 = 0.8830 ± 0.0202`, not included in the 2-seed mean).*

### Visual Diagnostics

![PPO Learning Curves on Randomized Val-20](reports/plots/ppo_learning_curves.png)

![Held-Out 50-Seed Benchmark Comparison](reports/plots/benchmark_test50.png)

![PPO Action Timelines vs Ground-Truth Patient Condition](reports/plots/action_timelines.png)

In `action_timelines.png` (`test seed=30000`):
- **Suppression:** ignores the single-vital SpO2 probe artifact dip at step 26, fires `ALERT` across crisis steps 37–44, drops cleanly back to `IGNORE`.
- **Deterioration (clean `last.pt`):** textbook `IGNORE` (steps 1–29) → **`VERIFY`** on the exact first `BORDERLINE` step (30) → **`ALERT`** at step 38 → holds through `EMERGENCY` with zero `STABLE` false alarms.
- **Triage (DeepSets):** clean `IGNORE → VERIFY → ALERT` staircase on the deteriorating patient (`P0`).

---

## `seed=30000` Comparison: Baseline vs. Groq LLM vs. PPO

To respect Groq's **100 RPD / 10 RPM / 8K TPM** free-tier limits, [eval.py](eval.py) paces calls (`6.5s` default, `7.0s` triage), uses pure-Python `httpx` with `qwen/qwen3.8-27b` (`reasoning_effort="none"`, `max_completion_tokens=128`, `response_format={"type": "json_object"}`), disables silent fallbacks (`--no-fallback`), and merges results incrementally into [reports/llm_eval.json](reports/llm_eval.json) (**1 task per daily reset**).

| Task (`seed=30000`, `randomize=True`) | Rule-Based Baseline | Groq LLM (`qwen/qwen3.8-27b`, non-reasoning) | Trained PPO |
|---|---:|---:|---:|
| **Suppression** | `0.6526` (`r=0.580`) | *Pending (clinical-units rerun)* | **`0.8674`** (`r=0.608`) |
| **Deterioration** | `0.5067` (`r=0.632`) | *Pending (Day 2)* | **`1.0000`** (`r=0.676`) |
| **Triage** | `0.7125` (`r=0.598`) | *Pending (Day 3)* | **`0.9097`** (`r=0.614`) |

> **Prompt-representation finding (fixed in `fe92e4e`):**
> An initial normalized-float prompt (`v[spo=0.67]`, plus rescaled `r=0.19` in history) scored `0.0000` on `suppression` (removed from `reports/llm_eval.json` so it is not misread as the fixed prompt's score). Switching [llm_agent.py](agents/llm_agent.py) to **clinical units** (`HR=125 (+39, +6.6/step)bpm`, `SpO2=90.2 (-4.8)%`, etc.) and **removing reward leakage** (`recent_actions: IGNORE, ...` only) flipped `qwen/qwen3.8-27b` (`reasoning_effort="none"`) to **5/5 `ALERT` crisis recall** on steps 38–42 of `seed=30000` (`1,407` tokens ≈ `281 tok/call`, `239.7 ms` avg latency, `0` fallbacks/retries).

**Populate all 3 full 60-step runs across three daily Groq resets (60 calls each, ~6.5–7 min per task):**

```powershell
# Reset 1 — Suppression (60 calls, ~6.5 min)
python eval.py --agent llm --provider groq --tasks suppression --seeds 30000 --no-fallback --output reports/llm_eval.json

# Reset 2 — Deterioration (60 calls, ~6.5 min)
python eval.py --agent llm --provider groq --tasks deterioration --seeds 30000 --no-fallback --output reports/llm_eval.json

# Reset 3 — Triage (60 calls, ~7.0 min)
python eval.py --agent llm --provider groq --tasks triage --seeds 30000 --no-fallback --output reports/llm_eval.json
```

---

## Setup & Commands (`ai-gpu` Conda Environment)

```powershell
# 1. Activate the GPU Conda environment (Python 3.10 + PyTorch 2.5.1+cu121 CUDA)
conda activate ai-gpu

# 2. Configure API key (optional — only needed for Groq LLM mode)
Copy-Item .env_example .env
# Edit .env and set GROQ_API_KEY=...

# 3. Run full test suite (37 tests: causality, oracle alignment, DeepSets equivariance, LLM mocks, REST/UI)
pytest tests/ -v

# 4. Run evaluation (supports --provider groq|ollama|openai, --no-fallback, --steps)
python eval.py --agent baseline --tasks suppression,deterioration,triage --seeds 30000
python eval.py --agent ppo --tasks suppression,deterioration,triage --seeds 30000

# 5. Train PPO from scratch on RTX 4060 (checkpoints saved to gitignored models/)
python -m train.train_ppo --tasks suppression,deterioration,triage --seeds 0,1,2 --updates 120 --device cuda

# 6. Regenerate plots (split into --collect / --plot to avoid Windows libiomp5md conflict)
python -m train.plot_results --collect
python -m train.plot_results --plot

# 7. Launch FastAPI OpenEnv REST API + Gradio interactive UI (Rule-Based / RL Agent / Groq LLM / Manual)
uvicorn server.app:app --host 127.0.0.1 --port 7860
```

---

## Project Structure

```text
MediGuard/
├── mediguard/          # config, simulator, features, reward, graders, env, gym_wrapper
├── agents/             # baseline, llm_agent (pure-Python httpx), rl_agent
├── train/              # networks (MLP + DeepSets), train_ppo, plot_results
├── server/             # Single deduplicated FastAPI (OpenEnv REST) + Gradio UI
├── tests/              # test_env.py, test_rl.py, test_llm_eval.py (37 tests)
├── reports/            # plots/*.png, ppo/*.json, llm_eval.json
├── models/             # Gitignored local .pt checkpoints (never committed)
├── eval.py             # Unified resumable evaluator CLI
├── openenv.yaml        # OpenEnv spec (app: server.app:app)
├── Dockerfile          # Container definition
└── entrypoint.sh       # Server or baseline eval entrypoint
```

### Environment Notes (Windows 11)
- `agents/llm_agent.py` uses pure-Python **`httpx`** against OpenAI-compatible REST endpoints instead of the `openai` SDK to avoid Windows Application Control blocking the `jiter` Rust DLL.
- `gradio` is pinned to **`6.11.0`** in `pyproject.toml` and `requirements.txt` because `gradio>=6.34` pulls in `meteorjson`, which is also blocked by Windows Application Control.
- `openenv.exe validate` is blocked locally by `cryptography`'s `_rust` DLL; `openenv.yaml` is validated directly in Python (`yaml.safe_load`). Local Docker Engine verification remains conditional on WSL/Docker Desktop readiness.
- Original hackathon submission is archived on branch `hackathon` (`239e7bf`).

## Authors

**Sutikshan Upman** · **Rajveer Gupta** · **Abdul Malik**
