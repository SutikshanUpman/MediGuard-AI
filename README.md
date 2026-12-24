# MediGuard-AI

**Context-aware ICU patient monitoring — an OpenEnv-compliant RL environment and benchmark comparing rule-based heuristics, PyTorch PPO policies (frame-stacked MLP & permutation-equivariant DeepSets), and a pluggable OpenAI-compatible LLM harness.**

> Originally built for the Meta PyTorch × Scaler OpenEnv Hackathon 2026 (archived on branch `hackathon`), then refactored for strict causal integrity, 3-action reward-grader alignment, multi-seed domain randomization, and local RTX 4060 RL training — **by Sutikshan Upman**.

- **Live console:** [https://mediguard-ai-pe46.onrender.com](https://mediguard-ai-pe46.onrender.com) *(Render free tier; allow ~50s for cold start after inactivity)*
- **Hosted PPO weights:** [https://huggingface.co/SutikshanUpman/mediguard-ppo-weights](https://huggingface.co/SutikshanUpman/mediguard-ppo-weights) *(`suppression/seed_2/best.pt`, `deterioration/seed_0/best.pt`, `triage/seed_0/best.pt`)*

---

## Live Console

The web console is served directly by FastAPI from static HTML, CSS, and vanilla JavaScript (`server/static/*`, no build step and no Gradio runtime overhead). It streams real-time clinical units with dashed 15-step causal rolling-median baselines, normal physiological reference bands, an alarm priority strip, a synchronized hover/click-lock time cursor, flat PPO action probability bars, and a 4-bed triage ward matrix. Opening the page auto-loads `deterioration` (`RL Agent (PPO)`, `seed=30000`, `randomize=True`) and starts streaming immediately.

### Deterioration (`seed=30000`, `score=1.0000`, cursor locked at step 36)
![MediGuard-AI Deterioration Telemetry Console](reports/plots/console_deterioration.png)

### Triage — 4-Bed ICU Ward (`seed=30000`, `score=0.9097`, DeepSets)
![MediGuard-AI 4-Bed Triage Console](reports/plots/console_triage.png)

### Suppression (`seed=30000`, `score=0.8674`, single-vital SpO2 artifact ignored)
![MediGuard-AI Alarm Suppression Console](reports/plots/console_suppression.png)

---

## 50-Seed Held-Out Test Benchmark (`seeds 30000–30049`, `randomize=True`)

All agents are evaluated strictly on unseen, domain-randomized episodes (varied personal baselines, crisis windows, sepsis onset times, and shuffled triage ward slots). Neither PPO nor the LLM receives `step_frac`, elapsed clock hints, ground-truth labels, or patient slot indices.

| Task | Architecture | Rule-Based Baseline | Trained PPO | Gain vs. Baseline | Omniscient Oracle | `seed=42` PPO |
|---|---|---:|---:|---:|---:|---:|
| **Suppression** (3 seeds) | Frame-stacked MLP (`149-d`) | `0.6449 ± 0.1159` | **`0.8051 ± 0.0172`** | **`+0.1602`** | `1.0000` | `0.850–0.916` |
| **Deterioration** (3 seeds) | Frame-stacked MLP (`149-d`) | `0.5800 ± 0.1303` | **`0.9771 ± 0.0040`** | **`+0.3971`** | `1.0000` | **`1.000`** |
| **Triage** (2 complete seeds*) | Equivariant DeepSets | `0.7325 ± 0.0641` | **`0.9022 ± 0.0041`** | **`+0.1697`** | `1.0000` | `0.935–0.946` |

*\*A 3rd `triage` training seed stopped at update 75 (`test50 = 0.8830 ± 0.0202`, excluded from the 2-seed mean).*

On held-out `seed=30000` (`randomize=True`), the selected clean checkpoints score:
- **Suppression:** `0.8674` (vs. Baseline `0.6526`)
- **Deterioration:** `1.0000` (vs. Baseline `0.5067`)
- **Triage (DeepSets):** `0.9097` (vs. Baseline `0.7125`)

![Held-Out 50-Seed Benchmark Comparison](reports/plots/benchmark_test50.png)

![PPO Learning Curves on Randomized Val-20](reports/plots/ppo_learning_curves.png)

![PPO Action Timelines vs Ground-Truth Patient Condition](reports/plots/action_timelines.png)

Key behaviors visible in `action_timelines.png` (`seed=30000`):
- **Suppression:** ignores a single-vital SpO2 probe glitch at step 26, fires `ALERT` across crisis steps 37–44, and drops cleanly back to `IGNORE`.
- **Deterioration:** textbook `IGNORE` (steps 1–29) → `VERIFY` on the first `BORDERLINE` step (30) → `ALERT` at step 38 → holds through `EMERGENCY` with zero `STABLE` false alarms.
- **Triage (DeepSets):** clean `IGNORE → VERIFY → ALERT` staircase on the deteriorating patient (`P0`).

---

## Caught in the Act: Fixing `VERIFY` Specification Gaming (`33.2% → 3.3%`)

During training, `best.pt` was initially selected by raw **`val_score_mean`**. On Task 2 (`deterioration`), early high-entropy checkpoints (e.g., update 15 on seed 2: `val_score = 0.9987`, `val_reward = 0.659`) gamed a blind spot in the onset-delay grader: false `ALERT`s on `STABLE` steps were penalized, **but false `VERIFY`s were not**, so the policy spammed `VERIFY` on healthy steps to guarantee zero detection delay.

Switching checkpoint selection in [train/train_ppo.py](train/train_ppo.py) to **`val_reward_mean`** (tie-break by `val_score_mean`) and promoting the converged `upd=120` checkpoints cut false-`VERIFY` spam on `STABLE` steps by **10×** while holding `false_alert = 0.0%` and `seed=42 = 1.000`:

| Seed | Old `best.pt` (`val_score` pick) | Clean `best.pt` (`upd=120`, high `val_reward`) | False-`VERIFY` Drop |
|---:|---|---|---:|
| `0` | `score=0.9821`, `r=0.6844`, `false_verify=4.6%` | `score=0.9747`, `r=0.6853`, **`false_verify=2.1%`** | `2.2×` |
| `1` | `score=0.9816`, `r=0.6621`, `false_verify=40.3%` | **`score=0.9827`**, `r=0.6832`, **`false_verify=6.5%`** | `6.2×` |
| `2` | `score=0.9989`, `r=0.6592`, `false_verify=54.7%` | `score=0.9739`, `r=0.6845`, **`false_verify=1.2%`** | **`44.5×`** |
| **Mean** | `0.9876`, `false_verify=33.2%`, `false_alert=0.0%` | **`0.9771 ± 0.0040`**, **`false_verify=3.3%`**, **`false_alert=0.0%`** | **`10.0×`** |

---

## Architecture & Environment Design

Every agent observes the **exact same strictly causal, label-free feature summary** from [mediguard/features.py](mediguard/features.py): a 15-step rolling median baseline (resistant to 1–2 step glitches without peeking at future steps or condition labels), signed deltas, scalar `baseline_delta`, 8-step OLS trend slopes, and activity context.

```mermaid
flowchart LR
    Sim["PatientSimulator<br/>(domain randomization)"] --> Feat["CausalPatientTracker<br/>(15-step rolling median + 8-step slopes)"]
    Feat --> Env["MediGuardEnv<br/>(OpenEnv API + aligned graders)"]
    Feat --> Gym["MediGuardGymEnv<br/>(149-d K=8 frame stack, no step_frac)"]
    Feat --> Base["Rule-Based Baseline<br/>(agents/baseline.py)"]
    Feat --> LLM["LLM Harness<br/>(httpx, clinical units, paced)"]
    Gym --> PPO["PyTorch PPO (RTX 4060)<br/>MLP (T1/T2) · DeepSets (T3)"]
    Env --> Server["server/app.py<br/>FastAPI OpenEnv REST + Static Console"]
    Base --> Server
    PPO --> Server
    LLM --> Server
```

### Strict 3-Action Optimality

Every action has a unique physiological regime where it is strictly optimal — `VERIFY` never collapses into a dead action:

| Action | `STABLE` | `BORDERLINE` | `EMERGENCY` |
|---|:---:|:---:|:---:|
| `0` — **IGNORE** | **`+0.2`** | `-0.2` | `-1.0` |
| `1` — **VERIFY** | `-0.1` | **`+0.7`** | `+0.3` |
| `2` — **ALERT** | `-0.5` | `+0.2` | **`+1.0`** |

- **Activity multipliers:** eating (`0.40x`) and walking (`0.50x`) discount false-alarm penalties; distressed (`1.25x`) and falling (`1.60x`) amplify emergency rewards/misses.
- **False-alarm-only fatigue:** triggers only when false `ALERT`s (`ALERT` on `STABLE`) exceed `5` in the last `30` steps, scaling **positive** rewards by `0.6x` without softening negative penalties.
- **Personalization bonus:** `+0.2` for `IGNORE` on `STABLE` after step 20.
- **Equivariant triage network ([train/networks.py](train/networks.py)):** shared per-patient encoder → symmetric leave-one-out `[mean, max]` ward pool over `j != i` → shared **3-logit** policy head (verified across all `4! = 24` permutations in [tests/test_rl.py](tests/test_rl.py), `atol=1e-5`).

| Task | Ward | Challenge | Grader |
|---|---|---|---|
| **1. Suppression** (Easy) | 1 `hypertensive` | High baseline BP, strong eating/walking excursions, 1–2 step single-vital artifacts (`p=0.21`), softened coherent 6-vital crisis | F1 of sensitivity & specificity (`VERIFY` ideal on `BORDERLINE`, `0.7` FP on `STABLE`) |
| **2. Deterioration** (Medium) | 1 `deteriorating` | Gradual sepsis drift (temp/HR/RR up, SpO2/BP down) | `0.40 × borderline_detect` (`VERIFY`/`ALERT` ≥ `borderline_onset`) + `0.60 × emergency_escalate` (`ALERT` ≥ `emergency_onset`), 15-step window, minus false-`ALERT` penalty (`>8%` on `STABLE`) |
| **3. Triage** (Hard) | `healthy`, `hypertensive`, `post_op`, `deteriorating` (shuffled) | Rank 4 patients with real false-alarm distractors (`hypertensive` crisis/artifacts, `post_op` benign excursions) | `0.50 × tie-aware NDCG@4` + `0.30 × ALERT-F1` + `0.20 × responsiveness` − concentration/hesitation penalties |

---

## Pluggable LLM Harness (Groq / Ollama / OpenAI)

[agents/llm_agent.py](agents/llm_agent.py) provides a lightweight OpenAI-compatible agent built on **pure-Python `httpx`** (avoiding Windows Application Control blocks on `openai`'s Rust `jiter` DLL), supporting `--provider groq|ollama|openai`, rate-limit pacing (`6.5s` / `7.0s`), `retry-after` backoff on short HTTP 429s, **fail-fast abort** on daily/long quota limits (`>60s`), `--no-fallback` scoring integrity, and incremental per-task saving in [eval.py](eval.py).

- **Prompt-representation finding (targeted 5-step check on `qwen/qwen3.8-27b`, `reasoning_effort="none"`):**
  - Sending raw normalized `[0, 1]` floats (`spo=0.67`) plus rescaled `r=0.19` reward feedback produced **0/5 `ALERT`** detections on crisis steps (dismissed as mild noise).
  - Denormalizing the exact same causal features to **clinical units** via `NORM_RANGES` (`HR=125 (+39, +6.6/step)bpm`, `SpO2=90.2 (-4.8)%`, etc.) and **removing reward values from history** (`recent_actions: IGNORE, ...` only) flipped crisis recall to **5/5 `ALERT`** on steps 38–42 of `seed=30000` (`281 tok/call`, `239.7 ms` avg latency, `0` retries/fallbacks).

Run a full episode against any OpenAI-compatible endpoint anytime:

```powershell
python eval.py --agent llm --provider groq --tasks suppression --seeds 30000 --no-fallback --output reports/llm_eval.json
```

*(Also supports `--provider ollama --model llama3.2` for unlimited local runs and `--provider openai`.)*

---

## Quick Start (`ai-gpu` Conda Environment)

```powershell
# 1. Activate GPU Conda env (Python 3.10 + PyTorch 2.5.1+cu121 CUDA)
conda activate ai-gpu

# 2. Optional: configure Groq API key for LLM mode
Copy-Item .env_example .env
# Edit .env and set GROQ_API_KEY=...

# 3. Run full test suite (43 tests: causality, oracle alignment, DeepSets equivariance, LLM mocks, REST/UI)
pytest tests/ -q

# 4. Evaluate Baseline and trained PPO on held-out seed 30000
python eval.py --agent baseline --tasks suppression,deterioration,triage --seeds 30000
python eval.py --agent ppo --tasks suppression,deterioration,triage --seeds 30000

# 5. Train PPO from scratch on RTX 4060 (checkpoints saved under gitignored models/)
python -m train.train_ppo --tasks suppression,deterioration,triage --seeds 0,1,2 --updates 120 --device cuda

# 6. Regenerate plots (split into --collect / --plot to avoid Windows libiomp5md conflict)
python -m train.plot_results --collect
python -m train.plot_results --plot

# 7. Launch FastAPI OpenEnv REST API + static clinical telemetry console (RL / Rule-Based / Groq LLM / Manual)
uvicorn server.app:app --host 127.0.0.1 --port 7860
```

---

## Project Structure

```text
MediGuard/
├── mediguard/          # config, simulator, features, reward, graders, env, gym_wrapper
├── agents/             # baseline, llm_agent (pure-Python httpx), rl_agent
├── train/              # networks (MLP + DeepSets), train_ppo, plot_results
├── server/             # FastAPI (OpenEnv REST + /api/ui/*) + static HTML/CSS/JS console
├── tests/              # test_env.py, test_rl.py, test_llm_eval.py, test_ui_api.py (43 tests)
├── reports/            # plots/*.png, ppo/*.json, llm_eval.json
├── models/             # Gitignored local .pt checkpoints (never committed)
├── eval.py             # Unified resumable evaluator CLI
├── openenv.yaml        # OpenEnv spec (app: server.app:app)
├── Dockerfile          # Container definition
└── entrypoint.sh       # Server or baseline evaluation entrypoint
```

### Windows 11 Environment Notes
- `gradio` remains pinned to **`6.11.0`** in `requirements.txt` for compatibility (`gradio>=6.34` pulls in `meteorjson`, blocked by Windows Application Control); the runtime console itself uses zero Gradio imports.
- `agents/llm_agent.py` uses pure-Python `httpx` instead of the `openai` SDK to avoid the blocked `jiter` Rust DLL.
- `openenv.exe validate` is blocked locally by `cryptography`'s `_rust` DLL; `openenv.yaml` is validated directly in Python (`yaml.safe_load`). Local Docker builds remain conditional on WSL/Docker Desktop engine readiness.
- Original team hackathon submission is preserved on branch `hackathon` (`239e7bf`).

## Authors

**Sutikshan Upman** · **Rajveer Gupta** · **Abdul Malik**
