# Team 5 "Edgy": The Complete Smart Doorbell

Kanishk Pundir · Anushka Phookan · Kasireddy Venkata Bhavanish Reddy · Arya Habbu

One ESP32-S3 hears words and sees gestures in a live "day at the door", decides what to do, and a hub on the
laptop asks our Assignment 1 battery model how long the battery will last and writes the owner a reply.

## What we built on top of the kit

| Part | What | Where |
|---|---|---|
| Two models | QAT 8-bit word and gesture models, made with **our own quantiser** (A3/A4 TODOs, unchanged) | `project_models.ipynb`, `model_word.npz`, `model_gesture.npz` |
| Placement + kernel | Both models in internal SRAM, ESP-NN SIMD (A4 verdict), set at boot | `doorbell_system/doorbell_system.ino` (`setup()`) |
| Better detection | "2 of the last 4 runs" instead of "2 in a row" (catches knocks), tuned thresholds | `doorbell_system/door_logic.h`, `doorbell_twin.py` |
| Board = twin, proven | `door_logic.h` compiled with g++ makes the same decisions as the twin | `tools/check_logic_equivalence.py` |
| Evaluation | Baseline / tuned / final on day 1 (tuned) and day 2 (frozen) | `tools/team5_evaluate.py`, `results/twin_eval.md` |
| Hub | Clear templates, guard rails on language-model replies, `/summary` | `hub/reply.py`, `hub/app.py`, `tools/hub_selftest.py` |
| Cost table | From the board's own summary + datasheet energy estimate | `tools/team5_cost_report.py` |
| Board vs twin | Lists every decision only one of them made | `tools/compare_board_twin.py` |

## Results so far (twin; the board runs are in `RUNBOOK.md`)

| day | configuration | action recall | precision | false wake-ups / h |
|---|---|---|---|---|
| 1 (tuned on) | kit baseline | 0.800 | 0.941 | 12.0 |
| 1 | **final** | **0.875** | **0.972** | **0.0** |
| 2 (never tuned on) | kit baseline | 0.861 | 0.969 | 0.0 |
| 2 | **final** | **0.944** | **1.000** | **0.0** |

## Reproduce (laptop only, about 2 minutes)

```
pip install -r requirements.txt
python door_scene.py --team 5 && python door_scene.py --team 5 --day 2
jupyter nbconvert --to notebook --execute --inplace project_models.ipynb   # models + choice + tuning, with outputs
python tools/check_logic_equivalence.py --day 1 --day 2                     # board logic == twin logic
python tools/team5_evaluate.py                                             # results/twin_eval.md
A1_MOCK=1 HUB_LM=none python tools/hub_selftest.py                         # hub rules and guard rails (stand-in battery)
```

> Re-running the notebook on another laptop can change the models by tiny amounts: the committed `.npz` files are
> final, and every board run must use them.

## Board work and demo
`RUNBOOK.md`: every board command in order (about 90 minutes), and the demo-day steps.

## Report
`reports/REPORT.md`: the draft, with every laptop-side number filled in and **[board]** where a board number goes.

## Files the brief asks for on GitHub
- [x] notebook with outputs: `project_models.ipynb`
- [x] `model_word.npz`, `model_gesture.npz`
- [x] the sketch as uploaded: `doorbell_system/`
- [x] `hub/`
- [ ] `run_*.json` (board runs: `RUNBOOK.md` step 3 and 5)
- [ ] `board_check.json` (`RUNBOOK.md` step 1)
