# Team 5 board runbook: every run the report and the demo need

Everything on the laptop side is already done and checked: both models, the tuned settings, the improved
`door_logic.h`, the hub and the evaluation tools. What is left needs **the board**. Follow this page from top to
bottom in **one sitting of about 90 minutes**. Every command is run in the repo folder.

Replace `<PORT>` with the board's port: `COM5` on Windows, `/dev/ttyACM0` on Linux, `/dev/cu.usbmodem…` on a Mac.

## 0. Set up (15 min, once)

> **Never re-run the notebook's training cells from now on.** Training on another laptop gives very slightly different
> weights (we saw this in Assignment 3), and then the board results would not match the committed `.npz` files.
> The committed `model_word.npz` / `model_gesture.npz` are final (MD5 `7eaef6d3…` word, `f1a62c8f…` gesture).

1. Python 3.11 to 3.13, then:
   ```
   pip install -r requirements.txt
   ```
2. Arduino IDE, **esp32 by Espressif Systems 3.3.3** (any 3.x). Tools: **ESP32S3 Dev Module · USB CDC On Boot:
   Enabled · PSRAM: OPI PSRAM**. Use the port marked **USB**, not UART (the PING timeout we hit in Assignment 3).
3. Make the two days (the scenes are not in git because they are 10 MB each; they are made the same every time):
   ```
   python door_scene.py --team 5
   python door_scene.py --team 5 --day 2
   ```
4. Open `doorbell_system/doorbell_system.ino` and **Upload**. Our models are already exported into it
   (`word_model.h`, `gesture_model.h`).
5. Check the board has OUR system:
   ```
   python board_link.py --port <PORT> info
   ```
   You must see `word_model=qat8 gesture_model=qat8 word_place=sram word_kernel=simd gesture_place=sram
   gesture_kernel=simd espnn=yes` and `gest_thr=0.900 gest_span=4 gest_cool=2.50`. Save a screenshot for the report.
   - `espnn=no`: the core is older than 3.x. Update it, or add `KERNEL word c` / `KERNEL gesture c` (it still works).
   - `ERR unknown setting gest_span`: you uploaded the kit's sketch, not ours.

## 1. Cost numbers (10 min)

```
python board_check.py --port <PORT>
```
Writes `board_check.json` (both models, every placement and kernel, warm and cold). Commit it.

## 2. The demo models: domain shift (5 min, brief section 3)

The kit's demo models were trained at another door. Swap them in for one minute:
```
cp kit_demo_models/word_model.h kit_demo_models/gesture_model.h doorbell_system/      (Windows: copy ... )
(upload)
python play_scene.py --team 5 --port <PORT> --seconds 60 --tag demo_models --note "kit demo models, domain shift"
python export_model.py model_word.npz --as word
python export_model.py model_gesture.npz --as gesture
(upload again, then check INFO says qat8 again)
```

## 3. The six runs of the evaluation (30 min, 5 min each)

Each line is one valid 5-minute run. **Do not touch the laptop while it plays.** If it prints `RUN INVALID`, just run
the same line again (an invalid run is the cable or the laptop, never the algorithm).

| # | Day | What it is | Command |
|---|---|---|---|
| A1 | 1 | baseline: the kit's settings and rule | `python play_scene.py --team 5 --port <PORT> --tag A_baseline --set gest_thr=0.8 gest_cool=2.0 gest_span=0 --note "kit settings and rule"` |
| B1 | 1 | tuned settings, kit rule | `python play_scene.py --team 5 --port <PORT> --tag B_tuned --set gest_thr=0.9 gest_cool=2.5 gest_span=0 --note "tuned settings, kit rule"` |
| C1 | 1 | **final** (B + 2 of the last 4) | `python play_scene.py --team 5 --port <PORT> --tag C_final --set gest_thr=0.9 gest_cool=2.5 gest_span=4 --note "final"` |
| A2 | 2 | baseline | same as A1 with `--day 2` |
| B2 | 2 | tuned, kit rule | same as B1 with `--day 2` |
| C2 | 2 | **final** | same as C1 with `--day 2` |

C minus B on both days is our **deliberate improvement** (only `gest_span` changes). The `--set` on C sets the
values that are already the board's defaults: it makes every run file say exactly what ran.

After the six runs, check the board decided what the twin decided:
```
python tools/compare_board_twin.py run_05_*.json run_05_day2_*.json
```
With SIMD a few detections may differ from the twin (Assignment 4, Q10); write down how many.

## 4. Twin agreement with our own loop (5 min, optional but good for the report)

```
python board_link.py --port <PORT> send "KERNEL word c"
python board_link.py --port <PORT> send "KERNEL gesture c"
python play_scene.py --team 5 --port <PORT> --tag C_final_kernel_c --note "final, kernel c"
python tools/compare_board_twin.py run_05_C_final_kernel_c.json
```
Expect 100 % the same as the twin. Then press RESET on the board (it starts again in SRAM + SIMD).

## 5. The whole doorbell with the hub (15 min)

Three terminals.
1. Our Assignment 1 battery server (Kanishk's repo; the trained Team 5 model is committed in `model/`, no training):
   ```
   git clone https://github.com/Kanishk-Pundir/EDGY-ASSIGNMENT1
   cd EDGY-ASSIGNMENT1
   pip install -r requirements.txt
   uvicorn app.main:app --port 8001
   ```
   `http://127.0.0.1:8001/health` must say `"team":5`.
   Check it answers the contract the hub uses:
   ```
   curl -X POST http://127.0.0.1:8001/predict -H "content-type: application/json" -d "{\"battery_v\": 3.7, \"temp_c\": 28.0, \"rings_per_day\": 12, \"wifi_rssi_dbm\": -60, \"age_months\": 8}"
   ```
   It must return `{"days_left": ..., ...}` (we got 69.67 for this reading). If the server will not start, use
   `A1_DIR=<path to EDGY-ASSIGNMENT1>` in step 2 instead
   of `A1_URL` (the hub loads `app/model.py`, `model/config.json`, `model/model.pt` itself). **Never demo with
   `A1_MOCK=1`.**
2. The hub (in this folder):
   ```
   A1_URL=http://127.0.0.1:8001 uvicorn hub.app:app --port 8000          (PowerShell: $env:A1_URL="http://127.0.0.1:8001"; uvicorn hub.app:app --port 8000)
   ```
3. The final run with the hub, both days:
   ```
   python play_scene.py --team 5 --port <PORT> --hub http://localhost:8000 --tag C_final_hub
   python play_scene.py --team 5 --port <PORT> --hub http://localhost:8000 --day 2 --tag C_final_hub
   ```
   At the start it must print `hub: team 5: battery model via A1 server http://127.0.0.1:8001`. At the end it prints
   the average time from the board's decision to the reply.

Optional, replies from a language model: install Ollama, `ollama pull qwen2.5:0.5b`, run the hub again. Our guard rails
reject any sentence that invents a number, describes a person or tells the owner to unlock anything; the template
answers instead. The template earns the same marks.

## 6. Make the cost table (2 min)

```
python tools/team5_cost_report.py --run run_05_C_final.json --check board_check.json --hub-run run_05_C_final_hub.json
```
Writes `results/cost_breakdown.md`: paste it into the report.

## 7. Commit everything

```
git add board_check.json run_05_*.json run_05_day2_*.json results/
git commit -m "Board runs: baseline, tuned, final on days 1 and 2; hub runs; board_check"
git push
```

## Demo day (19 December)

1. Before: `python board_check.py --port <PORT> --team 5 --stress 1` (one full valid day: proves the cable and laptop).
2. Start the A1 server and the hub as in step 5. Upload is already done; check `info` once.
3. The instructor gives a day N:
   ```
   python door_scene.py --team 5 --day N
   python play_scene.py --team 5 --port <PORT> --day N --hub http://localhost:8000 --tag demo
   ```
4. While it plays, say what you see: "a knock woke it up, that is a visitor; two seconds later it heard go, that is a
   ring; the hub asked our battery model and wrote the reply; tilt switched do not disturb on, so this message is held".
5. If the run is INVALID, run the same command again (allowed twice; an invalid run is never marked down).
