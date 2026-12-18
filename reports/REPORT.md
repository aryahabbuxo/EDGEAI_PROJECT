# Course Project: The Complete Smart Doorbell
**Team 5 "Edgy":** Kanishk Pundir, Anushka Phookan, Kasireddy Venkata Bhavanish Reddy, Arya Habbu

> Every number below comes from our own runs: the board runs (`run_05_*.json`, `board_check.json`, all valid on the
> first try, 0 lost frames) and the laptop twin (`python tools/team5_evaluate.py`, notebook `project_models.ipynb`).
> The board made exactly the same detections and actions as the twin in every run (§3.2).

## 1. Our doorbell in one picture

```
 laptop: play_scene.py            ESP32-S3 (doorbell_system.ino)                         laptop: hub/
 sound 16 kHz + motion 50 Hz -->  MFCC (A2) -> word model qat8 (A3)  \                    visitors today
 real time over USB, 10.2 MB/day  motion window -> gesture model qat8  > detector -> door ->  A1 battery model (days left)
                                  both int8, SRAM, ESP-NN SIMD (A4)   /  (2 of last 4)       template reply (+ guard rails)
                                                                       1,881 B/day out, never sound
```

**One visitor, from sound to reply.** A visitor knocks. The gesture model runs every 200 ms on the last 2 s of motion;
two of its last four answers say *knock* with probability 0.9 or more, so the detector reports a knock and the door
wakes up: action `visitor`, sent as a 20-byte frame. Three seconds later the visitor says "go": the MFCC pipeline turns
each 20 ms of sound into 13 numbers, the word model runs every 200 ms on the last second, two answers in a row say
*go* (≥ 0.8), and because the door is awake the action is `ring`. The hub counts the visitor, asks our Assignment 1
model for the days of battery left with `rings_per_day` = visitors so far today, and writes: *A visitor said "go": they
are asking you to come to the door. Battery: about N days left.*

## 2. Our decisions

### 2.1 The two models (notebook section 4b)
Both made with our own quantiser from Assignments 3 and 4 (TODO 1 to 3 Arya, TODO 4 Anushka, pasted unchanged; the
notebook's tests pass: 8-bit agreement with float 98 %). Held-out clip accuracy:

| model | float | PTQ 8 | PTQ 4 | PTQ 3 | PTQ 2 | QAT 8 | QAT 4 | QAT 3 | QAT 2 |
|---|---|---|---|---|---|---|---|---|---|
| word (72 clips) | 0.903 | 0.889 | 0.875 | 0.903 | 0.361 | **0.903** | 0.889 | 0.875 | 0.931 |
| gesture (120 windows) | 0.908 | 0.900 | 0.925 | 0.825 | 0.350 | **0.925** | 0.925 | 0.925 | 0.850 |

**We chose QAT 8-bit for both.**
- One word clip is 1.4 points and one gesture window 0.83 points, so 3, 4 and 8 bits are within noise of each other.
- 2-bit is stored one weight per byte here: no smaller and no faster as built (Assignment 4, Q12).
- Word QAT 2 has the best clip score but is **less sure of itself**: on the day-1 stream at the word threshold 0.8 it
  caught 5 of 13 words, against 12 of 13 for QAT 8. Clip accuracy and stream performance are different numbers.
- 8-bit is what ESP-NN's SIMD kernel runs, and it matched our own loop on 120/120 windows in Assignment 4.

### 2.2 Where they live and what runs them
Both models' weights in **internal SRAM**, int8 layers on **ESP-NN SIMD** (set in `setup()`; `PLACE`/`KERNEL` still
change it). Together they need about 84 KB (word 43,416 B, gesture 41,048 B) against a largest free SRAM block of about
270 KB in Assignment 4. Assignment 4 showed why: our 41 KB model does not fit the 32 KB data cache, so flash and PSRAM
stay slower even warm, and SIMD is 5.12× faster than our loop only when the weights are in SRAM.

Measured on our board with both models loaded (`board_check.json`, warm average, µs per run; cold was within 1.5 % of
warm everywhere). Free SRAM with the whole system running: 222,408 B (largest block 163,828 B); no placement failed.

| model | place | c (our loop) | ansi (ESP-NN) | simd (ESP-NN) | simd vs c |
|---|---|---|---|---|---|
| word | **sram** | 3,826 | 2,381 | **689** | **5.56×** |
| word | psram | 4,294 | 2,853 | 1,356 | 3.17× |
| word | flash | 4,484 | 3,044 | 2,228 | 2.01× |
| gesture | **sram** | 3,592 | 2,227 | **621** | **5.79×** |
| gesture | psram | 4,032 | 2,672 | 1,252 | 3.22× |
| gesture | flash | 4,221 | 2,851 | 2,086 | 2.02× |

SRAM + SIMD is the fastest cell for both models, as in Assignment 4, so it is what the sketch uses.

### 2.3 Detection on a continuous stream: tuned on day 1, frozen for day 2
The kit's detector fires when `need` runs **in a row** agree. Looking at the scorer's lists on day 1, most lost actions
came from **knocks**: a knock is a short spike, so its 2-second windows, 200 ms apart, come out *knock, idle, knock*
and "2 in a row" never fires. A missed knock also loses the command after it, because the door never woke up.

Our change in `door_logic.h` (and the same rule in `doorbell_twin.py`): **`need` agreeing runs within the last `span`
runs** (2 of the last 4 for gestures). With `span` = 0 it is exactly the kit's rule. `tools/check_logic_equivalence.py`
compiles `door_logic.h` with g++ and checks it makes the same detections and actions as the twin: identical on both
days and three configurations.

Settings, chosen on day 1 only: `gest_thr` 0.80 → **0.90** (most of the baseline's false gestures
were between 0.86 and 0.94: shakes at 182.6 s 0.86, 229.8 s 0.91, 255.8 s 0.93; circles at 238.4 s 0.90, 270.0 s 0.94), `gest_cool` 2.0 → **2.5 s** (a gesture was echoed 2.0 to 2.5 s later), `gest_span` **4**.
Word settings stay at the kit's values: word precision and recall were already 0.92 on day 1. Hops stay at 10:
halving the cost (hop 20) dropped action recall to 0.70 (gesture) and 0.75 (word) on day 1; hop 5 needs a longer span
to recover and doubles the cost.

## 3. Evaluation

### 3.1 Two kinds of numbers
Clip accuracy (table 2.1) asks "is this one window right?". The stream scores ask "did the doorbell do the right
thing at the right time?". They differ because on the stream one model error can be harmless (filtered by the threshold,
or the door is asleep) or double (a missed wake-up also loses the command), and because detection settings trade recall
for precision.

### 3.2 Both days, baseline against final (board runs; the twin gives the same numbers)

| day | configuration | action recall | action precision | F1 | false wake-ups / h | avg delay (s) |
|---|---|---|---|---|---|---|
| 1 | A baseline (kit settings, kit rule) | 0.800 (32/40) | 0.941 | 0.865 | 12.0 | 0.58 |
| 1 | B tuned settings, kit rule | 0.825 (33/40) | 0.971 | 0.892 | 0.0 | 0.60 |
| 1 | **C final (B + 2 of last 4)** | **0.875 (35/40)** | **0.972** | **0.921** | **0.0** | 0.62 |
| 2 | A baseline | 0.861 (31/36) | 0.969 | 0.912 | 0.0 | 0.65 |
| 2 | B tuned settings, kit rule | 0.889 (32/36) | 1.000 | 0.941 | 0.0 | 0.71 |
| 2 | **C final** | **0.944 (34/36)** | **1.000** | **0.971** | **0.0** | 0.70 |

Day 2 was never used for tuning. With 36 to 40 actions a day, one action is 2.5 to 2.8 points, so the gain from A to C
(+3 actions on day 1, +3 on day 2) is small in absolute terms but in the same direction on both days, and it never
cost precision. These are the board's own runs (`run_05_A_baseline.json` … `run_05_day2_C_final.json`), all valid on
the first try with 0 lost frames. `tools/compare_board_twin.py` found **no disagreement** between the board and the twin:
the same detections and actions at the same times in all six runs, in both hub runs, and in the final run with our own
loop (kernel `c`), even though the board runs ESP-NN SIMD, whose rounding differs slightly from ours (Assignment 4).

### 3.3 The deliberate improvement: "2 of the last 4" (B → C, everything else equal)
Only `gest_span` changes between B and C. Day 1: recall 0.825 → 0.875 at the same precision; day 2: 0.889 → 0.944 at
precision 1.000. The two extra actions per day are knocks that now wake the door, and the commands that follow them.
Measured on the board, both days (B and C rows above).

### 3.4 Our operating point
For a doorbell, a false alarm is cheap but annoying and a false **urgent** is the worst false alarm, while a missed
visitor is a person left standing at the door. We raised the gesture threshold (fewer false shakes and false wakes,
12 → 0 per hour on day 1) and recovered the recall it cost with the voting rule, rather than lowering the threshold.
On days 1 and 2 the final system made no false urgent and no false wake-up.

### 3.5 The kit's demo models at our door (domain shift)
The kit's demo models were trained at another door. We played the first 60 s of our day 1 with them on the board
(`run_05_demo_models.json`): they got **5 of the 8 actions** and woke the door once for nothing (a wave at 34.4 s that
was not there). Our final models on the same minute got 6 of 8 with no false wake-up (both missed the first knock and
the ring that depended on it), and our models with the kit's settings got 8 of 8. On one minute these differences are
1 to 3 actions, so we read them carefully; the false wake-up is the clearest sign that the demo models were not made for
our door's sound and motion.

### 3.6 Three errors explained (day 1, final system)
1. **"go" heard as "on" (111.75 s): a ring became a message.** The word model's answers around the word were
   *unknown 0.46, unknown 0.58 (go 0.41), unknown 0.99, on 0.95, on 1.00, off 0.97*: the end of "go" looked like "on"
   for two runs in a row. This is worse than a miss, because the owner gets the wrong request. A per-word rule
   ("go" and "on" must not appear within 0.5 s of each other) or a higher word threshold would trade recall for it.
2. **A knock heard as a shake (118.86 s), and the urgent after it lost.** The knock's windows read *knock 0.43,
   idle, circle 0.82, shake 0.99, shake 0.99*: the gesture model took it for a shake, so no visitor was detected (and
   with the door asleep the false shake did nothing). Knock reached only 0.78 later in the window. The real shake at
   122.98 s was then heard correctly (shake 0.999 to 1.000), but the door was asleep, so no `urgent`. One model error cost two actions: the
   brief's "a missed wake-up also loses the command after it".
3. **The first knock of the day (1.79 s): a near-miss.** The gesture window is 2 s long, so the first model run is at
   2.0 s, and the knock read 0.82 and 0.86, just under our 0.90 threshold. With the kit's 0.80 it would have woken the
   door; this is the recall our threshold costs.

Near-miss on day 2 (52.27 s, a knock): its windows read *knock 0.883, idle, shake, wave, knock 0.996*. The first one
just missed 0.90 and the second was 4 runs later, one run outside our window of 4.

## 4. The cost breakdown
From the board's own summary of the final run (`run_05_C_final.json`, 300 s streamed, SRAM + SIMD), built with
`python tools/team5_cost_report.py --run run_05_C_final.json --check board_check.json --hub-run run_05_C_final_hub.json`
(`results/cost_breakdown.md`).

| Stage | Where | Memory (bytes, where) | Time per run | Runs per second | Share of processor |
|---|---|---|---|---|---|
| MFCC features (A2) | board | 54,372 B (tables + frame, heap) | 1,776 µs (max 1,967) | 50 | 8.88 % |
| Word model (A3) | board | 43,416 B weights+biases (SRAM), 120 B scales, 2,548 B window | 694 µs (max 777) | 5 (50 / 10) | 0.35 % |
| Gesture model (A4) | board | 41,048 B weights+biases (SRAM), 64 B scales, 2,400 B window | 642 µs (max 655) | 5 (50 / 10) | 0.32 % |
| Detection + door rules | board | about 100 B | 1.7 µs (max 9) | 10 | 0.002 % |
| Sending results | board | 27 B per detection, 20 B per action | 32 µs | 0.26 | 0.001 % |
| Framing, CRC, buffers | board | 16,384 B serial receive buffer\*, 3,085 B frame buffer + CRC table; 10,240 B activation buffers | 15.9 µs per frame | 100 frames/s | 15.87 % |
| **Total busy** | board | | | | **25.4 %** (76.2 s of 300 s) |
| Link: board to hub | USB | 1,881 B out per day (10,170,013 B in) | | | |
| Battery model (A1) | laptop | | 3.8 ms per decision | per decision | |
| Reply | laptop | | 0.4 ms per decision (template) | per decision | |

\* `Serial.setRxBufferSize(16384)` before `Serial.begin`: the only change to the sketch during the board session, the
same fix as in Assignment 3 (a bigger USB receive buffer so no incoming frame is dropped). The cost script does not see
it, so it is added here by hand. All 9 board runs had 0 bad CRC, 0 bad length and 0 missing frames.

The AI itself (MFCC + both models) is **9.5 %** of the processor; the models alone are 0.7 %. The biggest busy stage is
receiving the stream (framing and CRC, 15.9 %), which exists only because the laptop plays the microphone over USB.

**Bytes.** Into the board: 10,170,013 B for the day (15,000 ticks of sound and motion frames). Out of it: **1,881 B**
(27 B per detection, 20 B per action). Sending the raw sound instead would move 9,600,000 B (+180,000 B of motion) out
of the house: **5,104 times more**, including every passer-by's conversation.

**Energy (an estimate from datasheet values, not a measurement).** ESP32-S3 Series Datasheet v2.2, Table 5-9
(Modem-sleep, 240 MHz, peripheral clocks enabled, 3.3 V, 25 °C): both cores idle 47.6 mA → P_idle = 0.157 W; one core
running 128-bit data access 87.9 mA → P_active = 0.290 W, so each busy second adds 0.133 W on top of idle.
Day (300 s) = 0.157 W × 300 s + 76.2 s busy × 0.133 W = 47.1 J + 10.1 J = **57.3 J**, of which the AI (MFCC + both
models) is **3.8 J** (6.6 %) and receiving the stream 6.3 J. Honest caveat: our sketch never idles the core while
streaming (it polls the USB port), so real power is closer to P_active the whole time; the formula counts what each
stage adds on top of a waiting chip, and we do not claim a sleep mode the board never enters.

**Battery, with our A1 model** (`EDGY-ASSIGNMENT1`, Team 5, val MAE 4.9 days, served at :8001). In the hub runs the
estimate fell from **197.4 days** at the first visitor to **105.4 days** at the end of day 1 (18 visitors), and from
231.7 to 112.3 days on day 2 (a different battery state). Our model reads the visitors of a compressed 5-minute day as
rings per day, so a busy door halves the estimate.

It sees the **number of visitors** (rings_per_day), but **not compute**. Averaged over the day, our AI adds
9.5 % × 0.133 W = 0.013 W, about **8 % on top of the 0.157 W idle power**: a real battery would feel that, and A1 would
not. If the models ran 10 times more often (hop 1 instead of 10), their share would go from 0.7 % to about 7 % and the
battery would drain faster, but A1 would give exactly the same answer. To see it, A1 would need the chip's busy time as
an input, and training data that includes it.

**Latency.** From the true moment to the board's decision (scorer's average): **0.62 s on day 1, 0.70 s on day 2**,
the same as the twin. Almost all of it is waiting: the detector needs 2 agreeing runs 200 ms apart after the word or
gesture has mostly entered its window; the models themselves take 0.6 to 0.7 ms. From the decision to the hub's reply:
**9.4 ms on average on day 1 (3.8 to 14.2 ms) and 12.5 ms on day 2** (one outlier of 67 ms), of which 3.8 ms is the A1
call and 0.4 ms the template reply.

## 5. The hub and the reply
`hub/app.py` keeps the kit's contract with our A1 server (`POST /predict`) and do-not-disturb rules: while DND is on,
rings and messages are logged but **held**, urgent always gets through. We added `GET /summary` (the day's digest).
`hub/reply.py`: templates in plain words (which gesture or word caused it, visitor count, battery), and **guard rails**
on a language model's sentence: at most 25 words, no number we did not give it, no description of a person, no
"unlock/open the door", no claims about recordings, cameras or emergency services, and an urgent reply must say
urgent; anything else falls back to the template with the reason logged. The checks are a short list of blocked words,
kept simple so they can be tested; the templates are our allow-list, since every rejected sentence becomes one.
`tools/hub_selftest.py` checks the guard rails on 15 sentences (8 added after our first version let "unlocked",
"identified", "cameras" and "a tall guy" through) and replays a whole day through the hub: DND held 3 messages and passed the urgent.
Measured on Arya's laptop with our A1 server (EDGY-ASSIGNMENT1, port 8001): each decision took 7 to 12 ms in the hub (A1 call + reply), at most 31 ms, over a replayed day of 36 decisions; do not disturb held 3 messages and let the urgent through.

**With the board** (`run_05_C_final_hub.json`, `run_05_day2_C_final_hub.json`): every one of the 36 and 34 decisions got
a reply, 9.4 ms (day 1) and 12.5 ms (day 2) on average after the board's decision. On day 1, do not disturb held the 3
messages that came while it was on, and the urgent at 227.8 s, also during DND, went through. All replies came from the
templates: no local language model was installed for the run (Ollama's model was not pulled), so the hub fell back to
the template, as designed, and logged why.

## 6. Responsible AI (about our system)
1. **A real visitor ignored, or a stranger triggering "urgent": which is worse?** For the visitor, being ignored is
   worse in the moment; for the owner, a false urgent is worse, because it pulls them to the door in alarm and, if it
   happens often, teaches them to ignore urgent. We protected urgent (threshold 0.90 on gestures; no false urgent on
   days 1 and 2) and recovered missed visitors with the voting rule instead of a lower threshold. Our remaining
   misses are knocks: a soft knocker is the visitor we are most likely to ignore.
2. **Sending detections, not sound.** It protects everyone near the door, including people who never consented to a
   doorbell: passers-by and chatter never leave the board (1,881 B of decisions on day 1 instead of 9.6 MB of sound).
   It costs us debugging and accuracy: we cannot listen to what the board heard, so every error above was explained
   from the twin, which has the sound because our laptop made it. On a real door we would not have it.
3. **What the reply could say that it should not.** A language model could describe the visitor ("a suspicious man"),
   invent facts (a wrong battery figure), give unsafe advice ("unlock the door") or claim it recorded someone. Our guard
   rails reject the examples of all four kinds in the self-test, and DND and held messages are always templates. A word
   list cannot catch every wording (a new description, or a number written as a word), so the safest reply is still
   the template.
4. **Who our doorbell could fail for.** The voices and motions are synthetic: real people with accents or speech
   impairments, children, very soft knockers, people who cannot wave or shake (limited mobility, a cast, carrying
   bags), and wheelchair users at a different height and angle. Our own errors already point at soft knocks.

## 7. LLM log
| Member | What we asked the LLM (Claude) | What it gave us | Where it was wrong or had to be checked |
|---|---|---|---|
| Arya Habbu | Used it to help put our A3/A4 quantiser into the project notebook, compare float/PTQ/QAT, tune detection on the twin, and write the evaluation tools and a report draft | The model comparison, the "2 of the last 4" detector idea and code, the evaluation and cost-table scripts, a first report draft | Its first explanation of the missed knock at 118.9 s used probabilities from windows one sample off the twin's real windows; re-checked at the right times, the cause was "knock heard as shake", not "low knock score". I re-ran every number on my own laptop (same twin table). |
| Kanishk Pundir | Used it to help understand the door logic and the "2 of the last 4" rule, and to explain the scorer's error lists | An explanation of why knocks were missed with "2 in a row", and the probabilities around each error | 
| Anushka Phookan | Used it to help write the hub's reply templates and guard rails, and to draft the responsible-AI answers | Templates, the guard-rail checks, a hub self-test, draft answers to the four questions | The guard rails it wrote looked complete and passed their 7 test sentences. When I tested more sentences, some unsafe replies still got through: "The door is unlocked", "Let the visitor in", "A tall guy is at the door", "Cameras saw a visitor" and "This is not urgent". The reason was that the check only blocked exact words, so "unlock" was caught but "unlocked" was not. Its first check of its own code also missed some of these; a second, careful check found them. I added the missing words, made the "one sentence" rule actually allow only one sentence, and added 8 test sentences (15 in total, all passing). |
| Bhavanish Reddy | Used it to help plan the board runs and read the board's timing summary for the cost table | A runbook with every run in order, a script that builds the cost table from the run files | 
## 8. Who did what
| Member | What they did |
|---|---|
| Arya Habbu | Ears and word model: put our A3/A4 quantiser into the project notebook (with LLM help), chose QAT 8 for both models from the comparison, tuned detection on day 1 and froze it for day 2, reproduced every laptop result on his own machine, tested the hub with our A1 model, owns the repo and the report. |
| Kanishk Pundir | Gestures and the door logic: reviewed the "2 of the last 4" rule in door_logic.h against the twin, explained the three errors and the near-misses (§3.6), and owns our A1 battery server (EDGY-ASSIGNMENT1). |
| Anushka Phookan | Hub, evaluation and responsible AI: reviewed the reply templates and guard rails, checked do not disturb (held messages, urgent always through), wrote the evaluation discussion and the four responsible-AI answers. |
| Kasireddy Venkata Bhavanish Reddy | Placement, kernels and the cost breakdown: all board runs (board_check, baseline/tuned/final on both days, the hub runs), compared the board with the twin, and filled the cost table and energy estimate from the board's own numbers. |

Sources: ESP32-S3 Series Datasheet v2.2 (Espressif), Table 5-9, https://documentation.espressif.com/esp32-s3_datasheet_en.html
