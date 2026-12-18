Cost breakdown, from `run_05_C_final.json` (300 s streamed). Time and bytes measured on the board.

| Stage | Where | Memory (bytes, where) | Time per run (µs) | Runs per second | Share of processor | Energy over the day (J, estimate) |
|---|---|---|---|---|---|---|
| MFCC features (A2) | board | 54,372 B tables + frame, heap (SRAM) | 1775.7 | 50 | 8.878 % | 3.542 |
| Word model (A3) | board | 43,416 B weights+biases in sram (simd), 120 B scales, 2,548 B window | 693.5 | 5.0 | 0.346 % | 0.138 |
| Gesture model (A4) | board | 41,048 B weights+biases in sram (simd), 64 B scales, 2,400 B window | 641.5 | 5.0 | 0.319 % | 0.1272 |
| Detection + door rules | board | ~100 B (two detectors, door state) | 1.7 | 9.96 | 0.002 % | 0.0007 |
| Sending results | board | 27 B per detection, 20 B per action (frames) | 31.7 | 0.26 | 0.001 % | 0.0003 |
| Framing, CRC, buffers | board | 3,085 B receive buffer + CRC table; 10,240 B activation buffers | 1586.6 | 100.0 | 15.867 % | 6.3304 |
| **Total busy** | board | | | | **25.412 %** (76236.1 ms of 300 s) | 10.1386 |
| Link: board to hub | USB | 1,881 B out per day (10,170,013 B in) | | | | |
| Battery model (A1) | laptop | | 3.77 ms per decision | per decision | | |
| Reply | laptop | | 0.43 ms per decision | per decision | | |

Bytes: 10,170,013 into the board, 1,881 out. Sending the raw sound instead would move 9,600,000 B (+180,000 B motion): 5,104 times more.
Energy (estimate, datasheet powers, not measured): P_idle 0.157 W x 300 s = 47.1 J, plus 10.139 J for the busy stages = 57.26 J for the day; the AI (MFCC + both models) is 3.807 J.
