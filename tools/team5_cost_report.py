"""
tools/team5_cost_report.py -- Team 5: the cost breakdown table from OUR OWN board measurements.

    python tools/team5_cost_report.py --run run_05_final.json [--check board_check.json] [--hub-run run_05_hub.json]

--run       a VALID board run of the final system (play_scene.py): the time in each stage and the bytes
--check     board_check.py's output: model time per placement and kernel (optional, adds the BENCH rows)
--hub-run   a valid run made with --hub: the battery-model and reply times per decision (defaults to --run)
Writes results/cost_breakdown.md and results/cost_breakdown.json. Memory is computed from the sketch's buffers and the
model sizes reported by INFO; time, runs and bytes come from the board's own summary. Energy is an ESTIMATE from
datasheet powers (ESP32-S3 Series Datasheet v2.2, Table 5-9, Modem-sleep, 240 MHz, peripheral clocks enabled):
    P_idle   = 3.3 V x 47.6 mA = 0.157 W   (both cores idle, WAITI)
    P_active = 3.3 V x 87.9 mA = 0.290 W   (one core running 128-bit data access, the other idle)
"""
import argparse, json, os

V, I_IDLE, I_ACTIVE = 3.3, 0.0476, 0.0879
P_IDLE, P_ACTIVE = V * I_IDLE, V * I_ACTIVE


def memory(info):
    """Bytes each stage needs at runtime, from the sketch's sizes (doorbell_system.ino, mlp.h, features.h)."""
    f32 = 4
    feat = f32 * (480 + 512 + 512 + 257 + 40 * 257 + 40 + 256 + 256 + 13 * 40) + f32 * 480   # MFCC tables + 30 ms frame buffer
    def model(name, inputs, channels, layers=3):
        weights = int(info[f'{name}_bytes'])                   # int8 weights + int32 biases (INFO)
        scales = f32 * (2 * channels + (layers - 1) + 2)        # mu, sd per channel, requant per hidden layer, in/out scale
        window = f32 * inputs                                   # the input window the sketch keeps
        return weights, scales, window
    w = model('word', 49 * 13, 13); g = model('gesture', 100 * 6, 6)
    act = 2 * 1024 + 2 * 1024 * f32                             # mlp.h activation buffers (int8 pair + float pair), shared
    framing = (9 + 2048 + 4) + 256 * 4                          # receive buffer + CRC table
    return dict(feat=feat, word=w, gesture=g, activations=act, framing=framing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--check'); ap.add_argument('--hub-run')
    a = ap.parse_args()
    run = json.load(open(a.run))
    if not run.get('valid'): raise SystemExit('this run is INVALID: use a valid run of the final system')
    s, info = run['summary'], run['info']
    T = float(run['seconds'])
    hop = {k.split('=')[0]: k.split('=')[1] for k in run['settings'].split()[1:]}
    mem = memory(info)
    rows = []
    def add(stage, where, mem_txt, total_us, runs, per_s):
        per_run = total_us / runs if runs else 0
        rows.append(dict(stage=stage, where=where, memory=mem_txt, total_ms=round(total_us / 1000, 1), runs=runs,
                         per_run_us=round(per_run, 1), runs_per_s=round(per_s, 2), share_pct=round(100 * total_us / 1e6 / T, 3)))
    add('MFCC features (A2)', 'board', f"{mem['feat']:,} B tables + frame, heap (SRAM)", s['feat_total_us'], s['feat_frames'], 50)
    for key, name, model in (('word', 'Word model (A3)', 'word'), ('gest', 'Gesture model (A4)', 'gesture')):
        wb, sc, win = mem[model]
        add(name, 'board', f"{wb:,} B weights+biases in {info[f'{model}_place']} ({info[f'{model}_kernel']}), {sc} B scales, {win:,} B window",
            s[f'{key}_total_us'], s[f'{key}_runs'], 50 / int(hop[f'{key}_hop']))
    add('Detection + door rules', 'board', '~100 B (two detectors, door state)', s['detect_total_us'], s['word_runs'] + s['gest_runs'],
        (s['word_runs'] + s['gest_runs']) / T)
    add('Sending results', 'board', '27 B per detection, 20 B per action (frames)', s['send_total_us'], s['events'] + s['actions'],
        (s['events'] + s['actions']) / T)
    known = sum(s[k] for k in ('feat_total_us', 'word_total_us', 'gest_total_us', 'detect_total_us', 'send_total_us'))
    add('Framing, CRC, buffers', 'board', f"{mem['framing']:,} B receive buffer + CRC table; {mem['activations']:,} B activation buffers",
        max(s['busy_total_us'] - known, 0), s['frames_ok'], s['frames_ok'] / T)
    busy = s['busy_total_us']
    hub = json.load(open(a.hub_run)) if a.hub_run else run
    reps = [r for r in hub.get('hub_replies', []) if 'error' not in r]
    def mean(k): v = [r['timings_ms'][k] for r in reps if r.get('timings_ms')]; return round(sum(v) / len(v), 2) if v else None
    energy_stages = {r['stage']: round(r['total_ms'] / 1000 * (P_ACTIVE - P_IDLE), 4) for r in rows}
    e_ai = sum(energy_stages[k] for k in ('Word model (A3)', 'Gesture model (A4)', 'MFCC features (A2)'))
    e_day = P_IDLE * T + sum(energy_stages.values())
    raw_audio = int(T * 16000 * 2); raw_imu = int(T * 50 * 12)
    out = dict(run=os.path.basename(a.run), seconds=T, rows=rows, busy_ms=round(busy / 1000, 1), busy_pct=round(100 * busy / 1e6 / T, 3),
               bytes_in=s['bytes_in'], bytes_out=s['bytes_out'], raw_sound_bytes=raw_audio, raw_motion_bytes=raw_imu,
               hub=dict(replies=len(reps), battery_ms_avg=mean('battery'), reply_ms_avg=mean('reply'),
                        decision_to_reply_ms_avg=round(sum(r['from_board_ms'] for r in reps) / len(reps), 1) if reps else None),
               energy=dict(P_idle_W=round(P_IDLE, 4), P_active_W=round(P_ACTIVE, 4), stages_J=energy_stages,
                           ai_J=round(e_ai, 4), day_J=round(e_day, 2), idle_part_J=round(P_IDLE * T, 2)))
    if a.check: out['board_check'] = json.load(open(a.check)).get('bench')
    os.makedirs('results', exist_ok=True)
    json.dump(out, open('results/cost_breakdown.json', 'w'), indent=1)
    md = [f"Cost breakdown, from `{out['run']}` ({T:.0f} s streamed). Time and bytes measured on the board.", '',
          '| Stage | Where | Memory (bytes, where) | Time per run (µs) | Runs per second | Share of processor | Energy over the day (J, estimate) |',
          '|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['stage']} | {r['where']} | {r['memory']} | {r['per_run_us']} | {r['runs_per_s']} | {r['share_pct']} % | {energy_stages[r['stage']]} |")
    md.append(f"| **Total busy** | board | | | | **{out['busy_pct']} %** ({out['busy_ms']} ms of {T:.0f} s) | {round(sum(energy_stages.values()), 4)} |")
    md.append(f"| Link: board to hub | USB | {out['bytes_out']:,} B out per day ({out['bytes_in']:,} B in) | | | | |")
    md.append(f"| Battery model (A1) | laptop | | {out['hub']['battery_ms_avg']} ms per decision | per decision | | |")
    md.append(f"| Reply | laptop | | {out['hub']['reply_ms_avg']} ms per decision | per decision | | |")
    md += ['', f"Bytes: {out['bytes_in']:,} into the board, {out['bytes_out']:,} out. Sending the raw sound instead would move "
           f"{raw_audio:,} B (+{raw_imu:,} B motion): {raw_audio / max(out['bytes_out'], 1):,.0f} times more.",
           f"Energy (estimate, datasheet powers, not measured): P_idle {P_IDLE:.3f} W x {T:.0f} s = {P_IDLE * T:.1f} J, plus "
           f"{sum(energy_stages.values()):.3f} J for the busy stages = {e_day:.2f} J for the day; the AI (MFCC + both models) is {e_ai:.3f} J."]
    open('results/cost_breakdown.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
