"""
tools/team5_evaluate.py -- Team 5: the laptop-side evaluation, reproducible in one command (no board).

    python tools/team5_evaluate.py            # needs model_word.npz, model_gesture.npz and the day 1 / day 2 scenes

For day 1 (tuned on) and day 2 (frozen, never tuned on) it runs the twin with three configurations:
    A  kit settings and the kit's "need in a row" rule        (the baseline)
    B  our tuned settings, kit rule                          (gest_thr 0.90, gest_cool 2.5)
    C  B + our detector change: 2 of the last 4 runs          (the deliberate improvement; our final system)
and writes results/twin_eval.json, results/twin_eval.md and one twin run file per configuration.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import doorbell_twin as DT
from door_scene import scene_name
from score_scene import score

CONFIGS = {'A_baseline': DT.KIT_DEFAULTS,
           'B_tuned': dict(DT.KIT_DEFAULTS, gest_thr=0.90, gest_cool=2.5),
           'C_final': DT.DEFAULTS}


def f1(a): return round(2 * a['recall'] * a['precision'] / max(a['recall'] + a['precision'], 1e-9), 3)


def main():
    os.makedirs('results', exist_ok=True)
    out, md = {}, ['| day | config | action recall | action precision | F1 | word R/P | gesture R/P | false wake-ups / h | avg delay (s) |',
                   '|---|---|---|---|---|---|---|---|---|']
    for day in (1, 2):
        name = scene_name(5, day)
        sc = np.load(f'{name}.npz'); truth = json.load(open(f'{name}_truth.json'))
        for cfg, S in CONFIGS.items():
            run = DT.run_twin(5, 'model_word.npz', 'model_gesture.npz', S, sc['audio'], sc['imu']); run['day'] = day
            json.dump(run, open(f'results/twin_{name[6:]}_{cfg}.json', 'w'), indent=1)
            s = score(run, truth); a = s['actions']
            out[f'day{day}_{cfg}'] = dict(settings=run['settings'], score=s)
            md.append(f"| {day} | {cfg} | {a['recall']:.3f} ({a['correct']}/{a['true']}) | {a['precision']:.3f} | {f1(a)} | "
                      f"{s['word']['recall']:.2f}/{s['word']['precision']:.2f} | {s['gesture']['recall']:.2f}/{s['gesture']['precision']:.2f} | "
                      f"{s['false_wakes_per_hour']} | {a['latency_avg_s']} |")
    json.dump(out, open('results/twin_eval.json', 'w'), indent=1)
    open('results/twin_eval.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    for k in ('day1_C_final', 'day2_C_final'):
        s = out[k]['score']
        print(f'\n{k} errors\n  actions missed: {s["actions"]["missed_list"]}\n  actions wrong/extra: {s["actions"]["false_list"]}')
        for kind in ('word', 'gesture'):
            print(f'  {kind} missed: {s[kind]["missed_list"]}\n  {kind} false: {s[kind]["false_list"]}')


if __name__ == '__main__':
    main()
