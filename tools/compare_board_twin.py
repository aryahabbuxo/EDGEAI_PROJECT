"""
tools/compare_board_twin.py -- Team 5: does the board decide what the twin decides?

    python tools/compare_board_twin.py run_05_final.json [more run files ...]

For each VALID board run it runs doorbell_twin with the SAME settings (read from the run file) on the same day and
lists every detection and action that only one of them made (times within 0.05 s count as the same).
With kernel c they should be identical; with ESP-NN (ansi, simd) a few can differ (Assignment 4, Q10).
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import doorbell_twin as DT
from door_scene import scene_name


def diff(a, b, key):
    only_a = [x for x in a if not any(abs(x['t'] - y['t']) < 0.05 and x[key] == y[key] for y in b)]
    only_b = [y for y in b if not any(abs(x['t'] - y['t']) < 0.05 and x[key] == y[key] for x in a)]
    return only_a, only_b


for path in sys.argv[1:]:
    run = json.load(open(path))
    if not run.get('valid'):
        print(f'{path}: INVALID run, skipped'); continue
    st = {k: float(v) for k, v in (kv.split('=') for kv in run['settings'].split()[1:]) if k in DT.DEFAULTS}
    name = scene_name(run['team'], run.get('day', 1))
    sc = np.load(f'{name}.npz')
    n = int(run['seconds'] * 50)
    tw = DT.run_twin(run['team'], 'model_word.npz', 'model_gesture.npz', st, sc['audio'][:n * 320], sc['imu'][:n])
    ev_b = [dict(t=e['t'], k=f"{e['kind']}:{e['label']}") for e in run['events']]
    ev_t = [dict(t=e['t'], k=f"{e['kind']}:{e['label']}") for e in tw['events']]
    ac_b = [dict(t=x['t'], k=x['action']) for x in run['actions']]
    ac_t = [dict(t=x['t'], k=x['action']) for x in tw['actions']]
    eb, et = diff(ev_b, ev_t, 'k'); ab, at = diff(ac_b, ac_t, 'k')
    kern = f"word {run['info']['word_kernel']}, gesture {run['info']['gesture_kernel']}"
    print(f"{path} ({kern}): detections board {len(ev_b)} twin {len(ev_t)}, same {len(ev_b) - len(eb)}; "
          f"actions board {len(ac_b)} twin {len(ac_t)}, same {len(ac_b) - len(ab)}")
    for lab, xs in (('only on the board', eb + ab), ('only in the twin', et + at)):
        if xs: print(f'   {lab}: ' + ', '.join(f"{x['t']:.2f}s {x['k']}" for x in xs))
    # check the models on the board are ours
    print(f"   models on the board: word {run['info']['word_model']} ({run['info']['word_bytes']} B), "
          f"gesture {run['info']['gesture_model']} ({run['info']['gesture_bytes']} B)")
