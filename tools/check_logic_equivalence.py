"""
tools/check_logic_equivalence.py -- Team 5: is the board's door_logic.h the same logic as doorbell_twin.py?

Compiles doorbell_system/door_logic.h on the laptop (g++), feeds it the SAME model probabilities the twin
computes for a day at the door, and compares every detection and action with doorbell_twin.run_twin.
No board needed. Run it after every change to door_logic.h or doorbell_twin.py:

    python tools/check_logic_equivalence.py --day 1 --day 2
"""
import argparse, json, os, struct, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import doorbell_twin as DT
from features import features
from door_scene import scene_name

HARNESS = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "door_logic.h"
int main(int argc, char **argv) {
  for (int i = 2; i < argc; i++) { char *eq = strchr(argv[i], '='); *eq = 0; if (!settingsSet(argv[i], eq + 1)) return 3; }
  FILE *f = fopen(argv[1], "rb"); if (!f) return 2;
  Detector wd, gd; wd.ignoreA = 4; wd.ignoreB = 5; gd.ignoreA = 0; Door door;
  float t, p[6]; unsigned char kind;
  while (fread(&t, 4, 1, f) == 1 && fread(&kind, 1, 1, f) == 1 && fread(p, 4, 6, f) == 6) {
    int cls = kind == 0 ? wd.step(t, p, 6, S.word_thr, S.word_need, S.word_span, S.word_cool)
                        : gd.step(t, p, 6, S.gest_thr, S.gest_need, S.gest_span, S.gest_cool);
    if (cls < 0) continue;
    int a = kind == 0 ? door.onWord(t, cls) : door.onGesture(t, cls);
    printf("E %.3f %d %d\n", t, kind, cls);
    if (a >= 0) printf("A %.3f %d\n", t, a);
  }
  return 0;
}
'''


def board_logic(probs_file, settings, exe):
    out = subprocess.run([exe, probs_file] + [f'{k}={v}' for k, v in settings.items()], capture_output=True, text=True, check=True).stdout
    ev, ac = [], []
    for line in out.split('\n'):
        if line.startswith('E'):
            _, t, k, c = line.split(); ev.append((round(float(t), 3), ('word', 'gesture')[int(k)], (DT.WORDS, DT.GESTURES)[int(k)][int(c)]))
        elif line.startswith('A'):
            _, t, a = line.split(); ac.append((round(float(t), 3), ['visitor', 'ring', 'message', 'cancel', 'urgent', 'dnd'][int(a)]))
    return ev, ac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--team', type=int, default=5)
    ap.add_argument('--day', type=int, action='append')
    ap.add_argument('--word', default='model_word.npz')
    ap.add_argument('--gesture', default='model_gesture.npz')
    a = ap.parse_args()
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    tmp = tempfile.mkdtemp()
    src, exe = os.path.join(tmp, 'h.cpp'), os.path.join(tmp, 'h')
    open(src, 'w').write(HARNESS)
    # copy door_logic.h alone: the sketch folder also has a features.h, which would hide the system's <features.h>
    open(os.path.join(tmp, 'door_logic.h'), 'w').write(open(os.path.join(here, 'doorbell_system', 'door_logic.h')).read())
    subprocess.run(['g++', '-O2', '-std=c++17', '-Wall', '-Wno-unused-variable', '-I', tmp, src, '-o', exe], check=True)
    wm, gm = DT.Model(a.word), DT.Model(a.gesture)
    configs = {'kit rule (span 0)': DT.KIT_DEFAULTS, 'Team 5 final': DT.DEFAULTS,
               'stress: need 3 of 5': dict(DT.DEFAULTS, gest_need=3, gest_span=5, word_need=2, word_span=4)}
    all_ok = True
    for day in a.day or [1]:
        sc = np.load(f'{scene_name(a.team, day)}.npz')
        mf = features(sc['audio'].astype(np.float32) / 32767, DT.FS, DT.WIN, DT.HOP, DT.NFFT, DT.MELS, DT.MFCC).astype(np.float32)
        for name, S in configs.items():
            tl = [((j * DT.HOP + DT.WIN) / DT.FS, 0, j) for j in range(DT.FRAMES - 1, len(mf), int(S['word_hop']))]
            tl += [((j + 1) / 50.0, 1, j) for j in range(99, len(sc['imu']), int(S['gest_hop']))]
            tl.sort(key=lambda x: x[0])
            pf = os.path.join(tmp, 'p.bin')
            with open(pf, 'wb') as f:
                for t, k, j in tl:
                    p = wm(mf[j - DT.FRAMES + 1:j + 1]) if k == 0 else gm(sc['imu'][j - 99:j + 1])
                    f.write(struct.pack('<fB6f', t, k, *np.asarray(p, np.float32)))
            bev, bac = board_logic(pf, {k: v for k, v in S.items()}, exe)
            tw = DT.run_twin(a.team, a.word, a.gesture, S, sc['audio'], sc['imu'])
            tev = [(e['t'], e['kind'], e['label']) for e in tw['events']]
            tac = [(x['t'], x['action']) for x in tw['actions']]
            ok = bev == tev and bac == tac
            all_ok &= ok
            print(f'day {day}  {name:22s} board logic: {len(bev):3d} detections {len(bac):3d} actions | twin: {len(tev):3d} / {len(tac):3d}  '
                  + ('IDENTICAL' if ok else 'DIFFERENT'))
            if not ok:
                print('   only board:', sorted(set(bev) - set(tev))[:5], sorted(set(bac) - set(tac))[:5])
                print('   only twin: ', sorted(set(tev) - set(bev))[:5], sorted(set(tac) - set(bac))[:5])
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
