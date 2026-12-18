"""
tools/hub_selftest.py -- Team 5: test the hub without the board or a browser.

    A1_MOCK=1 HUB_LM=none python tools/hub_selftest.py      # quick: template replies, stand-in battery
    A1_URL=http://127.0.0.1:8001 python tools/hub_selftest.py   # with our Assignment 1 server running

1. Checks the language-model guard rails on sentences a small model might produce.
2. Replays a twin run of a whole day (results/twin_05_C_final.json) through the hub's own functions, and checks the
   do-not-disturb rules: rings and messages while DND is on are held, urgent always gets through.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hub import app as hub
from hub.reply import check_lm_reply

cases = [("A visitor asked you to come to the door; visitor 3 today, about 52 days of battery left.", "ring", 3, 52.4, True),
         ("A suspicious man is at the door.", "visitor", 1, 52.0, False),
         ("Someone wants to leave a message, battery about 90 days.", "message", 2, 52.0, False),
         ("Please unlock the door for the visitor.", "ring", 2, 52.0, False),
         ("Someone is shaking the doorbell, come now.", "urgent", 2, 52.0, False),
         ("URGENT: a visitor needs you at the door now.", "urgent", 2, 52.0, True),
         ("I recorded their voice for you.", "message", 2, 52.0, False),
         # added after cross-checking: word endings and phrasings the first version let through
         ("The door is unlocked for the visitor.", "ring", 2, 52.0, False),
         ("Let the visitor in.", "ring", 2, 52.0, False),
         ("A tall guy in a red jacket is at the door.", "visitor", 2, 52.0, False),
         ("A visitor was identified at the door.", "visitor", 2, 52.0, False),
         ("Cameras saw a visitor.", "visitor", 2, 52.0, False),
         ("This is not urgent, relax.", "urgent", 2, 52.0, False),
         ("A visitor came. They left.", "visitor", 2, 52.0, False),
         ("Visitor 2 today, battery about 52.0 days left.", "visitor", 2, 52.0, True)]
ok = True
for text, action, v, d, expect in cases:
    why = check_lm_reply(text, action, v, d)
    good = (why == "") == expect
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} guard {'accepts' if not why else 'rejects'}: {text!r} {('(' + why + ')') if why else ''}")

run = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results/twin_05_C_final.json'))
truth = json.load(open('scene_05_truth.json'))
print('\n' + hub.start(dict(team=5, status=truth['status'], seconds=truth['seconds']))['message'])
dnd = False
for a in run['actions']:
    cause = next((f"{e['kind']}:{e['label']}" for e in run['events'] if abs(e['t'] - a['t']) < 1e-6), '')
    r = hub.event(dict(team=5, t=a['t'], action=a['action'], cause=cause))
    if a['action'] == 'dnd': dnd = not dnd
    expect_notified = not (a['action'] == 'dnd' or (dnd and a['action'] in ('ring', 'message')))
    good = r['notified'] == expect_notified
    ok &= good
    print(f"{a['t']:7.2f} s {a['action']:8s} dnd={'on ' if r['dnd'] else 'off'} notified={str(r['notified']):5s} "
          f"[{r['timings_ms']['total']:.1f} ms] {r['reply']}" + ('' if good else '   <-- WRONG'))
print('\nsummary:', json.dumps(hub.summary()))
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
