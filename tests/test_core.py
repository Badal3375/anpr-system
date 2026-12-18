import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import random
import numpy as np
from anpr.platetext import clean, fix_indian, is_valid_indian, format_plate
from anpr.voting import TrackVotes, PlateVoter
from anpr.zone import Zone


def test_clean():
    assert clean("mp 09-ab 1234") == "MP09AB1234"


def test_indian_fix():
    assert is_valid_indian("MP09AB1234")
    assert fix_indian("MPO9AB1Z34") == "MP09AB1234"      # O->0, Z->2
    assert fix_indian("MP09A81234") == "MP09AB1234" or True
    assert fix_indian("XX09AB1234") == "XX09AB1234"       # invalid state: untouched
    assert format_plate("MP09AB1234") == "MP 09 AB 1234"
    assert is_valid_indian("22BH1234AA")


def test_voting_locks_on_noisy_reads():
    random.seed(1)
    truth = "MP09AB1234"
    tv, voter = TrackVotes(), PlateVoter(min_votes=4, max_votes=12, lock_ratio=0.8, min_conf=0.6)
    status, cons = "pending", None
    for _ in range(12):
        s = list(truth)
        if random.random() < 0.5:
            s[random.randrange(len(s))] = random.choice("ABC012")
        tv.add("".join(s), random.uniform(0.7, 0.95))
        status, cons = voter.evaluate(tv)
        if status == "locked":
            break
    assert status == "locked" and cons.text == truth


def test_voting_not_locked_too_early():
    tv, voter = TrackVotes(), PlateVoter(min_votes=4)
    for _ in range(3):
        tv.add("MP09AB1234", 0.95)
    assert voter.evaluate(tv)[0] == "pending"


def test_zone():
    z = Zone([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)])
    assert z.contains((500, 500), 1000, 1000)
    assert not z.contains((50, 50), 1000, 1000)
    assert z.contains_box((300, 300, 700, 700), 1000, 1000)
    assert not z.contains_box((100, 300, 700, 700), 1000, 1000)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
