"""Offline tests for f1sim.history, on synthetic race control messages with
known answers. No network: the client is a fake that serves fixed rows."""

import ast
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from f1sim import history
from f1sim.history import (START_BINS, Seen, by_circuit, code_block, collect, default_years,
                           fit_prior, main, measure, race_length, race_periods, report,
                           start_bin)


def msg(lap, text, category="SafetyCar", flag=None, minute=0):
    return {"lap_number": lap, "category": category, "flag": flag, "message": text,
            "scope": "Track" if category == "Flag" else None,
            "date": f"2024-05-01T14:{minute:02d}:00+00:00"}


def chequered(lap):
    return msg(lap, "CHEQUERED FLAG", "Flag", "CHEQUERED", minute=59)


def session(key, circuit="Testring", year=2024, **extra):
    s = {"session_key": key, "session_name": "Race", "location": circuit, "year": year,
         "circuit_short_name": circuit, "date_start": f"{year}-05-01T13:00:00+00:00",
         "is_cancelled": False}
    s.update(extra)
    return s


# Race A, 50 laps: a lap-1 safety car (1-3), a one-lap VSC (20), a safety car
# 30-33 and a VSC that turns into a safety car (40 -> SC 40-42).
RACE_A = [
    msg(1, "SAFETY CAR DEPLOYED", minute=1), msg(3, "SAFETY CAR IN THIS LAP", minute=5),
    msg(20, "VIRTUAL SAFETY CAR DEPLOYED", minute=20),
    msg(20, "VIRTUAL SAFETY CAR ENDING", minute=21),
    msg(30, "SAFETY CAR DEPLOYED", minute=30), msg(33, "SAFETY CAR IN THIS LAP", minute=34),
    msg(40, "VIRTUAL SAFETY CAR DEPLOYED", minute=40),
    msg(40, "SAFETY CAR DEPLOYED", minute=41), msg(42, "SAFETY CAR IN THIS LAP", minute=44),
    chequered(50),
]
# Race B, 60 laps: one VSC on laps 59-60 that is still out at the flag.
RACE_B = [msg(59, "VIRTUAL SAFETY CAR DEPLOYED", minute=50), chequered(60)]
# Race C, 40 laps: green, but a red flag on lap 10.
RACE_C = [msg(10, "RED FLAG", "Flag", "RED", minute=10),
          msg(10, "GREEN LIGHT - PIT EXIT OPEN", "Flag", "GREEN", minute=30), chequered(40)]


def parsed():
    return [race_periods(session(1, "Alpha"), RACE_A)[0],
            race_periods(session(2, "Beta"), RACE_B)[0],
            race_periods(session(3, "Alpha", 2023), RACE_C)[0]]


class FakeClient:
    """Serves sessions and race_control from dicts; counts what is asked."""

    def __init__(self, sessions, race_control):
        self.sessions, self.race_control = sessions, race_control
        self.calls = []
        self.network_calls = 0
        self.cache_dir = mock.Mock()

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        if endpoint == "sessions":
            return self.sessions.get(params["year"], [])
        if endpoint == "race_control":
            return self.race_control.get(params["session_key"], [])
        raise AssertionError(f"unexpected download: {endpoint}")


class OneRace(unittest.TestCase):
    def test_periods_and_length(self):
        a, b, c = parsed()
        self.assertEqual(a.laps, 50)
        self.assertEqual(a.periods, (Seen("SC", 1, 3), Seen("VSC", 20, 20), Seen("SC", 30, 33),
                                     Seen("SC", 40, 42), Seen("VSC", 40, 40)))
        self.assertEqual(a.circuit, "Alpha")
        self.assertEqual(b.periods, (Seen("VSC", 59, 60, ended=False),))   # out at the flag
        self.assertEqual(c.periods, (Seen("RED", 10, 10),))
        self.assertEqual(a.of("SC")[1].laps, 4)

    def test_red_flag_inside_a_period(self):
        rows = [msg(5, "SAFETY CAR DEPLOYED", minute=5),
                msg(6, "RED FLAG", "Flag", "RED", minute=7),
                msg(6, "GREEN LIGHT - PIT EXIT OPEN", "Flag", "GREEN", minute=30),
                msg(9, "SAFETY CAR IN THIS LAP", minute=40),
                msg(20, "SAFETY CAR DEPLOYED", minute=45),
                msg(22, "SAFETY CAR IN THIS LAP", minute=48), chequered(30)]
        r, _ = race_periods(session(9, "Gamma"), rows)
        self.assertEqual(r.of("SC"), [Seen("SC", 5, 9, ended=False), Seen("SC", 20, 22)])
        o = measure([r])
        self.assertEqual(o.sc.lengths, {3: 1})
        self.assertEqual(o.sc.unsure, 1)
        self.assertEqual(o.sc.periods, 2)
        self.assertEqual(o.sc.per_race, {2: 1})

    def test_length_without_a_chequered_flag(self):
        laps, note = race_length([msg(12, "SAFETY CAR DEPLOYED"), msg(31, "X", "Other")])
        self.assertEqual(laps, 31)
        self.assertIn("no chequered flag", note)
        self.assertEqual(race_length([chequered(57)]), (57, None))

    def test_start_bin(self):
        self.assertIsNone(start_bin(1, 50))
        self.assertEqual(start_bin(2, 50), 0)        # 1/50 of the race done
        self.assertEqual(start_bin(6, 50), 1)        # 5/50 = 10%
        self.assertEqual(start_bin(26, 50), 5)
        self.assertEqual(start_bin(50, 50), 9)
        self.assertEqual(start_bin(51, 50), 9)


    def test_deployed_again_before_the_end(self):
        # deployed on lap 44 and again on 59 with one end message: a message is missing
        rows = [msg(44, "SAFETY CAR DEPLOYED", minute=4), msg(59, "SAFETY CAR DEPLOYED", minute=40),
                msg(62, "SAFETY CAR IN THIS LAP", minute=46), chequered(71)]
        r, _ = race_periods(session(8, "Delta"), rows)
        self.assertEqual(r.periods, (Seen("SC", 44, 62, ended=False),))


class Blending(unittest.TestCase):
    def test_spread_gives_a_finite_prior(self):
        # shares 0, 1/4 ... 4/4 twice: mean 0.5, observed variance 0.125, binomial
        # noise 0.25/4 = 0.0625, between 0.0625, so a + b = 0.25/0.0625 - 1 = 3
        p = fit_prior([(k, 4) for k in range(5)] * 2)
        self.assertAlmostEqual(p.mean, 0.5)
        self.assertAlmostEqual(p.observed, 0.125)
        self.assertAlmostEqual(p.noise, 0.0625)
        self.assertAlmostEqual(p.weight, 3.0)
        self.assertAlmostEqual(p.a, 1.5)
        self.assertGreater(p.blend(0, 3), 0)               # 0 of 3 is not 0%
        self.assertAlmostEqual(p.blend(0, 3), 1.5 / 6)
        self.assertLess(p.blend(3, 3), 1)                  # 3 of 3 is not 100%
        self.assertAlmostEqual(p.blend(3, 3), 4.5 / 6)

    def test_no_spread_gives_the_overall_rate(self):
        p = fit_prior([(2, 4)] * 6 + [(1, 2)] * 3)
        self.assertIsNone(p.weight)
        self.assertLessEqual(p.between, 0)
        for k, n in ((0, 3), (3, 3), (1, 4)):
            self.assertEqual(p.blend(k, n), 0.5)
        # spread smaller than binomial noise: still the overall rate
        self.assertIsNone(fit_prior([(1, 4), (2, 4), (3, 4), (2, 4)]).weight)

    def test_wild_spread_is_floored(self):
        p = fit_prior([(0, 4)] * 5 + [(4, 4)] * 5)        # a + b would be 1/3
        self.assertAlmostEqual(p.weight, history.MIN_PRIOR_WEIGHT)
        self.assertTrue(0 < p.blend(0, 4) < p.blend(4, 4) < 1)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            fit_prior([])

    def test_default_years(self):
        dec_2026 = 1797206400.0                            # 2026-12-14 UTC
        self.assertEqual(default_years(dec_2026), (2023, 2024, 2025, 2026))
        self.assertEqual(default_years(0.0), (2023,))


class ManyRaces(unittest.TestCase):
    def test_measure(self):
        o = measure(parsed())
        self.assertEqual((o.races, o.years, o.red_races), (3, (2023, 2024), 1))
        self.assertEqual(o.sc.races_with, 1)
        self.assertEqual(o.vsc.races_with, 2)
        self.assertAlmostEqual(o.chance("SC"), 1 / 3)
        self.assertAlmostEqual(o.chance("VSC"), 2 / 3)
        self.assertEqual(o.sc.per_race, {3: 1, 0: 2})
        self.assertEqual(o.vsc.per_race, {2: 1, 1: 1, 0: 1})
        self.assertEqual(o.sc.lengths, {3: 2, 4: 1})
        self.assertEqual(o.vsc.lengths, {1: 2})         # the VSC out at the flag has none
        self.assertEqual((o.sc.unsure, o.vsc.unsure), (0, 1))
        self.assertEqual(o.both_races, 1)
        self.assertEqual(o.sc.lap1, 1)
        # SC 30 of 50: 29/50 = 58% -> tenth 5; SC 40: 39/50 -> tenth 7
        self.assertEqual(o.sc.starts, [0, 0, 0, 0, 0, 1, 0, 1, 0, 0])
        # VSC 20 of 50 -> 38% -> 3; VSC 40 of 50 -> 7; VSC 59 of 60 -> 96% -> 9
        self.assertEqual(o.vsc.starts, [0, 0, 0, 1, 0, 0, 0, 1, 0, 1])
        self.assertEqual(o.sc.periods, 3)
        self.assertEqual(len(o.sc.starts), START_BINS)

    def test_by_circuit(self):
        tracks = by_circuit(parsed())
        self.assertEqual(sorted(tracks), ["Alpha", "Beta"])
        self.assertEqual(tracks["Alpha"].races, 2)
        self.assertEqual(tracks["Alpha"].sc.races_with, 1)
        self.assertEqual(tracks["Beta"].vsc.races_with, 1)

    def test_report_and_code(self):
        races = parsed()
        text = report(races, ["a note"], min_track=2)
        for part in ("prior weight infinite", "SC k/n", "1/2", "3 races, 2023-2024", "Safety car: in 1 of 3 races (33%)",
                     "VSC: in 2 of 3 races (67%)", "Red flag: 1 races", "Start on lap 1: 1 of 3 (33%)", "VSC 59-60*",
                     "Alpha", "(too few)", "a note"):
            self.assertIn(part, text)
        text.encode("ascii")
        block = code_block(races, min_track=2)
        self.assertTrue(block.startswith("MEASURED = {"))
        value = ast.literal_eval(block.split("=", 1)[1].strip())
        self.assertEqual(value["races"], 3)
        self.assertEqual(value["sc"]["lengths"], {3: 2, 4: 1})
        self.assertEqual(value["vsc"]["starts"], (0, 0, 0, 1, 0, 0, 0, 1, 0, 1))
        self.assertEqual(value["vsc"]["unsure"], 1)
        self.assertEqual(value["tracks"], {"Alpha": (2, 1, 1, (2023, 2024))})
        self.assertEqual(value["prior"]["circuits"], 2)
        self.assertIsNone(value["prior"]["sc"]["ab"])


class Collect(unittest.TestCase):
    def client(self):
        sessions = {2024: [session(1, "Alpha"), session(2, "Beta"),
                           session(3, "Gone", is_cancelled=True),
                           session(4, "Later", date_start="2099-01-01T13:00:00+00:00"),
                           session(5, "Empty")]}
        return FakeClient(sessions, {1: RACE_A, 2: RACE_B})

    def test_one_race_control_download_per_race_run(self):
        client = self.client()
        races, notes = collect([2024, 2031], client)
        self.assertEqual([r.location for r in races], ["Alpha", "Beta"])
        asked = [p["session_key"] for e, p in client.calls if e == "race_control"]
        self.assertEqual(asked, [1, 2, 5])              # not the cancelled or future race
        self.assertEqual({e for e, _ in client.calls}, {"sessions", "race_control"})
        joined = " | ".join(notes)
        for part in ("Gone 2024: cancelled", "Later 2024: not run yet",
                     "Empty 2024: no race control data", "2031: OpenF1 lists no races"):
            self.assertIn(part, joined)

    def test_main(self):
        client = self.client()
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("f1sim.history.OpenF1Client", return_value=client), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(["2024", "--code"])
        self.assertEqual(code, 0)
        self.assertIn("2 races, 2024", out.getvalue())
        self.assertIn("MEASURED = {", out.getvalue())
        self.assertIn("Alpha 2024", err.getvalue())     # progress goes to stderr


class StoredNumbers(unittest.TestCase):
    """The MEASURED block risk uses must add up."""

    def test_consistent(self):
        m = history.MEASURED
        self.assertGreater(m["races"], 0)
        for kind in ("sc", "vsc"):
            k = m[kind]
            self.assertEqual(sum(k["per_race"].values()), m["races"])
            self.assertEqual(m["races"] - k["per_race"].get(0, 0), k["races_with"])
            periods = sum(n * r for n, r in k["per_race"].items())
            self.assertEqual(sum(k["lengths"].values()) + k["unsure"], periods)
            self.assertEqual(k["lap1"] + sum(k["starts"]), periods)
            self.assertEqual(len(k["starts"]), START_BINS)
        self.assertLessEqual(m["both"], min(m["sc"]["races_with"], m["vsc"]["races_with"]))
        self.assertLessEqual(m["red"], m["races"])
        for kind in ("sc", "vsc"):
            stored = m["prior"][kind]
            self.assertTrue(stored["ab"] is None or min(stored["ab"]) > 0)
            p = history.measured_prior(kind.upper())
            self.assertEqual(p.weight is None, stored["observed"] <= stored["noise"])
        for circuit, (races, sc, vsc, years) in m["tracks"].items():
            for kind in ("SC", "VSC"):
                self.assertTrue(0 < history.measured_chance(kind, circuit) < 1, circuit)
            self.assertGreaterEqual(races, history.MIN_TRACK_RACES)
            self.assertTrue(0 <= sc <= races and 0 <= vsc <= races, circuit)
            self.assertTrue(set(years) <= set(m["years"]))


if __name__ == "__main__":
    unittest.main()
