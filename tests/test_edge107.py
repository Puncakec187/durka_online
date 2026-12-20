"""Replay a right-edge component connected to the screen rim, game 107."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_parallel_replay import play
from test_recovery_turns import canvas

import live_turns as turns
import strategy
import table_view as tv

HAND = ["6D", "JD", "TH", "AH"]


def frame(
    *,
    end=486,
    extra=6,
    attack="TD",
    cover="JD",
    dx=3,
    shift=0,
    action="take",
    second_corner=False,
    prior="TS",
    height=157,
    rescan=False,
):
    a = canvas()
    a[304:483, 64:188] = 255
    a[308:480, 209:331] = 255
    a[303 : 303 + height, 353:451] = 255
    # Archive evidence is shape and corner coordinates only. The first
    # component measures 98 x 157 inside the crop, 133 x 163 including rim.
    a[303 : 303 + height + extra, 451:end] = 255
    marks = [
        (73, 314, "6S"),
        (100, 328, prior),
        (218, 318, "6C"),
        (246, 328, "6H"),
        (353 + dx, 317, attack),
    ]
    if second_corner:
        marks.append((388, 330, "KD"))
    fan = [
        (18, 737, "6D"),
        (124 + shift, 721, cover),
        (224, 708, "TH"),
        (343, 700, "AH"),
    ]
    im = Image.fromarray(a).resize((1080, 2220))
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=("H", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(
            tv,
            "_scan",
            side_effect=lambda masks, start, *args, **kw: marks if start else [],
        ),
    ):
        trace = {}
        raw = tv.read_table(im, trace=trace)
        if not rescan:
            return raw
        fixed = tv.recover_frame(
            im, raw, trump="H", expected={m[2] for m in fan}, discarded={"7C", "9C"}
        )
        return raw, fixed, trace


def retry(raw, first, second, **kw):
    options = {"trump": "H", "expected": set(HAND)}
    with patch.object(tv, "read_table", side_effect=[first, second]):
        return tv.recover_frame(object(), raw, **{**options, **kw})


class RimDefence(TestCase):
    def test_game107_requires_two_frames_and_never_uses_trump(self):
        memory = strategy.TableMemory()
        frames = []
        for i in (0, 2):
            raw, fixed, trace = frame(shift=i, rescan=True)
            self.assertEqual(raw["piles"][-1], ["TD", "??"])
            self.assertIsNone(turns.turn(raw))
            self.assertIn([133, 163], [b.get("edge_size") for b in trace["outlines"]])
            memory.observe(fixed)
            self.assertTrue(fixed["uncertain"])
            self.assertTrue(fixed["rescanned"])
            self.assertNotIn("button", fixed)
            self.assertEqual(fixed["cover_cards"], ["JD"])
            self.assertEqual(fixed["piles"][-1], ["TD", None])
            frames.append(fixed)
        fresh = frames[-1]
        play(*frames).assert_called_once_with(
            "new", (*fresh["centers"]["JD"], *fresh["targets"]["TD"]), "farm"
        )
        self.assertFalse(memory.own.board.confirmed)
        play(frames[0], raw).assert_not_called()
        play(frames[0], frame(second_corner=True)).assert_not_called()

    def test_other_ranks_and_suits(self):
        _, fixed, _ = frame(attack="8C", prior="8S", cover="QC", dx=8, rescan=True)
        self.assertEqual(
            turns.turn(fixed), (*fixed["centers"]["QC"], *fixed["targets"]["8C"])
        )

    def test_rim_requires_a_fitting_face_and_consistent_corners(self):
        for kw in (
            {"end": 479},
            {"extra": 0},
            {"height": 179},
            {"dx": 24},
            {"second_corner": True},
            {"action": "pass"},
            {"attack": "?D"},
        ):
            with self.subTest(**kw):
                self.assertNotIn("rim_check", frame(**kw))

    def test_only_a_proven_same_suit_cover(self):
        for kw in ({"attack": "8D"}, {"prior": "KS"}, {"cover": "9D"}, {"prior": "6H"}):
            with self.subTest(**kw):
                raw, g, _ = frame(**kw, rescan=True)
                self.assertIs(g, raw)
                self.assertIsNone(turns.turn(g))

    def test_block_conflicting_reads_and_stale_or_missing_history(self):
        raw = frame()
        for kw in (
            {"expected": None},
            {"expected": {"JD", "TH"}},
            {"discarded": {"TD"}},
            {"discarded": {"JD"}},
            {"trump": None},
            {"trump": "D"},
        ):
            self.assertIs(retry(raw, raw, raw, **kw), raw)
        moved = deepcopy(raw)
        moved["rim_check"]["targets"]["TD"][0] += 20
        for bad in (
            None,
            moved,
            frame(cover="QD"),
            frame(prior="QS"),
            frame(extra=0),
            frame(action="wait"),
            frame(second_corner=True),
        ):
            self.assertIs(retry(raw, raw, bad), raw)
            self.assertIs(retry(raw, bad, raw), raw)
