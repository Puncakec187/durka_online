"""Replay only temporary, local archives. Never touch the live database."""

import io
import json
import tempfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_frame_recovery import photo
from test_own_turns import queen

import recognition_replay as rr


class Replay(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "trefa-p4-01.zip"
        self.clean = queen()

    def write(self, frames, *, success=False, version=2):
        path = self.archive
        if success:
            path = self.root / "success" / "trefa-p4-02.zip"
            path.parent.mkdir(exist_ok=True)
        body = {
            "version": version,
            "kind": "success" if success else "stall",
            "frames": frames,
        }
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("report.json", json.dumps(body))
            for i in range(len(frames)):
                archive.writestr(f"frame-{i + 1:02d}.png", b"MASK")

    def test_empty_root_and_legacy_reports(self):
        self.assertEqual(rr.replay(self.root / "absent").frames, 0)
        self.write([], version=1)
        self.write([{"state": self.clean}], success=True)
        result = rr.replay(self.root)
        self.assertEqual((result.legacy, result.skipped, result.frames), (1, 1, 0))
        self.assertFalse(result.errors)

    def test_jpeg_and_faint_hand_replay_from_actual_masks(self):
        frames = []
        with zipfile.ZipFile(self.archive, "w", zipfile.ZIP_DEFLATED) as archive:
            for i, tone in enumerate((240, 168), 1):
                image = photo(tone=tone)
                state = rr.table_view.read_table(image)
                snapshot = rr.table_snapshot.encode(image, state)
                name = f"frame-{i:02d}.png"
                archive.writestr(name, snapshot)
                frames.append(
                    {
                        "state": state,
                        "image": name,
                        "stage": "before" if tone == 240 else "blocked",
                    }
                )
            archive.writestr(
                "report.json",
                json.dumps(
                    {
                        "version": 2,
                        "kind": "stall",
                        "frames": frames,
                    }
                ),
            )
        result = rr.replay(self.root)
        self.assertFalse(result.errors or result.changed)
        self.assertEqual((result.frames, result.matched, result.resolved), (2, 1, 1))

    def test_clean_and_blocked_counts_use_real_decision_without_input(self):
        prior = dict(self.clean, uncertain=True)
        self.write(
            [
                {"image": "frame-01.png", "stage": "blocked", "state": prior},
                {"image": "frame-02.png", "stage": "blocked", "state": prior},
            ]
        )
        self.write(
            [
                {"image": "frame-01.png", "stage": "confirmed", "state": self.clean},
                {"image": "frame-02.png", "stage": "confirmed", "state": self.clean},
            ],
            success=True,
        )
        with (
            patch("socket.socket.connect", side_effect=AssertionError),
            patch.object(
                rr.table_snapshot,
                "decode",
                side_effect=lambda _: Image.new("RGB", (2, 2)),
            ),
            patch.object(
                rr.table_view,
                "read_table",
                side_effect=[
                    self.clean,
                    None,
                    self.clean,
                    dict(self.clean, hand=["PRIVATE"]),
                ],
            ),
        ):
            result = rr.replay(self.root)
        self.assertFalse(result.errors)
        self.assertEqual((result.resolved, result.unresolved), (1, 1))
        self.assertEqual(
            (result.frames, result.matched, len(result.changed)), (4, 1, 1)
        )
        self.assertIn("рука", result.changed[0])
        self.assertNotIn("PRIVATE", result.changed[0])
        self.assertEqual((result.hands, result.boards), (1, 2))

    def test_missing_trump_preserves_card_counts_only(self):
        result = rr.Result()
        state = dict(self.clean, trump=None, uncertain=True)
        rr._compare(result, "frame", {"state": self.clean}, state)
        self.assertEqual((result.hands, result.boards, result.matched), (1, 1, 0))
        self.assertIn("козырь", result.changed[0])

    def test_recovery_receives_original_context_only(self):
        frame = {
            "image": "frame-01.png",
            "stage": "blocked",
            "state": dict(self.clean, uncertain=True),
            "expected_hand": ["JS", "AH"],
            "discarded": ["6D"],
            "confirmed_pairs": [["QS", "KS"]],
            "memory_trump": "C",
            "stalled": True,
            "attacks": {"QS": "KS"},
        }
        self.write([frame])
        with (
            patch.object(
                rr.table_snapshot, "decode", return_value=Image.new("RGB", (2, 2))
            ),
            patch.object(rr.table_view, "read_table", return_value=frame["state"]),
            patch.object(
                rr.table_view, "recover_frame", return_value=self.clean
            ) as recover,
        ):
            result = rr.replay(self.root)
        self.assertEqual(result.resolved, 1)
        self.assertEqual(
            recover.call_args.kwargs,
            {
                "expected": {"JS", "AH"},
                "stalled": True,
                "last_cover": None,
                "discarded": {"6D"},
                "confirmed_pairs": {("QS", "KS")},
                "attacks": {"QS": "KS"},
                "trump": "C",
            },
        )

    def test_skip_external_paths_and_continue_after_bad_frame(self):
        self.write(
            [
                {"image": "../private.png"},
                {"image": "frame-02.png"},
                {"image": "frame-03.png", "state": self.clean},
            ]
        )
        with (
            patch.object(
                rr.table_snapshot,
                "decode",
                side_effect=[ValueError("PRIVATE"), Image.new("RGB", (2, 2))],
            ) as decode,
            patch.object(rr.table_view, "read_table", return_value=self.clean),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(rr.main([str(self.root)]), 1)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(output.getvalue().count("Ошибка проверки"), 2)
        self.assertNotIn("private", output.getvalue().lower())

    def test_size_limits_apply_before_decoding(self):
        self.write([{"image": "frame-02.png"}])
        with zipfile.ZipFile(self.archive, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("frame-02.png", b"X" * (2 * 1024 * 1024 + 1))
        with patch.object(rr.table_snapshot, "decode") as decode:
            self.assertEqual(len(rr.replay(self.root).errors), 1)
            decode.assert_not_called()
