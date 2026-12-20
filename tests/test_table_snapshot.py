"""Local synthetic tables, including user-facing areas that must not be stored."""

import io
from unittest import TestCase

from PIL import Image, ImageDraw
from test_frame_recovery import photo

import table_snapshot as snapshot
import table_view as tv


class TableSnapshot(TestCase):
    def setUp(self):
        self.image = photo(tone=240)
        self.state = tv.read_table(self.image)

    def test_roundtrip_clean_and_faint(self):
        for original in (self.image, photo()):
            state = tv.read_table(original)
            data = snapshot.encode(original, state)
            self.assertLess(len(data), 100_000)
            replay = snapshot.decode(data)
            self.assertEqual(replay.size, original.size)
            self.assertEqual(replay.mode, "RGB")
            self.assertFalse(replay.info)
            self.assertLessEqual(len(replay.getcolors()), len(snapshot.PALETTE))
            scan = tv.read_table(replay)
            for key in (
                "hand",
                "piles",
                "trump",
                "action",
                "stock_empty",
                "moves",
                "uncertain",
            ):
                self.assertEqual(scan[key], state[key])
            self.assertEqual(tv.recover_frame(replay, scan)["hand"], ["7S", "7D", "7H"])

    def test_accounts_background_text_and_metadata_are_excluded(self):
        altered = self.image.copy()
        altered.info["comment"] = "PRIVATE_CHAT"
        draw = ImageDraw.Draw(altered)
        draw.rectangle((0, 0, 1079, 350), fill=(7, 114, 200))
        draw.rectangle((449, 2020, 616, 2200), fill="purple")
        for point in ((440, 175), (482, 2070), (310, 546), (919, 2110)):
            draw.text(point, "PRIVATE_CHAT", fill="black")
        expected = snapshot.encode(self.image, self.state)
        actual = snapshot.encode(altered, {**self.state, "report": "PRIVATE_CHAT"})
        self.assertTrue(actual)
        self.assertNotIn(b"PRIVATE_CHAT", actual)
        self.assertEqual(actual, expected)

    def test_keeps_right_strip_and_removes_large_overlays(self):
        extended = self.image.copy()
        draw = ImageDraw.Draw(extended)
        draw.rectangle((785, 674, 1079, 1038), fill="white")
        data = snapshot.encode(extended, self.state)
        self.assertEqual(
            snapshot.decode(data).getpixel((1065, 735)), snapshot.PALETTE[snapshot.FACE]
        )
        draw.rectangle((248, 445, 836, 870), fill="white")
        self.assertIsNone(snapshot.encode(extended, self.state))

    def test_games_108_and_109_left_pile_touches_trump(self):
        # The exposed trump in both pre-stall masks occupies (0,362)-(71,489).
        # As a third pile arrives, the first pair shifts into this rectangle.
        for x, y, w, h in ((56, 303, 129, 179), (58, 299, 124, 182)):
            with self.subTest(x=x):
                frame = self.image.resize((486, 999))
                glyph = frame.crop((206, 301, 238, 377))
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 235, 485, 540), fill=snapshot.PALETTE[snapshot.FELT])
                draw.polygon([(0, 362), (71, 397), (52, 489), (0, 476)], fill="white")
                draw.rectangle((x, y, x + w - 1, y + h - 1), fill="white")
                frame.paste(glyph, (x, y + 5))
                draw.rectangle((209, 304, 335, 486), fill="white")
                draw.rectangle((350, 304, 485, 461), fill="white")
                info = {}
                data = snapshot.encode(
                    frame.resize(snapshot.SIZE), self.state, diagnostics=info
                )
                self.assertTrue(data, info)
                self.assertEqual(info, {})
                restored = snapshot.decode(data)
                for point in ((32, 930), (354, 930), (1067, 930)):
                    self.assertEqual(
                        restored.getpixel(point), snapshot.PALETTE[snapshot.FACE]
                    )
                # The stock count sits in the same bounding box but is
                # disconnected from the exposed trump and must be omitted.
                draw.rectangle((10, 286, 28, 314), fill="white")
                self.assertEqual(
                    snapshot.encode(frame.resize(snapshot.SIZE), self.state), data
                )
                # Filling the margin turns the same outline into a panel.
                draw.rectangle((0, y, x, 489), fill="white")
                self.assertIsNone(
                    snapshot.encode(
                        frame.resize(snapshot.SIZE), self.state, diagnostics=info
                    )
                )
                self.assertEqual(info, {"mask_error": "oversized_outline"})

    def test_card_back_flecks_do_not_widen_rightmost_face(self):
        frame = self.image.resize((486, 999))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((351, 304, 453, 462), fill="white")
        for x in range(458, 485, 10):
            for y in range(360, 460, 12):
                draw.rectangle((x, y, x + 5, y + 6), fill="white")
        data = snapshot.encode(frame.resize(snapshot.SIZE), self.state)
        restored = snapshot.decode(data)
        self.assertEqual(restored.getpixel((993, 900)), snapshot.PALETTE[snapshot.FACE])
        self.assertEqual(
            restored.getpixel((1040, 900)), snapshot.PALETTE[snapshot.FELT]
        )

    def test_split_small_trump_strokes_survive_encoding(self):
        frame = self.image.resize((486, 999))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 360, 70, 489), fill="white")
        draw.rectangle((14, 389, 21, 408), fill="black")
        draw.rectangle((24, 389, 31, 408), fill="black")
        data = snapshot.encode(frame.resize(snapshot.SIZE), self.state)
        restored = snapshot.decode(data)
        for x in (38, 60):
            self.assertEqual(restored.getpixel((x, 885)), snapshot.PALETTE[3])
        self.assertEqual(restored.getpixel((95, 885)), snapshot.PALETTE[snapshot.FACE])

    def test_small_trump_split_on_both_axes_keeps_original_strokes_only(self):
        frame = self.image.resize((486, 999))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 360, 70, 489), fill="white")
        for x in (14, 24):
            for y in (389, 400):
                draw.rectangle((x, y, x + 7, y + 8), fill="black")
        data = snapshot.encode(frame.resize(snapshot.SIZE), self.state)
        restored = snapshot.decode(data)
        for x in (38, 60):
            for y in (873, 898):
                self.assertEqual(restored.getpixel((x, y)), snapshot.PALETTE[3])
        # Morphological closing locates the glyph but cannot fill in strokes.
        self.assertEqual(restored.getpixel((50, 885)), snapshot.PALETTE[snapshot.FACE])

    def test_rejects_non_table_and_unsupported_layout(self):
        for overrides in (
            {"phase": "profile"},
            {"action": "ready"},
            {"hand": []},
            {"action": "unknown"},
        ):
            self.assertIsNone(snapshot.encode(self.image, {**self.state, **overrides}))
        for image in (
            None,
            self.image.resize((486, 999)),
            Image.new("RGB", snapshot.SIZE, "white"),
        ):
            self.assertIsNone(snapshot.encode(image, self.state))

    def test_rejects_unknown_file_types_and_bad_dimensions(self):
        small = io.BytesIO()
        Image.new("P", (32, 32)).save(small, format="PNG")
        for data in (b"bad format", small.getvalue(), b" " * (snapshot.MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                snapshot.decode(data)

    def test_toolbar_synthesis_never_changes_decision(self):
        for action in ("take", "lead", "done", "pass", "wait"):
            out = tv.np.zeros((999, 486), tv.np.uint8)
            snapshot._toolbar(out, action)
            self.assertEqual(
                tv._button((out == snapshot.RED).astype("uint8"), 899), action
            )
