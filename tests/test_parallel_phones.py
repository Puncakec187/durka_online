"""Two real Port instances share one database. No network or stakes in these tests."""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import Mock, patch

import test_farm_create as farm
from PIL import ImageDraw
from test_recovery_turns import screen

import live
import live_phone as lp
import live_turns as vision
import live_ui
import strategy
import vsphone


def setup_for(players=3, amount=250, **kwargs):
    im, g = farm.setup(amount, two=False, **kwargs)
    x = 343 + (players - 3) * 197
    draw = ImageDraw.Draw(im)
    draw.rectangle((x - 92, 678, x + 92, 792), "white")
    draw.line([(x + 20, 734), (x + 40, 752), (x + 74, 716)], "red", width=10)
    return im, g


class PlayerCount(TestCase):
    def setUp(self):
        self.w = farm.FarmCreate()
        self.addCleanup(self.w.doCleanups)
        self.w.setUp()

    def test_change_only_player_count_then_slider_then_creation(self):
        w = self.w
        w.tick(setup_for(), setup_for())
        self.assertEqual(w.taps(), [lp.TWO_PLAYERS])
        self.assertFalse(w.db.phone(1)["job"])
        w.tick(setup_for(), setup_for())
        w.tick(farm.setup(250), farm.setup(250))
        self.assertEqual(w.taps(), [lp.TWO_PLAYERS, (80, 335)])
        self.assertFalse(w.db.phone(1)["job"])
        w.tick(farm.setup(), farm.setup())
        self.assertEqual(w.taps()[-1], lp.CREATE_TABLE)
        self.assertEqual(w.db.phone(1)["stake"], 100)

    def test_same_menu_only_with_matching_checked_group(self):
        w = self.w
        for n in (3, 4, 5, 6):
            im, g = setup_for(n)
            self.assertEqual(vision.public_setup(im, g, im.info["words"]), (250, n))
            self.assertIsNone(vision.public_stake(im, g, im.info["words"]))
        w.tick(setup_for(), setup_for(4))
        w.tick(setup_for(), farm.setup(250))
        w.tick(setup_for(), setup_for(3, 100))
        w.tick(setup_for(private=True))
        w.tick(setup_for(deck=False))
        w.tick(setup_for(create=False))
        im, g = setup_for()
        im.paste("white", (102, 713, 142, 753))
        w.tick((im, g))
        self.assertFalse(w.taps())

    def test_unavailable_preview_retried_without_duplicate_tap(self):
        w = self.w
        port = w.port
        im, g = farm.setup()
        frame = ({"frame": 1, "game": g}, im, g)
        port.last = time.monotonic()
        port._capture.side_effect = [vsphone.Temporary("drop"), frame, frame]
        port.tick()
        self.assertEqual(w.taps(), [lp.CREATE_TABLE])
        port._capture.side_effect = ValueError("not a transient read")
        with self.assertRaises(ValueError):
            port.tick()
        self.assertEqual(w.taps(), [lp.CREATE_TABLE])

    def test_selector_does_not_press_after_soft_pause(self):
        w = self.w

        def read(im):
            w.db.set("farm", False)
            return im.info["words"]

        w.ocr.side_effect = read
        w.tick(setup_for(), setup_for())
        self.assertFalse(w.taps())


class ParallelReplay(TestCase):
    def setUp(self):
        self.mem = strategy.TableMemory()

    def see(self, cards, piles, action, play=None):
        hand = cards.split()
        g = screen(
            hand,
            piles,
            action,
            trump="D",
            space=73 if len(hand) >= 5 else 110 if len(hand) == 4 else 163,
        )
        self.mem.observe(g)
        if play:
            self.mem.played(g, (*g["centers"][play], 540, 960))
        return g

    def first_phone(self):
        self.see("TS QC AC 8H JH KD", [], "lead")
        self.see("TS QC AC 8H JH KD", [], "lead", "8H")
        self.see("TS QC AC JH KD", [["8H", "TH"]], "done")
        self.see("TS QC AC JH KD", [["8H", "TH"]], "done", "TS")
        self.see("QC AC JH KD", [["JH", "TH"], ["TS", None]], "wait")
        self.see("QC AC JH KD", [["JH", "TH"], ["TS", "9D"]], "wait")

    def test_phone_one_duplicate_jack_on_table_and_in_hand(self):
        self.first_phone()
        self.assertIn("8H", self.mem.own.confirmed)
        a, b = [
            self.see("QC AC JH KD", [["JH", "TH"], ["TS", "9D"]], "done")
            for _ in range(2)
        ]
        for g in (a, b):
            self.assertEqual(g["piles"], [["8H", "TH"], ["TS", "9D"]])
            self.assertEqual(g["own_card"], "8H")
            self.assertIn("JH", g["hand"])
        self.assertEqual(vision.confirm_throw(a, vision.turn(a), b), tuple(b["button"]))
        self.assertIn("TS", self.mem.own.confirmed)

    def test_no_guess_without_unchanged_cover_and_position(self):
        g = self.see("QC AC JH KD", [["JH", "TH"], ["TS", "9D"]], "done")
        self.assertIsNone(vision.turn(g))
        self.first_phone()
        for cards, cover, other in (
            ("QC AC JH KD", "9H", "9D"),
            ("QC AC JH KD", "TH", "9S"),
            ("QC KC JH KD", "TH", "9D"),
        ):
            g = self.see(cards, [["JH", cover], ["TS", other]], "done")
            self.assertTrue(g["uncertain"])
            self.assertIsNone(vision.turn(g))

    def test_phone_two_do_not_throw_on_our_confirmed_discard(self):
        self.see("QC 6D 7D 8D KD", [["8H", "AH"]], "done", "8D")
        self.see("QC 6D 7D KD", [["8H", "AH"], ["8D", None]], "wait")
        self.see("QC 6D 7D KD", [["8H", "AH"], ["8D", "QD"]], "done")
        self.see("7S AS 8C 6D 7D KD", [["9S", None]], "take")
        self.assertIn("8D", self.mem.own.confirmed & self.mem.out)
        self.see("KS 6C 8C QH", [], "lead", "6C")
        a, b = [self.see("KS 8C QH", [["6C", "8D"]], "done") for _ in range(2)]
        self.assertEqual(a["discard_conflict"], ("8D",))
        self.assertEqual(vision.confirm_throw(a, vision.turn(a), b), tuple(b["button"]))
        other = self.see("KS 8C QH", [["6C", "8D"], ["8S", "9S"]], "done")
        self.assertEqual(vision.turn(other)[:2], tuple(other["centers"]["8C"]))


class Parallel(TestCase):
    def test_independent_ocr_leases_even_after_error(self):
        pool = vision._OCRPool()
        self.addCleanup(pool.close)
        barrier = Barrier(2)

        def recognize(worker, payload):
            barrier.wait(timeout=3)
            if payload == b"blocked":
                raise ValueError()
            return worker, payload

        with (
            patch.object(vision._OCRWorker, "read", recognize),
            ThreadPoolExecutor(2) as ex,
        ):
            a, b = ex.map(pool.read, [b"100", b"250"])
            self.assertIsNot(a[0], b[0])
            self.assertEqual((a[1], b[1]), (b"100", b"250"))
            f, g = [ex.submit(pool.read, v) for v in (b"blocked", b"other")]
            with self.assertRaises(ValueError):
                f.result(timeout=5)
            self.assertEqual(g.result(timeout=5)[1], b"other")
        self.assertEqual(pool.available.qsize(), 2)

    def setUp(self):
        db = self.db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        db.set("farm", True)
        db.info["vs"] = live.now()
        self.ports = {}
        for pid, balance in ((1, 3457), (4, 4999)):
            code = f"DEVICE{pid:04d}"
            db.refs[pid] = code
            db.sql(
                """INSERT INTO phones(id,key,suffix,online,enabled,seen,balance,coins,phase)
            VALUES(?,?,?,1,1,?,?,13,'profile')""",
                (pid, live.identifier(code), code[-4:], live.now(), balance),
            )
            port = lp.Port(db, pid, code)
            self.ports[pid] = port

    def test_failed_launch_does_not_skip_other_phone_or_leak_active_slot(self):
        threads = [Mock(), Mock(), Mock()]
        threads[0].start.side_effect = RuntimeError("busy")
        stop = Mock()
        with patch("live.threading.Thread", side_effect=threads) as create:
            self.db.start_monitors(stop)
            self.assertEqual(self.db.active, {4})
            self.db.start_monitors(stop)
            self.db.start_monitors(stop)
            self.assertEqual(self.db.active, {1, 4})
            self.assertEqual(
                [c.kwargs["args"][2] for c in create.call_args_list], [1, 4, 1]
            )
        lp.monitor(self.db, stop, 1, "stale")
        self.assertEqual(self.db.active, {4})
        with (
            patch("live_phone.Port", side_effect=lp.Check("changed")),
            self.assertRaises(lp.Check),
        ):
            lp.monitor(self.db, stop, 4, self.db.refs[4])
        self.assertFalse(self.db.active or self.db.ports)

    def test_monitor_failure_is_local_to_one_phone(self):
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        self.ports[1].tick = Mock(side_effect=lp.Check("Сбой первого телефона"))
        with patch("live_phone.Port", return_value=self.ports[1]):
            lp.monitor(self.db, stop, 1, self.db.refs[1])
        self.assertTrue(self.db.phone(1)["guard"])
        self.assertFalse(self.db.phone(4)["guard"])
        self.assertTrue(self.ports[4].allowed("farm"))
        self.assertTrue(self.db.config()["farm"])

    def test_farm_shows_selected_phones_and_reason(self):
        self.db.sql("update phones set enabled=0 where id=4")
        plain, _, rich = live_ui.Panel(self.db).render("farm")
        for text in (plain, rich):
            self.assertIn("Телефон 2 · не выбран", text)
            self.assertIn("Выбрано <b>1</b>", text)

    @patch("live_phone.time.sleep")
    @patch("live_turns.ocr", side_effect=lambda im: im.info["words"])
    def test_only_one_create_when_two_phones_race(self, *_):
        barrier = Barrier(2)
        def start(port):
            port.control.action = Mock()
            port.control.task = Mock(return_value={"pending": False, "done": True})
            def read():
                im, g = farm.setup()
                barrier.wait(timeout=5)
                port.last = time.monotonic()
                return {"frame": (port.pid, port.last), "game": g}, im, g
            port._capture = read
            port.tick()
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(start, self.ports.values()))
        self.assertEqual(sum(p.control.action.call_count for p in self.ports.values()), 1)
        self.assertEqual(len(self.db.sql("SELECT id FROM phones WHERE job='farm'")), 1)

    @patch("live_phone.time.sleep")
    @patch("live_turns.ocr", side_effect=lambda im: im.info["words"])
    def test_staggered_create_then_parallel_games_and_settlement(self, *_):
        barrier = Barrier(2)
        ready, checked, dealt = Event(), Event(), Event()

        def simulate(pid):
            port = self.ports[pid]
            winner = pid == 1

            def send(s, p):
                self.assertEqual(s["code"], self.db.refs[pid])
                self.assertEqual(p["frame"][0], pid)
                if p.get("action") == "back":
                    barrier.wait(timeout=5)

            port.control.action = Mock(side_effect=send)
            port.control.task = Mock(return_value={"pending": False, "done": True})
            frames = iter(
                [
                    farm.setup(),
                    farm.setup(),
                    farm.ready(name=f"op{pid}"),
                    farm.DEAL,
                    farm.ready(),
                    farm.profile(3553 if winner else 4899),
                    farm.profile(3553 if winner else 4899),
                ]
            )

            def read():
                im, g = next(frames)
                port.last = time.monotonic()
                return {"frame": (pid, port.last), "game": g.copy()}, im, g.copy()

            port._capture = read
            if not winner:
                self.assertTrue(ready.wait(5))
                port._capture = lambda: ({"frame": (pid, 0), "game": {"phase": "setup"}}, *farm.setup())
                port.last = time.monotonic()
                port.tick()
                port.control.action.assert_not_called()
                self.assertFalse(self.db.phone(pid)["job"])
                checked.set()
                self.assertTrue(dealt.wait(5))
                port._capture = read
            port.tick()
            port.tick()
            if winner:
                ready.set()
                self.assertTrue(checked.wait(5))
            port.tick()
            if winner:
                dealt.set()
            barrier.wait(timeout=5)
            port.tick()
            port.tick()
            self.assertIsNone(next(frames, None))
            self.assertEqual(port.control.action.call_count, 3)

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(simulate, [1, 4]))
        self.assertEqual(
            self.db.sql("select phone,delta from games order by phone"),
            [{"phone": 1, "delta": 96}, {"phone": 4, "delta": -100}],
        )
        self.assertEqual(
            [p["balance"] for p in self.db.summary()["phones"]], [3553, 4899]
        )
        self.assertFalse(any(p["job"] for p in self.db.summary()["phones"]))
        self.assertIsNot(self.ports[1].memory, self.ports[4].memory)
        self.assertIsNot(self.ports[1].control.preview, self.ports[4].control.preview)
