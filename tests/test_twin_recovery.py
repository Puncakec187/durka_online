"""Two live ports with local frames and no network calls."""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import URLError

from PIL import Image
from test_own_turns import view
from test_parallel_replay import play
from test_reconnect import defence, outage
from test_recovery_turns import canvas

import live
import live_phone
import phone_link
import services
import strategy
import table_view as tv
import vsphone


class ParallelRecovery(TestCase):
    def setUp(self):
        db = self.db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        db.set("farm", True)
        db.info["vs"] = live.now()
        self.a, self.b = map(self.port, (1, 4))

    def port(self, pid):
        db = self.db
        code = f"DEVICE{pid:04d}"
        db.refs[pid] = code
        db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,balance,phase,stake,
                    job,guard,baseline,started) VALUES(?,?,?,1,1,4800,'table',100,
                    'farm',0,4800,?)""",
            (pid, live.identifier(code), code[-4:], live.now()),
        )
        port = live_phone.Port(db, pid, code)
        port.phase = "playing"
        port.saw_hand = True
        port.control.task = Mock(return_value={"pending": False, "done": True})
        port.control.action = Mock()

        def capture():
            game = dict(defence(False), stock_empty=False)
            port.last = time.monotonic()
            return {"frame": (pid, port._capture.call_count), "game": game}, None, game

        port._capture = Mock(side_effect=capture)
        return port

    def test_isolated_market(self):
        db = self.db
        stop = threading.Event()
        blocked = threading.Event()
        refreshed = threading.Event()

        def sales():
            blocked.set()
            stop.wait(5)

        db.sales = sales
        db.inventory = Mock()
        db.start_monitors = Mock(side_effect=lambda _: refreshed.set())
        with (
            patch("services.connected", return_value={"vs": True, "funpay": True}),
            patch("live.market.count_offers"),
            ThreadPoolExecutor(2) as pool,
        ):
            market = pool.submit(db.watch_market, stop)
            try:
                self.assertTrue(blocked.wait(2))
                phones = pool.submit(db.watch, stop)
                self.assertTrue(refreshed.wait(2))
                self.assertTrue(db.market_refresh.is_set())
                db.inventory.assert_called_once()
            finally:
                stop.set()
            phones.result()
            market.result()

    def test_spacing_only_for_coincident_touches(self):
        with patch("live.time.monotonic", side_effect=[100, 100, 103]):
            self.assertEqual(self.db.play_delay(), 0)
            self.assertAlmostEqual(self.db.play_delay(), 0.20)
            self.assertEqual(self.db.play_delay(), 0)

    def inventory(self, *codes):
        rows = [{"padCode": code, "cvmStatus": 100} for code in codes]
        with patch("services.vs_request", return_value={"list": rows}):
            self.db.inventory()

    def test_partial_inventory_keeps_worker_but_only_original_pad_can_resume(self):
        a, b = self.a, self.b
        self.inventory(b.code, "OTHER0001")
        self.assertEqual(self.db.refs[1], a.code)
        self.assertFalse(a._online())
        self.assertFalse(a.allowed("farm"))
        self.assertTrue(b._online())
        self.assertFalse(self.db.phone(5)["enabled"])

        def reappear(_):
            self.inventory(b.code, a.code)

        with patch("live_phone.time.sleep", side_effect=reappear):
            a.tick()
        a.control.action.assert_called_once()
        self.assertEqual(a.control.action.call_args.args[1]["frame"], (1, 2))
        self.assertFalse(a.link.interrupted)
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(b.link.epoch, 0)
        self.db.sql("UPDATE phones SET job='',started=0 WHERE id=1")
        self.inventory(b.code)
        self.assertNotIn(1, self.db.refs)

    @patch("live_phone.time.sleep")
    def test_offline_race_cannot_send_or_pause_other_worker(self, _):
        a, b = self.a, self.b
        allowed = a.allowed

        def lost_between_checks(kind):
            self.inventory(b.code)
            return allowed(kind)

        a.last = time.monotonic()
        with patch.object(a, "allowed", side_effect=lost_between_checks):
            a.act({"game": defence(False), "frame": "old"}, (1, 2, 3, 4), "farm")
        a.control.action.assert_not_called()
        self.assertTrue(a.link.interrupted)
        b.tick()
        b.control.action.assert_called_once()
        self.inventory(a.code, b.code)
        a.tick()
        self.assertEqual(a.control.action.call_args.args[1]["frame"], (1, 2))

    @patch("live_phone.time.sleep")
    def test_inventory_lost_after_capture_finishes_started_game_even_on_soft_pause(
        self, _
    ):
        a, b = self.a, self.b
        self.db.set("farm", False)
        capture = a._capture.side_effect

        def drop_status():
            frame = capture()
            self.inventory(b.code)
            return frame

        a._capture.side_effect = drop_status
        a.tick()
        a.control.action.assert_not_called()
        self.assertTrue(self.db.refresh.is_set())
        self.assertIsNotNone(a._recovery)
        self.assertFalse(self.db.phone(1)["guard"])
        self.inventory(a.code, b.code)
        a._capture.side_effect = capture
        a.tick()
        a.control.action.assert_called_once()
        self.assertEqual(a.control.action.call_args.args[1]["frame"], (1, 3))
        self.assertFalse(a.link.interrupted)
        self.assertFalse(self.db.config()["farm"])
        self.assertFalse(self.db.notifications)

    @patch("live_phone.time.sleep")
    def test_timeout_then_stale_inventory_waits_for_changed_board_and_resumes(self, _):
        a, b = self.a, self.b

        def same_table():
            g = view("QS 8H JH 9C KC", [["6S", "9S"]], "done", trump="C")
            a.last = time.monotonic()
            return {"frame": a._capture.call_count, "game": g}, None, g

        def next_table():
            g = view("QS 8H JH 9C KC 7D", [["7H", None]], "take", trump="C")
            a.last = time.monotonic()
            return {"frame": a._capture.call_count, "game": g}, None, g

        a._capture.side_effect = same_table
        a.control.action.side_effect = [services.TemporaryError("PRIVATE"), None]
        a.tick()
        self.assertTrue(a.link.interrupted)
        self.assertTrue(self.db.refresh.is_set())
        a.tick()
        a.control.action.assert_called_once()
        game = same_table()[2]
        self.db.info["vs"] -= 105
        a._tick({}, None, game)
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertTrue(self.db.config()["farm"])
        self.inventory(a.code, b.code)
        a.tick()
        a.control.action.assert_called_once()
        b.tick()
        b.control.action.assert_called_once()
        a._capture.side_effect = next_table
        a.tick()
        self.assertEqual(a.control.action.call_count, 2)
        self.assertFalse(a.link.interrupted)
        self.assertFalse(self.db.notifications)
        self.assertNotIn("PRIVATE", str(self.db.sql("select note from logs")))

    def test_preconnect_is_distinct_from_unknown_delivery(self):
        opener = Mock()
        for error, unsent in (
            (socket.gaierror(), True),
            (ConnectionRefusedError(), True),
            (TimeoutError(), False),
            (ConnectionResetError(), False),
        ):
            opener.open.side_effect = URLError(error)
            with (
                patch("services.urllib.request.build_opener", return_value=opener),
                self.assertRaises(services.TemporaryError) as err,
            ):
                services.fetch("https://example.invalid/", {}, b"x")
            self.assertEqual(phone_link.classify(err.exception), (True, unsent))

    def test_missing_inventory_cannot_hide_replaced_match_or_hard_stop(self):
        a = self.a
        self.assertTrue(a._online())
        self.db.set("farm", False)
        self.db.sql("UPDATE phones SET online=0,stake=250 WHERE id=1")
        with self.assertRaises(live_phone.Check):
            a._tick({}, None, defence(False))
        self.db.halt = True
        with self.assertRaises(live_phone.Check):
            a._tick({}, None, defence(False))
        a.control.action.assert_not_called()

    def test_inventory_gap_before_ready_keeps_original_reservation(self):
        a, b = self.a, self.b
        self.db.sql("UPDATE phones SET started=NULL WHERE id=1")
        a.phase = "farm_waiting"
        self.inventory(b.code)
        self.assertEqual(self.db.refs[1], a.code)
        self.assertFalse(a.allowed("farm"))
        a._tick({}, None, {"phase": "table", "action": "ready"})
        a.control.action.assert_not_called()
        self.inventory(a.code, b.code)
        self.assertTrue(a.allowed("farm"))
        self.assertEqual(self.db.phone(1)["stake"], 100)

    def test_explicit_rejection_only(self):
        with patch.dict(services.KEYS, VSPHONE_KEY="demo", VSPHONE_SECRET="demo"):
            for body, unsent in [
                ('{"code":429}', True),
                ('{"code":429,"data":{"taskId":8}}', False),
                ('{"code":502}', False),
            ]:
                with (
                    patch("services.fetch", return_value=body),
                    self.assertRaises(services.TemporaryError) as err,
                ):
                    services.vs_request("simulateTouch", {})
                self.assertEqual(phone_link.classify(err.exception), (True, unsent))
            with patch("services.urllib.request.build_opener") as opener:
                opener.return_value.open.side_effect = outage(429)
                with self.assertRaises(services.RateLimited):
                    services.vs_request("simulateTouch", {})
                opener.return_value.open.side_effect = outage(429, data={"taskId": 8})
                with self.assertRaises(services.TemporaryError) as err:
                    services.vs_request("simulateTouch", {})
                self.assertEqual(phone_link.classify(err.exception), (True, False))

    def test_empty_receipt_is_ambiguous_and_empty_poll_retains_task(self):
        request = Mock(side_effect=[[], None])
        control = vsphone.Controller(request, services.phones)
        s = {"code": self.a.code, "frame": ("token", 1080, 2220, time.monotonic())}
        data = {"frame": "token", "action": "tap", "confirm": True, "x": 190, "y": 500}
        link = self.a.link
        game = defence(False)
        link.remember(game)
        self.assertFalse(link.dispatch(lambda: control.action(s, data)))
        self.assertFalse(link.can_play(game))
        s["task"] = ({42}, time.monotonic())
        with self.assertRaises(vsphone.Temporary):
            control.task(s)
        self.assertEqual(s["task"][0], {42})

    @patch("live_phone.time.sleep")
    def test_parallel_rejection_then_fresh_decision(self, _):
        a, b = self.a, self.b
        barrier = threading.Barrier(2, timeout=4)

        def rejected(*args):
            if a.control.action.call_count == 1:
                barrier.wait()
                raise services.RateLimited("secret must not appear")

        a.control.action.side_effect = rejected
        b.control.action.side_effect = lambda *args: barrier.wait()
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda p: p.tick(), (a, b)))
        self.assertTrue(a.link.interrupted)
        self.assertFalse(b.link.interrupted)
        self.assertIsNone(a.last_move)
        a.tick()
        self.assertFalse(a.link.interrupted)
        self.assertEqual(
            [c.args[1]["frame"] for c in a.control.action.call_args_list],
            [(1, 2), (1, 4)],
        )
        self.assertEqual(
            [c.args[1]["frame"] for c in b.control.action.call_args_list], [(4, 2)]
        )
        self.assertFalse(any(self.db.phone(i)["guard"] for i in [1, 4]))
        log = str(self.db.sql("SELECT note FROM logs"))
        self.assertIn("RateLimited", log)
        self.assertNotIn("secret", log)

    @patch("live_phone.time.sleep")
    def test_timeout_cannot_replay_unchanged_position(self, _):
        self.a.control.action.side_effect = TimeoutError()
        self.a.tick()
        self.b.tick()
        for _ in range(3):
            self.a.tick()
        self.a.control.action.assert_called_once()
        self.b.control.action.assert_called_once()
        self.assertTrue(self.a.link.interrupted)

    @patch("live_phone.time.sleep")
    def test_connection_lost_on_confirmation_requires_two_new_frames(self, _):
        a = self.a
        capture = a._capture.side_effect

        def lose_second():
            if a._capture.call_count == 2:
                raise ConnectionResetError()
            return capture()

        a._capture.side_effect = lose_second
        a.tick()
        a.control.action.assert_not_called()
        a.tick()
        a.control.action.assert_called_once()
        self.assertEqual(a.control.action.call_args.args[1]["frame"], (1, 5))
        self.assertFalse(a.link.interrupted)


def clipped(game, extra="TC", height=200):
    # Rectangles and indices from the two recorded stalls. Use actual pile checks.
    a = canvas()
    if game == 91:
        rects = [
            (57, 201, 130, 182),
            (205, 200, 129, 181),
            (351, 199, 100, height),
            (214, 407, 95, 153),
        ]
        marks = [
            (66, 214, "8D"),
            (100, 228, "TD"),
            (214, 213, "8S"),
            (218, 417, extra),
            (245, 227, "QS"),
            (360, 213, "8C"),
            (387, 227, "9C"),
        ]
        fan = [(18, 738, "6S"), (164, 716, "9H"), (300, 706, "QC")]
    else:
        rects = [(57, 301, 129, 185), (207, 304, 127, 183), (357, 293, 94, 168)]
        marks = [
            (66, 315, "6S"),
            (99, 330, "KS"),
            (215, 316, "KD"),
            (247, 332, "8C"),
            (366, 317, "8D"),
        ]
        fan = [(16, 737, "KH"), (116, 721, "TC"), (228, 711, "QC"), (344, 700, "AC")]
    for x, y, w, h in rects:
        a[y : y + h, x : x + w] = 255
    with (
        patch.object(tv, "_button", return_value="take"),
        patch.object(tv, "_trump_and_stock", return_value=("C", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


def previous():
    m = strategy.TableMemory()
    for _ in range(2):
        m.observe(
            view("6S 9H QC", [["8D", "TD"], ["8S", "QS"], ["8C", "9C"]], "wait"),
            epoch=0,
        )
    return m


class EdgeDefence(TestCase):
    def check_drag(self, m, game, card, target):
        first, fresh = clipped(game), clipped(game)
        for g in (first, fresh):
            self.assertTrue(g["uncertain"])
            self.assertIn("edge_check", g)
            m.observe(g, epoch=0)
            self.assertTrue(g.get("edge_defence"), g)
            self.assertTrue(g["cover_only"])
        play(first, fresh).assert_called_once_with(
            "new", (*fresh["centers"][card], *fresh["targets"][target]), "farm"
        )

    def test_tall_pair_91(self):
        self.check_drag(previous(), 91, "QC", "TC")

    def test_clipped_attack_96(self):
        m = strategy.TableMemory()
        for _ in range(2):
            before = view("KH 8C TC QC AC", [["6S", "KS"], ["KD", None]], "take")
            m.observe(before, epoch=0)
        m.played(before, (*before["centers"]["8C"], *before["targets"]["KD"]))
        m.observe(view("KH TC QC AC", [["6S", "KS"], ["KD", "8C"]], "wait"), epoch=0)
        self.check_drag(m, 96, "TC", "8D")

    def test_block_if_unverified_or_new_epoch_or_bad_rank_or_size(self):
        for m, epoch, kw in [
            (strategy.TableMemory(), 0, {}),
            (previous(), 1, {}),
            (previous(), 0, {"extra": "JC"}),
            (previous(), 0, {"height": 211}),
        ]:
            first, fresh = clipped(91, **kw), clipped(91, **kw)
            for g in (first, fresh):
                m.observe(g, epoch=epoch)
                self.assertFalse(g.get("edge_defence"))
            play(first, fresh).assert_not_called()
