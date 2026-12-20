"""Reproduce the interrupted game with no real phone, account or stakes."""

import base64
import io
import json
import re
import sqlite3
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from PIL import Image

import app
import cards
import farm_once as once
import live
import live_phone
import phone_link
import services
import vsphone


def outage(code=502, **data):
    return HTTPError(
        "http://127.0.0.1", code, "", {}, io.BytesIO(json.dumps(data).encode())
    )


def defence(taking):
    hand = ["6S", "TS", "KS", "6C", "JD", "KD"]
    piles = [["7D", "9D"], ["9C", None]]
    if not taking:
        hand.extend(["7D", "9D", "9C"])
        piles = [["8S", None]]
    return {
        "phase": "table",
        "action": "take",
        "uncertain": False,
        "hand": hand,
        "piles": piles,
        "trump": "H",
        "report": "Защита",
        "centers": {c: [60 + 95 * i, 1730] for i, c in enumerate(hand)},
        "targets": {a: [350 + 220 * i, 890] for i, (a, _) in enumerate(piles)},
        "button": [204, 2104],
        "moves": cards.visible_moves(hand, piles, "H", "take"),
    }


READY = {"phase": "table", "action": "ready"}
PROFILE = {"phase": "profile", "credits": 4787, "coins": 20}


class Recovery(TestCase):
    def setUp(self):
        self.db = live.Live(":memory:")
        self.addCleanup(self.db.db.close)
        self.code = "DEVICE0001"
        self.key = live.identifier(self.code)
        self.db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,balance,phase,stake,
                    job,guard,status,baseline) VALUES(1,?,'…0001',1,0,4887,'table',100,
                    'farm',1,?,4887)""",
            (self.key, once.RUN),
        )
        self.db.refs[1] = self.code
        self.db.info["vs"] = live.now()
        clock = patch("phone_link.time.sleep")
        output = patch("builtins.print")
        self.addCleanup(clock.stop)
        self.addCleanup(output.stop)
        self.sleep = clock.start()
        output.start()

    def trial(self):
        trial = object.__new__(once.SingleGame)
        trial.db = self.db.db
        trial.db.row_factory = sqlite3.Row
        trial.pid, trial.key, trial.ref = 1, self.key, "receipt"
        trial.initial, trial.started = 4887, live.now() - 50
        trial.locked = trial.created = trial.ready = trial.dealt = True
        trial.nframes = trial.actions = trial.last = trial.frame_time = 0
        trial.call = Mock()
        return trial

    def automatic(self):
        self.db.sql(
            "UPDATE phones SET enabled=1,guard=0,started=?,status='' WHERE id=1",
            (live.now() - 50,),
        )
        port = live_phone.Port(self.db, 1, self.code)
        port.phase = "playing"
        port.saw_hand = True
        port.last = time.monotonic()
        port.control.action = Mock()
        port.control.task = Mock(return_value={"pending": False, "done": True})
        return port

    def test_trial_lost_action_response_and_pending_task_then_fresh_move(self):
        trial = self.trial()
        # The first Take reached the pad, but the client only saw a gateway error.
        games = enumerate(
            [
                defence(True),
                defence(True),
                defence(True),
                defence(True),
                {**defence(True), "action": "wait"},
                defence(True),
                defence(False),
                defence(False),
                READY,
                PROFILE,
                PROFILE,
            ]
        )
        image = io.BytesIO()
        Image.new("RGB", (1080, 2220)).save(image, "JPEG")
        pic = "data:image/jpeg;base64," + base64.b64encode(image.getvalue()).decode()
        commands = []
        tasks = iter(
            [
                outage(503),
                {"pending": True},
                {"pending": False, "done": True},
                {"pending": False, "done": True},
            ]
        )

        def call(op, **args):
            if op == "phone/frame":
                serial, game = next(games)
                self.label = game.get("action")
                return {
                    "frame": serial,
                    "image": pic,
                    "game": game,
                    "pending": serial == 2,
                    "width": 1080,
                    "height": 2220,
                }
            if op == "phone/task":
                item = next(tasks)
                if isinstance(item, Exception):
                    raise item
                return item
            self.assertEqual(op, "phone/action")
            commands.append((args["frame"], args["action"], args["x"], args["y"]))
            if len(commands) == 1:
                raise outage()

        trial.call.side_effect = call
        with patch(
            "farm_once.landmarks", side_effect=lambda _: (True, self.label, None)
        ):
            trial.loop()
            trial.finish()
        self.assertEqual(commands, [(1, "tap", 204, 2104), (7, "swipe", 155, 1730)])
        self.assertEqual(self.db.phone(1)["balance"], 4787)
        self.assertEqual(self.db.one("SELECT count(*) n FROM games")["n"], 1)
        self.assertFalse(self.db.phone(1)["guard"])

    def test_task_read_recovers_without_resending_gesture(self):
        trial = self.trial()
        trial.frame_time = time.monotonic()
        trial.call.side_effect = [
            {"pending": True},
            outage(),
            URLError("timeout"),
            {"pending": False, "done": True},
        ]
        trial.send({"frame": "first", "game": defence(True)}, (204, 2104), "play")
        self.assertEqual(
            [x.args[0] for x in trial.call.call_args_list],
            ["phone/action"] + ["phone/task"] * 3,
        )
        self.assertEqual(trial.actions, 1)
        self.assertFalse(trial.link.can_play(defence(True)))
        self.assertTrue(trial.link.can_play(defence(False)))

    def test_lost_ready_cannot_start_a_rematch(self):
        trial = self.trial()
        trial.ready = trial.dealt = False
        trial.frame_time = time.monotonic()
        trial.call.side_effect = TimeoutError()
        trial.send({"frame": "test"}, (206, 2100), "ready")
        with self.assertRaises(once.Stop):
            trial.send({"frame": "later"}, (206, 2100), "ready")
        trial.call.assert_called_once()

    def test_offline_inventory_is_rechecked_but_pause_wins(self):
        trial = self.trial()
        self.db.sql("UPDATE phones SET online=0")
        self.sleep.side_effect = lambda _: self.db.sql("UPDATE phones SET online=1")
        trial.verify()
        self.assertTrue(trial.link.interrupted)
        self.db.sql("UPDATE phones SET online=0")
        self.sleep.side_effect = lambda _: self.db.sql(
            "UPDATE phones SET status='Ручная остановка',online=1"
        )
        with self.assertRaises(once.Stop):
            trial.verify()
        trial.call.assert_not_called()

    def test_connection_errors_on_both_frame_and_action_in_running_game(self):
        port = self.automatic()

        def frame(n, g):
            return ({"frame": n, "game": g}, None, g)

        port._capture = Mock(
            side_effect=[
                vsphone.Temporary("preview"),
                frame(1, defence(True)),
                frame(2, defence(True)),
                frame(3, defence(True)),
                frame(4, defence(False)),
                frame(5, defence(False)),
                frame(6, READY),
                frame(7, PROFILE),
                frame(8, PROFILE),
            ]
        )
        port.control.action.side_effect = [services.TemporaryError("502"), None]
        port.control.task.side_effect = [
            ConnectionResetError(),
            {"pending": False, "done": True},
        ]
        for _ in range(5):
            port.tick()
        self.assertEqual(
            [c.args[1]["frame"] for c in port.control.action.call_args_list], [2, 5]
        )
        self.assertEqual(port.control.task.call_count, 2)
        self.assertEqual(self.db.phone(1)["job"], "")
        self.assertEqual(self.db.one("SELECT delta FROM games")["delta"], -100)
        self.assertFalse(self.db.phone(1)["guard"])

    def test_loss_during_second_capture_discards_outdated_move(self):
        port = self.automatic()
        g = defence(True)
        port._capture = Mock(
            side_effect=[
                ({"frame": 1, "game": g}, None, g),
                TimeoutError(),
                ({"frame": 2, "game": g}, None, g),
            ]
        )
        port.tick()
        port.control.action.assert_not_called()
        self.assertIsNone(port.last_move)

    def test_lost_poll_then_terminal_ack_allows_one_new_verified_decision(self):
        port = self.automatic()

        def capture(n):
            g = {**defence(False), "stock_empty": False}
            for point in g["centers"].values():
                point[0] += n
            return {"frame": n, "game": g}, None, g

        port._capture = Mock(side_effect=[capture(n) for n in range(1, 7)])
        port.control.task.side_effect = [
            TimeoutError(),
            {"pending": False, "done": True},
            {"pending": False, "done": True},
        ]
        port.tick()
        self.assertTrue(port.link.interrupted)
        port.tick()
        self.assertEqual(port.control.action.call_count, 1)
        port.link.completed_at -= 6
        port.tick()
        self.assertEqual(
            [x.args[1]["frame"] for x in port.control.action.call_args_list], [2, 5]
        )
        self.assertNotEqual(
            *[x.args[1]["x"] for x in port.control.action.call_args_list]
        )
        self.assertFalse(port.link.interrupted)
        port.link.lost()
        port.link.completed_at -= 6
        port.tick()
        self.assertEqual(port.control.action.call_count, 2)

    def test_ambiguous_dispatch_or_changed_hand_never_permits_same_board(self):
        link = phone_link.Link(lambda: True, Mock())
        g = {**defence(False), "stock_empty": False}
        link.remember(g)
        link.lost()
        self.assertFalse(link.can_play(g))
        link.completed()
        link.completed_at -= 6
        self.assertFalse(link.can_play({**g, "hand": g["hand"][:-1]}))
        self.assertTrue(link.can_play(g))
        self.assertFalse(link.confirm({**g, "stock_empty": True}))

    def test_ownership_change_during_recovery_stops_before_another_observation(self):
        port = self.automatic()
        port._capture = Mock(side_effect=TimeoutError())
        self.sleep.side_effect = lambda _: self.db.sql(
            "UPDATE phones SET started=started+5"
        )
        with self.assertRaises(live_phone.Check):
            port.tick()
        port._capture.assert_called_once()
        port.control.action.assert_not_called()

    def test_no_retry_of_denials_or_changed_trump(self):
        link = phone_link.Link(lambda: True, Mock())
        for error in (
            outage(403),
            outage(502, retryable=False),
            outage(409, retryable=False),
            vsphone.PhoneError("identity"),
            services.ExternalError("key"),
        ):
            read = Mock(side_effect=error)
            with self.assertRaises(type(error)):
                link.read(read)
            read.assert_called_once()
        link.remember(defence(True))
        link.lost()
        with self.assertRaises(phone_link.Disconnected):
            link.can_play({**defence(False), "trump": "D"})
        self.sleep.assert_not_called()

    def test_repeated_loss_stops_in_a_bounded_time(self):
        trial = self.trial()
        clock = Mock(return_value=100.0)
        self.sleep.side_effect = lambda seconds: setattr(
            clock, "return_value", clock.return_value + seconds
        )

        def unavailable(*args, **kwargs):
            raise outage()

        trial.call.side_effect = unavailable
        with (
            patch("phone_link.time.monotonic", clock),
            self.assertRaises(phone_link.Disconnected),
        ):
            trial.frame()
        self.assertLessEqual(clock.return_value, 100 + phone_link.RECONNECT_SECONDS)
        self.assertTrue(
            all(c.args[0] == "phone/frame" for c in trial.call.call_args_list)
        )
        self.assertLessEqual(trial.call.call_count, 12)

    def test_gateway_failure_through_real_local_handler(self):
        trial = self.trial()
        trial.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        # Only the local HTTP stack runs. The provider and pad are disconnected.
        with (
            patch("services.vs_request") as upstream,
            patch("vsphone.time", wraps=time) as clock,
            ThreadingHTTPServer(("127.0.0.1", 0), app.handler(None, {})) as server,
            patch("farm_once.BASE", f"http://127.0.0.1:{server.server_port}"),
        ):
            clock.monotonic.side_effect = iter(range(100, 140))
            thread = threading.Thread(
                target=server.serve_forever, args=(0.03,), daemon=True
            )
            thread.start()
            try:
                with trial.open(once.BASE + "/", timeout=2) as page:
                    trial.token = re.search(
                        'name="trefa" content="(.+?)"', page.read().decode()
                    )[1]
                del trial.call
                upstream.return_value = [{"padCode": self.code, "cvmStatus": 100}]
                trial.ref = trial.call("phones")[0]["ref"]
                upstream.side_effect = [
                    services.TemporaryError("connection"),
                    services.ExternalError("key"),
                ]
                with self.assertRaises(HTTPError) as error:
                    trial.frame()
                self.assertEqual(error.exception.code, 502)
                self.assertTrue(trial.link.interrupted)
                self.assertEqual(
                    [x.args[0] for x in upstream.call_args_list],
                    ["userPadList", "getLongGenerateUrl", "getLongGenerateUrl"],
                )
                # If the last task result was consumed by the server before the
                # client saw it, the only recovery is another screen observation.
                self.assertTrue(
                    trial.call("phone/task", ref=trial.ref, reconcile=True)["uncertain"]
                )
                with self.assertRaises(HTTPError) as wrong:
                    trial.call("phone/task", ref="different", reconcile=True)
                self.assertEqual(wrong.exception.code, 409)
                self.assertEqual(phone_link.classify(wrong.exception), (False, False))
            finally:
                server.shutdown()
                thread.join(2)

    def test_permanent_rejection_and_temporary_provider_error(self):
        with (
            patch.dict(services.KEYS, VSPHONE_KEY="demo", VSPHONE_SECRET="demo"),
            patch("services.fetch", side_effect=['{"code":503}', '{"code":401}']),
        ):
            with self.assertRaises(services.TemporaryError):
                services.vs_request("userPadList")
            with self.assertRaises(services.ExternalError) as denied:
                services.vs_request("userPadList")
            self.assertNotIsInstance(denied.exception, services.TemporaryError)

    def test_disconnect_between_two_recovery_frames_cancels_the_decision(self):
        link = phone_link.Link(lambda: True, Mock())
        link.remember(defence(True))
        link.lost()
        self.assertTrue(link.can_play(defence(False)))
        link.lost()
        self.assertFalse(link.confirm(defence(False)))
        self.assertFalse(link.can_play(defence(True)))
        self.assertFalse(link.can_play({**defence(False), "uncertain": True}))
        self.assertTrue(link.can_play(defence(False)))
        self.assertFalse(link.confirm(defence(True)))
        self.assertTrue(link.interrupted)

    def test_controller_rejected_before_touch_allows_a_new_decision_on_same_cards(self):
        trial = self.trial()
        trial.frame_time = time.monotonic()
        trial.call.side_effect = [
            outage(409, retryable=True, not_sent=True),
            {"pending": True},
            {"pending": False, "done": True},
        ]
        g = defence(True)
        self.assertFalse(trial.send({"frame": 1, "game": g}, (204, 2104), "play"))
        self.assertFalse(trial.link.confirm(g))
        self.assertTrue(trial.link.can_play(g))
        self.assertTrue(trial.send({"frame": 3, "game": g}, (204, 2104), "play"))
        self.assertEqual(
            [
                x.kwargs["frame"]
                for x in trial.call.call_args_list
                if x.args[0] == "phone/action"
            ],
            [1, 3],
        )

    def test_inventory_failure_cannot_send_touch(self):
        request = Mock(
            side_effect=[
                [{"padCode": self.code, "cvmStatus": 100}],
                services.TemporaryError("offline"),
            ]
        )
        controller = vsphone.Controller(request, services.phones)
        ref = controller.inventory()[0]["ref"]
        controller.devices[ref]["seen"] -= 61
        with self.assertRaises(vsphone.BeforeDispatch):
            controller.handle("action", {"ref": ref, "action": "tap", "confirm": True})
        self.assertEqual(
            [x.args[0] for x in request.call_args_list], ["userPadList", "userPadList"]
        )

    def test_game_finished_during_outage_no_reentry_or_double_booking(self):
        port = self.automatic()
        port._capture = Mock(
            side_effect=[
                TimeoutError(),
                ({"frame": 1}, None, PROFILE),
                ({"frame": 2}, None, PROFILE),
            ]
        )
        port.tick()
        port.control.action.assert_not_called()
        self.assertEqual(self.db.phone(1)["job"], "")
        self.assertEqual(
            [r["delta"] for r in self.db.sql("SELECT * FROM games")], [-100]
        )

    def test_offline_monitor_recovers_without_guard_or_rematch(self):
        port = self.automatic()
        self.db.sql("UPDATE phones SET online=0")
        self.sleep.side_effect = lambda _: self.db.sql("UPDATE phones SET online=1")
        stop = threading.Event()
        port._capture = Mock(return_value=({"frame": 1}, None, READY))
        with (
            patch("live_phone.Port", return_value=port),
            patch.object(stop, "wait", side_effect=lambda _: stop.set()),
        ):
            live_phone.monitor(self.db, stop, 1, self.code)
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(port.phase, "return_balance")
        port.control.action.assert_not_called()

    def delayed(self, port):
        # Exercise the actual controller, including its independent 45 s expiry.
        port.control = vsphone.Controller(Mock(), services.phones)
        row = {"padCode": self.code, "taskId": 123, "taskStatus": 1}
        port.control.request.return_value = [row]
        port.s["frame"] = ("first", 1080, 2220, time.monotonic())
        port.s["preview"] = "old"
        g = defence(True)
        port._capture = Mock(return_value=({"frame": "first", "game": g}, None, g))
        port.tick()
        self.assertIn("task", port.s)
        self.assertEqual(port.s["preview"], "old")
        self.assertIn("в очереди", self.db.phone(1)["status"])
        self.assertTrue(port.link.interrupted)
        self.assertFalse(self.db.phone(1)["guard"])
        return row

    def test_slow_command_is_polled_until_late_ack_without_replay(self):
        port = self.automatic()
        self.db.set("farm", True)
        row = self.delayed(port)
        port.s["task"] = ({123}, time.monotonic() - 37)
        port.tick()
        self.assertIn("task", port.s)
        row["taskStatus"] = 3
        port.tick()
        self.assertNotIn("task", port.s)
        self.assertIsNone(port._recovery)
        self.assertTrue(self.db.config()["farm"])
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(len(self.db.sql("SELECT * FROM logs")), 2)
        self.assertFalse(self.db.notifications)
        self.assertEqual(
            [c.args[0] for c in port.control.request.call_args_list],
            ["simulateTouch"] + ["padTaskDetail"] * 5,
        )

    def test_expired_command_needs_two_new_frames_of_changed_position(self):
        port = self.automatic()
        row = self.delayed(port)
        port.s["task"] = ({123}, time.monotonic() - 46)
        port.tick()
        self.assertNotIn("task", port.s)
        self.assertTrue(port.link.interrupted)
        self.assertEqual(port.control.request.call_count, 4)
        port.control.last_action -= 4
        row["taskStatus"] = 3

        def capture():
            g = defence(False)
            port.s["frame"] = ("next", 1080, 2220, time.monotonic())
            return {"frame": "next", "game": g}, None, g

        port._capture = Mock(side_effect=capture)
        port.tick()
        self.assertEqual(port._capture.call_count, 2)
        self.assertFalse(port.link.interrupted)
        self.assertEqual(
            [c.args[0] for c in port.control.request.call_args_list][-2:],
            ["simulateTouch", "padTaskDetail"],
        )

    def test_long_read_outage_recovers_in_monitor_without_guard(self):
        port = self.automatic()
        port._capture = Mock(
            side_effect=[TimeoutError()] * 12
            + [({"frame": 1}, None, PROFILE), ({"frame": 2}, None, PROFILE)]
        )
        stop = threading.Event()

        def after_tick(_):
            self.assertFalse(self.db.phone(1)["guard"])
            if port._capture.call_count >= 14:
                stop.set()

        with patch.object(stop, "wait", side_effect=after_tick):
            live_phone._poll_phone(self.db, stop, 1, self.code, port)
        port.control.action.assert_not_called()
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": -100}])
        self.assertFalse(self.db.notifications)

    def test_expiry_after_profile_tap_settles_without_second_tap(self):
        port = self.automatic()
        port.phase = "return_balance"
        port.profile_sent = True
        port.s["task"] = ({123}, time.monotonic() - 46)
        port.control = vsphone.Controller(Mock(), services.phones)
        port._recover_connection()
        port._capture = Mock(return_value=({"frame": 1}, None, PROFILE))
        port.tick()
        self.assertEqual(port._capture.call_count, 2)
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": -100}])
        self.assertFalse(self.db.phone(1)["job"])
        port.control.request.assert_not_called()

    def test_hard_stop_cancels_pending_recovery(self):
        port = self.automatic()
        self.delayed(port)
        self.db.halt = True
        with self.assertRaises(live_phone.Check):
            port.tick()
        self.assertEqual(port.control.request.call_count, 4)

    def test_upstream_task_expiry_only_allows_observation(self):
        port = self.automatic()
        row = self.delayed(port)
        row["taskStatus"] = -4
        port.tick()
        self.assertNotIn("task", port.s)
        self.assertTrue(port.link.interrupted)
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(port.control.request.call_count, 5)

    def test_pending_command_does_not_hide_identity_failure(self):
        port = self.automatic()
        row = self.delayed(port)
        row["padCode"] = "different"
        with self.assertRaises(vsphone.PhoneError):
            port.tick()
        self.assertIn("task", port.s)

    def test_slow_take_observed_twice_continues_on_independent_fresh_turn(self):
        port = self.automatic()
        self.db.refresh.clear()
        row = self.delayed(port)
        self.assertFalse(self.db.refresh.is_set())
        self.assertEqual(port._observation.kind, "take")
        row["taskStatus"] = 2
        serial = iter(range(10))

        def capture():
            token = str(next(serial))
            game = defence(False)
            port.s["frame"] = (token, 1080, 2220, time.monotonic())
            return {"frame": token, "game": game}, None, game

        port._capture = Mock(side_effect=capture)
        port.tick()
        self.assertIn("task", port.s)
        port.control.last_action -= 4

        def request(method, body):
            if method == "simulateTouch":
                row["taskId"] = 456
                row["taskStatus"] = 3
            return [row]

        port.control.request.side_effect = request
        port.tick()
        self.assertNotIn("task", port.s)
        self.assertEqual(port._capture.call_count, 4)
        self.assertFalse(port.link.interrupted)
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertFalse(self.db.refresh.is_set())
        self.assertEqual(
            sum(
                call.args[0] == "simulateTouch"
                for call in port.control.request.call_args_list
            ),
            2,
        )
        self.assertIn(
            "двумя кадрами",
            self.db.sql("SELECT note FROM logs ORDER BY id DESC")[0]["note"],
        )

    def test_still_queued_or_missing_after_queue_cannot_be_forgotten(self):
        port = self.automatic()
        self.delayed(port)
        port._capture = Mock(
            side_effect=[({"frame": str(i)}, None, defence(False)) for i in range(4)]
        )
        port.tick()
        port.tick()
        port.control.request.return_value = []
        port.tick()
        port.tick()
        self.assertIn("task", port.s)
        self.assertEqual(
            sum(
                call.args[0] == "simulateTouch"
                for call in port.control.request.call_args_list
            ),
            1,
        )

    def test_no_proof_from_repeated_frame_epoch_change_or_wrong_cards(self):
        query = Mock(
            side_effect=[
                {"pending": True, "stage": "queued"},
                {"pending": True, "stage": "missing"},
                {"pending": True, "stage": "missing"},
            ]
        )
        with self.assertRaisesRegex(phone_link.AwaitingTask, "queued"):
            phone_link.Link(lambda: True, Mock()).wait_task(query, 0.65, defer=True)
        obs = phone_link.Observation("take", defence(True), (204, 2104), "running")
        after = defence(False)
        for game in [
            defence(True),
            {**after, "trump": "C"},
            {**after, "uncertain": True},
            {**after, "hand": after["hand"][:-1]},
        ]:
            self.assertFalse(obs.confirmed("running", "a", game, 0))
            self.assertFalse(obs.confirmed("running", "b", game, 0))
        self.assertFalse(obs.confirmed("running", "c", after, 0))
        self.assertFalse(obs.confirmed("running", "c", after, 0))
        self.assertFalse(obs.confirmed("running", "d", after, 1))
        self.assertTrue(obs.confirmed("running", "e", after, 1))

    def test_drag_must_cover_the_original_attack_with_the_selected_card(self):
        before = defence(False)
        obs = phone_link.Observation("drag", before, (155, 1730, 350, 890), "running")
        after = {
            **before,
            "hand": [c for c in before["hand"] if c != "TS"],
            "piles": [["8S", "TS"]],
            "action": "wait",
        }
        for pairs in [[["8S", None], ["TS", None]], [["8S", "QS"]]]:
            for idx in ("a", "b"):
                self.assertFalse(
                    obs.confirmed("running", idx, {**after, "piles": pairs}, 0)
                )
        self.assertFalse(obs.confirmed("running", "c", after, 0))
        self.assertTrue(obs.confirmed("running", "d", after, 0))

    def test_profile_effect_requires_matching_counters_and_new_read_to_settle(self):
        port = self.automatic()
        port.phase = "return_balance"
        port.profile_sent = False
        port.control = vsphone.Controller(Mock(), services.phones)
        port.control.request.return_value = [
            {"padCode": self.code, "taskId": 123, "taskStatus": 2}
        ]
        port.s["frame"] = ("1", 1080, 2220, time.monotonic())
        port._capture = Mock(
            side_effect=[
                ({"frame": str(i)}, None, g)
                for i, g in enumerate(
                    [
                        {"phase": "open"},
                        {"phase": "open"},
                        {**PROFILE, "credits": 4990},
                        PROFILE,
                        PROFILE,
                        PROFILE,
                        PROFILE,
                    ]
                )
            ]
        )
        with (
            patch("live_phone.vision.tab", return_value="open"),
            patch("live_phone.vision.ocr", return_value=[]),
            patch("live_phone.vision.profile_tab_visible", return_value=True),
        ):
            for _ in range(3):
                port.tick()
                self.assertIn("task", port.s)
            port.tick()
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": -100}])
        self.assertEqual(
            sum(
                call.args[0] == "simulateTouch"
                for call in port.control.request.call_args_list
            ),
            1,
        )
