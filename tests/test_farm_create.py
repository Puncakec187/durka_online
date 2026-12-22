"""Run the farm and delivery device loops with no game, account or network."""

import time
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

import farm_once
import live
import live_phone as lp
import live_turns as vision
import live_ui
import vsphone


def label(text, x, y):
    return {"s": text, "x": x, "y": y, "w": 76, "h": 36}


def setup(n=100, *, private=False, two=True, deck=True, create=True):
    im = Image.new("RGB", (1080, 2220), (62, 116, 155))
    for enabled, x, y in [
        (n == 100, 80, 335),
        (private, 144, 1791),
        (two, 122, 733),
        (deck, 296, 988),
        (True, 688, 1002),
    ]:
        if enabled:
            im.paste("white", (x - 22, y - 22, x + 22, y + 22))
    im.info["words"] = [
        label(vision.money_text(n), 785, 183),
        label("100", 25, 403),
        label("10М", 935, 403),
    ]
    if create:
        im.info["words"].append(label("Создать", 738, 1774))
    return im, {"phase": "setup"}


def profile(n=4683):
    return None, {"phase": "profile", "credits": n, "coins": 13}


def ready(n=100, name="Fox", *, phase="table"):
    im = Image.new("RGB", (1080, 2220))
    im.info["words"] = [label("Готов", 165, 2070)]
    if name:
        im.info["words"].append(label(name, 410, 116))
    if n:
        im.info["words"].append(label(str(n), 885, 32))
    return im, {"phase": phase, "action": "ready"}


def lobby():
    im = Image.new("RGB", (1080, 2220), "white")
    im.paste((225, 44, 55), (345, 2020, 478, 2169))
    im.info["words"] = [label("Профиль", 49, 2170)]
    return im, {"phase": "open"}


DEAL = (
    None,
    {
        "phase": "table",
        "action": "wait",
        "hand": ["8H", "7S"],
        "trump": "H",
        "piles": [],
        "uncertain": False,
    },
)


class FarmCreate(TestCase):
    def setUp(self):
        self.db = live.Live(":memory:")
        self.addCleanup(self.db.db.close)
        code = "PHONE0001"
        self.db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,seen,balance,coins,phase)
            VALUES(1,?,'…0001',1,1,?,4683,13,'profile')""",
            (live.identifier(code), live.now()),
        )
        self.db.refs[1] = code
        self.db.info["vs"] = live.now()
        self.db.set("farm", True)
        self.port = lp.Port(self.db, 1, code)
        self.port.control.action = Mock()
        self.port.control.task = Mock(return_value={"pending": False, "done": True})
        self.port._capture = Mock(side_effect=AssertionError("unexpected capture"))
        self.ocr = self.enterContext(
            patch("live_turns.ocr", side_effect=lambda im: im.info["words"])
        )
        self.rows = self.enterContext(
            patch(
                "live_turns.rows",
                side_effect=AssertionError("farm must not search tables"),
            )
        )
        self.enterContext(patch("live_phone.time.sleep"))
        self.seq = 0

    def tick(self, *frames):
        def capture():
            im, game = next(queue)
            self.seq += 1
            self.port.last = time.monotonic()
            return {"frame": self.seq, "game": game}, im, game

        queue = iter(frames)
        self.port._capture.side_effect = capture
        self.port.tick()
        self.assertIsNone(next(queue, None))

    def taps(self):
        data = [c.args[1] for c in self.port.control.action.call_args_list]
        return [lp.BACK if p["action"] == "back" else (p["x"], p["y"]) for p in data]

    def test_from_public_list_through_game_to_next_creation(self):
        self.tick(lobby(), lobby())
        self.tick(profile(), profile())
        self.tick(setup(), setup())
        self.assertEqual(self.taps(), [lp.PROFILE_TAB, lp.SETUP_TAB, lp.CREATE_TABLE])
        self.assertEqual(self.port.control.action.call_args.args[1]["frame"], 6)
        p = self.db.phone(1)
        self.assertEqual(
            (p["job"], p["baseline"], p["stake"], p["started"]),
            ("farm", 4683, 100, None),
        )
        self.tick(setup())  # old frame after dispatch
        self.tick(ready())
        self.tick(ready())
        self.assertEqual(self.port.phase, "await_deal")
        self.tick(DEAL)
        self.assertEqual(self.port.phase, "playing")
        self.tick(ready())  # rematch
        self.tick(ready())
        self.assertEqual(self.port.phase, "return_balance")
        self.tick(lobby(), lobby())
        self.tick(profile(4779), profile(4779))
        self.assertEqual(
            self.db.sql("SELECT delta,opponent FROM games"),
            [{"delta": 96, "opponent": "fox"}],
        )
        self.assertFalse(self.db.phone(1)["job"])
        self.tick(profile(4779))
        self.tick(setup(), setup())
        self.assertEqual(
            self.taps(),
            [
                lp.PROFILE_TAB,
                lp.SETUP_TAB,
                lp.CREATE_TABLE,
                lp.READY,
                lp.BACK,
                lp.PROFILE_TAB,
                lp.SETUP_TAB,
                lp.CREATE_TABLE,
            ],
        )
        self.rows.assert_not_called()

    def test_stale_balance_even_in_setup_returns_to_profile(self):
        self.db.sql("UPDATE phones SET seen=0")
        self.tick(setup(), setup())
        self.assertEqual(self.taps(), [lp.PROFILE_TAB])
        self.assertFalse(self.db.phone(1)["job"])

    def test_return_before_deal_after_ready_never_books_a_draw(self):
        self.tick(setup(), setup())
        self.tick(ready())
        self.db.set("farm", False)
        self.tick(lobby(), lobby())
        self.assertEqual(self.port.phase, "verify_deal")
        self.tick(lobby())  # A delayed screenshot must not generate a second tap.
        self.tick(profile(), profile())
        self.tick(profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY, lp.PROFILE_TAB])
        p = self.db.phone(1)
        self.assertEqual(
            (p["job"], p["started"], p["stake"], p["baseline"], p["guard"]),
            ("", None, 0, None, 0),
        )
        self.assertEqual(self.db.stats(0)["games"], 0)
        self.assertIn("баланс не изменился", p["status"])
        self.assertIsNone(self.port.match)

    def test_empty_tables_back_off_until_a_real_deal(self):
        self.tick(setup(), setup())
        self.tick(ready())
        self.tick(lobby(), lobby())
        self.tick(profile(), profile())
        self.tick(profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY, lp.PROFILE_TAB])
        self.assertGreater(self.port.retry_after, live.now())
        self.port.retry_after = live.now() - 1
        self.tick(profile())
        self.assertEqual(self.taps()[-1], lp.SETUP_TAB)
        self.tick(setup(), setup())
        self.tick(ready())
        self.tick(profile(), profile())
        self.assertEqual(self.db.phone(1)["guard"], 0)
        self.assertIn("повтор через 10 с", self.db.phone(1)["status"])
        self.assertFalse(self.db.phone(1)["job"])
        self.tick(profile())
        self.assertEqual(self.taps().count(lp.CREATE_TABLE), 2)
        self.assertEqual(self.db.stats(0)["games"], 0)
        for delay in (20, 40, 60, 60):
            self.port.retry_after = 0
            self.tick(setup(), setup())
            self.tick(profile(), profile())
            self.assertIn(f"повтор через {delay} с", self.db.phone(1)["status"])
            self.assertFalse(self.db.phone(1)["guard"])
        self.assertFalse(self.db.notifications)
        self.assertEqual(self.db.stats(0)["games"], 0)
        self.port.retry_after = 0
        self.tick(setup(), setup())
        self.tick(ready())
        self.tick(DEAL)
        self.tick(profile(4779), profile(4779))
        self.assertEqual(self.port.unplayed, 0)
        self.assertEqual(self.db.stats(0)["games"], 1)

    def test_new_hand_during_lobby_check_cancels_exit(self):
        self.tick(setup(), setup())
        self.tick(ready())
        self.db.sql("UPDATE phones SET started=started-60")
        self.port.match = None
        self.tick(lobby(), DEAL)
        self.assertEqual(self.port.phase, "await_deal")
        self.tick(DEAL)
        self.assertTrue(self.port.saw_hand)
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])
        self.tick(ready())
        self.tick(profile(), profile())
        self.assertEqual(self.port.phase, "link_check")
        self.assertEqual(self.db.stats(0)["games"], 0)
        self.tick(profile(4779), profile(4779))
        self.assertEqual(self.db.stats(0)["games"], 1)
        self.assertEqual(self.db.stats(0)["total"], 96)

    def test_unseen_deal_changed_balance_requires_review(self):
        self.tick(setup(), setup())
        self.tick(ready())
        self.tick(lobby(), lobby())
        self.tick(profile(4583), profile())
        self.assertEqual(self.db.phone(1)["job"], "farm")
        self.tick(profile(4583), profile(4583))
        self.assertEqual(self.port.phase, "link_check")
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(self.db.stats(0)["games"], 0)
        self.assertEqual(self.db.phone(1)["baseline"], 4683)
        self.assertEqual(self.taps().count(lp.CREATE_TABLE), 1)

    def test_cancel_before_ready_ignores_stale_setup(self):
        self.tick(setup(), setup())
        self.tick(setup())
        self.tick(lobby(), lobby())
        self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB])
        self.assertEqual(self.db.stats(0)["games"], 0)

    def test_setup_after_ready_checks_two_frames(self):
        self.tick(setup(), setup())
        self.tick(ready())
        self.tick(setup(), DEAL)
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])
        self.tick(setup(), setup())
        self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY, lp.PROFILE_TAB])
        self.assertEqual(self.db.stats(0)["games"], 0)

    def test_old_balance_or_replaced_job_cannot_release_phone(self):
        self.tick(setup(), setup())
        self.tick(ready())
        p = self.db.phone(1)
        for update in (
            "seen=0",
            "balance=4583",
            "oid='TEST'",
            "guard=1",
            "started=started+5",
            "job='delivery'",
        ):
            with self.subTest(update=update):
                self.db.sql(
                    "UPDATE phones SET phase='profile',seen=?,balance=4683,oid='',guard=0,started=?,job='farm'",
                    (live.now(), p["started"]),
                )
                self.db.sql("UPDATE phones SET " + update)
                self.assertFalse(live.clear_unplayed(self.db.db, p, ""))

    def test_requires_matching_public_setup_and_price(self):
        for opts in (
            {"private": True},
            {"two": False},
            {"deck": False},
            {"create": False},
        ):
            self.tick(setup(**opts))
        self.tick(setup(), setup(250))
        self.tick(setup(), ready())
        self.assertEqual(self.taps(), [])
        self.assertFalse(self.db.phone(1)["job"])
        im, g = setup(250)
        im.info["words"][0]["s"] = "100"
        self.assertIsNone(vision.public_stake(im, g, im.info["words"]))

    def test_minimum_and_range_never_escape_the_limits(self):
        self.tick(setup(250), setup(250))
        self.assertEqual(self.taps(), [(80, 335)])
        self.tick(setup(250), setup(250))
        self.assertEqual(self.taps(), [(80, 335)])
        self.tick(setup(), setup())
        self.assertEqual(self.taps(), [(80, 335), lp.CREATE_TABLE])
        self.assertEqual(self.db.phone(1)["stake"], 100)

    def test_higher_setting_requires_two_new_reads_after_slider(self):
        self.db.set("low", 250)
        self.db.set("high", 500)
        self.tick(setup(), setup())
        self.assertEqual(
            self.taps(), [vision.stake_point(setup()[0].info["words"], 250)]
        )
        self.assertFalse(self.db.phone(1)["job"])
        self.tick(setup(500), setup(500))
        self.assertEqual(self.db.phone(1)["stake"], 500)
        self.assertEqual(self.taps()[-1], lp.CREATE_TABLE)

    def test_reserve_and_waiting_order_have_priority(self):
        self.db.set("reserve", 4600)
        self.tick(profile())
        self.tick(setup())
        self.db.set("reserve", 0)
        with (
            patch.object(self.db, "waiting_for", return_value=True),
            patch.object(self.db, "allocate") as allocate,
        ):
            self.tick(profile(), profile())
            allocate.assert_called_once()
            self.tick(setup(), setup())
        self.assertEqual(self.taps(), [lp.PROFILE_TAB])

    def test_hands_off_unclaimed_game_and_paused_phone(self):
        self.tick(ready())
        self.db.set("farm", False)
        self.tick(lobby())
        self.tick(setup())
        self.assertEqual(self.taps(), [])

    def test_race_stop_between_setup_reads(self):
        def stop(im):
            if self.seq == 2:
                self.db.set("farm", False)
            return im.info["words"]

        self.ocr.side_effect = stop
        self.tick(setup(), setup())
        self.assertEqual(self.taps(), [])
        self.assertFalse(self.db.phone(1)["job"])

    def test_disable_before_ready(self):
        self.tick(setup(), setup())
        self.db.set("farm", False)
        self.tick(ready())
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertIsNone(self.db.phone(1)["started"])
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertFalse(self.db.notifications)
        self.db.set("farm", True)
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])

    def test_pause_while_create_is_pending_keeps_reservation_until_verified_exit(self):
        self.port.control.task.side_effect = [{"pending": True}] * 4 + [
            {"done": True},
            {"done": True},
        ]
        self.tick(setup(), setup())
        self.db.set("farm", False)
        self.tick()
        self.tick(lobby())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.port._check_create_at = time.monotonic() - 1
        self.tick(lobby(), lobby())
        self.tick(profile(), profile(4583))
        self.assertEqual(self.db.phone(1)["job"], "farm")
        self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB])
        self.assertFalse(self.db.phone(1)["job"])
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertFalse(self.db.config()["farm"])
        self.assertFalse(self.db.notifications)
        self.assertEqual(self.db.stats(0)["games"], 0)

    def test_pause_does_not_release_changed_balance_or_replaced_claim(self):
        self.tick(setup(), setup())
        self.db.set("farm", False)
        with self.assertRaisesRegex(lp.Check, "баланс изменился"):
            self.tick(profile(4583), profile(4583))
        self.db.sql("UPDATE phones SET changed=changed+1")
        with self.assertRaisesRegex(lp.Check, "задание"):
            self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertEqual(self.db.phone(1)["job"], "farm")

    def test_preflight_soft_pause_sends_nothing_and_rolls_back_unsent_create(self):
        original = self.port.act

        def pause(*args):
            self.db.set("farm", False)
            return original(*args)

        with patch.object(self.port, "act", side_effect=pause):
            self.tick(setup(), setup())
        self.assertEqual(self.taps(), [])
        self.assertFalse(self.db.phone(1)["job"])
        self.assertFalse(self.db.phone(1)["stake"])
        self.db.set("farm", True)
        self.tick(setup(), setup())
        with patch.object(self.port, "act", side_effect=pause):
            self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertIsNone(self.db.phone(1)["started"])
        self.tick(profile(), profile())
        self.assertFalse(self.db.phone(1)["job"])

    def test_paused_inventory_drop_during_lobby_check_retries_only_profile(self):
        self.tick(setup(), setup())
        self.db.set("farm", False)
        original = self.port.act

        def drop(*args):
            self.db.sql("UPDATE phones SET online=0")
            return original(*args)

        with patch.object(self.port, "act", side_effect=drop):
            self.tick(lobby(), lobby())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertTrue(self.port._profile_retry)
        self.db.sql("UPDATE phones SET online=1")
        self.port._profile_retry = 0.001
        self.tick(lobby(), lobby())
        self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB])
        self.assertFalse(self.db.phone(1)["job"])

    def test_parallel_reservations_release_only_the_phone_that_left(self):
        phone1 = self.port
        self.tick(setup(), setup())
        code = "PHONE0004"
        self.db.refs[4] = code
        self.db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,seen,balance,coins,phase)
            VALUES(4,?,'…0004',1,1,?,4683,13,'profile')""",
            (live.identifier(code), live.now()),
        )
        self.port = lp.Port(self.db, 4, code)
        self.port.control.action = Mock()
        self.port.control.task = Mock(return_value={"done": True})
        self.port._capture = Mock()
        self.tick(setup())
        self.assertEqual(self.taps(), [])
        self.db.set("high", 250)
        self.tick(setup(250), setup(250))
        self.db.set("farm", False)
        self.port._capture.side_effect = TimeoutError
        self.port.tick()
        self.tick(ready())
        self.tick(profile(), profile())
        self.assertFalse(self.db.phone(4)["guard"] or self.db.phone(4)["job"])
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertEqual(self.db.phone(1)["job"], "farm")
        self.port = phone1
        self.tick(ready())
        self.db.set("farm", True)
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])
        self.assertFalse(self.db.notifications)

    def test_soft_pause_finishes_game_without_creating_another(self):
        self.tick(setup(), setup())
        self.tick(ready(phase="unknown"))
        self.db.set("farm", False)
        self.tick(DEAL)
        self.tick(ready())
        self.tick(lobby(), lobby())
        self.tick(profile(4583), profile(4583))
        self.tick(profile(4583))
        self.assertEqual(
            self.taps(), [lp.CREATE_TABLE, lp.READY, lp.BACK, lp.PROFILE_TAB]
        )
        self.assertEqual(self.db.stats(0)["lost"], -100)

    def test_cropped_block_and_missing_name_leave_without_ready(self):
        self.db.block("Player123456", "ты")
        for name in ("Player…", "Player . . .", "Player", ""):
            self.port.retry_after = 0
            self.tick(setup(), setup())
            im, g = ready(name=name)
            im.paste("red", (60, 2060, 300, 2140))
            for _ in range(2 if name else 3):
                self.tick((im, g))
            self.assertEqual(self.taps()[-2:], [lp.CREATE_TABLE, lp.BACK])
            self.tick(lobby(), lobby())
            self.tick(profile(), profile())
        self.assertFalse(self.db.one("SELECT 1 FROM games"))

    def test_own_nick_and_telegram_prefix(self):
        self.db.sql("INSERT INTO phones(id,key,suffix,nick) VALUES(9,'tmp','…0999','TestPlayer')")
        self.assertEqual(self.db.exclusion(1, "Test…"), "own")
        self.assertFalse(self.db.exclusion(9, "TestPlayer"))
        panel = live_ui.Panel(self.db)
        panel.input = (["edit", "block"], live.now()+60)
        panel.set_text("Fox…")
        self.assertEqual(self.db.exclusion(1, "Fox1234"), "blocked")
        self.assertFalse(self.db.exclusion(1, "RedFox"))

    def test_blocked_unreadable_or_wrong_stake_never_ready(self):
        self.db.block("fOx", "ты")
        self.tick(setup(), setup())
        self.tick(ready(name=""))
        self.tick(ready())
        self.tick(ready())
        self.assertFalse(self.db.phone(1)["guard"])
        with self.assertRaises(lp.Check):
            self.tick(ready(n=250, name="Other"))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])

    def test_skip_repeated_exclusions_without_guard_or_fake_games(self):
        self.db.block("fox", "ты")
        for _ in range(2):
            self.port.retry_after = 0
            self.tick(setup(), setup())
            im, g = ready()
            im.paste("red", (60, 2060, 300, 2140))
            self.tick((im, g))
            self.assertEqual(self.taps()[-1], lp.CREATE_TABLE)
            self.tick((im, g))
            self.tick((im, g))
            self.assertEqual(self.taps()[-1], lp.BACK)
            self.tick(lobby(), lobby())
            self.tick(profile(), profile())
            p = self.db.phone(1)
            self.assertFalse(p["guard"] or p["job"] or p["started"])
            self.assertTrue(p["enabled"] and self.db.config()["farm"])
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.BACK, lp.PROFILE_TAB] * 2)
        self.assertFalse(self.db.one("SELECT 1 FROM games"))
        self.port.retry_after = 0
        self.tick(setup(), setup())
        self.tick(ready(name="Other"))
        self.assertEqual(self.taps()[-1], lp.READY)

    def test_excluded_player_leaves_before_second_frame(self):
        self.db.block("Fox", "ты")
        self.tick(setup(), setup())
        im, g = ready()
        im.paste("red", (60, 2060, 300, 2140))
        self.tick((im, g))
        self.tick(ready(name="Other"))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])

    def test_excluded_replacement_still_requires_unchanged_balance(self):
        self.db.block("Fox", "ты")
        self.tick(setup(), setup())
        self.tick(ready(name="Other"))
        im, g = ready()
        im.paste("red", (60, 2060, 300, 2140))
        self.tick((im, g))
        self.tick((im, g))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY, lp.BACK])
        with self.assertRaises(lp.Check):
            self.tick(profile(4583), profile(4583))

    def test_temporary_preview_loss_before_deal_keeps_same_table(self):
        self.tick(setup(), setup())
        self.port._capture.side_effect = TimeoutError
        self.port.tick()
        self.assertEqual(self.port._capture.call_count, 5)
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])

    def test_only_one_profile_retry_on_two_verified_lobby_frames(self):
        self.tick(setup(), setup())
        self.tick(ready())
        self.tick(DEAL)
        self.tick(ready())
        self.port.control.action.side_effect = TimeoutError
        self.tick(lobby(), lobby())
        self.tick(lobby())
        self.assertEqual(self.taps().count(lp.PROFILE_TAB), 1)
        self.port._profile_retry = 0.001
        self.tick(lobby(), ready())
        self.assertEqual(self.taps().count(lp.PROFILE_TAB), 1)
        self.tick(lobby(), lobby())
        self.tick(lobby())
        self.assertEqual(
            self.taps(),
            [lp.CREATE_TABLE, lp.READY, lp.BACK, lp.PROFILE_TAB, lp.PROFILE_TAB],
        )
        self.tick(profile(4583), profile(4583))
        self.assertEqual(self.db.stats(0)["lost"], -100)

    def test_lost_create_ack_does_not_repeat(self):
        self.port.control.action.side_effect = TimeoutError
        self.tick(setup(), setup())
        self.port.control.action.side_effect = None
        self.tick(setup())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertEqual(self.db.phone(1)["job"], "farm")
        self.assertIsNone(self.db.phone(1)["started"])
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])
        self.assertFalse(self.db.phone(1)["guard"])

    def test_setup_tab_slow_ack_does_not_block_phone_or_repeat_tap(self):
        task = self.port.control.task
        task.side_effect = [{"pending": True}] * 13 + [
            {"pending": False, "done": True},
            {"pending": False, "done": True},
        ]
        self.tick(profile())
        for _ in range(10):
            self.tick()
        self.assertEqual(self.taps(), [lp.SETUP_TAB])
        self.assertFalse(self.db.phone(1)["guard"])
        self.tick(setup(), setup())
        self.assertEqual(self.taps(), [lp.SETUP_TAB, lp.CREATE_TABLE])
        self.assertFalse(self.db.notifications)
        self.assertEqual(len(self.db.sql("SELECT * FROM logs")), 2)

    def test_pending_create_is_owned_until_same_task_completes(self):
        calls = []

        def request(method, body):
            calls.append(method)
            row = {"padCode": self.port.code, "taskId": 721, "taskStatus": 2}
            if method == "simulateTouch":
                return [row]
            self.assertEqual(method, "padTaskDetail")
            self.assertEqual(body, {"taskIds": [721]})
            n = calls.count(method)
            if n == 1:
                raise TimeoutError
            if n < 8:
                return []
            if n >= 14:
                row["taskStatus"] = 3
            return [row]

        self.port.control = vsphone.Controller(request, Mock())
        self.port.s["frame"] = (2, 1080, 2220, time.monotonic())
        self.tick(setup(), setup())
        self.assertIn("task", self.port.s)
        self.db.sql("UPDATE phones SET online=0")
        self.tick()
        self.assertEqual(len(calls), 4)
        self.db.sql("UPDATE phones SET online=1")
        for _ in range(10):
            self.tick()
        self.assertEqual(calls.count("simulateTouch"), 1)
        self.assertIn("task", self.port.s)
        self.tick(setup())
        self.assertNotIn("task", self.port.s)
        self.assertEqual(calls.count("simulateTouch"), 1)
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(self.db.phone(1)["stake"], 100)
        self.port.control.last_action -= 3
        self.port.s["frame"] = (4, 1080, 2220, time.monotonic())
        self.tick(ready())
        self.assertEqual(calls.count("simulateTouch"), 2)
        self.assertEqual(self.port.phase, "await_deal")

    def test_expired_create_checks_balance_no_new_create(self):
        self.port.control.task.side_effect = [{"pending": True}] * 3 + [
            {"pending": False, "expired": True, "done": False},
            {"pending": False, "done": True},
        ]
        self.tick(setup(), setup())
        self.tick(setup())
        self.tick(profile(), profile())
        self.assertEqual(self.db.phone(1)["job"], "farm")
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.port._check_create_at = time.monotonic() - 1
        self.tick(setup(), setup())
        self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB])
        self.assertFalse(self.db.phone(1)["job"])
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertEqual(self.db.stats(0)["games"], 0)

    def test_setup_tab_lost_ack_recaptures_before_next_action(self):
        self.port.control.action.side_effect = TimeoutError
        self.tick(profile())
        self.port.control.action.side_effect = None
        self.tick()
        self.tick()
        self.assertEqual(self.taps(), [lp.SETUP_TAB])
        self.port._setup_retry_at = 0
        self.tick(setup(), setup())
        self.assertEqual(self.taps(), [lp.SETUP_TAB, lp.CREATE_TABLE])

    def test_ambiguous_exit_before_deal_rechecks_profile_button_only_once(self):
        self.tick(setup(), setup())
        self.port.control.action.side_effect = TimeoutError
        self.tick(lobby(), lobby())
        self.tick(lobby())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB])
        self.port._profile_retry = 0.001
        self.tick(lobby(), lobby())
        self.tick(lobby())
        self.tick(profile(), profile())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB, lp.PROFILE_TAB])
        self.assertFalse(self.db.phone(1)["guard"])

    def test_late_setup_ack_rechecks_stake_and_honours_pause(self):
        self.port.control.task.side_effect = [{"pending": True}] * 3 + [
            {"pending": False, "done": True},
            {"pending": False, "done": True},
        ]
        self.tick(profile())
        self.db.set("farm", False)
        self.tick(setup())
        self.assertEqual(self.taps(), [lp.SETUP_TAB])
        self.db.set("farm", True)
        self.tick(setup(250), setup(250))
        self.assertNotIn(lp.CREATE_TABLE, self.taps())
        self.assertFalse(self.db.phone(1)["job"])

    def test_setup_recovery_rejects_replaced_reservation(self):
        self.port.control.task.return_value = {"pending": True}
        self.tick(setup(), setup())
        self.db.sql("UPDATE phones SET changed=changed+1")
        with self.assertRaises(lp.Check):
            self.tick()
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertEqual(self.port.control.task.call_count, 3)

    def test_permanent_command_failure_is_not_an_outage(self):
        self.port.control.task.return_value = {
            "pending": False,
            "done": False,
            "rejected": True,
        }
        with self.assertRaisesRegex(lp.Check, "не выполнил"):
            self.tick(setup(), setup())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])

    def test_no_ready_during_an_animation_or_rematch(self):
        self.tick(setup(), setup())
        im, game = ready()
        self.tick((im, {**game, "hand": ["6H"]}))
        im.info["words"].append(label("Реванш", 260, 1080))
        with self.assertRaises(lp.Check):
            self.tick((im, game))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])

    def test_slow_matching_cannot_recreate_or_press_ready_after_timeout(self):
        self.tick(setup(), setup())
        self.port.deadline = live.now() - 1
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.tick(lobby(), lobby())
        self.tick(profile(), profile())
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertFalse(self.db.phone(1)["job"])
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.PROFILE_TAB])

    def test_changed_reserve_before_ready_blocks_play(self):
        self.tick(setup(), setup())
        self.db.set("reserve", 4600)
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.tick(profile(), profile())
        self.assertFalse(self.db.phone(1)["guard"])
        self.assertFalse(self.db.phone(1)["job"])
        self.assertEqual(self.db.stats(0)["games"], 0)

    def test_missing_maximum_never_guesses_a_higher_slider_value(self):
        self.db.set("low", 500)
        self.db.set("high", 500)
        im, g = setup()
        im.info["words"] = [w for w in im.info["words"] if w["x"] < 900]
        self.tick((im, g), (im, g))
        self.assertEqual(self.taps(), [])
        self.assertFalse(self.db.phone(1)["job"])

    def test_ready_after_occupant_changes_before_deal(self):
        self.tick(setup(), setup())
        self.tick(ready(name=""))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.tick(ready())
        self.tick(ready(name="Visitor"))
        new = ready(name="Next")
        new[0].info["words"].append(label("Готов", 430, 250))
        self.tick(new)
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])
        self.tick(new)
        self.tick(new)
        self.assertEqual(self.db.phone(1)["opponent"], "Next")
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY, lp.READY])

    def test_ready_with_missing_nickname_and_split_button(self):
        self.tick(setup(), setup())
        im, game = ready(name="", phase="unknown")
        im.info["words"] = [
            label("Го", 105, 2070),
            label("тов", 200, 2070),
            label("100", 885, 32),
            label("Готов!", 440, 220),
        ]
        for _ in range(4):
            self.tick((im, game))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])

    def test_ready_when_same_opponent_becomes_ready(self):
        self.tick(setup(), setup())
        self.tick(ready())
        im, game = ready()
        im.info["words"].append(label("Готов", 430, 250))
        for _ in range(4):
            self.tick((im, game))
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY, lp.READY])

    def test_ready_waits_for_status_when_inventory_expires_before_dispatch(self):
        self.tick(setup(), setup())
        original = self.port._online

        def offline():
            self.db.sql("UPDATE phones SET online=0")
            return original()

        with patch.object(self.port, "_online", side_effect=offline):
            self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE])
        self.assertEqual(self.port.phase, "farm_waiting")
        self.assertIsNone(self.db.phone(1)["started"])
        self.assertFalse(self.db.phone(1)["guard"])
        self.db.sql("UPDATE phones SET online=1")
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])

    def test_no_duplicate_after_lost_ready_ack(self):
        self.tick(setup(), setup())
        self.port.control.action.side_effect = TimeoutError
        self.tick(ready())
        self.port.control.action.side_effect = None
        self.tick(ready())
        self.assertEqual(self.taps(), [lp.CREATE_TABLE, lp.READY])
        self.assertTrue(self.db.phone(1)["started"])

    def test_private_orders_still_use_private_tab(self):
        self.db.set("delivery", True)
        self.db.sql("UPDATE phones SET job='delivery',oid='TEST',stake=100")
        self.db.sql(
            "INSERT INTO orders (oid,phone,mode,stage,state) VALUES ('TEST',1,'private','play','paid')"
        )
        with patch.object(self.db, "can_contact", return_value=True):
            self.tick(profile())
            self.rows.side_effect = None
            self.rows.return_value = []
            self.tick((None, {"phase": "private"}))
            self.rows.assert_called_once_with(None, "private")
        self.assertEqual(self.taps(), [(674, 2094)])
        with self.assertRaises(lp.Check):
            self.port.select({}, None, "farm")

    def test_trial_remains_limited_to_100(self):
        for n in vision.STAKES:
            im, g = setup(n)
            self.assertEqual(vision.public_stake(im, g, im.info["words"]), n)
            self.assertEqual(farm_once.setup_ok(im, g, im.info["words"]), n == 100)

    def test_menu_describes_own_table_and_stop_clears_search(self):
        panel = live_ui.Panel(self.db)
        self.db.sql("UPDATE phones SET status='Поиск подходящего стола'")
        body, _, rich = panel.change("switch.farm")
        for msg in (body, rich):
            self.assertIn("Свой открытый стол", msg)
        self.assertNotIn("Поиск", self.db.phone(1)["status"])
        self.assertIn("создавать открытые столы", panel.change("switch.farm")[0])
