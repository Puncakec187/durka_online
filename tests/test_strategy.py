"""On-device decisions, public card history and a deterministic offline comparison."""

from unittest import TestCase
from unittest.mock import patch

import live
import live_turns as turns
import live_ui
import strategy
import strategy_eval
import table_view


def view(hand, piles, action, empty=False):
    return {
        "phase": "table",
        "hand": hand,
        "piles": piles,
        "action": action,
        "trump": "C",
        "centers": {c: [100 + 120 * i, 1750] for i, c in enumerate(hand)},
        "uncertain": False,
        "targets": {a: [520, 920] for a, _ in piles},
        "stock_empty": empty,
        "moves": [],
        "button": [204, 2104],
        "throw_target": [800, 960],
    }


class Strategy(TestCase):
    def test_tilted_queen_jack_and_eight(self):
        # Numeric features of the actual phone's tilted Cyrillic Д, В and 8.
        queen = [
            0.28,
            0.45,
            0.48,
            0.82,
            0.40,
            0.48,
            1.0,
            0.40,
            0.51,
            1.0,
            0.43,
            0.52,
            1.0,
            0.58,
            0.49,
            0.75,
            -0.03,
            0.04,
        ]
        jack = [
            0.27,
            0.59,
            0.47,
            0.75,
            0.56,
            0.52,
            1.0,
            0.67,
            0.48,
            0.83,
            0.58,
            0.51,
            1.0,
            0.66,
            0.49,
            0.81,
            0.12,
            0.052,
        ]
        eight = [
            0.25,
            0.53,
            0.47,
            0.81,
            0.43,
            0.52,
            1.0,
            0.63,
            0.49,
            0.81,
            0.53,
            0.50,
            1.0,
            0.61,
            0.51,
            0.88,
            0.16,
            0.11,
        ]
        for expected, f in (("Q", queen), ("J", jack), ("8", eight)):
            self.assertEqual(table_view._rank(f, False), expected)

    def test_partial_cover_prefers_same_suit_then_lowest_legal_trump(self):
        g = view(["?S", "AS", "TD", "TC", "KC", "AC"], [["6D", None]], "take")
        g.update(uncertain=True, cover_only=True)
        del g["centers"]["?S"]
        self.assertEqual(turns.turn(g), (340, 1750, 520, 920))
        same_suit_gap = {**g, "hand": ["?D", *g["hand"][1:]]}
        self.assertEqual(turns.turn(same_suit_gap), (340, 1750, 520, 920))
        trump_only = {**g, "piles": [["6H", None]], "targets": {"6H": [520, 920]}}
        self.assertEqual(turns.turn(trump_only), (460, 1750, 520, 920))
        one_visible = {**g, "hand": ["?S", "TC"], "centers": {"TC": [50, 1700]}}
        self.assertEqual(turns.turn(one_visible), (50, 1700, 520, 920))
        for edits in [
            {"cover_only": False},
            {"action": "pass"},
            {"action": "lead"},
            {"targets": {}},
            {"trump": "?"},
            {"piles": [["?D", None]]},
            {"hand": ["?S", "??", *g["hand"][2:]]},
            {"piles": [["6D", None], ["7H", None]]},
            {"hand": ["?S", "6H"], "centers": {"6H": [50, 1700]}},
        ]:
            self.assertIsNone(turns.turn({**g, **edits}), edits)

    @patch("builtins.print")
    def test_trial_waits_for_confirmed_partial_defence(self, _print):
        from unittest.mock import Mock

        import farm_once

        g = view(["?S", "AS", "TD", "TC", "KC", "AC"], [["6D", None]], "take")
        g.update(uncertain=True, cover_only=True)
        del g["centers"]["?S"]
        for changed in (False, True):
            trial = object.__new__(farm_once.SingleGame)
            trial.started = farm_once.now()
            trial.dealt = True
            trial.verify = Mock()
            trial.send = Mock()
            trial.nframes = trial.actions = 0
            other = {**g, "cover_only": not changed}
            trial.frame = Mock(
                side_effect=[
                    ({"game": g}, None),
                    ({"game": other}, None),
                    ({"game": {"phase": "profile"}}, None),
                ]
            )
            with patch("farm_once.landmarks", return_value=(True, "take", None)):
                trial.loop()
            if changed:
                trial.send.assert_not_called()
            else:
                trial.send.assert_called_once_with(
                    {"game": other}, (340, 1750, 520, 920), "play"
                )

    def test_lead_pair_and_conserve_trump(self):
        state = view(["6S", "8D", "8H", "6C"], [], "lead")
        self.assertEqual(turns.turn(state), (220, 1750, 540, 960))
        self.assertIsNone(turns.turn({**state, "uncertain": True}))
        self.assertIsNone(turns.turn({**state, "piles": [["9D", None]]}))
        self.assertIsNone(turns.turn({**state, "hand": ["6S", "??"]}))

    def test_trump_timing(self):
        g = view(["6D", "8C"], [["8S", "QS"]], "done")
        self.assertEqual(turns.turn(g), (204, 2104))
        end = {**g, "stock_empty": True}
        self.assertEqual(turns.turn(end), (220, 1750, 800, 960))
        self.assertIsNone(turns.confirm_throw(g, turns.turn(g), end))
        spare = view(["8C", "9C", "KC"], [["8S", "QS"]], "done")
        self.assertEqual(turns.turn(spare), (100, 1750, 800, 960))
        self.assertEqual(turns.turn({**spare, "action": "pass"}), (204, 2104))

    def test_memory_tracks_confirmed_discard_and_corrects(self):
        memory = strategy.TableMemory()
        memory.observe(view(["8D"], [["9H", "JH"]], "done"))
        self.assertFalse(memory.out)
        memory.observe(view(["8D"], [["6S", None]], "take"))
        self.assertEqual(memory.out, {"9H", "JH"})
        memory.observe(view(["8D", "9H"], [["6S", None]], "take"))
        self.assertEqual(memory.out, {"JH"})
        memory.observe({"phase": "table", "action": "ready"})
        self.assertFalse(memory.out)

    def test_pickups_and_partial_frames_are_not_discards(self):
        memory = strategy.TableMemory()
        memory.observe(view(["9D"], [["9S", "TS"]], "done"))
        memory.observe(view(["9D"], [["9S", "TS"], ["9H", None]], "pass"))
        memory.observe(view(["9D"], [], "lead"))
        memory.observe({**view(["9D"], [["6H", "7H"]], "done"), "uncertain": True})
        memory.observe(view(["9D"], [["TH", None]], "take"))
        self.assertFalse(memory.out)

    def test_endgame_avoids_giving_the_other_player_a_matching_six(self):
        state = view(["6D", "9H"], [], "lead", True)
        state["discarded"] = tuple(
            strategy.PACK.difference(state["hand"], ["7S", "6C"])
        )
        self.assertEqual(turns.turn(state), (220, 1750, 540, 960))
        self.assertEqual(turns.turn({**state, "discarded": ()}), (100, 1750, 540, 960))
        self.assertEqual(
            turns.turn({**state, "stock_empty": False}), (100, 1750, 540, 960)
        )

    def test_prefer_low_trump_against_queen_then_cover_trump_queen(self):
        # Replay the last phone position. Spending AC first exposes QC.
        hand = ["TS", "KS", "AS", "8D", "9C", "AC"]
        state = view(hand, [["QD", None]], "take", True)
        state["discarded"] = tuple(
            strategy.PACK.difference(hand, ["QD", "6D", "JC", "KC", "QC", "TC"])
        )
        self.assertEqual(turns.turn(state), (580, 1750, 520, 920))
        next_state = view(
            [c for c in hand if c != "9C"], [["QD", "9C"], ["QC", None]], "take", True
        )
        next_state["discarded"] = state["discarded"]
        self.assertEqual(turns.turn(next_state), (580, 1750, 520, 920))

    def test_known_pickup_influences_defence_until_seen_again(self):
        memory = strategy.TableMemory()
        hand = ["8D", "JD", "6S"]
        memory.observe(view(hand, [["8C", None]], "pass"))
        memory.observe({**view(hand, [], "lead"), "uncertain": True})
        self.assertFalse(memory.known)
        memory.observe(view(hand, [], "lead"))
        state = view(hand, [["7D", None]], "take")
        self.assertEqual(turns.turn(state), (100, 1750, 520, 920))
        memory.observe(state)
        self.assertEqual(state["opponent_known"], ("8C",))
        self.assertEqual(turns.turn(state), (220, 1750, 520, 920))
        memory.observe(view(hand, [["7D", "8D"], ["8C", None]], "take"))
        self.assertFalse(memory.known)

    def test_endgame_does_not_donate_trump_on_pickup_unless_going_out(self):
        for hand, move in [
            (["AC", "6H"], (204, 2104)),
            (["AC"], (100, 1750, 800, 960)),
        ]:
            state = view(hand, [["AD", None]], "pass", True)
            state["discarded"] = tuple(
                strategy.PACK.difference(hand, ["AD", "6S", "KH"])
            )
            self.assertEqual(turns.turn(state), move)

    @patch("strategy.SEARCH_LIMIT", 0)
    def test_expired_search_discards_partial_scores_and_uses_legal_fallback(self):
        hand, other = ["6D", "9H"], ["7S", "6C"]
        self.assertEqual(strategy._late_scores(hand, other, "C", hand), {})
        self.assertIn(
            strategy.plan(hand, "C", True, strategy.PACK.difference(hand, other)), hand
        )

    def test_game_policy_mirrored_deals(self):
        for seed in range(40):
            for left, right in [
                ("live", "previous"),
                ("pairs", "live"),
                ("live", "live"),
            ]:
                self.assertIn(strategy_eval.duel(seed, left, right), (-1, 0, 1))
        self.assertEqual(
            strategy_eval.duel(72, "live", "pairs"),
            strategy_eval.duel(72, "live", "pairs"),
        )

    @patch("services.tg_call")
    def test_old_dashboard_is_read_only(self, tg):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        ui = live_ui.Panel(db)
        ui.bot, ui.owner = "999", "42"

        def click(action):
            ui.update(
                {
                    "callback_query": {
                        "from": {"id": 42},
                        "id": "old",
                        "message": {
                            "from": {"id": 999},
                            "chat": {"id": 42, "type": "private"},
                            "message_id": 33,
                            "rich_message": {"blocks": [{}]},
                        },
                        "data": "tf4:1234abcd:" + action,
                    }
                }
            )

        click("farm")
        self.assertEqual(tg.call_args.args[0], "editMessageText")
        self.assertIn("Фарм кредитов", tg.call_args.args[1]["rich_message"]["html"])
        for action in (
            "yes.123",
            "switch.farm",
            "switch.delivery",
            "device.1",
            "stake.high.1000",
        ):
            click(action)
            self.assertEqual(tg.call_args.args[0], "answerCallbackQuery")
        self.assertEqual(db.config()["high"], 100)
        self.assertFalse(db.config()["farm"] or db.config()["delivery"])
