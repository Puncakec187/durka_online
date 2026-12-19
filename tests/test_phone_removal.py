"""Exercise owner-only device removal with local data and fake inventory."""

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import live
import live_phone
import live_ui


def routes(view):
    return [b["callback_data"].split(":", 2)[2] for row in view[1] for b in row]


class RemovePhones(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "devices.db"
        self.open_db()
        self.sync(100, 0)
        self.db.sql("UPDATE phones SET nick='Previous',balance=100 WHERE id=2")
        self.db.views[2] = (live.now(), "old balance")

    def open_db(self):
        self.db = live.Live(self.path)
        self.addCleanup(self.db.db.close)
        self.ui = live_ui.Panel(self.db)

    def sync(self, *statuses):
        rows = [
            {"padCode": f"DEV{n:04d}", "cvmStatus": status}
            for n, status in enumerate(statuses, 1)
            if status is not None
        ]
        with patch("services.vs_request", return_value={"list": rows}) as request:
            self.db.inventory()
            request.assert_called_once_with("userPadList")

    def confirm(self):
        self.assertIn("remove.2", routes(self.ui.change("phone.2")))
        view = self.ui.change("remove.2")
        self.assertIn("…0002", view[0])
        self.assertIn("Аренда", view[0])
        self.assertTrue(self.db.phone(2))
        token = routes(view)[0]
        self.assertTrue(token.startswith("yes."))
        self.assertNotIn(self.db.phone(2)["key"], token)
        return token

    def test_only_local_card_disappears_after_confirmation(self):
        self.db.sql(
            "INSERT INTO games(phone,ts,delta,seconds) VALUES(2,?,96,15)", (live.now(),)
        )
        self.db.sql("INSERT INTO orders(oid,phone,state) VALUES('past',2,'closed')")
        token = self.confirm()
        with patch("services.vs_request") as request:
            result = self.ui.change(token)
            self.assertIn("История сохранена", result[0])
            self.assertNotIn("phone.2", routes(result))
            self.assertNotIn(2, self.db.refs)
            self.assertNotIn(2, self.db.views)
            self.assertFalse(self.db.phone(2))
            self.assertTrue(self.db.phone(1))
            self.assertEqual(self.db.summary()["today"]["total"], 96)
            self.assertEqual(self.db.order("past")["phone"], 2)
            self.assertIn("устарело", self.ui.change(token)[0])
            request.assert_not_called()

    def test_sync_offline_and_return_after_restart(self):
        self.ui.change(self.confirm())
        self.db.db.close()
        self.open_db()
        self.sync(100, 0, 100)
        self.assertEqual(sorted(self.db.refs), [1, 3])
        self.assertFalse(self.db.phone(2))
        self.assertEqual(self.db.phone(3)["suffix"], "…0003")
        self.ui.change("device.2")
        self.assertFalse(self.db.phone(3)["enabled"])
        self.sync(100, 100, 100)
        q = self.db.phone(2)
        self.assertEqual(q["suffix"], "…0002")
        self.assertFalse(q["enabled"] or q["nick"] or q["balance"])
        self.assertNotIn("remove.2", routes(self.ui.change("phone.2")))

    def test_expired_rental_missing_from_inventory(self):
        self.sync(100)
        self.ui.change(self.confirm())
        self.sync(100, None, 100)
        self.assertFalse(self.db.phone(2))
        self.assertEqual(self.db.phone(3)["suffix"], "…0003")

    def test_deleting_two_middle_phones_renumbers_every_view_but_not_actions(self):
        self.sync(100, 0, 0, 100)
        self.db.sql(
            "INSERT INTO games(phone,ts,delta,seconds) VALUES(4,?,96,15)", (live.now(),)
        )
        self.db.sql("INSERT INTO orders(oid,phone,state) VALUES('past',4,'closed')")
        self.ui.change(self.confirm())
        delete = self.ui.change("remove.3")
        self.assertIn("Телефон 2 · …0003", delete[0])
        self.ui.change(routes(delete)[0])
        self.sync(100, 0, 0, 100)
        data = self.db.summary()["phones"]
        self.assertEqual(
            [(p["id"], p["display_number"]) for p in data], [(1, 1), (4, 2)]
        )
        self.assertEqual(data[1]["gain"], 96)
        self.assertEqual(self.db.order("past")["phone"], 4)
        for page in ("menu", "farm", "phones", "phone.4", "check"):
            plain, _, rich = self.ui.render(page)
            for body in (plain, rich) if rich else (plain,):
                self.assertIn("Телефон 2", body)
                self.assertNotIn("Телефон 4", body)
        self.assertIn("Телефон 2 · …0004", self.ui.render("phone.4")[0])
        for page in ("farm", "phones"):
            buttons = [b for row in self.ui.render(page)[1] for b in row]
            button = next(b for b in buttons if b["text"].endswith("Телефон 2"))
            self.assertTrue(button["callback_data"].endswith(":phone.4"))
        self.ui.change("device.2")
        self.assertFalse(self.db.phone(4)["enabled"])
        self.ui.change("device.4")
        self.assertTrue(self.db.phone(4)["enabled"])
        self.assertFalse(self.db.phone(1)["enabled"])
        with patch("live_phone.inspect_phone", return_value="OK") as inspect:
            self.assertIn("Телефон 2", self.ui.change("read.4")[0])
            inspect.assert_called_once_with(self.db, 4)
        live_phone.stop_job(self.db, self.db.phone(4), "Проверка")
        self.assertIn("Телефон 2 · …0004", self.db.notifications[-1])

    def test_numbering_precedes_online_filter_and_pagination(self):
        self.sync(0, 0, *([100] * 11))
        self.ui.change(self.confirm())
        self.assertIn("Телефон 2 ", self.db.readiness()[1][0])
        page = self.ui.render("phones.1")
        self.assertIn("Телефон 11 · …0012", page[0])
        self.assertIn("phone.12", routes(page))
        self.db.db.close()
        self.open_db()
        self.assertEqual(self.db.phone(12)["display_number"], 11)
        self.sync(0, 100, *([100] * 11))
        self.assertEqual(self.db.phone(12)["display_number"], 12)
        self.assertEqual(self.db.phone(12)["suffix"], "…0012")

    def test_online_and_stale_callbacks_blocked(self):
        self.assertNotIn("remove.1", routes(self.ui.change("phone.1")))
        self.assertIn("сети", self.ui.change("remove.1")[0])
        token = self.confirm()
        self.sync(100, 100)
        self.assertIn("сети", self.ui.change(token)[0])
        self.assertTrue(self.db.phone(2))

    def test_cancel_timeout_identity_and_offline_api(self):
        token = self.confirm()
        self.ui.change("phone.2")
        self.assertIn("устарело", self.ui.change(token)[0])
        token = self.confirm()
        with patch("live_ui.now", return_value=live.now() + 61):
            self.assertIn("устарело", self.ui.change(token)[0])
        token = self.confirm()
        self.db.sql("UPDATE phones SET key='other' WHERE id=2")
        self.assertIn("изменился", self.ui.change(token)[0])
        token = self.confirm()
        self.db.info.update(vs_error="offline")
        self.assertIn("синхронизации", self.ui.change(token)[0])
        self.db.info.update(vs_error="", vs=live.now() - 100)
        self.assertNotIn("remove.2", routes(self.ui.change("phone.2")))
        self.assertTrue(self.db.phone(2))

    def test_busy_or_unsettled_phone_protected(self):
        for field in (
            "job='farm'",
            "enabled=1",
            "started=22",
            "oid='active'",
            "guard=1",
            "stake=100",
            "baseline=0",
        ):
            token = self.confirm()
            self.db.sql(f"UPDATE phones SET {field} WHERE id=2")
            self.assertNotIn("remove.2", routes(self.ui.change("phone.2")))
            self.ui.change(token)
            self.assertTrue(self.db.phone(2))
            self.db.sql(
                "UPDATE phones SET job='',enabled=0,started=NULL,oid='',guard=0,stake=0,baseline=NULL WHERE id=2"
            )
        token = self.confirm()
        self.db.sql(
            "INSERT INTO orders(oid,phone,state,stage) VALUES('busy',2,'paid','review')"
        )
        self.ui.change(token)
        self.assertTrue(self.db.phone(2))

    def test_large_lists_and_worker_recovery(self):
        self.sync(100, *([0] * 45))
        self.assertIn("phones.1", routes(self.ui.change("phones")))
        self.assertIn("phone.46", routes(self.ui.change("phones.4")))
        self.assertIn("remove.46", routes(self.ui.change("phone.46")))
        self.db.sql("UPDATE phones SET status='Не получен кадр' WHERE id=1")
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        with patch.object(live_phone.Port, "read", return_value=None):
            live_phone.monitor(self.db, stop, 1, self.db.refs[1])
        self.assertEqual(self.db.phone(1)["status"], "")
