"""Use only in-memory credentials. Tests.cmd never accesses a real profile."""

import tempfile
import unittest
from getpass import GetPassWarning
from unittest.mock import Mock, patch

import accounts
import app
import services
from vault import SERVICES, VaultError, WindowsVault


class MemoryVault:
    def __init__(self):
        self.data = {}

    def read(self, service):
        return self.data.get(service)

    def write(self, service, values):
        self.data[service] = dict(values)

    def delete(self, service):
        self.data.pop(service, None)


@patch.dict(services.KEYS, {}, clear=True)
class TestAccounts(unittest.TestCase):
    def setUp(self):
        self.vault = MemoryVault()
        self.keys = {
            "VSPHONE_KEY": "example-access",
            "VSPHONE_SECRET": "example-secret",
            "FUNPAY_GOLDEN_KEY": "example-session",
            "TELEGRAM_TOKEN": "153:sample-token",
            "TELEGRAM_OWNER": "13579",
        }
        self.output = self.start_patch("builtins.print")
        self.prompt = self.start_patch("accounts.getpass")
        self.prompt.side_effect = list(self.keys.values())

    def start_patch(self, name):
        p = patch(name)
        self.addCleanup(p.stop)
        return p.start()

    def test_second_launch_no_prompts_or_secret_output(self):
        self.assertEqual(accounts.connect(self.vault), self.keys)
        self.assertEqual(accounts.connect(self.vault), self.keys)
        self.assertEqual(self.prompt.call_count, 5)
        for value in self.keys.values():
            self.assertNotIn(value, str(self.output.call_args_list))

    def test_remembers_skipped_services(self):
        self.prompt.side_effect = ["", "only-funpay", ""]
        for _ in range(2):
            self.assertEqual(accounts.connect(self.vault), {"FUNPAY_GOLDEN_KEY": "only-funpay"})
        self.assertEqual(self.prompt.call_count, 3)

    def test_invalid_input_retried_without_revealing_values(self):
        self.prompt.side_effect = ["", "", "invalid-token", "123:test", "-123", "001", "234"]
        keys = accounts.connect(self.vault)
        self.assertEqual(keys, {"TELEGRAM_TOKEN": "123:test", "TELEGRAM_OWNER": "234"})
        self.assertNotIn("invalid-token", str(self.output.call_args_list))

    def test_avoid_getpass_fallback(self):
        self.prompt.side_effect = GetPassWarning()
        with self.assertRaises(SystemExit):
            accounts.connect(self.vault)
        self.assertFalse(self.vault.data)

    def test_partial_pair_not_saved(self):
        self.prompt.side_effect = ["part-ak", "", "", "123:part-token", ""]
        self.assertEqual(accounts.connect(self.vault), {})
        self.assertTrue(all(not v for v in self.vault.data.values()))

    def test_interrupted_setup_resumes(self):
        self.prompt.side_effect = ["example-access", "example-secret", KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            accounts.connect(self.vault)
        self.assertEqual(list(self.vault.data), ["VSPhone"])
        self.prompt.side_effect = list(self.keys.values())[2:]
        self.assertEqual(accounts.connect(self.vault), self.keys)

    def test_update_only_id_without_redisplaying_token(self):
        accounts.connect(self.vault)
        self.prompt.side_effect = ["", "24680"]
        with patch("builtins.input", side_effect=["3", "1", ""]):
            accounts.manage(self.vault)
        self.assertEqual(accounts.connect(self.vault), dict(self.keys, TELEGRAM_OWNER="24680"))
        for value in self.keys.values():
            self.assertNotIn(value, str(self.output.call_args_list))

    def test_confirm_delete_only_selected(self):
        accounts.connect(self.vault)
        with patch("builtins.input", side_effect=["1", "2", "нет", "2", "2", "ДА", ""]):
            accounts.manage(self.vault)
        self.assertEqual(set(self.vault.data), {"VSPhone", "Telegram"})
        self.prompt.side_effect = ["replacement"]
        self.assertEqual(
            accounts.connect(self.vault), dict(self.keys, FUNPAY_GOLDEN_KEY="replacement")
        )

    def test_bad_record_not_accepted_or_overwritten(self):
        accounts.connect(self.vault)
        invalid = {"TELEGRAM_OWNER": "555", "TELEGRAM_TOKEN": "123:test"}
        self.vault.data["FunPay"] = invalid
        expected = self.keys.copy()
        del expected["FUNPAY_GOLDEN_KEY"]
        self.assertEqual(accounts.connect(self.vault), expected)
        self.assertEqual(self.vault.data["FunPay"], invalid)

    def test_windows_write_failure_session_only(self):
        self.vault.write = Mock(side_effect=VaultError("test"))
        self.assertEqual(accounts.connect(self.vault), self.keys)
        self.assertFalse(self.vault.data)
        self.assertIn("только до выхода", str(self.output.call_args_list))

    def test_session_no_vault(self):
        self.assertEqual(accounts.connect(None), self.keys)
        self.assertNotIn("сохранено", str(self.output.call_args_list))

    def test_vsphone_reuses_only_its_record(self):
        accounts.connect(self.vault)
        with (
            patch.object(self.vault, "read", wraps=self.vault.read) as read,
            patch("services.vs_request", return_value={}),
        ):
            self.assertTrue(app.ask_vsphone(self.vault))
        read.assert_called_once_with("VSPhone")
        self.assertEqual(services.KEYS, self.vault.data["VSPhone"])

    def test_vsphone_failed_replacement_preserves_old_pair(self):
        accounts.connect(self.vault)
        self.prompt.side_effect = ["new-ak", "new-sk", ""]
        with patch("services.vs_request", side_effect=services.ExternalError("offline")):
            self.assertFalse(app.ask_vsphone(self.vault))
        self.assertEqual(accounts.connect(self.vault), self.keys)
        self.assertFalse(services.KEYS)

    def test_offline_never_opens_vault(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "sys.argv", ["app.py", "--offline", "--port", "0", "--no-browser", "--data", folder]
            ),
            patch("app.WindowsVault") as windows,
            patch("app.threading.Thread.start"),
            patch("app.ThreadingHTTPServer.serve_forever"),
        ):
            app.main()
            windows.assert_not_called()
            self.prompt.assert_not_called()
            self.assertFalse(services.KEYS)

    def test_only_own_windows_targets_allowed(self):
        vault = object.__new__(WindowsVault)
        vault.api = Mock()
        for method in (vault.delete, vault.read):
            with self.assertRaises(VaultError):
                method("other")
        with self.assertRaises(VaultError):
            vault.write(SERVICES[0], {"test": "a" * 2561})
        self.assertFalse(vault.api.mock_calls)
