"""Windows Credential Manager. One local, user-scoped credential per service."""

import ctypes as ct
import json
import os
from ctypes import wintypes as wt

GENERIC = 1
LOCAL_MACHINE = 2  # Subsequent logons of the same Windows user, on this PC.
NOT_FOUND = 1168
MAX_BLOB = 2560
SERVICES = ("VSPhone", "FunPay", "Telegram")


class VaultError(Exception):
    """Only non-sensitive error messages may reach the console."""


class _Credential(ct.Structure):
    _fields_ = [
        ("Flags", wt.DWORD),
        ("Type", wt.DWORD),
        ("TargetName", wt.LPWSTR),
        ("Comment", wt.LPWSTR),
        ("LastWritten", wt.FILETIME),
        ("CredentialBlobSize", wt.DWORD),
        ("CredentialBlob", ct.c_void_p),
        ("Persist", wt.DWORD),
        ("AttributeCount", wt.DWORD),
        ("Attributes", ct.c_void_p),
        ("TargetAlias", wt.LPWSTR),
        ("UserName", wt.LPWSTR),
    ]


class WindowsVault:
    prefix = "Trefa/"

    def __init__(self):
        if os.name != "nt":
            raise VaultError("Для сохранения ключей нужна Windows.")
        try:
            dll = ct.WinDLL("Advapi32.dll", use_last_error=True, winmode=0x800)
            ptr = ct.POINTER(_Credential)
            dll.CredReadW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.POINTER(ptr)]
            dll.CredWriteW.argtypes = [ptr, wt.DWORD]
            dll.CredDeleteW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD]
            dll.CredReadW.restype = dll.CredWriteW.restype = dll.CredDeleteW.restype = wt.BOOL
            dll.CredFree.argtypes = [ct.c_void_p]
            dll.CredFree.restype = None
        except (OSError, AttributeError):
            raise VaultError("Диспетчер учётных данных Windows недоступен.") from None
        self.api = dll

    def _target(self, service):
        if service not in SERVICES:
            raise VaultError("Неизвестный сервис.")
        return self.prefix + service

    def read(self, service):
        ptr = ct.POINTER(_Credential)()
        if not self.api.CredReadW(self._target(service), GENERIC, 0, ct.byref(ptr)):
            code = ct.get_last_error()
            if code == NOT_FOUND:
                return None
            raise VaultError(f"Ошибка чтения из Windows ({code}).")
        try:
            size = ptr.contents.CredentialBlobSize
            blob = ptr.contents.CredentialBlob
            if not blob or not 0 < size <= MAX_BLOB:
                raise VaultError("Запись Windows повреждена.")
            try:
                values = json.loads(ct.string_at(blob, size).decode("utf-8"))
            except (ValueError, RecursionError):
                raise VaultError("Запись Windows повреждена.") from None
            if not isinstance(values, dict):
                raise VaultError("Неверный формат записи Windows.")
            return values
        finally:
            self.api.CredFree(ptr)

    def write(self, service, values):
        target = self._target(service)
        data = bytearray(json.dumps(values, separators=(",", ":")), "utf-8")
        if len(data) > MAX_BLOB:
            raise VaultError("Запись слишком велика для Windows. Проверьте длину ключей.")
        cred = _Credential()
        cred.Type = GENERIC
        cred.TargetName = target
        cred.UserName = "Trefa"
        cred.Persist = LOCAL_MACHINE
        buf = (ct.c_ubyte * len(data)).from_buffer(data)
        cred.CredentialBlobSize = len(data)
        cred.CredentialBlob = ct.addressof(buf)
        try:
            if not self.api.CredWriteW(ct.byref(cred), 0):
                raise VaultError(f"Ошибка записи в Windows ({ct.get_last_error()}).")
        finally:
            ct.memset(buf, 0, len(data))

    def delete(self, service):
        if not self.api.CredDeleteW(self._target(service), GENERIC, 0):
            code = ct.get_last_error()
            if code != NOT_FOUND:
                raise VaultError(f"Ошибка удаления из Windows ({code}).")
