"""Console-only setup. Never send credential values to the dashboard."""

import re
import warnings
from getpass import GetPassWarning, getpass

from vault import SERVICES, VaultError

FIELDS = {
    "VSPhone": (
        ("VSPHONE_KEY", "VSPhone Access Key ID (AK)"),
        ("VSPHONE_SECRET", "VSPhone Secret Access Key (SK)"),
    ),
    "FunPay": (("FUNPAY_GOLDEN_KEY", "FunPay golden_key (только просмотр продаж)"),),
    "Telegram": (
        ("TELEGRAM_TOKEN", "Токен Telegram-бота"),
        ("TELEGRAM_OWNER", "Ваш числовой Telegram ID"),
    ),
}


def valid(field, value):
    if not isinstance(value, str) or not value:
        return False
    if field == "TELEGRAM_OWNER":
        return bool(re.fullmatch(r"[1-9][0-9]{0,15}", value)) and int(value) < 2**52
    if field == "TELEGRAM_TOKEN":
        return bool(re.fullmatch(r"[1-9][0-9]{0,19}:[a-zA-Z0-9_-]{1,256}", value))
    if field == "FUNPAY_GOLDEN_KEY":
        return bool(re.fullmatch(r"[a-zA-Z0-9._~%=-]{10,512}", value))
    return bool(re.fullmatch(r"[!-~]{1,512}", value))


def load(vault, service):
    values = vault.read(service)
    # Missing means first use. An empty object means the user chose to skip.
    if values is None or values == {}:
        return values
    fields = FIELDS[service]
    if set(values) != {key for key, _ in fields} or not all(
        valid(key, values[key]) for key, _ in fields
    ):
        raise VaultError("Сохранённые данные имеют неверный формат.")
    return values


def prompt(service, previous=None):
    values = {}
    for key, label in FIELDS[service]:
        while True:
            with warnings.catch_warnings():
                warnings.simplefilter("error", GetPassWarning)
                try:
                    value = getpass(label + " > ").strip()
                except GetPassWarning:
                    raise SystemExit("Для скрытого ввода откройте программу в консоли.") from None
            if not value:
                if previous:
                    value = previous[key]
                else:
                    return {}
            if valid(key, value):
                values[key] = value
                break
            print("Неверный формат. Повторите ввод.")
    return values


def remember(vault, service, values):
    if vault is None:
        return
    try:
        vault.write(service, values)
    except VaultError as exc:
        print(f"{service} · {exc} Изменения действуют только до выхода.")
    else:
        print(f"{service} · " + ("сохранено в Windows." if values else "пропущен."))


def connect(vault):
    print("Трефа · подключение. Ввод скрыт. Пароли от аккаунтов не нужны.")
    if vault is not None:
        print("Ключи и ID сохраняются в диспетчере учётных данных Windows на этом ПК.")
        print("Enter пропускает сервис до изменения через Keys.cmd.")
    else:
        print("Ввод на один сеанс. Enter пропускает сервис.")
    keys = {}
    for service in SERVICES:
        try:
            values = load(vault, service) if vault is not None else None
        except VaultError as exc:
            print(f"{service} · {exc} Сервис отключён. Проверьте запись через Keys.cmd.")
            continue
        if values is None:
            values = prompt(service)
            remember(vault, service, values)
        else:
            print(f"{service} · " + ("загружено из Windows." if values else "пропущен."))
        keys.update(values)
    return keys


def manage(vault):
    print("Трефа · диспетчер учётных данных Windows. Изменения вступят в силу при запуске.")
    print("Значения скрыты. Удаление записи с этого ПК не отзывает ключ у сервиса.")
    while True:
        print()
        for i, service in enumerate(SERVICES, 1):
            try:
                saved = load(vault, service)
                status = "сохранено" if saved else "пропущен" if saved == {} else "нет записи"
            except VaultError:
                status = "ошибка чтения"
            print(f"  {i}. {service} · {status}")
        choice = input("Номер сервиса или Enter для выхода > ").strip()
        if not choice:
            return
        if choice not in ("1", "2", "3"):
            continue
        service = SERVICES[int(choice) - 1]
        action = input(f"{service} · 1 — изменить, 2 — удалить, Enter — назад > ").strip()
        try:
            if action == "2":
                if (
                    input(f"Удалить запись {service} с этого ПК? Введите ДА > ").strip().lower()
                    == "да"
                ):
                    vault.delete(service)
                    print("Запись удалена.")
            elif action == "1":
                old = load(vault, service)
                print("Enter оставляет текущее значение." if old else "Enter отменяет ввод.")
                values = prompt(service, old)
                if values and values != old:
                    vault.write(service, values)
                    print("Данные обновлены.")
        except VaultError as exc:
            print(f"{service} · {exc} Изменения не сохранены.")
