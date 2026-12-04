"""Typed S20 FE operations through phone-manager (no ADB client in this service)."""

import config

try:
    from phone_kit import client as phone_client
except ImportError:
    # Absent (ModuleNotFoundError) or present-but-empty placeholder package
    # (ImportError, as produced by the CI image build) both mean: defer the
    # real import to call time via _phone_client_cls().
    phone_client = None


def _phone_client_cls():
    if phone_client is not None:
        return phone_client.PhoneClient
    from phone_kit.client import PhoneClient

    return PhoneClient


def run(purpose, operation, timeout=45, needs="none"):
    client_cls = _phone_client_cls()
    client = client_cls(
        "ambient-companion",
        socket_path=config.PHONE_MANAGER_SOCKET,
        rpc_timeout_s=max(5, timeout + 5),
    )
    with client.slot(purpose, max_s=max(1, min(timeout, 600)), wait_s=timeout, needs=needs) as phone:
        return operation(phone)


def shell_read(name="thermal", timeout=5):
    return run(f"read {name}", lambda phone: phone.shell_read(name), timeout)


def termux_shell(command, timeout=45, as_root=False):
    return run("Termux tooling", lambda phone: phone.termux_shell(command, as_root=as_root), timeout)


def push_tmp(data, name, directory="/data/local/tmp", timeout=30):
    return run("push temporary payload", lambda phone: phone.push_tmp(data, name, directory), timeout)


def pull_tmp(path, timeout=15):
    return run("pull temporary frame", lambda phone: phone.pull_tmp(path), timeout)


def remove_tmp(path, timeout=10):
    return run("remove temporary payload", lambda phone: phone.remove_tmp(path), timeout)


def volume(stream=3, level=5, timeout=5):
    return run("set media volume", lambda phone: phone.volume(stream, level), timeout)


def wake_and_unlock(timeout=5):
    def action(phone):
        phone.key("KEYCODE_WAKEUP")
        phone.dismiss_keyguard()

    return run("wake camera", action, timeout)


def launch(app, timeout=5):
    return run(f"launch {app}", lambda phone: phone.launch(app), timeout)


def telemetry(verb="battery", timeout=5):
    return run(f"read {verb}", lambda phone: phone.exec(verb), timeout)
