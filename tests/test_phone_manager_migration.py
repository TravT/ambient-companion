import sys
import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))

import daemon
import optical_ingestion
import server


class Phone:
    def __init__(self):
        self.calls = []

    def shell_read(self, name):
        self.calls.append(("shell_read", name))
        return "305"

    def termux_shell(self, command, as_root=False):
        self.calls.append(("termux_shell", command, as_root))
        return "ok"

    def push_tmp(self, data, name, directory="/data/local/tmp"):
        self.calls.append(("push_tmp", data, name, directory))

    def pull_tmp(self, path):
        self.calls.append(("pull_tmp", path))
        return b"jpeg"

    def remove_tmp(self, path):
        self.calls.append(("remove_tmp", path))

    def volume(self, stream, level):
        self.calls.append(("volume", stream, level))

    def key(self, name):
        self.calls.append(("key", name))

    def dismiss_keyguard(self):
        self.calls.append(("dismiss_keyguard",))

    def launch(self, app):
        self.calls.append(("launch", app))

    def exec(self, verb):
        self.calls.append(("exec", verb))
        return "level: 80\n"


class Client:
    phone = Phone()
    instances = []

    def __init__(self, worker, socket_path=None, **kwargs):
        self.worker = worker
        self.socket_path = socket_path
        self.kwargs = kwargs
        Client.instances.append(self)

    @contextmanager
    def slot(self, purpose, max_s, **kwargs):
        yield Client.phone


@pytest.fixture(autouse=True)
def phone_client(monkeypatch, tmp_path):
    Client.phone = Phone()
    Client.instances = []
    monkeypatch.setattr("phone_kit.client.PhoneClient", Client)
    monkeypatch.setattr(subprocess, "run", mock.Mock(side_effect=AssertionError("raw ADB")))
    monkeypatch.setenv("PHONE_MANAGER_SOCKET", str(tmp_path / "phone.sock"))


def test_daemon_thermal_and_termux_commands_use_typed_client():
    assert daemon.get_edge_temperature() == 30.5
    assert daemon.run_edge_command("echo ok")[0] == "ok"
    assert Client.phone.calls[:2] == [
        ("shell_read", "thermal"),
        ("termux_shell", "echo ok", False),
    ]
    assert all(client.worker == "ambient-companion" for client in Client.instances)


def test_audio_push_volume_and_cleanup_use_typed_client(tmp_path):
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"RIFF-data")
    remote = daemon._push_wav_to_edge(b"RIFF-data", "voice.wav")
    daemon._remove_on_edge(remote)
    daemon.set_edge_volume()

    assert ("push_tmp", b"RIFF-data", "voice.wav", "/data/local/tmp") in Client.phone.calls
    assert ("remove_tmp", "/data/local/tmp/voice.wav") in Client.phone.calls
    assert ("volume", 3, 5) in Client.phone.calls


def test_optical_wake_camera_and_droidcam_launch_use_typed_client(tmp_path):
    assert optical_ingestion.wake_and_unlock_edge()
    dest = optical_ingestion.capture_termux_camera(tmp_path / "frame.jpg", camera_id=1)
    assert dest.read_bytes() == b"jpeg"
    assert ("key", "KEYCODE_WAKEUP") in Client.phone.calls
    assert ("dismiss_keyguard",) in Client.phone.calls
    assert ("pull_tmp", "/sdcard/live_snap.jpg") in Client.phone.calls
    assert any(call[0] == "termux_shell" and "termux-camera-photo -c 1" in call[1] for call in Client.phone.calls)


def test_readiness_battery_uses_typed_client(monkeypatch):
    monkeypatch.setattr(daemon.requests, "get", mock.Mock(side_effect=OSError("offline")))

    report = server.readiness()

    assert report["battery_level"] == "80%"
    assert ("exec", "battery") in Client.phone.calls
