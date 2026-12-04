import os
import sys
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))

import daemon
import optical_ingestion
import phone_edge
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


class TestPhoneManagerMigration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        Client.phone = Phone()
        Client.instances = []
        self._patches = [
            mock.patch.object(phone_edge, "_phone_client_cls", return_value=Client),
            mock.patch.object(subprocess, "run", side_effect=AssertionError("raw ADB")),
            mock.patch.dict(os.environ, {"PHONE_MANAGER_SOCKET": str(self.tmp_path / "phone.sock")}),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def test_daemon_thermal_and_termux_commands_use_typed_client(self):
        self.assertEqual(daemon.get_edge_temperature(), 30.5)
        self.assertEqual(daemon.run_edge_command("echo ok")[0], "ok")
        self.assertEqual(
            Client.phone.calls[:2],
            [
                ("shell_read", "thermal"),
                ("termux_shell", "echo ok", False),
            ],
        )
        self.assertTrue(all(client.worker == "ambient-companion" for client in Client.instances))

    def test_audio_push_volume_and_cleanup_use_typed_client(self):
        wav = self.tmp_path / "voice.wav"
        wav.write_bytes(b"RIFF-data")
        remote = daemon._push_wav_to_edge(b"RIFF-data", "voice.wav")
        daemon._remove_on_edge(remote)
        daemon.set_edge_volume()

        self.assertIn(("push_tmp", b"RIFF-data", "voice.wav", "/data/local/tmp"), Client.phone.calls)
        self.assertIn(("remove_tmp", "/data/local/tmp/voice.wav"), Client.phone.calls)
        self.assertIn(("volume", 3, 5), Client.phone.calls)

    def test_optical_wake_camera_and_droidcam_launch_use_typed_client(self):
        self.assertTrue(optical_ingestion.wake_and_unlock_edge())
        dest = optical_ingestion.capture_termux_camera(self.tmp_path / "frame.jpg", camera_id=1)
        self.assertEqual(dest.read_bytes(), b"jpeg")
        self.assertIn(("key", "KEYCODE_WAKEUP"), Client.phone.calls)
        self.assertIn(("dismiss_keyguard",), Client.phone.calls)
        self.assertIn(("pull_tmp", "/sdcard/live_snap.jpg"), Client.phone.calls)
        self.assertTrue(
            any(call[0] == "termux_shell" and "termux-camera-photo -c 1" in call[1] for call in Client.phone.calls)
        )

    def test_readiness_battery_uses_typed_client(self):
        with mock.patch.object(daemon.requests, "get", side_effect=OSError("offline")):
            report = server.readiness()

        self.assertEqual(report["battery_level"], "80%")
        self.assertIn(("exec", "battery"), Client.phone.calls)


if __name__ == "__main__":
    unittest.main()
