"""Real HTTP and a harmless local stand-in for the robot launcher."""

import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from panel import Operator, Panel


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "run_full.sh").write_text("""
echo "$@" >> calls
if [ "$1" = "--dry-run" ]; then
  echo "DRY-RUN OK."
  exit 0
fi
trap 'echo "Подтверждено: Hold, Disarmed."; exit 1' INT
echo STAGE WAIT_LIGHT
while :; do sleep 0.04; done
""")
        self.op = Operator(root)
        self.op.ready = lambda: True
        self.server = Panel(self.op, 0)
        self.port = self.server.server_port
        self.worker = threading.Thread(target=self.server.serve_forever, args=(0.02,))
        self.worker.start()

    def tearDown(self):
        self.op.stop(closing=True)
        if hasattr(self.op, "monitor"):
            self.op.monitor.join(2)
        self.server.shutdown()
        self.worker.join()
        self.server.server_close()
        self.temp.cleanup()

    def request(self, path, data=None, **extra):
        client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        headers = {
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{self.port}",
            "X-Panel-Token": self.op.token,
            **extra,
        }
        method = "GET" if data is None else "POST"
        client.request(method, "/api/" + path, json.dumps(data) if data is not None else None, headers)
        response = client.getresponse()
        payload = json.loads(response.read())
        client.close()
        return response.status, payload

    def wait(self, state):
        for _ in range(100):
            result = self.request("status")[1]
            if result["state"] == state:
                return result
            time.sleep(0.02)
        self.fail(self.op.status())

    def test_lifecycle(self):
        self.assertEqual(self.request("check", {})[0], 200)
        self.wait("finished")
        self.assertEqual(self.request("start", {"confirmed": True})[0], 200)
        self.assertEqual(self.wait("running")["stage"], "Ожидание зелёного")
        self.assertEqual(self.request("start", {"confirmed": True})[0], 409)
        self.assertEqual(self.request("check", {})[0], 409)
        self.assertEqual(self.request("stop", {})[0], 200)
        self.assertIn("Disarmed", self.wait("finished")["message"])
        self.assertEqual(
            (self.op.root / "calls").read_text().splitlines(), ["--dry-run", "--wait-light"]
        )

    def test_no_unconfirmed_start(self):
        for payload in ({}, {"confirmed": "true"}, {"confirmed": 1}):
            self.assertEqual(self.request("start", payload)[0], 400)
        for headers in [{"X-Panel-Token": "wrong"}, {"Origin": "null"}, {"Host": "elsewhere"}]:
            self.assertEqual(self.request("start", {"confirmed": True}, **headers)[0], 403)
        self.assertEqual(self.request("start")[0], 404)
        self.assertEqual(self.request("anything", {})[0], 400)
        self.assertFalse((self.op.root / "calls").exists())

    def test_late_command_after_stop(self):
        old = self.op.token
        self.request("stop", {})
        with self.assertRaises(ValueError):
            self.op.start(True, old)
        self.assertFalse((self.op.root / "calls").exists())

    def test_no_false_success(self):
        (self.op.root / "run_full.sh").write_text("echo STAGE DONE\n")
        self.request("start", {"confirmed": True})
        self.assertIn("не подтверждена", self.wait("error")["message"])
