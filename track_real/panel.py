"""Robot 00 operator panel. Bind only to localhost, access via SSH forwarding."""

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parent
PORT = 8765
STAGES = {
    "WAIT_LIGHT": "Ожидание зелёного",
    "SPRINT_STRIPES": "Разгон и торможение",
    "BUMPS_ZIGZAG": "Неровности и зигзаг",
    "SLALOM_BOXES": "Объезд коробок",
    "SLALOM_RECOVER": "Выход из затруднения",
    "TO_PARKING": "Подъезд к парковке",
    "parking": "Поиск парковки",
    "SEARCH": "Выбор места",
    "APPROACH": "Подъезд к месту",
    "TURN_IN": "Поворот на парковку",
    "ENTER": "Въезд в место",
    "PARKED": "Стоянка",
    "REVERSE": "Выезд задним ходом",
    "TURN_OUT": "Возврат на трассу",
    "REJOIN": "Выравнивание в полосе",
    "GATE": "К шлагбауму",
    "WAIT_GATE": "Ожидание шлагбаума",
    "FINISH": "К финишу",
    "DONE": "Финиш",
    "TELEOP": "Ручное управление",
}


class Operator:
    """A single foreground mission. A page refresh only reads its status."""

    def __init__(self, root=ROOT):
        self.root = root
        self.token = secrets.token_hex(24)
        self.lock = threading.Lock()
        self.process = None
        self.state = "idle"
        self.mode = None
        self.stage = ""
        self.lines = deque(maxlen=32)
        self.message = ""
        self.started = None
        self.elapsed = 0
        self.closing = False

    def ready(self):
        return socket.gethostname() == "orangepi5" and all(
            (self.root / name).is_file()
            for name in ("run_full.sh", "../sensors/install/local_setup.bash", "../bibika/inspect_ap.py")
        )

    def status(self):
        with self.lock:
            ready = self.ready() and not self.closing
            message = self.message
            if not ready:
                message = "Запустите панель на Orange Pi робота 00 рядом с bibika и sensors."
            return dict(
                ready=ready,
                state=self.state,
                mode=self.mode,
                stage=self.stage,
                token=self.token,
                message=message,
                lines=list(self.lines),
                elapsed=int(time.monotonic() - self.started)
                if self.started is not None
                else self.elapsed,
            )

    def start(self, race, token):
        with self.lock:
            # A stop invalidates even an earlier request still in transit.
            if not secrets.compare_digest(self.token, token):
                raise ValueError("Запрос устарел, обновите страницу")
            if self.closing or not self.ready():
                raise ValueError("Стенд недоступен")
            if self.process is not None:
                raise ValueError("Уже идёт запуск")
            # run_full execs unshare, bash and then Python, preserving this PID.
            # Signal just the mission so it can confirm Hold before stopping ROS.
            command = ["bash", "run_full.sh", "--wait-light" if race else "--dry-run"]
            proc = subprocess.Popen(
                command,
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
            self.process = proc
            self.mode = "race" if race else "check"
            self.state = "starting"
            self.stage = "Подготовка датчиков" if race else "Проверка без движения"
            self.message = ""
            self.lines.clear()
            self.started = time.monotonic()
            self.monitor = threading.Thread(target=self.watch, args=(proc,), daemon=True)
            self.monitor.start()

    def start_teleop(self, token):
        with self.lock:
            if not secrets.compare_digest(self.token, token):
                raise ValueError("Запрос устарел, обновите страницу")
            if self.closing or not self.ready():
                raise ValueError("Стенд недоступен")
            if self.process is not None:
                raise ValueError("Уже идёт запуск")
            proc = subprocess.Popen(
                ["bash", "run_teleop.sh"],
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
            self.process = proc
            self.mode = "teleop"
            self.state = "starting"
            self.stage = "Подключение ручного режима"
            self.message = ""
            self.lines.clear()
            self.started = time.monotonic()
            self.monitor = threading.Thread(target=self.watch, args=(proc,), daemon=True)
            self.monitor.start()

    def teleop_cmd(self, v, w):
        with self.lock:
            if self.process is None or self.mode != "teleop" or self.process.stdin is None:
                return
            try:
                v_c = max(-0.25, min(0.25, float(v)))
                w_c = max(-0.95, min(0.95, float(w)))
                self.process.stdin.write(f"{v_c:.3f} {w_c:.3f}\n")
                self.process.stdin.flush()
            except Exception:
                pass

    def watch(self, proc):
        disarmed = checked = finished = False
        waiting = False
        assert proc.stdout is not None
        with proc.stdout:
            for raw in proc.stdout:
                line = raw.strip()[:500]
                if not line:
                    continue
                with self.lock:
                    self.lines.append(line)
                    disarmed |= line.startswith("Подтверждено: Hold, Disarmed.")
                    checked |= line.startswith("DRY-RUN OK.")
                    finished |= line == "STAGE DONE"
                    if line.startswith("STAGE "):
                        waiting = line == "STAGE WAIT_LIGHT"
                    if line.startswith("ЗЕЛЁНЫЙ СВЕТ"):
                        waiting = False
                    if self.state != "stopping":
                        if line.startswith("STAGE "):
                            key = line.split(" ", 1)[1]
                            self.stage = STAGES.get(key, key)
                            self.state = "running"
                        elif line.startswith("PreArm:") and self.mode == "check":
                            self.state = "running"
        code = proc.wait()
        with self.lock:
            stopped = self.state == "stopping"
            self.process = None
            assert self.started is not None
            self.elapsed = int(time.monotonic() - self.started)
            self.started = None
            self.state = "finished"
            if stopped and waiting and not disarmed:
                self.message = "Запуск отменён до зелёного сигнала"
                self.stage = "Ожидание отменено"
            elif stopped and (self.mode == "check" or disarmed):
                self.message = (
                    "Проверка отменена" if self.mode == "check" else "Остановлен. Hold, Disarmed."
                )
                self.stage = "Остановлено"
            elif not code and self.mode == "check" and checked:
                self.message = "Данные датчиков получены. Перед стартом проверьте PreArm и Safety."
                self.stage = "Проверка завершена"
            elif not code and finished and disarmed:
                self.message = "Заезд завершён. Hold, Disarmed."
            else:
                self.state = "error"
                self.stage = "Запуск прерван"
                self.message = "Проверьте журнал."
                if self.mode == "race" and not disarmed:
                    self.message = "Остановка не подтверждена. Если робот движется, используйте аварийный выключатель."

    def stop(self, closing=False):
        with self.lock:
            self.closing |= closing
            self.token = secrets.token_hex(24)
            if self.process is not None:
                self.state = "stopping"
                self.stage = "Ожидание остановки"
                self.message = "Если движение продолжается, используйте аварийный выключатель."
                if self.mode == "teleop" and self.process.stdin is not None:
                    try:
                        self.process.stdin.write("STOP\n")
                        self.process.stdin.flush()
                        self.process.stdin.close()
                    except Exception:
                        self.process.send_signal(signal.SIGINT)
                else:
                    self.process.send_signal(signal.SIGINT)


class Handler(BaseHTTPRequestHandler):
    @property
    def panel(self) -> "Panel":
        assert isinstance(self.server, Panel)
        return self.server

    def log_message(self, format, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(4)

    def reply(self, status, obj):
        html = isinstance(obj, bytes)
        data = obj if html else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        mime = "text/html" if html else "application/json"
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        port = self.panel.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local():
            self.reply(403, {"error": "Только локальное подключение"})
        elif self.path == "/":
            self.reply(200, (ROOT / "panel.html").read_bytes())
        elif self.path == "/api/status":
            self.reply(200, self.panel.operator.status())
        elif self.path.startswith("/api/camera"):
            self.serve_camera()
        else:
            self.reply(404, {"error": "Страница не найдена"})

    def serve_camera(self):
        op = self.panel.operator
        img_path = None
        if op.mode == "teleop":
            p = Path("/tmp/vaas_cam.jpg")
            if p.is_file() and (time.time() - p.stat().st_mtime) < 5.0:
                img_path = p
        if img_path is None:
            latest = ROOT / "runs" / "latest"
            if latest.is_dir():
                frames = sorted(latest.glob("frame_*.jpg"))
                if frames:
                    img_path = frames[-1]
        if img_path is None:
            self.send_response(204)
            self.end_headers()
            return
        try:
            data = img_path.read_bytes()
        except OSError:
            self.send_response(204)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        op = self.panel.operator
        if not (
            self.local()
            and self.headers.get("Origin") == "http://" + self.headers["Host"]
            and secrets.compare_digest(self.headers.get("X-Panel-Token", "").encode(), op.token.encode())
            and self.headers.get_content_type() == "application/json"
        ):
            self.reply(403, {"error": "Обновите страницу и повторите"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 2 <= size <= 256:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError
        except ValueError:
            self.reply(400, {"error": "Некорректный запрос"})
            return
        try:
            if self.path == "/api/stop":
                op.stop()
            elif self.path == "/api/check":
                op.start(False, self.headers["X-Panel-Token"])
            elif self.path == "/api/start" and payload.get("confirmed") is True:
                op.start(True, self.headers["X-Panel-Token"])
            elif self.path == "/api/teleop/start":
                op.start_teleop(self.headers["X-Panel-Token"])
            elif self.path == "/api/teleop/cmd":
                op.teleop_cmd(payload.get("v", 0.0), payload.get("w", 0.0))
                self.reply(200, {"ok": True})
                return
            else:
                self.reply(400, {"error": "Подтвердите готовность к заезду"})
                return
        except (ValueError, OSError) as exc:
            self.reply(409, {"error": str(exc)})
            return
        self.reply(200, op.status())


class Panel(ThreadingHTTPServer):
    def __init__(self, operator, port=PORT):
        self.operator = operator
        super().__init__(("127.0.0.1", port), Handler)


def main():
    op = Operator()
    with Panel(op) as server:
        shutdown = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, lambda *_: shutdown.set())
        print(f"http://127.0.0.1:{PORT}   Ctrl+C для остановки", flush=True)
        server.timeout = 0.2
        try:
            while not shutdown.is_set():
                server.handle_request()
        finally:
            op.stop(closing=True)
            if hasattr(op, "monitor"):
                op.monitor.join()


if __name__ == "__main__":
    main()
