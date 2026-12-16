#!/usr/bin/env python3
"""Terminal UI for sending text messages to the ESP32 Phonon TTS firmware."""

import argparse
import collections
import curses
import glob
import locale
import queue
import re
import sys
import textwrap
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    print("pyserial is required: pip install pyserial", file=sys.stderr)
    sys.exit(1)

MAX_MESSAGE = 280

_CHAR_MAP = {
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2013": ",", "\u2014": ",",
    "\u2026": "...", "\u00a0": " ",
}


def sanitize_message(text):
    """Map to ASCII punctuation/characters the TD-3 tokenizer handles."""
    text = text.translate(str.maketrans(_CHAR_MAP))
    out = []
    for ch in text:
        code = ord(ch)
        if ch in "()[]{}\"\t\n\r":
            out.append(" ")
        elif ch in ":;":
            out.append(",")
        elif code < 32 or code > 126:
            out.append(" ")
        elif ch in "/\\<>|&*=+_~`^":
            out.append(" ")
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*,\s*(?:,\s*)+", ", ", s)
    s = re.sub(r"^[,\s]+|[,\s]+$", "", s)
    return s[:MAX_MESSAGE]


def detect_port():
    patterns = (
        "/dev/cu.usbmodem*",
        "/dev/cu.usbserial*",
        "/dev/ttyUSB*",
        "/dev/ttyACM*",
    )
    candidates = []
    for pat in patterns:
        candidates.extend(sorted(glob.glob(pat)))
    if candidates:
        return candidates[0]
    try:
        for p in list_ports.comports():
            dev = p.device
            if dev.startswith(("/dev/cu.", "/dev/tty.")):
                return dev
    except Exception:
        pass
    return None


class TtsTui:
    def __init__(self, stdscr, ser, port, baud):
        self.stdscr = stdscr
        self.ser = ser
        self.port = port
        self.baud = baud
        self.running = True
        self.status = f"Connected {port} @ {baud} — sending prompt"
        self.input_text = ""
        self.scroll = 0
        self.wrapped = collections.deque(maxlen=4000)
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.color_pairs = {}
        self._init_curses()
        self.reader = threading.Thread(target=self._reader, daemon=True)
        self.reader.start()
        try:
            self.ser.write(b"\n")
            self.ser.flush()
        except Exception:
            pass

    def _init_curses(self):
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        self.stdscr.keypad(True)
        self.stdscr.timeout(50)
        if curses.has_colors():
            try:
                curses.start_color()
                try:
                    curses.use_default_colors()
                    bg = -1
                except curses.error:
                    bg = curses.COLOR_BLACK
                specs = {
                    "user": (curses.COLOR_MAGENTA, bg),
                    "info": (curses.COLOR_CYAN, bg),
                    "audio": (curses.COLOR_YELLOW, bg),
                    "ready": (curses.COLOR_GREEN, bg),
                    "error": (curses.COLOR_RED, bg),
                }
                for i, (name, (fg, b)) in enumerate(specs.items(), start=1):
                    curses.init_pair(i, fg, b)
                    self.color_pairs[name] = i
            except curses.error:
                self.color_pairs = {}

    def _attr(self, kind, base=0):
        if kind in self.color_pairs:
            return base | curses.color_pair(self.color_pairs[kind])
        if kind in ("user", "error"):
            return base | curses.A_BOLD
        return base

    def _width(self):
        try:
            return max(10, self.stdscr.getmaxyx()[1] - 1)
        except curses.error:
            return 80

    def add_log(self, text, kind="info"):
        width = self._width()
        wrapped = textwrap.wrap(
            text, width=width, replace_whitespace=False, drop_whitespace=False
        ) or [""]
        with self.lock:
            for line in wrapped:
                self.wrapped.append((line, kind))

    def _reader(self):
        buf = b""
        while self.running:
            try:
                data = self.ser.read(256)
            except Exception as exc:
                if self.running:
                    self.q.put(("error", f"Serial read error: {exc}"))
                break
            if not data:
                continue
            buf += data
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").rstrip("\r")
                self.q.put(("line", line))
            if len(buf) > 4096:
                buf = b""

    def _handle_device_line(self, line):
        line = line.rstrip("\r\n")
        if not line:
            return
        if line.startswith("frame "):
            m = re.match(r"frame (\d+) flow_ms=(\d+) mimi_ms=(\d+) eos=([-\d.]+)", line)
            if m:
                self.status = (
                    f"Generating frame {m.group(1)} — flow {m.group(2)} ms, "
                    f"mimi {m.group(3)} ms, eos {m.group(4)}"
                )
            else:
                self.status = line[:100]
            return

        kind = "info"
        lower = line.lower()
        if line.startswith("[ready]"):
            kind = "ready"
            self.status = "Ready — type a message and press Enter"
        elif line.startswith("[audio]"):
            kind = "audio"
            if "playback done" in lower:
                self.status = "Playback done — ready for next message"
            elif "starting i2s playback" in lower:
                self.status = line[8:][:100]
            elif "failed" in lower:
                kind = "error"
                self.status = line[:100]
        elif line.startswith("[error]") or "fail" in lower or line.startswith("E ("):
            kind = "error"
            self.status = line[:100]
        elif line.startswith("[msg]") or line.startswith("[synth]"):
            kind = "info"
            if line.startswith("[synth] chunk") and "prefill=" in line:
                self.status = line[:100]
        self.add_log(line, kind)

    def _send(self):
        raw = self.input_text
        self.input_text = ""
        msg = sanitize_message(raw)
        if not msg:
            return
        if len(raw.strip()) > MAX_MESSAGE:
            self.add_log(f"[tui] message truncated to {MAX_MESSAGE} characters", "error")
        try:
            self.ser.write((msg + "\n").encode("ascii", "replace"))
            self.ser.flush()
        except Exception as exc:
            self.add_log(f"[tui] serial write error: {exc}", "error")
            self.status = "Serial disconnected"
            return
        self.add_log(f"You: {msg}", "user")
        self.status = "Sent — waiting for synthesis..."
        self.scroll = 0

    def _draw(self):
        self.stdscr.erase()
        h, w = self.stdscr.getmaxyx()
        if h < 6 or w < 20:
            try:
                self.stdscr.addnstr(0, 0, "Terminal too small", max(1, w - 1))
            except curses.error:
                pass
            self.stdscr.refresh()
            return

        # status bar
        status = f" {self.status} "
        try:
            self.stdscr.addnstr(0, 0, status.ljust(w - 1), w - 1,
                                curses.A_REVERSE | curses.A_BOLD)
        except curses.error:
            pass

        # log area
        log_top = 1
        log_h = max(1, h - 4)
        with self.lock:
            lines = list(self.wrapped)
        total = len(lines)
        max_scroll = max(0, total - log_h)
        scroll = min(max(0, self.scroll), max_scroll)
        self.scroll = scroll
        start = max(0, total - log_h - scroll)
        view = lines[start:start + log_h]
        for row, (text, kind) in enumerate(view, start=log_top):
            try:
                self.stdscr.addnstr(row, 0, text[:w - 1], w - 1, self._attr(kind))
            except curses.error:
                pass
        if scroll > 0:
            try:
                self.stdscr.addnstr(0, max(0, w - 18), f" [scrollback -{scroll}] ",
                                    17, curses.A_REVERSE | curses.A_BOLD)
            except curses.error:
                pass

        # separator + input + help
        try:
            self.stdscr.addnstr(h - 3, 0, "-" * (w - 1), w - 1, curses.A_DIM)
        except curses.error:
            pass
        prompt = "> "
        avail = max(1, w - len(prompt) - 1)
        shown = self.input_text[-avail:] if len(self.input_text) > avail else self.input_text
        try:
            self.stdscr.addnstr(h - 2, 0, (prompt + shown)[:w - 1], w - 1,
                                curses.A_BOLD)
        except curses.error:
            pass
        cursor_x = min(w - 2, len(prompt) + len(shown))
        try:
            self.stdscr.move(h - 2, max(0, cursor_x))
        except curses.error:
            pass
        help_text = " Enter=send  Ctrl+U=clear  PgUp/PgDn=scroll  Ctrl+C=quit  |  ESP32 Phonon TTS"
        try:
            self.stdscr.addnstr(h - 1, 0, help_text[:w - 1], w - 1, curses.A_DIM)
        except curses.error:
            pass
        self.stdscr.refresh()

    def run(self):
        while self.running:
            while True:
                try:
                    kind, payload = self.q.get_nowait()
                except queue.Empty:
                    break
                if kind == "line":
                    self._handle_device_line(payload)
                else:
                    self.add_log(payload, "error")
                    self.status = "Serial disconnected"

            self._draw()
            try:
                ch = self.stdscr.get_wch()
            except curses.error:
                continue
            except KeyboardInterrupt:
                break

            if isinstance(ch, int):
                if ch == curses.KEY_ENTER:
                    self._send()
                elif ch in (curses.KEY_BACKSPACE,):
                    self.input_text = self.input_text[:-1]
                elif ch == curses.KEY_PPAGE:
                    _, w = self.stdscr.getmaxyx()
                    h, _ = self.stdscr.getmaxyx()
                    self.scroll += max(1, h - 6)
                elif ch == curses.KEY_NPAGE:
                    h, _ = self.stdscr.getmaxyx()
                    self.scroll = max(0, self.scroll - max(1, h - 6))
                elif ch == curses.KEY_HOME:
                    self.scroll = 10 ** 9
                elif ch == curses.KEY_END:
                    self.scroll = 0
                # KEY_RESIZE / other keys: just redraw
                continue

            if ch in ("\n", "\r"):
                self._send()
            elif ch in ("\x7f", "\b"):
                self.input_text = self.input_text[:-1]
            elif ch == "\x15":  # Ctrl+U
                self.input_text = ""
            elif ch in ("\x11", "\x03"):  # Ctrl+Q / Ctrl+C
                break
            elif ch.isprintable() and len(self.input_text) < 400:
                self.input_text += ch

    def shutdown(self):
        self.running = False
        try:
            self.ser.close()
        except Exception:
            pass
        try:
            curses.curs_set(0)
        except curses.error:
            pass


def _curses_main(stdscr, ser, port, baud):
    tui = TtsTui(stdscr, ser, port, baud)
    try:
        tui.run()
    finally:
        tui.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="Interactive terminal TUI for ESP32 Phonon TTS over serial."
    )
    parser.add_argument("port", nargs="?", help="serial port (auto-detect if omitted)")
    parser.add_argument("--baud", type=int, default=115200, help="serial baud (default 115200)")
    args = parser.parse_args()

    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass

    port = args.port or detect_port()
    if not port:
        print("Could not detect an ESP32 serial port. Pass it explicitly, e.g.:", file=sys.stderr)
        print("  python3 tools/tts_tui.py /dev/cu.usbmodem*", file=sys.stderr)
        return 1

    try:
        ser = serial.Serial(port, args.baud, timeout=0.1)
    except Exception as exc:
        print(f"Could not open {port}: {exc}", file=sys.stderr)
        return 1
    try:
        ser.reset_input_buffer()
    except Exception:
        pass
    try:
        curses.wrapper(_curses_main, ser, port, args.baud)
    finally:
        try:
            ser.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
