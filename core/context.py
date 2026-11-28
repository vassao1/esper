from __future__ import annotations

from dataclasses import dataclass

import psutil
import win32gui
import win32process


@dataclass(frozen=True)
class WindowContext:
    """Snapshot da janela em primeiro plano no Windows."""

    active_process: str
    window_title: str
    pid: int = 0


_pid_name_cache: dict[int, str] = {}


def get_active_window() -> WindowContext:
    """Retorna o executável (em minúsculas) e o título da janela atualmente em foco."""
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return WindowContext(active_process="", window_title="", pid=0)

    try:
        window_title = win32gui.GetWindowText(hwnd) or ""
    except Exception:
        window_title = ""

    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
    except Exception:
        return WindowContext(active_process="", window_title=window_title, pid=0)

    if pid <= 0:
        return WindowContext(active_process="", window_title=window_title, pid=0)

    proc_name = _pid_name_cache.get(pid)
    if proc_name is None:
        try:
            proc_name = psutil.Process(pid).name().lower()
            if len(_pid_name_cache) > 256:
                _pid_name_cache.clear()
            _pid_name_cache[pid] = proc_name
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            proc_name = ""

    return WindowContext(
        active_process=proc_name,
        window_title=window_title,
        pid=pid,
    )


if __name__ == "__main__":
    import time

    print("Monitorando janela ativa (Ctrl+C para sair)...")
    last: WindowContext | None = None
    try:
        while True:
            ctx = get_active_window()
            if ctx != last:
                print(f"[{ctx.active_process or 'desconhecido'}] {ctx.window_title}")
                last = ctx
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nEncerrando...")
