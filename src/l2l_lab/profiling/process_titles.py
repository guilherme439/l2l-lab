import threading

import psutil


class ProcessTitles:
    """Notes, from a background thread, every title each process under a root process
    shows while it runs, in the order they first appear.

    A process can change its title as it goes: Ray starts its workers as
    `python default_worker.py ...`, titles them `ray::IDLE`, and then after the
    actor or task each one runs, such as `ray::Gamer.play_forever`.
    """

    _POLL_PERIOD_S = 0.5

    def __init__(self, root_pid: int) -> None:
        self._root = psutil.Process(root_pid)
        self._titles: dict[int, dict[str, None]] = {}
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[int, list[str]]:
        """Stop watching, and return the titles seen for each process id."""
        self._stop_event.set()
        self._thread.join()
        return {pid: list(titles) for pid, titles in self._titles.items()}

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._note_titles()
            self._stop_event.wait(self._POLL_PERIOD_S)

    def _note_titles(self) -> None:
        try:
            descendants = self._root.children(recursive=True)
        except psutil.NoSuchProcess:
            return

        for process in descendants:
            try:
                title = " ".join(process.cmdline()).strip()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            if title:
                self._titles.setdefault(process.pid, {})[title] = None
