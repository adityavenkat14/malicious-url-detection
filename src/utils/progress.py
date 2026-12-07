"""Progress reporting helpers (tqdm bars + human-readable ETAs).

Bars are shown only on an interactive terminal by default (``enabled="auto"``). When output is
redirected to a file (background runs, ``*> log``), bars are switched off so log files stay
readable; the timestamped log lines (with ETAs) remain the record of progress.
"""
from __future__ import annotations

import contextlib
import logging
import sys

from tqdm.auto import tqdm


def bars_enabled(setting="auto") -> bool:
    if isinstance(setting, str) and setting.lower() == "auto":
        return bool(getattr(sys.stderr, "isatty", lambda: False)())
    return bool(setting)


def progress(iterable=None, total=None, desc: str = "", enabled="auto", unit: str = "it", **kw):
    """tqdm wrapper; returns a disabled (no-op) bar when progress bars are off."""
    return tqdm(iterable, total=total, desc=desc, unit=unit, disable=not bars_enabled(enabled),
                dynamic_ncols=True, leave=kw.pop("leave", False), **kw)


@contextlib.contextmanager
def logging_with_bars(loggers: list[logging.Logger], enabled="auto"):
    """Route console log lines through tqdm.write so they don't break an active bar (files unaffected)."""
    if not bars_enabled(enabled):
        yield
        return
    from tqdm.contrib.logging import logging_redirect_tqdm

    with logging_redirect_tqdm(loggers=loggers):
        yield


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")
