"""ANSI-aware ASCII art banner (Apple Silicon GPU model + msight wordmark) and terminal bars."""

from __future__ import annotations

import os
import sys

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[38;5;39m"
_BLUE = "\033[38;5;75m"
_INDIGO = "\033[38;5;105m"
_PURPLE = "\033[38;5;141m"
_GREEN = "\033[38;5;42m"
_RED = "\033[38;5;203m"
_AMBER = "\033[38;5;214m"
_SLATE = "\033[38;5;245m"


def use_color(stream=None) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    s = stream or sys.stdout
    try:
        return bool(s.isatty())
    except Exception:
        return False


def render_banner(version: str = "0.1.0", color: bool | None = None, stream=None) -> str:
    c = use_color(stream) if color is None else color
    chip = [
        "    ┌─────────────────┐",
        "    │ ╔═════════════╗ │",
        "   ═┤ ║ ▓▓ APPLE ▓▓ ║ ├─═",
        "   ═┤ ║ ▒▒ METAL ▒▒ ║ ├─═",
        "   ═┤ ║ ░░  GPU  ░░ ║ ├─═",
        "    │ ╚═════════════╝ │",
        "    └─┬─┬─┬─┬─┬─┬─┬─┬─┘",
    ]
    word = [
        "███╗   ███╗███████╗██╗ ██████╗ ██╗  ██╗████████╗",
        "████╗ ████║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝",
        "██╔████╔██║███████╗██║██║  ███╗███████║   ██║   ",
        "██║╚██╔╝██║╚════██║██║██║   ██║██╔══██║   ██║   ",
        "██║ ╚═╝ ██║███████║██║╚██████╔╝██║  ██║   ██║   ",
        "╚═╝     ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝   ",
        f"Metal GPU Systems & Compute Profiler  v{version}",
    ]
    grad = [_CYAN, _CYAN, _BLUE, _INDIGO, _PURPLE, _SLATE, _SLATE]

    lines = []
    for i in range(len(chip)):
        if c:
            chip_col = _PURPLE if i in (2, 3, 4) else _SLATE
            word_col = grad[i]
            sep = "   " if i in (0, 1, 5, 6) else " "
            lines.append(f"{chip_col}{chip[i]}{_RESET}{sep}{_BOLD if i < 5 else ''}{word_col}{word[i]}{_RESET}")
        else:
            sep = "   " if i in (0, 1, 5, 6) else " "
            lines.append(f"{chip[i]}{sep}{word[i]}")
    return "\n".join(lines)


def print_banner(version: str = "0.1.0", stream=None) -> None:
    s = stream or sys.stderr
    print(render_banner(version=version, stream=s), file=s)
    print("", file=s)


def render_pipeline_bar(
    active_pct: float,
    cpu_starved_pct: float,
    driver_gap_pct: float,
    width: int = 44,
    stream=None,
) -> str:
    c = use_color(stream)
    a_n = max(0, min(width, round(width * active_pct / 100.0)))
    c_n = max(0, min(width - a_n, round(width * cpu_starved_pct / 100.0)))
    d_n = max(0, width - a_n - c_n)
    if c:
        bar = (
            f"{_GREEN}{'█' * a_n}{_RESET}"
            f"{_RED}{'▓' * c_n}{_RESET}"
            f"{_AMBER}{'░' * d_n}{_RESET}"
        )
        legend = f"{_GREEN}█ Active {active_pct:.1f}%{_RESET}  {_RED}▓ CPU-Starved {cpu_starved_pct:.1f}%{_RESET}  {_AMBER}░ Driver {driver_gap_pct:.1f}%{_RESET}"
    else:
        bar = f"{'#' * a_n}{'-' * c_n}{'.' * d_n}"
        legend = f"Active {active_pct:.1f}% | CPU-Starved {cpu_starved_pct:.1f}% | Driver {driver_gap_pct:.1f}%"
    return f"  [{bar}]  {legend}"
