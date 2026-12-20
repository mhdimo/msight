"""Clean monochrome / Nsight-green ASCII banner and terminal pipeline bar."""

from __future__ import annotations

import os
import sys

_RESET = "\033[0m"
_BOLD = "\033[1m"
_NSIGHT_GREEN = "\033[38;5;112m"
_RED = "\033[38;5;167m"
_AMBER = "\033[38;5;179m"
_DIM = "\033[38;5;244m"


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
    art = [
        "███╗   ███╗███████╗██╗ ██████╗ ██╗  ██╗████████╗",
        "████╗ ████║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝",
        "██╔████╔██║███████╗██║██║  ███╗███████║   ██║   ",
        "██║╚██╔╝██║╚════██║██║██║   ██║██╔══██║   ██║   ",
        "██║ ╚═╝ ██║███████║██║╚██████╔╝██║  ██║   ██║   ",
        "╚═╝     ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝   ",
    ]
    sub = f"Metal GPU Systems & Compute Profiler  v{version}"
    if c:
        lines = [f"{_BOLD}{_NSIGHT_GREEN}{line}{_RESET}" for line in art]
        lines.append(f"{_DIM}{sub}{_RESET}")
        return "\n".join(lines)
    return "\n".join(art + [sub])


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
            f"{_NSIGHT_GREEN}{'█' * a_n}{_RESET}"
            f"{_RED}{'▓' * c_n}{_RESET}"
            f"{_AMBER}{'░' * d_n}{_RESET}"
        )
        legend = f"{_NSIGHT_GREEN}█ Active {active_pct:.1f}%{_RESET}  {_RED}▓ CPU-Starved {cpu_starved_pct:.1f}%{_RESET}  {_AMBER}░ Driver {driver_gap_pct:.1f}%{_RESET}"
    else:
        bar = f"{'#' * a_n}{'-' * c_n}{'.' * d_n}"
        legend = f"Active {active_pct:.1f}% | CPU-Starved {cpu_starved_pct:.1f}% | Driver {driver_gap_pct:.1f}%"
    return f"  [{bar}]  {legend}"
