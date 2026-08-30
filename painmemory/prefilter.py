"""Pre-filter: cheap explicit error signals, checked before embedding.

Ported from the original pain_detector v3. These regexes are tuned to catch
*hard* failures (tracebacks, exit codes, module not found...) while avoiding
known noise (shell cwd notices, ``ffprobe -v error`` used as a legit flag).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .types import Observation

# Tools that never carry meaningful pain signals (host-specific lists are
# passed in by adapters; these are the framework-agnostic defaults).
NOISE_TOOLS = set()

HARD_ERROR_PATTERNS = [
    r"Traceback \(most recent call last\)",
    r"Error: (?!.*-v error)",  # exclude "ffprobe -v error"
    r"Exception:",
    r"exit code: [1-9]",
    r"ModuleNotFoundError",
    r"ImportError",
    r"SyntaxError",
    r"TypeError",
    r"NameError",
    r"FileNotFoundError",
    r"PermissionError",
    r"npm ERR!",
    r"fatal:",
    r"PANIC",
    r"cannot find module",
    r"command not found",
    r"ENOENT",
    r"EPERM",
    r"EACCES",
]

STDERR_NOISE_PATTERNS = [
    r"Shell cwd was reset to.*",
    r"returnCodeInterpretation.*",
]

_PATH_RE_WIN = re.compile(r"[A-Za-z]:[\\/][^\s\"'`*?|<>]+")
_PATH_RE_UNIX = re.compile(r"/(?:home|Users|tmp|var|etc|opt|usr)/[^\s\"'`*?|<>]+")


def strip_stderr_noise(stderr: str) -> str:
    for pat in STDERR_NOISE_PATTERNS:
        stderr = re.sub(pat, "", stderr)
    return stderr.strip()


def has_error_signal(obs: Observation, skip_tools: set[str] | None = None) -> bool:
    """True when the observation carries an explicit failure signal."""
    if obs.tool in (skip_tools or NOISE_TOOLS):
        return False
    if obs.exit_code != 0:
        return True
    if strip_stderr_noise(obs.stderr):
        return True
    combined = f"{obs.output}\n{obs.stderr}"
    return any(re.search(pat, combined) for pat in HARD_ERROR_PATTERNS)


def extract_file_paths(text: str) -> list[str]:
    paths = [m.group(0) for m in _PATH_RE_WIN.finditer(text)]
    paths += [m.group(0) for m in _PATH_RE_UNIX.finditer(text)]
    return paths


def any_path_under_cwd(paths: list[str], cwd: Path | None = None) -> bool:
    """True if any extracted path lives under ``cwd``.

    Used to raise the match threshold when a tool touches files outside the
    current project — cross-project hits are noisier, so they must be closer.
    """
    if not paths:
        return False
    cwd = Path(os.path.abspath(cwd or Path.cwd()))
    for p in paths:
        try:
            abs_path = Path(os.path.abspath(p))
            if abs_path.is_relative_to(cwd):
                return True
        except (ValueError, OSError):
            pass
    return False
