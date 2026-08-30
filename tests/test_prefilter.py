"""Pre-filter: explicit error signal detection."""

from painmemory.prefilter import (
    any_path_under_cwd,
    extract_file_paths,
    has_error_signal,
    strip_stderr_noise,
)
from painmemory.types import Observation


def obs(**kw) -> Observation:
    return Observation(tool=kw.pop("tool", "Bash"), **kw)


def test_nonzero_exit_is_error():
    assert has_error_signal(obs(exit_code=1))


def test_stderr_is_error():
    assert has_error_signal(obs(stderr="npm ERR! missing script: build"))


def test_traceback_in_output_is_error():
    assert has_error_signal(obs(output="Traceback (most recent call last): ..."))


def test_success_is_not_error():
    assert not has_error_signal(obs(exit_code=0, output="all tests passed"))


def test_error_word_in_content_is_not_enough():
    # "Error:" only as part of a legit ffprobe flag list must not fire
    assert not has_error_signal(obs(output="ffprobe -v error -show_streams file.mp4"))


def test_stderr_noise_stripped():
    assert strip_stderr_noise("Shell cwd was reset to C:/x") == ""


def test_skip_tools_never_error():
    assert not has_error_signal(obs(tool="Grep", output="ENOENT"), skip_tools={"Grep"})


def test_extract_file_paths_windows_and_unix():
    text = "edit D:/work/pipeline/stage2.py and /home/user/x.py"
    paths = extract_file_paths(text)
    assert any(p.lower().startswith("d:") for p in paths)
    assert any(p.startswith("/home/user") for p in paths)


def test_any_path_under_cwd(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    assert any_path_under_cwd([str(proj / "a.py")], cwd=proj)
    assert not any_path_under_cwd(["C:/elsewhere/a.py"], cwd=proj)
    assert not any_path_under_cwd([], cwd=proj)
