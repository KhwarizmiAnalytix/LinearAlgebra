# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Run a lint-tool adapter for lintrunner, working around Windows differences.

Usage (from .lintrunner.toml): python3 -m Scripts.lint_adapter ADAPTER [ARGS...]

Elsewhere this only replaces itself with ``python -m lint_tool.adapters.ADAPTER``.
On Windows the adapters need help in these ways:

* lintrunner's working directory and file names are verbatim (``\\\\?\\C:\\...``),
  which cmd.exe rejects, and several adapters split their arguments or output on
  ":". Adapters run from the plain directory and get relative file names.
* Git stores LF but checks files out with CRLF. Adapters that judge file contents
  see the bytes Git would commit; proposed fixes keep the file's own line endings.
* Windows tools end lines with CRLF, which the adapters' output patterns do not
  match, so findings would be dropped silently. Adapters read LF instead.
* clang-tidy's header filters only allow "/", so no header would ever match.
* grep and sed come from Git, and the binaries s3_init downloads elsewhere come
  from PyPI at the same version.
* Every file looks executable, so the executable bit is read from the Git index.
"""

from __future__ import annotations

import json
import os
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any, Optional

# Adapters that judge the text of each file on its own.
CONTENT_ADAPTERS = {
    "clangformat_linter",
    "cmake_format_linter",
    "editorconfig_checker_linter",
    "grep_linter",
    "newlines_linter",
    "shellcheck_linter",
}
# Adapters that match line endings in a tool's captured output.
PARSING_ADAPTERS = {
    "actionlint_linter",
    "clangtidy_linter",
    "cmake_linter",
    "cppcheck_linter",
    "flake8_linter",
    "mypy_linter",
    "pyrefly_linter",
}
PARSE_OPTION = "--parse-crlf"
HEADER_FILTERS = ("--header-filter=", "--exclude-header-filter=")
# PyPI equivalents of the binaries pinned in lint-tool's s3_init_config.json.
BINARY_PACKAGES = {
    "clang-format": "clang-format==19.1.4",
    "actionlint": "actionlint-py==1.7.7.24",
}
# CreateProcess allows 32767 characters, and grep and ec repeat the file names.
MAX_ARGUMENT_CHARACTERS = 24000


def plain_path(path: str) -> str:
    """Remove the Windows verbatim prefix, which many tools cannot handle."""
    return path.removeprefix("\\\\?\\").removeprefix("//?/")


def expand_arguments(arguments: list[str]) -> tuple[list[str], list[str]]:
    """Split adapter arguments into options and the file names lintrunner listed."""
    options: list[str] = []
    files: list[str] = []
    for argument in arguments:
        if argument.startswith("@"):
            listing = Path(plain_path(argument[1:])).read_text(encoding="utf-8")
            files.extend(listing.splitlines())
        elif argument != "--":
            options.append(argument)
    return options, files


def relative_path(path: str, root: Path) -> str:
    """Return path relative to root with forward slashes."""
    return Path(os.path.relpath(plain_path(path), root)).as_posix()


def batches(files: list[str]) -> list[list[str]]:
    """Split files so that each batch fits on a Windows command line."""
    result: list[list[str]] = []
    size = MAX_ARGUMENT_CHARACTERS
    for file in files:
        if size + len(file) + 3 > MAX_ARGUMENT_CHARACTERS:
            result.append([])
            size = 0
        result[-1].append(file)
        size += len(file) + 3
    return result


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, check=False
    )
    return result.stdout.decode("utf-8", errors="replace")


class LineEndings:
    """Which files Git converts to LF when they are committed."""

    def __init__(self, root: Path) -> None:
        self._auto = _git(root, "config", "core.autocrlf").strip() in ("true", "input")
        self._tracked: dict[str, tuple[str, str]] = {}
        for entry in _git(root, "ls-files", "--eol", "-z").split("\0"):
            fields, separator, path = entry.partition("\t")
            if separator:
                index, _, attribute = fields.split(None, 2)
                self._tracked[path] = (index, attribute.strip())

    def normalized(self, path: str) -> bool:
        """Return whether committing path would turn its CRLFs into LFs."""
        index, attribute = self._tracked.get(path, ("i/none", "attr/"))
        if attribute == "attr/-text" or index == "i/-text":
            return False
        automatic = "text=auto" in attribute
        explicit = not automatic and ("text" in attribute or "eol=" in attribute)
        # Git leaves a file alone when its committed version already has CRLFs.
        if index in ("i/crlf", "i/mixed"):
            return explicit
        return explicit or automatic or self._auto


def committed_bytes(content: bytes, normalized: bool) -> bytes:
    """Return content as Git would commit it."""
    if normalized and b"\0" not in content:
        return content.replace(b"\r\n", b"\n")
    return content


def mirror(root: Path, directory: Path, files: list[str], endings: LineEndings) -> None:
    """Copy files, as Git would commit them, and the root configuration files."""
    for configuration in root.iterdir():
        is_configuration = configuration.name.startswith(".") and (
            configuration.is_file()
        )
        if is_configuration and configuration.name != ".git":
            shutil.copyfile(configuration, directory / configuration.name)
    for file in files:
        target = directory / file
        target.parent.mkdir(parents=True, exist_ok=True)
        content = (root / file).read_bytes()
        target.write_bytes(committed_bytes(content, endings.normalized(file)))


def executable_files(root: Path) -> set[str]:
    """Return the files whose executable bit is set in the Git index."""
    entries = _git(root, "ls-files", "--stage", "-z").split("\0")
    return {
        entry.partition("\t")[2] for entry in entries if entry.startswith("100755 ")
    }


def reportable(
    message: dict[str, Any], root: Path, executable: Optional[set[str]]
) -> bool:
    """Return whether message is real; executable is None for other adapters."""
    replacement = message.get("replacement")
    if replacement is not None and replacement == message.get("original"):
        # Applying a fix that changes nothing could undo another linter's fix.
        return False
    path = message.get("path")
    return executable is None or not path or relative_path(path, root) in executable


def restore_endings(text: Optional[str], crlf: bool) -> Optional[str]:
    """Give text the line endings of the file it describes."""
    if text is None or not crlf:
        return text
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def translate(
    message: dict[str, Any],
    root: Path,
    run_root: Path,
    names: dict[str, str],
    endings: LineEndings,
) -> dict[str, Any]:
    """Make an adapter's message describe the file lintrunner asked about."""
    line = message.get("line")
    if line is not None and line < 1:
        message["line"] = None  # lintrunner rejects ec's -1 for "whole file".
    path = message.get("path")
    if not path:
        return message
    absolute = os.path.normpath(os.path.join(run_root, plain_path(path)))
    try:
        relative = relative_path(absolute, run_root)
    except ValueError:  # A different drive cannot be one of our files.
        return message
    message["path"] = names.get(relative, path)
    target = root / relative
    if message.get("replacement") is not None and target.is_file():
        crlf = endings.normalized(relative) and b"\r\n" in target.read_bytes()
        for field in ("original", "replacement"):
            message[field] = restore_endings(message.get(field), crlf)
    return message


def script_directories() -> list[str]:
    """Return the directories where pip puts console programs."""
    directories = [sysconfig.get_path("scripts")]
    user_scheme = f"{os.name}_user"
    if user_scheme in sysconfig.get_scheme_names():
        directories.append(sysconfig.get_path("scripts", user_scheme))
    return directories


def find_binary(name: str) -> Optional[str]:
    """Find a program installed by pip, preferring the running interpreter's."""
    search = os.pathsep.join([*script_directories(), os.environ.get("PATH", "")])
    return shutil.which(name, path=search)


def resolve_binary(option: str, root: Path) -> str:
    """Point --binary=.lintbin/NAME at the program installed from PyPI."""
    prefix, separator, value = option.partition("=")
    if prefix != "--binary" or not separator:
        return option
    name = Path(value).name
    if name not in BINARY_PACKAGES or Path(value).parent.name != ".lintbin":
        return option
    # Keep an absolute path on failure so the adapter reports the missing program.
    return f"--binary={find_binary(name) or root / '.lintbin' / (name + '.exe')}"


def environment(root: Path) -> dict[str, str]:
    """Return the environment Unix-oriented adapters expect."""
    result = dict(os.environ)
    result["PYTHONUTF8"] = "1"
    result["MSYS"] = "noglob"  # Git's grep and sed must not expand patterns.
    tools = script_directories()
    git = _git(root, "--exec-path").strip()
    if git:
        # GIT/<arch>/libexec/git-core -> GIT/usr/bin
        tools.append(str(Path(git).parents[2] / "usr" / "bin"))
    # Appended, so that Git's find and sort do not shadow the Windows ones.
    result["PATH"] = os.pathsep.join([result.get("PATH", ""), *tools])
    return result


def normalize_captured(result: Any) -> Any:
    """Convert the CRLFs in a completed process's captured output to LFs."""
    for stream in ("stdout", "stderr"):
        output = getattr(result, stream, None)
        if isinstance(output, bytes):
            setattr(result, stream, output.replace(b"\r\n", b"\n"))
        elif isinstance(output, str):
            setattr(result, stream, output.replace("\r\n", "\n"))
    return result


def portable_filter(argument: Any) -> Any:
    """Let clang-tidy's header filters match both kinds of path separator."""
    if not isinstance(argument, str) or not argument.startswith(HEADER_FILTERS):
        return argument
    option, _, pattern = argument.partition("=")
    pattern = pattern.replace("\\\\", "/").replace("/", "[\\\\/]")
    return f"{option}={pattern}"


def run_parsing_adapter(module: str, arguments: list[str]) -> None:
    """Run an adapter in this process with portable tool arguments and output."""
    original = subprocess.run

    def run_portably(command: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(command, list):
            command = [portable_filter(argument) for argument in command]
        return normalize_captured(original(command, *args, **kwargs))

    vars(subprocess)["run"] = run_portably
    # Adapters must not import this directory's modules by accident.
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != here]
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def adapter_command(module: str) -> list[str]:
    """Return the command that starts an adapter."""
    if module.rpartition(".")[2] in PARSING_ADAPTERS:
        script = plain_path(str(Path(__file__).resolve()))
        return [sys.executable, script, PARSE_OPTION, module]
    return [sys.executable, "-m", module]


def run(module: str, arguments: list[str], root: Path) -> int:
    """Run an adapter the way Windows needs it and translate what it prints."""
    adapter = module.rpartition(".")[2]
    options, files = expand_arguments(arguments)
    listed = any(argument.startswith("@") for argument in arguments)
    names = {relative_path(file, root): file for file in files}
    endings = LineEndings(root)
    executable = executable_files(root) if adapter == "exec_linter" else None
    options = [resolve_binary(option, root) for option in options]
    status = 0
    with tempfile.TemporaryDirectory() as temporary:
        run_root = root
        if adapter in CONTENT_ADAPTERS:
            run_root = Path(temporary).resolve()
            mirror(root, run_root, list(names), endings)
        for batch in batches(list(names)) if listed else [[]]:
            command = [*adapter_command(module), *options]
            if batch:
                command += ["--", *batch]
            result = subprocess.run(
                command,
                cwd=run_root,
                env=environment(root),
                stdout=subprocess.PIPE,
                check=False,
            )
            status = status or result.returncode
            for output in result.stdout.decode("utf-8").splitlines():
                try:
                    message = json.loads(output)
                except json.JSONDecodeError:
                    print(output)
                    continue
                if isinstance(message, dict):
                    message = translate(message, root, run_root, names, endings)
                    if not reportable(message, root, executable):
                        continue
                print(json.dumps(message), flush=True)
    return status


def initialize(arguments: list[str], root: Path) -> int:
    """Install from PyPI what s3_init downloads on other platforms."""
    values = dict(
        argument[2:].split("=", 1) for argument in arguments if "=" in argument
    )
    package = BINARY_PACKAGES[values["linter"]]
    command = [sys.executable, "-m", "lint_tool.adapters.pip_init"]
    command += [f"--dry-run={values.get('dry-run', '0')}", package]
    return subprocess.run(
        command, cwd=root, env=environment(root), check=False
    ).returncode


def main(arguments: list[str]) -> int:
    """Run the adapter named by the first argument."""
    if not arguments:
        print("usage: python3 -m Scripts.lint_adapter ADAPTER [ARGS...]")
        return 2
    adapter, *rest = arguments
    if adapter == PARSE_OPTION:
        run_parsing_adapter(rest[0], rest[1:])
        return 0
    module = f"lint_tool.adapters.{adapter}"
    if os.name != "nt":
        os.execv(sys.executable, [sys.executable, "-m", module, *rest])
    root = Path(plain_path(os.getcwd()))
    if adapter == "s3_init":
        return initialize(rest, root)
    return run(module, rest, root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
