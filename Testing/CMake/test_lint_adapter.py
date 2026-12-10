# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Checks for the launcher that makes lint-tool adapters work on Windows.

The Windows behavior is exercised on every platform through stand-in adapters, so
these tests need neither lint-tool nor lintrunner.
"""

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "lint_adapter", ROOT / "Scripts/lint_adapter.py"
)
assert SPEC is not None and SPEC.loader is not None
lint_adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lint_adapter)

# Reports what an adapter sees, and proposes to append a line to every file.
CONTENT_STAND_IN = """
import json, os, sys
for name in sys.argv[sys.argv.index("--") + 1:]:
    with open(name, "rb") as file:
        content = file.read()
    print(json.dumps({
        "path": name, "line": -1, "name": "seen", "description": repr(content),
        "original": content.decode(), "replacement": content.decode() + "end\\n",
        "has_config": os.path.exists(".clang-format"), "utf8": sys.flags.utf8_mode,
    }))
"""
# Matches a tool's output the way several lint-tool adapters do.
PARSING_STAND_IN = """
import json, re, subprocess, sys
tool = "import sys; sys.stdout.buffer.write(b'a.py:3: wrong  [code]\\\\r\\\\n')"
output = subprocess.run([sys.executable, "-c", tool], capture_output=True).stdout
for match in re.finditer(r"(?m)^(.*?):(\\d+): (.*)\\s(\\[.*\\])$", output.decode()):
    print(json.dumps({"path": match[1], "line": int(match[2]), "name": match[4]}))
"""


class LintAdapterTests(unittest.TestCase):
    """Check the lint adapter’s tool discovery and invocation contracts."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "repository"
        self.root.mkdir()
        self.git("init", "-q")
        self.git("config", "core.autocrlf", "true")
        self.git("config", "core.safecrlf", "false")
        modules = Path(temporary.name).resolve() / "modules"
        modules.mkdir()
        path = os.pathsep.join([str(modules), os.environ.get("PYTHONPATH", "")])
        environment = patch.dict(os.environ, {"PYTHONPATH": path})
        environment.start()
        self.addCleanup(environment.stop)
        self.modules = modules

    def git(self, *arguments: str) -> None:
        subprocess.run(
            ["git", *arguments], cwd=self.root, check=True, capture_output=True
        )

    def add(self, name: str, content: bytes, *, track: bool = True) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        if track:
            self.git("add", name)
        return path

    def run_adapter(
        self, name: str, source: str, *files: str | Path
    ) -> tuple[int, list[dict[str, Any]]]:
        """Run a stand-in adapter on files and return (status, messages)."""
        (self.modules / f"{name}.py").write_text(source, encoding="utf-8")
        listing = self.modules / "paths.txt"
        listing.write_text("\n".join(map(str, files)), encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = lint_adapter.run(name, ["--", f"@{listing}"], self.root)
        lines = output.getvalue().splitlines()
        return status, [json.loads(line) for line in lines]

    def test_verbatim_prefixes_are_removed(self) -> None:
        for path, expected in (
            ("\\\\?\\C:\\a b\\c.h", "C:\\a b\\c.h"),
            ("//?/C:/a/c.h", "C:/a/c.h"),
            ("relative/c.h", "relative/c.h"),
            ("/usr/c.h", "/usr/c.h"),
        ):
            with self.subTest(path=path):
                self.assertEqual(lint_adapter.plain_path(path), expected)

    def test_content_adapters_see_lf_and_fixes_keep_crlf(self) -> None:
        path = self.add("src/a.cpp", b"one\r\ntwo\r\n")
        _, [message] = self.run_adapter("newlines_linter", CONTENT_STAND_IN, path)
        self.assertEqual(message["description"], repr(b"one\ntwo\n"))
        self.assertEqual(message["original"], "one\r\ntwo\r\n")
        self.assertEqual(message["replacement"], "one\r\ntwo\r\nend\r\n")
        self.assertEqual(path.read_bytes(), b"one\r\ntwo\r\n")

    def test_lf_files_keep_lf(self) -> None:
        path = self.add("a.txt", b"one\n")
        _, [message] = self.run_adapter("newlines_linter", CONTENT_STAND_IN, path)
        self.assertEqual(message["replacement"], "one\nend\n")

    def test_untracked_files_are_treated_as_git_would_add_them(self) -> None:
        path = self.add("new.txt", b"one\r\n", track=False)
        _, [message] = self.run_adapter("newlines_linter", CONTENT_STAND_IN, path)
        self.assertEqual(message["description"], repr(b"one\n"))

    def test_committed_crlf_is_still_reported(self) -> None:
        self.git("config", "core.autocrlf", "false")
        path = self.add("a.txt", b"one\r\n")
        self.git("config", "core.autocrlf", "true")
        _, [message] = self.run_adapter("newlines_linter", CONTENT_STAND_IN, path)
        self.assertEqual(message["description"], repr(b"one\r\n"))

    def test_crlf_is_reported_when_git_would_commit_it(self) -> None:
        self.git("config", "core.autocrlf", "false")
        path = self.add("new.txt", b"one\r\n", track=False)
        _, [message] = self.run_adapter("newlines_linter", CONTENT_STAND_IN, path)
        self.assertEqual(message["description"], repr(b"one\r\n"))

    def test_attributes_override_autocrlf(self) -> None:
        self.add(".gitattributes", b"*.raw -text\n*.lf text eol=lf\n")
        raw = self.add("a.raw", b"one\r\n")
        self.git("config", "core.autocrlf", "false")
        text = self.add("a.lf", b"one\r\n")
        _, messages = self.run_adapter("newlines_linter", CONTENT_STAND_IN, raw, text)
        seen = {Path(m["path"]).name: m["description"] for m in messages}
        self.assertEqual(seen, {"a.raw": repr(b"one\r\n"), "a.lf": repr(b"one\n")})

    def test_binary_content_is_never_converted(self) -> None:
        content = b"\0binary\r\n"
        self.assertEqual(lint_adapter.committed_bytes(content, True), content)

    def test_messages_name_the_path_lintrunner_gave(self) -> None:
        path = self.add("docs/a b.md", b"x\r\n")
        given = f"\\\\?\\{path}" if os.name == "nt" else str(path)
        _, [message] = self.run_adapter("newlines_linter", CONTENT_STAND_IN, given)
        self.assertEqual(message["path"], given)
        self.assertIsNone(message["line"], "lintrunner rejects line -1")
        self.assertEqual(message["utf8"], 1)

    def test_content_adapters_find_root_configuration(self) -> None:
        self.add(".clang-format", b"BasedOnStyle: LLVM\n")
        path = self.add("a.cpp", b"int a;\n")
        _, [message] = self.run_adapter("clangformat_linter", CONTENT_STAND_IN, path)
        self.assertTrue(message["has_config"])

    def test_other_adapters_see_the_files_in_place(self) -> None:
        path = self.add("a.py", b"one\r\n")
        _, [message] = self.run_adapter("gha_linter", CONTENT_STAND_IN, path)
        self.assertEqual(message["description"], repr(b"one\r\n"))

    def test_crlf_tool_output_does_not_hide_findings(self) -> None:
        path = self.add("a.py", b"x\n")
        # Control: without the launcher's help this pattern loses the finding.
        _, missed = self.run_adapter("gha_linter", PARSING_STAND_IN, path)
        self.assertEqual(missed, [])
        _, [message] = self.run_adapter("mypy_linter", PARSING_STAND_IN, path)
        self.assertEqual((message["path"], message["line"]), (str(path), 3))
        self.assertEqual(message["name"], "[code]")

    def test_executable_bit_comes_from_the_index(self) -> None:
        plain = self.add("Scripts/plain.py", b"x\n")
        marked = self.add("Scripts/marked.py", b"x\n")
        self.git("update-index", "--chmod=+x", "Scripts/marked.py")
        _, messages = self.run_adapter("exec_linter", CONTENT_STAND_IN, plain, marked)
        self.assertEqual([m["path"] for m in messages], [str(marked)])

    def test_header_filters_accept_both_separators(self) -> None:
        root = "C:\\work\\my-repo"
        argument = f"--header-filter=^{re.escape(root)}/(include|src)/.*"
        pattern = lint_adapter.portable_filter(argument).partition("=")[2]
        for path, expected in (
            ("C:\\work\\my-repo\\include\\a.h", True),
            ("C:/work/my-repo/include/a.h", True),
            ("C:\\work\\my-repo\\ThirdParty\\a.h", False),
            ("C:\\work\\other\\include\\a.h", False),
        ):
            with self.subTest(path=path):
                self.assertEqual(bool(re.search(pattern, path)), expected)
        self.assertEqual(lint_adapter.portable_filter("-p=a/b"), "-p=a/b")

    def test_fixes_that_change_nothing_are_dropped(self) -> None:
        path = self.add("a.py", b"x\n")
        source = CONTENT_STAND_IN.replace(' + "end\\n"', "")
        self.assertNotEqual(source, CONTENT_STAND_IN)
        _, messages = self.run_adapter("gha_linter", source, path)
        self.assertEqual(messages, [])

    def test_long_file_lists_fit_on_a_command_line(self) -> None:
        files = [f"directory/file_{index:05}.cpp" for index in range(3000)]
        batches = lint_adapter.batches(files)
        self.assertEqual([file for batch in batches for file in batch], files)
        for batch in batches:
            self.assertLess(len(subprocess.list2cmdline(batch)), 32767)
        self.assertEqual(lint_adapter.batches([]), [])

    def test_failures_are_propagated(self) -> None:
        path = self.add("a.txt", b"x\n")
        status, _ = self.run_adapter(
            "gha_linter", "import sys\nsys.exit(3)\n", str(path)
        )
        self.assertEqual(status, 3)

    def test_binaries_resolve_to_installed_programs(self) -> None:
        with patch.object(lint_adapter, "find_binary", return_value="C:/x/tool.exe"):
            for option, expected in (
                ("--binary=.lintbin/clang-format", "--binary=C:/x/tool.exe"),
                ("--binary=.lintbin/actionlint", "--binary=C:/x/tool.exe"),
                ("--binary=clang-tidy", "--binary=clang-tidy"),
                ("--config=.lintbin/clang-format", "--config=.lintbin/clang-format"),
            ):
                with self.subTest(option=option):
                    actual = lint_adapter.resolve_binary(option, self.root)
                    self.assertEqual(actual, expected)

    @unittest.skipIf(os.name == "nt", "Other platforms run adapters unchanged")
    def test_other_platforms_replace_the_process_unchanged(self) -> None:
        arguments = ["grep_linter", "--pattern=x", "--", "@paths"]
        execute = patch.object(lint_adapter.os, "execv", side_effect=SystemExit)
        with execute as execv, self.assertRaises(SystemExit):
            lint_adapter.main(arguments)
        execv.assert_called_once_with(
            sys.executable,
            [sys.executable, "-m", "lint_tool.adapters.grep_linter", *arguments[1:]],
        )

    def test_configuration_uses_the_shared_logging_launcher(self) -> None:
        text = (ROOT / ".lintrunner.toml").read_text(encoding="utf-8")
        direct = set(re.findall(r"'lint_tool\.adapters\.(\w+)'", text))
        self.assertEqual(direct, {"pip_init"})
        self.assertIn("lint_tool.launcher", text)
        self.assertNotIn("Scripts.lint_adapter", text)


if __name__ == "__main__":
    unittest.main()
