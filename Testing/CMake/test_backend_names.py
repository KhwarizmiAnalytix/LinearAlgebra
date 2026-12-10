# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Compile checks for callers that use the current GPU backend names."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("CUDA", "HIP", "METAL")
SOURCE = """
#include "include/common/backend.h"

template <linalg::linalg_backend> struct operation;
template <> struct operation<linalg::linalg_backend::{current}>
{{
    static int apply() {{ return 0; }}
}};

int main()
{{
    return operation<linalg::linalg_backend::{used}>::apply();
}}
"""


def find_compiler() -> str | None:
    """Return the compiler from CXX, or a default one when CXX is unset."""
    requested = os.environ.get("CXX")
    if requested:
        # A compiler CI asked for must exist; falling back would hide the mistake.
        compiler = shutil.which(requested)
        if not compiler:
            raise RuntimeError(f"CXX compiler {requested!r} was not found")
        return compiler
    candidates = ("c++", "clang++", "g++")
    return next((path for name in candidates if (path := shutil.which(name))), None)


COMPILER = find_compiler()
DRIVER = Path(COMPILER).stem.lower() if COMPILER else ""
IS_CL = DRIVER == "cl"
IS_MSVC_STYLE = DRIVER in ("cl", "clang-cl")


@unittest.skipUnless(COMPILER, "A C++ compiler is required")
class BackendNameTests(unittest.TestCase):
    def compile(self, name: str, *flags: str) -> tuple[bool, str]:
        """Compile one caller and return (succeeded, diagnostics)."""
        assert COMPILER is not None
        if IS_MSVC_STYLE:
            command = [COMPILER, "/nologo", "/Zs", "/std:c++20", "/W4", f"/I{ROOT}"]
        else:
            command = [COMPILER, "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra"]
            command += ["-Wpedantic", f"-I{ROOT}"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "caller.cpp"
            source.write_text(SOURCE.format(current=name, used=name), encoding="utf-8")
            result = subprocess.run(
                [*command, *flags, str(source)],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
        return result.returncode == 0, result.stdout + result.stderr

    def warnings_as_errors(self) -> list[str]:
        return ["/WX"] if IS_MSVC_STYLE else ["-Werror"]

    def test_current_names_compile_without_warnings(self) -> None:
        for name in NAMES:
            with self.subTest(name=name):
                succeeded, output = self.compile(name, *self.warnings_as_errors())
                self.assertTrue(succeeded, output)

    @unittest.skipUnless(IS_CL, "/sdl is specific to cl")
    def test_sdl_accepts_current_names(self) -> None:
        for name in NAMES:
            with self.subTest(name=name):
                succeeded, output = self.compile(name, "/sdl")
                self.assertTrue(succeeded, output)


if __name__ == "__main__":
    unittest.main()
