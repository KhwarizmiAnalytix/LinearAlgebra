# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Regression tests for reproducible CI commands and setup failure handling."""

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "Scripts"
SPEC = importlib.util.spec_from_file_location("ci_setup", SCRIPTS / "setup.py")
assert SPEC is not None and SPEC.loader is not None
setup = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    SPEC.loader.exec_module(setup)
Configuration = next(
    value
    for name, value in vars(setup).items()
    if name.endswith("Configuration") and isinstance(value, type)
)
Flags = next(
    value
    for name, value in vars(setup).items()
    if name.endswith("Flags") and isinstance(value, type)
)
cli = setup.cli_helper


def workflow_options(text: str, script: str = "Scripts/setup.py") -> list[str]:
    """Return the long options each command running script in a workflow uses."""
    options, continued = [], False
    for line in text.splitlines():
        command = line.strip()
        _, invocation, arguments = command.partition(script)
        if invocation:
            command = arguments
        elif not (continued and command.startswith(("--", '"--'))):
            continued = False
            continue
        continued = True
        options.extend(re.findall(r'(?:^|\s)"?(--[^\s"]+)', command))
    return options


class SetupCliTests(unittest.TestCase):
    """Exercise setup commands, option parsing, and workflow compatibility."""

    def setUp(self) -> None:
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def flags(self, *arguments: str) -> tuple[dict[str, str], str]:
        with patch.object(setup.importlib.util, "find_spec", return_value=object()):
            flags = Flags(setup.parse_args(list(arguments)))
        command: list[str] = []
        build_type = flags.create_cmake_flags(
            command, flags.requested_build_type or "Release", "Windows"
        )
        definitions = dict(argument[2:].split("=", 1) for argument in command)
        return definitions, str(build_type)

    def configuration(self, *arguments: str) -> Any:
        with (
            patch.object(setup, "check_dependencies", return_value=[]),
            patch.object(setup, "ErrorLogger"),
        ):
            return Configuration(setup.parse_args(list(arguments)))

    def dispatch(self, arguments: list[str]) -> int | None:
        result: int | None = cli.dispatch(
            arguments, ROOT, Flags, Configuration, setup.parse_args
        )
        return result

    def test_help_does_not_require_optional_packages(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(SCRIPTS / "setup.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Official named options", result.stdout)

    def test_named_commands_preserve_arguments_and_exit_status(self) -> None:
        build = ROOT / "build directory"
        arguments = [
            "test",
            "--build-dir",
            str(build),
            "--test-filter",
            "installed package|other",
        ]
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(self.dispatch(arguments), 0)
        run.assert_called_once_with(
            [
                "ctest",
                "--test-dir",
                str(build),
                "-C",
                "Release",
                "--output-on-failure",
                "--no-tests=error",
                "--timeout",
                "300",
                "-R",
                "installed package|other",
            ],
            check=True,
        )
        with patch.object(
            cli.subprocess, "run", side_effect=subprocess.CalledProcessError(7, "ctest")
        ):
            self.assertEqual(self.dispatch(arguments), 7)

    def test_main_named_mode_does_not_construct_legacy_pipeline(self) -> None:
        with (
            patch.object(setup, Configuration.__name__) as constructor,
            patch.object(
                cli.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(5, "cmake"),
            ),
            patch.object(sys, "argv", ["setup.py", "install", "--build-dir", "build"]),
            self.assertRaises(SystemExit) as error,
        ):
            setup.main()
        self.assertEqual(error.exception.code, 5)
        constructor.assert_not_called()

    def test_raw_commands_and_overrides_are_rejected(self) -> None:
        for arguments in (
            ["cmake", "--install", "build"],
            ["ctest", "--test-dir", "build"],
            ["config", "--", "-DCMAKE_BUILD_TYPE=Release"],
            ["config", "-DREPRODUCIBLE_OPTION=OFF"],
        ):
            with (
                self.subTest(arguments=arguments),
                patch.object(cli.subprocess, "run") as run,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                self.dispatch(arguments)
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_named_options_override_dotted_defaults_and_preserve_values(self) -> None:
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(
                self.dispatch(
                    [
                        "config.static",
                        "--compiler=default",
                        "--shared=ON",
                        "--build-type=RelWithDebInfo",
                        "--prefix-path=C:/SDK Folder;D:/Other",
                    ]
                ),
                0,
            )
        command: list[str] = run.call_args.args[0]
        definitions = dict(
            arg[2:].split("=", 1) for arg in command if arg.startswith("-D")
        )
        self.assertEqual(definitions["BUILD_SHARED_LIBS"], "ON")
        self.assertEqual(definitions["CMAKE_BUILD_TYPE"], "RelWithDebInfo")
        self.assertEqual(definitions["CMAKE_PREFIX_PATH"], "C:/SDK Folder;D:/Other")

    def test_requested_phase_failure_stops_pipeline(self) -> None:
        for stage in ("test", "cppcheck", "coverage"):
            with self.subTest(stage=stage):
                config = Mock(source_path=ROOT)
                for method in (
                    "config",
                    "build",
                    "test",
                    "cppcheck",
                    "coverage",
                    "spell",
                    "benchmark",
                ):
                    getattr(config, method).return_value = 0
                config.error_logger.has_errors.return_value = False
                getattr(config, stage).return_value = 9
                with (
                    patch.object(setup, Configuration.__name__, return_value=config),
                    patch.object(sys, "argv", ["setup.py", "config.build.test"]),
                    self.assertRaises(SystemExit) as error,
                ):
                    setup.main()
                self.assertNotEqual(error.exception.code, 0)
                if stage == "cppcheck":
                    config.test.assert_not_called()

    def test_ninja_clang_cl_selects_compiler_without_vs_toolset(self) -> None:
        with patch.object(setup.platform, "system", return_value="Windows"):
            config = self.configuration("config.ninja.clang-cl")
        values = getattr(config, "_" + Configuration.__name__ + "__value")
        self.assertEqual(values["cmake_generator"], "Ninja")
        self.assertEqual(values["cmake_c_compiler"], "-DCMAKE_C_COMPILER=clang-cl")
        self.assertEqual(values["cmake_cxx_compiler"], "-DCMAKE_CXX_COMPILER=clang-cl")

    def test_configure_separates_paths_and_uses_no_shell(self) -> None:
        with patch.object(setup.config_helper.subprocess, "check_call") as run:
            self.assertEqual(
                setup.config_helper.configure_build(
                    "source directory",
                    "build directory",
                    "Ninja",
                    "-DCMAKE_CXX_COMPILER=clang-cl",
                    "-DCMAKE_C_COMPILER=clang-cl",
                    [],
                    "--loglevel=NOTICE",
                    True,
                ),
                0,
            )
        command: list[str] = run.call_args.args[0]
        self.assertEqual(
            command[1:5], ["-S", "source directory", "-B", "build directory"]
        )
        self.assertFalse(run.call_args.kwargs["shell"])
        self.assertNotIn("-DCMAKE_GENERATOR_TOOLSET=ClangCL", command)

    def test_vs_clang_cl_toolset_is_independent_of_token_order(self) -> None:
        for tokens in ("config.vs22.clang-cl", "config.clang-cl.vs22"):
            with (
                self.subTest(tokens=tokens),
                patch.object(setup.platform, "system", return_value="Windows"),
            ):
                config = self.configuration(tokens)
                values = getattr(config, "_" + Configuration.__name__ + "__value")
                with patch.object(setup.config_helper.subprocess, "check_call") as run:
                    setup.config_helper.configure_build(
                        "source",
                        "build",
                        values["cmake_generator"],
                        values["cmake_cxx_compiler"],
                        values["cmake_c_compiler"],
                        [],
                        "--loglevel=NOTICE",
                        False,
                    )
                command: list[str] = run.call_args.args[0]
                self.assertEqual(command[command.index("-T") + 1], "ClangCL")

    def test_build_directory_uses_script_root_and_preserves_existing_files(
        self,
    ) -> None:
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project with spaces"
            (root / "Scripts").mkdir(parents=True)
            try:
                os.chdir(directory)
                with patch.object(setup, "__file__", str(root / "Scripts/setup.py")):
                    config = self.configuration("config.static")
                self.assertEqual(config.source_path, root.resolve())
                values = getattr(config, "_" + Configuration.__name__ + "__value")
                build = root / values["build_folder"]
                build.mkdir()
                (build / "keep.txt").write_text("keep", encoding="utf-8")
                self.assertEqual(Path(config.move_to_build_folder()), build.resolve())
                self.assertEqual(
                    (build / "keep.txt").read_text(encoding="utf-8"), "keep"
                )
            finally:
                os.chdir(original)

    def test_explicit_release_is_respected_with_instrumentation(self) -> None:
        _, build_type = self.flags("config.release.coverage")
        self.assertEqual(build_type, "Release")

    def test_relwithdebinfo_retains_cmake_spelling(self) -> None:
        _, build_type = self.flags("config.relwithdebinfo")
        self.assertEqual(build_type, "RelWithDebInfo")

    def test_cache_backend_when_ci_requires_it(self) -> None:
        if ROOT.name not in ("Numericals", "Profiler", "Solvers"):
            self.skipTest("Additional cache options apply to these three helpers")
        values, _ = self.flags("config.buildcache.icecc")
        prefix = ROOT.name.upper()
        self.assertEqual(values[prefix + "_CACHE_BACKEND"], "buildcache")
        self.assertEqual(values[prefix + "_ENABLE_CACHE"], "ON")
        self.assertEqual(values[prefix + "_ENABLE_ICECC"], "ON")

    def test_combined_sanitizers_are_not_lost(self) -> None:
        values, _ = self.flags("config", "--sanitizer.address", "--sanitizer.undefined")
        self.assertEqual(values["LINALG_SANITIZER_TYPE"], "address,undefined")

    def test_cache_verification_requires_real_hits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            results = [
                Mock(stdout="buildcache clang -c test.cpp"),
                Mock(),
                Mock(),
                Mock(stdout="Direct hits: 0\nLocal hits: 0\nRemote hits: 0\n"),
            ]
            with patch.object(cli.subprocess, "run", side_effect=results):
                self.assertEqual(
                    self.dispatch(
                        [
                            "verifycache",
                            "--build-dir",
                            directory,
                            "--target",
                            "Library",
                        ]
                    ),
                    1,
                )
            results[-1] = Mock(stdout="Direct hits: 2\n")
            with patch.object(cli.subprocess, "run", side_effect=results):
                self.assertEqual(
                    self.dispatch(
                        [
                            "verifycache",
                            "--build-dir",
                            directory,
                            "--target",
                            "Library",
                        ]
                    ),
                    0,
                )

    def test_toolchain_verification_rejects_a_mislabeled_compiler(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            (build / "CMakeCache.txt").write_text(
                "CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8"
            )
            compiler = build / "CMakeFiles/4.1/CMakeCXXCompiler.cmake"
            compiler.parent.mkdir(parents=True)
            compiler.write_text('set(CMAKE_CXX_COMPILER_ID "MSVC")\n', encoding="utf-8")
            self.assertEqual(
                self.dispatch(
                    [
                        "verifytoolchain",
                        "--build-dir",
                        directory,
                        "--compiler",
                        "clang",
                    ]
                ),
                1,
            )
            self.assertEqual(
                self.dispatch(
                    ["verifytoolchain", "--build-dir", directory, "--compiler", "msvc"]
                ),
                0,
            )

    def test_named_bazel_commands_preserve_target_filters_and_failures(self) -> None:
        with (
            patch.object(cli.shutil, "which", return_value="bazel"),
            patch.object(cli.subprocess, "run", return_value=Mock(returncode=0)) as run,
        ):
            self.assertEqual(
                cli.dispatch_bazel(
                    ["test", "--target", "//Testing/...", "--test-output=errors"], ROOT
                ),
                0,
            )
        run.assert_called_once_with(
            ["bazel", "test", "--test_output=errors", "--", "//Testing/..."],
            check=True,
            cwd=ROOT,
        )
        with (
            patch.object(cli.shutil, "which", return_value="bazel"),
            patch.object(
                cli.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(4, "bazel"),
            ),
        ):
            self.assertEqual(cli.dispatch_bazel(["test", "--target", "//..."], ROOT), 4)

    def configure_definitions(self, arguments: list[str]) -> list[str]:
        """Return the -D arguments, in order, of a dispatched configure command."""
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(self.dispatch([*arguments, "--compiler=default"]), 0)
        command: list[str] = run.call_args.args[0]
        return [argument[2:] for argument in command if argument.startswith("-D")]

    def assert_rejected(self, arguments: list[str]) -> None:
        with (
            patch.object(cli.subprocess, "run") as run,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            self.dispatch(arguments)
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_workflow_options_follow_every_continuation_style(self) -> None:
        text = """
        run: >
          python3 "Scripts/setup.py" config --generator Ninja
          --first=ON
          --second="$VALUE"
        run: |
          python Scripts/setup.py config `
            "--third=$env:VALUE" --fourth=ON `
          other-tool --ignored
          --also-ignored
        """
        self.assertEqual(
            workflow_options(text),
            ["--generator", "--first=ON", "--second=", "--third=$env:VALUE"]
            + ["--fourth=ON"],
        )

    def test_workflows_only_use_supported_setup_options(self) -> None:
        for script, bazel in (("setup.py", False), ("setup_bazel.py", True)):
            words = cli.argument_parser(bazel=bazel).format_help().split()
            known = {
                word.strip("[],") for word in words if word.startswith(("--", "[--"))
            }
            for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
                text = workflow.read_text(encoding="utf-8")
                for option in workflow_options(text, f"Scripts/{script}"):
                    name = option.split("=", 1)[0]
                    # Dotted legacy flags are validated by parse_args instead.
                    if "." in name:
                        continue
                    with self.subTest(workflow=workflow.name, option=option):
                        self.assertTrue(name in known, f"not a {script} option")

    def test_ci_configures_every_gpu_backend_through_the_selector(self) -> None:
        text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        selected = {
            option
            for option in workflow_options(text)
            if option.startswith("--gpu-backend=")
        }
        for backend in ("cuda", "hip", "metal"):
            option = f"--gpu-backend={backend}"
            with self.subTest(backend=backend):
                self.assertIn(option, selected)
                self.assertIn(
                    f"LINALG_GPU_BACKEND={backend}",
                    self.configure_definitions(["config", option]),
                )

    def test_removed_gpu_switches_are_rejected(self) -> None:
        for option in ("--cublas=ON", "--rocblas=ON", "--metal=ON"):
            with self.subTest(option=option):
                self.assert_rejected(["config", option])

    def test_unknown_gpu_backend_is_rejected(self) -> None:
        self.assert_rejected(["config", "--gpu-backend=opencl"])

    def assert_fails_visibly(self, arguments: list[str], message: str) -> None:
        """Expect a usage error whose reason survives stdout being discarded."""
        with (
            patch.object(cli.subprocess, "run") as run,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            self.dispatch([*arguments, "--compiler=default"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn(message, stderr.getvalue())
        run.assert_not_called()

    def test_backend_tokens_and_dotted_options_select_the_backend(self) -> None:
        for kind, backends in (("cpu", setup.CPU_BACKENDS), ("gpu", ("cuda", "hip"))):
            for backend in backends:
                for arguments in (
                    [f"config.{backend}"],
                    ["config", backend.upper()],
                    ["config", f"--{kind}_backend.{backend}"],
                ):
                    with self.subTest(arguments=arguments):
                        setting = f"LINALG_{kind.upper()}_BACKEND"
                        tokens = setup.parse_args(arguments)
                        cli.validate_legacy(tokens, Flags, cli.argument_parser())
                        values, _ = self.flags(*arguments)
                        self.assertEqual(values[setting], backend)
                        self.assertIn(
                            f"{setting}={backend}",
                            self.configure_definitions(arguments),
                        )

    def test_backends_default_to_unselected(self) -> None:
        values, _ = self.flags("config.build.test")
        self.assertEqual(values["LINALG_GPU_BACKEND"], "none")
        self.assertNotIn("LINALG_CPU_BACKEND", values)
        values, _ = self.flags("config", "--gpu_backend.none")
        self.assertEqual(values["LINALG_GPU_BACKEND"], "none")

    def test_bare_none_still_selects_the_cache_backend(self) -> None:
        values, _ = self.flags("config.cuda.none")
        self.assertEqual(values["LINALG_CACHE_BACKEND"], "none")
        self.assertEqual(values["LINALG_GPU_BACKEND"], "cuda")

    def test_backend_tokens_select_their_own_build_folder(self) -> None:
        for arguments in (
            ["config.build.test.avx2.vs26.cuda"],
            ["CONFIG.build.test.avx2.vs26.cuda"],
            ["config.vs26", "--cpu_backend.avx2", "--gpu_backend.cuda"],
            ["config.avx2.vs26.cuda", "--cpu_backend.avx2", "--gpu_backend.cuda"],
        ):
            with (
                self.subTest(arguments=arguments),
                patch.object(setup.platform, "system", return_value="Windows"),
            ):
                configuration = self.configuration(*arguments)
                values = getattr(configuration, f"_{Configuration.__name__}__value")
                self.assertEqual(values["build_folder"], "build_vs26_cpu_avx2_gpu_cuda")

    def test_metal_token_requires_macos(self) -> None:
        for arguments in (["config.metal"], ["config", "--gpu_backend.metal"]):
            with (
                self.subTest(arguments=arguments),
                patch.object(setup.platform, "system", return_value="Windows"),
            ):
                self.assert_fails_visibly(arguments, "requires macOS")
            with (
                self.subTest(arguments=arguments, system="Darwin"),
                patch.object(setup.platform, "system", return_value="Darwin"),
            ):
                self.assertIn(
                    "LINALG_GPU_BACKEND=metal", self.configure_definitions(arguments)
                )

    def test_unknown_dotted_backends_are_reported(self) -> None:
        for option, message in (
            ("--gpu_backend.opencl", "Unknown GPU backend 'opencl'"),
            ("--gpu_backend.", "Unknown GPU backend ''"),
            ("--cpu_backend.avx1024", "Unknown CPU backend 'avx1024'"),
            ("--cpu_backend.none", "Unknown CPU backend 'none'"),
        ):
            with self.subTest(option=option):
                self.assert_fails_visibly(["config", option], message)

    def test_conflicting_backends_are_reported(self) -> None:
        for arguments in (
            ["config.cuda.hip"],
            ["config.cuda", "--gpu_backend.none"],
            ["config.avx2.avx512"],
            ["config.sse", "--cpu_backend.avx2"],
        ):
            with self.subTest(arguments=arguments):
                self.assert_fails_visibly(arguments, "Conflicting")

    def test_named_backend_options_override_tokens(self) -> None:
        definitions = self.configure_definitions(
            ["config.cuda.avx2", "--gpu-backend=none", "--cpu-backend=sse"]
        )
        effective = dict(definition.split("=", 1) for definition in definitions)
        self.assertEqual(effective["LINALG_GPU_BACKEND"], "none")
        self.assertEqual(effective["LINALG_CPU_BACKEND"], "sse")

    def test_supported_cxx_standards_are_selected(self) -> None:
        for token, standard in (
            ("cxx20", "20"),
            ("CXX20", "20"),
            ("c++20", "20"),
            ("cxx23", "23"),
            ("c++23", "23"),
        ):
            with self.subTest(token=token):
                values, _ = self.flags("config", token)
                self.assertEqual(values["LINALG_CXX_STANDARD"], standard)

    def test_cxx_standards_before_cxx20_are_rejected(self) -> None:
        for token in ("cxx11", "cxx14", "cxx17", "c++17", "CXX17", "cxx26"):
            with self.subTest(token=token):
                self.assert_fails_visibly(
                    [f"config.{token}"], "Unsupported C++ standard"
                )

    def test_bazel_helper_does_not_offer_cxx17(self) -> None:
        parser = cli.argument_parser(bazel=True)
        self.assertEqual(parser.parse_args(["--cxx-standard=20"]).cxx_standard, "20")
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            parser.parse_args(["--cxx-standard=17"])

    def test_blas_lapacke_token_enables_blas(self) -> None:
        for arguments in (
            ["config.build.test.blas_lapacke"],
            ["config", "build", "BLAS_LAPACKE"],
            ["config_build_blas_lapacke_test"],
        ):
            with self.subTest(arguments=arguments):
                tokens = setup.parse_args(arguments)
                self.assertIn("blas_lapacke", tokens)
                cli.validate_legacy(tokens, Flags, cli.argument_parser())
                values, _ = self.flags(*arguments)
                self.assertEqual(values["LINALG_ENABLE_BLAS"], "ON")
        self.assertIn(
            "LINALG_ENABLE_BLAS=ON", self.configure_definitions(["config.blas_lapacke"])
        )

    def test_other_tokens_still_split_on_underscores(self) -> None:
        self.assertEqual(
            setup.parse_args(["config_build.blas_mkl"]),
            ["config", "build", "blas", "mkl"],
        )

    def test_malformed_blas_lapacke_tokens_are_rejected(self) -> None:
        for token in ("lapacke", "blas_lapack", "blas_lapackes", "cublas_lapacke"):
            with self.subTest(token=token):
                self.assert_rejected([f"config.{token}"])

    def test_blas_lapacke_option_is_an_alias_of_blas(self) -> None:
        for arguments, expected in (
            (["--blas-lapacke=ON"], "ON"),
            (["--blas_lapacke=ON"], "ON"),
            (["--blas=ON"], "ON"),
            (["--blas-lapacke=OFF", "--blas=ON"], "ON"),
            (["--blas=ON", "--blas-lapacke=OFF"], "OFF"),
        ):
            with self.subTest(arguments=arguments):
                definitions = self.configure_definitions(["config", *arguments])
                self.assertEqual(
                    [d for d in definitions if d.startswith("LINALG_ENABLE_BLAS=")],
                    [f"LINALG_ENABLE_BLAS={expected}"],
                )


if __name__ == "__main__":
    unittest.main()
