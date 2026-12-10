# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""LinearAlgebra CMake Build Configuration Script.

Design follows KhwarizmiAnalytix/XSigma's Scripts/setup.py (dotted-token CLI,
XSigmaFlags/XSigmaConfiguration split, coverage-tool integration) scaled down
to the CMake options this standalone repo actually defines
(LINALG_ENABLE_*/LINALG_* in CMakeLists.txt) — there is no multi-module
Library/* tree or --project.* scoping here, just one flat set of flags plus
LinearAlgebra's own optional MKL / BLAS_LAPACKE / CUDA / HIP /
Metal backends.

Usage:
    python Scripts/setup.py config.build.test
    python Scripts/setup.py config.build.test.coverage
    python Scripts/setup.py config.build.test.mkl
    python Scripts/setup.py config.build.test.avx2.cuda
    python Scripts/setup.py config.build.test --gpu_backend.hip
    python Scripts/setup.py config.build.test --gpu_backend.metal
    python Scripts/setup.py config.build.test.gcc.release
"""

import glob
import importlib.util
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn, Optional

try:
    import colorama

    colorama.init()
except ImportError:  # Windows CLI smoke and some CI jobs skip pip install.
    STATUS_COLORS: dict[str, str] = {}
    DEFAULT_COLOR = RESET_COLOR = ""
else:
    STATUS_COLORS = {
        "INFO": colorama.Fore.BLUE,
        "SUCCESS": colorama.Fore.GREEN,
        "ERROR": colorama.Fore.RED,
        "WARNING": colorama.Fore.YELLOW,
    }
    DEFAULT_COLOR = colorama.Fore.WHITE
    RESET_COLOR = colorama.Style.RESET_ALL


from helpers import (
    build as build_helper,
    cli as cli_helper,
    config as config_helper,
    cppcheck as cppcheck_helper,
    test as test_helper,
)

DEBUG_FLAG = False

CPU_BACKENDS = ("no", "sse", "avx", "avx2", "avx512", "neon", "sve")
GPU_BACKENDS = ("none", "cuda", "hip", "metal")
CXX_STANDARDS = ("20", "23")


class ErrorLogger:
    """Centralized error logging system for comprehensive error tracking."""

    def __init__(self, log_dir: str = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.log_file = (
            self.log_dir
            / f"linearalgebra_build_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        self.errors: list[dict[str, str | list[str]]] = []

    def log_error(
        self,
        command: str,
        error_output: str,
        context: str = "",
        suggestions: Optional[list[str]] = None,
    ) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.errors.append(
            {
                "timestamp": timestamp,
                "command": command,
                "error_output": error_output,
                "context": context,
                "suggestions": suggestions or [],
            }
        )
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 80}\n")
            f.write(f"ERROR LOG ENTRY - {timestamp}\n")
            f.write(f"{'=' * 80}\n")
            f.write(f"Context: {context}\n")
            f.write(f"Command: {command}\n")
            f.write(f"Error Output:\n{error_output}\n")
            if suggestions:
                f.write("Troubleshooting Suggestions:\n")
                for i, suggestion in enumerate(suggestions, 1):
                    f.write(f"  {i}. {suggestion}\n")
            f.write(f"{'=' * 80}\n\n")

    def get_log_file_path(self) -> str:
        return str(self.log_file)

    def has_errors(self) -> bool:
        return len(self.errors) > 0


class SummaryReporter:
    """Generate and display summary reports for various analysis tools."""

    def __init__(self) -> None:
        self.reports: dict[str, dict[str, Any]] = {}

    def add_cppcheck_report(self, log_file: str, exit_code: int) -> None:
        if not os.path.exists(log_file):
            self.reports["cppcheck"] = {
                "status": "not_run",
                "message": "Cppcheck was not executed",
            }
            return
        try:
            with open(log_file, encoding="utf-8") as f:
                content = f.read()
            issues = {
                "error": len(re.findall(r",error,", content)),
                "warning": len(re.findall(r",warning,", content)),
                "style": len(re.findall(r",style,", content)),
                "performance": len(re.findall(r",performance,", content)),
                "portability": len(re.findall(r",portability,", content)),
                "information": len(re.findall(r",information,", content)),
            }
            self.reports["cppcheck"] = {
                "status": "completed",
                "exit_code": exit_code,
                "total_issues": sum(issues.values()),
                "issues_by_type": issues,
                "log_file": log_file,
            }
        except Exception as e:
            self.reports["cppcheck"] = {
                "status": "error",
                "message": f"Failed to parse cppcheck results: {e}",
            }

    def add_valgrind_report(self, build_path: str, exit_code: int) -> None:
        valgrind_logs = glob.glob(
            os.path.join(build_path, "Testing", "Temporary", "MemoryChecker.*.log")
        )
        if not valgrind_logs:
            self.reports["valgrind"] = {
                "status": "not_run",
                "message": "Valgrind was not executed or no logs found",
            }
            return
        try:
            memory_leaks = 0
            memory_errors = 0
            for log_file in valgrind_logs:
                with open(log_file, encoding="utf-8") as f:
                    content = f.read()
                memory_leaks += sum(
                    int(m)
                    for m in re.findall(r"definitely lost: (\d+)", content)
                    if int(m) > 0
                )
                memory_errors += sum(
                    int(m)
                    for m in re.findall(r"ERROR SUMMARY: (\d+) errors", content)
                    if int(m) > 0
                )
            self.reports["valgrind"] = {
                "status": "completed",
                "exit_code": exit_code,
                "memory_leaks": memory_leaks,
                "memory_errors": memory_errors,
                "log_files": valgrind_logs,
            }
        except Exception as e:
            self.reports["valgrind"] = {
                "status": "error",
                "message": f"Failed to parse valgrind results: {e}",
            }

    def add_coverage_report(self, build_path: str, exit_code: int) -> None:
        """Parse the coverage-tool JSON report and extract summary metrics."""
        import json

        coverage_json_paths = [
            os.path.join(build_path, "coverage_report", "coverage_summary.json"),
            os.path.join(build_path, "coverage_report", "coverage.json"),
        ]
        coverage_json = next(
            (p for p in coverage_json_paths if os.path.exists(p)), None
        )
        if not coverage_json:
            self.reports["coverage"] = {
                "status": "not_run",
                "message": "Coverage report not found",
            }
            return
        try:
            with open(coverage_json, encoding="utf-8") as f:
                coverage_data = json.load(f)
            if "global_metrics" in coverage_data:
                metrics = coverage_data["global_metrics"]
                self.reports["coverage"] = {
                    "status": "completed",
                    "exit_code": exit_code,
                    "total_lines": metrics.get("total_lines", 0),
                    "covered_lines": metrics.get("covered_lines", 0),
                    "line_coverage_percent": metrics.get("line_coverage_percent", 0.0),
                    "total_functions": metrics.get("total_functions", 0),
                    "covered_functions": metrics.get("covered_functions", 0),
                    "function_coverage_percent": metrics.get(
                        "function_coverage_percent", 0.0
                    ),
                    "total_regions": metrics.get("total_regions", 0),
                    "covered_regions": metrics.get("covered_regions", 0),
                    "region_coverage_percent": metrics.get(
                        "region_coverage_percent", 0.0
                    ),
                    "report_file": coverage_json,
                }
            elif "summary" in coverage_data:
                summary = coverage_data["summary"]
                line_cov = summary.get("line_coverage", {})
                func_cov = summary.get("function_coverage", {})
                self.reports["coverage"] = {
                    "status": "completed",
                    "exit_code": exit_code,
                    "total_lines": line_cov.get("total", 0),
                    "covered_lines": line_cov.get("covered", 0),
                    "line_coverage_percent": line_cov.get("percent", 0.0),
                    "total_functions": func_cov.get("total", 0),
                    "covered_functions": func_cov.get("covered", 0),
                    "function_coverage_percent": func_cov.get("percent", 0.0),
                    "total_regions": 0,
                    "covered_regions": 0,
                    "region_coverage_percent": 0.0,
                    "report_file": coverage_json,
                }
            else:
                self.reports["coverage"] = {
                    "status": "error",
                    "message": "Coverage JSON format not recognized",
                }
        except Exception as e:
            self.reports["coverage"] = {
                "status": "error",
                "message": f"Failed to parse coverage results: {e}",
            }

    def display_summary(self) -> None:
        if not self.reports:
            return
        print_status("\n" + "=" * 80, "INFO")
        print_status("BUILD AND ANALYSIS SUMMARY REPORT", "INFO")
        print_status("=" * 80, "INFO")
        for tool, report in self.reports.items():
            self._display_tool_summary(tool, report)
        print_status("=" * 80, "INFO")

    def _display_tool_summary(self, tool: str, report: dict[str, Any]) -> None:
        tool_name = tool.upper()
        if report["status"] == "not_run":
            print_status(f"{tool_name}: Not executed", "INFO")
            return
        if report["status"] == "error":
            print_status(f"{tool_name}: Error - {report['message']}", "ERROR")
            return

        if tool == "cppcheck":
            total = report["total_issues"]
            if total == 0:
                print_status(f"{tool_name}: No issues found", "SUCCESS")
            else:
                print_status(f"{tool_name}: Found {total} issues", "WARNING")
                for issue_type, count in report["issues_by_type"].items():
                    if count > 0:
                        print_status(f"  - {issue_type}: {count}", "INFO")
                print_status(f"  Log file: {report['log_file']}", "INFO")

        elif tool == "valgrind":
            leaks = report["memory_leaks"]
            errors = report["memory_errors"]
            if leaks == 0 and errors == 0:
                print_status(f"{tool_name}: No memory issues found", "SUCCESS")
            else:
                if leaks > 0:
                    print_status(f"{tool_name}: Found {leaks} memory leaks", "ERROR")
                if errors > 0:
                    print_status(f"{tool_name}: Found {errors} memory errors", "ERROR")

        elif tool == "coverage":
            print_status("\n" + "=" * 80, "INFO")
            print_status("CODE COVERAGE SUMMARY", "INFO")
            print_status("=" * 80, "INFO")
            total_lines = report.get("total_lines", 0)
            covered_lines = report.get("covered_lines", 0)
            coverage_percent = report.get("line_coverage_percent", 0.0)
            print_status(f"Total Lines:    {total_lines}", "INFO")
            print_status(f"Covered Lines:  {covered_lines}", "INFO")
            print_status(
                f"Coverage:       {coverage_percent:.2f}%",
                "SUCCESS"
                if coverage_percent >= 95.0
                else "WARNING"
                if coverage_percent >= 80.0
                else "ERROR",
            )
            if report.get("total_functions", 0) > 0:
                print_status(
                    "Function Coverage: "
                    f"{report.get('function_coverage_percent', 0.0):.2f}%",
                    "INFO",
                )
            if report.get("total_regions", 0) > 0:
                print_status(
                    "Region Coverage:   "
                    f"{report.get('region_coverage_percent', 0.0):.2f}%",
                    "INFO",
                )
            report_file = report.get("report_file", "")
            if report_file:
                report_dir = os.path.dirname(report_file)
                for html_path in (
                    os.path.join(report_dir, "html", "index.html"),
                    os.path.join(report_dir, "index.html"),
                ):
                    if os.path.exists(html_path):
                        print_status(f"\nHTML Report: {html_path}", "INFO")
                        break
            print_status("=" * 80, "INFO")


def check_dependencies() -> list[str]:
    """Check if required dependencies are installed."""
    missing_deps = []
    try:
        subprocess.run(["cmake", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        missing_deps.append("CMake")

    if platform.system() == "Windows":
        try:
            subprocess.run(["clang", "--version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            try:
                subprocess.run(["cl"], capture_output=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                missing_deps.append("C++ compiler (MSVC or Clang)")
    elif platform.system() == "Darwin":
        try:
            subprocess.run(
                ["xcode-select", "--print-path"], capture_output=True, check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            missing_deps.append(
                "Xcode Command Line Tools (run: xcode-select --install)"
            )
        try:
            subprocess.run(["clang++", "--version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            missing_deps.append("C++ compiler (Clang)")
    else:
        try:
            subprocess.run(["clang++", "--version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            try:
                subprocess.run(["g++", "--version"], capture_output=True, check=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                missing_deps.append("C++ compiler (GCC or Clang)")

    return missing_deps


def check_xcode_availability() -> bool:
    if platform.system() != "Darwin":
        return False
    try:
        result = subprocess.run(
            ["xcodebuild", "-version"], capture_output=True, check=True, text=True
        )
        print_status(f"Found Xcode: {result.stdout.strip().split()[1]}", "INFO")
        return True
    except subprocess.CalledProcessError as e:
        stderr_output = (
            e.stderr
            if isinstance(e.stderr, str)
            else (e.stderr.decode() if e.stderr else "")
        )
        if "command line tools instance" in stderr_output:
            print_status(
                "Xcode Command Line Tools found, but full Xcode is required for Xcode "
                "generator",
                "WARNING",
            )
        else:
            print_status(f"Xcode check failed: {stderr_output.strip()}", "WARNING")
        return False
    except FileNotFoundError:
        print_status(
            "xcodebuild not found - install Xcode or Xcode Command Line Tools",
            "WARNING",
        )
        return False


def print_status(message: str, status: str = "INFO", end: str = "\n") -> None:
    color = STATUS_COLORS.get(status, DEFAULT_COLOR)
    print(f"{color}[{status}]{RESET_COLOR} {message}", end=end)


def fail(message: str) -> NoReturn:
    """Report a usage error and exit.

    Writes to stderr because cli_helper discards stdout while it translates
    dotted tokens, which would otherwise hide the reason for the exit.
    """
    color = STATUS_COLORS.get("ERROR", "")
    print(f"{color}[ERROR]{RESET_COLOR} {message}", file=sys.stderr)
    sys.exit(1)


def debug_print(message: str) -> None:
    if DEBUG_FLAG:
        print(message)


class LinearAlgebraFlags:
    """Maps setup.py dotted tokens to LinearAlgebra's LINALG_* CMake cache variables.

    Scoped 1:1 to the options CMakeLists.txt actually defines — unlike
    XSigma's XSigmaFlags there is no multi-module fan-out (LinearAlgebra is a
    single flat CMake target) and no --project.* scoping. LinearAlgebra does
    own optional MKL and CPU BLAS_LAPACKE backend, plus CUDA, HIP, and
    Metal GPU backends — all wired through here,
    unlike Logging's single LOGGING_BACKEND selector.
    """

    OFF = "OFF"
    ON = "ON"

    def __init__(self, arg_list: list[str]) -> None:
        self.requested_build_type = next(
            (
                cli_helper.canonical_build_type(arg)
                for arg in reversed(arg_list)
                if arg in ("debug", "release", "relwithdebinfo", "minsizerel")
            ),
            None,
        )
        self.__initialize_flags()
        if arg_list:
            self.__build_cmake_flag()
            self.__fill_option_flags(arg_list)
            self.__validate_flags()

    def __initialize_flags(self) -> None:
        self.__key = [
            "static",
            "test",
            "gtest",
            "mkl",
            "blas",
            "blis",
            "gpu_backend",
            "cpu_backend",
            "lupivoting",
            "win32warnings",
            "icecc",
            "cache",
            "cache_type",
            "clangtidy",
            "fix",
            "iwyu",
            "sanitizer",
            "sanitizer_enum",
            "spell",
            "valgrind",
            "linker",
            "coverage",
            "cxxstd",
            "lto",
            "cppcheck",
            "benchmark",
        ]
        self.__description = [
            "build shared (default) or static libraries",
            "build the LinearAlgebra test suite (LINALG_ENABLE_TESTING; default ON)",
            "enable GoogleTest for LinearAlgebra (default ON; token disables it)",
            "enable the Intel MKL-backed LAPACKE code paths",
            "enable the CPU BLAS_LAPACKE backend (OpenBLAS, Accelerate, netlib, ...)",
            "enable BLIS as the explicit BLAS/LAPACK provider "
            "(pair with AOCL libflame or netlib LAPACKE for factorization ops)",
            "GPU backend: --gpu_backend.none|cuda|hip|metal "
            "or a bare cuda|hip|metal token (metal requires macOS; default none)",
            "CPU SIMD backend: --cpu_backend.no|sse|avx|avx2|avx512|neon|sve "
            "or the bare token (default: host-detected; no = scalar loops)",
            "enable partial pivoting in the scalar (non-MKL) LU fallback paths",
            "re-enable MSVC narrowing-conversion warnings (C4244) "
            "around the scalar fallback",
            "use Icecream (icecc) distributed compiler",
            "enable per-target compiler cache launcher (default ON; token disables it)",
            "compiler cache backend: none, ccache, sccache, or buildcache",
            "enable clang-tidy static analysis",
            "enable clang-tidy fix-errors and fix options",
            "enable include-what-you-use (iwyu) analysis",
            "build with sanitizer support (Clang/GCC only)",
            "sanitizer type: address, undefined, thread, memory, leak",
            "enable check-only spell checking",
            "execute the test suite under Valgrind",
            "linker: --linker.default, --linker.mold, --linker.lld, "
            "--linker.gold, --linker.lld-link",
            "enable code coverage instrumentation",
            "C++ standard: cxx20, cxx23",
            "LTO mode: off | thin | full | ipo | auto (bare 'lto' = auto)",
            "enable cppcheck static analysis",
            "enable Google Benchmark micro-benchmarks (LINALG_ENABLE_BENCHMARK)",
        ]

    def __build_cmake_flag(self) -> None:
        debug_print("Build cmake flag")
        self.__name = {
            "static": "BUILD_SHARED_LIBS",
            "test": "LINALG_ENABLE_TESTING",
            "gtest": "LINALG_ENABLE_GTEST",
            "mkl": "LINALG_ENABLE_MKL",
            "blas": "LINALG_ENABLE_BLAS",
            "blis": "LINALG_ENABLE_BLIS",
            "gpu_backend": "LINALG_GPU_BACKEND",
            "cpu_backend": "LINALG_CPU_BACKEND",
            "lupivoting": "LINALG_LU_PIVOTING",
            "win32warnings": "LINALG_DISPLAY_WIN32_WARNINGS",
            "icecc": "LINALG_ENABLE_ICECC",
            "cache": "LINALG_ENABLE_CACHE",
            "cache_type": "LINALG_CACHE_BACKEND",
            "clangtidy": "LINALG_ENABLE_CLANGTIDY",
            "fix": "LINALG_ENABLE_FIX",
            "iwyu": "LINALG_ENABLE_IWYU",
            "sanitizer": "LINALG_ENABLE_SANITIZER",
            "sanitizer_enum": "LINALG_SANITIZER_TYPE",
            "spell": "LINALG_ENABLE_SPELL",
            "valgrind": "LINALG_ENABLE_VALGRIND",
            "linker": "LINALG_LINKER_CHOICE",
            "coverage": "LINALG_ENABLE_COVERAGE",
            "cxxstd": "LINALG_CXX_STANDARD",
            "lto": "LINALG_LTO_MODE",
            "benchmark": "LINALG_ENABLE_BENCHMARK",
            # "cppcheck" runs via Scripts/helpers/cppcheck.py after the build; no
            # CMakeLists.txt option consumes it (avoid an unused-var warning).
        }

    def __fill_option_flags(self, arg_list: list[str]) -> None:
        debug_print("Fill option flags")
        self.__set_default_flags()
        self.__process_arg_list(arg_list)

    def __set_default_flags(self) -> None:
        # Mirrors CMakeLists.txt's option()/set() defaults exactly.
        self.__value = dict.fromkeys(self.__key, self.OFF)
        self.__value.update(
            {
                # BUILD_SHARED_LIBS default is ON, so static=ON means "shared".
                "static": self.ON,
                "test": self.ON,  # LINALG_ENABLE_TESTING default ON
                "gtest": self.ON,  # LINALG_ENABLE_GTEST default ON
                "cache": self.ON,  # LINALG_ENABLE_CACHE default ON
                "cache_type": "none",
                "linker": "default",
                "cxxstd": "",  # empty = let CMake use its own default (20)
                "lto": "",  # empty = let CMake compute the smart per-compiler default
                "sanitizer_enum": "address",
                "gpu_backend": "none",  # LINALG_GPU_BACKEND default
                "cpu_backend": "",  # empty = let CMake pick the platform default
            }
        )

    def __process_arg_list(self, arg_list: list[str]) -> None:
        sanitizer_list = ["address", "undefined", "thread", "memory", "leak"]
        cache_type_list = ["none", "ccache", "sccache", "buildcache"]
        linker_list = ["default", "mold", "lld", "gold", "lld-link"]

        self.builder_suffix = ""
        self.__selected_backends: dict[str, str] = {}
        for arg in arg_list:
            if arg in ("blas", "blas_lapacke"):
                self.__value["blas"] = self.ON
                self.builder_suffix += f"_{arg}"
            elif arg == "static":
                self.__value["static"] = self.OFF
                self.builder_suffix += "_static"
            elif arg in sanitizer_list:
                self.__value["sanitizer"] = self.ON
                selected = (
                    self.__value["sanitizer_enum"].split(",")
                    if getattr(self, "_sanitizer_selected", False)
                    else []
                )
                if arg not in selected:
                    selected.append(arg)
                self.__value["sanitizer_enum"] = ",".join(selected)
                self._sanitizer_selected = True
                self.builder_suffix += f"_{arg}"
            elif arg.startswith("lto."):
                lto_modes = ["off", "thin", "full", "ipo", "auto"]
                lto_mode = arg.split(".", 1)[1].lower()
                if lto_mode in lto_modes:
                    self.__value["lto"] = lto_mode
                    if lto_mode != "off":
                        self.builder_suffix += f"_lto_{lto_mode}"
                    print_status(f"LTO mode: {lto_mode}", "INFO")
                else:
                    print_status(
                        f"Unknown LTO mode '{lto_mode}'. "
                        f"Valid options: {', '.join(lto_modes)}",
                        "ERROR",
                    )
                    sys.exit(1)
            elif arg.startswith("linker."):
                linker_value = arg.split(".", 1)[1].lower()
                if linker_value in linker_list and linker_value != "default":
                    self.__value["linker"] = linker_value
                    self.builder_suffix += f"_linker_{linker_value}"
                    print_status(f"Setting linker to {linker_value}", "INFO")
                else:
                    valid_linkers = ", ".join(
                        name for name in linker_list if name != "default"
                    )
                    print_status(
                        f"Unknown linker '{linker_value}'. "
                        f"Valid options: {valid_linkers}",
                        "ERROR",
                    )
                    sys.exit(1)
            elif arg in cache_type_list:
                self.__value["cache_type"] = arg
                self.builder_suffix += f"_{arg}"
                print_status(f"Setting cache type to {arg}", "INFO")
            elif arg.startswith("cpu_backend.") or arg in CPU_BACKENDS:
                self.__select_backend("cpu", arg.split(".", 1)[-1], CPU_BACKENDS)
            elif arg.startswith("gpu_backend.") or arg in GPU_BACKENDS:
                # A bare "none" was consumed above as the cache backend.
                self.__select_backend("gpu", arg.split(".", 1)[-1], GPU_BACKENDS)
            elif match := re.fullmatch(r"(?:cxx|c\+\+)(\d+)", arg.lower()):
                std_version = match.group(1)
                if std_version not in CXX_STANDARDS:
                    fail(
                        f"Unsupported C++ standard '{arg}'. "
                        f"Valid options: cxx{', cxx'.join(CXX_STANDARDS)}"
                    )
                self.__value["cxxstd"] = std_version
                print_status(f"Setting C++ standard to C++{std_version}", "INFO")
            elif arg in self.__key:
                if arg in ("gtest", "cache"):
                    # CMake default ON: providing the token turns it OFF.
                    self.__value[arg] = self.OFF
                elif arg == "lto":
                    self.__value["lto"] = "auto"
                    self.builder_suffix += "_lto_auto"
                else:
                    # CMake default OFF: providing the token turns it ON.
                    self.__value[arg] = self.ON

                if arg not in ("test", "build"):
                    self.builder_suffix += f"_{arg}"

    def __select_backend(self, kind: str, value: str, choices: tuple[str, ...]) -> None:
        """Select the single CPU or GPU backend, rejecting bad or conflicting values."""
        label = f"{kind.upper()} backend"
        if value not in choices:
            fail(f"Unknown {label} '{value}'. Valid options: {', '.join(choices)}")
        previous = self.__selected_backends.get(kind)
        if previous == value:
            return
        if previous is not None:
            fail(f"Conflicting {label}s '{previous}' and '{value}'; select only one.")
        self.__selected_backends[kind] = value
        self.__value[f"{kind}_backend"] = value
        if value != "none":
            self.builder_suffix += f"_{kind}_{value}"
        print_status(f"Setting {label} to {value}", "INFO")

    def __validate_flags(self) -> None:
        if self.__value.get("gpu_backend") == "metal" and platform.system() != "Darwin":
            fail("LINALG_GPU_BACKEND=metal requires macOS (Metal Performance Shaders).")

        if (
            self.__value.get("sanitizer") == self.ON
            and self.__value.get("valgrind") == self.ON
        ):
            print_status(
                "Both sanitizer and valgrind enabled - consider using only one.",
                "WARNING",
            )

        if (
            self.__value.get("coverage") == self.ON
            and self.__value.get("test") != self.ON
        ):
            print_status(
                "Coverage enabled but testing is disabled - "
                "enabling tests automatically.",
                "WARNING",
            )
            self.__value["test"] = self.ON

        if (
            self.__value.get("coverage") == self.ON
            and importlib.util.find_spec("coverage_tool") is None
        ):
            print_status(
                "coverage-tool is not installed. "
                "Install with: pip install coverage-tool",
                "ERROR",
            )
            sys.exit(1)

        if self.__value.get("spell") == self.ON:
            print_status(
                "SPELL CHECKING ENABLED: Automatic spelling corrections "
                "will be applied during build!",
                "WARNING",
            )
            print_status(
                "Ensure you have committed your changes before building "
                "with this option.",
                "WARNING",
            )

        if self.__value.get("mkl") == self.ON and self.__value.get("blas") == self.ON:
            print_status(
                "Both MKL and the CPU BLAS_LAPACKE backend are enabled - "
                "MKL takes precedence at compile time.",
                "WARNING",
            )

        if self.__value.get("blas") == self.ON and self.__value.get("blis") == self.ON:
            print_status(
                "Both blas and blis are enabled - use one or the other. "
                "blis sets LINALG_ENABLE_BLIS and activates the BLAS_LAPACKE backend "
                "automatically; enabling blas alongside it is redundant.",
                "WARNING",
            )

    @staticmethod
    def find_case_insensitive(element: str, lst: list[str]) -> str | None:
        element_lower = element.lower()
        return next((item for item in lst if element_lower == item.lower()), None)

    def create_cmake_flags(
        self, cmake_cmd_flags: list[str], build_enum: str, system: str
    ) -> str:
        debug_print("Create cmake flags")
        del (
            system
        )  # unused; kept for parity with the CMake-driven build-type selection below
        if not self.requested_build_type and (
            self.__value.get("valgrind") == self.ON
            or self.__value.get("sanitizer") == self.ON
            or self.__value.get("coverage") == self.ON
        ):
            print_status(
                "Enabling debug build for sanitizer, valgrind, or coverage analysis",
                "INFO",
            )
            build_type = "Debug"
        else:
            build_type = cli_helper.canonical_build_type(build_enum)

        for key, value in self.__value.items():
            if key in self.__name:
                flag_name = self.__name[key]
                flag_value = "ON" if isinstance(value, bool) and value else str(value)
                if flag_value != "":
                    cmake_cmd_flags.append(f"-D{flag_name}={flag_value}")

        cmake_cmd_flags.append("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
        return build_type

    def helper(self) -> None:
        for key, description in zip(self.__key, self.__description):
            print(f"{key:<20}{description}")

    def is_coverage(self) -> bool:
        return self.__value["coverage"] == self.ON

    def is_valgrind(self) -> bool:
        return self.__value["valgrind"] == self.ON

    def is_cppcheck(self) -> bool:
        return self.__value["cppcheck"] == self.ON

    def get_sanitizer_type(self) -> str | None:
        if self.__value.get("sanitizer") == self.ON:
            sanitizer = self.__value.get("sanitizer_enum")
            return sanitizer if isinstance(sanitizer, str) else None
        return None


class LinearAlgebraConfiguration:
    """Drive config, build, test, and coverage from dotted-token CLI args."""

    def __init__(self, args_list: list[str]) -> None:
        self.source_path = Path(__file__).resolve().parents[1]
        missing_deps = check_dependencies()
        if missing_deps:
            print_status("Missing required dependencies:", "ERROR")
            for dep in missing_deps:
                print_status(f"  - {dep}", "ERROR")
            print_status("Please install missing dependencies and try again.", "ERROR")
            sys.exit(1)

        self.error_logger = ErrorLogger(str(self.source_path / "logs"))
        self.summary_reporter = SummaryReporter()

        self.__initialize_values()
        self.__linalg_flags = LinearAlgebraFlags(args_list)
        self.__set_ninja_flags()
        self.__fill_compilation_flags(args_list)
        self.__value["build_enum"] = self.__linalg_flags.create_cmake_flags(
            [], self.__value["build_enum"], self.__value["system"]
        )
        if self.__compiler_user_specified:
            compiler = self.__value["cmake_cxx_compiler"].split("=", 1)[-1]
            self.__value["build_folder"] += "_" + re.sub(
                r"[^a-zA-Z0-9+-]", "_", Path(compiler).name
            )
        if self.__value["build_enum"] != "Release":
            self.__value["build_folder"] += "_" + self.__value["build_enum"].lower()

    def __initialize_values(self) -> None:
        default_cxx_compiler = "clang++"
        default_c_compiler = "clang"
        self.__value = {
            "system": platform.system(),
            "build_folder": "build_ninja",
            "builder": "ninja",
            "config": "",
            "build": "",
            "test": "",
            "build_enum": "Release",
            "cmake_generator": "Ninja",
            "cmake_cxx_compiler": f"-DCMAKE_CXX_COMPILER={default_cxx_compiler}",
            "cmake_c_compiler": f"-DCMAKE_C_COMPILER={default_c_compiler}",
            "verbosity": "",
            "arg_cmake_verbose": "--loglevel=NOTICE",
        }
        self.__compiler_user_specified = False
        print(f"================= {self.__value['system']} platform =================")

    def __fill_compilation_flags(self, args_list: list[str]) -> None:
        for arg in args_list:
            self.__process_arg(arg)

    def __process_arg(self, arg: str) -> None:
        if arg == "ninja":
            self.__set_ninja_flags()
        elif arg == "xcode":
            self.__set_xcode_flags()
        elif self.__is_clang_compiler(arg):
            self.__set_clang_compiler(arg)
        elif arg == "clang-cl":
            self.__value["cmake_cxx_compiler"] = "-DCMAKE_CXX_COMPILER=clang-cl"
            self.__value["cmake_c_compiler"] = "-DCMAKE_C_COMPILER=clang-cl"
            self.__compiler_user_specified = True
        elif self.__is_gcc_compiler(arg):
            self.__set_gcc_compiler(arg)
        elif self.__is_visual_studio(arg):
            self.__set_visual_studio(arg)
        elif arg in ["config", "build", "test"]:
            self.__value[arg] = arg
        elif arg in ["release", "debug", "relwithdebinfo", "minsizerel"]:
            self.__value["build_enum"] = cli_helper.canonical_build_type(arg)
        elif arg in ["vv", "v"]:
            self.__set_verbose_flags()

    def __set_ninja_flags(self) -> None:
        self.__value["cmake_generator"] = "Ninja"
        self.__value["builder"] = "ninja"
        self.__value["build_folder"] = (
            f"build_ninja{self.__linalg_flags.builder_suffix}"
        )

    def __set_xcode_flags(self) -> None:
        if self.__value["system"] == "Darwin" and check_xcode_availability():
            self.__value["cmake_generator"] = "Xcode"
            self.__value["builder"] = "xcodebuild"
            self.__value["build_folder"] = (
                f"build_xcode{self.__linalg_flags.builder_suffix}"
            )
            print_status("Using Xcode generator", "SUCCESS")
        else:
            if self.__value["system"] == "Darwin":
                print_status("Xcode not found, falling back to Ninja", "WARNING")
            else:
                print_status("Xcode generator is only available on macOS", "WARNING")
            self.__set_ninja_flags()

    def __is_clang_compiler(self, arg: str) -> bool:
        return "clang" in arg and arg not in ["clang-cl", "clangtidy"]

    def __set_clang_compiler(self, arg: str) -> None:
        self.__value["cmake_c_compiler"] = f"-DCMAKE_C_COMPILER={arg}"
        self.__value["cmake_cxx_compiler"] = (
            f"-DCMAKE_CXX_COMPILER={arg.replace('clang', 'clang++')}"
        )
        self.__compiler_user_specified = True

    def __is_gcc_compiler(self, arg: str) -> bool:
        return ("gcc" in arg or "g++" in arg) and arg not in ["cppcheck"]

    def __set_gcc_compiler(self, arg: str) -> None:
        if "g++" in arg:
            self.__value["cmake_cxx_compiler"] = f"-DCMAKE_CXX_COMPILER={arg}"
            self.__value["cmake_c_compiler"] = (
                f"-DCMAKE_C_COMPILER={arg.replace('g++', 'gcc')}"
            )
        else:
            self.__value["cmake_c_compiler"] = f"-DCMAKE_C_COMPILER={arg}"
            self.__value["cmake_cxx_compiler"] = (
                f"-DCMAKE_CXX_COMPILER={arg.replace('gcc', 'g++')}"
            )
        self.__compiler_user_specified = True

    def __is_visual_studio(self, arg: str) -> bool:
        return (
            arg in ["vs17", "vs19", "vs22", "vs26"]
            and self.__value["system"] == "Windows"
        )

    def __set_visual_studio(self, arg: str) -> None:
        vs_versions = {
            "vs17": ("Visual Studio 15 2017 Win64", "build_vs17"),
            "vs19": ("Visual Studio 16 2019", "build_vs19"),
            "vs22": ("Visual Studio 17 2022", "build_vs22"),
            "vs26": ("Visual Studio 18 2026", "build_vs26"),
        }
        self.__value["cmake_generator"], base_build_folder = vs_versions[arg]
        self.__value["builder"] = "cmake"
        self.__value["build_folder"] = (
            f"{base_build_folder}{self.__linalg_flags.builder_suffix}"
        )
        if not self.__compiler_user_specified:
            self.__value["cmake_cxx_compiler"] = ""
            self.__value["cmake_c_compiler"] = ""

    def __set_verbose_flags(self) -> None:
        self.__value["arg_cmake_verbose"] = "--loglevel=VERBOSE"
        self.__value["verbosity"] = "-VV"

    def config(self, source_path: str, build_path: str) -> int | None:
        if self.__value["config"] != "config":
            return 0
        print_status("Configuring build...", "INFO")
        try:
            cmake_flags: list[str] = []
            self.__value["build_enum"] = self.__linalg_flags.create_cmake_flags(
                cmake_flags, self.__value["build_enum"], self.__value["system"]
            )
            print(f"build enum: {self.__value['build_enum']}")
            cmake_flags.append(f"-DCMAKE_BUILD_TYPE={self.__value['build_enum']}")

            exit_code = config_helper.configure_build(
                source_path,
                build_path,
                self.__value["cmake_generator"],
                self.__value["cmake_cxx_compiler"],
                self.__value["cmake_c_compiler"],
                cmake_flags,
                self.__value["arg_cmake_verbose"],
                self.__shell_flag(),
            )
            if exit_code == 0:
                print_status("Build configured successfully", "SUCCESS")
                if self.__value["cmake_generator"] == "Xcode":
                    config_helper.handle_xcode_project_opening()
            else:
                print_status("Configuration failed", "ERROR")
                sys.exit(1)
        except subprocess.CalledProcessError as e:
            self.error_logger.log_error("cmake", str(e), "Configuring the build system")
            print_status(f"Configuration failed: {e}", "ERROR")
            sys.exit(1)
        return None

    def build(self) -> int | None:
        if self.__value["build"] != "build":
            return 0
        print_status("Building project...", "INFO")
        try:
            exit_code = build_helper.build_project(
                self.__value["builder"],
                self.__value["build_enum"],
                self.__value["system"],
                self.__shell_flag(),
            )
            if exit_code == 0:
                print_status("Build completed successfully", "SUCCESS")
            else:
                print_status("Build failed", "ERROR")
                sys.exit(1)
        except subprocess.CalledProcessError as e:
            self.error_logger.log_error("build", str(e), "Building the project")
            print_status(f"Build failed: {e}", "ERROR")
            sys.exit(1)
        return None

    def cppcheck(self, source_path: str, build_path: str) -> int:
        if self.__value["build"] != "build" or not self.__linalg_flags.is_cppcheck():
            return 0
        print_status("Starting static code analysis with cppcheck...", "INFO")
        try:
            version_result = subprocess.run(
                ["cppcheck", "--version"], capture_output=True, check=True, text=True
            )
            print_status(f"Found cppcheck: {version_result.stdout.strip()}", "SUCCESS")
        except (subprocess.CalledProcessError, FileNotFoundError):
            print_status(
                "cppcheck not found. Install it (e.g. 'brew install cppcheck').",
                "ERROR",
            )
            return 1

        os.makedirs(build_path, exist_ok=True)
        output_file = os.path.join(build_path, "cppcheck_output.log")
        cppcheck_cmd = cppcheck_helper.build_cppcheck_command(source_path, output_file)

        try:
            original_dir = os.getcwd()
            os.chdir(source_path)
            result = subprocess.run(
                cppcheck_cmd, capture_output=True, text=True, check=False
            )
            os.chdir(original_dir)
            exit_code = cppcheck_helper.process_cppcheck_results(result, output_file)
            self.summary_reporter.add_cppcheck_report(output_file, exit_code)
            return exit_code
        except Exception as e:
            self.error_logger.log_error(
                " ".join(cppcheck_cmd), str(e), "Running cppcheck static analysis"
            )
            print_status(f"Unexpected error during cppcheck execution: {e}", "ERROR")
            return 1

    def test(self, source_path: str, build_path: str) -> int:
        if self.__value["test"] != "test":
            return 0
        if self.__linalg_flags.is_valgrind():
            exit_code = test_helper.run_valgrind_test(
                source_path, build_path, self.__shell_flag()
            )
            self.summary_reporter.add_valgrind_report(build_path, exit_code)
            return exit_code
        return test_helper.run_ctest(
            self.__value["builder"],
            self.__value["build_enum"],
            self.__value["system"],
            self.__value["verbosity"],
            self.__shell_flag(),
            sanitizer_type=self.__linalg_flags.get_sanitizer_type(),
            source_path=source_path,
        )

    def coverage(self, source_path: str, build_path: str) -> int:
        if self.__value["build"] != "build" or not self.__linalg_flags.is_coverage():
            return 0
        print_status(
            "Starting code coverage collection and report generation...", "INFO"
        )
        try:
            from coverage_tool import get_coverage
        except ImportError:
            print_status(
                "coverage-tool is not installed. "
                "Install with: pip install coverage-tool",
                "ERROR",
            )
            return 1

        coverage_result = get_coverage(
            compiler="auto",
            build_folder=build_path,
            source_folder=source_path,
            output_folder=os.path.join(build_path, "coverage_report"),
            summary=True,
            project_root=source_path,
        )
        if coverage_result == 0:
            print_status("Coverage collection completed successfully", "SUCCESS")
            self.summary_reporter.add_coverage_report(build_path, 0)
            return 0
        print_status("Coverage collection failed", "ERROR")
        return 1

    def __shell_flag(self) -> bool:
        return False

    def move_to_build_folder(self) -> str:
        build_folder = self.source_path / self.__value["build_folder"]
        build_folder.mkdir(parents=True, exist_ok=True)
        os.chdir(build_folder)
        return str(build_folder)


def parse_args(args: list[str]) -> list[str]:
    """Parse command line arguments, handling dotted-flag notation first."""
    processed_args = []
    for arg in args:
        if arg.startswith("--sanitizer."):
            sanitizer_type = arg.split(".", 1)[1].lower()
            valid_sanitizers = ["address", "undefined", "thread", "memory", "leak"]
            if sanitizer_type in valid_sanitizers:
                processed_args.extend(["sanitizer", sanitizer_type])
            else:
                print_status(
                    f"Invalid sanitizer type: {sanitizer_type}. "
                    f"Valid options: {', '.join(valid_sanitizers)}",
                    "ERROR",
                )
                sys.exit(1)
        elif arg.startswith("--lto."):
            lto_mode = arg.split(".", 1)[1].lower()
            valid_lto_modes = ["off", "thin", "full", "ipo", "auto"]
            if lto_mode in valid_lto_modes:
                processed_args.append(f"lto.{lto_mode}")
            else:
                print_status(
                    f"Invalid LTO mode '{lto_mode}'. "
                    f"Valid options: {', '.join(valid_lto_modes)}",
                    "ERROR",
                )
                sys.exit(1)
        elif arg.startswith("--linker."):
            processed_args.append(f"linker.{arg.split('.', 1)[1].lower()}")
        elif arg.startswith(("--cpu_backend.", "--gpu_backend.")):
            # Keep the selector whole: the split below would break it apart.
            processed_args.append(arg[2:].lower())
        elif re.search(r"[/\\]", arg) and re.search(
            r"[Cc]lang|[Gg][Cc][Cc]|[Gg]\+\+", arg
        ):
            # Compiler path (for example C:/msys64/mingw64/bin/clang.exe).
            # Pass the argument through verbatim.
            processed_args.append(arg)
        else:
            for part in re.split(r"\.|\ ", arg.lower()):
                # blas_lapacke is one token; every other underscore separates.
                processed_args.extend(re.split(r"(?<!blas)_|_(?!lapacke)", part))
    return processed_args


def main() -> None:
    """Parse CLI args and drive config/build/test/coverage, or print --help."""
    forwarded = cli_helper.dispatch(
        sys.argv[1:],
        Path(__file__).resolve().parents[1],
        LinearAlgebraFlags,
        LinearAlgebraConfiguration,
        parse_args,
    )
    if forwarded is not None:
        sys.exit(forwarded)

    if len(sys.argv) == 2 and sys.argv[1] == "--help":
        cli_helper.print_help()
        print_status("LinearAlgebra Build Configuration Helper", "INFO")
        print("\n" + "=" * 80)
        print("DEFAULT CONFIGURATION:")
        print("  Build System: Ninja (fast, cross-platform)")
        print("  Compiler:     Clang (clang/clang++)")
        print(
            "  Backend:      Scalar fallback "
            "(MKL/BLAS_LAPACKE/CUDA/HIP/METAL all OFF by default)"
        )
        print("=" * 80)
        print("\nUsage examples:")
        print("  1. Default build (Ninja + Clang):")
        print("     setup.py config.build.test")
        print("  2. Release build with GCC:")
        print("     setup.py config.build.test.gcc.release")
        print("  3. macOS build with Xcode:")
        print("     setup.py config.build.test.xcode")
        print("  4. Build with coverage (analysis runs automatically):")
        print("     setup.py config.build.test.coverage")
        print("  5. Build against an optional backend:")
        print("     setup.py config.build.test.mkl")
        print("     setup.py config.build.test.blas")
        print("     setup.py config.build.test.blis")
        print("     setup.py config.build.test.avx2.cuda")
        print("     setup.py config.build.test --gpu_backend.cuda")
        print("     setup.py config.build.test --gpu_backend.hip")
        print(
            "     setup.py config.build.test --gpu_backend.metal  (macOS, float only)"
        )
        print("     setup.py config.build.test --cpu_backend.avx2")
        print("\nBuild commands:")
        print("  config    - Configure the build system")
        print("  build     - Build the project")
        print("  test      - Run tests")
        print("  coverage  - Enable coverage (automatically displays summary)")
        print("\nSanitizer flags:")
        print("  --sanitizer.address | .undefined | .thread | .memory | .leak")
        print("\nAvailable options:")
        LinearAlgebraFlags([]).helper()
        return

    try:
        arg_list = parse_args(sys.argv[1:])
        if not arg_list:
            print_status(
                "No build configuration specified. Use --help for usage information.",
                "ERROR",
            )
            sys.exit(1)

        print_status(f"Starting build configuration for {platform.system()}", "INFO")
        compilation_calc = LinearAlgebraConfiguration(arg_list)

        source_path = str(compilation_calc.source_path)
        build_path = compilation_calc.move_to_build_folder()
        print_status(f"Build directory: {build_path}", "INFO")

        try:
            start = time.perf_counter()
            compilation_calc.config(source_path, build_path)
            config_end = time.perf_counter()

            compilation_calc.build()
            build_end = time.perf_counter()

            phase_result = compilation_calc.cppcheck(source_path, build_path)
            if phase_result:
                sys.exit(phase_result)
            cppcheck_end = time.perf_counter()

            test_exit = compilation_calc.test(source_path, build_path)
            test_end = time.perf_counter()

            phase_result = compilation_calc.coverage(source_path, build_path)
            if phase_result:
                sys.exit(phase_result)
            end = time.perf_counter()

            print_status(f"Config time: {config_end - start:.4f} seconds", "INFO")
            print_status(f"Build time: {build_end - config_end:.4f} seconds", "INFO")
            print_status(
                f"Cppcheck time: {cppcheck_end - build_end:.4f} seconds", "INFO"
            )
            print_status(f"Test time: {test_end - cppcheck_end:.4f} seconds", "INFO")
            print_status(f"Coverage time: {end - test_end:.4f} seconds", "INFO")
            print_status(f"Total time: {end - start:.4f} seconds", "INFO")
            if test_exit:
                print_status("Tests failed", "ERROR")
                compilation_calc.summary_reporter.display_summary()
                sys.exit(test_exit)
            print_status("Build process completed successfully!", "SUCCESS")

            compilation_calc.summary_reporter.display_summary()
            if compilation_calc.error_logger.has_errors():
                log_path = compilation_calc.error_logger.get_log_file_path()
                print_status(
                    f"Error log available at: {log_path}",
                    "INFO",
                )

        except SystemExit:
            compilation_calc.summary_reporter.display_summary()
            raise

    except KeyboardInterrupt:
        print_status("\nBuild process interrupted by user", "WARNING")
        sys.exit(1)
    except Exception as e:
        print_status(f"An unexpected error occurred: {e}", "ERROR")
        if DEBUG_FLAG:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()
