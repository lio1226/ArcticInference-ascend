# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import shutil
import logging
import subprocess
import sys
from pathlib import Path

import torch

from setuptools import Extension, setup, Command
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py as _build_py

# Convert distutils Windows platform specifiers to CMake -A arguments
PLAT_TO_CMAKE = {
    "win32": "Win32",
    "win-amd64": "x64",
    "win-arm32": "ARM",
    "win-arm64": "ARM64",
}
ROOT_DIR = os.path.dirname(__file__)
logger = logging.getLogger(__name__)


def check_or_set_default_env(cmake_args, env_name, env_variable, default_path=""):
    if env_variable is None:
        logging.warning(
            f"No {env_name} found in your environment, pleause try to set {env_name} "
            "if you customize the installation path of this library, otherwise default "
            "path will be adapted during build this project"
        )
        logging.warning(f"Set default {env_name}: {default_path}")
        env_variable = default_path
    else:
        logging.info(f"Found existing {env_name}: {env_variable}")
    # cann package seems will check this environments in cmake, need write this env variable back.
    if env_name == "ASCEND_HOME_PATH":
        os.environ["ASCEND_HOME_PATH"] = env_variable
    cmake_args += [f"-D{env_name}={env_variable}"]
    return cmake_args


class CMakeExtension(Extension):

    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = os.fspath(Path(sourcedir).resolve())


class CMakeBuild(build_ext):

    def build_extension(self, ext: CMakeExtension) -> None:
        # Must be in this form due to bug in .resolve() only fixed in Python 3.10+
        ext_fullpath = Path.cwd() / self.get_ext_fullpath(ext.name)
        extdir = ext_fullpath.parent.resolve()

        # Using this requires trailing slash for auto-detection & inclusion of
        # auxiliary "native" libs

        debug = int(os.environ.get("DEBUG",
                                   0)) if self.debug is None else self.debug
        cfg = "Debug" if debug else "Release"

        # CMake lets you override the generator - we need to check this.
        # Can be set with Conda-Build, for example.
        cmake_generator = os.environ.get("CMAKE_GENERATOR", "")

        # Set Python_EXECUTABLE instead if you use PYBIND11_FINDPYTHON
        # EXAMPLE_VERSION_INFO shows you how to pass a value into the C++ code
        # from Python.
        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}{os.sep}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",  # not used on MSVC, but no harm
            f"-DTORCH_CMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
        ]
        # find PYTHON_EXECUTABLE
        check_or_set_default_env(cmake_args, "PYTHON_EXECUTABLE", sys.executable)
        build_args = []

        minimal_build_env = os.environ.get("ARCTIC_MINIMAL_BUILD",
                                           "").lower() in ("1", "true", "on")
        if minimal_build_env and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            arch_string = f"{major}.{minor}"
            cmake_args.append(f"-DTORCH_CUDA_ARCH_LIST={arch_string}")

        # Adding CMake arguments set as environment variable
        # (needed e.g. to build for ARM OSx on conda-forge)
        if "CMAKE_ARGS" in os.environ:
            cmake_args += [
                item for item in os.environ["CMAKE_ARGS"].split(" ") if item
            ]

        if self.compiler.compiler_type != "msvc":
            # Using Ninja-build since it a) is available as a wheel and b)
            # multithreads automatically. MSVC would require all variables be
            # exported for Ninja to pick it up, which is a little tricky to do.
            # Users can override the generator with CMAKE_GENERATOR in CMake
            # 3.15+.
            if not cmake_generator or cmake_generator == "Ninja":
                try:
                    import ninja

                    ninja_executable_path = Path(ninja.BIN_DIR) / "ninja"
                    cmake_args += [
                        "-GNinja",
                        f"-DCMAKE_MAKE_PROGRAM:FILEPATH={ninja_executable_path}",
                    ]
                except ImportError:
                    pass

        else:
            # Single config generators are handled "normally"
            single_config = any(x in cmake_generator
                                for x in {"NMake", "Ninja"})

            # CMake allows an arch-in-generator style for backward compatibility
            contains_arch = any(x in cmake_generator for x in {"ARM", "Win64"})

            # Specify the arch if using MSVC generator, but only if it doesn't
            # contain a backward-compatibility arch spec already in the
            # generator name.
            if not single_config and not contains_arch:
                cmake_args += ["-A", PLAT_TO_CMAKE[self.plat_name]]

            # Multi-config generators have a different way to specify configs
            if not single_config:
                cmake_args += [
                    f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}"
                ]
                build_args += ["--config", cfg]

        if sys.platform.startswith("darwin"):
            # Cross-compile support for macOS - respect ARCHFLAGS if set
            archs = re.findall(r"-arch (\S+)", os.environ.get("ARCHFLAGS", ""))
            if archs:
                cmake_args += [
                    "-DCMAKE_OSX_ARCHITECTURES={}".format(";".join(archs))
                ]

        # Set CMAKE_BUILD_PARALLEL_LEVEL to control the parallel build level
        # across all generators.
        if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
            # self.parallel is a Python 3 only way to set parallel jobs by hand
            # using -j in the build_ext call, not supported by pip or PyPA-build.
            if hasattr(self, "parallel") and self.parallel:
                # CMake 3.12+ only.
                build_args += [f"-j{self.parallel}"]

        build_temp = Path(self.build_temp) / ext.name
        if not build_temp.exists():
            build_temp.mkdir(parents=True)

        subprocess.run(["cmake", ext.sourcedir, *cmake_args],
                       cwd=build_temp,
                       check=True)
        subprocess.run(["cmake", "--build", ".", *build_args],
                       cwd=build_temp,
                       check=True)
    
    def run(self):
        # First, ensure ACLNN custom-ops is built and installed.
        self.run_command("build_aclnn")

        # Then, run the standard build_ext command to compile the extensions
        super().run()


class CompileGrpc(_build_py):
    """Custom build command to compile .proto files before building."""

    def run(self):
        import os
        import sys
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from arctic_inference.embedding.generate_proto import generate_grpc_code
        generate_grpc_code()
        # Run the original build_py command
        _build_py.run(self)

class build_and_install_aclnn(Command):
    description = "Build and install AclNN by running build_aclnn.sh"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def _source_cann_env(self):
        """Source CANN environment variables."""
        cann_env_path = "/usr/local/Ascend/ascend-toolkit/set_env.sh"
        if os.path.exists(cann_env_path):
            result = subprocess.run(
                ["bash", "-c", f"source {cann_env_path} && env"],
                capture_output=True,
                text=True,
                timeout=30
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    if "=" in line:
                        key, _, value = line.partition("=")
                        os.environ[key] = value
                print(f"CANN environment sourced from {cann_env_path}")
                return True
        print(f"CANN env script not found at {cann_env_path}")
        return False

    def _detect_soc_version(self):
        """Detect SOC version from npu-smi."""
        try:
            result = subprocess.run(
                ["npu-smi", "info"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                output = result.stdout.lower()
                if "910b" in output:
                    return "ascend910b"
                elif "910c" in output or "910_93" in output:
                    return "ascend910_93"
                elif "310p" in output:
                    return "ascend310p"
                else:
                    print("Could not auto-detect SOC_VERSION from npu-smi output")
                    return None
            else:
                print(f"npu-smi info failed: {result.stderr.strip()}")
                return None
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            print(f"npu-smi not found or timed out: {e}")
            return None

    def run(self):
        try:
            soc_version = os.getenv("SOC_VERSION")
            if soc_version is None:
                print("SOC_VERSION not set, sourcing CANN environment...")
                self._source_cann_env()
                
                print("Attempting to auto-detect SOC_VERSION...")
                soc_version = self._detect_soc_version()
                
                if soc_version is None:
                    print("Could not detect SOC_VERSION, skipping build_aclnn step")
                    return

            print(f"Using SOC_VERSION: {soc_version}")
            print("Running bash build_aclnn.sh ...")
            subprocess.check_call(["bash", "csrc/ascendC/build_aclnn.sh", ROOT_DIR, soc_version])
            print("build_aclnn.sh executed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error running build_aclnn.sh: {e}")
            raise SystemExit(e.returncode)

ext_modules=[]

if os.environ.get("ARCTIC_INFERENCE_PRECOMPILED_OPS", "").lower() in ("1", "true", "on"):
    ext_modules.append(
        CMakeExtension("arctic_inference.custom_ops", "csrc/custom_ops"),
    )

ext_modules.append(
     CMakeExtension("arctic_inference.suffix_decoding._C",
                   "csrc/suffix_decoding"),
)

setup(
    ext_modules=ext_modules,
    cmdclass={
        "build_ext": CMakeBuild,
        'build_py': CompileGrpc,
        # "build_aclnn": build_and_install_aclnn
    },
)
