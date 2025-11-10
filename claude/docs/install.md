# Understanding `pip install --editable .` Build Process

## Overview

When you run `pip install --editable .` in the tvm-ffi project, a sophisticated build process orchestrated by **scikit-build-core** compiles C++ libraries, generates Cython bindings, and installs a Python package in development mode. This document explains exactly what gets built and installed, and why the examples/quickstart CMake configuration fails without it.

## The Problem: Why CMake Fails Before Installation

When building `examples/quickstart` **before** running `pip install --editable .`, you encounter this error:

```
CMake Error: Could not find package tvm_ffi
```

This happens because the quickstart example's CMakeLists.txt tries to locate the tvm-ffi package using:

**File: `examples/quickstart/CMakeLists.txt:25-36`**
```cmake
# Run `tvm_ffi.config --cmakedir` to find tvm-ffi package
find_package(
  Python
  COMPONENTS Interpreter
  REQUIRED
)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --cmakedir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE tvm_ffi_ROOT
)
find_package(tvm_ffi CONFIG REQUIRED)
```

At this point:
1. The `tvm_ffi` Python module doesn't exist yet, so `python -m tvm_ffi.config` fails
2. Even if it did exist, there are no compiled libraries or CMake config files to find
3. The CMake `find_package()` command has nothing to discover

## The Build Configuration: pyproject.toml

The build system is configured in `pyproject.toml`, which uses **scikit-build-core** as the build backend:

**File: `pyproject.toml:105-138`**
```toml
[build-system]
requires = ["scikit-build-core>=0.10.0", "cython>=3.0", "setuptools-scm"]
build-backend = "scikit_build_core.build"

[tool.scikit-build]
metadata.version.provider = "scikit_build_core.metadata.setuptools_scm"
wheel.py-api = "cp312"
minimum-version = "build-system.requires"
ninja.version = ">=1.11"
ninja.make-fallback = false

# Build configuration
build-dir = "build"
build.verbose = true

# Editable install configuration
editable.rebuild = false
editable.verbose = true

# CMake configuration
cmake.version = "CMakeLists.txt"
cmake.build-type = "Release"
cmake.args = [
  "-DTVM_FFI_ATTACH_DEBUG_SYMBOLS=ON",
  "-DTVM_FFI_BUILD_TESTS=OFF",
  "-DTVM_FFI_BUILD_PYTHON_MODULE=ON",  # ← Critical flag!
]

# Logging
logging.level = "INFO"

# Wheel configuration
wheel.packages = ["python/tvm_ffi"]
wheel.install-dir = "tvm_ffi"
```

Key configuration points:
- **Line 127**: `cmake.args` passes flags to CMake
- **Line 130**: `-DTVM_FFI_BUILD_PYTHON_MODULE=ON` triggers Python module build
- **Line 137**: `wheel.packages = ["python/tvm_ffi"]` specifies source location
- **Line 138**: `wheel.install-dir = "tvm_ffi"` specifies install location

Additionally, a CLI tool is registered:

**File: `pyproject.toml:101-103`**
```toml
[project.scripts]
tvm-ffi-config = "tvm_ffi.config:__main__"
tvm-ffi-stubgen = "tvm_ffi.stub.stubgen:__main__"
```

This creates the `tvm-ffi-config` command-line tool that examples use to locate the installation.

## What Gets Built

### 1. C++ Libraries

When `TVM_FFI_BUILD_PYTHON_MODULE=ON`, the root CMakeLists.txt builds:

**File: `CMakeLists.txt:206-280`**
```cmake
if (TVM_FFI_BUILD_PYTHON_MODULE)
  # Helper function to build the cython module
  message(STATUS "Building cython module..")
  find_package(
    Python
    COMPONENTS Interpreter Development.Module Development.SABIModule
    REQUIRED
  )

  # Generate C++ from Cython source
  set(_core_cpp ${CMAKE_CURRENT_BINARY_DIR}/core.cpp)
  set(_core_pyx ${CMAKE_CURRENT_SOURCE_DIR}/python/tvm_ffi/cython/core.pyx)

  add_custom_command(
    OUTPUT ${_core_cpp}
    COMMAND ${Python_EXECUTABLE} -m cython --cplus ${_core_pyx} -o ${_core_cpp} --module-name "tvm_ffi.core"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Transpiling ${_core_pyx} to ${_core_cpp}"
    DEPENDS ${_cython_sources}
    VERBATIM
  )

  # Build the Python extension module
  if (Python_VERSION VERSION_GREATER_EQUAL "3.12" AND NOT PYTHON_IS_FREE_THREADED)
    python_add_library(tvm_ffi_cython MODULE "${_core_cpp}" USE_SABI 3.12)
    target_link_libraries(tvm_ffi_cython PRIVATE Python::SABIModule)
    set_target_properties(tvm_ffi_cython PROPERTIES OUTPUT_NAME "core")
    if (NOT WIN32)
      set_target_properties(tvm_ffi_cython PROPERTIES SUFFIX ".abi3.so")
    endif ()
  else ()
    python_add_library(tvm_ffi_cython MODULE "${_core_cpp}" WITH_SOABI)
    set_target_properties(tvm_ffi_cython PROPERTIES OUTPUT_NAME "core")
  endif ()
```

This produces three main libraries in `build/lib/`:
- **`libtvm_ffi.so`** (5.7 MB) - Main shared library with FFI runtime
- **`libtvm_ffi_static.a`** (13.4 MB) - Static library for static linking
- **`libtvm_ffi_testing.so`** (1.0 MB) - Testing utilities (optional)

Additionally, a Cython extension module is created:
- **`build/core.abi3.so`** (519 KB) - Python C extension for fast FFI calls

### 2. CMake Targets Created

The root CMakeLists.txt defines several CMake targets:

**File: `CMakeLists.txt:34-141`**
```cmake
# ######### Target: `tvm_ffi_header` ##########
# Interface library for header-only usage
add_library(tvm_ffi_header INTERFACE)
target_compile_features(tvm_ffi_header INTERFACE cxx_std_17)

target_include_directories(
  tvm_ffi_header INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_include_directories(
  tvm_ffi_header INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/dlpack/include>
  $<INSTALL_INTERFACE:include>
)

# ######### Target: `tvm_ffi_objs` ##########
# Object library with compiled sources
add_library(tvm_ffi_objs OBJECT ${_tvm_ffi_objs_sources})
target_compile_features(tvm_ffi_objs PRIVATE cxx_std_17)
target_link_libraries(tvm_ffi_objs PUBLIC tvm_ffi_header)

# ######### Generate shared and static libraries ##########
tvm_ffi_add_target_from_obj(tvm_ffi tvm_ffi_objs)
# This creates:
#   - tvm_ffi_shared (the .so file)
#   - tvm_ffi_static (the .a file)

target_link_libraries(tvm_ffi_shared PUBLIC tvm_ffi_header)
target_link_libraries(tvm_ffi_static PUBLIC tvm_ffi_header)
```

These targets are what downstream projects (like examples/quickstart) link against.

### 3. Python Package Structure

In editable mode, pip creates symlinks so that changes to source files are immediately visible. The package structure is:

```
python/tvm_ffi/
├── __init__.py          # Main package entry point
├── config.py            # Path discovery CLI tool (key file!)
├── libinfo.py           # Library/header location utilities
├── core.pyi             # Type stubs for Cython module
├── cython/              # Cython source files
│   ├── core.pyx         # Main Cython interface
│   ├── base.pxi         # Base utilities
│   ├── device.pxi       # Device management
│   ├── dtype.pxi        # Data type handling
│   ├── error.pxi        # Error handling
│   ├── function.pxi     # Function registration
│   ├── tensor.pxi       # Tensor operations
│   ├── object.pxi       # Object model
│   └── string.pxi       # String handling
├── error.py             # Python error classes
├── module.py            # Module loading
├── registry.py          # Function registry
├── testing.py           # Testing utilities
└── _version.py          # Auto-generated version (from setuptools-scm)
```

## The Key Component: tvm_ffi.config

The `config.py` module is the bridge between the Python package and downstream CMake projects:

**File: `python/tvm_ffi/config.py:35-97`**
```python
def __main__() -> None:
    """Parse CLI args and print build and include configuration paths."""
    parser = argparse.ArgumentParser(
        description="Get various configuration information needed to compile with tvm-ffi"
    )

    parser.add_argument("--includedir", action="store_true", help="Print include directory")
    parser.add_argument("--dlpack-includedir", action="store_true", help="Print dlpack include directory")
    parser.add_argument("--cmakedir", action="store_true", help="Print cmake directory")
    parser.add_argument("--sourcedir", action="store_true", help="Print source directory")
    parser.add_argument("--libfiles", action="store_true", help="Fully qualified library filenames")
    parser.add_argument("--libdir", action="store_true", help="Print library directory")
    parser.add_argument("--libs", action="store_true", help="Libraries to be linked")
    # ... more options

    args = parser.parse_args()

    if args.includedir:
        print(libinfo.find_include_path())
    if args.dlpack_includedir:
        print(libinfo.find_dlpack_include_path())
    if args.cmakedir:
        print(libinfo.find_cmake_path())  # ← Returns path to CMake config
    if args.libdir:
        print(Path(libinfo.find_libtvm_ffi()).parent)
    if args.libfiles:
        if sys.platform.startswith("win32"):
            print(find_windows_implib())
        else:
            print(libinfo.find_libtvm_ffi())  # ← Returns path to .so file
    # ... more cases
```

### Path Discovery Logic

The `libinfo.py` module finds paths in development mode:

**File: `python/tvm_ffi/libinfo.py:146-194`**
```python
def find_cmake_path() -> str:
    """Find the preferred cmake path."""
    candidates = [
        str(Path(__file__).resolve().parent / "share" / "cmake" / "tvm_ffi"),  # Standard install
        str(Path(__file__).resolve().parent / ".." / ".." / "cmake"),  # Development mode ← Used!
    ]
    for candidate in candidates:
        if Path(candidate).is_dir():
            return candidate
    raise RuntimeError("Cannot find cmake path.")

def find_include_path() -> str:
    """Find header files for C compilation."""
    candidates = [
        str(Path(__file__).resolve().parent / "include"),         # Standard install
        str(Path(__file__).resolve().parent / ".." / ".." / "include"),  # Development mode ← Used!
    ]
    for candidate in candidates:
        if Path(candidate).is_dir():
            return candidate
    raise RuntimeError("Cannot find include path.")

def find_dlpack_include_path() -> str:
    """Find dlpack header files for C compilation."""
    install_include_path = Path(__file__).resolve().parent / "include"
    if (install_include_path / "dlpack").is_dir():
        return str(install_include_path)

    source_include_path = (
        Path(__file__).resolve().parent / ".." / ".." / "3rdparty" / "dlpack" / "include"
    )  # ← Used in development mode!
    if source_include_path.is_dir():
        return str(source_include_path)

    raise RuntimeError("Cannot find include path.")
```

For library location:

**File: `python/tvm_ffi/libinfo.py:52-131`**
```python
def get_dll_directories() -> list[str]:
    """Get the possible dll directories."""
    ffi_dir = Path(__file__).expanduser().resolve().parent
    dll_path: list[Path] = [ffi_dir / "lib"]  # Standard install location
    dll_path.append(ffi_dir / ".." / ".." / "build" / "lib")  # ← Development mode!
    dll_path.append(ffi_dir / ".." / ".." / ".." / "build" / "lib")
    # Also checks LD_LIBRARY_PATH, DYLD_LIBRARY_PATH, PATH
    # ...

def find_library_by_basename(base: str) -> str:
    """Find a shared library by base name across known directories."""
    dll_path = [Path(p) for p in get_dll_directories()]
    if sys.platform.startswith("win32"):
        lib_dll_names = [f"{base}.dll"]
    elif sys.platform.startswith("darwin"):
        lib_dll_names = [f"lib{base}.dylib", f"lib{base}.so"]
    else:  # Linux, FreeBSD, etc
        lib_dll_names = [f"lib{base}.so"]

    lib_dll_path = [p / name for name in lib_dll_names for p in dll_path]
    lib_found = [p for p in lib_dll_path if p.exists() and p.is_file()]

    if not lib_found:
        # Error with candidate list
        raise RuntimeError(f"Cannot find library: {', '.join(lib_dll_names)}")

    return str(lib_found[0])  # Returns first match (usually build/lib/libtvm_ffi.so)
```

**In development mode**, these functions resolve to:
- **cmake path**: `/home/jeromeku/tvm-ffi/cmake`
- **include path**: `/home/jeromeku/tvm-ffi/include`
- **dlpack include**: `/home/jeromeku/tvm-ffi/3rdparty/dlpack/include`
- **library**: `/home/jeromeku/tvm-ffi/build/lib/libtvm_ffi.so`

## The CMake Config File

The CMake config file that gets discovered is:

**File: `cmake/tvm_ffi-config.cmake:1-65`**
```cmake
find_package(
  Python
  COMPONENTS Interpreter
  REQUIRED
)

# Call tvm_ffi.config to get the cmake directory and set it to tvm_ffi_ROOT
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --includedir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE tvm_ffi_INCLUDE_DIR
)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --dlpack-includedir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE tvm_ffi_DLPACK_INCLUDE_DIR
)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --libfiles
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE tvm_ffi_LIB_FILES
)

message(STATUS "Finding libfiles ${tvm_ffi_LIB_FILES}")

# Create interface target with headers
add_library(tvm_ffi_header INTERFACE)
target_compile_features(tvm_ffi_header INTERFACE cxx_std_17)
target_include_directories(tvm_ffi_header INTERFACE "${tvm_ffi_INCLUDE_DIR}")
target_include_directories(tvm_ffi_header INTERFACE "${tvm_ffi_DLPACK_INCLUDE_DIR}")

# Create imported target for shared library
add_library(tvm_ffi_shared SHARED IMPORTED)
target_compile_features(tvm_ffi_shared INTERFACE cxx_std_17)

if (WIN32)
  set_target_properties(tvm_ffi_shared PROPERTIES IMPORTED_IMPLIB "${tvm_ffi_LIB_FILES}")
else ()
  set_target_properties(tvm_ffi_shared PROPERTIES IMPORTED_LOCATION "${tvm_ffi_LIB_FILES}")
endif ()

set_target_properties(
  tvm_ffi_shared PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${tvm_ffi_INCLUDE_DIR};${tvm_ffi_DLPACK_INCLUDE_DIR}"
)

include(${CMAKE_CURRENT_LIST_DIR}/Utils/Library.cmake)
```

This config file:
1. Calls `python -m tvm_ffi.config` to get all necessary paths
2. Creates `tvm_ffi_header` interface target with include directories
3. Creates `tvm_ffi_shared` imported target pointing to the compiled library
4. Makes these targets available to downstream CMake projects

## How Examples Use the Installation

Now when you build `examples/quickstart`:

**File: `examples/quickstart/CMakeLists.txt:25-42`**
```cmake
# Run `tvm_ffi.config --cmakedir` to find tvm-ffi package
find_package(
  Python
  COMPONENTS Interpreter
  REQUIRED
)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --cmakedir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE tvm_ffi_ROOT  # ← Sets to /path/to/tvm-ffi/cmake
)
find_package(tvm_ffi CONFIG REQUIRED)  # ← Finds cmake/tvm_ffi-config.cmake

if (EXAMPLE_NAME STREQUAL "compile_cpu")
  add_library(add_one_cpu SHARED compile/add_one_cpu.cc)
  target_link_libraries(add_one_cpu PRIVATE tvm_ffi_header)  # ← Uses discovered target
  target_link_libraries(add_one_cpu PRIVATE tvm_ffi_shared)  # ← Links against built library
  # ...
```

The workflow is:
1. CMake runs `python -m tvm_ffi.config --cmakedir` → returns `/path/to/tvm-ffi/cmake`
2. CMake sets `tvm_ffi_ROOT` to this path
3. `find_package(tvm_ffi CONFIG REQUIRED)` looks for `tvm_ffi-config.cmake` in `tvm_ffi_ROOT`
4. The config file runs `tvm_ffi.config` again to get include paths and library location
5. CMake targets `tvm_ffi_header` and `tvm_ffi_shared` are now available
6. The example links against these targets

## Summary: What pip install --editable . Does

1. **Compiles C++ libraries** via CMake:
   - `build/lib/libtvm_ffi.so` (main shared library)
   - `build/lib/libtvm_ffi_static.a` (static library)
   - `build/lib/libtvm_ffi_testing.so` (testing utilities)

2. **Transpiles Cython to C++** and compiles Python extension:
   - `build/core.cpp` (generated from `python/tvm_ffi/cython/core.pyx`)
   - `build/core.abi3.so` (Python C extension module)

3. **Installs Python package** in editable mode:
   - Creates symlinks from site-packages to `python/tvm_ffi/`
   - Registers `tvm-ffi-config` CLI tool in virtual environment bin

4. **Makes the package discoverable** to CMake:
   - `python -m tvm_ffi.config --cmakedir` works and returns cmake directory path
   - `python -m tvm_ffi.config --libfiles` returns path to compiled .so file
   - CMake's `find_package(tvm_ffi)` can locate the config file

5. **Creates version file**:
   - `python/tvm_ffi/_version.py` (auto-generated by setuptools-scm)

## Verification

After installation, verify everything works:

```bash
# Check CLI tool is installed
which tvm-ffi-config
# → /path/to/.venv/bin/tvm-ffi-config

# Check Python module is importable
python -c "import tvm_ffi; print(tvm_ffi.__file__)"
# → /path/to/tvm-ffi/python/tvm_ffi/__init__.py

# Check cmake path discovery
python -m tvm_ffi.config --cmakedir
# → /path/to/tvm-ffi/cmake

# Check library discovery
python -m tvm_ffi.config --libfiles
# → /path/to/tvm-ffi/build/lib/libtvm_ffi.so

# Check include paths
python -m tvm_ffi.config --includedir
# → /path/to/tvm-ffi/include

# Now examples/quickstart can build successfully
cd examples/quickstart
cmake -B build -DEXAMPLE_NAME=compile_cpu
cmake --build build
```

## Key Takeaway

The `pip install --editable .` step is **essential** because:
1. It builds the C++ libraries that examples need to link against
2. It makes the `tvm_ffi` Python module importable
3. It provides the `tvm-ffi-config` tool that CMake projects use for path discovery
4. It creates the CMake config file that downstream projects consume

Without this installation, CMake projects have no way to discover the library paths, include directories, or CMake targets needed for compilation.
