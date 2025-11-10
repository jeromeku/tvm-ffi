# LibBacktrace Deep Dive: How TVM-FFI Captures Stack Traces

## Overview

**libbacktrace** is a library that produces symbolic backtraces (stack traces with file names, line numbers, and function names) from within a running program. TVM-FFI uses it to provide Python-style tracebacks for C++ exceptions, making debugging across language boundaries significantly easier.

## Purpose

When an error occurs in C++ code called from Python, you need to know:
1. **Where the error occurred** (file and line number)
2. **What function threw it** (demangled C++ function name)
3. **The call stack** that led to the error

Without libbacktrace, you'd only get raw addresses like `0x7f8a2c3d4e50`, which are useless without debug symbols and manual address resolution.

**With libbacktrace:**
```
  File "src/ffi/extra/module.cc", line 128, in tvm::ffi::Module::LoadFromFile
  File "examples/packaging/src/extension.cc", line 49, in my_ffi_extension::AddOne
  File "<lambda>", line 2, in __call__
```

**Without libbacktrace:**
```
  File "<unknown>", line 0, in 0x7f8a2c3d4e50
  File "<unknown>", line 0, in 0x7f8a2c3d4f12
```

## Architecture

### Build System Integration

**CMake Configuration** ([CMakeLists.txt:22-30](../../CMakeLists.txt#L22-L30))

```cmake
option(TVM_FFI_USE_LIBBACKTRACE "Enable libbacktrace" ON)
option(TVM_FFI_BACKTRACE_ON_SEGFAULT "Set signal handler to print backtrace on segfault" ON)

if (TVM_FFI_USE_LIBBACKTRACE)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/Utils/AddLibbacktrace.cmake)
endif ()
```

**External Project Build** ([cmake/Utils/AddLibbacktrace.cmake:25-87](../../cmake/Utils/AddLibbacktrace.cmake#L25-L87))

```cmake
function (_libbacktrace_compile)
  set(libbacktrace_source ${CMAKE_CURRENT_LIST_DIR}/../../3rdparty/libbacktrace)
  set(libbacktrace_prefix ${CMAKE_CURRENT_BINARY_DIR}/libbacktrace)

  ExternalProject_Add(
    project_libbacktrace
    SOURCE_DIR ${libbacktrace_source}
    CONFIGURE_COMMAND
      "sh" "${libbacktrace_source}/configure"
      "--prefix=${libbacktrace_prefix}"
      "--with-pic"  # Position-independent code for shared library
      "CFLAGS=${CMAKE_C_FLAGS} -fvisibility=hidden"  # Hide symbols
    BUILD_BYPRODUCTS "${libbacktrace_prefix}/lib/libbacktrace.a"
  )

  add_library(libbacktrace STATIC IMPORTED)
  set_target_properties(
    libbacktrace
    PROPERTIES IMPORTED_LOCATION ${libbacktrace_prefix}/lib/libbacktrace.a
  )
endfunction ()
```

**Key Points:**
- Built as **static library** to avoid runtime dependencies
- Uses **autoconf** (configure script) - why it needs `sh`
- **Symbol hiding** (`-fvisibility=hidden`) prevents pollution of global namespace
- **PIC** (`--with-pic`) enables embedding in shared libraries

**Linking** ([CMakeLists.txt:124-128](../../CMakeLists.txt#L124-L128))

```cmake
if (TARGET libbacktrace)
  target_link_libraries(tvm_ffi_objs PRIVATE libbacktrace)
  target_link_libraries(tvm_ffi_shared PRIVATE libbacktrace)
  target_link_libraries(tvm_ffi_static PRIVATE libbacktrace)
endif ()
```

On Windows, uses `DbgHelp.lib` instead (lines 130-136).

---

## Core Components

### 1. Backtrace State Initialization

**State Creation** ([src/ffi/backtrace.cc:52-56](../../src/ffi/backtrace.cc#L52-L56))

```cpp
backtrace_state* BacktraceCreate() {
  return backtrace_create_state(nullptr, 1, BacktraceCreateErrorCallback, nullptr);
}

static backtrace_state* _bt_state = BacktraceCreate();
```

**API Signature:**
```c
backtrace_state* backtrace_create_state(
    const char* filename,     // nullptr = use current executable
    int threaded,             // 1 = thread-safe
    backtrace_error_callback error_callback,
    void* data
);
```

**What it does:**
1. Opens the current executable binary (ELF on Linux, Mach-O on macOS, PE on Windows)
2. Parses **DWARF debug information** (`.debug_*` sections)
3. Builds internal data structures mapping addresses → source locations
4. Caches this state for fast lookups

**Why static initialization?**
- Expensive operation (parsing debug info)
- Do it once at library load time
- Thread-safe after initialization

### 2. Capturing a Backtrace

**Main Entry Point** ([src/ffi/backtrace.cc:119-147](../../src/ffi/backtrace.cc#L119-L147))

```cpp
const TVMFFIByteArray* TVMFFIBacktrace(const char* filename, int lineno, const char* func,
                                       int cross_ffi_boundary) {
  static thread_local std::string backtrace_str;
  static thread_local TVMFFIByteArray backtrace_array;

  tvm::ffi::BacktraceStorage backtrace;
  backtrace.stop_at_boundary = cross_ffi_boundary == 0;

  if (filename != nullptr && func != nullptr) {
    // Include the immediate caller (from __FILE__, __LINE__, __func__)
    backtrace.skip_frame_count = 2;  // Skip TVMFFIBacktrace and its caller
    if (!tvm::ffi::ShouldExcludeFrame(filename, func)) {
      backtrace.Append(filename, func, lineno);
    }
  }

  // Thread-safe backtrace capture
  if (tvm::ffi::_bt_state != nullptr) {
    static std::mutex m;
    std::scoped_lock<std::mutex> lock(m);
    backtrace_full(tvm::ffi::_bt_state, 0, tvm::ffi::BacktraceFullCallback,
                   tvm::ffi::BacktraceErrorCallback, &backtrace);
  }

  backtrace_str = backtrace.GetBacktrace();
  backtrace_array.data = backtrace_str.data();
  backtrace_array.size = backtrace_str.size();
  return &backtrace_array;
}
```

**Parameters:**
- `filename`, `lineno`, `func`: Source location of immediate caller (from `__FILE__`, `__LINE__`, `__func__`)
- `cross_ffi_boundary`: If 0, stop at FFI boundaries (Python ↔ C++)

**libbacktrace API:**
```c
int backtrace_full(
    backtrace_state* state,
    int skip,                  // Number of frames to skip
    backtrace_full_callback callback,
    backtrace_error_callback error_callback,
    void* data                 // User data passed to callback
);
```

**How it works:**

1. **Capture Stack Frames**:
   - Use platform-specific mechanism (e.g., `_Unwind_Backtrace` on POSIX)
   - Walk the call stack from current frame backwards
   - For each frame, get the **instruction pointer** (return address)

2. **Resolve Symbols**:
   - For each instruction pointer, look up in DWARF debug info
   - Find **source file**, **line number**, **function name**
   - Demangle C++ names (e.g., `_ZN3tvm3ffi6ModuleC2Ev` → `tvm::ffi::Module::Module()`)

3. **Invoke Callback**:
   - Call `BacktraceFullCallback` for each resolved frame
   - Callback can filter/format the frame

### 3. Callback for Processing Frames

**Frame Callback** ([src/ffi/backtrace.cc:87-114](../../src/ffi/backtrace.cc#L87-L114))

```cpp
int BacktraceFullCallback(void* data, uintptr_t pc, const char* filename, int lineno,
                          const char* symbol) {
  auto stack_trace = reinterpret_cast<BacktraceStorage*>(data);

  // Demangle C++ symbol name
  std::string symbol_str = "<unknown>";
  if (symbol) {
    symbol_str = DemangleName(symbol);
  } else {
    // Fallback: try backtrace_syminfo for symbol lookup
    backtrace_syminfo(_bt_state, pc, BacktraceSyminfoCallback, BacktraceErrorCallback, &symbol_str);
  }
  symbol = symbol_str.data();

  // Check limits
  if (stack_trace->ExceedBacktraceLimit()) {
    return 1;  // Stop iteration
  }

  // Stop at FFI boundary (Python ↔ C++)
  if (stack_trace->stop_at_boundary && DetectFFIBoundary(filename, symbol)) {
    return 1;
  }

  // Skip internal frames (error handling machinery, etc.)
  if (stack_trace->skip_frame_count > 0) {
    stack_trace->skip_frame_count--;
    return 0;
  }
  if (ShouldExcludeFrame(filename, symbol)) {
    return 0;
  }

  // Append to backtrace
  stack_trace->Append(filename, symbol, lineno);
  return 0;  // Continue iteration
}
```

**Return values:**
- `0`: Continue to next frame
- `1`: Stop backtrace iteration

### 4. C++ Name Demangling

**Demangler** ([src/ffi/backtrace.cc:58-69](../../src/ffi/backtrace.cc#L58-L69))

```cpp
std::string DemangleName(std::string name) {
  int status = 0;
  size_t length = name.size();
  char* demangled_name = abi::__cxa_demangle(name.c_str(), nullptr, &length, &status);
  if (demangled_name && status == 0 && length > 0) {
    name = demangled_name;
  }
  if (demangled_name) {
    std::free(demangled_name);
  }
  return name;
}
```

**Example transformations:**
```
_ZN3tvm3ffi6Module12LoadFromFileERKNS0_6StringE
  ↓
tvm::ffi::Module::LoadFromFile(tvm::ffi::String const&)

_ZNK20my_ffi_extension10IntPairObj8GetFirstEv
  ↓
my_ffi_extension::IntPairObj::GetFirst() const
```

### 5. Frame Filtering

**Exclude Utility Frames** ([src/ffi/backtrace_utils.h:56-105](../../src/ffi/backtrace_utils.h#L56-L105))

```cpp
inline bool ShouldExcludeFrame(const char* filename, const char* symbol) {
  if (symbol != nullptr) {
    // Internal FFI machinery
    if (strncmp(symbol, "tvm::ffi::Function", 18) == 0) return true;
    if (strncmp(symbol, "tvm::ffi::details::", 19) == 0) return true;
    if (strncmp(symbol, "TVMFFIBacktrace", 15) == 0) return true;
    if (strncmp(symbol, "TVMFFIErrorSetRaisedFromCStr", 28) == 0) return true;

    // C++ stdlib frames
    if (strncmp(symbol, "__libc_", 7) == 0) return true;
    if (strncmp(symbol, "ffi_call_", 9) == 0) return true;  // libffi
  }

  if (filename) {
    // FFI header-only implementations
    if (strstr(filename, "include/tvm/ffi/error.h") != nullptr) return true;
    if (strstr(filename, "include/tvm/ffi/function_details.h") != nullptr) return true;
    if (strstr(filename, "include/c++/") != nullptr) return true;  // C++ stdlib
  }

  return false;
}
```

**Detect FFI Boundaries** ([src/ffi/backtrace_utils.h:114-134](../../src/ffi/backtrace_utils.h#L114-L134))

```cpp
inline bool DetectFFIBoundary(const char* filename, const char* symbol) {
  if (symbol != nullptr) {
    // C API entry points
    if (strncmp(symbol, "TVMFFIFunctionCall", 18) == 0) return true;

    // Python C API
    if (strncmp(symbol, "slot_tp_call", 12) == 0) return true;  // Python __call__
    if (strncmp(symbol, "_Py", 3) == 0) return true;            // Python interpreter
    if (strncmp(symbol, "PyObject", 8) == 0) return true;       // Python object layer
  }
  return false;
}
```

**Purpose:**
- **Exclude frames**: Remove noise from internal machinery
- **Detect boundaries**: Stop at Python ↔ C++ transitions (Python handles its own traceback)

### 6. Backtrace Storage

**Storage Class** ([src/ffi/backtrace_utils.h:139-176](../../src/ffi/backtrace_utils.h#L139-L176))

```cpp
struct BacktraceStorage {
  std::ostringstream backtrace_stream_;
  size_t line_count_ = 0;
  size_t max_frame_size = GetBacktraceLimit();  // Default 512, env: TVM_TRACEBACK_LIMIT
  size_t skip_frame_count = 0;
  bool stop_at_boundary = true;

  void Append(const char* filename, const char* func, int lineno) {
    if (filename == nullptr) {
      if (func != nullptr) {
        // Skip useless frames like "0x0" or "<unknown>"
        if (strncmp(func, "0x0", 3) == 0 || strncmp(func, "<unknown>", 9) == 0) {
          return;
        }
        filename = "<unknown>";
      } else {
        return;
      }
    }

    // Python-style format
    backtrace_stream_ << "  File \"" << filename << "\"";
    backtrace_stream_ << ", line " << lineno;
    backtrace_stream_ << ", in " << func << '\n';
    line_count_++;
  }

  bool ExceedBacktraceLimit() const { return line_count_ >= max_frame_size; }

  std::string GetBacktrace() const { return backtrace_stream_.str(); }
};
```

**Output format (Python-style):**
```
  File "src/ffi/extra/module.cc", line 128, in tvm::ffi::Module::LoadFromFile
  File "examples/packaging/src/extension.cc", line 49, in my_ffi_extension::AddOne
```

---

## Integration with Error Handling

### Macro Usage

**Throwing with Backtrace** ([include/tvm/ffi/error.h:306-310](../../include/tvm/ffi/error.h#L306-L310))

```cpp
#define TVM_FFI_THROW(ErrorKind)                                                              \
  ::tvm::ffi::details::ErrorBuilder(#ErrorKind,                                               \
                                    TVMFFIBacktrace(__FILE__, __LINE__, TVM_FFI_FUNC_SIG, 0), \
                                    TVM_FFI_ALWAYS_LOG_BEFORE_THROW)                          \
      .stream()
```

**Usage in code:**
```cpp
TVM_FFI_THROW(RuntimeError) << "Failed to load " << filename;
```

**Expansion:**
```cpp
::tvm::ffi::details::ErrorBuilder(
    "RuntimeError",
    TVMFFIBacktrace("src/ffi/extra/module.cc", 128, "tvm::ffi::Module::LoadFromFile", 0),
    false
).stream() << "Failed to load " << filename;
```

**What happens:**
1. `TVMFFIBacktrace()` is called **immediately** at throw site
2. Captures full C++ stack trace
3. Passed to `ErrorBuilder` constructor
4. `ErrorBuilder::stream()` returns `std::ostream&` for `<<` chaining
5. Destructor throws `Error` object with backtrace

### Error Object Structure

**Error Class** ([include/tvm/ffi/error.h:139-189](../../include/tvm/ffi/error.h#L139-L189))

```cpp
class Error : public ObjectRef, public std::exception {
public:
  Error(std::string kind, std::string message, std::string backtrace) {
    data_ = make_object<details::ErrorObjFromStd>(
        std::move(kind), std::move(message), std::move(backtrace));
  }

  std::string kind() const;      // e.g., "RuntimeError", "ValueError"
  std::string message() const;   // User message
  std::string backtrace() const; // Full C++ backtrace

  std::string TracebackMostRecentCallLast() const;  // Reverse order for Python
};
```

**Underlying C Structure** ([include/tvm/ffi/c_api.h](../../include/tvm/ffi/c_api.h))

```c
typedef struct {
  TVMFFIByteArray kind;      // Error type string
  TVMFFIByteArray message;   // Error message
  TVMFFIByteArray backtrace; // Stack trace
  void (*update_backtrace)(TVMFFIObjectHandle self, const TVMFFIByteArray* backtrace, int32_t mode);
} TVMFFIErrorCell;
```

### C API Error Propagation

**Setting Error** ([src/ffi/error.cc:78-89](../../src/ffi/error.cc#L78-L89))

```cpp
void TVMFFIErrorSetRaisedFromCStr(const char* kind, const char* message) {
  // Capture backtrace here to simplify stack depth
  tvm::ffi::SafeCallContext::ThreadLocal()->SetRaisedByCstr(
      kind, message, TVMFFIBacktrace(nullptr, 0, nullptr, 0));
}
```

**Thread-Local Storage** ([src/ffi/error.cc:31-73](../../src/ffi/error.cc#L31-L73))

```cpp
class SafeCallContext {
public:
  void SetRaised(TVMFFIObjectHandle error) {
    last_error_ = details::ObjectUnsafe::ObjectPtrFromUnowned<ErrorObj>(
        static_cast<TVMFFIObject*>(error));
  }

  static SafeCallContext* ThreadLocal() {
    static thread_local SafeCallContext ctx;
    return &ctx;
  }

private:
  ObjectPtr<ErrorObj> last_error_;
};
```

**Why thread-local?**
- Multiple Python threads may call C++ concurrently
- Each thread needs its own error state
- Avoids race conditions

---

## Example: Tracing an Error

### C++ Code

```cpp
// File: examples/packaging/src/extension.cc, line 45
void RaiseError(ffi::String msg) {
    TVM_FFI_THROW(RuntimeError) << msg;
}
```

### Execution Flow

**1. Macro Expansion:**
```cpp
::tvm::ffi::details::ErrorBuilder(
    "RuntimeError",
    TVMFFIBacktrace("examples/packaging/src/extension.cc", 45, "RaiseError", 0),
    false
).stream() << msg;
```

**2. Backtrace Capture:**

Call `TVMFFIBacktrace()`:

```
→ TVMFFIBacktrace(filename="...", lineno=45, func="RaiseError", cross_ffi_boundary=0)
  → BacktraceStorage storage
  → storage.Append("examples/packaging/src/extension.cc", "RaiseError", 45)
  → backtrace_full(_bt_state, 0, BacktraceFullCallback, ..., &storage)
    → Platform-specific stack walk (_Unwind_Backtrace)
      Frame 0: 0x7f8a2c3d4e50 → Resolve via DWARF
        → File: "examples/packaging/src/extension.cc"
        → Line: 45
        → Symbol: "_ZN17my_ffi_extension10RaiseErrorEN3tvm3ffi6StringE"
          → Demangle: "my_ffi_extension::RaiseError(tvm::ffi::String)"
      Frame 1: 0x7f8a2c3d5120 → Resolve
        → File: "src/ffi/function.cc"
        → Line: 234
        → Symbol: "tvm::ffi::Function::operator()"
        → ShouldExcludeFrame() → true (skip)
      Frame 2: 0x7f8a1b2c3d10 → Resolve
        → Symbol: "PyObject_Call"
        → DetectFFIBoundary() → true (stop here, Python will handle its own traceback)
  → Return formatted string
```

**3. Error Construction:**

```cpp
Error error("RuntimeError", "error message", backtrace_string);
```

Where `backtrace_string` looks like:
```
  File "examples/packaging/src/extension.cc", line 45, in my_ffi_extension::RaiseError(tvm::ffi::String)
```

**4. Python Exception:**

When error crosses C → Python boundary, Python bindings:

```python
# Cython wrapper catches Error object
except Error as cpp_error:
    # Create Python exception with backtrace
    py_exception = RuntimeError(cpp_error.message)
    py_exception.__tvm_ffi_error__ = cpp_error
    raise py_exception
```

**5. User sees:**

```python
Traceback (most recent call last):
  File "test.py", line 10, in <module>
    raise_error("test")
  File "examples/packaging/src/extension.cc", line 45, in my_ffi_extension::RaiseError
RuntimeError: test
```

---

## Segfault Handler

### Signal Handler Installation

**SIGSEGV Handler** ([src/ffi/backtrace.cc:149-170](../../src/ffi/backtrace.cc#L149-L170))

```cpp
#if TVM_FFI_BACKTRACE_ON_SEGFAULT
void TVMFFISegFaultHandler(int sig) {
  // Capture backtrace (technically unsafe in signal handler, but we're crashing anyway)
  const TVMFFIByteArray* backtrace = TVMFFIBacktrace(nullptr, 0, nullptr, 1);
  std::cerr << "!!!!!!! Segfault encountered !!!!!!!\n"
            << std::string(backtrace->data, backtrace->size) << std::endl;

  // Re-raise with default handler to generate core dump
  struct sigaction act;
  std::memset(&act, 0, sizeof(struct sigaction));
  act.sa_flags = SA_RESETHAND;
  act.sa_handler = SIG_DFL;
  sigaction(sig, &act, nullptr);
  raise(sig);
}

__attribute__((constructor)) void TVMFFIInstallSignalHandler() {
  std::signal(SIGSEGV, TVMFFISegFaultHandler);
}
#endif
```

**How it works:**

1. `__attribute__((constructor))`: Function runs **automatically** when library loads
2. Installs `SIGSEGV` handler (segmentation fault)
3. On crash:
   - Print backtrace to stderr
   - Reset to default handler
   - Re-raise signal (triggers core dump if enabled)

**Example output:**
```
!!!!!!! Segfault encountered !!!!!!!
  File "src/ffi/extra/module.cc", line 47, in tvm::ffi::LibraryModuleObj::GetFunction
  File "examples/packaging/src/extension.cc", line 56, in my_ffi_extension::AddOne
Segmentation fault (core dumped)
```

**Why this is useful:**
- Get immediate stack trace on crash
- Don't need to run under debugger
- Core dump still generated for post-mortem debugging

---

## Platform-Specific Details

### Linux (ELF binaries)

**Debug Info Format:** DWARF (`.debug_*` sections in ELF)

**Stack Unwinding:** `_Unwind_Backtrace` from libgcc/LLVM libunwind

**Binary Parsing:** libbacktrace's `elf.c` reads ELF headers, parses DWARF

### macOS (Mach-O binaries)

**Debug Info Format:** DWARF (`.debug_*` sections) or dSYM bundles

**Stack Unwinding:** `_Unwind_Backtrace` from libunwind

**Binary Parsing:** libbacktrace's `macho.c` reads Mach-O headers

**dSYM Handling:**
```cmake
# CMakeLists.txt:318-324
if (APPLE)
  install(
    DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lib/
    DESTINATION lib
    FILES_MATCHING PATTERN "*.dSYM"  # Ship debug symbols
  )
endif ()
```

### Windows (PE binaries)

**Uses DbgHelp.lib instead of libbacktrace:**

```cmake
if (MSVC)
  target_link_libraries(tvm_ffi_objs PRIVATE DbgHelp.lib)
endif ()
```

**Implementation:** [src/ffi/backtrace_win.cc](../../src/ffi/backtrace_win.cc) (separate file)

---

## Usage in Examples

### Example 1: Packaging Extension

**C++ Code** ([examples/packaging/src/extension.cc:45-58](../../examples/packaging/src/extension.cc#L45-L58))

```cpp
void RaiseError(ffi::String msg) {
    TVM_FFI_THROW(RuntimeError) << msg;
}

void AddOne(ffi::TensorView x, ffi::TensorView y) {
  TVM_FFI_ICHECK(x.ndim() == 1) << "x must be a 1D tensor";
  DLDataType f32_dtype{kDLFloat, 32, 1};
  TVM_FFI_ICHECK(x.dtype() == f32_dtype) << "x must be a float tensor";
  TVM_FFI_ICHECK(y.ndim() == 1) << "y must be a 1D tensor";
  TVM_FFI_ICHECK(y.dtype() == f32_dtype) << "y must be a float tensor";
  TVM_FFI_ICHECK(x.size(0) == y.size(0)) << "x and y must have the same shape";
  // ... implementation
}
```

**`TVM_FFI_ICHECK` Macro:**
```cpp
#define TVM_FFI_ICHECK(cond)                                      \
  if (!(cond))                                                    \
    TVM_FFI_THROW(InternalError) << "Check failed: " #cond ": "
```

**Python Usage:**
```python
import tvm_ffi_example

# This will throw with full C++ backtrace
tvm_ffi_example.raise_error("Something went wrong")

# Output:
# RuntimeError: Something went wrong
# Traceback:
#   File "examples/packaging/src/extension.cc", line 45, in my_ffi_extension::RaiseError
#   File "<lambda>", line 1, in <module>
```

### Example 2: Testing Framework

**Test Code** ([tests/python/test_error.py:36-44](../../tests/python/test_error.py#L36-L44))

```python
def test_error_from_cxx() -> None:
    test_raise_error = tvm_ffi.get_global_func("testing.test_raise_error")

    try:
        test_raise_error("ValueError", "error XYZ")
    except ValueError as e:
        assert e.__tvm_ffi_error__.kind == "ValueError"
        assert e.__tvm_ffi_error__.message == "error XYZ"
        assert e.__tvm_ffi_error__.backtrace.find("TestRaiseError") != -1
```

**What's being tested:**
1. C++ function throws error
2. Error propagates to Python
3. Backtrace contains C++ function name "TestRaiseError"
4. Python exception has `__tvm_ffi_error__` attribute with full details

---

## Compilation Requirements

### Debug Symbols

**For accurate backtraces, compile with debug info:**

```cmake
# Development builds
cmake -DCMAKE_BUILD_TYPE=Debug ..

# Release builds with symbols (line 177-184)
cmake -DCMAKE_BUILD_TYPE=Release -DTVM_FFI_ATTACH_DEBUG_SYMBOLS=ON ..
```

**What gets embedded:**
- `-g`: Full DWARF debug info (file names, line numbers, types)
- `-g1`: Minimal debug info (just file names and line numbers, no types)
- Without `-g`: No source info, only mangled symbols from symbol table

**Source Path Remapping** ([CMakeLists.txt:189-191](../../CMakeLists.txt#L189-L191))

```cmake
# Remap file paths in debug info to be relative to project root
tvm_ffi_add_prefix_map(tvm_ffi_objs ${CMAKE_SOURCE_DIR})
```

This uses `-ffile-prefix-map` to make paths reproducible:
```
Before: /home/user/code/tvm-ffi/src/ffi/module.cc
After:  src/ffi/module.cc
```

---

## Performance Considerations

### When Backtraces Are Captured

**Only on error paths:**
- `TVM_FFI_THROW()` macro
- `TVM_FFI_ICHECK()` failure
- Signal handler (segfault)

**Not on hot paths:**
- Normal function calls
- Return values
- Success cases

### Cost of Backtrace

**Time complexity:**
1. Stack unwinding: O(stack depth) - fast, ~100-500ns per frame
2. Symbol resolution: O(log N) binary search in DWARF - ~1-10μs per frame
3. Name demangling: O(name length) - ~100ns per frame

**Total: ~10-100μs for typical 10-frame backtrace**

**Why this is acceptable:**
- Only happens on **error paths** (rare)
- Vastly cheaper than exception propagation (μs vs ms)
- Critical for debuggability

### Memory Usage

**Static overhead:**
- libbacktrace.a: ~100KB statically linked
- `backtrace_state`: ~10-100KB for DWARF index (depends on binary size)

**Per-backtrace:**
- Thread-local string buffer: grows to fit backtrace
- Reused across captures (amortized allocation)

---

## Configuration

### Environment Variables

**`TVM_TRACEBACK_LIMIT`** ([src/ffi/backtrace_utils.h:42-47](../../src/ffi/backtrace_utils.h#L42-L47))

```cpp
inline int32_t GetBacktraceLimit() {
  if (const char* env = std::getenv("TVM_TRACEBACK_LIMIT")) {
    return std::stoi(env);
  }
  return 512;  // Default: 512 frames
}
```

**Usage:**
```bash
export TVM_TRACEBACK_LIMIT=50  # Shorter backtraces
python my_script.py
```

### CMake Options

**`TVM_FFI_USE_LIBBACKTRACE`** (default: ON)
- Enables libbacktrace integration
- If OFF, falls back to simple `__FILE__:__LINE__` reporting

**`TVM_FFI_BACKTRACE_ON_SEGFAULT`** (default: ON)
- Installs SIGSEGV handler
- Prints backtrace before crash

---

## Comparison: With vs Without libbacktrace

### With libbacktrace (Enabled)

```
Traceback (most recent call last):
  File "test.py", line 15, in <module>
  File "src/ffi/extra/module.cc", line 128, in tvm::ffi::Module::LoadFromFile(tvm::ffi::String const&)
  File "src/ffi/extra/library_module.cc", line 118, in tvm::ffi::ProcessLibraryBin(char const*, tvm::ffi::ObjectPtr<tvm::ffi::Library> const&, void**)
RuntimeError: Failed to deserialize module: invalid magic number
```

**Benefits:**
- Full file paths
- Accurate line numbers
- Demangled function signatures
- Complete call stack

### Without libbacktrace (Fallback)

```
Traceback (most recent call last):
  File "test.py", line 15, in <module>
  File "src/ffi/extra/module.cc", line 128, in LoadFromFile
RuntimeError: Failed to deserialize module: invalid magic number
```

**Limitations:**
- Only immediate caller location (from `__FILE__`, `__LINE__`)
- No stack frames beyond throw site
- Harder to diagnose deep call chains

---

## Summary

**libbacktrace provides:**

1. **Symbolic Stack Traces**
   - File names, line numbers, function names
   - Across C++/Python boundary
   - Python-style formatting

2. **Automatic Capture**
   - Every `TVM_FFI_THROW()` gets backtrace
   - Segfault handler prints trace before crash
   - Zero overhead on success paths

3. **Cross-Platform**
   - Linux: ELF + DWARF
   - macOS: Mach-O + DWARF
   - Windows: PE + DbgHelp

4. **Developer-Friendly**
   - No manual symbol resolution
   - Works with optimized builds (if compiled with `-g`)
   - Integrates with Python tracebacks

**Key Design Choices:**

- **Static linking**: No runtime dependencies
- **Thread-safe**: Mutex-protected DWARF lookups
- **Symbol hiding**: No namespace pollution
- **Lazy initialization**: Parse debug info once at startup
- **Frame filtering**: Remove noise from internal machinery

**Result:** Rich, Python-style error messages for C++ code, making cross-language debugging dramatically easier.

---

## Further Reading

- **libbacktrace source**: [3rdparty/libbacktrace/](../../3rdparty/libbacktrace/)
- **Error handling**: [include/tvm/ffi/error.h](../../include/tvm/ffi/error.h)
- **Backtrace utilities**: [src/ffi/backtrace_utils.h](../../src/ffi/backtrace_utils.h)
- **DWARF Standard**: http://dwarfstd.org/
- **Exception Handling ABI**: https://itanium-cxx-abi.github.io/cxx-abi/abi-eh.html
