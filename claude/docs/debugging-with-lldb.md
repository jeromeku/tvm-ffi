# Debugging tvm-ffi with LLDB

## Quick Start: Debug load_pytorch.py

### Method 1: Run Python Under LLDB (Recommended)

```bash
cd /home/jeromeku/tvm-ffi/examples/quickstart

# Start lldb with python
lldb -- python load/load_pytorch.py

# In lldb prompt:
(lldb) breakpoint set --file library_module.cc --line 1
(lldb) breakpoint set --name TVMFFIModuleLoadFromFile
(lldb) breakpoint set --name LibraryModuleNode::GetFunction
(lldb) run
```

### Method 2: Set Pending Breakpoints (For Lazy-Loaded Libraries)

The issue is that `libtvm_ffi.so` isn't loaded until Python imports `tvm_ffi.base`, so breakpoints fail. Use **pending breakpoints**:

```bash
lldb -- python load/load_pytorch.py

# Set pending breakpoints (will resolve when .so loads)
(lldb) settings set target.process.stop-on-sharedlibrary-events 1
(lldb) breakpoint set --name TVMFFIModuleLoadFromFile --skip-prologue false
(lldb) breakpoint set --file library_module.cc --line 100 --skip-prologue false
(lldb) breakpoint set --name DynamicLibraryModuleNode::GetFunction
(lldb) run

# When it stops at library load, set more breakpoints:
(lldb) breakpoint set --file library_module.cc --line 200
(lldb) continue
```

### Method 3: Break at Import and Set Breakpoints

```bash
lldb -- python load/load_pytorch.py

# Break when libtvm_ffi.so is loaded
(lldb) breakpoint set --name dlopen
(lldb) run

# When it stops at dlopen, check what's being loaded:
(lldb) frame variable
(lldb) thread backtrace

# Continue until tvm_ffi.so loads, then set real breakpoints:
(lldb) continue
# ... (may stop multiple times for different .so files)

# Once libtvm_ffi.so is loaded:
(lldb) breakpoint set --file library_module.cc --line 100
(lldb) continue
```

## Key Functions to Break On

### Module Loading Flow

```bash
# Entry point for load_module()
(lldb) breakpoint set --name TVMFFIModuleLoadFromFile

# Dynamic library loading
(lldb) breakpoint set --file library_module_dynamic_lib.cc --line 1
(lldb) breakpoint set --name DynamicLibraryModuleNode::DynamicLibraryModuleNode

# Function lookup
(lldb) breakpoint set --name DynamicLibraryModuleNode::GetFunction
(lldb) breakpoint set --name LibraryModuleNode::GetFunction

# Function calling
(lldb) breakpoint set --name TVMFFIFunctionCall
(lldb) breakpoint set --file function.cc --line 1
```

### Tensor/DLPack Flow

```bash
# Tensor creation from DLPack
(lldb) breakpoint set --name TVMFFITensorFromDLPack
(lldb) breakpoint set --name TVMFFITensorFromDLPackVersioned
(lldb) breakpoint set --file tensor.cc --line 1

# Tensor conversion back to DLPack
(lldb) breakpoint set --name TVMFFITensorToDLPackVersioned
```

## Verify Debug Symbols are Present

```bash
# Check if debug symbols exist in libtvm_ffi.so
nm -D /home/jeromeku/tvm-ffi/build/lib/libtvm_ffi.so | grep TVMFFIModuleLoadFromFile

# Check debug info with lldb
lldb /home/jeromeku/tvm-ffi/build/lib/libtvm_ffi.so
(lldb) image dump symtab libtvm_ffi.so
(lldb) image lookup --name TVMFFIModuleLoadFromFile
(lldb) image lookup --file library_module.cc
```

## Complete Debugging Session Example

```bash
cd /home/jeromeku/tvm-ffi/examples/quickstart

lldb -- python load/load_pytorch.py

# Set breakpoints before running
(lldb) breakpoint set --name TVMFFIModuleLoadFromFile
(lldb) breakpoint set --name DynamicLibraryModuleNode::GetFunction
(lldb) breakpoint set --name TVMFFIFunctionCall
(lldb) breakpoint set --file tensor.cc --line 50

# Run
(lldb) run

# When it hits first breakpoint:
(lldb) thread backtrace
(lldb) frame variable
(lldb) list  # Show source code

# Step through
(lldb) step   # Step into function
(lldb) next   # Step over
(lldb) finish # Step out

# Continue
(lldb) continue

# When done, quit
(lldb) quit
```

## Troubleshooting

### Breakpoint Not Resolving

**Symptom**: `breakpoint set --file library_module.cc --line 100` shows `Breakpoint 1: no locations (pending)`

**Cause**: Library not loaded yet

**Solution**: Use pending breakpoints or break at library load:
```bash
(lldb) settings set target.process.stop-on-sharedlibrary-events 1
(lldb) run
# Will stop when libtvm_ffi.so loads, then set breakpoints
```

### Can't Find Source File

**Symptom**: `list` command shows "unable to find source file"

**Cause**: Source path in debug info doesn't match current path

**Solution**: Set source map:
```bash
(lldb) settings set target.source-map /old/build/path /home/jeromeku/tvm-ffi
```

Or check what paths are embedded:
```bash
lldb /home/jeromeku/tvm-ffi/build/lib/libtvm_ffi.so
(lldb) image dump line-table library_module.cc
```

### Symbols Stripped

**Symptom**: `image lookup --name TVMFFIModuleLoadFromFile` returns nothing

**Cause**: Debug symbols not built or stripped

**Solution**: Rebuild with debug flags:
```bash
cd /home/jeromeku/tvm-ffi
pip uninstall apache-tvm-ffi -y
pip install --editable . --config-settings=cmake.args="-DCMAKE_BUILD_TYPE=Debug"
```

Check build used Debug mode:
```bash
grep CMAKE_BUILD_TYPE build/CMakeCache.txt
# Should show: CMAKE_BUILD_TYPE:STRING=Debug
```

## Useful LLDB Commands During Session

```bash
# Show all breakpoints
(lldb) breakpoint list

# Disable/enable breakpoint
(lldb) breakpoint disable 1
(lldb) breakpoint enable 1

# Delete breakpoint
(lldb) breakpoint delete 1

# Show backtrace with all frames
(lldb) thread backtrace all

# Show local variables
(lldb) frame variable

# Print expression
(lldb) print module_path
(lldb) print/x device_type

# Show registers
(lldb) register read

# Disassemble current function
(lldb) disassemble

# Show loaded shared libraries
(lldb) image list

# Search for symbols
(lldb) image lookup --name TVMFFIFunctionCall
(lldb) image lookup --regex ".*Module.*"

# Set watchpoint on variable
(lldb) watchpoint set variable my_var
```

## Advanced: Break at Specific Python Call

To break when Python calls a specific C++ function:

```python
# In load_pytorch.py, add before the line you want to debug:
import lldb
lldb.debugger.HandleCommand("breakpoint set --name TVMFFIModuleLoadFromFile")
```

Or use Python-level debugging to identify when to break:

```bash
lldb -- python -c "import tvm_ffi; import pdb; pdb.set_trace(); tvm_ffi.load_module('build/add_one_cuda.so')"

# In pdb:
(Pdb) # Now set lldb breakpoints
```

## Examining the Call Stack

When you hit a breakpoint in C++, examine how you got there:

```bash
(lldb) thread backtrace

# Typical stack for load_module():
# frame #0: libtvm_ffi.so`TVMFFIModuleLoadFromFile(...)
# frame #1: libtvm_ffi.so`ffi::Module::Load(...)
# frame #2: libtvm_ffi.so`_ZN3ffi6Module4LoadERKNS_6StringE (mangled)
# frame #3: core.abi3.so`__pyx_pf_7tvm_ffi_4core_42load_module (Cython)
# frame #4: core.abi3.so`__pyx_pw_7tvm_ffi_4core_43load_module (Cython wrapper)
# frame #5: Python`_PyEval_EvalFrameDefault
# frame #6: Python`_PyEval_Vector
# ...

# Show mixed Python and C++ stack:
(lldb) thread backtrace all
```

## Quick Reference: Breaking at Key Points

### Break when loading add_one_cuda.so
```bash
(lldb) breakpoint set --name dlopen
(lldb) breakpoint set --file library_module_dynamic_lib.cc --line 50
```

### Break when calling add_one_cuda function
```bash
(lldb) breakpoint set --name TVMFFIFunctionCall
(lldb) breakpoint set --file function.cc --line 200
```

### Break at tensor conversion
```bash
(lldb) breakpoint set --name TVMFFITensorFromDLPackVersioned
(lldb) breakpoint set --file tensor.cc --line 100
```

## Debugging Cython Code

The Cython extension (`core.abi3.so`) can also be debugged, but it's harder:

```bash
# Break in Cython function
(lldb) breakpoint set --name __pyx_pf_7tvm_ffi_4core_load_module

# Show Cython-generated C code
(lldb) list

# Note: Cython code is less readable, prefer debugging at C++ or Python level
```

## Example: Full Debug Session for load_pytorch.py

```bash
cd /home/jeromeku/tvm-ffi/examples/quickstart

lldb -- python load/load_pytorch.py

# Set up pending breakpoints
(lldb) breakpoint set --name TVMFFIModuleLoadFromFile
Breakpoint 1: no locations (pending)

(lldb) breakpoint set --name TVMFFIFunctionCall
Breakpoint 2: no locations (pending)

(lldb) run
Process 12345 launched: '/usr/bin/python3' (x86_64)
# ... Python loads libtvm_ffi.so ...
1 location added to Breakpoint 1
2 locations added to Breakpoint 2

Process 12345 stopped
* thread #1, name = 'python3', stop reason = breakpoint 1.1
    frame #0: libtvm_ffi.so`TVMFFIModuleLoadFromFile(...) at library_module.cc:150
   147  int TVMFFIModuleLoadFromFile(const char* path, ...) {
   148    try {
   149      std::string path_str(path);
-> 150      auto module = Module::LoadFromFile(path_str);
   151      *out = module.release();
   152      return 0;
   153    } catch (...) {

(lldb) frame variable path
(const char *) path = 0x00007fff12345678 "build/add_one_cuda.so"

(lldb) next
(lldb) next
(lldb) continue

Process 12345 stopped
* thread #1, stop reason = breakpoint 2.1
    frame #0: libtvm_ffi.so`TVMFFIFunctionCall(...) at function.cc:200
   197  int TVMFFIFunctionCall(TVMFFIObjectHandle func, TVMFFIAny* args, ...) {
   198    try {
   199      Function* f = static_cast<Function*>(func);
-> 200      (*f)(args, num_args, ret);
   201      return 0;
   202    } catch (...) {

(lldb) print num_args
(int) num_args = 2

(lldb) continue
tensor([2., 3., 4., 5., 6.], device='cuda:0')

Process 12345 exited with status = 0 (0x00000000)
(lldb) quit
```

This example shows the typical flow - the breakpoints resolve once the library loads, and you can step through the C++ code as the Python script runs.
