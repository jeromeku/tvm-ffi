# Cython Architecture: Python-C++ FFI Bridge

## Overview

The `python/tvm_ffi/cython/` directory contains the **critical bridge** between Python and the C++ TVM FFI runtime (`libtvm_ffi.so`). It uses **Cython** to generate optimized C code that provides zero-copy, high-performance Python bindings to the C++ FFI layer.

This document explains:
1. The purpose and structure of each Cython file
2. How the Cython layer interfaces with `libtvm_ffi.so`
3. How the compiled `core.abi3.so` is loaded and used by end users

## The Three-Layer Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Python User Code (tests, examples, applications)           │
│  - import tvm_ffi                                            │
│  - tvm_ffi.Function, tvm_ffi.Tensor, etc.                   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Python Package Layer (python/tvm_ffi/*.py)                 │
│  - __init__.py, registry.py, _tensor.py, etc.               │
│  - Pure Python wrappers, utilities, type annotations        │
└────────────────────┬────────────────────────────────────────┘
                     │ imports from core module
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Cython Extension Module: core.abi3.so                      │
│  - Generated from: python/tvm_ffi/cython/*.pxi              │
│  - Compiled to: build/core.abi3.so                          │
│  - Provides: Object, Function, Tensor, etc. (Cython classes)│
└────────────────────┬────────────────────────────────────────┘
                     │ calls C API functions
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  C++ Runtime Library: libtvm_ffi.so                         │
│  - Compiled from: src/ffi/*.cc                              │
│  - Location: build/lib/libtvm_ffi.so                        │
│  - Exports: TVMFFIObjectIncRef, TVMFFIFunctionCall, etc.    │
└─────────────────────────────────────────────────────────────┘
```

## How `core.abi3.so` is Loaded

### 1. Library Loading Sequence

When a user imports `tvm_ffi`, here's what happens:

**File: `python/tvm_ffi/__init__.py:33-34`**
```python
# base always go first to load the libtvm_ffi
from . import base
from . import libinfo
```

**File: `python/tvm_ffi/base.py:43-56`**
```python
def _load_lib() -> ctypes.CDLL:
    """Load the tvm_ffi shared library by searching likely paths."""
    lib_path = libinfo.find_libtvm_ffi()  # ← Returns /path/to/build/lib/libtvm_ffi.so
    # The dll search path need to be added explicitly in windows
    if sys.platform.startswith("win32"):
        for path in libinfo.get_dll_directories():
            os.add_dll_directory(path)

    lib = ctypes.CDLL(lib_path, ctypes.RTLD_GLOBAL)  # ← CRITICAL: RTLD_GLOBAL!
    return lib

# library instance
_LIB = _load_lib()
```

**Key Point**: `ctypes.RTLD_GLOBAL` makes all symbols from `libtvm_ffi.so` available globally, so when the Cython module `core.abi3.so` is loaded, it can resolve references to C++ functions like `TVMFFIObjectIncRef`, `TVMFFIFunctionCall`, etc.

### 2. Cython Module Import

After `base.py` loads `libtvm_ffi.so`, the package imports from the Cython module:

**File: `python/tvm_ffi/__init__.py:47`**
```python
from .core import Object, ObjectConvertible, Function
```

This triggers the import of `core.abi3.so`, which was built from `core.pyx` and links against symbols now available via `RTLD_GLOBAL`.

**File: `python/tvm_ffi/cython/core.pyx:1-41`**
```python
# cython: freethreading_compatible = True
# cython: language_level=3
# cython: annotation_typing=False

# N.B. Make sure `_register_object_by_index` is called in inheritance order
include "./base.pxi"           # ← C API declarations, base utilities
include "./type_info.pxi"      # ← Type information system
include "./object.pxi"         # ← Object base class
_register_object_by_index(kTVMFFIObject, Object)
include "./error.pxi"          # ← Error handling
_register_object_by_index(kTVMFFIError, Error)
include "./dtype.pxi"          # ← Data type wrappers
_register_object_by_index(kTVMFFIDataType, DataType)
include "./device.pxi"         # ← Device management
_register_object_by_index(kTVMFFIDevice, Device)
include "./string.pxi"         # ← String/Bytes types
_register_object_by_index(kTVMFFIStr, String)
_register_object_by_index(kTVMFFIBytes, Bytes)
include "./tensor.pxi"         # ← Tensor operations
_register_object_by_index(kTVMFFITensor, Tensor)
include "./function.pxi"       # ← Function calling
_register_object_by_index(kTVMFFIFunction, Function)
```

Each `include` statement embeds the `.pxi` file into the compiled module. The `_register_object_by_index` calls set up the type registry that maps C++ type indices to Python classes.

### 3. Initialization

When `core.abi3.so` loads, it runs initialization code:

**File: `python/tvm_ffi/cython/base.pxi:452-464`**
```python
cdef _init_env_api():
    # Initialize env api for signal handling
    # Also registers the gil state release and ensure as PyErr_CheckSignals
    # function is called with gil released and we need to regrab the gil
    CHECK_CALL(TVMFFIEnvRegisterCAPI(c_str("PyErr_CheckSignals"), <void*>PyErr_CheckSignals))
    CHECK_CALL(TVMFFIEnvRegisterCAPI(c_str("PyGILState_Ensure"), <void*>PyGILState_Ensure))
    CHECK_CALL(TVMFFIEnvRegisterCAPI(c_str("PyGILState_Release"), <void*>PyGILState_Release))

_init_env_api()

# ensure testing is linked and we can run testcases
TVMFFITestingDummyTarget()
```

This registers Python C API functions with the C++ runtime so it can properly handle the GIL (Global Interpreter Lock) during callbacks.

## Cython Files: Purpose and Structure

### 1. `base.pxi` - Foundation Layer

**Purpose**: Declares all C API types and functions from `libtvm_ffi.so` and provides base utilities.

**Key Components**:

#### DLPack Declarations (`base.pxi:27-123`)
```cython
cdef extern from "dlpack/dlpack.h":
    ctypedef struct DLDataType:
        uint8_t code
        uint8_t bits
        int16_t lanes

    ctypedef struct DLDevice:
        int device_type
        int device_id

    ctypedef struct DLTensor:
        void* data
        DLDevice device
        int ndim
        DLDataType dtype
        int64_t* shape
        int64_t* strides
        uint64_t byte_offset

    ctypedef struct DLManagedTensor:
        DLTensor dl_tensor
        void* manager_ctx
        void (*deleter)(DLManagedTensor* self)

    # ... DLPack Exchange API types
```

These declarations allow Cython code to directly manipulate DLPack tensors for zero-copy interop with NumPy, PyTorch, etc.

#### TVM FFI C API Declarations (`base.pxi:126-293`)
```cython
cdef extern from "tvm/ffi/c_api.h":
    cdef enum TVMFFITypeIndex:
        kTVMFFINone = 0
        kTVMFFIInt = 1
        kTVMFFIBool = 2
        kTVMFFIFloat = 3
        kTVMFFIOpaquePtr = 4
        kTVMFFIDataType = 5
        kTVMFFIDevice = 6
        kTVMFFIDLTensorPtr = 7
        # ... more type indices
        kTVMFFIObject = 64
        kTVMFFIStr = 65
        kTVMFFIBytes = 66
        kTVMFFIError = 67
        kTVMFFIFunction = 68
        kTVMFFITensor = 70
        # ...

    ctypedef void* TVMFFIObjectHandle

    ctypedef struct TVMFFIAny:
        int32_t type_index
        int32_t zero_padding
        int64_t v_int64
        double v_float64
        void* v_ptr
        TVMFFIObject* v_obj
        const char* v_c_str
        DLDataType v_dtype
        DLDevice v_device

    # Function declarations
    int TVMFFIObjectDecRef(TVMFFIObjectHandle obj) nogil
    int TVMFFIObjectIncRef(TVMFFIObjectHandle obj) nogil
    int TVMFFIFunctionCall(TVMFFIObjectHandle func, TVMFFIAny* args,
                          int32_t num_args, TVMFFIAny* result) nogil
    # ... many more functions
```

The `TVMFFIAny` type is a **tagged union** that can hold any FFI value. This is the fundamental data type for all FFI communication.

#### Python Helpers Header (`base.pxi:319-384`)
```cython
cdef extern from "tvm_ffi_python_helpers.h":
    ctypedef struct TVMFFIPyCallContext:
        int device_type
        int device_id
        TVMFFIStreamHandle stream
        const DLPackExchangeAPI* c_dlpack_exchange_api

    ctypedef struct TVMFFIPyArgSetter:
        int (*func)(TVMFFIPyArgSetter* handle, TVMFFIPyCallContext* ctx,
                    PyObject* py_arg, TVMFFIAny* out) except -1
        const DLPackExchangeAPI* c_dlpack_exchange_api

    int TVMFFIPyFuncCall(
        TVMFFIPyArgSetterFactory setter_factory,
        void* chandle,
        PyObject* py_arg_tuple,
        TVMFFIAny* result,
        int* c_api_ret_code,
        int release_gil,
        const DLPackExchangeAPI** out_ctx_dlpack_api
    ) except -1
```

These C++ helper functions (defined in `tvm_ffi_python_helpers.h`) optimize Python→C argument conversion using a **dispatch pattern** that caches type-specific setters.

### 2. `object.pxi` - Object System Core

**Purpose**: Implements the base `Object` class that all FFI objects inherit from.

**Key Classes**:

#### `Object` - Base FFI Object (`object.pxi:80-264`)
```cython
cdef class Object:
    """Base class of all TVM FFI objects.

    This is the root Python type for objects backed by the TVM FFI
    runtime. Each instance references a handle to a C++ runtime
    object.
    """
    cdef void* chandle  # ← The C++ object handle

    def __cinit__(self):
        self.chandle = NULL

    def __dealloc__(self):
        if self.chandle != NULL:
            CHECK_CALL(TVMFFIObjectDecRef(self.chandle))  # ← Decrement refcount
            self.chandle = NULL

    def __ctypes_handle__(self) -> object:
        return ctypes_handle(self.chandle)

    def same_as(self, other: object) -> bool:
        """Return True if both references point to the same object."""
        if not isinstance(other, Object):
            return False
        return self.chandle == (<Object>other).chandle
```

**Key Design**: Each Python `Object` holds a `void* chandle` pointing to a C++ `TVMFFIObject`. Reference counting is handled automatically via `__dealloc__`.

#### Type Registry (`object.pxi:317-539`)
```cython
def _object_type_key_to_index(str type_key):
    """get the type index of object class"""
    cdef int32_t tidx
    type_key_arg = ByteArrayArg(c_str(type_key))
    if TVMFFITypeKeyToIndex(type_key_arg.cptr(), &tidx) == 0:
        return tidx
    return None

cdef inline object make_ret_object(TVMFFIAny result):
    """Convert a C FFI result to a Python object."""
    cdef int32_t type_index
    cdef object cls, obj
    type_index = result.type_index

    # Fast path: lookup in registry
    if type_index < len(TYPE_INDEX_TO_CLS) and \
       (cls := TYPE_INDEX_TO_CLS[type_index]) is not None:
        if issubclass(cls, PyNativeObject):
            obj = Object.__new__(Object)
            (<Object>obj).chandle = result.v_obj
            return cls.__from_tvm_ffi_object__(cls, obj)
    else:
        # Slow path: create fallback class dynamically
        cls = make_fallback_cls_for_type_index(type_index)

    obj = cls.__new__(cls)
    (<Object>obj).chandle = result.v_obj
    return obj

# Global type registries
cdef list TYPE_INDEX_TO_CLS = []      # type_index → Python class
cdef list TYPE_INDEX_TO_INFO = []     # type_index → TypeInfo
cdef dict TYPE_CLS_TO_INFO = {}       # Python class → TypeInfo
cdef dict TYPE_KEY_TO_INFO = {}       # type_key string → TypeInfo
```

When the C++ side returns an object, `make_ret_object` looks up the type index in the registry and constructs the appropriate Python class.

### 3. `function.pxi` - Function Calling Machinery

**Purpose**: Implements high-performance function calls between Python and C++.

**Key Components**:

#### Argument Conversion (`function.pxi:109-189`)
```cython
cdef inline int ConstructorCall(void* constructor_handle,
                                PyObject* py_arg_tuple,
                                void** handle,
                                TVMFFIPyCallContext* parent_ctx) except -1:
    """Call constructor of a handle function"""
    cdef TVMFFIAny result
    cdef int c_api_ret_code
    result.type_index = kTVMFFINone
    result.v_int64 = 0
    TVMFFIPyConstructorCall(
        TVMFFIPyArgSetterFactory_, constructor_handle, py_arg_tuple,
        &result, &c_api_ret_code, parent_ctx
    )
    CHECK_CALL(c_api_ret_code)
    handle[0] = result.v_ptr
    return 0
```

#### Optimized Argument Setters (`function.pxi:130-189`)
```cython
cdef int TVMFFIPyArgSetterTensor_(
    TVMFFIPyArgSetter* handle, TVMFFIPyCallContext* ctx,
    PyObject* arg, TVMFFIAny* out
) except -1:
    if (<Object>arg).chandle != NULL:
        out.type_index = kTVMFFITensor
        out.v_ptr = (<Tensor>arg).chandle
    else:
        out.type_index = kTVMFFIDLTensorPtr
        out.v_ptr = (<Tensor>arg).cdltensor
    return 0

cdef int TVMFFIPyArgSetterObject_(
    TVMFFIPyArgSetter* handle, TVMFFIPyCallContext* ctx,
    PyObject* arg, TVMFFIAny* out
) except -1:
    out.type_index = TVMFFIObjectGetTypeIndex((<Object>arg).chandle)
    out.v_ptr = (<Object>arg).chandle
    return 0

cdef int TVMFFIPyArgSetterDLPackExchangeAPI_(
    TVMFFIPyArgSetter* this, TVMFFIPyCallContext* ctx,
    PyObject* arg, TVMFFIAny* out
) except -1:
    cdef DLManagedTensorVersioned* temp_managed_tensor
    cdef TVMFFIObjectHandle temp_chandle
    cdef const DLPackExchangeAPI* api = this.c_dlpack_exchange_api

    # Set the exchange API in context
    ctx.c_dlpack_exchange_api = api

    # Convert PyObject to DLPack
    if api.managed_tensor_from_py_object_no_sync(arg, &temp_managed_tensor) != 0:
        return -1

    # Convert to TVM Tensor
    if TVMFFITensorFromDLPackVersioned(temp_managed_tensor, 0, 0, &temp_chandle) != 0:
        raise BufferError("Failed to convert DLManagedTensorVersioned to ffi.Tensor")

    out.type_index = kTVMFFITensor
    out.v_ptr = temp_chandle
    TVMFFIPyPushTempFFIObject(ctx, temp_chandle)
    return 0
```

These specialized setters are **dispatched dynamically** based on argument types, avoiding expensive type checks on subsequent calls.

#### Result Conversion (`function.pxi:65-103`)
```cython
cdef inline object make_ret(TVMFFIAny result, const DLPackExchangeAPI* c_ctx_dlpack_api = NULL):
    """convert result to return value."""
    cdef int32_t type_index
    type_index = result.type_index

    if type_index == kTVMFFITensor:
        return make_tensor_from_any(result, c_ctx_dlpack_api)
    elif type_index == kTVMFFIOpaquePyObject:
        return make_ret_opaque_object(result)
    elif type_index >= kTVMFFIStaticObjectBegin:
        return make_ret_object(result)

    # POD types
    if type_index == kTVMFFINone:
        return None
    elif type_index == kTVMFFIBool:
        return bool(result.v_int64)
    elif type_index == kTVMFFIInt:
        return result.v_int64
    elif type_index == kTVMFFIFloat:
        return result.v_float64
    elif type_index == kTVMFFISmallStr:
        return make_ret_small_str(result)
    elif type_index == kTVMFFISmallBytes:
        return make_ret_small_bytes(result)
    # ... more cases
```

This efficiently unpacks the tagged union based on `type_index`.

### 4. `tensor.pxi` - Tensor Operations

**Purpose**: Implements zero-copy tensor exchange via DLPack protocol.

**Key Functions**:

#### DLPack Import (`tensor.pxi:48-100`)
```cython
cdef inline int _from_dlpack_universal(
    object ext_tensor, int require_alignment,
    int require_contiguous, TVMFFIObjectHandle* out
) except -1:
    # Check if object has __dlpack__ method (Python tensor)
    if hasattr(ext_tensor, "__dlpack__"):
        _from_dlpack(
            ext_tensor.__dlpack__(),
            require_alignment,
            require_contiguous,
            out
        )
    else:
        # Check if it's a DLPack PyCapsule
        if pycapsule.PyCapsule_IsValid(ext_tensor, _c_str_dltensor_versioned):
            _from_dlpack_versioned(
                ext_tensor,
                require_alignment,
                require_contiguous,
                out
            )
        elif pycapsule.PyCapsule_IsValid(ext_tensor, _c_str_dltensor):
            _from_dlpack(
                ext_tensor,
                require_alignment,
                require_contiguous,
                out
            )
        else:
            raise TypeError("Expect from_dlpack to take either a compatible tensor or PyCapsule")
```

This allows seamless conversion from NumPy arrays, PyTorch tensors, CuPy arrays, etc. **without copying data**.

### 5. `dtype.pxi`, `device.pxi`, `string.pxi`, `error.pxi`

These files implement wrappers for specific FFI types:
- **`dtype.pxi`**: `DataType` class wrapping `DLDataType` structs
- **`device.pxi`**: `Device` class wrapping `DLDevice` structs
- **`string.pxi`**: `String` and `Bytes` classes that inherit from `str`/`bytes`
- **`error.pxi`**: `Error` class for exception handling across FFI boundary

### 6. `type_info.pxi` - Runtime Type Information

**Purpose**: Provides runtime introspection of C++ type information (fields, methods, metadata).

```cython
cdef class TypeInfo:
    """Runtime type information for FFI objects."""
    cdef public object type_cls        # Python class
    cdef public int type_index         # C++ type index
    cdef public str type_key           # Type key string
    cdef public list type_ancestors    # Ancestor type indices
    cdef public list fields            # List of TypeField
    cdef public list methods           # List of TypeMethod
    cdef public object parent_type_info
```

This enables reflection and dynamic class generation for unregistered types.

### 7. `tvm_ffi_python_helpers.h` - C++ Optimization Layer

**Purpose**: Performance-critical C++ code that optimizes Python FFI calls.

**Key Design**: The **dispatch pattern** for argument conversion:

**File: `tvm_ffi_python_helpers.h:161-200`**
```cpp
/*!
 * \brief Factory function that creates an argument setter for a given Python type.
 */
typedef int (*TVMFFIPyArgSetterFactory)(PyObject* arg, TVMFFIPyArgSetter* out);

/*!
 * \brief A manager class that handles python ffi calls.
 */
class TVMFFIPyCallManager {
 public:
  static TVMFFIPyCallManager* ThreadLocal() {
    static thread_local TVMFFIPyCallManager inst;
    return &inst;
  }

  class CallStack : public TVMFFIPyCallContext {
   public:
    CallStack(TVMFFIPyCallManager* manager, int64_t num_args) : manager_ptr_(manager) {
      // Allocate from stack or heap
      int64_t requested_count = num_args * 2;
      TVMFFIAny* stack_head = manager->temp_stack_.data() + manager->stack_top_;
      if (manager->stack_top_ + requested_count >
          static_cast<int64_t>(manager->temp_stack_.size())) {
        // allocate from heap
        heap_ptr_ = new TVMFFIAny[requested_count];
        stack_head = heap_ptr_;
      } else {
        manager->stack_top_ += requested_count;
      }
      this->packed_args = stack_head;
      // ...
    }
  };
};
```

This C++ layer provides:
1. **Thread-local call stacks** to avoid repeated allocations
2. **Type-specific argument setters** cached in a dispatch map
3. **Optimized POD type converters** (int, float, bool) defined as inline functions

## Interface with `libtvm_ffi.so`

The Cython module **does NOT link** directly against `libtvm_ffi.so` at compile time. Instead:

1. **Runtime Symbol Resolution**: When `base.py` loads `libtvm_ffi.so` with `RTLD_GLOBAL`, all exported symbols become available
2. **Lazy Binding**: The Cython module's references to C functions (e.g., `TVMFFIObjectIncRef`) are resolved at import time
3. **Zero Marshalling**: Cython code can directly call C++ functions without Python C API overhead

### Example Call Flow

When you call a registered function from Python:

```python
import tvm_ffi
func = tvm_ffi.get_global_func("testing.echo")
result = func(42)
```

**Call stack**:
```
1. Python: func(42)
   ↓
2. Cython: Function.__call__(self, *args) [in function.pxi]
   ↓
3. C++ Helper: TVMFFIPyFuncCall(...) [in tvm_ffi_python_helpers.h]
   ↓  Converts Python tuple to TVMFFIAny array
4. C API: TVMFFIFunctionCall(chandle, args, num_args, &result)
   ↓  [in libtvm_ffi.so]
5. C++ Runtime: Function::Call(...) [in src/ffi/function.cc]
   ↓  Invokes registered C++ function
6. C++ Function: testing_echo_impl(TVMFFIAny* args, TVMFFIAny* result)
   ↓  Processes arguments, writes result
7. Return path: result → TVMFFIAny → Cython → Python object
```

## End-User Perspective: How `core.abi3.so` is Used

From the user's perspective, the Cython module is **completely transparent**. They only see pure Python classes:

### Example 1: Loading a Module

**File: `examples/quickstart/load/load_numpy.py`**
```python
import tvm_ffi
mod = tvm_ffi.load_module("build/add_one_cpu.so")

import numpy as np
x = np.array([1, 2, 3, 4, 5], dtype=np.float32)
y = np.empty_like(x)
mod.add_one_cpu(x, y)
print(y)
```

**What happens**:
1. `import tvm_ffi` loads `libtvm_ffi.so` globally, then imports `core.abi3.so`
2. `tvm_ffi.load_module()` calls C++ function to load the `.so` file
3. `mod.add_one_cpu` returns a `Function` object (defined in `function.pxi`)
4. `mod.add_one_cpu(x, y)` converts NumPy arrays to DLPack tensors (zero-copy) and calls C++ function
5. Results are written back to `y` (still zero-copy)

### Example 2: Calling Registered Functions

**File: `tests/python/test_function.py:29-60`**
```python
import tvm_ffi

def test_echo():
    fecho = tvm_ffi.get_global_func("testing.echo")
    assert isinstance(fecho, tvm_ffi.Function)

    # Test each type
    assert fecho(None) is None
    assert fecho(True) is True
    assert fecho(1) == 1
    assert fecho(1.2) == 1.2
    assert fecho("hello") == "hello"
    assert fecho(b"abc") == b"abc"
    assert fecho(tvm_ffi.dtype("float32")) == tvm_ffi.dtype("float32")
    assert fecho(tvm_ffi.device("cuda:1")) == tvm_ffi.device("cuda:1")
```

**What happens**:
1. `tvm_ffi.get_global_func()` looks up the registered C++ function
2. Returns a Python `Function` object (Cython class from `function.pxi`)
3. Each call to `fecho()` goes through the optimized Cython dispatcher
4. Arguments are converted to `TVMFFIAny` using cached type-specific setters
5. C++ function is invoked via `TVMFFIFunctionCall()`
6. Result is unpacked from `TVMFFIAny` back to Python object

### Example 3: Type Checking and Introspection

```python
import tvm_ffi

obj = tvm_ffi.testing.create_object("testing.TestObjectBase")
assert isinstance(obj, tvm_ffi.Object)

# Accessing fields (via reflection)
obj.v_i64 = 42
print(obj.v_i64)  # 42

# Type information
type_info = obj.__tvm_ffi_type_info__
print(type_info.type_key)       # "testing.TestObjectBase"
print(type_info.type_index)     # Some integer
print([f.name for f in type_info.fields])  # ["v_i64", ...]
```

**What happens**:
1. Object creation calls C++ constructor function
2. Returns a handle to C++ object
3. Python `Object` instance wraps the handle
4. Field access uses reflection system (defined in `type_info.pxi`)
5. Getter/setter functions call into C++ via `TVMFFIFieldGetter`/`TVMFFIFieldSetter`

## Performance Optimizations

The Cython layer employs several optimizations:

### 1. Zero-Copy Tensor Passing
DLPack tensors are passed by pointer, avoiding data copies between Python, NumPy, PyTorch, and C++.

### 2. Type-Specific Dispatch
**File: `tvm_ffi_python_helpers.h:107-141`**
```cpp
// Predefined POD type setters
int TVMFFIPyArgSetterFloat_(TVMFFIPyArgSetter*, TVMFFIPyCallContext*,
                            PyObject* arg, TVMFFIAny* out) noexcept {
  out->type_index = kTVMFFIFloat;
  out->v_float64 = PyFloat_AsDouble(arg);  // Direct C API call, no checks
  return 0;
}

int TVMFFIPyArgSetterInt_(TVMFFIPyArgSetter*, TVMFFIPyCallContext*,
                          PyObject* arg, TVMFFIAny* out) noexcept {
  int overflow = 0;
  out->type_index = kTVMFFIInt;
  out->v_int64 = PyLong_AsLongLongAndOverflow(arg, &overflow);
  if (overflow != 0) {
    PyErr_SetString(PyExc_OverflowError, "Python int too large");
    return -1;
  }
  return 0;
}
```

After the first call, the type-specific setter is cached, eliminating type checks on subsequent calls.

### 3. GIL Release
**File: `function.pxi:47-49`**
```cython
cdef int _RELEASE_GIL_BY_DEFAULT = int(
  os.environ.get("TVM_FFI_RELEASE_GIL_BY_DEFAULT", "1")
)
```

By default, the GIL is released during C++ function calls, allowing true multi-threading for compute-intensive operations.

### 4. Stack Allocation
The C++ helper layer uses a thread-local stack to allocate `TVMFFIAny` arrays, avoiding heap allocations for most calls.

### 5. `nogil` Declarations
Most C API functions are declared with `nogil`:
```cython
int TVMFFIObjectDecRef(TVMFFIObjectHandle obj) nogil
int TVMFFIFunctionCall(TVMFFIObjectHandle func, TVMFFIAny* args,
                      int32_t num_args, TVMFFIAny* result) nogil
```

This allows Cython to release the GIL when calling these functions.

## Summary

### Key Takeaways

1. **`core.abi3.so` is the bridge**: It's a Cython-generated C extension that wraps the C++ FFI runtime with Python classes

2. **Transparent to users**: End users only see pure Python classes (`Object`, `Function`, `Tensor`) but get C++ performance

3. **Zero-copy data exchange**: DLPack protocol enables passing tensors between Python frameworks and C++ without copying

4. **Type system**: The Cython layer implements a sophisticated type registry that maps C++ type indices to Python classes dynamically

5. **Optimized dispatch**: Type-specific argument converters are cached, making repeated function calls extremely fast

6. **Proper resource management**: Reference counting is handled automatically via Cython's `__dealloc__` hooks

7. **GIL handling**: The C++ runtime can safely call back into Python by using registered GIL management functions

### Build Artifacts

After `pip install --editable .`:
- **Cython source**: `python/tvm_ffi/cython/*.pxi` → transpiled to C++ → compiled to `build/core.abi3.so`
- **Installed location**: Symlinked from site-packages to source directory
- **C++ library**: `build/lib/libtvm_ffi.so` loaded via ctypes with `RTLD_GLOBAL`
- **Type stubs**: `python/tvm_ffi/core.pyi` provides IDE autocompletion

### Why `.abi3.so`?

The `.abi3` suffix indicates **Python Stable ABI** (Application Binary Interface). This means:
- The compiled module works across Python 3.12, 3.13, 3.14, etc. without recompilation
- Only uses stable Python C API functions
- Reduces the number of wheels needed for distribution

This is enabled by the CMake configuration:

**File: `CMakeLists.txt:250-258`**
```cmake
if (Python_VERSION VERSION_GREATER_EQUAL "3.12" AND NOT PYTHON_IS_FREE_THREADED)
  # >= Python3.12, use stable ABI version
  python_add_library(tvm_ffi_cython MODULE "${_core_cpp}" USE_SABI 3.12)
  target_link_libraries(tvm_ffi_cython PRIVATE Python::SABIModule)
  set_target_properties(tvm_ffi_cython PROPERTIES OUTPUT_NAME "core")
  if (NOT WIN32)
    set_target_properties(tvm_ffi_cython PROPERTIES SUFFIX ".abi3.so")
  endif ()
endif ()
```

This is a major convenience for distribution and compatibility!
