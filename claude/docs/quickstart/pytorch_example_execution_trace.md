# Frame-by-Frame Execution Trace: PyTorch Integration Example

This document provides a comprehensive walkthrough of the execution flow for the PyTorch quickstart example, tracing through Python → Bindings → C++ → CUDA kernel invocation.

## Example Code

```python
# File: examples/quickstart/load/load_pytorch.py
import tvm_ffi
mod = tvm_ffi.load_module("build/add_one_cuda.so")

import torch
x = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32, device="cuda")
y = torch.empty_like(x)
mod.add_one_cuda(x, y)
print(y)
```

```cuda
// File: examples/quickstart/compile/add_one_cuda.cu
__global__ void AddOneKernel(float* x, float* y, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = x[idx] + 1;
  }
}

void AddOne(tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
  int64_t n = x.size(0);
  float* x_data = static_cast<float*>(x.data_ptr());
  float* y_data = static_cast<float*>(y.data_ptr());
  int64_t threads = 256;
  int64_t blocks = (n + threads - 1) / threads;
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));
  AddOneKernel<<<blocks, threads, 0, stream>>>(x_data, y_data, n);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(add_one_cuda, tvm_ffi_example_cuda::AddOne);
```

---

## Execution Trace

### Frame 1: Module Loading - `tvm_ffi.load_module()`

**Python Entry Point** ([python/tvm_ffi/module.py:330-362](../../python/tvm_ffi/module.py#L330-L362))

```python
def load_module(path: str | PathLike) -> Module:
    path = fspath(path)
    return _ffi_api.ModuleLoadFromFile(path)
```

**FFI API Call** ([python/tvm_ffi/_ffi_api.py:62](../../python/tvm_ffi/_ffi_api.py#L62))

```python
def ModuleLoadFromFile(_0: str, /) -> Module: ...
```

The FFI API functions are auto-registered from C++ via the reflection system.

**C++ Implementation** ([src/ffi/extra/module.cc:110-134](../../src/ffi/extra/module.cc#L110-L134))

```cpp
Module Module::LoadFromFile(const String& file_name) {
  String format = [&file_name]() -> String {
    const char* data = file_name.data();
    for (size_t i = file_name.size(); i > 0; i--) {
      if (data[i - 1] == '.') {
        return String(data + i, file_name.size() - i);
      }
    }
    TVM_FFI_THROW(RuntimeError) << "Failed to get file format from " << file_name;
    TVM_FFI_UNREACHABLE();
  }();

  if (format == "dll" || format == "dylib" || format == "dso") {
    format = "so";
  }
  String loader_name = "ffi.Module.load_from_file." + format;
  const auto floader = tvm::ffi::Function::GetGlobal(loader_name);
  if (!floader.has_value()) {
    TVM_FFI_THROW(RuntimeError) << "Loader for `." << format << "` files is not registered...";
  }
  return (*floader)(file_name, format).cast<Module>();
}
```

**Key Operations:**
1. Extract file extension (`.so`)
2. Normalize format name (`dll/dylib/dso` → `so`)
3. Construct loader name: `"ffi.Module.load_from_file.so"`
4. Look up registered loader function in global registry
5. Invoke loader to create `Module` object

**Library Module Creation** ([src/ffi/extra/library_module.cc:175-194](../../src/ffi/extra/library_module.cc#L175-L194))

```cpp
Module CreateLibraryModule(ObjectPtr<Library> lib) {
  const char* library_bin =
      reinterpret_cast<const char*>(lib->GetSymbol(ffi::symbol::tvm_ffi_library_bin));
  void** library_ctx_addr =
      reinterpret_cast<void**>(lib->GetSymbol(ffi::symbol::tvm_ffi_library_ctx));

  ContextSymbolRegistry::Global()->InitContextSymbols(lib);
  if (library_bin != nullptr) {
    // we have embedded binaries that needs to be deserialized
    return ProcessLibraryBin(library_bin, lib, library_ctx_addr);
  } else {
    // Only have one single DSO Module
    auto lib_mod_ptr = make_object<LibraryModuleObj>(lib);
    Module root_mod = Module(lib_mod_ptr);
    if (library_ctx_addr) {
      *library_ctx_addr = root_mod.operator->();
    }
    return root_mod;
  }
}
```

**Result:** A `Module` object wrapping the loaded shared library, ready to resolve exported functions.

---

### Frame 2: Function Lookup - `mod.add_one_cuda`

**Python Attribute Access** ([python/tvm_ffi/module.py:142-149](../../python/tvm_ffi/module.py#L142-L149))

```python
def __getattr__(self, name: str) -> core.Function:
    """Accessor to allow getting functions as attributes."""
    try:
        func = self.get_function(name)
        self.__dict__[name] = func  # Cache for future access
        return func
    except AttributeError:
        raise AttributeError(f"Module has no function '{name}'")
```

**Function Resolution** ([python/tvm_ffi/module.py:151-171](../../python/tvm_ffi/module.py#L151-L171))

```python
def get_function(self, name: str, query_imports: bool = False) -> core.Function:
    func = _ffi_api.ModuleGetFunction(self, name, query_imports)
    func = cast(core.Function, func)
    if func is None:
        raise AttributeError(f"Module has no function '{name}'")
    return func
```

**C++ Function Lookup** ([src/ffi/extra/library_module.cc:45-58](../../src/ffi/extra/library_module.cc#L45-L58))

```cpp
Optional<ffi::Function> GetFunction(const String& name) final {
  TVMFFISafeCallType faddr;
  faddr = reinterpret_cast<TVMFFISafeCallType>(lib_->GetSymbolWithSymbolPrefix(name));
  // ensure the function keeps the Library Module alive
  Module self_strong_ref = GetRef<Module>(this);
  if (faddr != nullptr) {
    return ffi::Function::FromPacked([faddr, self_strong_ref](ffi::PackedArgs args,
                                                              ffi::Any* rv) {
      TVM_FFI_ICHECK_LT(rv->type_index(), ffi::TypeIndex::kTVMFFIStaticObjectBegin);
      TVM_FFI_CHECK_SAFE_CALL((*faddr)(nullptr, reinterpret_cast<const TVMFFIAny*>(args.data()),
                                       args.size(), reinterpret_cast<TVMFFIAny*>(rv)));
    });
  }
  return std::nullopt;
}
```

**Symbol Resolution Process:**
1. Look up symbol `__tvm_ffi_add_one_cuda` in loaded library (see macro expansion below)
2. Cast to `TVMFFISafeCallType` (C ABI function pointer)
3. Wrap in `ffi::Function` with lambda that:
   - Captures function pointer `faddr`
   - Captures strong reference to module (keeps DSO loaded)
   - Invokes C ABI function with packed arguments

**Macro Expansion** - `TVM_FFI_DLL_EXPORT_TYPED_FUNC` ([include/tvm/ffi/function.h:868-881](../../include/tvm/ffi/function.h#L868-L881))

```cpp
#define TVM_FFI_DLL_EXPORT_TYPED_FUNC(ExportName, Function)                            \
  extern "C" {                                                                         \
  TVM_FFI_DLL_EXPORT int __tvm_ffi_##ExportName(void* self, const TVMFFIAny* args,     \
                                                int32_t num_args, TVMFFIAny* result) { \
    TVM_FFI_SAFE_CALL_BEGIN();                                                         \
    using FuncInfo = ::tvm::ffi::details::FunctionInfo<decltype(Function)>;            \
    static std::string name = #ExportName;                                             \
    ::tvm::ffi::details::unpack_call<typename FuncInfo::RetType>(                      \
        std::make_index_sequence<FuncInfo::num_args>{}, &name, Function,               \
        reinterpret_cast<const ::tvm::ffi::AnyView*>(args), num_args,                  \
        reinterpret_cast<::tvm::ffi::Any*>(result));                                   \
    TVM_FFI_SAFE_CALL_END();                                                           \
  }                                                                                    \
  }
```

**For our example, this expands to:**
```cpp
extern "C" {
  TVM_FFI_DLL_EXPORT int __tvm_ffi_add_one_cuda(
      void* self, const TVMFFIAny* args, int32_t num_args, TVMFFIAny* result) {
    TVM_FFI_SAFE_CALL_BEGIN();
    using FuncInfo = ::tvm::ffi::details::FunctionInfo<decltype(AddOne)>;
    static std::string name = "add_one_cuda";
    ::tvm::ffi::details::unpack_call<typename FuncInfo::RetType>(
        std::make_index_sequence<FuncInfo::num_args>{}, &name, AddOne,
        reinterpret_cast<const ::tvm::ffi::AnyView*>(args), num_args,
        reinterpret_cast<::tvm::ffi::Any*>(result));
    TVM_FFI_SAFE_CALL_END();
  }
}
```

**Key Design Points:**
- **C ABI Boundary**: `extern "C"` ensures stable symbol name `__tvm_ffi_add_one_cuda`
- **Type Erasure**: Arguments passed as `TVMFFIAny*` array (type-erased values)
- **Exception Safety**: `TVM_FFI_SAFE_CALL_BEGIN/END` wraps code in try-catch
- **Type Recovery**: `unpack_call` uses template metaprogramming to recover typed arguments

---

### Frame 3: Function Invocation - `mod.add_one_cuda(x, y)`

**Python Function Call** ([python/tvm_ffi/cython/function.pxi:109-125](../../python/tvm_ffi/cython/function.pxi#L109-L125))

The Python `Function` object is implemented in Cython for performance. When called:

```python
# Conceptual flow (actual implementation in Cython)
def __call__(self, *args):
    # Convert Python arguments to TVMFFIAny array
    packed_args = pack_arguments(args)
    result = TVMFFIAny()

    # Call the wrapped C function pointer
    ret_code = self.faddr(None, packed_args, len(args), &result)
    if ret_code != 0:
        raise error from FFI

    # Convert result back to Python
    return make_ret(result)
```

**Argument Packing - PyTorch Tensors**

For PyTorch tensors `x` and `y`, the Cython code ([python/tvm_ffi/cython/function.pxi:152-188](../../python/tvm_ffi/cython/function.pxi#L152-L188)):

```cython
cdef int TVMFFIPyArgSetterDLPackExchangeAPI_(
    TVMFFIPyArgSetter* this, TVMFFIPyCallContext* ctx,
    PyObject* arg, TVMFFIAny* out
) except -1:
    cdef DLManagedTensorVersioned* temp_managed_tensor
    cdef TVMFFIObjectHandle temp_chandle
    cdef void* current_stream = NULL
    cdef const DLPackExchangeAPI* api = this.c_dlpack_exchange_api

    # Set the exchange API in context
    ctx.c_dlpack_exchange_api = api

    # Convert PyObject to DLPack using the struct's function pointer
    if api.managed_tensor_from_py_object_no_sync(arg, &temp_managed_tensor) != 0:
        return -1

    # Query current stream from producer if device is not CPU
    if temp_managed_tensor.dl_tensor.device.device_type != kDLCPU:
        if ctx.device_type == -1 and api.current_work_stream != NULL:
            # First time seeing a device, query the stream
            if api.current_work_stream(
                temp_managed_tensor.dl_tensor.device.device_type,
                temp_managed_tensor.dl_tensor.device.device_id,
                &current_stream
            ) == 0:
                ctx.stream = <TVMFFIStreamHandle>current_stream
                ctx.device_type = temp_managed_tensor.dl_tensor.device.device_type
                ctx.device_id = temp_managed_tensor.dl_tensor.device.device_id

    # Convert to TVM Tensor
    if TVMFFITensorFromDLPackVersioned(temp_managed_tensor, 0, 0, &temp_chandle) != 0:
        raise BufferError("Failed to convert DLManagedTensorVersioned to ffi.Tensor")

    out.type_index = kTVMFFITensor
    out.v_ptr = temp_chandle
    TVMFFIPyPushTempFFIObject(ctx, temp_chandle)
    return 0
```

**DLPack Conversion Steps:**

1. **PyTorch → DLPack**: Call PyTorch's `__dlpack__()` protocol to get `DLManagedTensorVersioned*`
2. **Stream Query**: Extract current CUDA stream from PyTorch tensor
3. **DLPack → TVM Tensor**: Wrap DLPack pointer in TVM's `Tensor` object
4. **Store in TVMFFIAny**: Place tensor handle in type-erased container

**Packed Argument Layout:**
```
args[0]: TVMFFIAny { type_index=kTVMFFITensor, v_ptr=<Tensor x handle> }
args[1]: TVMFFIAny { type_index=kTVMFFITensor, v_ptr=<Tensor y handle> }
```

---

### Frame 4: C ABI Function Entry - `__tvm_ffi_add_one_cuda`

**Macro-Generated Wrapper** (expanded from [examples/quickstart/compile/add_one_cuda.cu:46](../../examples/quickstart/compile/add_one_cuda.cu#L46))

```cpp
extern "C" TVM_FFI_DLL_EXPORT int __tvm_ffi_add_one_cuda(
    void* self, const TVMFFIAny* args, int32_t num_args, TVMFFIAny* result) {
  TVM_FFI_SAFE_CALL_BEGIN();

  using FuncInfo = ::tvm::ffi::details::FunctionInfo<decltype(AddOne)>;
  // FuncInfo extracts:
  //   - RetType = void
  //   - num_args = 2
  //   - Arg types = [TensorView, TensorView]

  static std::string name = "add_one_cuda";

  ::tvm::ffi::details::unpack_call<typename FuncInfo::RetType>(
      std::make_index_sequence<FuncInfo::num_args>{},  // <0, 1>
      &name,
      AddOne,  // The actual typed function
      reinterpret_cast<const ::tvm::ffi::AnyView*>(args),
      num_args,
      reinterpret_cast<::tvm::ffi::Any*>(result)
  );

  TVM_FFI_SAFE_CALL_END();
}
```

**Exception Safety Macros** ([include/tvm/ffi/function.h:54-75](../../include/tvm/ffi/function.h#L54-L75))

```cpp
#define TVM_FFI_SAFE_CALL_BEGIN() \
  try {                           \
  (void)0

#define TVM_FFI_SAFE_CALL_END()                                                                \
  return 0;                                                                                    \
  }                                                                                            \
  catch (const ::tvm::ffi::Error& err) {                                                       \
    ::tvm::ffi::details::SetSafeCallRaised(err);                                               \
    return -1;                                                                                 \
  }                                                                                            \
  catch (const ::tvm::ffi::EnvErrorAlreadySet&) {                                              \
    return -2;                                                                                 \
  }                                                                                            \
  catch (const std::exception& ex) {                                                           \
    ::tvm::ffi::details::SetSafeCallRaised(::tvm::ffi::Error("InternalError", ex.what(), "")); \
    return -1;                                                                                 \
  }                                                                                            \
  TVM_FFI_UNREACHABLE()
```

**Purpose:**
- Catches all C++ exceptions
- Converts to C-style error codes (0=success, -1=error, -2=env error)
- Stores exception in thread-local storage for Python to retrieve

---

### Frame 5: Argument Unpacking - `unpack_call`

**Template Metaprogramming Magic**

`unpack_call` uses compile-time type introspection to convert `TVMFFIAny[]` back to typed arguments:

```cpp
// Simplified conceptual implementation
template <typename R, size_t... I>
void unpack_call(
    std::index_sequence<I...>,
    const std::string* name,
    Callable func,
    const AnyView* args,
    int32_t num_args,
    Any* result
) {
  using FuncInfo = FunctionInfo<Callable>;

  // Validate argument count
  if (num_args != sizeof...(I)) {
    throw ArgumentCountMismatch(...);
  }

  // Extract typed arguments from AnyView array
  // For each index I in <0, 1>, cast args[I] to the I-th argument type
  auto typed_args = std::make_tuple(
      args[I].cast<typename FuncInfo::template ArgType<I>>()...
  );

  // Invoke the typed function
  if constexpr (std::is_void_v<R>) {
    std::apply(func, typed_args);
    *result = None;
  } else {
    *result = std::apply(func, typed_args);
  }
}
```

**For our example:**
```cpp
unpack_call<void>(
    std::index_sequence<0, 1>{},
    &name,
    AddOne,  // void AddOne(TensorView, TensorView)
    args,
    2,
    result
)

// Expands to approximately:
auto arg0 = args[0].cast<TensorView>();  // Extract x
auto arg1 = args[1].cast<TensorView>();  // Extract y
AddOne(arg0, arg1);
*result = None;  // void return
```

**Type Traits for TensorView** ([include/tvm/ffi/container/tensor.h:696-729](../../include/tvm/ffi/container/tensor.h#L696-L729))

```cpp
template <>
struct TypeTraits<TensorView> : public TypeTraitsBase {
  static constexpr bool storage_enabled = false;
  static constexpr int32_t field_static_type_index = TypeIndex::kTVMFFIDLTensorPtr;

  TVM_FFI_INLINE static void CopyToAnyView(const TensorView& src, TVMFFIAny* result) {
    result->type_index = TypeIndex::kTVMFFIDLTensorPtr;
    result->zero_padding = 0;
    TVM_FFI_CLEAR_PTR_PADDING_IN_FFI_ANY(result);
    result->v_ptr = const_cast<DLTensor*>(&(src.tensor_));
  }

  TVM_FFI_INLINE static bool CheckAnyStrict(const TVMFFIAny* src) {
    return src->type_index == TypeIndex::kTVMFFIDLTensorPtr;
  }

  TVM_FFI_INLINE static TensorView CopyFromAnyViewAfterCheck(const TVMFFIAny* src) {
    return TensorView(static_cast<DLTensor*>(src->v_ptr));
  }

  TVM_FFI_INLINE static std::optional<TensorView> TryCastFromAnyView(const TVMFFIAny* src) {
    if (src->type_index == TypeIndex::kTVMFFIDLTensorPtr) {
      return TensorView(static_cast<DLTensor*>(src->v_ptr));
    } else if (src->type_index == TypeIndex::kTVMFFITensor) {
      return TensorView(TVMFFITensorGetDLTensorPtr(src->v_obj));
    }
    return std::nullopt;
  }

  // ... TypeStr() and TypeSchema() ...
};
```

**Key Operations:**
1. Check `args[0].type_index == kTVMFFITensor || kTVMFFIDLTensorPtr`
2. Extract `DLTensor*` from the `TVMFFIAny.v_ptr`
3. Construct lightweight `TensorView` wrapping the pointer
4. Repeat for `args[1]`

---

### Frame 6: Typed Function Execution - `AddOne(x, y)`

**User Code** ([examples/quickstart/compile/add_one_cuda.cu:35-44](../../examples/quickstart/compile/add_one_cuda.cu#L35-L44))

```cpp
void AddOne(tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
  int64_t n = x.size(0);  // Get first dimension size
  float* x_data = static_cast<float*>(x.data_ptr());
  float* y_data = static_cast<float*>(y.data_ptr());
  int64_t threads = 256;
  int64_t blocks = (n + threads - 1) / threads;
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));
  AddOneKernel<<<blocks, threads, 0, stream>>>(x_data, y_data, n);
}
```

**TensorView API** ([include/tvm/ffi/container/tensor.h:529-674](../../include/tvm/ffi/container/tensor.h#L529-L674))

`TensorView` is a lightweight non-owning wrapper around `DLTensor`:

```cpp
class TensorView {
public:
  // Implicit construction from Tensor or DLTensor*
  TensorView(const Tensor& tensor) {
    TVM_FFI_ICHECK(tensor.defined());
    tensor_ = *tensor.GetDLTensorPtr();
  }

  TensorView(const DLTensor* tensor) {
    TVM_FFI_ICHECK(tensor != nullptr);
    tensor_ = *tensor;
  }

  // Accessor methods
  void* data_ptr() const { return tensor_.data; }
  DLDevice device() const { return tensor_.device; }
  int32_t ndim() const { return tensor_.ndim; }
  DLDataType dtype() const { return tensor_.dtype; }
  ShapeView shape() const { return ShapeView(tensor_.shape, tensor_.ndim); }
  int64_t size(int64_t idx) const {
    return tensor_.shape[idx >= 0 ? idx : tensor_.ndim + idx];
  }
  int64_t numel() const { return this->shape().Product(); }

private:
  DLTensor tensor_;  // Lightweight copy of DLTensor struct
};
```

**Important:** `TensorView` copies the `DLTensor` struct (24 bytes + pointers) but does **not** take ownership. The caller must ensure the underlying data remains valid.

---

### Frame 7: Stream Management - `TVMFFIEnvGetStream`

**API Call** ([include/tvm/ffi/extra/c_env_api.h](../../include/tvm/ffi/extra/c_env_api.h))

```cpp
cudaStream_t stream = static_cast<cudaStream_t>(
    TVMFFIEnvGetStream(x.device().device_type, x.device().device_id)
);
```

**Purpose:**
- Retrieves the current CUDA stream for the device
- Ensures kernel executes on the same stream as PyTorch operations
- Critical for correct synchronization and avoiding race conditions

**Stream Context Propagation:**

When the function was called from Python, the Cython bindings:
1. Queried PyTorch's current stream via DLPack API
2. Stored stream in thread-local `TVMFFIPyCallContext`
3. Made stream available to C++ via `TVMFFIEnvGetStream`

This is how TVM-FFI achieves **zero-copy, zero-synchronization** tensor exchange with PyTorch:
- No `cudaDeviceSynchronize()` needed
- No stream switching
- Kernel enqueued on PyTorch's active stream

---

### Frame 8: CUDA Kernel Launch

**Kernel Definition** ([examples/quickstart/compile/add_one_cuda.cu:28-33](../../examples/quickstart/compile/add_one_cuda.cu#L28-L33))

```cuda
__global__ void AddOneKernel(float* x, float* y, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = x[idx] + 1;
  }
}
```

**Launch Configuration:**
```cpp
int64_t n = 5;           // tensor size
int64_t threads = 256;   // threads per block
int64_t blocks = 1;      // (5 + 256 - 1) / 256 = 1
cudaStream_t stream = <PyTorch's current stream>;

AddOneKernel<<<blocks, threads, 0, stream>>>(x_data, y_data, n);
// Expands to:
// AddOneKernel<<<dim3(1), dim3(256), 0, stream>>>(x_data, y_data, 5);
```

**Execution:**
- Block 0: Threads 0-255 launch
  - Thread 0: `y[0] = x[0] + 1 = 2`
  - Thread 1: `y[1] = x[1] + 1 = 3`
  - Thread 2: `y[2] = x[2] + 1 = 4`
  - Thread 3: `y[3] = x[3] + 1 = 5`
  - Thread 4: `y[4] = x[4] + 1 = 6`
  - Threads 5-255: No-op (idx >= n)

**Memory Layout:**

Both `x_data` and `y_data` point to CUDA device memory owned by PyTorch:
```
x_data (GPU) -> [1.0, 2.0, 3.0, 4.0, 5.0]
y_data (GPU) -> [?, ?, ?, ?, ?]  (uninitialized)

After kernel:
y_data (GPU) -> [2.0, 3.0, 4.0, 5.0, 6.0]
```

No data copies occur—pointers passed directly through the entire stack.

---

### Frame 9: Return Path

**C++ to Python:**

1. **Kernel Launch Returns**: `AddOne()` returns `void`
2. **Argument Unpacker**: Sets `*result = None`
3. **C ABI Wrapper**: Returns `0` (success)
4. **Python Cython**: Checks return code, converts result to Python `None`
5. **Python User Code**: `mod.add_one_cuda(x, y)` returns `None`

**Tensor Output:**

The output tensor `y` was modified **in-place** on the GPU. When Python accesses `y`:

```python
print(y)
# tensor([2., 3., 4., 5., 6.], device='cuda:0')
```

PyTorch sees the updated values because:
- `y` still owns the same GPU memory
- Kernel wrote results to that memory
- No copies or transfers needed

---

## Core Data Structures for ABI Portability

### 1. TVMFFIAny - Type-Erased Value Container

**Definition** ([include/tvm/ffi/c_api.h:278-320](../../include/tvm/ffi/c_api.h#L278-L320))

```c
typedef struct {
  int32_t type_index;      // Discriminator tag
  uint32_t zero_padding;   // Padding (or small_str_len for strings)
  union {                  // 8-byte payload
    int64_t v_int64;
    double v_float64;
    void* v_ptr;
    TVMFFIObject* v_obj;
    DLDevice v_device;
    DLDataType v_dtype;
    // ... other POD types ...
  };
} TVMFFIAny;
```

**Design Rationale:**

- **C-compatible**: Plain struct, no C++ features, stable layout
- **Size**: 16 bytes on all platforms (4 + 4 + 8)
- **Type-safe**: `type_index` ensures runtime type checking
- **Efficient**: POD types stored inline, objects via pointer

**Type Index Categories:**

| Range | Category | Examples |
|-------|----------|----------|
| `[0, 64)` | POD types | `int64`, `float64`, `bool`, `Device`, `DataType` |
| `[64, 128)` | Static objects | `String`, `Tensor`, `Function`, `Module` |
| `[128, ∞)` | Dynamic objects | User-defined types registered at runtime |

### 2. TVMFFIObject - Reference-Counted Object Header

**Definition** ([include/tvm/ffi/c_api.h:224-270](../../include/tvm/ffi/c_api.h#L224-L270))

```c
typedef struct {
  uint64_t combined_ref_count;  // [63:32]=weak, [31:0]=strong
  int32_t type_index;
  uint32_t __padding;
  union {
    void (*deleter)(void* self, int flags);
    int64_t __ensure_align;
  };
} TVMFFIObject;
```

**Reference Counting:**

- **Strong refs**: Keep object alive
- **Weak refs**: Allow checking if object is alive
- **Combined counter**: Atomic 64-bit operations for efficiency

**Memory Layout:**

Every TVM-FFI object starts with this header:
```
+0:  combined_ref_count  (8 bytes)
+8:  type_index          (4 bytes)
+12: __padding           (4 bytes)
+16: deleter             (8 bytes)
+24: <derived class data>
```

**Example - TensorObj:**

```cpp
class TensorObj : public Object, public DLTensor {
  // Inherits TVMFFIObject header at offset 0
  // DLTensor fields at offset 24:
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
};
```

### 3. DLTensor - Universal Tensor Descriptor

**Definition** (from DLPack standard)

```c
typedef struct {
  void* data;              // Pointer to data
  DLDevice device;         // Device location
  int32_t ndim;            // Number of dimensions
  DLDataType dtype;        // Element data type
  int64_t* shape;          // Array of dimension sizes
  int64_t* strides;        // Array of strides (bytes)
  uint64_t byte_offset;    // Offset into data pointer
} DLTensor;
```

**DLDevice:**
```c
typedef struct {
  int32_t device_type;  // kDLCUDA=2, kDLCPU=1, etc.
  int32_t device_id;    // GPU index
} DLDevice;
```

**DLDataType:**
```c
typedef struct {
  uint8_t code;   // kDLFloat=2, kDLInt=0, kDLUInt=1
  uint8_t bits;   // 32, 64, etc.
  uint16_t lanes; // Vector lanes (usually 1)
} DLDataType;
```

**Cross-Framework Compatibility:**

DLTensor is defined by the DLPack standard, implemented by:
- PyTorch
- TensorFlow
- JAX
- NumPy
- CuPy
- And many more

This is how TVM-FFI achieves **zero-copy** interop—everyone speaks DLTensor.

### 4. Type Traits - Compile-Time Type Information

**Template Interface** ([include/tvm/ffi/type_traits.h](../../include/tvm/ffi/type_traits.h))

```cpp
template <typename T>
struct TypeTraits : public TypeTraitsBase {
  // Convert T → TVMFFIAny
  static void CopyToAnyView(const T& src, TVMFFIAny* result);
  static void MoveToAny(T src, TVMFFIAny* result);

  // Convert TVMFFIAny → T
  static bool CheckAnyStrict(const TVMFFIAny* src);
  static T CopyFromAnyViewAfterCheck(const TVMFFIAny* src);
  static std::optional<T> TryCastFromAnyView(const TVMFFIAny* src);

  // Type metadata
  static std::string TypeStr();
  static std::string TypeSchema();

  static constexpr int32_t field_static_type_index = ...;
};
```

**Specializations:**

| Type | `field_static_type_index` | Storage |
|------|---------------------------|---------|
| `int64_t` | `kTVMFFIInt` | Inline `v_int64` |
| `double` | `kTVMFFIFloat` | Inline `v_float64` |
| `DLDevice` | `kTVMFFIDevice` | Inline `v_device` |
| `String` | `kTVMFFIStr` | Pointer `v_obj` |
| `Tensor` | `kTVMFFITensor` | Pointer `v_obj` |
| `TensorView` | `kTVMFFIDLTensorPtr` | Pointer `v_ptr` |

**Usage in Casting:**

```cpp
// Python: func(x)  where x is a Tensor
AnyView arg = args[0];

// Try casting to TensorView
std::optional<TensorView> opt = arg.try_cast<TensorView>();
if (!opt.has_value()) {
  throw TypeError("Expected Tensor");
}
TensorView x = *opt;
```

The `TypeTraits<TensorView>` specialization handles:
1. Checking `type_index` is compatible
2. Extracting `DLTensor*` from union
3. Constructing `TensorView` wrapper

---

## Key Design Principles

### 1. ABI Stability

**C ABI Boundary:**
- All exported functions use `extern "C"`
- Arguments/returns via C-compatible types (`TVMFFIAny*`, `int`)
- No C++ types cross the boundary

**Why?**
- C++ name mangling varies by compiler
- C++ ABI unstable across compiler versions
- C ABI is universally stable

### 2. Type Erasure with Recovery

**Type Erasure:**
- Python → C++: Convert typed values to `TVMFFIAny`
- C++ → Python: Convert `TVMFFIAny` back to typed values

**Type Recovery:**
- `type_index` field enables runtime type checking
- `TypeTraits` templates enable compile-time type introspection
- Best of both worlds: static safety + dynamic flexibility

### 3. Zero-Copy Interop

**DLPack Protocol:**
- Standard tensor descriptor format
- No data copying needed
- Just pass pointers through

**Stream Management:**
- Query producer's stream
- Launch kernels on same stream
- No synchronization overhead

### 4. Exception Safety Across Languages

**C++ Exceptions → Python:**
```cpp
TVM_FFI_SAFE_CALL_BEGIN();
// C++ code that may throw
TVM_FFI_SAFE_CALL_END();
// Returns 0 on success, -1 on error
```

**Python → C++:**
```cpp
TVM_FFI_CHECK_SAFE_CALL(c_function(...));
// Checks return code, re-throws as C++ exception
```

**Thread-Local Error Storage:**
- Exceptions stored in thread-local buffer
- Retrieved by caller after error return
- Preserves full error information across ABI

---

## Summary Flow Diagram

```
Python: mod.add_one_cuda(x, y)
   │
   ├─> [Python Module.__getattr__]
   │     │
   │     └─> [FFI: ModuleGetFunction("add_one_cuda")]
   │           │
   │           └─> [C++: LibraryModuleObj::GetFunction]
   │                 │
   │                 └─> dlsym("__tvm_ffi_add_one_cuda")
   │                       │
   │                       Returns: Function object (cached)
   │
   ├─> [Python Function.__call__]
   │     │
   │     ├─> [Cython: Pack arguments]
   │     │     │
   │     │     ├─> PyTorch Tensor x → DLPack → TVMFFIAny
   │     │     └─> PyTorch Tensor y → DLPack → TVMFFIAny
   │     │
   │     ├─> [C ABI: __tvm_ffi_add_one_cuda(args, 2, &result)]
   │     │     │
   │     │     ├─> TVM_FFI_SAFE_CALL_BEGIN
   │     │     │
   │     │     ├─> [Template: unpack_call<void>]
   │     │     │     │
   │     │     │     ├─> args[0].cast<TensorView>() → x
   │     │     │     ├─> args[1].cast<TensorView>() → y
   │     │     │     │
   │     │     │     └─> [C++: AddOne(x, y)]
   │     │     │           │
   │     │     │           ├─> x.size(0) → 5
   │     │     │           ├─> x.data_ptr() → GPU pointer
   │     │     │           ├─> TVMFFIEnvGetStream() → cudaStream_t
   │     │     │           │
   │     │     │           └─> [CUDA: AddOneKernel<<<1, 256, 0, stream>>>]
   │     │     │                 │
   │     │     │                 └─> y[idx] = x[idx] + 1
   │     │     │
   │     │     └─> TVM_FFI_SAFE_CALL_END → return 0
   │     │
   │     └─> [Cython: make_ret(result)] → None
   │
   └─> Python: None
```

---

## Further Reading

- **DLPack Standard**: [https://github.com/dmlc/dlpack](https://github.com/dmlc/dlpack)
- **TVM FFI Documentation**: [docs/guides/cpp_guide.md](../../docs/guides/cpp_guide.md)
- **Function Registration**: [include/tvm/ffi/function.h](../../include/tvm/ffi/function.h)
- **Tensor Container**: [include/tvm/ffi/container/tensor.h](../../include/tvm/ffi/container/tensor.h)
- **C API Reference**: [include/tvm/ffi/c_api.h](../../include/tvm/ffi/c_api.h)
