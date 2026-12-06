//! Dynamically loaded CUDA APIs: driver API, NVRTC and cuBLAS.
//!
//! Nothing CUDA-related is needed at build time; the libraries are located at runtime.
//! Windows: nvcuda.dll from the system, NVRTC and cuBLAS from %CUDA_PATH%\bin\x64.
//! Linux (libc linked): libcuda.so.1 from the system, NVRTC and cuBLAS from
//! $CUDA_PATH/lib64 (default /usr/local/cuda) or the loader's search path.
//! Only the functions listed in the tables below are bound. All CUDA functions use the
//! C calling convention.

const std = @import("std");
const builtin = @import("builtin");

const is_windows = builtin.os.tag == .windows;

comptime {
    if (!is_windows and builtin.os.tag != .linux) @compileError("GPU support is implemented for Windows and Linux only");
}

// ------------------------------------------------------------------------------------
// Minimal dynamic loading: LoadLibraryExW on Windows (std.DynLib does not support Windows
// in Zig 0.17), dlopen on Linux (std.DynLib's own ELF loader cannot load libcuda, which
// depends on glibc).
// ------------------------------------------------------------------------------------

const HMODULE = *opaque {};
extern "kernel32" fn LoadLibraryExW(name: [*:0]const u16, file: ?*anyopaque, flags: u32) callconv(.winapi) ?HMODULE;
extern "kernel32" fn GetProcAddress(module: HMODULE, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(module: HMODULE) callconv(.winapi) i32;

/// Search the DLL's own directory (for dependencies such as cublasLt) and the default dirs.
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR = 0x00000100;
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS = 0x00001000;

pub const Library = struct {
    handle: *anyopaque,

    /// `path` is either a bare library name (system search) or an absolute path.
    pub fn open(gpa: std.mem.Allocator, path: []const u8) !Library {
        if (is_windows) {
            const wide = try std.unicode.wtf8ToWtf16LeAllocZ(gpa, path);
            defer gpa.free(wide);
            const absolute = std.fs.path.isAbsolute(path);
            const flags: u32 = if (absolute) LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS else 0;
            const h = LoadLibraryExW(wide.ptr, null, flags) orelse return error.LibraryNotFound;
            return .{ .handle = h };
        } else {
            const z = try gpa.dupeSentinel(u8, path, 0);
            defer gpa.free(z);
            const h = std.c.dlopen(z.ptr, .{ .NOW = true }) orelse return error.LibraryNotFound;
            return .{ .handle = h };
        }
    }

    pub fn close(self: Library) void {
        if (is_windows) _ = FreeLibrary(@ptrCast(self.handle)) else _ = std.c.dlclose(self.handle);
    }

    fn symbol(self: Library, name: [*:0]const u8) ?*anyopaque {
        return if (is_windows) GetProcAddress(@ptrCast(self.handle), name) else std.c.dlsym(self.handle, name);
    }

    /// Fill every field of the function table `T` by symbol name.
    pub fn bind(self: Library, comptime T: type) !T {
        var table: T = undefined;
        const info = @typeInfo(T).@"struct";
        inline for (info.field_names, info.field_types) |name, FT| {
            const sym = self.symbol(name ++ "") orelse {
                std.log.err("missing symbol {s}", .{name});
                return error.MissingSymbol;
            };
            @field(table, name) = @ptrCast(@alignCast(sym));
            _ = FT;
        }
        return table;
    }
};

// ------------------------------------------------------------------------------------
// Driver API
// ------------------------------------------------------------------------------------

pub const CUresult = c_int;
pub const CUdevice = c_int;
pub const CUdeviceptr = u64;
pub const CUcontext = ?*opaque {};
pub const CUmodule = ?*opaque {};
pub const CUfunction = ?*opaque {};
pub const CUstream = ?*opaque {};
pub const CUevent = ?*opaque {};

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;

pub const Driver = struct {
    cuInit: *const fn (flags: c_uint) callconv(.c) CUresult,
    cuGetErrorName: *const fn (r: CUresult, s: *?[*:0]const u8) callconv(.c) CUresult,
    cuDriverGetVersion: *const fn (v: *c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (n: *c_int) callconv(.c) CUresult,
    cuDeviceGet: *const fn (d: *CUdevice, ordinal: c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn (name: [*]u8, len: c_int, d: CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (v: *c_int, attr: c_int, d: CUdevice) callconv(.c) CUresult,
    cuDeviceTotalMem_v2: *const fn (bytes: *usize, d: CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (ctx: *CUcontext, d: CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease_v2: *const fn (d: CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (ctx: CUcontext) callconv(.c) CUresult,
    cuCtxSynchronize: *const fn () callconv(.c) CUresult,
    cuMemGetInfo_v2: *const fn (free: *usize, total: *usize) callconv(.c) CUresult,
    cuMemAlloc_v2: *const fn (p: *CUdeviceptr, bytes: usize) callconv(.c) CUresult,
    cuMemFree_v2: *const fn (p: CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoD_v2: *const fn (dst: CUdeviceptr, src: *const anyopaque, bytes: usize) callconv(.c) CUresult,
    cuMemcpyDtoH_v2: *const fn (dst: *anyopaque, src: CUdeviceptr, bytes: usize) callconv(.c) CUresult,
    cuMemcpyDtoD_v2: *const fn (dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) callconv(.c) CUresult,
    cuMemsetD32_v2: *const fn (dst: CUdeviceptr, v: c_uint, n: usize) callconv(.c) CUresult,
    cuModuleLoadData: *const fn (m: *CUmodule, image: *const anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (m: CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (f: *CUfunction, m: CUmodule, name: [*:0]const u8) callconv(.c) CUresult,
    cuFuncSetAttribute: *const fn (f: CUfunction, attr: c_int, value: c_int) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (
        f: CUfunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        shared: c_uint,
        stream: CUstream,
        params: ?[*]?*anyopaque,
        extra: ?[*]?*anyopaque,
    ) callconv(.c) CUresult,
    cuEventCreate: *const fn (e: *CUevent, flags: c_uint) callconv(.c) CUresult,
    cuEventRecord: *const fn (e: CUevent, s: CUstream) callconv(.c) CUresult,
    cuEventSynchronize: *const fn (e: CUevent) callconv(.c) CUresult,
    cuEventElapsedTime: *const fn (ms: *f32, start: CUevent, end: CUevent) callconv(.c) CUresult,
    cuEventDestroy_v2: *const fn (e: CUevent) callconv(.c) CUresult,
};

// ------------------------------------------------------------------------------------
// NVRTC
// ------------------------------------------------------------------------------------

pub const nvrtcResult = c_int;
pub const nvrtcProgram = ?*opaque {};

pub const Nvrtc = struct {
    nvrtcVersion: *const fn (major: *c_int, minor: *c_int) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (r: nvrtcResult) callconv(.c) [*:0]const u8,
    nvrtcCreateProgram: *const fn (
        p: *nvrtcProgram,
        src: [*:0]const u8,
        name: [*:0]const u8,
        n_headers: c_int,
        headers: ?[*]const [*:0]const u8,
        include_names: ?[*]const [*:0]const u8,
    ) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (p: nvrtcProgram, n: c_int, opts: [*]const [*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (p: nvrtcProgram, n: *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (p: nvrtcProgram, log: [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetCUBINSize: *const fn (p: nvrtcProgram, n: *usize) callconv(.c) nvrtcResult,
    nvrtcGetCUBIN: *const fn (p: nvrtcProgram, out: [*]u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (p: *nvrtcProgram) callconv(.c) nvrtcResult,
};

// ------------------------------------------------------------------------------------
// cuBLAS (column-major API)
// ------------------------------------------------------------------------------------

pub const cublasStatus = c_int;
pub const cublasHandle = ?*opaque {};
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_DEFAULT_MATH: c_int = 0;
pub const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

pub const Cublas = struct {
    cublasCreate_v2: *const fn (h: *cublasHandle) callconv(.c) cublasStatus,
    cublasDestroy_v2: *const fn (h: cublasHandle) callconv(.c) cublasStatus,
    cublasSetStream_v2: *const fn (h: cublasHandle, s: CUstream) callconv(.c) cublasStatus,
    cublasSetMathMode: *const fn (h: cublasHandle, mode: c_int) callconv(.c) cublasStatus,
    cublasSgemm_v2: *const fn (
        h: cublasHandle,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: CUdeviceptr,
        lda: c_int,
        b: CUdeviceptr,
        ldb: c_int,
        beta: *const f32,
        c: CUdeviceptr,
        ldc: c_int,
    ) callconv(.c) cublasStatus,
    cublasSgemmStridedBatched: *const fn (
        h: cublasHandle,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: CUdeviceptr,
        lda: c_int,
        stride_a: i64,
        b: CUdeviceptr,
        ldb: c_int,
        stride_b: i64,
        beta: *const f32,
        c: CUdeviceptr,
        ldc: c_int,
        stride_c: i64,
        batch: c_int,
    ) callconv(.c) cublasStatus,
    cublasGemmStridedBatchedEx: *const fn (
        h: cublasHandle,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: CUdeviceptr,
        a_type: c_int,
        lda: c_int,
        stride_a: i64,
        b: CUdeviceptr,
        b_type: c_int,
        ldb: c_int,
        stride_b: i64,
        beta: *const f32,
        c: CUdeviceptr,
        c_type: c_int,
        ldc: c_int,
        stride_c: i64,
        batch: c_int,
        compute_type: c_int,
        algo: c_int,
    ) callconv(.c) cublasStatus,
};
