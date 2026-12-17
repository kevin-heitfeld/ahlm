//! GPU device: context, memory, NVRTC kernel compilation with an on-disk cubin cache,
//! typed kernel launches, event timing and row-major GEMMs via cuBLAS.
//!
//! Single device, single (default) stream. All operations are asynchronous with respect to
//! the host except explicit downloads and `sync`.

const std = @import("std");
const builtin = @import("builtin");
const api = @import("api.zig");

const is_windows = builtin.os.tag == .windows;

extern "kernel32" fn GetEnvironmentVariableW(name: [*:0]const u16, buf: ?[*]u16, size: u32) callconv(.winapi) u32;

pub const Error = error{ CudaError, NvrtcError, CublasError, NoDevice, CompileFailed, OutOfMemory };

pub fn Buffer(comptime T: type) type {
    return struct {
        ptr: api.CUdeviceptr = 0,
        len: usize = 0,

        pub const Elem = T;

        pub fn bytes(self: @This()) usize {
            return self.len * @sizeOf(T);
        }

        /// Sub-range view (no ownership).
        pub fn slice(self: @This(), off: usize, n: usize) @This() {
            std.debug.assert(off + n <= self.len);
            return .{ .ptr = self.ptr + off * @sizeOf(T), .len = n };
        }
    };
}

pub const Kernel = struct {
    f: api.CUfunction,
    name: []const u8,
};

pub const Module = struct {
    m: api.CUmodule,

    pub fn get(self: Module, dev: *Device, comptime name: [:0]const u8) Error!Kernel {
        var f: api.CUfunction = null;
        try dev.check(dev.cu.cuModuleGetFunction(&f, self.m, name.ptr));
        return .{ .f = f, .name = name };
    }
};

const Fp16CacheTag = struct {
    src: api.CUdeviceptr = 0,
    n: usize = 0,
    scale: f32 = 0,
};

pub const Device = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    lib_cuda: api.Library,
    lib_nvrtc: api.Library,
    lib_cublas: api.Library,
    cu: api.Driver,
    rtc: api.Nvrtc,
    blas: api.Cublas,
    dev: api.CUdevice,
    ctx: api.CUcontext,
    blas_handle: api.cublasHandle,
    name_buf: [256]u8,
    cc_major: u32,
    cc_minor: u32,
    sm_count: u32,
    total_mem: usize,
    cuda_path: []u8,
    cache_dir: []const u8 = ".kcache",
    /// When set, every launch and GEMM is bracketed by CUDA events (see GpuProfiler).
    prof: ?*GpuProfiler = null,
    /// TF32 tensor-core math (cuBLAS GEMMs and the tensor-core attention kernels, sm_80+).
    tf32: bool = true,
    /// FP16-input / FP32-accumulate tensor-core math (sm_75+, default on Turing/T4 when Tensor
    /// Cores are enabled; keeps all weights, norms, softmax, and AdamW in full FP32).
    fp16_tc: bool = false,
    fp16_a: Buffer(u16) = .{},
    fp16_b: Buffer(u16) = .{},
    fp16_tag_a: Fp16CacheTag = .{},
    fp16_tag_b: Fp16CacheTag = .{},
    shadow_f32_base: api.CUdeviceptr = 0,
    shadow_f32_bytes: usize = 0,
    shadow_f16_base: api.CUdeviceptr = 0,
    f32_to_f16_k: ?Kernel = null,
    f32_to_f16_mod: api.CUmodule = null,

    /// Load the CUDA libraries, create the context on device 0 and a cuBLAS handle with TF32
    /// tensor-core math enabled. Returns error.NoDevice if no CUDA GPU is usable.
    pub fn init(gpa: std.mem.Allocator, io: std.Io) !Device {
        var self: Device = undefined;
        self.gpa = gpa;
        self.io = io;
        self.cache_dir = ".kcache";
        self.prof = null;
        self.tf32 = true;
        self.fp16_tc = false;
        self.fp16_a = .{};
        self.fp16_b = .{};
        self.fp16_tag_a = .{};
        self.fp16_tag_b = .{};
        self.shadow_f32_base = 0;
        self.shadow_f32_bytes = 0;
        self.shadow_f16_base = 0;
        self.f32_to_f16_k = null;
        self.f32_to_f16_mod = null;

        self.lib_cuda = api.Library.open(gpa, if (is_windows) "nvcuda.dll" else "libcuda.so.1") catch return error.NoDevice;
        errdefer self.lib_cuda.close();
        self.cu = try self.lib_cuda.bind(api.Driver);

        // Windows: %CUDA_PATH%\bin\x64\{nvrtc64_,cublas64_}*.dll (CUDA_PATH required).
        // Linux: $CUDA_PATH/lib64/{libnvrtc,libcublas}.so* (default /usr/local/cuda), else
        // the versioned sonames through the loader's search path.
        self.cuda_path = getEnv(gpa, "CUDA_PATH") catch |e| switch (e) {
            error.EnvironmentVariableNotFound => if (is_windows) return e else try gpa.dupe(u8, "/usr/local/cuda"),
            else => return e,
        };
        errdefer gpa.free(self.cuda_path);
        const lib_dir = try std.fs.path.join(gpa, if (is_windows) &.{ self.cuda_path, "bin", "x64" } else &.{ self.cuda_path, "lib64" });
        defer gpa.free(lib_dir);
        self.lib_nvrtc = try openCudaLib(gpa, io, lib_dir, if (is_windows) "nvrtc64_" else "libnvrtc.so", &.{ "libnvrtc.so.12", "libnvrtc.so" });
        errdefer self.lib_nvrtc.close();
        self.rtc = try self.lib_nvrtc.bind(api.Nvrtc);
        self.lib_cublas = try openCudaLib(gpa, io, lib_dir, if (is_windows) "cublas64_" else "libcublas.so", &.{ "libcublas.so.12", "libcublas.so" });
        errdefer self.lib_cublas.close();
        self.blas = try self.lib_cublas.bind(api.Cublas);

        try self.check(self.cu.cuInit(0));
        var count: c_int = 0;
        try self.check(self.cu.cuDeviceGetCount(&count));
        if (count < 1) return error.NoDevice;
        try self.check(self.cu.cuDeviceGet(&self.dev, 0));
        try self.check(self.cu.cuDeviceGetName(&self.name_buf, self.name_buf.len, self.dev));

        self.cc_major = try self.attr(api.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        self.cc_minor = try self.attr(api.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        self.sm_count = try self.attr(api.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        try self.check(self.cu.cuDeviceTotalMem_v2(&self.total_mem, self.dev));
        try self.check(self.cu.cuDevicePrimaryCtxRetain(&self.ctx, self.dev));
        errdefer _ = self.cu.cuDevicePrimaryCtxRelease_v2(self.dev);
        try self.check(self.cu.cuCtxSetCurrent(self.ctx));

        try self.checkBlas(self.blas.cublasCreate_v2(&self.blas_handle));
        try self.setTf32(true);
        return self;
    }

    /// TF32 tensor cores (cuBLAS math mode and the mma.sync attention kernels) need sm_80+.
    pub fn hasTf32(self: *const Device) bool {
        return self.cc_major >= 8;
    }

    /// FP16-input / FP32-accumulate tensor cores (HMMA m16n8k8 + cublasGemmEx) need sm_75+.
    pub fn hasFp16Tc(self: *const Device) bool {
        return (self.cc_major == 7 and self.cc_minor >= 5) or self.cc_major >= 8;
    }

    /// Switch between tensor-core math (TF32 on sm_80+, FP16-input/FP32-accum on sm_75/T4)
    /// and strict f32 everywhere.
    pub fn setTf32(self: *Device, on: bool) Error!void {
        const use_tf32 = on and self.hasTf32();
        const use_fp16 = on and !use_tf32 and self.hasFp16Tc();
        try self.checkBlas(self.blas.cublasSetMathMode(self.blas_handle, if (use_tf32) api.CUBLAS_TF32_TENSOR_OP_MATH else api.CUBLAS_DEFAULT_MATH));
        self.tf32 = use_tf32;
        self.fp16_tc = use_fp16;
    }

    /// Explicitly enable or disable FP16-input / FP32-accumulate tensor cores (works on sm_75+
    /// including sm_80+ for testing/benchmarking).
    pub fn setFp16Tc(self: *Device, on: bool) Error!void {
        const use = on and self.hasFp16Tc();
        if (use) {
            try self.checkBlas(self.blas.cublasSetMathMode(self.blas_handle, api.CUBLAS_DEFAULT_MATH));
            self.tf32 = false;
            self.fp16_tc = true;
        } else {
            self.fp16_tc = false;
        }
    }

    pub fn deinit(self: *Device) void {
        self.free(self.fp16_a);
        self.free(self.fp16_b);
        if (self.f32_to_f16_mod != null) _ = self.cu.cuModuleUnload(self.f32_to_f16_mod);
        _ = self.blas.cublasDestroy_v2(self.blas_handle);
        _ = self.cu.cuDevicePrimaryCtxRelease_v2(self.dev);
        self.lib_cublas.close();
        self.lib_nvrtc.close();
        self.lib_cuda.close();
        self.gpa.free(self.cuda_path);
    }

    /// Device name (derived on demand: a stored slice into name_buf would dangle after the
    /// struct is copied out of init()).
    pub fn deviceName(self: *const Device) []const u8 {
        return std.mem.sliceTo(&self.name_buf, 0);
    }

    fn attr(self: *Device, a: c_int) Error!u32 {
        var v: c_int = 0;
        try self.check(self.cu.cuDeviceGetAttribute(&v, a, self.dev));
        return @intCast(v);
    }

    pub fn check(self: *Device, r: api.CUresult) Error!void {
        if (r == 0) return;
        var s: ?[*:0]const u8 = null;
        _ = self.cu.cuGetErrorName(r, &s);
        std.log.err("CUDA error {d}: {s}", .{ r, if (s) |p| std.mem.sliceTo(p, 0) else "?" });
        return error.CudaError;
    }

    pub fn checkBlas(_: *Device, r: api.cublasStatus) Error!void {
        if (r == 0) return;
        std.log.err("cuBLAS error {d}", .{r});
        return error.CublasError;
    }

    fn checkRtc(self: *Device, r: api.nvrtcResult) Error!void {
        if (r == 0) return;
        std.log.err("NVRTC error {d}: {s}", .{ r, std.mem.sliceTo(self.rtc.nvrtcGetErrorString(r), 0) });
        return error.NvrtcError;
    }

    pub fn sync(self: *Device) Error!void {
        try self.check(self.cu.cuCtxSynchronize());
    }

    pub fn memInfo(self: *Device) Error!struct { free: usize, total: usize } {
        var f: usize = 0;
        var t: usize = 0;
        try self.check(self.cu.cuMemGetInfo_v2(&f, &t));
        return .{ .free = f, .total = t };
    }

    // ---------------------------------------------------------------- memory

    pub fn alloc(self: *Device, comptime T: type, n: usize) Error!Buffer(T) {
        var p: api.CUdeviceptr = 0;
        try self.check(self.cu.cuMemAlloc_v2(&p, @max(1, n) * @sizeOf(T)));
        return .{ .ptr = p, .len = n };
    }

    pub fn allocZero(self: *Device, comptime T: type, n: usize) Error!Buffer(T) {
        const b = try self.alloc(T, n);
        try self.zero(T, b);
        return b;
    }

    fn invalidateFp16Cache(self: *Device) void {
        self.fp16_tag_a.src = 0;
        self.fp16_tag_b.src = 0;
    }

    pub fn free(self: *Device, buf: anytype) void {
        self.invalidateFp16Cache();
        if (buf.ptr != 0) _ = self.cu.cuMemFree_v2(buf.ptr);
    }

    pub fn zero(self: *Device, comptime T: type, buf: Buffer(T)) Error!void {
        comptime std.debug.assert(@sizeOf(T) % 4 == 0);
        if (buf.len == 0) return;
        self.invalidateFp16Cache();
        try self.check(self.cu.cuMemsetD32_v2(buf.ptr, 0, buf.bytes() / 4));
    }

    pub fn upload(self: *Device, comptime T: type, dst: Buffer(T), src: []const T) Error!void {
        std.debug.assert(src.len <= dst.len);
        if (src.len == 0) return;
        self.invalidateFp16Cache();
        try self.check(self.cu.cuMemcpyHtoD_v2(dst.ptr, src.ptr, src.len * @sizeOf(T)));
    }

    pub fn download(self: *Device, comptime T: type, dst: []T, src: Buffer(T)) Error!void {
        std.debug.assert(dst.len <= src.len);
        if (dst.len == 0) return;
        try self.check(self.cu.cuMemcpyDtoH_v2(dst.ptr, src.ptr, dst.len * @sizeOf(T)));
    }

    pub fn copy(self: *Device, comptime T: type, dst: Buffer(T), src: Buffer(T)) Error!void {
        std.debug.assert(src.len <= dst.len);
        if (src.len == 0) return;
        self.invalidateFp16Cache();
        try self.check(self.cu.cuMemcpyDtoD_v2(dst.ptr, src.ptr, src.bytes()));
    }

    // ---------------------------------------------------------------- kernels

    /// Compile CUDA C source with NVRTC for this device (or load the cached cubin) and load it.
    pub fn compile(self: *Device, name: []const u8, source: []const u8) !Module {
        var arch_buf: [64]u8 = undefined;
        const arch = try std.fmt.bufPrintSentinel(&arch_buf, "--gpu-architecture=sm_{d}{d}", .{ self.cc_major, self.cc_minor }, 0);
        const inc = try std.fmt.allocPrintSentinel(self.gpa, "-I{s}{c}include", .{ self.cuda_path, std.fs.path.sep }, 0);
        defer self.gpa.free(inc);
        const opts = [_][*:0]const u8{ arch.ptr, "-std=c++17", "-default-device", "-lineinfo", inc.ptr };

        var major: c_int = 0;
        var minor: c_int = 0;
        try self.checkRtc(self.rtc.nvrtcVersion(&major, &minor));
        var h = std.hash.Wyhash.init(0x41484C4D);
        h.update(source);
        for (opts) |o| h.update(std.mem.sliceTo(o, 0));
        h.update(std.mem.asBytes(&major));
        h.update(std.mem.asBytes(&minor));
        var path_buf: [512]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}-{x:0>16}.cubin", .{ self.cache_dir, name, h.final() });

        const cwd = std.Io.Dir.cwd();
        const cubin = cwd.readFileAlloc(self.io, cache_path, self.gpa, .limited(64 << 20)) catch |e| switch (e) {
            error.FileNotFound => try self.nvrtcCompile(name, source, &opts, cache_path),
            else => return e,
        };
        defer self.gpa.free(cubin);

        var m: api.CUmodule = null;
        try self.check(self.cu.cuModuleLoadData(&m, cubin.ptr));
        return .{ .m = m };
    }

    fn nvrtcCompile(self: *Device, name: []const u8, source: []const u8, opts: []const [*:0]const u8, cache_path: []const u8) ![]u8 {
        const src_z = try self.gpa.dupeSentinel(u8, source, 0);
        defer self.gpa.free(src_z);
        const name_z = try self.gpa.dupeSentinel(u8, name, 0);
        defer self.gpa.free(name_z);
        var prog: api.nvrtcProgram = null;
        try self.checkRtc(self.rtc.nvrtcCreateProgram(&prog, src_z.ptr, name_z.ptr, 0, null, null));
        defer _ = self.rtc.nvrtcDestroyProgram(&prog);
        const res = self.rtc.nvrtcCompileProgram(prog, @intCast(opts.len), opts.ptr);
        var log_len: usize = 0;
        _ = self.rtc.nvrtcGetProgramLogSize(prog, &log_len);
        if (log_len > 1) {
            const log = try self.gpa.alloc(u8, log_len);
            defer self.gpa.free(log);
            _ = self.rtc.nvrtcGetProgramLog(prog, log.ptr);
            if (res != 0) std.log.err("NVRTC compile log for {s}:\n{s}", .{ name, log }) else std.log.debug("NVRTC log for {s}:\n{s}", .{ name, log });
        }
        if (res != 0) return error.CompileFailed;
        var n: usize = 0;
        try self.checkRtc(self.rtc.nvrtcGetCUBINSize(prog, &n));
        const cubin = try self.gpa.alloc(u8, n);
        errdefer self.gpa.free(cubin);
        try self.checkRtc(self.rtc.nvrtcGetCUBIN(prog, cubin.ptr));

        const cwd = std.Io.Dir.cwd();
        cwd.createDirPath(self.io, self.cache_dir) catch {};
        cwd.writeFile(self.io, .{ .sub_path = cache_path, .data = cubin }) catch |e| std.log.warn("kernel cache write failed: {t}", .{e});
        return cubin;
    }

    /// Verify that `source` compiles with NVRTC for a specific compute capability (e.g. sm_75 / T4).
    pub fn compileCheckArch(self: *Device, name: []const u8, source: []const u8, major: u32, minor: u32) !void {
        var arch_buf: [64]u8 = undefined;
        const arch = try std.fmt.bufPrintSentinel(&arch_buf, "--gpu-architecture=sm_{d}{d}", .{ major, minor }, 0);
        const inc = try std.fmt.allocPrintSentinel(self.gpa, "-I{s}{c}include", .{ self.cuda_path, std.fs.path.sep }, 0);
        defer self.gpa.free(inc);
        const opts = [_][*:0]const u8{ arch.ptr, "-std=c++17", "-default-device", inc.ptr };
        const src_z = try self.gpa.dupeSentinel(u8, source, 0);
        defer self.gpa.free(src_z);
        const name_z = try self.gpa.dupeSentinel(u8, name, 0);
        defer self.gpa.free(name_z);
        var prog: api.nvrtcProgram = null;
        try self.checkRtc(self.rtc.nvrtcCreateProgram(&prog, src_z.ptr, name_z.ptr, 0, null, null));
        defer _ = self.rtc.nvrtcDestroyProgram(&prog);
        const res = self.rtc.nvrtcCompileProgram(prog, @intCast(opts.len), &opts);
        if (res != 0) {
            var log_len: usize = 0;
            _ = self.rtc.nvrtcGetProgramLogSize(prog, &log_len);
            if (log_len > 1) {
                const log = try self.gpa.alloc(u8, log_len);
                defer self.gpa.free(log);
                _ = self.rtc.nvrtcGetProgramLog(prog, log.ptr);
                std.log.err("NVRTC sm_{d}{d} log for {s}:\n{s}", .{ major, minor, name, log });
            }
            return error.CompileFailed;
        }
    }

    /// Launch `k` with the given argument tuple (each argument passed by value, like a C call).
    pub fn launch(self: *Device, k: Kernel, grid: [3]u32, block: [3]u32, shared: u32, args: anytype) Error!void {
        const info = @typeInfo(@TypeOf(args)).@"struct";
        const fields = info.field_names;
        // Copy every argument into runtime storage (tuple fields may be comptime-known).
        var storage: [fields.len][16]u8 align(16) = undefined;
        var ptrs: [fields.len]?*anyopaque = undefined;
        inline for (fields, info.field_types, 0..) |f, FT, i| {
            comptime std.debug.assert(@sizeOf(FT) <= 16);
            const v: FT = @field(args, f);
            @memcpy(storage[i][0..@sizeOf(FT)], std.mem.asBytes(&v));
            ptrs[i] = @ptrCast(&storage[i]);
        }
        if (self.f32_to_f16_k == null or k.f != self.f32_to_f16_k.?.f) self.invalidateFp16Cache();
        const ev = try self.profBegin();
        const r = self.cu.cuLaunchKernel(k.f, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, null, if (fields.len > 0) &ptrs else null, null);
        if (r != 0) std.log.err("launch of {s} failed", .{k.name});
        try self.check(r);
        try self.profEnd(ev, k.name);
    }

    /// Allow more than 48 KiB of dynamic shared memory for `k`.
    pub fn setMaxDynamicShared(self: *Device, k: Kernel, bytes: u32) Error!void {
        try self.check(self.cu.cuFuncSetAttribute(k.f, api.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(bytes)));
    }

    // ---------------------------------------------------------------- timing

    pub const Timer = struct {
        start: api.CUevent,
        stop: api.CUevent,
    };

    pub fn timerStart(self: *Device) Error!Timer {
        var t: Timer = .{ .start = null, .stop = null };
        try self.check(self.cu.cuEventCreate(&t.start, 0));
        try self.check(self.cu.cuEventCreate(&t.stop, 0));
        try self.check(self.cu.cuEventRecord(t.start, null));
        return t;
    }

    /// Elapsed GPU time in milliseconds (synchronises on the stop event).
    pub fn timerStop(self: *Device, t: Timer) Error!f32 {
        defer _ = self.cu.cuEventDestroy_v2(t.start);
        defer _ = self.cu.cuEventDestroy_v2(t.stop);
        try self.check(self.cu.cuEventRecord(t.stop, null));
        try self.check(self.cu.cuEventSynchronize(t.stop));
        var ms: f32 = 0;
        try self.check(self.cu.cuEventElapsedTime(&ms, t.start, t.stop));
        return ms;
    }

    fn profBegin(self: *Device) Error!api.CUevent {
        if (self.prof == null) return null;
        var e: api.CUevent = null;
        try self.check(self.cu.cuEventCreate(&e, 0));
        try self.check(self.cu.cuEventRecord(e, null));
        return e;
    }

    fn profEnd(self: *Device, start: api.CUevent, name: []const u8) !void {
        const p = self.prof orelse return;
        var e: api.CUevent = null;
        try self.check(self.cu.cuEventCreate(&e, 0));
        try self.check(self.cu.cuEventRecord(e, null));
        try p.pending.append(p.gpa, .{ .name = name, .start = start, .stop = e });
    }

    // ---------------------------------------------------------------- GEMM (row-major)

    /// C[M,N] = alpha * op(A) * op(B) + beta * C with row-major storage.
    /// A is stored [M,K] (ta = false) or [K,M] (ta = true); B is [K,N] or [N,K].
    /// cuBLAS is column-major, so this computes C^T = op(B)^T op(A)^T.
    pub fn gemm(self: *Device, ta: bool, tb: bool, M: usize, N: usize, K: usize, alpha: f32, A: Buffer(f32), B: Buffer(f32), beta: f32, C: Buffer(f32)) Error!void {
        try self.gemmBatched(ta, tb, M, N, K, alpha, A, 0, B, 0, beta, C, 0, 1);
    }

    pub const f32_to_f16_src =
        \\__device__ __forceinline__ unsigned pack_f16x2_clamp(float a, float b) {
        \\    a = fminf(fmaxf(a, -65504.f), 65504.f);
        \\    b = fminf(fmaxf(b, -65504.f), 65504.f);
        \\    unsigned r;
        \\#if __CUDA_ARCH__ >= 800
        \\    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
        \\#else
        \\    unsigned short ha, hb;
        \\    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
        \\    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
        \\    r = (unsigned)ha | ((unsigned)hb << 16);
        \\#endif
        \\    return r;
        \\}
        \\extern "C" __global__ void f32_to_f16_scale(const float* src, unsigned short* dst, long long n, float scale) {
        \\    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        \\    long long n4 = n >> 2;
        \\    if (idx < n4) {
        \\        float4 v = reinterpret_cast<const float4*>(src)[idx];
        \\        uint2 out;
        \\        out.x = pack_f16x2_clamp(v.x * scale, v.y * scale);
        \\        out.y = pack_f16x2_clamp(v.z * scale, v.w * scale);
        \\        reinterpret_cast<uint2*>(dst)[idx] = out;
        \\        return;
        \\    }
        \\    long long tail = (n4 << 2) + (idx - n4);
        \\    if (tail < n) {
        \\        unsigned r = pack_f16x2_clamp(src[tail] * scale, 0.f);
        \\        dst[tail] = (unsigned short)(r & 0xffffu);
        \\    }
        \\}
    ;

    fn ensureFp16Cast(self: *Device) Error!Kernel {
        if (self.f32_to_f16_k) |k| return k;
        const m = self.compile("f32_to_f16", f32_to_f16_src) catch return error.CompileFailed;
        const k = try m.get(self, "f32_to_f16_scale");
        self.f32_to_f16_mod = m.m;
        self.f32_to_f16_k = k;
        return k;
    }

    /// Bind a persistent FP16 shadow buffer mirroring `params_f32` (updated in-place by adamw_fused
    /// and setParams) so `fp16_tc` GEMMs read weight matrices directly with zero cast overhead.
    pub fn bindParamsShadow(self: *Device, params_f32: Buffer(f32), params_f16: Buffer(u16)) void {
        if (params_f16.ptr == 0 or params_f32.ptr == 0) {
            self.shadow_f32_base = 0;
            self.shadow_f32_bytes = 0;
            self.shadow_f16_base = 0;
            return;
        }
        std.debug.assert(params_f16.len >= params_f32.len);
        self.shadow_f32_base = params_f32.ptr;
        self.shadow_f32_bytes = params_f32.bytes();
        self.shadow_f16_base = params_f16.ptr;
    }

    pub fn shadowPtr(self: *const Device, src: Buffer(f32), n: usize, scale: f32) ?api.CUdeviceptr {
        if (scale == 1.0 and self.shadow_f16_base != 0 and src.ptr >= self.shadow_f32_base) {
            const rel_bytes = src.ptr - self.shadow_f32_base;
            if (rel_bytes + n * @sizeOf(f32) <= self.shadow_f32_bytes) {
                return self.shadow_f16_base + (rel_bytes >> 1);
            }
        }
        return null;
    }

    fn tagMatches(tag: Fp16CacheTag, src: Buffer(f32), n: usize, scale: f32) bool {
        return tag.src != 0 and tag.src == src.ptr and tag.n == n and tag.scale == scale;
    }

    fn castToFp16Slot(self: *Device, dst_slot: *Buffer(u16), tag: *Fp16CacheTag, src: Buffer(f32), n: usize, scale: f32) Error!api.CUdeviceptr {
        if (dst_slot.len < n) {
            if (dst_slot.ptr != 0) _ = self.cu.cuMemFree_v2(dst_slot.ptr);
            dst_slot.* = try self.alloc(u16, n);
        }
        const k = try self.ensureFp16Cast();
        const threads = (n >> 2) + (n & 3);
        const grid: [3]u32 = .{ @intCast(@max(1, (threads + 255) / 256)), 1, 1 };
        // Launch without polluting GEMM profile table (cast time is rolled into GEMM event below).
        const saved_prof = self.prof;
        self.prof = null;
        defer self.prof = saved_prof;
        try self.launch(k, grid, .{ 256, 1, 1 }, 0, .{ src.ptr, dst_slot.ptr, @as(i64, @intCast(n)), scale });
        tag.* = .{ .src = src.ptr, .n = n, .scale = scale };
        return dst_slot.ptr;
    }

    fn resolveFp16Pair(self: *Device, A: Buffer(f32), na: usize, scale_a: f32, B: Buffer(f32), nb: usize, scale_b: f32) Error![2]api.CUdeviceptr {
        var pa: api.CUdeviceptr = 0;
        var pb: api.CUdeviceptr = 0;
        var pin_a = false;
        var pin_b = false;

        if (self.shadowPtr(A, na, scale_a)) |p| {
            pa = p;
        } else if (tagMatches(self.fp16_tag_a, A, na, scale_a)) {
            pa = self.fp16_a.ptr;
            pin_a = true;
        } else if (tagMatches(self.fp16_tag_b, A, na, scale_a)) {
            pa = self.fp16_b.ptr;
            pin_b = true;
        }

        if (self.shadowPtr(B, nb, scale_b)) |p| {
            pb = p;
        } else if (tagMatches(self.fp16_tag_a, B, nb, scale_b)) {
            pb = self.fp16_a.ptr;
            pin_a = true;
        } else if (tagMatches(self.fp16_tag_b, B, nb, scale_b)) {
            pb = self.fp16_b.ptr;
            pin_b = true;
        }

        if (pa == 0) {
            if (!pin_a) {
                pa = try self.castToFp16Slot(&self.fp16_a, &self.fp16_tag_a, A, na, scale_a);
                pin_a = true;
            } else {
                pa = try self.castToFp16Slot(&self.fp16_b, &self.fp16_tag_b, A, na, scale_a);
                pin_b = true;
            }
        }
        if (pb == 0) {
            if (tagMatches(self.fp16_tag_a, B, nb, scale_b)) {
                pb = self.fp16_a.ptr;
            } else if (tagMatches(self.fp16_tag_b, B, nb, scale_b)) {
                pb = self.fp16_b.ptr;
            } else if (!pin_b) {
                pb = try self.castToFp16Slot(&self.fp16_b, &self.fp16_tag_b, B, nb, scale_b);
            } else {
                pb = try self.castToFp16Slot(&self.fp16_a, &self.fp16_tag_a, B, nb, scale_b);
            }
        }
        return .{ pa, pb };
    }

    fn resolveOneFp16(self: *Device, src: Buffer(f32), n: usize, scale: f32) Error!api.CUdeviceptr {
        if (self.shadowPtr(src, n, scale)) |p| return p;
        if (tagMatches(self.fp16_tag_a, src, n, scale)) return self.fp16_a.ptr;
        if (tagMatches(self.fp16_tag_b, src, n, scale)) return self.fp16_b.ptr;
        return self.castToFp16Slot(&self.fp16_a, &self.fp16_tag_a, src, n, scale);
    }

    /// Row-major GEMM with FP16-input / FP32-accum tensor cores where A and/or B are already
    /// in FP16 (`Buffer(u16)`), avoiding `f32_to_f16` casts. Any `Buffer(f32)` input is resolved
    /// via `shadow_f16` or the 2-slot FP16 cast cache using `scale_a` / `scale_b`.
    pub fn gemmF16In(
        self: *Device,
        ta: bool,
        tb: bool,
        M: usize,
        N: usize,
        K: usize,
        alpha: f32,
        A: anytype,
        scale_a: f32,
        B: anytype,
        scale_b: f32,
        beta: f32,
        C: Buffer(f32),
    ) Error!void {
        const lda: c_int = @intCast(if (ta) M else K);
        const ldb: c_int = @intCast(if (tb) K else N);
        const op_a = if (ta) api.CUBLAS_OP_T else api.CUBLAS_OP_N;
        const op_b = if (tb) api.CUBLAS_OP_T else api.CUBLAS_OP_N;
        const ev = try self.profBegin();
        defer self.profEnd(ev, if (ta) "gemm_tn (weight grad)" else if (tb) "gemm_nt (input grad)" else "gemm_nn (forward)") catch {};
        const a_is_f16 = @TypeOf(A) == Buffer(u16);
        const b_is_f16 = @TypeOf(B) == Buffer(u16);
        var pa: api.CUdeviceptr = 0;
        var pb: api.CUdeviceptr = 0;
        if (a_is_f16 and b_is_f16) {
            pa = A.ptr;
            pb = B.ptr;
        } else if (a_is_f16) {
            pa = A.ptr;
            pb = try self.resolveOneFp16(B, K * N, scale_b);
        } else if (b_is_f16) {
            pa = try self.resolveOneFp16(A, M * K, scale_a);
            pb = B.ptr;
        } else {
            const pair = try self.resolveFp16Pair(A, M * K, scale_a, B, K * N, scale_b);
            pa = pair[0];
            pb = pair[1];
        }
        const alpha_eff: f32 = alpha / (scale_a * scale_b);
        invalidateRange(&self.fp16_tag_a, C.ptr, M * N * @sizeOf(f32));
        invalidateRange(&self.fp16_tag_b, C.ptr, M * N * @sizeOf(f32));
        try self.checkBlas(self.blas.cublasGemmStridedBatchedEx(
            self.blas_handle,
            op_b,
            op_a,
            @intCast(N),
            @intCast(M),
            @intCast(K),
            &alpha_eff,
            pb,
            api.CUDA_R_16F,
            ldb,
            0,
            pa,
            api.CUDA_R_16F,
            lda,
            0,
            &beta,
            C.ptr,
            api.CUDA_R_32F,
            @intCast(N),
            0,
            1,
            api.CUBLAS_COMPUTE_32F,
            api.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        ));
    }

    fn invalidateRange(tag: *Fp16CacheTag, ptr: api.CUdeviceptr, bytes: usize) void {
        if (tag.src == 0) return;
        const a0 = tag.src;
        const a1 = a0 + tag.n * @sizeOf(f32);
        const b0 = ptr;
        const b1 = b0 + bytes;
        if (a0 < b1 and b0 < a1) tag.src = 0;
    }

    /// Strided batched version of `gemm` (strides in elements).
    pub fn gemmBatched(
        self: *Device,
        ta: bool,
        tb: bool,
        M: usize,
        N: usize,
        K: usize,
        alpha: f32,
        A: Buffer(f32),
        stride_a: usize,
        B: Buffer(f32),
        stride_b: usize,
        beta: f32,
        C: Buffer(f32),
        stride_c: usize,
        batch: usize,
    ) Error!void {
        const lda: c_int = @intCast(if (ta) M else K);
        const ldb: c_int = @intCast(if (tb) K else N);
        const op_a = if (ta) api.CUBLAS_OP_T else api.CUBLAS_OP_N;
        const op_b = if (tb) api.CUBLAS_OP_T else api.CUBLAS_OP_N;
        const ev = try self.profBegin();
        defer self.profEnd(ev, if (ta) "gemm_tn (weight grad)" else if (tb) "gemm_nt (input grad)" else "gemm_nn (forward)") catch {};
        if (self.fp16_tc and M >= 16 and N >= 16 and K >= 16 and M * N * K >= (1 << 18)) {
            const na = if (batch > 1) stride_a * batch else M * K;
            const nb = if (batch > 1) stride_b * batch else K * N;
            // Scale upstream gradients (1/N ~ 6e-5) into FP16 normal range before casting, then
            // undo via alpha_eff in FP32 accumulation (prevents subnormal/underflow loss).
            const scale_a: f32 = if (tb and !ta) 512.0 else 1.0;
            const scale_b: f32 = if (ta and !tb) 512.0 else 1.0;
            const alpha_eff: f32 = alpha / (scale_a * scale_b);
            const pair = try self.resolveFp16Pair(A, na, scale_a, B, nb, scale_b);
            const pa = pair[0];
            const pb = pair[1];
            const nc = if (batch > 1) stride_c * batch else M * N;
            invalidateRange(&self.fp16_tag_a, C.ptr, nc * @sizeOf(f32));
            invalidateRange(&self.fp16_tag_b, C.ptr, nc * @sizeOf(f32));
            try self.checkBlas(self.blas.cublasGemmStridedBatchedEx(
                self.blas_handle,
                op_b,
                op_a,
                @intCast(N),
                @intCast(M),
                @intCast(K),
                &alpha_eff,
                pb,
                api.CUDA_R_16F,
                ldb,
                @intCast(stride_b),
                pa,
                api.CUDA_R_16F,
                lda,
                @intCast(stride_a),
                &beta,
                C.ptr,
                api.CUDA_R_32F,
                @intCast(N),
                @intCast(stride_c),
                @intCast(batch),
                api.CUBLAS_COMPUTE_32F,
                api.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            ));
            return;
        }
        const nc_f32 = if (batch > 1) stride_c * batch else M * N;
        invalidateRange(&self.fp16_tag_a, C.ptr, nc_f32 * @sizeOf(f32));
        invalidateRange(&self.fp16_tag_b, C.ptr, nc_f32 * @sizeOf(f32));
        try self.checkBlas(self.blas.cublasSgemmStridedBatched(
            self.blas_handle,
            op_b,
            op_a,
            @intCast(N),
            @intCast(M),
            @intCast(K),
            &alpha,
            B.ptr,
            ldb,
            @intCast(stride_b),
            A.ptr,
            lda,
            @intCast(stride_a),
            &beta,
            C.ptr,
            @intCast(N),
            @intCast(stride_c),
            @intCast(batch),
        ));
    }
};

/// Per-operation GPU time, measured with CUDA events around every launch and GEMM. Events do
/// not serialise the stream, so the measured times are the real kernel times (plus small
/// gaps). Enable by pointing `Device.prof` at an instance; call `collect` after a sync point.
pub const GpuProfiler = struct {
    gpa: std.mem.Allocator,
    pending: std.ArrayList(Pending) = .empty,
    names: std.ArrayList([]const u8) = .empty,
    total_ms: std.ArrayList(f64) = .empty,
    calls: std.ArrayList(u64) = .empty,

    const Pending = struct { name: []const u8, start: api.CUevent, stop: api.CUevent };

    pub fn deinit(self: *GpuProfiler) void {
        self.pending.deinit(self.gpa);
        self.names.deinit(self.gpa);
        self.total_ms.deinit(self.gpa);
        self.calls.deinit(self.gpa);
    }

    /// Resolve all recorded events (synchronises with the last one).
    pub fn collect(self: *GpuProfiler, dev: *Device) !void {
        for (self.pending.items) |p| {
            try dev.check(dev.cu.cuEventSynchronize(p.stop));
            var ms: f32 = 0;
            try dev.check(dev.cu.cuEventElapsedTime(&ms, p.start, p.stop));
            _ = dev.cu.cuEventDestroy_v2(p.start);
            _ = dev.cu.cuEventDestroy_v2(p.stop);
            const idx = for (self.names.items, 0..) |n, i| {
                if (std.mem.eql(u8, n, p.name)) break i;
            } else blk: {
                try self.names.append(self.gpa, p.name);
                try self.total_ms.append(self.gpa, 0);
                try self.calls.append(self.gpa, 0);
                break :blk self.names.items.len - 1;
            };
            self.total_ms.items[idx] += ms;
            self.calls.items[idx] += 1;
        }
        self.pending.clearRetainingCapacity();
    }

    pub fn report(self: *GpuProfiler, w: *std.Io.Writer, per: u64) !void {
        var total: f64 = 0;
        for (self.total_ms.items) |t| total += t;
        const order = try self.gpa.alloc(usize, self.names.items.len);
        defer self.gpa.free(order);
        for (order, 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order, self, struct {
            fn lt(s: *GpuProfiler, a: usize, b: usize) bool {
                return s.total_ms.items[a] > s.total_ms.items[b];
            }
        }.lt);
        try w.print("\n== GPU time per step ({d} steps) ==\n{s:<26} {s:>8} {s:>10} {s:>7}\n", .{ per, "operation", "calls", "ms/step", "share" });
        for (order) |i| {
            try w.print("{s:<26} {d:>8} {d:>10.3} {d:>6.1}%\n", .{
                self.names.items[i],
                self.calls.items[i] / @max(1, per),
                self.total_ms.items[i] / @as(f64, @floatFromInt(@max(1, per))),
                100 * self.total_ms.items[i] / total,
            });
        }
        try w.print("{s:<26} {s:>8} {d:>10.3}\n", .{ "total", "", total / @as(f64, @floatFromInt(@max(1, per))) });
    }
};

fn getEnv(gpa: std.mem.Allocator, name: []const u8) ![]u8 {
    if (is_windows) {
        const wname = try std.unicode.wtf8ToWtf16LeAllocZ(gpa, name);
        defer gpa.free(wname);
        var buf: [1024]u16 = undefined;
        const n = GetEnvironmentVariableW(wname.ptr, &buf, buf.len);
        if (n == 0 or n >= buf.len) return error.EnvironmentVariableNotFound;
        return std.unicode.wtf16LeToWtf8Alloc(gpa, buf[0..n]);
    } else {
        const z = try gpa.dupeSentinel(u8, name, 0);
        defer gpa.free(z);
        const v = std.c.getenv(z.ptr) orelse return error.EnvironmentVariableNotFound;
        return gpa.dupe(u8, std.mem.sliceTo(v, 0));
    }
}

/// Open the first library in `dir_path` whose name starts with `prefix` (Windows: and ends
/// with ".dll"). If there is none (or the directory is missing), Linux falls back to the
/// bare `sonames` through the dynamic loader's search path.
fn openCudaLib(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, prefix: []const u8, sonames: []const []const u8) !api.Library {
    if (findLib(gpa, io, dir_path, prefix)) |path| {
        defer gpa.free(path);
        if (api.Library.open(gpa, path)) |lib| return lib else |e| if (is_windows) return e;
    } else |e| if (is_windows) return e;
    for (sonames) |s| return api.Library.open(gpa, s) catch continue;
    std.log.err("no {s}* in {s} and none of the sonames found by the loader", .{ prefix, dir_path });
    return error.LibraryNotFound;
}

fn findLib(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, prefix: []const u8) ![]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (std.mem.startsWith(u8, e.name, prefix) and (!is_windows or std.mem.endsWith(u8, e.name, ".dll"))) {
            return std.fs.path.join(gpa, &.{ dir_path, e.name });
        }
    }
    if (is_windows) std.log.err("no {s}*.dll in {s}", .{ prefix, dir_path });
    return error.LibraryNotFound;
}

// ------------------------------------------------------------------------------------
// Tests (skipped without a CUDA device)
// ------------------------------------------------------------------------------------

const testing = std.testing;

pub fn testDevice() !Device {
    return Device.init(testing.allocator, testing.io) catch |e| switch (e) {
        error.NoDevice, error.LibraryNotFound, error.EnvironmentVariableNotFound => return error.SkipZigTest,
        else => return e,
    };
}

test "nvrtc kernel compile, cache and launch" {
    var dev = try testDevice();
    defer dev.deinit();
    const src =
        \\extern "C" __global__ void axpb(float* x, float a, float b, int n) {
        \\    int i = blockIdx.x * blockDim.x + threadIdx.x;
        \\    if (i < n) x[i] = a * x[i] + b;
        \\}
    ;
    const mod = try dev.compile("test_axpb", src);
    const k = try mod.get(&dev, "axpb");
    const n = 1000;
    var host: [n]f32 = undefined;
    for (&host, 0..) |*x, i| x.* = @floatFromInt(i);
    const buf = try dev.alloc(f32, n);
    defer dev.free(buf);
    try dev.upload(f32, buf, &host);
    try dev.launch(k, .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ buf.ptr, @as(f32, 2), @as(f32, 1), @as(c_int, n) });
    var out: [n]f32 = undefined;
    try dev.download(f32, &out, buf);
    for (out, 0..) |x, i| try testing.expectEqual(2 * @as(f32, @floatFromInt(i)) + 1, x);
}

test "row-major gemm with all transpose combinations matches CPU" {
    var dev = try testDevice();
    defer dev.deinit();
    const M = 37;
    const N = 23;
    const K = 51;
    var a: [M * K]f32 = undefined;
    var b: [K * N]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    for (&a) |*x| x.* = prng.random().float(f32) - 0.5;
    for (&b) |*x| x.* = prng.random().float(f32) - 0.5;
    const da = try dev.alloc(f32, M * K);
    defer dev.free(da);
    const db = try dev.alloc(f32, K * N);
    defer dev.free(db);
    const dc = try dev.alloc(f32, M * N);
    defer dev.free(dc);
    for ([_]bool{ false, true }) |ta| for ([_]bool{ false, true }) |tb| {
        // Store A as [M,K] or its transpose [K,M]; same for B.
        var as: [M * K]f32 = undefined;
        var bs: [K * N]f32 = undefined;
        for (0..M) |i| for (0..K) |k| {
            if (ta) as[k * M + i] = a[i * K + k] else as[i * K + k] = a[i * K + k];
        };
        for (0..K) |k| for (0..N) |j| {
            if (tb) bs[j * K + k] = b[k * N + j] else bs[k * N + j] = b[k * N + j];
        };
        try dev.upload(f32, da, &as);
        try dev.upload(f32, db, &bs);
        try dev.gemm(ta, tb, M, N, K, 1, da, db, 0, dc);
        var c: [M * N]f32 = undefined;
        try dev.download(f32, &c, dc);
        for (0..M) |i| for (0..N) |j| {
            var ref: f32 = 0;
            for (0..K) |k| ref += a[i * K + k] * b[k * N + j];
            try testing.expectApproxEqAbs(ref, c[i * N + j], 2e-2); // TF32 tensor cores
        };
    };
}
