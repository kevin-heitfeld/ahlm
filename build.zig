const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Compile-time switch for the lightweight instrumentation in src/core/perf.zig.
    // Zones are coarse-grained (per document / per phase), so the default is on.
    const perf = b.option(bool, "perf", "Enable performance instrumentation zones (default: true)") orelse true;

    const options = b.addOptions();
    options.addOption(bool, "perf", perf);

    const mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        // Linux loads the CUDA libraries with dlopen (src/gpu/api.zig), which needs libc.
        .link_libc = target.result.os.tag == .linux,
    });
    mod.addOptions("build_options", options);

    const exe = b.addExecutable(.{
        .name = "ahlm-bench",
        .root_module = mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run ahlm-bench (pass arguments after --)");
    run_step.dependOn(&run_cmd.step);

    const filters: []const []const u8 = if (b.option([]const u8, "test-filter", "Only run tests whose name contains this text")) |f| b.dupeStrings(&.{f}) else &.{};
    const tests = b.addTest(.{ .root_module = mod, .filters = filters });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
