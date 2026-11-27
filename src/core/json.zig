//! Minimal streaming JSON writer with indentation (enough for metadata/summary files).

const std = @import("std");

pub const Writer = struct {
    w: *std.Io.Writer,
    depth: usize = 0,
    /// Whether the current container already has an element (comma needed).
    has_elem: [64]bool = @splat(false),
    after_key: bool = false,

    fn sep(self: *Writer) !void {
        if (self.after_key) {
            self.after_key = false;
            return;
        }
        if (self.depth > 0) {
            if (self.has_elem[self.depth]) try self.w.writeAll(",");
            self.has_elem[self.depth] = true;
            try self.w.writeAll("\n");
            for (0..self.depth) |_| try self.w.writeAll("  ");
        }
    }

    pub fn beginObject(self: *Writer) !void {
        try self.sep();
        try self.w.writeAll("{");
        self.depth += 1;
        self.has_elem[self.depth] = false;
    }

    pub fn endObject(self: *Writer) !void {
        try self.close("}");
    }

    pub fn beginArray(self: *Writer) !void {
        try self.sep();
        try self.w.writeAll("[");
        self.depth += 1;
        self.has_elem[self.depth] = false;
    }

    pub fn endArray(self: *Writer) !void {
        try self.close("]");
    }

    fn close(self: *Writer, ch: []const u8) !void {
        const had = self.has_elem[self.depth];
        self.depth -= 1;
        if (had) {
            try self.w.writeAll("\n");
            for (0..self.depth) |_| try self.w.writeAll("  ");
        }
        try self.w.writeAll(ch);
        if (self.depth == 0) try self.w.writeAll("\n");
    }

    pub fn key(self: *Writer, k: []const u8) !void {
        try self.sep();
        try self.string(k);
        try self.w.writeAll(": ");
        self.after_key = true;
    }

    fn string(self: *Writer, s: []const u8) !void {
        try self.w.writeAll("\"");
        for (s) |c| switch (c) {
            '"' => try self.w.writeAll("\\\""),
            '\\' => try self.w.writeAll("\\\\"),
            '\n' => try self.w.writeAll("\\n"),
            '\r' => try self.w.writeAll("\\r"),
            '\t' => try self.w.writeAll("\\t"),
            0...8, 11, 12, 14...0x1F => try self.w.print("\\u{x:0>4}", .{c}),
            else => try self.w.writeByte(c),
        };
        try self.w.writeAll("\"");
    }

    pub fn str(self: *Writer, s: []const u8) !void {
        try self.sep();
        try self.string(s);
    }

    pub fn int(self: *Writer, v: anytype) !void {
        try self.sep();
        try self.w.print("{d}", .{v});
    }

    pub fn float(self: *Writer, v: f64) !void {
        try self.sep();
        if (std.math.isFinite(v)) try self.w.print("{d}", .{v}) else try self.w.writeAll("null");
    }

    pub fn boolean(self: *Writer, v: bool) !void {
        try self.sep();
        try self.w.writeAll(if (v) "true" else "false");
    }

    pub fn fieldStr(self: *Writer, k: []const u8, v: []const u8) !void {
        try self.key(k);
        try self.str(v);
    }

    pub fn fieldInt(self: *Writer, k: []const u8, v: anytype) !void {
        try self.key(k);
        try self.int(v);
    }

    pub fn fieldFloat(self: *Writer, k: []const u8, v: f64) !void {
        try self.key(k);
        try self.float(v);
    }

    pub fn fieldBool(self: *Writer, k: []const u8, v: bool) !void {
        try self.key(k);
        try self.boolean(v);
    }

    pub fn intArray(self: *Writer, values: anytype) !void {
        try self.beginArray();
        for (values) |v| try self.int(v);
        try self.endArray();
    }

    pub fn floatArray(self: *Writer, values: []const f64) !void {
        try self.beginArray();
        for (values) |v| try self.float(v);
        try self.endArray();
    }
};

test "json writer produces valid nesting" {
    var buf: [512]u8 = undefined;
    var fw = std.Io.Writer.fixed(&buf);
    var j: Writer = .{ .w = &fw };
    try j.beginObject();
    try j.fieldStr("a", "x\"y");
    try j.key("b");
    try j.intArray(&[_]u32{ 1, 2 });
    try j.fieldFloat("c", std.math.nan(f64));
    try j.endObject();
    try std.testing.expectEqualStrings("{\n  \"a\": \"x\\\"y\",\n  \"b\": [\n    1,\n    2\n  ],\n  \"c\": null\n}\n", fw.buffered());
}
