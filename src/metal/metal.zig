const std = @import("std");
const device = hk.metal_device;

const Handle = device.Handle;

const hk_metal_open = device.hk_metal_open;

const hk_metal_pipeline = device.hk_metal_pipeline;

const hk_metal_buffer = device.hk_metal_buffer;

const hk_metal_contents = device.hk_metal_contents;

const hk_metal_release = device.hk_metal_release;

const hk_metal_dispatch = device.hk_metal_dispatch;

const Params = device.Params;

const contents = device.contents;

test "Metal f32 GEMV matches CPU reference" {
    const rows = 67;
    const cols = 129;

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const pipeline = hk_metal_pipeline(ctx, "gemv_f32") orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const w = hk_metal_buffer(ctx, rows * cols * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(w);

    const x = hk_metal_buffer(ctx, cols * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(x);

    const y = hk_metal_buffer(ctx, rows * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(y);

    const matrix = try contents(w, rows * cols);
    const input = try contents(x, cols);
    const output = try contents(y, rows);

    for (matrix, 0..) |*v, i| {
        v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    }

    for (input, 0..) |*v, i| {
        v.* = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
    }

    @memset(output, -9999);

    const params = Params{ .rows = rows, .cols = cols };
    const buffers = [_]Handle{ w, x, y };

    if (hk_metal_dispatch(
        ctx,
        pipeline,
        &buffers,
        buffers.len,
        &params,
        @sizeOf(Params),
        rows,
    ) != 0) {
        return error.DispatchFailed;
    }

    for (0..rows) |r| {
        var expected: f32 = 0;

        for (0..cols) |c| {
            expected += matrix[r * cols + c] * input[c];
        }

        if (output[r] != expected) {
            std.debug.print("Mismatch at row {d}\n", .{r});
            return error.IncorrectResult;
        }
    }
}

const hk = @import("hk");
const platform = hk.platform;

const getpagesize = device.getpagesize;

const hk_metal_wrap = device.hk_metal_wrap;

const validateMappedRange = device.validateMappedRange;

const wrapMapped = device.wrapMapped;

test "Metal rejects invalid mapped memory ranges" {
    const page = 16384;

    try validateMappedRange(page, page, page);

    try std.testing.expectError(
        error.EmptyMappedRange,
        validateMappedRange(page, 0, page),
    );

    try std.testing.expectError(
        error.UnalignedMappedAddress,
        validateMappedRange(page + 1, page, page),
    );

    try std.testing.expectError(
        error.UnalignedMappedLength,
        validateMappedRange(page, page - 4, page),
    );
}

test "Metal GEMV reads weights directly from mapped file" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const rows = 37;
    const cols = 97;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var weights: [4096]f32 = undefined;

    for (&weights, 0..) |*v, i| {
        v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    }

    {
        const file = try tmp.dir.createFile(io, "weights.bin", .{});
        defer file.close(io);

        try file.writePositionalAll(
            io,
            std.mem.asBytes(&weights),
            0,
        );
    }

    const path = try std.fmt.allocPrint(
        allocator,
        ".zig-cache/tmp/{s}/weights.bin",
        .{tmp.sub_path},
    );
    defer allocator.free(path);

    var region = try platform.mapOrReadFile(path, allocator);
    defer region.deinit(allocator);

    try std.testing.expect(region.is_mmap);

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const pipeline = hk_metal_pipeline(ctx, "gemv_f32") orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const w = try wrapMapped(ctx, region.bytes);
    defer hk_metal_release(w);

    const metal_ptr = hk_metal_contents(w) orelse
        return error.NoBufferContents;

    try std.testing.expectEqual(
        @intFromPtr(region.bytes.ptr),
        @intFromPtr(metal_ptr),
    );

    const x = hk_metal_buffer(ctx, cols * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(x);

    const y = hk_metal_buffer(ctx, rows * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(y);

    const input = try contents(x, cols);
    const output = try contents(y, rows);

    @memset(output, -9999);

    for (input, 0..) |*v, i| {
        v.* = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
    }

    const params = Params{ .rows = rows, .cols = cols };
    const buffers = [_]Handle{ w, x, y };

    if (hk_metal_dispatch(
        ctx,
        pipeline,
        &buffers,
        buffers.len,
        &params,
        @sizeOf(Params),
        rows,
    ) != 0) {
        return error.DispatchFailed;
    }

    const mapped_weights: [*]const f32 =
        @ptrCast(@alignCast(region.bytes.ptr));

    for (0..rows) |r| {
        var expected: f32 = 0;

        for (0..cols) |c| {
            expected += mapped_weights[r * cols + c] * input[c];
        }

        try std.testing.expectEqual(expected, output[r]);
    }
}

const DenseType = enum { f32, f16, bf16 };

const BatchParams = device.BatchParams;

fn weightValue(i: usize) f32 {
    return @as(f32, @floatFromInt(
        @as(i32, @intCast(i % 19)) - 9,
    )) / 16.0;
}

fn checkDense(kind: DenseType) !void {
    const rows = 37;
    const cols = 97;
    const tokens = 3;

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const name: [*:0]const u8 = switch (kind) {
        .f32 => "gemm_f32",
        .f16 => "gemm_f16",
        .bf16 => "gemm_bf16",
    };

    const pipeline = hk_metal_pipeline(ctx, name) orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const weight_bytes: usize =
        if (kind == .f32) 4 else 2;

    const w = hk_metal_buffer(ctx, rows * cols * weight_bytes) orelse
        return error.AllocationFailed;
    defer hk_metal_release(w);

    const x = hk_metal_buffer(ctx, tokens * cols * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(x);

    const y = hk_metal_buffer(ctx, tokens * rows * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(y);

    const raw = hk_metal_contents(w) orelse
        return error.NoBufferContents;

    for (0..rows * cols) |i| {
        const value = weightValue(i);

        switch (kind) {
            .f32 => {
                const dst: [*]f32 = @ptrCast(@alignCast(raw));
                dst[i] = value;
            },
            .f16 => {
                const dst: [*]u16 = @ptrCast(@alignCast(raw));
                const half: f16 = @floatCast(value);
                dst[i] = @bitCast(half);
            },
            .bf16 => {
                const dst: [*]u16 = @ptrCast(@alignCast(raw));
                const bits: u32 = @bitCast(value);
                dst[i] = @truncate(bits >> 16);
            },
        }
    }

    const input = try contents(x, tokens * cols);
    const output = try contents(y, tokens * rows);

    for (input, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(
            @as(i32, @intCast(i % 11)) - 5,
        )) / 8.0;
    }

    @memset(output, -9999);

    const params = BatchParams{
        .rows = rows,
        .cols = cols,
        .tokens = tokens,
    };

    const buffers = [_]Handle{ w, x, y };

    if (hk_metal_dispatch(
        ctx,
        pipeline,
        &buffers,
        buffers.len,
        &params,
        @sizeOf(BatchParams),
        rows * tokens,
    ) != 0) {
        return error.DispatchFailed;
    }

    for (0..tokens) |t| {
        for (0..rows) |r| {
            var expected: f32 = 0;

            for (0..cols) |c| {
                expected += weightValue(r * cols + c) * input[t * cols + c];
            }

            try std.testing.expectEqual(
                expected,
                output[t * rows + r],
            );
        }
    }
}

test "Metal batched f32 f16 and bf16 products match CPU reference" {
    try checkDense(.f32);
    try checkDense(.f16);
    try checkDense(.bf16);
}

const hk_metal_dispatch_offsets = device.hk_metal_dispatch_offsets;

const MappedSpan = device.MappedSpan;

const mappedSpan = device.mappedSpan;

test "Metal mapped span handles unaligned tensors" {
    const span = try mappedSpan(65536, 128, 40000, 16384);

    try std.testing.expectEqual(@as(usize, 0), span.start);
    try std.testing.expectEqual(@as(usize, 49152), span.end);
    try std.testing.expectEqual(@as(usize, 128), span.offset);

    try std.testing.expectError(
        error.TensorOutsideMapping,
        mappedSpan(16384, 16383, 2, 16384),
    );

    try std.testing.expectError(
        error.PartialFinalPage,
        mappedSpan(16512, 16384, 128, 16384),
    );
}

test "Metal BF16 projection matches real Qwen weights" {
    const path = @import("metal_options").model_path;

    if (path.len == 0) return error.SkipZigTest;

    const allocator = std.testing.allocator;

    var reader = try hk.HKReader.open(path, allocator);
    defer reader.deinit();

    try std.testing.expect(reader.mmap_region.is_mmap);

    const entry = reader.toc.find("blk.0.attn_q.weight") orelse
        return error.MissingTensor;

    const rows = 2048;
    const cols = 1024;
    const tokens = 2;

    try std.testing.expectEqual(hk.StorageType.bf16, entry.storage_type);
    try std.testing.expectEqual(@as(u8, 2), entry.ndim);
    try std.testing.expectEqual(@as(u64, rows), entry.shape[0]);
    try std.testing.expectEqual(@as(u64, cols), entry.shape[1]);
    try std.testing.expect(entry.tile_layout == .row_major);
    try std.testing.expect(entry.sparsity_type == .none);

    const data = try reader.getTensorData(entry);
    try std.testing.expectEqual(@as(usize, rows * cols * 2), data.len);

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const pipeline = hk_metal_pipeline(ctx, "gemm_bf16") orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const page: usize = @intCast(getpagesize());

    const span = try mappedSpan(
        reader.mmap_region.bytes.len,
        @intCast(entry.data_offset),
        data.len,
        page,
    );

    const w = try wrapMapped(
        ctx,
        reader.mmap_region.bytes[span.start..span.end],
    );
    defer hk_metal_release(w);

    const base = hk_metal_contents(w) orelse
        return error.NoBufferContents;

    try std.testing.expectEqual(
        @intFromPtr(data.ptr),
        @intFromPtr(base) + span.offset,
    );

    const x = hk_metal_buffer(ctx, tokens * cols * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(x);

    const y = hk_metal_buffer(ctx, tokens * rows * @sizeOf(f32)) orelse
        return error.AllocationFailed;
    defer hk_metal_release(y);

    const input = try contents(x, tokens * cols);
    const output = try contents(y, tokens * rows);

    for (input, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(
            @as(i32, @intCast(i % 17)) - 8,
        )) / 16.0;
    }

    @memset(output, -9999);

    const params = BatchParams{
        .rows = rows,
        .cols = cols,
        .tokens = tokens,
    };

    const buffers = [_]Handle{ w, x, y };
    const offsets = [_]usize{ span.offset, 0, 0 };

    if (hk_metal_dispatch_offsets(
        ctx,
        pipeline,
        &buffers,
        &offsets,
        buffers.len,
        &params,
        @sizeOf(BatchParams),
        rows * tokens,
    ) != 0) {
        return error.DispatchFailed;
    }

    var decoded: [cols]f32 = undefined;

    for (0..rows) |r| {
        try hk.quant.dequantizeRow(
            .bf16,
            data[r * cols * 2 ..][0 .. cols * 2],
            &decoded,
        );

        for (0..tokens) |t| {
            var expected: f32 = 0;

            for (0..cols) |c| {
                expected += decoded[c] * input[t * cols + c];
            }

            try std.testing.expectApproxEqAbs(
                expected,
                output[t * rows + r],
                1e-4,
            );
        }
    }
}

const floatBuffer = device.floatBuffer;

const runKernel = device.runKernel;

fn compareFloats(
    expected: []const f32,
    actual: []const f32,
    tolerance: f32,
) !void {
    try std.testing.expectEqual(expected.len, actual.len);

    for (expected, actual) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, tolerance);
    }
}

const NormParams = device.NormParams;

fn checkRmsNorm(comptime cols: usize, parallel: bool) !void {
    const rows = 3;
    const n = (rows + 1) * cols;

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const a = try floatBuffer(ctx, n);
    defer hk_metal_release(a);

    const w = try floatBuffer(ctx, cols);
    defer hk_metal_release(w);

    const y = try floatBuffer(ctx, n);
    defer hk_metal_release(y);

    const input = try contents(a, n);
    const weight = try contents(w, cols);
    const output = try contents(y, n);

    for (input, 0..) |*v, i| {
        v.* = weightValue(i);
    }

    for (weight, 0..) |*v, i| {
        v.* = 1.0 + weightValue(i);
    }

    @memset(output, -9999);

    const params = NormParams{
        .rows = rows,
        .cols = cols,
        .eps = 1e-6,
    };

    if (parallel) {
        const pipe = hk_metal_pipeline(ctx, "rms_norm_simd") orelse return error.PipelineFailed;
        defer hk_metal_release(pipe);
        const width = device.hk_metal_pipeline_width(pipe);
        try std.testing.expect(width > 0);
        const buffers = [_]Handle{ a, w, y };
        try std.testing.expectEqual(@as(c_int, 0), hk_metal_dispatch(
            ctx,
            pipe,
            &buffers,
            buffers.len,
            &params,
            @sizeOf(NormParams),
            (rows + 1) * width,
        ));
    } else {
        try runKernel(ctx, "rms_norm", &.{ a, w, y }, params, rows + 1);
    }

    var expected: [cols]f32 = undefined;

    for (0..rows) |r| {
        hk.engine.ops.rmsNorm(
            &expected,
            input[r * cols ..][0..cols],
            weight,
            params.eps,
        );

        try compareFloats(
            &expected,
            output[r * cols ..][0..cols],
            1e-4,
        );
    }

    for (output[rows * cols ..]) |v| {
        try std.testing.expectEqual(@as(f32, -9999), v);
    }
}

test "Metal RMSNorm matches HK CPU normalization" {
    try checkRmsNorm(97, false);
}

test "Metal SIMD RMSNorm matches CPU and preserves the extra row" {
    inline for (.{ 1, 31, 32, 33, 97, 128, 1024, 8192 }) |cols| {
        try checkRmsNorm(cols, true);
    }
}

test "Metal residual addition and SwiGLU match CPU" {
    const n = 137;

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const a = try floatBuffer(ctx, n + 1);
    defer hk_metal_release(a);

    const b = try floatBuffer(ctx, n + 1);
    defer hk_metal_release(b);

    const x = try contents(a, n + 1);
    const y = try contents(b, n + 1);

    for (x, y, 0..) |*u, *v, i| {
        u.* = weightValue(i) * 4;
        v.* = weightValue(i + 7);
    }

    var expected: [n + 1]f32 = undefined;
    @memcpy(&expected, x);

    hk.engine.ops.addInPlace(expected[0..n], y[0..n]);

    try runKernel(
        ctx,
        "residual_add",
        &.{ a, b },
        @as(u32, n),
        n + 1,
    );

    try compareFloats(&expected, x, 1e-6);

    hk.engine.ops.swiglu(expected[0..n], y[0..n]);

    try runKernel(
        ctx,
        "swiglu",
        &.{ a, b },
        @as(u32, n),
        n + 1,
    );

    try compareFloats(&expected, x, 1e-5);
}

const RopeParams = device.RopeParams;

test "Metal RoPE matches both HK rotary styles" {
    const tokens = 3;
    const heads = 3;
    const head_dim = 12;
    const pairs = 4;
    const n = tokens * heads * head_dim;

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const a = try floatBuffer(ctx, n);
    defer hk_metal_release(a);

    const cb = try floatBuffer(ctx, tokens * pairs);
    defer hk_metal_release(cb);

    const sb = try floatBuffer(ctx, tokens * pairs);
    defer hk_metal_release(sb);

    const x = try contents(a, n);
    const cos_values = try contents(cb, tokens * pairs);
    const sin_values = try contents(sb, tokens * pairs);

    const inv_freq = [_]f32{ 1.0, 0.1, 0.01, 0.001 };

    for (0..tokens) |t| {
        hk.engine.ops.ropeAngles(
            cos_values[t * pairs ..][0..pairs],
            sin_values[t * pairs ..][0..pairs],
            &inv_freq,
            t + 7,
            1.0,
        );
    }

    for ([_]bool{ false, true }) |neox| {
        for (x, 0..) |*v, i| {
            v.* = weightValue(i);
        }

        var expected: [n]f32 = undefined;
        @memcpy(&expected, x);

        for (0..tokens) |t| {
            hk.engine.ops.ropeApply(
                expected[t * heads * head_dim ..][0 .. heads * head_dim],
                head_dim,
                cos_values[t * pairs ..][0..pairs],
                sin_values[t * pairs ..][0..pairs],
                if (neox) .neox else .norm,
            );
        }

        const params = RopeParams{
            .tokens = tokens,
            .heads = heads,
            .head_dim = head_dim,
            .pairs = pairs,
            .neox = if (neox) 1 else 0,
        };

        try runKernel(
            ctx,
            "rope_apply",
            &.{ a, cb, sb },
            params,
            tokens * heads * pairs,
        );

        try compareFloats(&expected, x, 1e-5);
    }
}

const CacheItem = device.CacheItem;

const KvParams = device.KvParams;

const AttentionParams = device.AttentionParams;

const validateCacheItems = device.validateCacheItems;

test "Metal rejects invalid or duplicate cache positions" {
    try std.testing.expectError(
        error.InvalidCacheSlot,
        validateCacheItems(&.{.{ .slot = 2, .pos = 0 }}, 2, 8),
    );

    try std.testing.expectError(
        error.ContextFull,
        validateCacheItems(&.{.{ .slot = 0, .pos = 8 }}, 2, 8),
    );

    try std.testing.expectError(
        error.DuplicateCachePosition,
        validateCacheItems(&.{
            .{ .slot = 0, .pos = 1 },
            .{ .slot = 0, .pos = 1 },
        }, 2, 8),
    );
}

const typedBuffer = device.typedBuffer;

const typedContents = device.typedContents;

const att_heads = 6;
const att_kv_heads = 2;
const att_dim = 8;
const att_ctx = 8;
const att_slots = 2;
const att_width = att_kv_heads * att_dim;
const att_cache_len = att_slots * att_ctx * att_width;

fn checkAttentionBatch(
    use_simd: bool,
    ctx: Handle,
    ck: Handle,
    cv: Handle,
    ref_k: []f16,
    ref_v: []f16,
    items: []const CacheItem,
    seed: usize,
) !void {
    try validateCacheItems(items, att_slots, att_ctx);

    const tokens = items.len;
    const query_len = tokens * att_heads * att_dim;
    const kv_len = tokens * att_width;

    const kb = try floatBuffer(ctx, kv_len);
    defer hk_metal_release(kb);

    const vb = try floatBuffer(ctx, kv_len);
    defer hk_metal_release(vb);

    const qb = try floatBuffer(ctx, query_len);
    defer hk_metal_release(qb);

    const ob = try floatBuffer(ctx, query_len);
    defer hk_metal_release(ob);

    const ib = try typedBuffer(ctx, CacheItem, tokens);
    defer hk_metal_release(ib);

    const k = try contents(kb, kv_len);
    const v = try contents(vb, kv_len);
    const q = try contents(qb, query_len);
    const out = try contents(ob, query_len);

    @memcpy(try typedContents(CacheItem, ib, tokens), items);

    for (k, v, 0..) |*a, *b, i| {
        a.* = weightValue(i + seed) * 2.0;
        b.* = weightValue(i * 3 + seed + 11);
    }

    for (q, 0..) |*a, i| {
        a.* = weightValue(i * 5 + seed) * 6.0;
    }

    @memset(out, -9999);

    const kp = KvParams{
        .tokens = @intCast(tokens),
        .kv_heads = att_kv_heads,
        .head_dim = att_dim,
        .n_ctx = att_ctx,
        .slots = att_slots,
    };

    try runKernel(
        ctx,
        "kv_write",
        &.{ kb, vb, ck, cv, ib },
        kp,
        kv_len,
    );

    for (items, 0..) |item, t| {
        const base =
            (@as(usize, item.slot) * att_ctx + item.pos) * att_width;

        for (0..att_width) |d| {
            ref_k[base + d] = @floatCast(k[t * att_width + d]);
            ref_v[base + d] = @floatCast(v[t * att_width + d]);
        }
    }

    try std.testing.expectEqualSlices(
        f16,
        ref_k,
        try typedContents(f16, ck, att_cache_len),
    );

    try std.testing.expectEqualSlices(
        f16,
        ref_v,
        try typedContents(f16, cv, att_cache_len),
    );

    const ap = AttentionParams{
        .tokens = @intCast(tokens),
        .heads = att_heads,
        .kv_heads = att_kv_heads,
        .head_dim = att_dim,
        .n_ctx = att_ctx,
        .slots = att_slots,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(att_dim))),
    };

    if (use_simd) {
        const pipeline = hk_metal_pipeline(
            ctx,
            "causal_attention_simd",
        ) orelse return error.PipelineFailed;
        defer hk_metal_release(pipeline);

        const width = device.hk_metal_pipeline_width(pipeline);

        try std.testing.expect(width >= 32);

        const buffers = [_]Handle{ qb, ck, cv, ib, ob };

        try std.testing.expectEqual(
            @as(c_int, 0),
            hk_metal_dispatch(
                ctx,
                pipeline,
                &buffers,
                buffers.len,
                &ap,
                @sizeOf(AttentionParams),
                tokens * att_heads * width,
            ),
        );
    } else {
        try runKernel(
            ctx,
            "causal_attention",
            &.{ qb, ck, cv, ib, ob },
            ap,
            tokens * att_heads,
        );
    }

    for (items, 0..) |item, t| {
        const positions = @as(usize, item.pos) + 1;

        for (0..att_heads) |head| {
            const kv_head = head / (att_heads / att_kv_heads);
            const q_base = (t * att_heads + head) * att_dim;

            var scores: [att_ctx]f64 = undefined;
            var maximum: f64 = -std.math.inf(f64);

            for (0..positions) |pos| {
                const base =
                    (@as(usize, item.slot) * att_ctx + pos) * att_width + kv_head * att_dim;

                var score: f64 = 0;

                for (0..att_dim) |d| {
                    score += @as(f64, q[q_base + d]) * @as(f64, @floatCast(ref_k[base + d]));
                }

                scores[pos] = score * @as(f64, ap.scale);
                maximum = @max(maximum, scores[pos]);
            }

            var total: f64 = 0;

            for (0..positions) |pos| {
                scores[pos] = @exp(scores[pos] - maximum);
                total += scores[pos];
            }

            for (0..att_dim) |d| {
                var expected: f64 = 0;

                for (0..positions) |pos| {
                    const base =
                        (@as(usize, item.slot) * att_ctx + pos) * att_width + kv_head * att_dim;

                    expected += scores[pos] * @as(f64, @floatCast(ref_v[base + d]));
                }

                try std.testing.expectApproxEqAbs(
                    @as(f32, @floatCast(expected / total)),
                    out[q_base + d],
                    1e-4,
                );
            }
        }
    }
}

fn checkAttentionImplementation(use_simd: bool) !void {
    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    const ck = try typedBuffer(ctx, f16, att_cache_len);
    defer hk_metal_release(ck);

    const cv = try typedBuffer(ctx, f16, att_cache_len);
    defer hk_metal_release(cv);

    var ref_k: [att_cache_len]f16 = @splat(-99);
    var ref_v: [att_cache_len]f16 = @splat(-99);

    @memcpy(try typedContents(f16, ck, att_cache_len), &ref_k);
    @memcpy(try typedContents(f16, cv, att_cache_len), &ref_v);

    const prompt = [_]CacheItem{
        .{ .slot = 0, .pos = 0 },
        .{ .slot = 1, .pos = 0 },
        .{ .slot = 0, .pos = 1 },
        .{ .slot = 1, .pos = 1 },
        .{ .slot = 0, .pos = 2 },
    };

    try checkAttentionBatch(use_simd, ctx, ck, cv, &ref_k, &ref_v, &prompt, 0);

    const decode = [_]CacheItem{
        .{ .slot = 1, .pos = 2 },
        .{ .slot = 0, .pos = 3 },
    };

    try checkAttentionBatch(use_simd, ctx, ck, cv, &ref_k, &ref_v, &decode, 101);
}

test "Metal KV cache and grouped causal attention match CPU" {
    try checkAttentionImplementation(false);
}

test "Metal SIMD causal attention matches CPU reference" {
    try checkAttentionImplementation(true);
}

const mappedFileSpan = device.mappedFileSpan;

test "Metal safely wraps the final partial mmap page" {
    const span = try mappedFileSpan(
        4119,
        4104,
        15,
        4096,
        true,
    );

    try std.testing.expectEqual(
        @as(usize, 4096),
        span.start,
    );

    try std.testing.expectEqual(
        @as(usize, 8192),
        span.end,
    );

    try std.testing.expectEqual(
        @as(usize, 8),
        span.offset,
    );

    try std.testing.expectError(
        error.TensorOutsideFile,
        mappedFileSpan(4119, 4104, 16, 4096, true),
    );

    try std.testing.expectError(
        error.TensorOutsideFile,
        mappedFileSpan(4119, 4120, 1, 4096, true),
    );

    try std.testing.expectError(
        error.TensorOutsideFile,
        mappedFileSpan(4119, 4104, 0, 4096, true),
    );

    try std.testing.expectError(
        error.NotMapped,
        mappedFileSpan(4119, 4104, 15, 4096, false),
    );

    try std.testing.expectError(
        error.InvalidPageSize,
        mappedFileSpan(4119, 4104, 15, 0, true),
    );

    try std.testing.expectError(
        error.InvalidPageSize,
        mappedFileSpan(4119, 4104, 15, 3000, true),
    );

    try std.testing.expectError(
        error.MappedLengthOverflow,
        mappedFileSpan(
            std.math.maxInt(usize),
            0,
            1,
            4096,
            true,
        ),
    );
}

fn layerProjection(
    ctx: Handle,
    reader: *const hk.HKReader,
    name: []const u8,
    mat: hk.engine.weights.Mat,
    input: Handle,
    output: Handle,
    tokens: usize,
) !void {
    const entry = reader.toc.find(name) orelse
        return error.MissingTensor;

    if (entry.tile_layout != .row_major or
        entry.sparsity_type != .none)
        return error.UnsupportedLayout;

    const kernel: [:0]const u8 = switch (mat.t) {
        .f32 => "gemm_f32",
        .f16 => "gemm_f16",
        .bf16 => "gemm_bf16",
        else => return error.UnsupportedType,
    };

    const bytes = reader.mmap_region.bytes;
    const page: usize = @intCast(getpagesize());
    const absolute: usize = @intCast(entry.data_offset);

    const span = try mappedFileSpan(
        bytes.len,
        absolute,
        mat.data.len,
        page,
        reader.mmap_region.is_mmap,
    );

    const base: [*]const u8 = bytes.ptr;

    const weight = try wrapMapped(
        ctx,
        base[span.start..span.end],
    );
    defer hk_metal_release(weight);

    const pipeline = hk_metal_pipeline(ctx, kernel) orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const params = BatchParams{
        .rows = @intCast(mat.rows),
        .cols = @intCast(mat.cols),
        .tokens = @intCast(tokens),
    };

    const buffers = [_]Handle{ weight, input, output };
    const offsets = [_]usize{ span.offset, 0, 0 };

    if (hk_metal_dispatch_offsets(
        ctx,
        pipeline,
        &buffers,
        &offsets,
        buffers.len,
        &params,
        @sizeOf(BatchParams),
        tokens * mat.rows,
    ) != 0) return error.DispatchFailed;
}

fn layerNorm(
    ctx: Handle,
    input: Handle,
    output: Handle,
    weights: []const f32,
    rows: usize,
    eps: f32,
) !void {
    const w = try floatBuffer(ctx, weights.len);
    defer hk_metal_release(w);

    @memcpy(try contents(w, weights.len), weights);

    try runKernel(
        ctx,
        "rms_norm",
        &.{ input, w, output },
        NormParams{
            .rows = @intCast(rows),
            .cols = @intCast(weights.len),
            .eps = eps,
        },
        rows,
    );
}

const LayerProbeArena = struct {
    ctx: Handle,
    allocator: std.mem.Allocator,
    handles: std.ArrayList(Handle) = .empty,

    fn make(
        self: *LayerProbeArena,
        comptime T: type,
        n: usize,
    ) !Handle {
        const h = try typedBuffer(self.ctx, T, n);
        errdefer hk_metal_release(h);

        try self.handles.append(self.allocator, h);
        return h;
    }

    fn deinit(self: *LayerProbeArena) void {
        for (self.handles.items) |h|
            hk_metal_release(h);

        self.handles.deinit(self.allocator);
    }
};

fn bestToken(values: []const f32) usize {
    var best: usize = 0;
    for (values, 0..) |value, i| {
        if (value > values[best]) best = i;
    }
    return best;
}

fn checkQwenMetal(full: bool) !void {
    const path = @import("metal_options").model_path;
    if (path.len == 0) return error.SkipZigTest;

    const allocator = std.testing.allocator;

    var reader = try hk.HKReader.open(path, allocator);
    defer reader.deinit();

    try std.testing.expect(reader.mmap_region.is_mmap);

    var diag = hk.engine.Diag{};

    var model = try hk.engine.Model.init(
        allocator,
        &reader,
        .{
            .n_threads = 4,
            .n_ctx = 4,
            .n_batch = 2,
            .gpu = .off,
        },
        &diag,
    );
    defer model.deinit();

    const cfg = model.cfg;

    try std.testing.expect(cfg.arch == .qwen3);
    try std.testing.expect(cfg.qk_norm);
    try std.testing.expect(!cfg.qkv_bias);

    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.DeviceUnavailable;
    defer hk_metal_release(ctx);

    var a = LayerProbeArena{ .ctx = ctx, .allocator = allocator };
    defer a.deinit();

    const batch_capacity = 2;

    var first = model.weights;
    const layer_count = if (full) first.layers.len else 1;
    first.layers = first.layers[0..layer_count];
    const n_ctx = 4;
    const qd = cfg.qDim();
    const kd = cfg.kvDim();
    const half = cfg.rope_dim / 2;

    const x = try a.make(f32, batch_capacity * cfg.dim);
    const xb = try a.make(f32, batch_capacity * cfg.dim);
    const tmp = try a.make(f32, batch_capacity * cfg.dim);

    const q = try a.make(f32, batch_capacity * qd);
    const k = try a.make(f32, batch_capacity * kd);
    const v = try a.make(f32, batch_capacity * kd);

    const qn = try a.make(f32, batch_capacity * qd);
    const kn = try a.make(f32, batch_capacity * kd);
    const att = try a.make(f32, batch_capacity * qd);

    const gate = try a.make(f32, batch_capacity * cfg.ffn_dim);
    const up = try a.make(f32, batch_capacity * cfg.ffn_dim);

    const cos = try a.make(f32, batch_capacity * half);
    const sin = try a.make(f32, batch_capacity * half);

    const cache_keys = try allocator.alloc(Handle, layer_count);
    defer allocator.free(cache_keys);

    const cache_values = try allocator.alloc(Handle, layer_count);
    defer allocator.free(cache_values);

    for (cache_keys, cache_values) |*key, *value| {
        key.* = try a.make(f16, n_ctx * kd);
        value.* = try a.make(f16, n_ctx * kd);
    }

    const logits = if (full)
        try a.make(f32, batch_capacity * cfg.vocab)
    else
        null;
    const item_buffer = try a.make(CacheItem, batch_capacity);

    const tokens = [_]u32{ 100, 200, 300 };
    const passes: usize = if (full) 2 else 1;

    for (0..passes) |pass| {
        const pos: usize = if (pass == 0) 0 else 2;
        const n: usize = if (pass == 0) 2 else 1;

        var items: [batch_capacity]hk.engine.Item = undefined;

        for (items[0..n], 0..) |*item, t| {
            item.* = .{
                .kv = &model.kv,
                .token = tokens[pos + t],
                .pos = @intCast(pos + t),
            };
        }

        try model.cpu.embed(&model.weights, items[0..n]);

        @memcpy(
            try contents(x, n * cfg.dim),
            model.cpu.x[0 .. n * cfg.dim],
        );

        try model.cpu.forwardFrom(&first, items[0..n], 0);

        for (first.layers, 0..) |layer, li| {
            var name_buf: [96]u8 = undefined;
            const ck = cache_keys[li];
            const cv = cache_values[li];

            try layerNorm(
                ctx,
                x,
                xb,
                layer.attn_norm,
                n,
                cfg.rms_eps,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{li}),
                layer.wq,
                xb,
                q,
                n,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{li}),
                layer.wk,
                xb,
                k,
                n,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{li}),
                layer.wv,
                xb,
                v,
                n,
            );

            try layerNorm(
                ctx,
                q,
                qn,
                layer.q_norm.?,
                n * cfg.n_heads,
                cfg.rms_eps,
            );

            try layerNorm(
                ctx,
                k,
                kn,
                layer.k_norm.?,
                n * cfg.n_kv_heads,
                cfg.rms_eps,
            );

            const c = try contents(cos, n * half);
            const s = try contents(sin, n * half);

            for (0..n) |t| {
                hk.engine.ops.ropeAngles(
                    c[t * half ..][0..half],
                    s[t * half ..][0..half],
                    model.inv_freq,
                    pos + t,
                    model.rope_mscale,
                );
            }

            const qp = RopeParams{
                .tokens = @intCast(n),
                .heads = @intCast(cfg.n_heads),
                .head_dim = @intCast(cfg.head_dim),
                .pairs = @intCast(half),
                .neox = @intFromBool(cfg.rope_style == .neox),
            };

            var kp = qp;
            kp.heads = @intCast(cfg.n_kv_heads);

            try runKernel(
                ctx,
                "rope_apply",
                &.{ qn, cos, sin },
                qp,
                n * cfg.n_heads * half,
            );

            try runKernel(
                ctx,
                "rope_apply",
                &.{ kn, cos, sin },
                kp,
                n * cfg.n_kv_heads * half,
            );

            const cache_items = try typedContents(
                CacheItem,
                item_buffer,
                n,
            );

            for (cache_items, 0..) |*item, t| {
                item.* = .{
                    .slot = 0,
                    .pos = @intCast(pos + t),
                };
            }

            try validateCacheItems(cache_items, 1, n_ctx);

            try runKernel(
                ctx,
                "kv_write",
                &.{ kn, v, ck, cv, item_buffer },
                KvParams{
                    .tokens = @intCast(n),
                    .kv_heads = @intCast(cfg.n_kv_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .n_ctx = n_ctx,
                    .slots = 1,
                },
                n * kd,
            );

            try runKernel(
                ctx,
                "causal_attention",
                &.{ qn, ck, cv, item_buffer, att },
                AttentionParams{
                    .tokens = @intCast(n),
                    .heads = @intCast(cfg.n_heads),
                    .kv_heads = @intCast(cfg.n_kv_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .n_ctx = n_ctx,
                    .slots = 1,
                    .scale = 1.0 / @sqrt(
                        @as(f32, @floatFromInt(cfg.head_dim)),
                    ),
                },
                n * cfg.n_heads,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{li}),
                layer.wo,
                att,
                tmp,
                n,
            );

            const hidden_count: u32 = @intCast(n * cfg.dim);
            const ffn_count: u32 = @intCast(n * cfg.ffn_dim);

            try runKernel(
                ctx,
                "residual_add",
                &.{ x, tmp },
                hidden_count,
                hidden_count,
            );

            try layerNorm(
                ctx,
                x,
                xb,
                layer.ffn_norm,
                n,
                cfg.rms_eps,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{li}),
                layer.w_gate,
                xb,
                gate,
                n,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{li}),
                layer.w_up,
                xb,
                up,
                n,
            );

            try runKernel(
                ctx,
                "swiglu",
                &.{ gate, up },
                ffn_count,
                ffn_count,
            );

            try layerProjection(
                ctx,
                &reader,
                try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{li}),
                layer.w_down,
                gate,
                tmp,
                n,
            );

            try runKernel(
                ctx,
                "residual_add",
                &.{ x, tmp },
                hidden_count,
                hidden_count,
            );
        }

        const actual = try contents(x, n * cfg.dim);
        const expected = model.cpu.x[0 .. n * cfg.dim];

        var squared_error: f64 = 0;
        var squared_reference: f64 = 0;

        for (expected, actual) |want, got| {
            try std.testing.expect(std.math.isFinite(got));

            try std.testing.expectApproxEqAbs(
                want,
                got,
                if (full) 0.03 + 0.02 * @abs(want) else 0.002 + 0.01 * @abs(want),
            );

            const diff: f64 = @as(f64, got) - want;
            squared_error += diff * diff;
            squared_reference += @as(f64, want) * want;
        }

        try std.testing.expect(
            @sqrt(squared_error / squared_reference) < (if (full) @as(f64, 0.01) else 0.005),
        );

        if (logits) |output| {
            try layerNorm(
                ctx,
                x,
                xb,
                model.weights.out_norm,
                n,
                cfg.rms_eps,
            );

            try layerProjection(
                ctx,
                &reader,
                if (model.weights.tied_output)
                    "token_embd.weight"
                else
                    "output.weight",
                model.weights.output,
                xb,
                output,
                n,
            );

            const gpu_logits = try contents(
                output,
                n * cfg.vocab,
            );

            for (0..n) |t| {
                const reference = model.cpu.logitsFor(
                    &model.weights,
                    t,
                );

                const result =
                    gpu_logits[t * cfg.vocab ..][0..cfg.vocab];

                var err: f64 = 0;
                var baseline: f64 = 0;

                for (reference, result) |want, got| {
                    try std.testing.expect(
                        std.math.isFinite(got),
                    );

                    const diff: f64 = @as(f64, got) - want;
                    err += diff * diff;
                    baseline += @as(f64, want) * want;
                }

                try std.testing.expect(
                    @sqrt(err / baseline) < 0.01,
                );

                try std.testing.expectEqual(
                    bestToken(reference),
                    bestToken(result),
                );
            }
        }
    }
}

test "Metal complete Qwen3 first layer matches CPU" {
    try checkQwenMetal(false);
}

test "Metal full Qwen3 prompt and decode match CPU" {
    try checkQwenMetal(true);
}

test "Metal persistent runtime matches CPU predictions" {
    const path = @import("metal_options").model_path;
    if (path.len == 0) return error.SkipZigTest;

    const allocator = std.testing.allocator;

    var reader = try hk.HKReader.open(path, allocator);
    defer reader.deinit();

    var diag = hk.engine.Diag{};

    var model = try hk.engine.Model.init(
        allocator,
        &reader,
        .{
            .n_threads = 4,
            .n_ctx = 4,
            .n_batch = 2,
            .gpu = .off,
        },
        &diag,
    );
    defer model.deinit();

    var gpu = try hk.metal_engine.Engine.init(
        allocator,
        &reader,
        &model.weights,
        model.cfg,
        4,
        2,
        model.inv_freq,
        model.rope_mscale,
    );
    defer gpu.deinit();

    try std.testing.expectError(
        error.InvalidSequence,
        gpu.forward(&.{
            .{ .kv = &model.kv, .token = 100, .pos = 1 },
        }),
    );

    const tokens = [_]u32{ 100, 200, 300, 400, 500, 600, 700 };

    const cases = [_]struct {
        pos: usize,
        n: usize,
        token_start: usize,
    }{
        .{ .pos = 0, .n = 2, .token_start = 0 },
        .{ .pos = 2, .n = 1, .token_start = 2 },
        .{ .pos = 3, .n = 1, .token_start = 3 },
        .{ .pos = 1, .n = 1, .token_start = 4 },
        .{ .pos = 2, .n = 2, .token_start = 5 },
    };

    for (cases, 0..) |case, pass| {
        const pos = case.pos;
        const n = case.n;

        if (pass == 3) {
            try std.testing.expectError(
                error.InvalidSequence,
                gpu.forward(&.{
                    .{ .kv = &model.kv, .token = 100, .pos = 4 },
                }),
            );
        }

        if (pass == 4) {
            try std.testing.expectError(
                error.InvalidSequence,
                gpu.forward(&.{
                    .{ .kv = &model.kv, .token = 100, .pos = 3 },
                }),
            );
        }

        var items: [2]hk.engine.Item = undefined;

        for (items[0..n], 0..) |*item, t| {
            item.* = .{
                .kv = &model.kv,
                .token = tokens[case.token_start + t],
                .pos = @intCast(pos + t),
            };
        }

        try model.forwardItems(items[0..n]);
        try gpu.forward(items[0..n]);

        for (0..n) |t| {
            const expected = model.logitsFor(t);
            const actual = try gpu.logits(&.{t});

            var err: f64 = 0;
            var baseline: f64 = 0;

            for (expected, actual) |want, got| {
                try std.testing.expect(std.math.isFinite(got));

                const diff = @as(f64, got) - want;
                err += diff * diff;
                baseline += @as(f64, want) * want;
            }

            try std.testing.expect(
                @sqrt(err / baseline) < 0.01,
            );

            try std.testing.expectEqual(
                bestToken(expected),
                bestToken(actual),
            );
        }
    }

    gpu.release(&model.kv);

    try std.testing.expectError(
        error.InvalidBatch,
        gpu.logits(&.{0}),
    );
}

test "Metal batches dependent operations and cancels safely" {
    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.DeviceUnavailable;
    defer hk_metal_release(ctx);

    const x = try floatBuffer(ctx, 4);
    defer hk_metal_release(x);

    const y = try floatBuffer(ctx, 4);
    defer hk_metal_release(y);

    const values = try contents(x, 4);
    @memcpy(values, &[_]f32{ 1, 2, 3, 4 });

    @memcpy(
        try contents(y, 4),
        &[_]f32{ 10, 20, 30, 40 },
    );

    const pipeline = hk_metal_pipeline(ctx, "residual_add") orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const buffers = [_]Handle{ x, y };
    const n: u32 = 4;

    try std.testing.expect(device.hk_metal_finish(ctx) != 0);

    try std.testing.expectEqual(
        @as(c_int, 0),
        device.hk_metal_begin(ctx),
    );
    defer device.hk_metal_cancel(ctx);

    try std.testing.expect(device.hk_metal_begin(ctx) != 0);

    try std.testing.expectEqual(
        @as(c_int, 0),
        hk_metal_dispatch(
            ctx,
            pipeline,
            &buffers,
            buffers.len,
            &n,
            @sizeOf(u32),
            4,
        ),
    );

    device.hk_metal_cancel(ctx);

    try std.testing.expectEqualSlices(
        f32,
        &.{ 1, 2, 3, 4 },
        values,
    );

    try std.testing.expectEqual(
        @as(c_int, 0),
        device.hk_metal_begin(ctx),
    );

    for (0..2) |_| {
        try std.testing.expectEqual(
            @as(c_int, 0),
            hk_metal_dispatch(
                ctx,
                pipeline,
                &buffers,
                buffers.len,
                &n,
                @sizeOf(u32),
                4,
            ),
        );
    }

    try std.testing.expectEqual(
        @as(c_int, 0),
        device.hk_metal_finish(ctx),
    );

    try std.testing.expectEqualSlices(
        f32,
        &.{ 21, 42, 63, 84 },
        values,
    );
}

fn simdProbeWeight(i: usize) f32 {
    return @as(f32, @floatFromInt(
        @as(i32, @intCast(i % 7)) - 3,
    )) * 0.25;
}

fn checkSimdDense(comptime kind: DenseType, comptime cols: usize) !void {
    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.DeviceUnavailable;
    defer hk_metal_release(ctx);

    const rows = 67;
    const tokens = 3;

    const T = switch (kind) {
        .f32 => f32,
        .f16 => f16,
        .bf16 => u16,
    };

    const name: [:0]const u8 = switch (kind) {
        .f32 => "gemm_simd_f32",
        .f16 => "gemm_simd_f16",
        .bf16 => "gemm_simd_bf16",
    };

    const w = try typedBuffer(ctx, T, rows * cols);
    defer hk_metal_release(w);

    const x = try floatBuffer(ctx, (tokens + 1) * cols);
    defer hk_metal_release(x);

    const y = try floatBuffer(ctx, rows * tokens + 1);
    defer hk_metal_release(y);

    const data = try typedContents(T, w, rows * cols);

    for (data, 0..) |*value, i| {
        const f = simdProbeWeight(i);

        value.* = switch (kind) {
            .f32 => f,
            .f16 => @floatCast(f),
            .bf16 => @truncate(@as(u32, @bitCast(f)) >> 16),
        };
    }

    const input = try contents(x, (tokens + 1) * cols);

    for (input, 0..) |*value, i| {
        value.* = simdProbeWeight(i + 3);
    }

    const output = try contents(y, rows * tokens + 1);
    @memset(output, -999);

    const pipe = hk_metal_pipeline(ctx, name) orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipe);

    const width = device.hk_metal_pipeline_width(pipe);
    try std.testing.expect(width > 0);

    const params = BatchParams{
        .rows = rows,
        .cols = cols,
        .tokens = tokens,
    };

    const buffers = [_]Handle{ w, x, y };

    try std.testing.expectEqual(
        @as(c_int, 0),
        hk_metal_dispatch(
            ctx,
            pipe,
            &buffers,
            buffers.len,
            &params,
            @sizeOf(BatchParams),
            (rows * tokens + 1) * width,
        ),
    );

    for (0..tokens) |t| {
        for (0..rows) |r| {
            var expected: f32 = 0;

            for (0..cols) |c| {
                expected += simdProbeWeight(r * cols + c) *
                    input[t * cols + c];
            }

            try std.testing.expectEqual(
                expected,
                output[t * rows + r],
            );
        }
    }

    try std.testing.expectEqual(
        @as(f32, -999),
        output[rows * tokens],
    );
}

test "Metal SIMD matrix products match all dense CPU types" {
    try checkSimdDense(.f32, 129);
    try checkSimdDense(.f16, 129);
    try checkSimdDense(.bf16, 129);
}

test "Metal BF16 vector products cover short rows and all tail lengths" {
    inline for (.{ 1, 2, 3, 4, 127, 128, 130, 131, 1024 }) |cols| {
        try checkSimdDense(.bf16, cols);
    }
}

test "Metal is selected through the public model interface" {
    const path = @import("metal_options").model_path;
    if (path.len == 0) return error.SkipZigTest;

    const allocator = std.testing.allocator;

    var reader = try hk.HKReader.open(path, allocator);
    defer reader.deinit();

    var diag = hk.engine.Diag{};

    var model = try hk.engine.Model.init(
        allocator,
        &reader,
        .{
            .n_threads = 4,
            .n_ctx = 8,
            .n_batch = 4,
            .gpu = .on,
            .backend = .metal,
        },
        &diag,
    );
    defer model.deinit();

    const gpu = model.gpu orelse
        return error.MetalNotSelected;

    try std.testing.expect(gpu.kind() == .metal);

    try model.forward(&.{ 100, 200, 300 }, 0);

    const scores = try model.logitsMany(&.{2});

    try std.testing.expectEqual(
        model.cfg.vocab,
        scores.len,
    );

    for (scores) |score| {
        try std.testing.expect(std.math.isFinite(score));
    }

    try model.forward(&.{400}, 3);

    const next = try model.logitsMany(&.{0});

    try std.testing.expectEqual(
        model.cfg.vocab,
        next.len,
    );

    for (next) |score| {
        try std.testing.expect(std.math.isFinite(score));
    }
}

test "Metal rejects overflowing buffer sizes" {
    const maximum = ~@as(usize, 0);

    try std.testing.expectError(
        error.BufferSizeOverflow,
        device.checkedByteCount(f32, maximum),
    );

    try std.testing.expectEqual(
        @as(usize, 256),
        try device.checkedByteCount(f32, 64),
    );

    try std.testing.expectEqual(
        @as(usize, 0),
        try device.checkedByteCount(f32, 0),
    );
}

test "Metal rejects oversized buffer views and empty allocations" {
    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.MetalInitFailed;
    defer hk_metal_release(ctx);

    try std.testing.expectError(
        error.EmptyBuffer,
        device.typedBuffer(ctx, f32, 0),
    );

    const buffer = try device.typedBuffer(ctx, f32, 16);
    defer hk_metal_release(buffer);

    const capacity = device.hk_metal_buffer_length(buffer);

    try std.testing.expect(capacity >= 64);

    const valid = try device.typedContents(f32, buffer, 16);

    try std.testing.expectEqual(
        @as(usize, 16),
        valid.len,
    );

    try std.testing.expectError(
        error.BufferOutOfBounds,
        device.typedContents(f32, buffer, capacity / 4 + 1),
    );

    try std.testing.expectError(
        error.BufferOutOfBounds,
        device.typedContents(u8, buffer, capacity + 1),
    );

    try std.testing.expectError(
        error.BufferSizeOverflow,
        device.typedContents(f32, buffer, ~@as(usize, 0)),
    );
}

test "Metal validates GPU buffer offsets" {
    const valid = device.hk_metal_valid_offset;

    try std.testing.expect(valid(1024, 0) != 0);
    try std.testing.expect(valid(1024, 512) != 0);
    try std.testing.expect(valid(1024, 1023) != 0);

    try std.testing.expect(valid(1024, 1024) == 0);
    try std.testing.expect(valid(1024, 2048) == 0);
    try std.testing.expect(valid(0, 0) == 0);
    try std.testing.expect(valid(1, 0) != 0);
    try std.testing.expect(valid(1, 1) == 0);

    const maximum = ~@as(usize, 0);

    try std.testing.expect(valid(1024, maximum) == 0);
    try std.testing.expect(valid(maximum, maximum) == 0);
    try std.testing.expect(valid(maximum, maximum - 1) != 0);
}

test "Metal dispatch rejects out-of-bounds buffer offsets" {
    const ctx = hk_metal_open(@embedFile("gemv.metal")) orelse
        return error.DeviceUnavailable;
    defer hk_metal_release(ctx);

    const x = try device.floatBuffer(ctx, 4);
    defer hk_metal_release(x);

    const y = try device.floatBuffer(ctx, 4);
    defer hk_metal_release(y);

    const pipeline = hk_metal_pipeline(ctx, "residual_add") orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    const buffers = [_]Handle{ x, y };
    const n: u32 = 4;

    const values = try device.contents(x, 4);

    @memcpy(values, &[_]f32{ 1, 2, 3, 4 });

    @memcpy(
        try device.contents(y, 4),
        &[_]f32{ 10, 20, 30, 40 },
    );

    const invalid = [_]usize{
        0,
        device.hk_metal_buffer_length(y),
    };

    try std.testing.expectEqual(
        @as(c_int, 0),
        device.hk_metal_begin(ctx),
    );
    defer device.hk_metal_cancel(ctx);

    try std.testing.expect(
        device.hk_metal_dispatch_offsets(
            ctx,
            pipeline,
            &buffers,
            &invalid,
            buffers.len,
            &n,
            @sizeOf(u32),
            4,
        ) != 0,
    );

    device.hk_metal_cancel(ctx);

    try std.testing.expectEqualSlices(
        f32,
        &.{ 1, 2, 3, 4 },
        values,
    );

    const valid = [_]usize{ 0, 0 };

    try std.testing.expectEqual(
        @as(c_int, 0),
        device.hk_metal_dispatch_offsets(
            ctx,
            pipeline,
            &buffers,
            &valid,
            buffers.len,
            &n,
            @sizeOf(u32),
            4,
        ),
    );

    try std.testing.expectEqualSlices(
        f32,
        &.{ 11, 22, 33, 44 },
        values,
    );
}

fn checkRejectedTensorLayout(
    name: []const u8,
    layout: hk.TileLayout,
    sparsity: hk.SparsityType,
) !void {
    const path = @import("metal_options").model_path;
    if (path.len == 0) return error.SkipZigTest;

    const allocator = std.testing.allocator;

    var reader = try hk.HKReader.open(path, allocator);
    defer reader.deinit();

    var diag = hk.engine.Diag{};

    var model = try hk.engine.Model.init(
        allocator,
        &reader,
        .{
            .n_threads = 4,
            .n_ctx = 4,
            .n_batch = 2,
            .gpu = .off,
        },
        &diag,
    );
    defer model.deinit();

    var synthetic_freqs: [128]f32 = @splat(1.0);

    if (std.mem.eql(u8, name, "rope_freqs.weight") and
        reader.toc.find(name) == null)
    {
        const count = model.cfg.rope_dim / 2;

        if (count > synthetic_freqs.len)
            return error.UnsupportedTestShape;

        model.weights.rope_freqs = synthetic_freqs[0..count];

        var entry = reader.toc.find("output_norm.weight") orelse
            return error.TestTensorMissing;

        entry.name = name;
        entry.storage_type = .f32;
        entry.ndim = 1;
        entry.shape = @splat(0);
        entry.shape[0] = @intCast(count);
        entry.data_size = @intCast(count * @sizeOf(f32));
        entry.tile_layout = .row_major;
        entry.sparsity_type = .none;

        try reader.toc.add(entry);
    }

    for (reader.toc.entries.items) |*entry| {
        if (!std.mem.eql(u8, entry.name, name))
            continue;

        const original = entry.*;
        defer entry.* = original;

        entry.tile_layout = layout;
        entry.sparsity_type = sparsity;

        var gpu = hk.metal_engine.Engine.init(
            allocator,
            &reader,
            &model.weights,
            model.cfg,
            4,
            2,
            model.inv_freq,
            model.rope_mscale,
        ) catch |err| {
            if (err == error.UnsupportedLayout)
                return;
            return err;
        };

        defer gpu.deinit();
        return error.InvalidLayoutAccepted;
    }

    return error.TestTensorMissing;
}

test "Metal rejects column-major token embeddings" {
    try checkRejectedTensorLayout(
        "token_embd.weight",
        .col_major,
        .none,
    );
}

test "Metal rejects sparse normalization weights" {
    try checkRejectedTensorLayout(
        "output_norm.weight",
        .row_major,
        .bitmask,
    );
}

test "Metal rejects tiled attention normalization" {
    try checkRejectedTensorLayout(
        "blk.0.attn_norm.weight",
        .tile_16x16,
        .none,
    );
}

test "Metal rejects sparse feed-forward normalization" {
    try checkRejectedTensorLayout(
        "blk.0.ffn_norm.weight",
        .row_major,
        .structured_2_4,
    );
}

test "Metal rejects unsupported Q and K normalization layouts" {
    try checkRejectedTensorLayout(
        "blk.0.attn_q_norm.weight",
        .col_major,
        .none,
    );

    try checkRejectedTensorLayout(
        "blk.0.attn_k_norm.weight",
        .row_major,
        .csr,
    );
}

test "Metal rejects unsupported RoPE frequency layouts" {
    try checkRejectedTensorLayout(
        "rope_freqs.weight",
        .col_major,
        .none,
    );

    try checkRejectedTensorLayout(
        "rope_freqs.weight",
        .row_major,
        .bitmask,
    );
}

test "Metal validates complete buffer spans" {
    try device.validateBufferSpan(1024, 0, 1024);
    try device.validateBufferSpan(1024, 800, 200);
    try device.validateBufferSpan(1024, 1023, 1);

    try std.testing.expectError(
        error.BufferOutOfBounds,
        device.validateBufferSpan(1024, 800, 500),
    );

    try std.testing.expectError(
        error.BufferOutOfBounds,
        device.validateBufferSpan(1024, 1024, 1),
    );

    try std.testing.expectError(
        error.BufferOutOfBounds,
        device.validateBufferSpan(1024, 2048, 1),
    );

    try std.testing.expectError(
        error.EmptyBuffer,
        device.validateBufferSpan(1024, 0, 0),
    );

    const maximum = ~@as(usize, 0);

    try device.validateBufferSpan(maximum, maximum - 1, 1);

    try std.testing.expectError(
        error.BufferOutOfBounds,
        device.validateBufferSpan(maximum, maximum - 1, 2),
    );
}

test "Metal matrix sizes reject integer overflow" {
    const maximum = ~@as(usize, 0);

    try std.testing.expectEqual(
        @as(usize, 4194304),
        try device.matrixByteCount(2048, 1024, 2),
    );

    try std.testing.expectError(
        error.BufferSizeOverflow,
        device.matrixByteCount(maximum / 2 + 2, 2, 2),
    );

    try std.testing.expectError(
        error.BufferSizeOverflow,
        device.matrixByteCount(maximum, 1, 4),
    );
}

test "Metal split attention matches CPU across threshold and cache rewind" {
    const path = @import("metal_options").model_path;
    if (path.len == 0) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var reader = try hk.HKReader.open(path, allocator);
    defer reader.deinit();
    var diag = hk.engine.Diag{};
    var cpu = try hk.engine.Model.init(allocator, &reader, .{
        .n_threads = 4,
        .n_ctx = 257,
        .n_batch = 128,
        .gpu = .off,
    }, &diag);
    defer cpu.deinit();
    var metal = try hk.engine.Model.init(allocator, &reader, .{
        .n_threads = 4,
        .n_ctx = 257,
        .n_batch = 128,
        .gpu = .on,
        .backend = .metal,
    }, &diag);
    defer metal.deinit();
    try std.testing.expect(metal.gpu.?.kind() == .metal);

    var ids: [257]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % (cpu.cfg.vocab - 1));
    const steps = [_][2]usize{
        .{ 0, 126 },   .{ 126, 1 }, .{ 127, 1 }, .{ 128, 1 },
        .{ 129, 127 }, .{ 256, 1 }, .{ 126, 1 }, .{ 127, 1 },
    };
    for (steps, 0..) |step, pass| {
        const pos = step[0];
        const n = step[1];
        if (pass == 6) {
            ids[126] = 100;
            ids[127] = 200;
        }
        try cpu.forward(ids[pos..][0..n], pos);
        try metal.forward(ids[pos..][0..n], pos);
        const ref = try cpu.logitsMany(&.{n - 1});
        const got = try metal.logitsMany(&.{n - 1});
        var err: f64 = 0;
        var base: f64 = 0;
        for (ref, got) |a, b| {
            try std.testing.expect(std.math.isFinite(b));
            const diff = @as(f64, a) - b;
            err += diff * diff;
            base += @as(f64, a) * a;
        }
        try std.testing.expect(@sqrt(err / base) < 0.01);
        try std.testing.expectEqual(bestToken(ref), bestToken(got));
    }
}

test "Metal checks scalar alignment of mapped matrix weights" {
    const check = hk.metal_engine.validateWeightAlignment;
    try check(0, .f32);
    try check(4, .f32);
    try check(2, .f16);
    try check(2, .bf16);
    try std.testing.expectError(error.UnalignedTensor, check(2, .f32));
    try std.testing.expectError(error.UnalignedTensor, check(1, .f16));
    try std.testing.expectError(error.UnalignedTensor, check(3, .bf16));
    try std.testing.expectError(error.UnsupportedType, check(0, .int8));
}
