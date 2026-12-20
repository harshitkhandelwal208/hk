//! Experimental full-network Metal executor for dense Qwen3 models.

const std = @import("std");
const d = @import("device.zig");
const config = @import("../engine/config.zig");
const weights = @import("../engine/weights.zig");
const reader_mod = @import("../reader.zig");
const kv = @import("../engine/kv.zig");
const ops = @import("../engine/ops.zig");
const quant = @import("../quant.zig");

pub const Error = error{
    OutOfMemory,
    NoGpuSlot,
    InvalidBatch,
    InvalidSequence,
    UnsupportedShape,
    DispatchFailed,
};

// The two split kernels in gemv.metal use four partitions per head.
const split_parts = 4;
const split_min_tokens = 128;

const Kernel = enum {
    gemm_f32,
    gemm_f16,
    gemm_bf16,
    rms_norm,
    rope_apply,
    kv_write,
    causal_attention,
    residual_add,
    swiglu,
    attention_split,
    attention_merge,
};

const kernel_names = [_][:0]const u8{
    "gemm_simd_f32",         "gemm_simd_f16",   "gemm_simd_bf16",
    "rms_norm_simd",         "rope_apply",      "kv_write",
    "causal_attention_simd", "residual_add",    "swiglu",
    "attention_split",       "attention_merge",
};

const Matrix = struct {
    buffer: d.Handle,
    offset: usize,
    rows: usize,
    cols: usize,
    kernel: Kernel,
};

const Layer = struct {
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    attn_norm: d.Handle,
    ffn_norm: d.Handle,
    q_norm: d.Handle,
    k_norm: d.Handle,
    ck: d.Handle,
    cv: d.Handle,
};

fn validateDenseTensor(
    reader: *const reader_mod.HKReader,
    name: []const u8,
) !void {
    const entry = reader.toc.find(name) orelse {
        std.debug.print("Missing Metal tensor '{s}'\n", .{name});
        return error.MissingTensor;
    };

    if (entry.tile_layout != .row_major or
        entry.sparsity_type != .none)
    {
        std.debug.print(
            "Metal tensor '{s}' has unsupported layout {s}, sparsity {s}\n",
            .{
                name,
                @tagName(entry.tile_layout),
                @tagName(entry.sparsity_type),
            },
        );

        return error.UnsupportedLayout;
    }
}

/// Metal reads mapped weights through typed pointers inside page-aligned buffers.
pub fn validateWeightAlignment(offset: u64, storage: @import("../format.zig").StorageType) !void {
    const alignment: u64 = switch (storage) {
        .f32 => @alignOf(f32),
        .f16, .bf16 => @alignOf(u16),
        else => return error.UnsupportedType,
    };
    if (offset % alignment != 0) return error.UnalignedTensor;
}

const Resources = struct {
    allocator: std.mem.Allocator,
    ctx: d.Handle,
    handles: std.ArrayList(d.Handle) = .empty,

    fn keep(self: *Resources, h: d.Handle) !d.Handle {
        errdefer d.hk_metal_release(h);
        try self.handles.append(self.allocator, h);
        return h;
    }

    fn buffer(
        self: *Resources,
        comptime T: type,
        n: usize,
    ) !d.Handle {
        return self.keep(try d.typedBuffer(self.ctx, T, n));
    }

    fn vector(self: *Resources, values: []const f32) !d.Handle {
        const h = try self.buffer(f32, values.len);
        @memcpy(try d.contents(h, values.len), values);
        return h;
    }

    fn matrix(
        self: *Resources,
        reader: *const reader_mod.HKReader,
        name: []const u8,
        mat: weights.Mat,
    ) !Matrix {
        errdefer std.debug.print(
            "Metal tensor '{s}' failed\n",
            .{name},
        );

        const e = reader.toc.find(name) orelse
            return error.MissingTensor;

        if (e.tile_layout != .row_major or
            e.sparsity_type != .none)
            return error.UnsupportedLayout;

        const kernel: Kernel = switch (mat.t) {
            .f32 => .gemm_f32,
            .f16 => .gemm_f16,
            .bf16 => .gemm_bf16,
            else => return error.UnsupportedType,
        };

        try validateWeightAlignment(e.data_offset, mat.t);
        const data = try reader.getTensorData(e);

        if (data.ptr != mat.data.ptr or data.len != mat.data.len)
            return error.InvalidTensor;

        const bytes = reader.mmap_region.bytes;

        const span = try d.mappedFileSpan(
            bytes.len,
            @intCast(e.data_offset),
            data.len,
            @intCast(d.getpagesize()),
            reader.mmap_region.is_mmap,
        );

        const base: [*]const u8 = bytes.ptr;

        return .{
            .buffer = try self.keep(try d.wrapMapped(
                self.ctx,
                base[span.start..span.end],
            )),
            .offset = span.offset,
            .rows = mat.rows,
            .cols = mat.cols,
            .kernel = kernel,
        };
    }

    fn deinit(self: *Resources) void {
        for (self.handles.items) |h|
            d.hk_metal_release(h);

        self.handles.deinit(self.allocator);
        d.hk_metal_release(self.ctx);
    }
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    resources: Resources,
    pipelines: [kernel_names.len]d.Handle,
    norm_width: usize,
    attention_width: usize,
    split_width: usize,
    split_scratch: d.Handle,

    cfg: config.Config,
    n_ctx: usize,
    n_batch: usize,
    max_rows: usize = 1,
    partial: bool = false,

    layers: []Layer,
    embedding: weights.Mat,
    output: Matrix,
    out_norm: d.Handle,

    inv_freq: []const f32,
    rope_mscale: f32,

    x: d.Handle,
    xb: d.Handle,
    tmp: d.Handle,
    q: d.Handle,
    k: d.Handle,
    v: d.Handle,
    qn: d.Handle,
    kn: d.Handle,
    att: d.Handle,
    gate: d.Handle,
    up: d.Handle,
    cos: d.Handle,
    sin: d.Handle,
    items: d.Handle,
    scores: d.Handle,

    active: ?*const kv.KvCache = null,
    filled: usize = 0,
    last_n: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        reader: *const reader_mod.HKReader,
        w: *const weights.Weights,
        cfg: config.Config,
        n_ctx: usize,
        n_batch: usize,
        inv_freq: []const f32,
        rope_mscale: f32,
    ) !Engine {
        if (cfg.arch != .qwen3 or !cfg.qk_norm or
            cfg.qkv_bias or cfg.ffn_act != .silu)
            return error.UnsupportedArchitecture;

        if (!reader.mmap_region.is_mmap)
            return error.ModelNotMapped;

        // Initial experimental limits keep allocations bounded.
        if (n_ctx == 0 or n_ctx > 8192 or
            n_batch == 0 or n_batch > 256 or
            cfg.dim == 0 or cfg.dim > 8192 or
            cfg.ffn_dim == 0 or cfg.ffn_dim > 32768 or
            cfg.n_heads == 0 or cfg.n_heads > 64 or
            cfg.n_kv_heads == 0 or
            cfg.n_heads % cfg.n_kv_heads != 0 or
            cfg.head_dim == 0 or cfg.head_dim > 256 or
            cfg.rope_dim == 0 or
            cfg.rope_dim > cfg.head_dim or
            cfg.rope_dim % 2 != 0 or
            cfg.vocab == 0 or cfg.vocab > 262144 or
            cfg.n_layers == 0 or cfg.n_layers > 64 or
            inv_freq.len != cfg.rope_dim / 2)
            return error.UnsupportedShape;

        // Conservative limits for this first implementation.
        if (reader.mmap_region.bytes.len > 4 * 1024 * 1024 * 1024 or
            cfg.n_layers * n_ctx * cfg.kvDim() * 4 > 1024 * 1024 * 1024)
            return error.MemoryBudgetExceeded;

        try validateDenseTensor(reader, "token_embd.weight");
        try validateDenseTensor(reader, "output_norm.weight");

        if (w.rope_freqs != null)
            try validateDenseTensor(reader, "rope_freqs.weight");

        var validation_name: [96]u8 = undefined;

        for (0..cfg.n_layers) |i| {
            inline for (.{
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            }) |suffix| {
                const tensor_name = try std.fmt.bufPrint(
                    &validation_name,
                    "blk.{d}.{s}",
                    .{ i, suffix },
                );

                try validateDenseTensor(reader, tensor_name);
            }
        }

        const ctx = d.hk_metal_open(
            @embedFile("gemv.metal"),
        ) orelse return error.DeviceUnavailable;

        var r = Resources{
            .allocator = allocator,
            .ctx = ctx,
        };
        errdefer r.deinit();

        var pipelines: [kernel_names.len]d.Handle = undefined;

        for (kernel_names, 0..) |name, i| {
            pipelines[i] = try r.keep(
                d.hk_metal_pipeline(ctx, name) orelse
                    return error.PipelineFailed,
            );
        }

        const norm_width = d.hk_metal_pipeline_width(pipelines[@backingInt(Kernel.rms_norm)]);
        if (norm_width == 0) return error.UnsupportedShape;

        const attention_pipeline =
            pipelines[@backingInt(Kernel.causal_attention)];

        const attention_width =
            d.hk_metal_pipeline_width(attention_pipeline);

        const split_width = d.hk_metal_pipeline_width(pipelines[@backingInt(Kernel.attention_split)]);
        if (attention_width < 32 or split_width < 32)
            return error.UnsupportedShape;

        const layers = try allocator.alloc(Layer, w.layers.len);
        errdefer allocator.free(layers);

        const kd = cfg.kvDim();
        const qd = cfg.qDim();
        const half = cfg.rope_dim / 2;

        var name_buf: [96]u8 = undefined;

        for (w.layers, layers, 0..) |l, *out, i| {
            const name = struct {
                fn make(
                    buf: []u8,
                    li: usize,
                    suffix: []const u8,
                ) ![]const u8 {
                    return std.fmt.bufPrint(
                        buf,
                        "blk.{d}.{s}",
                        .{ li, suffix },
                    );
                }
            }.make;

            out.* = .{
                .wq = try r.matrix(reader, try name(&name_buf, i, "attn_q.weight"), l.wq),
                .wk = try r.matrix(reader, try name(&name_buf, i, "attn_k.weight"), l.wk),
                .wv = try r.matrix(reader, try name(&name_buf, i, "attn_v.weight"), l.wv),
                .wo = try r.matrix(reader, try name(&name_buf, i, "attn_output.weight"), l.wo),
                .gate = try r.matrix(reader, try name(&name_buf, i, "ffn_gate.weight"), l.w_gate),
                .up = try r.matrix(reader, try name(&name_buf, i, "ffn_up.weight"), l.w_up),
                .down = try r.matrix(reader, try name(&name_buf, i, "ffn_down.weight"), l.w_down),
                .attn_norm = try r.vector(l.attn_norm),
                .ffn_norm = try r.vector(l.ffn_norm),
                .q_norm = try r.vector(l.q_norm orelse return error.MissingTensor),
                .k_norm = try r.vector(l.k_norm orelse return error.MissingTensor),
                .ck = try r.buffer(f16, n_ctx * kd),
                .cv = try r.buffer(f16, n_ctx * kd),
            };
        }

        const output = try r.matrix(
            reader,
            if (w.tied_output) "token_embd.weight" else "output.weight",
            w.output,
        );

        return .{
            .allocator = allocator,
            .pipelines = pipelines,
            .norm_width = norm_width,
            .attention_width = attention_width,
            .split_width = split_width,
            // Reused across layers, at most 64 * 4 * 258 floats.
            .split_scratch = try r.buffer(f32, cfg.n_heads * split_parts * (cfg.head_dim + 2)),
            .cfg = cfg,
            .n_ctx = n_ctx,
            .n_batch = n_batch,
            .layers = layers,
            .embedding = w.tok_embd,
            .output = output,
            .out_norm = try r.vector(w.out_norm),
            .inv_freq = inv_freq,
            .rope_mscale = rope_mscale,
            .x = try r.buffer(f32, n_batch * cfg.dim),
            .xb = try r.buffer(f32, n_batch * cfg.dim),
            .tmp = try r.buffer(f32, n_batch * cfg.dim),
            .q = try r.buffer(f32, n_batch * qd),
            .k = try r.buffer(f32, n_batch * kd),
            .v = try r.buffer(f32, n_batch * kd),
            .qn = try r.buffer(f32, n_batch * qd),
            .kn = try r.buffer(f32, n_batch * kd),
            .att = try r.buffer(f32, n_batch * qd),
            .gate = try r.buffer(f32, n_batch * cfg.ffn_dim),
            .up = try r.buffer(f32, n_batch * cfg.ffn_dim),
            .cos = try r.buffer(f32, n_batch * half),
            .sin = try r.buffer(f32, n_batch * half),
            .items = try r.buffer(d.CacheItem, n_batch),
            .scores = try r.buffer(f32, cfg.vocab),
            .resources = r,
        };
    }

    pub fn deinit(self: *Engine) void {
        self.resources.deinit();
        self.allocator.free(self.layers);
    }

    pub fn deviceName(_: *const Engine) []const u8 {
        return "Apple GPU";
    }

    fn run(
        self: *Engine,
        kernel: Kernel,
        buffers: []const d.Handle,
        params: anytype,
        threads: usize,
    ) Error!void {
        if (d.hk_metal_dispatch(
            self.resources.ctx,
            self.pipelines[@backingInt(kernel)],
            buffers.ptr,
            buffers.len,
            &params,
            @sizeOf(@TypeOf(params)),
            threads,
        ) != 0) return error.DispatchFailed;
    }

    fn project(
        self: *Engine,
        m: Matrix,
        input: d.Handle,
        output: d.Handle,
        n: usize,
    ) Error!void {
        const pipeline = self.pipelines[@backingInt(m.kernel)];
        const width = d.hk_metal_pipeline_width(pipeline);

        if (width == 0) return error.DispatchFailed;

        const element_size: usize = switch (m.kernel) {
            .gemm_f32 => @sizeOf(f32),
            .gemm_f16, .gemm_bf16 => @sizeOf(u16),
            else => return error.UnsupportedShape,
        };

        const matrix_bytes = d.matrixByteCount(
            m.rows,
            m.cols,
            element_size,
        ) catch return error.UnsupportedShape;

        const input_bytes = d.matrixByteCount(
            n,
            m.cols,
            @sizeOf(f32),
        ) catch return error.UnsupportedShape;

        const output_bytes = d.matrixByteCount(
            n,
            m.rows,
            @sizeOf(f32),
        ) catch return error.UnsupportedShape;

        d.validateBufferSpan(
            d.hk_metal_buffer_length(m.buffer),
            m.offset,
            matrix_bytes,
        ) catch return error.DispatchFailed;

        d.validateBufferSpan(
            d.hk_metal_buffer_length(input),
            0,
            input_bytes,
        ) catch return error.DispatchFailed;

        d.validateBufferSpan(
            d.hk_metal_buffer_length(output),
            0,
            output_bytes,
        ) catch return error.DispatchFailed;

        const buffers = [_]d.Handle{ m.buffer, input, output };
        const offsets = [_]usize{ m.offset, 0, 0 };

        const params = d.BatchParams{
            .rows = @intCast(m.rows),
            .cols = @intCast(m.cols),
            .tokens = @intCast(n),
        };

        if (d.hk_metal_dispatch_offsets(
            self.resources.ctx,
            self.pipelines[@backingInt(m.kernel)],
            &buffers,
            &offsets,
            buffers.len,
            &params,
            @sizeOf(d.BatchParams),
            n * m.rows * width,
        ) != 0) return error.DispatchFailed;
    }

    fn norm(
        self: *Engine,
        input: d.Handle,
        weight: d.Handle,
        output: d.Handle,
        rows: usize,
        cols: usize,
    ) Error!void {
        try self.run(
            .rms_norm,
            &.{ input, weight, output },
            d.NormParams{
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .eps = self.cfg.rms_eps,
            },
            rows * self.norm_width,
        );
    }

    pub fn forward(
        self: *Engine,
        items: []const kv.Item,
    ) Error!void {
        const n = items.len;
        if (n == 0) return;
        if (n > self.n_batch) return error.InvalidBatch;

        const slot = items[0].kv;
        const pos: usize = items[0].pos;

        if (self.active) |current| {
            if (current != slot) return error.NoGpuSlot;
        }

        if (pos > self.filled or pos > self.n_ctx or
            n > self.n_ctx - pos)
            return error.InvalidSequence;

        for (items, 0..) |item, i| {
            if (item.kv != slot or item.pos != pos + i or
                item.token >= self.cfg.vocab or
                item.pos >= item.kv.n_ctx)
                return error.InvalidSequence;
        }

        self.active = slot;
        self.last_n = 0;
        self.filled = @min(self.filled, pos);

        const cfg = self.cfg;
        const kd = cfg.kvDim();
        const half = cfg.rope_dim / 2;

        const hidden = d.contents(self.x, n * cfg.dim) catch return error.DispatchFailed;

        const c = d.contents(self.cos, n * half) catch return error.DispatchFailed;

        const s = d.contents(self.sin, n * half) catch return error.DispatchFailed;

        const ci = d.typedContents(d.CacheItem, self.items, n) catch return error.DispatchFailed;

        const row_bytes = self.embedding.rowBytes();

        for (items, 0..) |item, t| {
            const offset = @as(usize, item.token) * row_bytes;

            quant.dequantizeRow(
                self.embedding.t,
                self.embedding.data[offset..][0..row_bytes],
                hidden[t * cfg.dim ..][0..cfg.dim],
            ) catch return error.DispatchFailed;

            ops.ropeAngles(
                c[t * half ..][0..half],
                s[t * half ..][0..half],
                self.inv_freq,
                item.pos,
                self.rope_mscale,
            );

            ci[t] = .{ .slot = 0, .pos = item.pos };
        }

        const qp = d.RopeParams{
            .tokens = @intCast(n),
            .heads = @intCast(cfg.n_heads),
            .head_dim = @intCast(cfg.head_dim),
            .pairs = @intCast(half),
            .neox = @intFromBool(cfg.rope_style == .neox),
        };

        var kp = qp;
        kp.heads = @intCast(cfg.n_kv_heads);

        const hn: u32 = @intCast(n * cfg.dim);
        const fnn: u32 = @intCast(n * cfg.ffn_dim);

        if (d.hk_metal_begin(self.resources.ctx) != 0)
            return error.DispatchFailed;

        defer d.hk_metal_cancel(self.resources.ctx);

        for (self.layers) |l| {
            try self.norm(self.x, l.attn_norm, self.xb, n, cfg.dim);

            try self.project(l.wq, self.xb, self.q, n);
            try self.project(l.wk, self.xb, self.k, n);
            try self.project(l.wv, self.xb, self.v, n);

            try self.norm(self.q, l.q_norm, self.qn, n * cfg.n_heads, cfg.head_dim);
            try self.norm(self.k, l.k_norm, self.kn, n * cfg.n_kv_heads, cfg.head_dim);

            try self.run(.rope_apply, &.{ self.qn, self.cos, self.sin }, qp, n * cfg.n_heads * half);
            try self.run(.rope_apply, &.{ self.kn, self.cos, self.sin }, kp, n * cfg.n_kv_heads * half);

            try self.run(
                .kv_write,
                &.{ self.kn, self.v, l.ck, l.cv, self.items },
                d.KvParams{
                    .tokens = @intCast(n),
                    .kv_heads = @intCast(cfg.n_kv_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .n_ctx = @intCast(self.n_ctx),
                    .slots = 1,
                },
                n * kd,
            );

            const ap = d.AttentionParams{
                .tokens = @intCast(n),
                .heads = @intCast(cfg.n_heads),
                .kv_heads = @intCast(cfg.n_kv_heads),
                .head_dim = @intCast(cfg.head_dim),
                .n_ctx = @intCast(self.n_ctx),
                .slots = 1,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
            };
            if (n == 1 and pos + 1 >= split_min_tokens) {
                try self.run(
                    .attention_split,
                    &.{ self.qn, l.ck, l.cv, self.items, self.split_scratch },
                    ap,
                    cfg.n_heads * split_parts * self.split_width,
                );
                try self.run(.attention_merge, &.{ self.split_scratch, self.att }, ap, cfg.qDim());
            } else {
                try self.run(
                    .causal_attention,
                    &.{ self.qn, l.ck, l.cv, self.items, self.att },
                    ap,
                    n * cfg.n_heads * self.attention_width,
                );
            }

            try self.project(l.wo, self.att, self.tmp, n);
            try self.run(.residual_add, &.{ self.x, self.tmp }, hn, hn);

            try self.norm(self.x, l.ffn_norm, self.xb, n, cfg.dim);

            try self.project(l.gate, self.xb, self.gate, n);
            try self.project(l.up, self.xb, self.up, n);
            try self.run(.swiglu, &.{ self.gate, self.up }, fnn, fnn);
            try self.project(l.down, self.gate, self.tmp, n);
            try self.run(.residual_add, &.{ self.x, self.tmp }, hn, hn);
        }

        if (d.hk_metal_finish(self.resources.ctx) != 0)
            return error.DispatchFailed;

        self.filled = pos + n;
        self.last_n = n;
    }

    pub fn logits(
        self: *Engine,
        indices: []const usize,
    ) Error![]const f32 {
        if (indices.len == 0) return &.{};

        if (indices.len != 1 or indices[0] >= self.last_n)
            return error.InvalidBatch;

        if (d.hk_metal_begin(self.resources.ctx) != 0)
            return error.DispatchFailed;

        defer d.hk_metal_cancel(self.resources.ctx);

        const buffers = [_]d.Handle{
            self.x, self.out_norm, self.xb,
        };

        const offsets = [_]usize{
            indices[0] * self.cfg.dim * @sizeOf(f32),
            0,
            0,
        };

        const params = d.NormParams{
            .rows = 1,
            .cols = @intCast(self.cfg.dim),
            .eps = self.cfg.rms_eps,
        };

        if (d.hk_metal_dispatch_offsets(
            self.resources.ctx,
            self.pipelines[@backingInt(Kernel.rms_norm)],
            &buffers,
            &offsets,
            buffers.len,
            &params,
            @sizeOf(d.NormParams),
            self.norm_width,
        ) != 0) return error.DispatchFailed;

        try self.project(self.output, self.xb, self.scores, 1);

        if (d.hk_metal_finish(self.resources.ctx) != 0)
            return error.DispatchFailed;

        return d.contents(self.scores, self.cfg.vocab) catch error.DispatchFailed;
    }

    pub fn release(self: *Engine, cache: *const kv.KvCache) void {
        if (self.active == cache) {
            self.active = null;
            self.filled = 0;
            self.last_n = 0;
        }
    }

    pub fn forwardPartial(
        _: *Engine,
        _: []const kv.Item,
        _: []f32,
    ) Error!void {
        return error.UnsupportedShape;
    }
};
