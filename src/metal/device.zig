//! Shared Metal device operations and memory mapping.
const std = @import("std");

pub const Handle = *anyopaque;

pub extern fn hk_metal_open([*:0]const u8) ?Handle;
pub extern fn hk_metal_pipeline(Handle, [*:0]const u8) ?Handle;
pub extern fn hk_metal_buffer(Handle, usize) ?Handle;
pub extern fn hk_metal_contents(Handle) ?Handle;
pub extern fn hk_metal_buffer_length(Handle) usize;
pub extern fn hk_metal_release(Handle) void;

pub extern fn hk_metal_dispatch(
    Handle,
    Handle,
    [*]const Handle,
    usize,
    *const anyopaque,
    usize,
    usize,
) c_int;

pub const Params = extern struct {
    rows: u32,
    cols: u32,
};

pub fn contents(buffer: Handle, n: usize) ![]f32 {
    return typedContents(f32, buffer, n);
}

pub extern "c" fn getpagesize() c_int;
pub extern fn hk_metal_wrap(Handle, [*]const u8, usize) ?Handle;

pub fn validateMappedRange(address: usize, len: usize, page: usize) !void {
    if (len == 0) return error.EmptyMappedRange;
    if (address % page != 0) return error.UnalignedMappedAddress;
    if (len % page != 0) return error.UnalignedMappedLength;
}

pub fn wrapMapped(ctx: Handle, bytes: []const u8) !Handle {
    const page: usize = @intCast(getpagesize());

    try validateMappedRange(
        @intFromPtr(bytes.ptr),
        bytes.len,
        page,
    );

    return hk_metal_wrap(ctx, bytes.ptr, bytes.len) orelse
        error.MetalMappingFailed;
}

pub const BatchParams = extern struct {
    rows: u32,
    cols: u32,
    tokens: u32,
};

pub extern fn hk_metal_dispatch_offsets(
    Handle,
    Handle,
    [*]const Handle,
    [*]const usize,
    usize,
    *const anyopaque,
    usize,
    usize,
) c_int;

pub const MappedSpan = struct {
    start: usize,
    end: usize,
    offset: usize,
};

pub fn mappedSpan(
    file_len: usize,
    offset: usize,
    len: usize,
    page: usize,
) !MappedSpan {
    if (len == 0) return error.EmptyMappedRange;

    if (offset > file_len or len > file_len - offset)
        return error.TensorOutsideMapping;

    const start = offset - offset % page;
    const end = offset + len;
    const padding = (page - end % page) % page;

    if (padding > file_len - end)
        return error.PartialFinalPage;

    return .{
        .start = start,
        .end = end + padding,
        .offset = offset - start,
    };
}

pub fn floatBuffer(ctx: Handle, n: usize) !Handle {
    return typedBuffer(ctx, f32, n);
}

pub fn runKernel(
    ctx: Handle,
    name: [*:0]const u8,
    buffers: []const Handle,
    params: anytype,
    threads: usize,
) !void {
    const pipeline = hk_metal_pipeline(ctx, name) orelse
        return error.PipelineFailed;
    defer hk_metal_release(pipeline);

    if (hk_metal_dispatch(
        ctx,
        pipeline,
        buffers.ptr,
        buffers.len,
        &params,
        @sizeOf(@TypeOf(params)),
        threads,
    ) != 0) {
        return error.DispatchFailed;
    }
}

pub const NormParams = extern struct {
    rows: u32,
    cols: u32,
    eps: f32,
};

pub const RopeParams = extern struct {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    pairs: u32,
    neox: u32,
};

pub const CacheItem = extern struct {
    slot: u32,
    pos: u32,
};

pub const KvParams = extern struct {
    tokens: u32,
    kv_heads: u32,
    head_dim: u32,
    n_ctx: u32,
    slots: u32,
};

pub const AttentionParams = extern struct {
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    n_ctx: u32,
    slots: u32,
    scale: f32,
};

pub fn validateCacheItems(
    items: []const CacheItem,
    slots: usize,
    n_ctx: usize,
) !void {
    for (items, 0..) |item, i| {
        if (item.slot >= slots)
            return error.InvalidCacheSlot;

        if (item.pos >= n_ctx)
            return error.ContextFull;

        for (items[0..i]) |prev| {
            if (prev.slot == item.slot and prev.pos == item.pos)
                return error.DuplicateCachePosition;
        }
    }
}

/// Calculates the byte count without wrapping on overflow.
pub fn checkedByteCount(comptime T: type, n: usize) !usize {
    const result = @mulWithOverflow(n, @as(usize, @sizeOf(T)));

    if (result[1] != 0)
        return error.BufferSizeOverflow;

    return result[0];
}

/// Allocates a shared Metal buffer with checked sizing.
pub fn typedBuffer(ctx: Handle, comptime T: type, n: usize) !Handle {
    const bytes = try checkedByteCount(T, n);

    if (bytes == 0)
        return error.EmptyBuffer;

    return hk_metal_buffer(ctx, bytes) orelse
        error.AllocationFailed;
}

/// Returns a typed view bounded by the actual Metal allocation.
pub fn typedContents(comptime T: type, buf: Handle, n: usize) ![]T {
    const bytes = try checkedByteCount(T, n);

    if (bytes > hk_metal_buffer_length(buf))
        return error.BufferOutOfBounds;

    const raw = hk_metal_contents(buf) orelse
        return error.NoBufferContents;

    const ptr: [*]T = @ptrCast(@alignCast(raw));
    return ptr[0..n];
}

pub fn mappedFileSpan(
    file_len: usize,
    offset: usize,
    len: usize,
    page: usize,
    is_mmap: bool,
) !MappedSpan {
    if (!is_mmap) return error.NotMapped;

    if (page == 0 or (page & (page - 1)) != 0)
        return error.InvalidPageSize;

    if (len == 0 or offset > file_len or
        len > file_len - offset)
        return error.TensorOutsideFile;

    const rounded = @addWithOverflow(
        file_len,
        page - 1,
    );

    if (rounded[1] != 0)
        return error.MappedLengthOverflow;

    const mapped_len = rounded[0] / page * page;

    return mappedSpan(
        mapped_len,
        offset,
        len,
        page,
    );
}

pub extern fn hk_metal_begin(Handle) c_int;
pub extern fn hk_metal_finish(Handle) c_int;
pub extern fn hk_metal_cancel(Handle) void;

pub extern fn hk_metal_pipeline_width(Handle) usize;

pub extern fn hk_metal_valid_offset(
    length: usize,
    offset: usize,
) c_int;

/// Checks the complete byte range without overflowing offset + bytes.
pub fn validateBufferSpan(
    capacity: usize,
    offset: usize,
    bytes: usize,
) !void {
    if (bytes == 0)
        return error.EmptyBuffer;

    if (offset > capacity or bytes > capacity - offset)
        return error.BufferOutOfBounds;
}

/// Calculates the size of a dense matrix without integer overflow.
pub fn matrixByteCount(
    rows: usize,
    cols: usize,
    element_size: usize,
) !usize {
    const count = @mulWithOverflow(rows, cols);

    if (count[1] != 0)
        return error.BufferSizeOverflow;

    const bytes = @mulWithOverflow(count[0], element_size);

    if (bytes[1] != 0)
        return error.BufferSizeOverflow;

    return bytes[0];
}
