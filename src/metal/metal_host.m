#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

@interface HKMetalHost : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLCommandBuffer> pending;
@end

@implementation HKMetalHost
@end

void *hk_metal_open(const char *path)
{
    @autoreleasepool
    {
        HKMetalHost *host = [HKMetalHost new];
        host.device = MTLCreateSystemDefaultDevice();

        if (!host.device)
        {
            fprintf(stderr, "No Metal device\n");
            return NULL;
        }

        NSError *error = nil;

        host.library = [host.device newLibraryWithSource:
            [NSString stringWithUTF8String:path]
            options:nil error:&error];

        if (!host.library)
        {
            NSLog(@"Library creation failed: %@", error);
            return NULL;
        }

        host.queue = [host.device newCommandQueue];

        if (!host.queue)
        {
            fprintf(stderr, "Queue creation failed\n");
            return NULL;
        }

        return (__bridge_retained void *)host;
    }
}

void *hk_metal_pipeline(void *ctx, const char *name)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;

        id<MTLFunction> fn = [host.library
            newFunctionWithName:[NSString stringWithUTF8String:name]];

        if (!fn)
        {
            fprintf(stderr, "Kernel not found: %s\n", name);
            return NULL;
        }

        NSError *error = nil;

        id<MTLComputePipelineState> pipeline =
            [host.device newComputePipelineStateWithFunction:fn
                                                      error:&error];

        if (!pipeline)
        {
            NSLog(@"Pipeline creation failed: %@", error);
            return NULL;
        }

        return (__bridge_retained void *)pipeline;
    }
}

void *hk_metal_buffer(void *ctx, size_t bytes)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;

        if (bytes == 0 || bytes > host.device.maxBufferLength)
        {
            fprintf(stderr, "Invalid Metal buffer size\n");
            return NULL;
        }

        id<MTLBuffer> buffer =
            [host.device newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];

        if (!buffer)
        {
            fprintf(stderr, "Buffer allocation failed\n");
            return NULL;
        }

        return (__bridge_retained void *)buffer;
    }
}

size_t hk_metal_buffer_length(void *handle)
{
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)handle;
    return buffer.length;
}

void *hk_metal_contents(void *handle)
{
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)handle;
    return buffer.contents;
}


int hk_metal_begin(void *ctx)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;

        if (!host || host.pending)
            return 1;

        host.pending = [host.queue commandBuffer];
        return host.pending ? 0 : 1;
    }
}

int hk_metal_finish(void *ctx)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;

        if (!host || !host.pending)
            return 1;

        id<MTLCommandBuffer> cmd = host.pending;
        host.pending = nil;

        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status != MTLCommandBufferStatusCompleted)
        {
            NSLog(@"Batched GPU execution failed: %@", cmd.error);
            return 1;
        }

        return 0;
    }
}

void hk_metal_cancel(void *ctx)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;
        host.pending = nil;
    }
}

int hk_metal_valid_offset(size_t length, size_t offset)
{
    return offset < length;
}

int hk_metal_dispatch_offsets(
    void *ctx,
    void *pipe,
    void *const *buffers,
    const size_t *offsets,
    size_t count,
    const void *params,
    size_t param_size,
    size_t threads)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)pipe;

        if (!host || !pipeline || !buffers || !params ||
            count == 0 || count > 30 ||
            param_size == 0 || param_size > 4096 ||
            threads == 0)
        {
            fprintf(stderr, "Invalid dispatch arguments\n");
            return 1;
        }

        if (![host.device supportsFamily:MTLGPUFamilyApple4])
        {
            fprintf(stderr, "Unsupported GPU family\n");
            return 1;
        }

        for (size_t i = 0; i < count; i++)
        {
            if (!buffers[i])
            {
                fprintf(stderr, "Missing buffer\n");
                return 1;
            }

            id<MTLBuffer> buffer =
                (__bridge id<MTLBuffer>)buffers[i];

            size_t offset = offsets ? offsets[i] : 0;

            if (!hk_metal_valid_offset(buffer.length, offset))
            {
                fprintf(stderr,
                    "Metal buffer %zu: offset %zu exceeds "
                    "valid range for %zu bytes\n",
                    i, offset, (size_t)buffer.length);
                return 1;
            }
        }

        BOOL batched = host.pending != nil;

        id<MTLCommandBuffer> cmd =
            batched ? host.pending : [host.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [cmd computeCommandEncoder];

        if (!cmd || !encoder)
        {
            fprintf(stderr, "Command creation failed\n");
            return 1;
        }

        [encoder setComputePipelineState:pipeline];

        for (size_t i = 0; i < count; i++)
        {
            id<MTLBuffer> buffer =
                (__bridge id<MTLBuffer>)buffers[i];

            [encoder setBuffer:buffer offset:(offsets ? offsets[i] : 0) atIndex:i];
        }

        [encoder setBytes:params length:param_size atIndex:count];

        NSUInteger width = MIN(pipeline.threadExecutionWidth,
                               pipeline.maxTotalThreadsPerThreadgroup);
        width = MIN(width, threads);

        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];

        [encoder endEncoding];

        if (batched) return 0;
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status != MTLCommandBufferStatusCompleted)
        {
            NSLog(@"GPU execution failed: %@", cmd.error);
            return 1;
        }

        return 0;
    }
}


int hk_metal_dispatch(
    void *ctx,
    void *pipe,
    void *const *buffers,
    size_t count,
    const void *params,
    size_t param_size,
    size_t threads)
{
    return hk_metal_dispatch_offsets(
        ctx, pipe, buffers, NULL, count,
        params, param_size, threads
    );
}

void hk_metal_release(void *handle)
{
    if (handle)
    {
        id object = (__bridge_transfer id)handle;
        (void)object;
    }
}

void *hk_metal_wrap(
    void *ctx,
    const void *bytes,
    size_t length)
{
    @autoreleasepool
    {
        HKMetalHost *host = (__bridge HKMetalHost *)ctx;

        if (length > host.device.maxBufferLength)
        {
            fprintf(stderr, "Mapped buffer exceeds device limit\n");
            return NULL;
        }

        id<MTLBuffer> buffer =
            [host.device newBufferWithBytesNoCopy:(void *)bytes
                                          length:length
                                         options:MTLResourceStorageModeShared
                                     deallocator:nil];

        if (!buffer)
        {
            fprintf(stderr, "Metal rejected the mapped memory\n");
            return NULL;
        }

        return (__bridge_retained void *)buffer;
    }
}

size_t hk_metal_pipeline_width(void *pipe)
{
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)pipe;

    if (!pipeline || pipeline.threadExecutionWidth == 0 ||
        pipeline.maxTotalThreadsPerThreadgroup < pipeline.threadExecutionWidth)
        return 0;

    return pipeline.threadExecutionWidth;
}
