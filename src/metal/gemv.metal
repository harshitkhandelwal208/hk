#include <metal_stdlib>
using namespace metal;

struct Params
{
    uint rows;
    uint cols;
};

kernel void gemv_f32(
    device const float* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.rows)
        return;

    float sum = 0.0f;

    for (uint col = 0; col < p.cols; col++)
    {
        sum += matrix[ulong(row) * p.cols + col] * input[col];
    }

    output[row] = sum;
}

struct BatchParams
{
    uint rows;
    uint cols;
    uint tokens;
};

inline float load_weight(device const float* w, ulong i)
{
    return w[i];
}

inline float load_weight(device const half* w, ulong i)
{
    return float(w[i]);
}

inline float load_weight(device const ushort* w, ulong i)
{
    return as_type<float>(uint(w[i]) << 16);
}

template<typename T>
inline void dense_product(
    device const T* matrix,
    device const float* input,
    device float* output,
    constant BatchParams& p,
    uint i)
{
    if (ulong(i) >= ulong(p.rows) * p.tokens)
        return;

    uint row = i % p.rows;
    uint token = i / p.rows;

    float sum = 0.0f;

    for (uint col = 0; col < p.cols; col++)
    {
        sum += load_weight(matrix, ulong(row) * p.cols + col)
             * input[ulong(token) * p.cols + col];
    }

    output[i] = sum;
}

kernel void gemm_f32(
    device const float* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    dense_product(matrix, input, output, p, i);
}

kernel void gemm_f16(
    device const half* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    dense_product(matrix, input, output, p, i);
}

kernel void gemm_bf16(
    device const ushort* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    dense_product(matrix, input, output, p, i);
}

struct NormParams
{
    uint rows;
    uint cols;
    float eps;
};

kernel void rms_norm(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.rows)
        return;

    ulong base = ulong(row) * p.cols;
    float sum = 0.0f;

    for (uint i = 0; i < p.cols; i++)
    {
        float v = input[base + i];
        sum += v * v;
    }

    float inv = rsqrt(sum / float(p.cols) + p.eps);

    for (uint i = 0; i < p.cols; i++)
    {
        output[base + i] = input[base + i] * inv * weight[i];
    }
}

kernel void residual_add(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n)
        x[i] += y[i];
}

kernel void swiglu(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n)
    {
        float g = gate[i];
        gate[i] = (g / (1.0f + exp(-g))) * up[i];
    }
}

struct RopeParams
{
    uint tokens;
    uint heads;
    uint head_dim;
    uint pairs;
    uint neox;
};

kernel void rope_apply(
    device float* x [[buffer(0)]],
    device const float* cos_values [[buffer(1)]],
    device const float* sin_values [[buffer(2)]],
    constant RopeParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (ulong(i) >= ulong(p.tokens) * p.heads * p.pairs)
        return;

    uint pair = i % p.pairs;
    ulong head = ulong(i) / p.pairs;
    ulong token = head / p.heads;
    ulong base = head * p.head_dim;

    ulong ai = base + (p.neox ? pair : 2 * pair);
    ulong bi = base + (p.neox ? pair + p.pairs : 2 * pair + 1);

    float a = x[ai];
    float b = x[bi];

    float c = cos_values[token * p.pairs + pair];
    float s = sin_values[token * p.pairs + pair];

    x[ai] = a * c - b * s;
    x[bi] = a * s + b * c;
}

struct CacheItem
{
    uint slot;
    uint pos;
};

struct KvParams
{
    uint tokens;
    uint kv_heads;
    uint head_dim;
    uint n_ctx;
    uint slots;
};

kernel void kv_write(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device half* cache_k [[buffer(2)]],
    device half* cache_v [[buffer(3)]],
    device const CacheItem* items [[buffer(4)]],
    constant KvParams& p [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    ulong width = ulong(p.kv_heads) * p.head_dim;

    if (width == 0 || ulong(i) >= ulong(p.tokens) * width)
        return;

    uint token = uint(ulong(i) / width);
    ulong feature = ulong(i) % width;

    CacheItem item = items[token];

    if (item.slot >= p.slots || item.pos >= p.n_ctx)
        return;

    ulong dst = (ulong(item.slot) * p.n_ctx + item.pos) * width
              + feature;

    cache_k[dst] = half(k[i]);
    cache_v[dst] = half(v[i]);
}

struct AttentionParams
{
    uint tokens;
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint n_ctx;
    uint slots;
    float scale;
};

kernel void causal_attention(
    device const float* query [[buffer(0)]],
    device const half* cache_k [[buffer(1)]],
    device const half* cache_v [[buffer(2)]],
    device const CacheItem* items [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant AttentionParams& p [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (ulong(i) >= ulong(p.tokens) * p.heads)
        return;

    if (p.kv_heads == 0 || p.heads % p.kv_heads != 0 ||
        p.head_dim == 0 || p.head_dim > 256)
        return;

    uint token = i / p.heads;
    uint head = i % p.heads;
    uint kv_head = head / (p.heads / p.kv_heads);

    CacheItem item = items[token];

    if (item.slot >= p.slots || item.pos >= p.n_ctx)
        return;

    ulong q_base = ulong(i) * p.head_dim;
    ulong kv_width = ulong(p.kv_heads) * p.head_dim;

    thread float acc[256];

    for (uint d = 0; d < p.head_dim; d++)
        acc[d] = 0.0f;

    float max_score = 0.0f;
    float total = 0.0f;

    for (uint pos = 0; pos <= item.pos; pos++)
    {
        ulong base =
            (ulong(item.slot) * p.n_ctx + pos) * kv_width
            + ulong(kv_head) * p.head_dim;

        float score = 0.0f;

        for (uint d = 0; d < p.head_dim; d++)
            score += query[q_base + d] * float(cache_k[base + d]);

        score *= p.scale;

        float next_max = pos == 0 ? score : max(max_score, score);
        float old_weight = pos == 0 ? 0.0f : exp(max_score - next_max);
        float new_weight = exp(score - next_max);

        total = total * old_weight + new_weight;

        for (uint d = 0; d < p.head_dim; d++)
        {
            acc[d] = acc[d] * old_weight
                   + new_weight * float(cache_v[base + d]);
        }

        max_score = next_max;
    }

    for (uint d = 0; d < p.head_dim; d++)
        output[q_base + d] = acc[d] / total;
}

template<typename T>
inline void dense_simd_product(
    device const T* matrix,
    device const float* input,
    device float* output,
    constant BatchParams& p,
    uint group,
    uint lane,
    uint width)
{
    if (ulong(group) >= ulong(p.rows) * p.tokens)
        return;

    uint row = group % p.rows;
    uint token = group / p.rows;

    float sum = 0.0f;

    for (uint col = lane; col < p.cols; col += width)
    {
        sum += load_weight(matrix, ulong(row) * p.cols + col)
             * input[ulong(token) * p.cols + col];
    }

    float total = simd_sum(sum);

    if (lane == 0)
        output[group] = total;
}

kernel void gemm_simd_f32(
    device const float* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    dense_simd_product(matrix, input, output, p, group.x, lane, width);
}

kernel void gemm_simd_f16(
    device const half* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    dense_simd_product(matrix, input, output, p, group.x, lane, width);
}

kernel void gemm_simd_bf16(
    device const ushort* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    uint index = group.x;
    if (ulong(index) >= ulong(p.rows) * p.tokens)
        return;

    // Packed vectors allow rows that are only scalar-aligned.
    ulong row = ulong(index % p.rows) * p.cols;
    ulong token = ulong(index / p.rows) * p.cols;
    device const packed_ushort4* weights =
        reinterpret_cast<device const packed_ushort4*>(matrix + row);
    device const packed_float4* values =
        reinterpret_cast<device const packed_float4*>(input + token);

    uint packs = p.cols / 4;
    float4 sums = float4(0.0f);
    for (uint k = lane; k < packs; k += width)
    {
        ushort4 raw = ushort4(weights[k]);
        float4 w = as_type<float4>(uint4(raw) << 16);
        sums += w * float4(values[k]);
    }

    float sum = (sums.x + sums.y) + (sums.z + sums.w);
    uint tail = packs * 4 + lane;
    if (tail < p.cols)
        sum += load_weight(matrix, row + tail) * input[token + tail];

    float total = simd_sum(sum);
    if (lane == 0)
        output[index] = total;
}

// During long single-token decode, independent groups each reduce a
// contiguous part of the cache. The second pass combines their softmaxes.
inline void attention_range(
    device const float* query,
    device const half* cache_k,
    device const half* cache_v,
    device const CacheItem* items,
    device float* output,
    constant AttentionParams& p,
    uint group_id, uint lane, uint width, uint parts)
{
    uint i = group_id / parts;
    uint part = group_id % parts;

    if (ulong(i) >= ulong(p.tokens) * p.heads)
        return;

    if (width < 32 || p.kv_heads == 0 ||
        p.heads % p.kv_heads != 0 ||
        p.head_dim == 0 || p.head_dim > 256)
        return;

    uint token = i / p.heads;
    uint head = i % p.heads;
    uint kv_head = head / (p.heads / p.kv_heads);

    CacheItem item = items[token];

    if (item.slot >= p.slots || item.pos >= p.n_ctx)
        return;

    ulong q_base = ulong(i) * p.head_dim;
    ulong kv_width = ulong(p.kv_heads) * p.head_dim;

    float acc[8];
    float q[8];

    for (uint j = 0; j < 8; j++)
    {
        uint d = lane + j * width;

        acc[j] = 0.0f;
        q[j] = d < p.head_dim
            ? query[q_base + d]
            : 0.0f;
    }

    float max_score = 0.0f;
    float total = 0.0f;

    uint length = item.pos + 1;
    uint begin_pos = length * part / parts;
    uint end_pos = length * (part + 1) / parts;
    for (uint pos = begin_pos; pos < end_pos; pos++)
    {
        ulong base =
            (ulong(item.slot) * p.n_ctx + pos)
            * kv_width
            + ulong(kv_head) * p.head_dim;

        float partial_score = 0.0f;

        for (uint j = 0; j < 8; j++)
        {
            uint d = lane + j * width;

            if (d < p.head_dim)
                partial_score += q[j]
                    * float(cache_k[base + d]);
        }

        float score = simd_sum(partial_score) * p.scale;

        float next_max = pos == begin_pos
            ? score
            : max(max_score, score);

        float old_weight = pos == begin_pos
            ? 0.0f
            : exp(max_score - next_max);

        float new_weight = exp(score - next_max);

        total = total * old_weight + new_weight;

        for (uint j = 0; j < 8; j++)
        {
            uint d = lane + j * width;

            if (d < p.head_dim)
            {
                acc[j] = acc[j] * old_weight
                    + new_weight * float(cache_v[base + d]);
            }
        }

        max_score = next_max;
    }

    ulong dst = parts == 1 ? q_base : ulong(group_id) * (p.head_dim + 2);
    if (parts > 1 && lane == 0)
    {
        output[dst + p.head_dim] = max_score;
        output[dst + p.head_dim + 1] = total;
    }
    for (uint j = 0; j < 8; j++)
    {
        uint d = lane + j * width;
        if (d < p.head_dim)
            output[dst + d] = parts == 1 ? acc[j] / total : acc[j];
    }
}

kernel void causal_attention_simd(
    device const float* query [[buffer(0)]],
    device const half* cache_k [[buffer(1)]],
    device const half* cache_v [[buffer(2)]],
    device const CacheItem* items [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant AttentionParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    attention_range(query, cache_k, cache_v, items, output, p,
                    group.x, lane, width, 1);
}

kernel void attention_split(
    device const float* query [[buffer(0)]],
    device const half* cache_k [[buffer(1)]],
    device const half* cache_v [[buffer(2)]],
    device const CacheItem* items [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant AttentionParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    attention_range(query, cache_k, cache_v, items, output, p,
                    group.x, lane, width, 4);
}

kernel void attention_merge(
    device const float* scratch [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant AttentionParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.heads * p.head_dim)
        return;

    uint head = i / p.head_dim;
    uint d = i % p.head_dim;
    uint stride = p.head_dim + 2;
    uint start = head * 4 * stride;
    float peak = scratch[start + p.head_dim];
    for (uint j = 1; j < 4; j++)
        peak = max(peak, scratch[start + j * stride + p.head_dim]);

    float den = 0.0f;
    float num = 0.0f;
    for (uint j = 0; j < 4; j++)
    {
        uint base = start + j * stride;
        float factor = exp(scratch[base + p.head_dim] - peak);
        den += factor * scratch[base + p.head_dim + 1];
        num += factor * scratch[base + d];
    }
    output[i] = num / den;
}

// Each SIMD group cooperates on one row, including the final output norm.
kernel void rms_norm_simd(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    uint row = group.x;
    if (row >= p.rows)
        return;

    ulong base = ulong(row) * p.cols;
    float squares = 0.0f;
    for (uint i = lane; i < p.cols; i += width)
    {
        float v = input[base + i];
        squares += v * v;
    }

    float inv = rsqrt(simd_sum(squares) / float(p.cols) + p.eps);
    for (uint i = lane; i < p.cols; i += width)
        output[base + i] = input[base + i] * inv * weight[i];
}
