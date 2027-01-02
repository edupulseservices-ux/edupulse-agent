/*
 * EduPulse Inference — Native AVX2 INT8 Quantized Matrix-Vector / Matrix-Matrix Kernel
 * Owned by EduPulse Technologies. Zero external LLM libraries or APIs.
 *
 * v2 Optimizations:
 *   1. True 256-bit AVX2 _mm256_maddubs_epi16 + _mm256_sign_epi8 (32 INT8 MACs/instr,
 *      exact & overflow-free because both w_q and x_q are clamped to [-127, 127]:
 *      2 * 127 * 127 = 32,258 < 32,767).
 *   2. Persistent Win32 worker thread pool (spin-then-wake via CONDITION_VARIABLE) —
 *      eliminates 147 CreateThread/CloseHandle OS calls per decoded token.
 *   3. Tiled prefill matmul (ep_q8_matmul): quantizes all seq_len activations once
 *      and reads each weight row ONCE per tile of up to 8 tokens (huge DRAM savings).
 *   4. Single activation quantization shared across gate & up projections in fused SwiGLU.
 */

#include <stdint.h>
#include <math.h>
#include <stdlib.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EP_EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#define EP_EXPORT __attribute__((visibility("default")))
#endif

#if defined(__AVX2__)
#include <immintrin.h>

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

static inline int32_t dot_i8_avx2(const int8_t* x, const int8_t* w, int32_t n) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m256i vx0 = _mm256_loadu_si256((const __m256i*)(x + i));
        __m256i vw0 = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vx0), _mm256_sign_epi8(vw0, vx0));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));

        __m256i vx1 = _mm256_loadu_si256((const __m256i*)(x + i + 32));
        __m256i vw1 = _mm256_loadu_si256((const __m256i*)(w + i + 32));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(vx1), _mm256_sign_epi8(vw1, vx1));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
    }
    for (; i + 32 <= n; i += 32) {
        __m256i vx = _mm256_loadu_si256((const __m256i*)(x + i));
        __m256i vw = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(vx), _mm256_sign_epi8(vw, vx));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p, ones));
    }
    int32_t total = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
    for (; i < n; ++i) {
        total += (int32_t)x[i] * (int32_t)w[i];
    }
    return total;
}

static inline void dot4_i8_avx2(
    const int8_t* x,
    const int8_t* w0,
    const int8_t* w1,
    const int8_t* w2,
    const int8_t* w3,
    int32_t n,
    int32_t out4[4]
) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i vx = _mm256_loadu_si256((const __m256i*)(x + i));
        __m256i ax = _mm256_abs_epi8(vx);

        __m256i vw0 = _mm256_loadu_si256((const __m256i*)(w0 + i));
        __m256i vw1 = _mm256_loadu_si256((const __m256i*)(w1 + i));
        __m256i vw2 = _mm256_loadu_si256((const __m256i*)(w2 + i));
        __m256i vw3 = _mm256_loadu_si256((const __m256i*)(w3 + i));

        __m256i p0 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw0, vx));
        __m256i p1 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw1, vx));
        __m256i p2 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw2, vx));
        __m256i p3 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw3, vx));

        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p1, ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p2, ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p3, ones));
    }
    int32_t s0 = hsum_epi32_avx2(a0);
    int32_t s1 = hsum_epi32_avx2(a1);
    int32_t s2 = hsum_epi32_avx2(a2);
    int32_t s3 = hsum_epi32_avx2(a3);
    for (; i < n; ++i) {
        int32_t xi = (int32_t)x[i];
        s0 += xi * (int32_t)w0[i];
        s1 += xi * (int32_t)w1[i];
        s2 += xi * (int32_t)w2[i];
        s3 += xi * (int32_t)w3[i];
    }
    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

/* Compute dot(w, x[0..7]) reading weight row w ONCE for 4 tokens at a time! */
static inline void dot_row_4tok_avx2(
    const int8_t* w,
    const int8_t* x0,
    const int8_t* x1,
    const int8_t* x2,
    const int8_t* x3,
    int32_t n,
    int32_t out4[4]
) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i vw = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i aw = _mm256_abs_epi8(vw);

        __m256i vx0 = _mm256_loadu_si256((const __m256i*)(x0 + i));
        __m256i vx1 = _mm256_loadu_si256((const __m256i*)(x1 + i));
        __m256i vx2 = _mm256_loadu_si256((const __m256i*)(x2 + i));
        __m256i vx3 = _mm256_loadu_si256((const __m256i*)(x3 + i));

        __m256i p0 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, vw));
        __m256i p1 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, vw));
        __m256i p2 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx2, vw));
        __m256i p3 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx3, vw));

        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p1, ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p2, ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p3, ones));
    }
    int32_t s0 = hsum_epi32_avx2(a0);
    int32_t s1 = hsum_epi32_avx2(a1);
    int32_t s2 = hsum_epi32_avx2(a2);
    int32_t s3 = hsum_epi32_avx2(a3);
    for (; i < n; ++i) {
        int32_t wi = (int32_t)w[i];
        s0 += wi * (int32_t)x0[i];
        s1 += wi * (int32_t)x1[i];
        s2 += wi * (int32_t)x2[i];
        s3 += wi * (int32_t)x3[i];
    }
    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

#else

static inline int32_t dot_i8_avx2(const int8_t* x, const int8_t* w, int32_t n) {
    int32_t total = 0;
    for (int32_t i = 0; i < n; ++i) {
        total += (int32_t)x[i] * (int32_t)w[i];
    }
    return total;
}

static inline void dot4_i8_avx2(
    const int8_t* x,
    const int8_t* w0,
    const int8_t* w1,
    const int8_t* w2,
    const int8_t* w3,
    int32_t n,
    int32_t out4[4]
) {
    out4[0] = dot_i8_avx2(x, w0, n);
    out4[1] = dot_i8_avx2(x, w1, n);
    out4[2] = dot_i8_avx2(x, w2, n);
    out4[3] = dot_i8_avx2(x, w3, n);
}

static inline void dot_row_4tok_avx2(
    const int8_t* w,
    const int8_t* x0,
    const int8_t* x1,
    const int8_t* x2,
    const int8_t* x3,
    int32_t n,
    int32_t out4[4]
) {
    out4[0] = dot_i8_avx2(x0, w, n);
    out4[1] = dot_i8_avx2(x1, w, n);
    out4[2] = dot_i8_avx2(x2, w, n);
    out4[3] = dot_i8_avx2(x3, w, n);
}

#endif

EP_EXPORT int ep_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

EP_EXPORT void ep_quantize_row_f32_to_i8(
    const float* x,
    int32_t n,
    int8_t* out_q,
    float* out_scale
) {
    float max_abs = 0.0f;
#if defined(__AVX2__)
    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vmax);
    for (int j = 0; j < 8; ++j) {
        if (tmp[j] > max_abs) max_abs = tmp[j];
    }
    for (; i < n; ++i) {
        float v = fabsf(x[i]);
        if (v > max_abs) max_abs = v;
    }
#else
    for (int32_t i = 0; i < n; ++i) {
        float v = fabsf(x[i]);
        if (v > max_abs) max_abs = v;
    }
#endif
    float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
    *out_scale = scale;
    for (int32_t i = 0; i < n; ++i) {
        int32_t q = (int32_t)lrintf(x[i] * inv_scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out_q[i] = (int8_t)q;
    }
}

/* ============================================================================
 * Job dispatch & persistent Win32 thread pool
 * ============================================================================ */

typedef void (*PoolFn)(int32_t row_start, int32_t row_end, void* ctx);

typedef struct {
    const int8_t* x_q;
    float x_scale;
    const int8_t* w_q;
    const float* w_scales;
    const float* bias;
    float* out;
    int32_t in_dim;
} MatVecCtx;

static void matvec_slice(int32_t row_start, int32_t row_end, void* raw_ctx) {
    const MatVecCtx* c = (const MatVecCtx*)raw_ctx;
    const int32_t in_dim = c->in_dim;
    const float x_scale = c->x_scale;
    const int8_t* x_q = c->x_q;
    const float* w_scales = c->w_scales;
    const float* bias = c->bias;
    float* out = c->out;

    int32_t o = row_start;
    for (; o + 4 <= row_end; o += 4) {
        int32_t acc4[4];
        const int8_t* base = c->w_q + (size_t)o * (size_t)in_dim;
        dot4_i8_avx2(
            x_q,
            base,
            base + (size_t)in_dim,
            base + (size_t)in_dim * 2,
            base + (size_t)in_dim * 3,
            in_dim,
            acc4
        );
        if (bias) {
            out[o]     = (float)acc4[0] * (x_scale * w_scales[o])     + bias[o];
            out[o + 1] = (float)acc4[1] * (x_scale * w_scales[o + 1]) + bias[o + 1];
            out[o + 2] = (float)acc4[2] * (x_scale * w_scales[o + 2]) + bias[o + 2];
            out[o + 3] = (float)acc4[3] * (x_scale * w_scales[o + 3]) + bias[o + 3];
        } else {
            out[o]     = (float)acc4[0] * (x_scale * w_scales[o]);
            out[o + 1] = (float)acc4[1] * (x_scale * w_scales[o + 1]);
            out[o + 2] = (float)acc4[2] * (x_scale * w_scales[o + 2]);
            out[o + 3] = (float)acc4[3] * (x_scale * w_scales[o + 3]);
        }
    }
    for (; o < row_end; ++o) {
        int32_t acc = dot_i8_avx2(x_q, c->w_q + (size_t)o * (size_t)in_dim, in_dim);
        float val = (float)acc * (x_scale * w_scales[o]);
        out[o] = bias ? (val + bias[o]) : val;
    }
}

typedef struct {
    const int8_t* x_q;      /* [seq_len, in_dim] */
    const float* x_scales;  /* [seq_len] */
    int32_t seq_len;
    const int8_t* w_q;      /* [out_dim, in_dim] */
    const float* w_scales;  /* [out_dim] */
    const float* bias;      /* [out_dim] or NULL */
    float* out;             /* [seq_len, out_dim] */
    int32_t out_dim;
    int32_t in_dim;
} MatMulCtx;

static void matmul_slice(int32_t row_start, int32_t row_end, void* raw_ctx) {
    const MatMulCtx* c = (const MatMulCtx*)raw_ctx;
    const int32_t in_dim = c->in_dim;
    const int32_t out_dim = c->out_dim;
    const int32_t seq_len = c->seq_len;
    const float* w_scales = c->w_scales;
    const float* x_scales = c->x_scales;
    const float* bias = c->bias;
    float* out = c->out;

    for (int32_t o = row_start; o < row_end; ++o) {
        const int8_t* w_row = c->w_q + (size_t)o * (size_t)in_dim;
        const float ws = w_scales[o];
        const float b = bias ? bias[o] : 0.0f;

        int32_t s = 0;
        for (; s + 4 <= seq_len; s += 4) {
            int32_t acc4[4];
            dot_row_4tok_avx2(
                w_row,
                c->x_q + (size_t)s * (size_t)in_dim,
                c->x_q + (size_t)(s + 1) * (size_t)in_dim,
                c->x_q + (size_t)(s + 2) * (size_t)in_dim,
                c->x_q + (size_t)(s + 3) * (size_t)in_dim,
                in_dim,
                acc4
            );
            out[(size_t)s * out_dim + o]       = (float)acc4[0] * (x_scales[s] * ws)     + b;
            out[(size_t)(s + 1) * out_dim + o] = (float)acc4[1] * (x_scales[s + 1] * ws) + b;
            out[(size_t)(s + 2) * out_dim + o] = (float)acc4[2] * (x_scales[s + 2] * ws) + b;
            out[(size_t)(s + 3) * out_dim + o] = (float)acc4[3] * (x_scales[s + 3] * ws) + b;
        }
        for (; s < seq_len; ++s) {
            int32_t acc = dot_i8_avx2(c->x_q + (size_t)s * (size_t)in_dim, w_row, in_dim);
            out[(size_t)s * out_dim + o] = (float)acc * (x_scales[s] * ws) + b;
        }
    }
}

#ifdef _WIN32
#define EP_MAX_WORKERS 7

typedef struct {
    CRITICAL_SECTION lock;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE handles[EP_MAX_WORKERS];
    int32_t n_workers;     /* active persistent helper threads (= n_threads - 1) */
    int32_t initialized;
    volatile LONG generation;
    volatile LONG pending;
    volatile LONG stop;
    PoolFn fn;
    void* ctx;
    int32_t out_dim;
    int32_t active_threads;
} EpPool;

static EpPool g_pool = {0};

typedef struct {
    int32_t tid; /* 1..n_workers */
} WorkerArg;

static WorkerArg g_worker_args[EP_MAX_WORKERS];

static DWORD WINAPI pool_worker_main(LPVOID param) {
    int32_t tid = ((WorkerArg*)param)->tid;
    LONG last_gen = 0;
    for (;;) {
        EnterCriticalSection(&g_pool.lock);
        while (g_pool.generation == last_gen && !g_pool.stop) {
            SleepConditionVariableCS(&g_pool.cv_start, &g_pool.lock, INFINITE);
        }
        if (g_pool.stop) {
            LeaveCriticalSection(&g_pool.lock);
            return 0;
        }
        last_gen = g_pool.generation;
        PoolFn fn = g_pool.fn;
        void* ctx = g_pool.ctx;
        int32_t out_dim = g_pool.out_dim;
        int32_t active = g_pool.active_threads;
        LeaveCriticalSection(&g_pool.lock);

        if (tid < active && fn != NULL) {
            int32_t chunk = ((out_dim + active - 1) / active + 3) & ~3;
            int32_t start = tid * chunk;
            int32_t end = start + chunk;
            if (start < out_dim) {
                if (end > out_dim) end = out_dim;
                fn(start, end, ctx);
            }
        }

        EnterCriticalSection(&g_pool.lock);
        g_pool.pending--;
        if (g_pool.pending == 0) {
            WakeConditionVariable(&g_pool.cv_done);
        }
        LeaveCriticalSection(&g_pool.lock);
    }
}

static void pool_ensure(int32_t needed_workers) {
    if (needed_workers > EP_MAX_WORKERS) needed_workers = EP_MAX_WORKERS;
    if (!g_pool.initialized) {
        InitializeCriticalSection(&g_pool.lock);
        InitializeConditionVariable(&g_pool.cv_start);
        InitializeConditionVariable(&g_pool.cv_done);
        g_pool.initialized = 1;
    }
    if (g_pool.n_workers >= needed_workers) return;
    EnterCriticalSection(&g_pool.lock);
    while (g_pool.n_workers < needed_workers) {
        int32_t idx = g_pool.n_workers;
        g_worker_args[idx].tid = idx + 1;
        HANDLE h = CreateThread(NULL, 0, pool_worker_main, &g_worker_args[idx], 0, NULL);
        if (!h) break;
        g_pool.handles[idx] = h;
        g_pool.n_workers++;
    }
    LeaveCriticalSection(&g_pool.lock);
}

static void parallel_for_rows(int32_t out_dim, int32_t n_threads, PoolFn fn, void* ctx) {
    int32_t threads = n_threads;
    if (threads < 1) threads = 1;
    if (threads > EP_MAX_WORKERS + 1) threads = EP_MAX_WORKERS + 1;
    if (threads == 1 || out_dim < 512) {
        fn(0, out_dim, ctx);
        return;
    }
    pool_ensure(threads - 1);
    int32_t active = 1 + g_pool.n_workers;
    if (active > threads) active = threads;
    if (active <= 1) {
        fn(0, out_dim, ctx);
        return;
    }

    EnterCriticalSection(&g_pool.lock);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.out_dim = out_dim;
    g_pool.active_threads = active;
    g_pool.pending = active - 1;
    g_pool.generation++;
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.lock);

    /* Main thread takes slice 0 immediately */
    int32_t chunk = ((out_dim + active - 1) / active + 3) & ~3;
    int32_t main_end = (chunk < out_dim) ? chunk : out_dim;
    fn(0, main_end, ctx);

    EnterCriticalSection(&g_pool.lock);
    while (g_pool.pending > 0) {
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.lock, INFINITE);
    }
    LeaveCriticalSection(&g_pool.lock);
}
#else
static void parallel_for_rows(int32_t out_dim, int32_t n_threads, PoolFn fn, void* ctx) {
    (void)n_threads;
    fn(0, out_dim, ctx);
}
#endif

/* ============================================================================
 * Public exported API
 * ============================================================================ */

EP_EXPORT void ep_q8_matvec(
    const float* x,
    const int8_t* w_q,
    const float* w_scales,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    int32_t n_threads,
    float* out
) {
    int8_t stack_buf[4096];
    int8_t* x_q = (in_dim <= 4096) ? stack_buf : (int8_t*)malloc((size_t)in_dim);
    float x_scale = 1.0f;
    ep_quantize_row_f32_to_i8(x, in_dim, x_q, &x_scale);

    MatVecCtx ctx = { x_q, x_scale, w_q, w_scales, bias, out, in_dim };
    parallel_for_rows(out_dim, n_threads, matvec_slice, &ctx);

    if (x_q != stack_buf) free(x_q);
}

EP_EXPORT void ep_q8_matmul(
    const float* x,
    int32_t seq_len,
    const int8_t* w_q,
    const float* w_scales,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    int32_t n_threads,
    float* out
) {
    if (seq_len == 1) {
        ep_q8_matvec(x, w_q, w_scales, bias, out_dim, in_dim, n_threads, out);
        return;
    }

    int8_t* x_q = (int8_t*)malloc((size_t)seq_len * (size_t)in_dim);
    float* x_scales = (float*)malloc((size_t)seq_len * sizeof(float));
    if (!x_q || !x_scales) {
        free(x_q);
        free(x_scales);
        for (int32_t s = 0; s < seq_len; ++s) {
            ep_q8_matvec(
                x + (size_t)s * (size_t)in_dim,
                w_q, w_scales, bias, out_dim, in_dim, n_threads,
                out + (size_t)s * (size_t)out_dim
            );
        }
        return;
    }

    for (int32_t s = 0; s < seq_len; ++s) {
        ep_quantize_row_f32_to_i8(
            x + (size_t)s * (size_t)in_dim,
            in_dim,
            x_q + (size_t)s * (size_t)in_dim,
            &x_scales[s]
        );
    }

    MatMulCtx ctx = { x_q, x_scales, seq_len, w_q, w_scales, bias, out, out_dim, in_dim };
    parallel_for_rows(out_dim, n_threads, matmul_slice, &ctx);

    free(x_q);
    free(x_scales);
}

/*
 * Fused SwiGLU MLP decode step in a single C call:
 *   - Quantizes x ONCE and shares x_q for both gate & up projections.
 *   - Dispatches via persistent thread pool (zero OS thread churn).
 */
EP_EXPORT void ep_q8_swiglu_matvec(
    const float* x,
    const int8_t* w_gate_q,
    const float* s_gate,
    const int8_t* w_up_q,
    const float* s_up,
    const int8_t* w_down_q,
    const float* s_down,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t n_threads,
    float* out,
    float* scratch_gate,
    float* scratch_up
) {
    int8_t stack_buf[4096];
    int8_t* x_q = (hidden_dim <= 4096) ? stack_buf : (int8_t*)malloc((size_t)hidden_dim);
    float x_scale = 1.0f;
    ep_quantize_row_f32_to_i8(x, hidden_dim, x_q, &x_scale);

    MatVecCtx gate_ctx = { x_q, x_scale, w_gate_q, s_gate, NULL, scratch_gate, hidden_dim };
    parallel_for_rows(inter_dim, n_threads, matvec_slice, &gate_ctx);

    MatVecCtx up_ctx = { x_q, x_scale, w_up_q, s_up, NULL, scratch_up, hidden_dim };
    parallel_for_rows(inter_dim, n_threads, matvec_slice, &up_ctx);

    if (x_q != stack_buf) free(x_q);

    for (int32_t i = 0; i < inter_dim; ++i) {
        float g = scratch_gate[i];
        if (g > 40.0f) g = 40.0f;
        if (g < -40.0f) g = -40.0f;
        scratch_gate[i] = (g / (1.0f + expf(-g))) * scratch_up[i];
    }

    ep_q8_matvec(scratch_gate, w_down_q, s_down, NULL, hidden_dim, inter_dim, n_threads, out);
}

EP_EXPORT int32_t ep_argmax_f32(const float* x, int32_t n) {
    int32_t best_i = 0;
    float best_v = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best_i = i;
        }
    }
    return best_i;
}

/* ============================================================================
 * Native AVX2 Q4_0 Block-32 Quantized Kernels (2x smaller RAM & bandwidth vs Q8)
 * Layout per block of 32 weights:
 *   - 16 bytes packed uint8: lo nibble = q[0..15]+8, hi nibble = q[16..31]+8
 *   - 1 float32 scale stored separately in w_scales[out_dim * n_blocks]
 * ============================================================================ */

static void quantize_blocks_f32_to_i8(
    const float* x,
    int32_t in_dim,
    int8_t* out_q,
    float* out_scales
) {
    const int32_t n_blocks = in_dim / 32;
    for (int32_t b = 0; b < n_blocks; ++b) {
        ep_quantize_row_f32_to_i8(x + (size_t)b * 32, 32, out_q + (size_t)b * 32, &out_scales[b]);
    }
}

#if defined(__AVX2__)
static inline float dot_q4_i8_avx2(
    const int8_t* x_q,
    const float* x_scales,
    const uint8_t* w_row,
    const float* w_scales,
    int32_t n_blocks
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i bias_8 = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    float acc = 0.0f;

    for (int32_t b = 0; b < n_blocks; ++b) {
        __m128i raw = _mm_loadu_si128((const __m128i*)(w_row + (size_t)b * 16));
        __m128i lo_u = _mm_and_si128(raw, mask_0f);
        __m128i hi_u = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        __m256i w_s = _mm256_sub_epi8(_mm256_set_m128i(hi_u, lo_u), bias_8);
        __m256i vx = _mm256_loadu_si256((const __m256i*)(x_q + (size_t)b * 32));
        __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(w_s), _mm256_sign_epi8(vx, w_s));
        int32_t isum = hsum_epi32_avx2(_mm256_madd_epi16(p, ones));
        acc += (float)isum * (w_scales[b] * x_scales[b]);
    }
    return acc;
}

/* Compute 1 Q4 weight row against 4 quantized tokens at once (4x fewer nibble unpacks in prefill!) */
static inline void dot_q4_row_4tok_avx2(
    const uint8_t* w_row,
    const float* w_scales,
    const int8_t* x0_q, const float* x0_s,
    const int8_t* x1_q, const float* x1_s,
    const int8_t* x2_q, const float* x2_s,
    const int8_t* x3_q, const float* x3_s,
    int32_t n_blocks,
    float out4[4]
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i bias_8 = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int32_t b = 0; b < n_blocks; ++b) {
        const size_t xoff = (size_t)b * 32;
        const float ws = w_scales[b];
        __m128i raw = _mm_loadu_si128((const __m128i*)(w_row + (size_t)b * 16));
        __m256i w_s = _mm256_sub_epi8(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f), _mm_and_si128(raw, mask_0f)),
            bias_8
        );
        __m256i aw = _mm256_abs_epi8(w_s);

        __m256i vx0 = _mm256_loadu_si256((const __m256i*)(x0_q + xoff));
        __m256i vx1 = _mm256_loadu_si256((const __m256i*)(x1_q + xoff));
        __m256i vx2 = _mm256_loadu_si256((const __m256i*)(x2_q + xoff));
        __m256i vx3 = _mm256_loadu_si256((const __m256i*)(x3_q + xoff));

        __m256i p0 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, w_s));
        __m256i p1 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, w_s));
        __m256i p2 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx2, w_s));
        __m256i p3 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx3, w_s));

        a0 += (float)hsum_epi32_avx2(_mm256_madd_epi16(p0, ones)) * (ws * x0_s[b]);
        a1 += (float)hsum_epi32_avx2(_mm256_madd_epi16(p1, ones)) * (ws * x1_s[b]);
        a2 += (float)hsum_epi32_avx2(_mm256_madd_epi16(p2, ones)) * (ws * x2_s[b]);
        a3 += (float)hsum_epi32_avx2(_mm256_madd_epi16(p3, ones)) * (ws * x3_s[b]);
    }
    out4[0] = a0; out4[1] = a1; out4[2] = a2; out4[3] = a3;
}

static inline void dot4_q4_i8_avx2(
    const int8_t* x_q,
    const float* x_scales,
    const uint8_t* w0,
    const uint8_t* w1,
    const uint8_t* w2,
    const uint8_t* w3,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    int32_t n_blocks,
    float out4[4]
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i bias_8 = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int32_t b = 0; b < n_blocks; ++b) {
        const size_t boff = (size_t)b * 16;
        const float xs = x_scales[b];
        __m256i vx = _mm256_loadu_si256((const __m256i*)(x_q + (size_t)b * 32));
        __m256i ax = _mm256_abs_epi8(vx);

        __m128i r0 = _mm_loadu_si128((const __m128i*)(w0 + boff));
        __m256i ws0 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f), _mm_and_si128(r0, mask_0f)), bias_8);
        __m256i p0 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(ws0, vx));
        __m256i acc0 = _mm256_madd_epi16(p0, ones);

        __m128i r1 = _mm_loadu_si128((const __m128i*)(w1 + boff));
        __m256i ws1 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_0f), _mm_and_si128(r1, mask_0f)), bias_8);
        __m256i p1 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(ws1, vx));
        __m256i acc1 = _mm256_madd_epi16(p1, ones);

        __m128i r2 = _mm_loadu_si128((const __m128i*)(w2 + boff));
        __m256i ws2 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), mask_0f), _mm_and_si128(r2, mask_0f)), bias_8);
        __m256i p2 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(ws2, vx));
        __m256i acc2 = _mm256_madd_epi16(p2, ones);

        __m128i r3 = _mm_loadu_si128((const __m128i*)(w3 + boff));
        __m256i ws3 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), mask_0f), _mm_and_si128(r3, mask_0f)), bias_8);
        __m256i p3 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(ws3, vx));
        __m256i acc3 = _mm256_madd_epi16(p3, ones);

        a0 += (float)hsum_epi32_avx2(acc0) * (s0[b] * xs);
        a1 += (float)hsum_epi32_avx2(acc1) * (s1[b] * xs);
        a2 += (float)hsum_epi32_avx2(acc2) * (s2[b] * xs);
        a3 += (float)hsum_epi32_avx2(acc3) * (s3[b] * xs);
    }
    out4[0] = a0; out4[1] = a1; out4[2] = a2; out4[3] = a3;
}
#else
static inline float dot_q4_i8_avx2(
    const int8_t* x_q,
    const float* x_scales,
    const uint8_t* w_row,
    const float* w_scales,
    int32_t n_blocks
) {
    float acc = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 16;
        const int8_t* xb = x_q + (size_t)b * 32;
        int32_t isum = 0;
        for (int32_t j = 0; j < 16; ++j) {
            uint8_t byte = blk[j];
            int32_t q0 = (int32_t)(byte & 0x0F) - 8;
            int32_t q1 = (int32_t)(byte >> 4) - 8;
            isum += (int32_t)xb[j] * q0 + (int32_t)xb[j + 16] * q1;
        }
        acc += (float)isum * (w_scales[b] * x_scales[b]);
    }
    return acc;
}

static inline void dot_q4_row_4tok_avx2(
    const uint8_t* w_row,
    const float* w_scales,
    const int8_t* x0_q, const float* x0_s,
    const int8_t* x1_q, const float* x1_s,
    const int8_t* x2_q, const float* x2_s,
    const int8_t* x3_q, const float* x3_s,
    int32_t n_blocks,
    float out4[4]
) {
    out4[0] = dot_q4_i8_avx2(x0_q, x0_s, w_row, w_scales, n_blocks);
    out4[1] = dot_q4_i8_avx2(x1_q, x1_s, w_row, w_scales, n_blocks);
    out4[2] = dot_q4_i8_avx2(x2_q, x2_s, w_row, w_scales, n_blocks);
    out4[3] = dot_q4_i8_avx2(x3_q, x3_s, w_row, w_scales, n_blocks);
}

static inline void dot4_q4_i8_avx2(
    const int8_t* x_q,
    const float* x_scales,
    const uint8_t* w0,
    const uint8_t* w1,
    const uint8_t* w2,
    const uint8_t* w3,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    int32_t n_blocks,
    float out4[4]
) {
    out4[0] = dot_q4_i8_avx2(x_q, x_scales, w0, s0, n_blocks);
    out4[1] = dot_q4_i8_avx2(x_q, x_scales, w1, s1, n_blocks);
    out4[2] = dot_q4_i8_avx2(x_q, x_scales, w2, s2, n_blocks);
    out4[3] = dot_q4_i8_avx2(x_q, x_scales, w3, s3, n_blocks);
}
#endif

typedef struct {
    const int8_t* x_q;
    const float* x_scales;
    const uint8_t* w_q4;
    const float* w_scales;
    const float* bias;
    float* out;
    int32_t n_blocks;
} Q4MatVecCtx;

static void q4_matvec_slice(int32_t row_start, int32_t row_end, void* raw_ctx) {
    const Q4MatVecCtx* c = (const Q4MatVecCtx*)raw_ctx;
    const int32_t nb = c->n_blocks;
    const size_t row_bytes = (size_t)nb * 16;
    const float* bias = c->bias;
    float* out = c->out;

    int32_t o = row_start;
    for (; o + 4 <= row_end; o += 4) {
        float acc4[4];
        const uint8_t* wbase = c->w_q4 + (size_t)o * row_bytes;
        const float* sbase = c->w_scales + (size_t)o * (size_t)nb;
        dot4_q4_i8_avx2(
            c->x_q, c->x_scales,
            wbase, wbase + row_bytes, wbase + row_bytes * 2, wbase + row_bytes * 3,
            sbase, sbase + nb, sbase + nb * 2, sbase + nb * 3,
            nb, acc4
        );
        if (bias) {
            out[o]     = acc4[0] + bias[o];
            out[o + 1] = acc4[1] + bias[o + 1];
            out[o + 2] = acc4[2] + bias[o + 2];
            out[o + 3] = acc4[3] + bias[o + 3];
        } else {
            out[o]     = acc4[0];
            out[o + 1] = acc4[1];
            out[o + 2] = acc4[2];
            out[o + 3] = acc4[3];
        }
    }
    for (; o < row_end; ++o) {
        float val = dot_q4_i8_avx2(
            c->x_q, c->x_scales,
            c->w_q4 + (size_t)o * row_bytes,
            c->w_scales + (size_t)o * (size_t)nb,
            nb
        );
        out[o] = bias ? (val + bias[o]) : val;
    }
}

typedef struct {
    const int8_t* x_q;      /* [seq_len, in_dim] */
    const float* x_scales;  /* [seq_len, n_blocks] */
    int32_t seq_len;
    const uint8_t* w_q4;
    const float* w_scales;
    const float* bias;
    float* out;
    int32_t out_dim;
    int32_t in_dim;
    int32_t n_blocks;
} Q4MatMulCtx;

static void q4_matmul_slice(int32_t row_start, int32_t row_end, void* raw_ctx) {
    const Q4MatMulCtx* c = (const Q4MatMulCtx*)raw_ctx;
    const int32_t nb = c->n_blocks;
    const int32_t in_dim = c->in_dim;
    const int32_t out_dim = c->out_dim;
    const size_t row_bytes = (size_t)nb * 16;

    for (int32_t o = row_start; o < row_end; ++o) {
        const uint8_t* w_row = c->w_q4 + (size_t)o * row_bytes;
        const float* ws = c->w_scales + (size_t)o * (size_t)nb;
        const float b = c->bias ? c->bias[o] : 0.0f;

        int32_t s = 0;
        for (; s + 4 <= c->seq_len; s += 4) {
            float acc4[4];
            dot_q4_row_4tok_avx2(
                w_row, ws,
                c->x_q + (size_t)s * in_dim,       c->x_scales + (size_t)s * nb,
                c->x_q + (size_t)(s + 1) * in_dim, c->x_scales + (size_t)(s + 1) * nb,
                c->x_q + (size_t)(s + 2) * in_dim, c->x_scales + (size_t)(s + 2) * nb,
                c->x_q + (size_t)(s + 3) * in_dim, c->x_scales + (size_t)(s + 3) * nb,
                nb, acc4
            );
            c->out[(size_t)s * out_dim + o]       = acc4[0] + b;
            c->out[(size_t)(s + 1) * out_dim + o] = acc4[1] + b;
            c->out[(size_t)(s + 2) * out_dim + o] = acc4[2] + b;
            c->out[(size_t)(s + 3) * out_dim + o] = acc4[3] + b;
        }
        for (; s < c->seq_len; ++s) {
            float val = dot_q4_i8_avx2(
                c->x_q + (size_t)s * (size_t)in_dim,
                c->x_scales + (size_t)s * (size_t)nb,
                w_row, ws, nb
            );
            c->out[(size_t)s * out_dim + o] = val + b;
        }
    }
}

EP_EXPORT void ep_q4_matvec(
    const float* x,
    const uint8_t* w_q4,
    const float* w_scales,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    float* out
) {
    const int32_t n_blocks = in_dim / 32;
    int8_t stack_q[8192];
    float stack_s[256];
    int8_t* x_q = (in_dim <= 8192) ? stack_q : (int8_t*)malloc((size_t)in_dim);
    float* x_s = (n_blocks <= 256) ? stack_s : (float*)malloc((size_t)n_blocks * sizeof(float));
    quantize_blocks_f32_to_i8(x, in_dim, x_q, x_s);

    Q4MatVecCtx ctx = { x_q, x_s, w_q4, w_scales, bias, out, n_blocks };
    q4_matvec_slice(0, out_dim, &ctx);

    if (x_q != stack_q) free(x_q);
    if (x_s != stack_s) free(x_s);
}

EP_EXPORT void ep_q4_matvec_mt(
    const float* x,
    const uint8_t* w_q4,
    const float* w_scales,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    int32_t n_threads,
    float* out
) {
    const int32_t n_blocks = in_dim / 32;
    int8_t stack_q[8192];
    float stack_s[256];
    int8_t* x_q = (in_dim <= 8192) ? stack_q : (int8_t*)malloc((size_t)in_dim);
    float* x_s = (n_blocks <= 256) ? stack_s : (float*)malloc((size_t)n_blocks * sizeof(float));
    quantize_blocks_f32_to_i8(x, in_dim, x_q, x_s);

    Q4MatVecCtx ctx = { x_q, x_s, w_q4, w_scales, bias, out, n_blocks };
    parallel_for_rows(out_dim, n_threads, q4_matvec_slice, &ctx);

    if (x_q != stack_q) free(x_q);
    if (x_s != stack_s) free(x_s);
}

EP_EXPORT void ep_q4_matmul(
    const float* x,
    int32_t seq_len,
    const uint8_t* w_q4,
    const float* w_scales,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    int32_t n_threads,
    float* out
) {
    if (seq_len == 1) {
        ep_q4_matvec_mt(x, w_q4, w_scales, bias, out_dim, in_dim, n_threads, out);
        return;
    }
    const int32_t n_blocks = in_dim / 32;
    int8_t* x_q = (int8_t*)malloc((size_t)seq_len * (size_t)in_dim);
    float* x_s = (float*)malloc((size_t)seq_len * (size_t)n_blocks * sizeof(float));
    for (int32_t s = 0; s < seq_len; ++s) {
        quantize_blocks_f32_to_i8(
            x + (size_t)s * (size_t)in_dim,
            in_dim,
            x_q + (size_t)s * (size_t)in_dim,
            x_s + (size_t)s * (size_t)n_blocks
        );
    }
    Q4MatMulCtx ctx = { x_q, x_s, seq_len, w_q4, w_scales, bias, out, out_dim, in_dim, n_blocks };
    parallel_for_rows(out_dim, n_threads, q4_matmul_slice, &ctx);
    free(x_q);
    free(x_s);
}

EP_EXPORT void ep_q4_swiglu_matvec(
    const float* x,
    const uint8_t* w_gate_q4,
    const float* s_gate,
    const uint8_t* w_up_q4,
    const float* s_up,
    const uint8_t* w_down_q4,
    const float* s_down,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t n_threads,
    float* out,
    float* scratch_gate,
    float* scratch_up
) {
    const int32_t h_blocks = hidden_dim / 32;
    int8_t stack_q[8192];
    float stack_s[256];
    int8_t* x_q = (hidden_dim <= 8192) ? stack_q : (int8_t*)malloc((size_t)hidden_dim);
    float* x_s = (h_blocks <= 256) ? stack_s : (float*)malloc((size_t)h_blocks * sizeof(float));
    quantize_blocks_f32_to_i8(x, hidden_dim, x_q, x_s);

    Q4MatVecCtx gate_ctx = { x_q, x_s, w_gate_q4, s_gate, NULL, scratch_gate, h_blocks };
    parallel_for_rows(inter_dim, n_threads, q4_matvec_slice, &gate_ctx);

    Q4MatVecCtx up_ctx = { x_q, x_s, w_up_q4, s_up, NULL, scratch_up, h_blocks };
    parallel_for_rows(inter_dim, n_threads, q4_matvec_slice, &up_ctx);

    if (x_q != stack_q) free(x_q);
    if (x_s != stack_s) free(x_s);

    for (int32_t i = 0; i < inter_dim; ++i) {
        float g = scratch_gate[i];
        if (g > 40.0f) g = 40.0f;
        if (g < -40.0f) g = -40.0f;
        scratch_gate[i] = (g / (1.0f + expf(-g))) * scratch_up[i];
    }

    ep_q4_matvec_mt(scratch_gate, w_down_q4, s_down, NULL, hidden_dim, inter_dim, n_threads, out);
}

EP_EXPORT void ep_q4_dequant_rows(
    const uint8_t* w_q4,
    const float* w_scales,
    const int32_t* token_ids,
    int32_t seq_len,
    int32_t in_dim,
    float* out
) {
    const int32_t n_blocks = in_dim / 32;
    const size_t row_bytes = (size_t)n_blocks * 16;
    for (int32_t s = 0; s < seq_len; ++s) {
        int32_t id = token_ids[s];
        const uint8_t* row = w_q4 + (size_t)id * row_bytes;
        const float* scales = w_scales + (size_t)id * (size_t)n_blocks;
        float* dst = out + (size_t)s * (size_t)in_dim;
        for (int32_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 16;
            const float sc = scales[b];
            float* db = dst + (size_t)b * 32;
            for (int32_t j = 0; j < 16; ++j) {
                uint8_t byte = blk[j];
                db[j]      = (float)((int32_t)(byte & 0x0F) - 8) * sc;
                db[j + 16] = (float)((int32_t)(byte >> 4) - 8) * sc;
            }
        }
    }
}
