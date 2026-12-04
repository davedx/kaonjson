#include "kj_internal.h"

#include <pthread.h>
#include <stdatomic.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <dispatch/dispatch.h>
#endif

/* ============================================================================
 * Apple Silicon Performance Core Detection (Portable Across All M & A Chips)
 * ============================================================================ */

uint32_t kj_detect_pcores(void) {
    static _Atomic uint32_t cached = 0;
    uint32_t v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v != 0) return v;

    uint32_t pcores = 1;
#if defined(__APPLE__)
    int val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &val, &sz, NULL, 0) == 0 && val > 0) {
        pcores = (uint32_t)val;
    } else if (sysctlbyname("hw.physicalcpu", &val, &sz, NULL, 0) == 0 && val > 0) {
        pcores = (uint32_t)val;
    }
#endif
    if (pcores < 1) pcores = 1;
    if (pcores > 16) pcores = 16;
    atomic_store_explicit(&cached, pcores, memory_order_relaxed);
    return pcores;
}

uint32_t kj_hw_pcore_count(void) {
    return kj_detect_pcores();
}

const char* kj_arch_name(void) {
#if KJ_ARCH_ARM64
    return "arm64-neon-pmull";
#else
    return "scalar";
#endif
}

/* ============================================================================
 * 128-Byte Cache-Line-Isolated Low-Latency Worker Pool (Apple Silicon Tuned)
 * ============================================================================
 * - Separate 128B cache lines for dispatch generation vs per-worker completion
 *   flags (ZERO atomic fetch_add contention, ZERO false sharing!).
 * - ~2ms adaptive spin-before-sleep window prevents sleep-thrashing between
 *   back-to-back calls while dropping to 0% CPU when truly idle.
 */

#define KJ_MAX_WORKERS 16

typedef struct __attribute__((aligned(128))) kj_worker_slot {
    _Atomic uint64_t done_gen;
    char*            scratch_buf;
    size_t           scratch_cap;
    kj_parser_t*     ndjson_parser;
} kj_worker_slot_t;

typedef struct kj_pool {
    /* Dispatch cache line (read-only by workers during execution) */
    struct __attribute__((aligned(128))) {
        _Atomic uint64_t gen;
        _Atomic uint32_t active_workers;
        kj_pool_task_fn  fn;
        void*            ctx;
    } dispatch;

    /* Sleep coordination cache line */
    struct __attribute__((aligned(128))) {
        pthread_mutex_t  mu;
        pthread_cond_t   cv;
        _Atomic uint32_t sleeping_count;
        bool             initialized;
        uint32_t         num_threads;
        pthread_t        threads[KJ_MAX_WORKERS];
        pthread_mutex_t  run_mu;
    } ctrl;

    /* Per-worker isolated 128B cache lines (completion flag + scratchpad) */
    kj_worker_slot_t slots[KJ_MAX_WORKERS];
} kj_pool_t;

static kj_pool_t g_pool = {
    .ctrl = {
        .mu = PTHREAD_MUTEX_INITIALIZER,
        .cv = PTHREAD_COND_INITIALIZER,
        .run_mu = PTHREAD_MUTEX_INITIALIZER,
        .initialized = false,
        .num_threads = 0,
    }
};

KJ_INLINE void kj_cpu_pause(void) {
#if KJ_ARCH_ARM64
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

char* kj_pool_get_scratch(uint32_t worker_id, size_t min_bytes, size_t* out_cap) {
    if (worker_id >= KJ_MAX_WORKERS) return NULL;
    char* b = g_pool.slots[worker_id].scratch_buf;
    size_t c = g_pool.slots[worker_id].scratch_cap;
    if (KJ_UNLIKELY(c < min_bytes)) {
        size_t ncap = c ? c * 2u : 65536u;
        while (ncap < min_bytes) ncap *= 2u;
        char* nb = (char*)realloc(b, ncap);
        if (!nb) return NULL;
        g_pool.slots[worker_id].scratch_buf = nb;
        g_pool.slots[worker_id].scratch_cap = ncap;
        b = nb;
        c = ncap;
    }
    if (out_cap) *out_cap = c;
    return b;
}

kj_parser_t* kj_pool_get_parser(uint32_t worker_id) {
    if (worker_id >= KJ_MAX_WORKERS) return NULL;
    kj_parser_t* p = g_pool.slots[worker_id].ndjson_parser;
    if (KJ_UNLIKELY(!p)) {
        p = kj_parser_create();
        g_pool.slots[worker_id].ndjson_parser = p;
    }
    return p;
}

static void* kj_worker_main(void* arg) {
    uint32_t id = (uint32_t)(uintptr_t)arg; /* 1 .. num_threads */
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    uint64_t my_gen = 0;

    for (;;) {
        uint64_t g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_acquire);
        if (g == my_gen) {
            /* ~1.5-2ms low-latency spin window (no condvar thrash under burst load!) */
            uint32_t spins = 0;
            while ((g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_acquire)) == my_gen) {
                if (++spins > 2500000u) break;
                kj_cpu_pause();
            }
            if (g == my_gen) {
                pthread_mutex_lock(&g_pool.ctrl.mu);
                atomic_fetch_add_explicit(&g_pool.ctrl.sleeping_count, 1, memory_order_acq_rel);
                while ((g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_acquire)) == my_gen) {
                    pthread_cond_wait(&g_pool.ctrl.cv, &g_pool.ctrl.mu);
                }
                atomic_fetch_sub_explicit(&g_pool.ctrl.sleeping_count, 1, memory_order_acq_rel);
                pthread_mutex_unlock(&g_pool.ctrl.mu);
            }
        }
        my_gen = g;
        uint32_t n = atomic_load_explicit(&g_pool.dispatch.active_workers, memory_order_relaxed);
        if (id < n) {
            g_pool.dispatch.fn(g_pool.dispatch.ctx, id, n);
            atomic_store_explicit(&g_pool.slots[id].done_gen, my_gen, memory_order_release);
        }
    }
    return NULL;
}

static void kj_pool_ensure_init(void) {
    if (KJ_LIKELY(g_pool.ctrl.initialized)) return;
    pthread_mutex_lock(&g_pool.ctrl.mu);
    if (!g_pool.ctrl.initialized) {
        uint32_t pcores = kj_detect_pcores();
        uint32_t bg = (pcores > 1) ? (pcores - 1) : 0;
        if (bg > KJ_MAX_WORKERS - 1) bg = KJ_MAX_WORKERS - 1;
        g_pool.ctrl.num_threads = bg;
        atomic_store_explicit(&g_pool.dispatch.gen, 0, memory_order_relaxed);
        atomic_store_explicit(&g_pool.ctrl.sleeping_count, 0, memory_order_relaxed);
        for (uint32_t i = 0; i < KJ_MAX_WORKERS; i++) {
            atomic_store_explicit(&g_pool.slots[i].done_gen, 0, memory_order_relaxed);
        }
        for (uint32_t i = 0; i < bg; i++) {
            pthread_create(&g_pool.ctrl.threads[i], NULL, kj_worker_main, (void*)(uintptr_t)(i + 1));
            pthread_detach(g_pool.ctrl.threads[i]);
        }
        g_pool.ctrl.initialized = true;
    }
    pthread_mutex_unlock(&g_pool.ctrl.mu);
}

void kj_pool_run(uint32_t num_workers, kj_pool_task_fn fn, void* ctx) {
    if (num_workers <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    kj_pool_ensure_init();
    uint32_t max_w = g_pool.ctrl.num_threads + 1;
    if (num_workers > max_w) num_workers = max_w;
    if (num_workers <= 1) {
        fn(ctx, 0, 1);
        return;
    }

    pthread_mutex_lock(&g_pool.ctrl.run_mu);
    g_pool.dispatch.fn  = fn;
    g_pool.dispatch.ctx = ctx;
    atomic_store_explicit(&g_pool.dispatch.active_workers, num_workers, memory_order_relaxed);

    uint64_t next_gen = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_relaxed) + 1ULL;
    atomic_store_explicit(&g_pool.dispatch.gen, next_gen, memory_order_release);

    if (KJ_UNLIKELY(atomic_load_explicit(&g_pool.ctrl.sleeping_count, memory_order_acquire) > 0)) {
        pthread_mutex_lock(&g_pool.ctrl.mu);
        pthread_cond_broadcast(&g_pool.ctrl.cv);
        pthread_mutex_unlock(&g_pool.ctrl.mu);
    }

    /* Caller executes worker 0 directly */
    fn(ctx, 0, num_workers);

    /* Wait on per-worker isolated 128B done_gen flags (ZERO atomic write contention!) */
    for (uint32_t i = 1; i < num_workers; i++) {
        while (atomic_load_explicit(&g_pool.slots[i].done_gen, memory_order_acquire) < next_gen) {
            kj_cpu_pause();
        }
    }
    pthread_mutex_unlock(&g_pool.ctrl.run_mu);
}
