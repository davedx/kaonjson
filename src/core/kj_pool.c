#include "kj_internal.h"

#include <pthread.h>
#include <stdatomic.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <dispatch/dispatch.h>
#elif defined(__unix__) || defined(__linux__)
#include <unistd.h>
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
#elif defined(_SC_NPROCESSORS_ONLN)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) pcores = (uint32_t)ncpu;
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
 * Straggler-Immune Lock-Free Work-Stealing Worker Pool (Apple Silicon Tuned)
 * ============================================================================
 * - Dynamic work stealing via packed 64-bit CAS cursor `(gen << 16) | task_id`:
 *   If macOS XNU delays waking a sleeping worker (e.g. P-cluster spin-up or
 *   E-core scheduling after an idle gap), the caller and already-awake P-cores
 *   steal and finish all remaining tasks immediately without waiting for the
 *   straggler worker to wake!
 * - Zero mutex convoy on wakeup: per-worker dispatch_semaphore_t with seq_cst
 *   Dekker handoff (zero lost wakeups, zero semaphore count drift).
 * - Zero sched_yield() calls (avoids macOS XNU's 10ms priority depression).
 * - 16-slot ring buffer of 128B-aligned job descriptors eliminates ABA/reuse
 *   races across consecutive dispatches.
 */

#define KJ_MAX_WORKERS 16
#define KJ_JOB_RING    16u
#define KJ_JOB_MASK    (KJ_JOB_RING - 1u)

typedef struct __attribute__((aligned(128))) kj_job {
    _Atomic uint64_t  cursor;      /* [63:16] = gen, [15:0] = next unclaimed task_id */
    _Atomic uint32_t  done_tasks;  /* count of completed tasks for this gen */
    uint32_t          num_tasks;
    kj_pool_task_fn   fn;
    void*             ctx;
} kj_job_t;

typedef struct __attribute__((aligned(128))) kj_worker_slot {
    _Atomic uint32_t     sleeping;
#if defined(__APPLE__)
    dispatch_semaphore_t sem;
#else
    pthread_mutex_t      mu;
    pthread_cond_t       cv;
#endif
    char*                scratch_buf;
    size_t               scratch_cap;
    kj_parser_t*         ndjson_parser;
} kj_worker_slot_t;

typedef struct kj_pool {
    struct __attribute__((aligned(128))) {
        _Atomic uint64_t gen;
    } dispatch;

    struct __attribute__((aligned(128))) {
        pthread_mutex_t  init_mu;
        pthread_mutex_t  run_mu;
        _Atomic bool     initialized;
        uint32_t         num_threads;
        pthread_t        threads[KJ_MAX_WORKERS];
    } ctrl;

    kj_job_t         jobs[KJ_JOB_RING];
    kj_worker_slot_t slots[KJ_MAX_WORKERS];
} kj_pool_t;

static kj_pool_t g_pool = {
    .ctrl = {
        .init_mu = PTHREAD_MUTEX_INITIALIZER,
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

char* kj_pool_get_scratch(uint32_t task_id, size_t min_bytes, size_t* out_cap) {
    if (task_id >= KJ_MAX_WORKERS) return NULL;
    char* b = g_pool.slots[task_id].scratch_buf;
    size_t c = g_pool.slots[task_id].scratch_cap;
    if (KJ_UNLIKELY(c < min_bytes)) {
        size_t ncap = c ? c * 2u : 65536u;
        while (ncap < min_bytes) ncap *= 2u;
        char* nb = (char*)realloc(b, ncap);
        if (!nb) return NULL;
        g_pool.slots[task_id].scratch_buf = nb;
        g_pool.slots[task_id].scratch_cap = ncap;
        b = nb;
        c = ncap;
    }
    if (out_cap) *out_cap = c;
    return b;
}

kj_parser_t* kj_pool_get_parser(uint32_t task_id) {
    if (task_id >= KJ_MAX_WORKERS) return NULL;
    kj_parser_t* p = g_pool.slots[task_id].ndjson_parser;
    if (KJ_UNLIKELY(!p)) {
        p = kj_parser_create();
        g_pool.slots[task_id].ndjson_parser = p;
    }
    return p;
}

KJ_INLINE void kj_steal_tasks(kj_job_t* job, uint64_t my_gen) {
    uint64_t c = atomic_load_explicit(&job->cursor, memory_order_acquire);
    if ((c >> 16) != my_gen) return;
    uint32_t nt = job->num_tasks;
    kj_pool_task_fn fn = job->fn;
    void* ctx = job->ctx;

    for (;;) {
        if ((c >> 16) != my_gen) break;
        uint32_t t = (uint32_t)(c & 0xFFFFu);
        if (t >= nt) break;
        if (atomic_compare_exchange_weak_explicit(&job->cursor, &c, c + 1ULL,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            fn(ctx, t, nt);
            atomic_fetch_add_explicit(&job->done_tasks, 1u, memory_order_release);
            c = atomic_load_explicit(&job->cursor, memory_order_acquire);
        }
    }
}

static void* kj_worker_main(void* arg) {
    uint32_t id = (uint32_t)(uintptr_t)arg; /* 1 .. num_threads */
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    kj_worker_slot_t* slot = &g_pool.slots[id];
    uint64_t my_gen = 0;

    for (;;) {
        uint64_t g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_acquire);
        if (g == my_gen) {
            /* ~100-150 us spin covers Phase 1->2 transition & burst calls, then parks at 0% CPU */
            uint32_t spins = 0;
            while ((g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_acquire)) == my_gen) {
                if (++spins > 250000u) break;
                kj_cpu_pause();
            }
            if (g == my_gen) {
#if defined(__APPLE__)
                atomic_store_explicit(&slot->sleeping, 1u, memory_order_seq_cst);
                g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_seq_cst);
                if (g == my_gen) {
                    dispatch_semaphore_wait(slot->sem, DISPATCH_TIME_FOREVER);
                    g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_acquire);
                } else {
                    if (atomic_exchange_explicit(&slot->sleeping, 0u, memory_order_seq_cst) == 0u) {
                        dispatch_semaphore_wait(slot->sem, DISPATCH_TIME_FOREVER);
                    }
                }
#else
                pthread_mutex_lock(&slot->mu);
                atomic_store_explicit(&slot->sleeping, 1u, memory_order_seq_cst);
                while ((g = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_seq_cst)) == my_gen) {
                    pthread_cond_wait(&slot->cv, &slot->mu);
                }
                atomic_store_explicit(&slot->sleeping, 0u, memory_order_relaxed);
                pthread_mutex_unlock(&slot->mu);
#endif
            }
        }
        my_gen = g;
        kj_steal_tasks(&g_pool.jobs[my_gen & KJ_JOB_MASK], my_gen);
    }
    return NULL;
}

static void kj_pool_ensure_init(void) {
    if (KJ_LIKELY(atomic_load_explicit(&g_pool.ctrl.initialized, memory_order_acquire))) return;
    pthread_mutex_lock(&g_pool.ctrl.init_mu);
    if (!atomic_load_explicit(&g_pool.ctrl.initialized, memory_order_relaxed)) {
        uint32_t pcores = kj_detect_pcores();
        uint32_t bg = (pcores > 1) ? (pcores - 1) : 0;
        if (bg > KJ_MAX_WORKERS - 1) bg = KJ_MAX_WORKERS - 1;
        g_pool.ctrl.num_threads = bg;
        atomic_store_explicit(&g_pool.dispatch.gen, 0, memory_order_relaxed);
        for (uint32_t i = 0; i < KJ_JOB_RING; i++) {
            atomic_store_explicit(&g_pool.jobs[i].cursor, 0, memory_order_relaxed);
            atomic_store_explicit(&g_pool.jobs[i].done_tasks, 0, memory_order_relaxed);
        }
        for (uint32_t i = 0; i < KJ_MAX_WORKERS; i++) {
            atomic_store_explicit(&g_pool.slots[i].sleeping, 0, memory_order_relaxed);
#if defined(__APPLE__)
            g_pool.slots[i].sem = (i > 0 && i <= bg) ? dispatch_semaphore_create(0) : NULL;
#else
            pthread_mutex_init(&g_pool.slots[i].mu, NULL);
            pthread_cond_init(&g_pool.slots[i].cv, NULL);
#endif
        }
        pthread_attr_t attr;
        pthread_attr_init(&attr);
#if defined(__APPLE__)
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        for (uint32_t i = 0; i < bg; i++) {
            pthread_create(&g_pool.ctrl.threads[i], &attr, kj_worker_main, (void*)(uintptr_t)(i + 1));
            pthread_detach(g_pool.ctrl.threads[i]);
        }
        pthread_attr_destroy(&attr);
        atomic_store_explicit(&g_pool.ctrl.initialized, true, memory_order_release);
    }
    pthread_mutex_unlock(&g_pool.ctrl.init_mu);
}

void kj_pool_run(uint32_t num_tasks, kj_pool_task_fn fn, void* ctx) {
    if (num_tasks <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    kj_pool_ensure_init();
    uint32_t max_w = g_pool.ctrl.num_threads + 1;
    if (num_tasks > KJ_MAX_WORKERS) num_tasks = KJ_MAX_WORKERS;
    if (max_w <= 1) {
        for (uint32_t t = 0; t < num_tasks; t++) fn(ctx, t, num_tasks);
        return;
    }

    pthread_mutex_lock(&g_pool.ctrl.run_mu);

    uint64_t next_gen = atomic_load_explicit(&g_pool.dispatch.gen, memory_order_relaxed) + 1ULL;
    kj_job_t* job = &g_pool.jobs[next_gen & KJ_JOB_MASK];

    /* Publish job descriptor before advancing cursor & dispatch.gen */
    job->fn        = fn;
    job->ctx       = ctx;
    job->num_tasks = num_tasks;
    atomic_store_explicit(&job->done_tasks, 0u, memory_order_relaxed);
    atomic_store_explicit(&job->cursor, (next_gen << 16), memory_order_release);

    /* seq_cst pairs with worker's seq_cst store(sleeping=1) + load(gen) */
    atomic_store_explicit(&g_pool.dispatch.gen, next_gen, memory_order_seq_cst);

    uint32_t wake_n = (num_tasks < max_w) ? num_tasks : max_w;
    for (uint32_t i = 1; i < wake_n; i++) {
        if (KJ_UNLIKELY(atomic_load_explicit(&g_pool.slots[i].sleeping, memory_order_seq_cst) != 0u)) {
#if defined(__APPLE__)
            if (atomic_exchange_explicit(&g_pool.slots[i].sleeping, 0u, memory_order_seq_cst) == 1u) {
                dispatch_semaphore_signal(g_pool.slots[i].sem);
            }
#else
            pthread_mutex_lock(&g_pool.slots[i].mu);
            pthread_cond_signal(&g_pool.slots[i].cv);
            pthread_mutex_unlock(&g_pool.slots[i].mu);
#endif
        }
    }

    /* Caller steals and executes tasks alongside awake workers */
    kj_steal_tasks(job, next_gen);

    /* Wait ONLY for tasks already claimed by awake workers (never waits for sleeping stragglers!) */
    while (atomic_load_explicit(&job->done_tasks, memory_order_acquire) < num_tasks) {
        kj_cpu_pause();
    }

    pthread_mutex_unlock(&g_pool.ctrl.run_mu);
}
