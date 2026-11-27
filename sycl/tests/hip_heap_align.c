// Every block a program allocates, 32 bytes aligned: LD_PRELOAD=<dir>/hip_heap_align.so <program ...>
// Why: ROCm's HIP runtime (ROCm 10.1, libamdhip64.so.7) stores into the structure of a stream with 32-byte aligned
// instructions (vmovdqa %ymm) although it holds that structure in a block of the C library's allocator, which is 16
// bytes aligned. On a block that is not 32 bytes aligned as well the store raises a general-protection fault: maya's
// HIP build died there at its first call into the runtime (SIGSEGV, si_code SI_KERNEL, 2026-11-27), and which blocks
// get which boundary follows from the sizes of everything allocated before, maya's own arguments among them. The C
// library has no setting for 32 bytes.
// How: a block is the end of a larger block taken from the C library's own allocator (under its inner names), placed
// on a 32-byte boundary or on the boundary asked for, with four words in front of it: the C library's address, the
// size asked for, the boundary, a mark. The block behaves as the C library's would otherwise: it is empty when asked
// for empty, its usable size is what the larger block leaves, and grown it keeps its address whenever the C library
// grows the larger block where it lies. A pointer without the mark came from inside the C library (strdup, getline,
// realpath) and goes back to the C library as it is. Not provided for: a block of this library handed to a C library
// function that frees or grows it inside the library.
// glm_agreement.py builds this file into its output directory (cc -shared -fPIC -O2) and loads it before the
// reference engine; hip_heap_align_test.c exercises every function below.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <malloc.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#define ALIGNMENT ((uintptr_t)32)
#define WORDS 4
#define MARK (UINTPTR_MAX - 0x5afe)

typedef size_t (*usable_size_of)(void *);

extern void *__libc_malloc(size_t size);
extern void __libc_free(void *ptr);
extern void *__libc_realloc(void *ptr, size_t size);

/* The C library exports no inner name for the usable size (2.44), and the public one is this library's now: the
 * C library's own is looked up once, behind this one. */
static size_t library_usable_size(void *ptr) {
    static usable_size_of usable;
    if (usable == NULL) {
        *(void **)&usable = dlsym(RTLD_NEXT, "malloc_usable_size");
    }
    return usable != NULL ? usable(ptr) : 0;
}

static uintptr_t is_marked(const void *ptr) {
    return ((const uintptr_t *)ptr)[-1] == MARK;
}

static void *place(uintptr_t raw, size_t size, uintptr_t alignment) {
    uintptr_t user = (raw + WORDS * sizeof(uintptr_t) + alignment - 1) & ~(alignment - 1);
    ((uintptr_t *)user)[-4] = raw;
    ((uintptr_t *)user)[-3] = size;
    ((uintptr_t *)user)[-2] = alignment;
    ((uintptr_t *)user)[-1] = MARK;
    return (void *)user;
}

static void *take(size_t size, uintptr_t alignment) {
    uintptr_t raw;
    if (size > SIZE_MAX - alignment - WORDS * sizeof(uintptr_t)) {
        errno = ENOMEM;
        return NULL;
    }
    raw = (uintptr_t)__libc_malloc(size + alignment + WORDS * sizeof(uintptr_t));
    return raw == 0 ? NULL : place(raw, size, alignment);
}

static uintptr_t at_least(uintptr_t alignment) {
    return alignment < ALIGNMENT ? ALIGNMENT : alignment;
}

static uintptr_t is_power_of_two(uintptr_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

void *malloc(size_t size) {
    return take(size, ALIGNMENT);
}

void *calloc(size_t count, size_t size) {
    size_t total;
    void *ptr;
    if (count != 0 && size > SIZE_MAX / count) {
        errno = ENOMEM;
        return NULL;
    }
    total = count * size;
    ptr = take(total, ALIGNMENT);
    if (ptr != NULL) {
        memset(ptr, 0, total);
    }
    return ptr;
}

void free(void *ptr) {
    if (ptr != NULL) {
        __libc_free(is_marked(ptr) ? (void *)((uintptr_t *)ptr)[-4] : ptr);
    }
}

void *realloc(void *ptr, size_t size) {
    uintptr_t own = ptr != NULL && is_marked(ptr), raw, alignment, now, user, kept;
    size_t old, total;
    void *fresh;
    if (ptr == NULL) {
        return take(size, ALIGNMENT);
    }
    raw = own ? ((uintptr_t *)ptr)[-4] : (uintptr_t)ptr;
    if (size == 0) {
        return __libc_realloc((void *)raw, 0);
    }
    if (!own) {
        return __libc_realloc(ptr, size);
    }
    old = ((uintptr_t *)ptr)[-3];
    kept = old < size ? old : size;
    alignment = ((uintptr_t *)ptr)[-2];
    if (size > SIZE_MAX - alignment - WORDS * sizeof(uintptr_t)) {
        errno = ENOMEM;
        return NULL;
    }
    total = size + alignment + WORDS * sizeof(uintptr_t);
    fresh = __libc_realloc((void *)raw, total);
    if (fresh == NULL) {
        return NULL;
    }
    now = (uintptr_t)fresh + ((uintptr_t)ptr - raw);
    user = ((uintptr_t)fresh + WORDS * sizeof(uintptr_t) + alignment - 1) & ~(alignment - 1);
    if (now != user) {
        memmove((void *)user, (void *)now, kept);
    }
    return place((uintptr_t)fresh, size, alignment);
}

size_t malloc_usable_size(void *ptr) {
    uintptr_t raw;
    if (ptr == NULL) {
        return 0;
    }
    if (!is_marked(ptr)) {
        return library_usable_size(ptr);
    }
    raw = ((uintptr_t *)ptr)[-4];
    return library_usable_size((void *)raw) - ((uintptr_t)ptr - raw);
}

void *aligned_alloc(size_t alignment, size_t size) {
    if (!is_power_of_two(alignment)) {
        errno = EINVAL;
        return NULL;
    }
    return take(size, at_least(alignment));
}

void *memalign(size_t alignment, size_t size) {
    return aligned_alloc(alignment, size);
}

int posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (!is_power_of_two(alignment) || alignment % sizeof(void *) != 0) {
        return EINVAL;
    }
    *memptr = take(size, at_least(alignment));
    return *memptr == NULL ? ENOMEM : 0;
}

void *valloc(size_t size) {
    return take(size, (uintptr_t)sysconf(_SC_PAGESIZE));
}

void *pvalloc(size_t size) {
    uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    if (size > SIZE_MAX - page) {
        errno = ENOMEM;
        return NULL;
    }
    return take((size + page - 1) & ~(page - 1), page);
}

void free_sized(void *ptr, size_t size) {
    (void)size;
    free(ptr);
}

void free_aligned_sized(void *ptr, size_t size, size_t alignment) {
    (void)size;
    (void)alignment;
    free(ptr);
}
