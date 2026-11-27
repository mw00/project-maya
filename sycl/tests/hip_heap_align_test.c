// The test of hip_heap_align.c, run with that library loaded: LD_PRELOAD=<dir>/hip_heap_align.so <this program>
// It checks what a program may count on from its allocator: every block on a 32-byte boundary (or the one asked
// for), what was written stays written through growth and shrinking, the size asked for is usable, blocks freed and
// taken again keep their content, and memory the C library hands out itself goes back to it. The sizes and
// alignments of the requests a compiler could decide itself (an invalid one above all) are read through volatile
// values, so that every request below reaches the library. Exit code 0 when all hold, 1 with the first failure on
// stdout.
#define _GNU_SOURCE
#include <errno.h>
#include <malloc.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FAIL(...)                                                                                                                   \
    do {                                                                                                                           \
        printf("hip heap align: ");                                                                                                \
        printf(__VA_ARGS__);                                                                                                       \
        return 1;                                                                                                                  \
    } while (0)

static volatile size_t asked;

static int off_boundary(const void *ptr, size_t alignment) {
    return (uintptr_t)ptr % alignment != 0;
}

static unsigned char pattern(size_t i) {
    return (unsigned char)(i * 131 + 17);
}

int main(void) {
    void *blocks[64];
    void *p, *q, *r;
    char *text, *line = NULL, first[64];
    FILE *stream;
    size_t n = 0, i, size, read, four_thousand = 4096, one_twenty_eight = 128, sixty_four = 64, ninety_six = 96;
    volatile size_t three = 3, eight = 8, five_thousand = 5000, three_hundred = 300, a_hundred_thousand = 100000,
                   seventy_thousand = 70000, sixteen_mib = 16UL * 1024 * 1024, nothing = 0, huge = SIZE_MAX;
    long page = sysconf(_SC_PAGESIZE);

    for (size = 0; size < 400; size++) {
        p = malloc(size);
        if (p == NULL && size != 0) FAIL("malloc(%zu) gave nothing\n", size);
        if (p != NULL && off_boundary(p, 32)) FAIL("malloc(%zu) gave %p, off a 32-byte boundary\n", size, p);
        if (p != NULL && malloc_usable_size(p) < size) FAIL("malloc(%zu) has %zu usable\n", size, malloc_usable_size(p));
        free(p);
        p = calloc(size, 3);
        if (off_boundary(p, 32)) FAIL("calloc(%zu, 3) gave %p, off a 32-byte boundary\n", size, p);
        for (i = 0; i < size * 3; i++) {
            if (((unsigned char *)p)[i] != 0) FAIL("calloc(%zu, 3) is not empty at %zu\n", size, i);
        }
        free(p);
    }
    for (i = 0; i < 64; i++) {
        blocks[i] = malloc(1 + i * 37);
        if (off_boundary(blocks[i], 32)) FAIL("malloc(1 + %zu * 37) gave %p, off a 32-byte boundary\n", i, blocks[i]);
        memset(blocks[i], pattern(i), 1 + i * 37);
    }
    for (i = 0; i < 64; i += 2) {
        free(blocks[i]);
    }
    for (i = 1; i < 64; i += 2) {
        if (((unsigned char *)blocks[i])[i * 37] != pattern(i)) FAIL("block %zu lost its content\n", i);
        free(blocks[i]);
    }
    p = malloc(1000);
    memset(p, 42, 1000);
    q = realloc(p, a_hundred_thousand);
    if (off_boundary(q, 32)) FAIL("realloc gave %p, off a 32-byte boundary\n", q);
    for (i = 0; i < 1000; i++) {
        if (((unsigned char *)q)[i] != 42) FAIL("realloc lost the content at %zu\n", i);
    }
    r = realloc(q, 10);
    if (off_boundary(r, 32) || ((unsigned char *)r)[9] != 42) FAIL("a shrinking realloc gave %p\n", r);
    free(r);
    p = realloc(NULL, 40);
    if (off_boundary(p, 32)) FAIL("realloc(NULL, 40) gave %p\n", p);
    q = realloc(p, nothing);
    free(q);

    p = aligned_alloc(four_thousand, five_thousand);
    if (off_boundary(p, 4096)) FAIL("aligned_alloc(4096, 5000) gave %p\n", p);
    memset(p, 1, 5000);
    free(p);
    p = memalign(one_twenty_eight, three_hundred);
    if (off_boundary(p, 128)) FAIL("memalign(128, 300) gave %p\n", p);
    free(p);
    p = valloc(77);
    if (off_boundary(p, page)) FAIL("valloc(77) gave %p\n", p);
    free(p);
    p = pvalloc(77);
    if (off_boundary(p, page) || malloc_usable_size(p) < (size_t)page) FAIL("pvalloc(77) gave %p\n", p);
    free(p);
    if (posix_memalign(&p, eight, sixty_four) != 0 || off_boundary(p, 32)) FAIL("posix_memalign(8, 64) gave %p\n", p);
    free(p);
    if (aligned_alloc(three, sixty_four) != NULL) FAIL("aligned_alloc with an alignment of 3 gave a block\n");
    p = (void *)&page;
    if (posix_memalign(&p, three, sixty_four) != EINVAL || p != (void *)&page) {
        FAIL("posix_memalign with an alignment of 3 gave %d and %p\n", posix_memalign(&p, three, sixty_four), p);
    }

    text = strdup("a line the C library duplicates");
    if (strcmp(text, "a line the C library duplicates") != 0) FAIL("strdup gave '%s'\n", text);
    free(text);
    stream = fopen("/etc/os-release", "r");
    if (stream == NULL) FAIL("the C library could not open /etc/os-release\n");
    read = getline(&line, &n, stream);
    fclose(stream);
    if (read < 2) FAIL("getline read %zu bytes\n", read);
    if (malloc_usable_size(line) < read) {
        FAIL("the C library's line has %zu usable after reading %zu\n", malloc_usable_size(line), read);
    }
    memcpy(first, line, read < sizeof(first) ? read : sizeof(first));
    text = realloc(line, a_hundred_thousand);
    if (text == NULL || memcmp(text, first, read < sizeof(first) ? read : sizeof(first)) != 0) {
        FAIL("the C library's line lost its content when grown\n");
    }
    free(text);
    p = aligned_alloc(four_thousand, five_thousand);
    q = realloc(p, a_hundred_thousand);
    if (off_boundary(q, 4096) || malloc_usable_size(q) < a_hundred_thousand) {
        FAIL("an aligned block grown gave %p with %zu usable\n", q, malloc_usable_size(q));
    }
    free(q);
    text = realpath("/tmp", NULL);
    if (text == NULL) FAIL("realpath gave nothing\n");
    free(text);
    if (asprintf(&text, "%s", "made by asprintf") < 0) FAIL("asprintf failed\n");
    free(text);

    p = malloc(seventy_thousand);
    free_sized(p, seventy_thousand);
    p = aligned_alloc(one_twenty_eight, ninety_six);
    free_aligned_sized(p, ninety_six, one_twenty_eight);
    p = malloc(sixteen_mib);
    if (off_boundary(p, 32)) FAIL("malloc(16 MiB) gave %p, off a 32-byte boundary\n", p);
    free(p);
    asked = 5;
    p = malloc(asked);
    q = malloc(huge);
    if (p == NULL || q != NULL) FAIL("malloc(5) gave %p and malloc(SIZE_MAX) gave %p\n", p, q);
    printf("hip heap align: ok\n");
    return 0;
}
