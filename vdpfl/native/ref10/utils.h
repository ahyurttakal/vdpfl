/* Minimal stand-in for libsodium's utils.h. */
#ifndef vd_utils_H
#define vd_utils_H
#include <string.h>
static void sodium_memzero(void *const pnt, const size_t len)
{
    volatile unsigned char *p = (volatile unsigned char *) pnt;
    size_t i = 0;
    while (i < len) p[i++] = 0U;
}
static int sodium_is_zero(const unsigned char *n, const size_t nlen)
{
    size_t i;
    volatile unsigned char d = 0U;
    for (i = 0U; i < nlen; i++) d |= n[i];
    return 1 & ((d - 1) >> 8);
}
#endif
