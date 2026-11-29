/* Minimal stand-in for libsodium's crypto_verify_32 (constant-time compare). */
#ifndef vd_crypto_verify_32_H
#define vd_crypto_verify_32_H
static int crypto_verify_32(const unsigned char *x, const unsigned char *y)
{
    unsigned int d = 0U;
    int i;
    for (i = 0; i < 32; i++) d |= x[i] ^ y[i];
    return (1 & ((d - 1) >> 8)) - 1;
}
#endif
