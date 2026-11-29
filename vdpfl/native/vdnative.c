/*
 * vdnative: bulk ristretto255 and scalar operations for the vdpfl reference
 * implementation, plus a ChaCha20 stream and the exact discrete Gaussian
 * sampler of Canonne, Kamath and Steinke (NeurIPS 2020).
 *
 * Group arithmetic comes from libsodium's ref10 code (ISC license), compiled
 * into this translation unit so that its internal point representations can
 * be used without re-encoding between operations.
 *
 * Conventions
 *   - points cross the API as 32-byte ristretto255 encodings, or as opaque
 *     "p3" buffers (vd_p3_size() bytes per point) when they are reused;
 *   - scalars are 32-byte little-endian integers reduced modulo
 *     L = 2^252 + 27742317777372353535851937790883648493;
 *   - g (value generator) is set with vd_set_g(); h is the standard
 *     ristretto255 base point.  Com(v; r) = g^v h^r.
 */
#if defined(__SIZEOF_INT128__)
#define HAVE_TI_MODE 1
#endif
#define CONFIGURED 1
#include "ref10/ed25519_ref10.c"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef unsigned __int128 u128;
typedef __int128 i128;

#define EXPORT __attribute__((visibility("default")))

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

static const unsigned char SC_ONE[32] = {1};
/* L - 1 */
static const unsigned char SC_MINUS_ONE[32] = {
    0xec, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2,
    0xde, 0xf9, 0xde, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10};

static void p3_add(ge25519_p3 *r, const ge25519_p3 *p, const ge25519_p3 *q)
{
    ge25519_cached c;
    ge25519_p1p1 t;
    ge25519_p3_to_cached(&c, q);
    ge25519_add(&t, p, &c);
    ge25519_p1p1_to_p3(r, &t);
}

static void p3_sub(ge25519_p3 *r, const ge25519_p3 *p, const ge25519_p3 *q)
{
    ge25519_cached c;
    ge25519_p1p1 t;
    ge25519_p3_to_cached(&c, q);
    ge25519_sub(&t, p, &c);
    ge25519_p1p1_to_p3(r, &t);
}

static void p3_neg(ge25519_p3 *r, const ge25519_p3 *p)
{
    fe25519_neg(r->X, p->X);
    fe25519_copy(r->Y, p->Y);
    fe25519_copy(r->Z, p->Z);
    fe25519_neg(r->T, p->T);
}

static void p2_to_p3(ge25519_p3 *r, const ge25519_p2 *p)
{
    fe25519_mul(r->X, p->X, p->Z);
    fe25519_mul(r->Y, p->Y, p->Z);
    fe25519_sq(r->Z, p->Z);
    fe25519_mul(r->T, p->X, p->Y);
}

static void p3_dbl(ge25519_p3 *r, const ge25519_p3 *p)
{
    ge25519_p1p1 t;
    ge25519_p3_dbl(&t, p);
    ge25519_p1p1_to_p3(r, &t);
}

/* ------------------------------------------------------------------ */
/* fixed-base tables for g                                             */
/* ------------------------------------------------------------------ */

static ge25519_precomp G_TAB[32][8]; /* (j+1) * 256^i * g */
static ge25519_cached G_SMALL[16][16]; /* j * 16^w * g, for |v| < 2^64 */
static ge25519_p3 G_P3;
static int G_SET = 0;

EXPORT size_t vd_p3_size(void) { return sizeof(ge25519_p3); }

EXPORT int vd_set_g(const unsigned char enc[32])
{
    ge25519_p3 base, cur, acc;
    int i, j, w;
    if (ristretto255_frombytes(&G_P3, enc) != 0) return -1;
    base = G_P3;
    for (i = 0; i < 32; i++) {
        cur = base;
        for (j = 0; j < 8; j++) {
            ge25519_p3_to_precomp(&G_TAB[i][j], &cur);
            p3_add(&cur, &cur, &base);
        }
        for (j = 0; j < 8; j++) p3_dbl(&base, &base); /* base *= 256 */
    }
    base = G_P3;
    for (w = 0; w < 16; w++) {
        ge25519_p3_0(&acc);
        for (j = 0; j < 16; j++) {
            ge25519_p3_to_cached(&G_SMALL[w][j], &acc);
            p3_add(&acc, &acc, &base);
        }
        for (j = 0; j < 4; j++) p3_dbl(&base, &base); /* base *= 16 */
    }
    G_SET = 1;
    return 0;
}

/* g^a for a full scalar a (constant time), same recoding as ref10's base mult */
static void g_scalarmult(ge25519_p3 *h, const unsigned char *a)
{
    signed char e[64];
    signed char carry;
    ge25519_p1p1 r;
    ge25519_p2 s;
    ge25519_precomp t;
    int i;
    for (i = 0; i < 32; ++i) {
        e[2 * i + 0] = (a[i] >> 0) & 15;
        e[2 * i + 1] = (a[i] >> 4) & 15;
    }
    carry = 0;
    for (i = 0; i < 63; ++i) {
        e[i] += carry;
        carry = e[i] + 8;
        carry >>= 4;
        e[i] -= carry * ((signed char) 1 << 4);
    }
    e[63] += carry;
    ge25519_p3_0(h);
    for (i = 1; i < 64; i += 2) {
        ge25519_cmov8(&t, G_TAB[i / 2], e[i]);
        ge25519_madd(&r, h, &t);
        ge25519_p1p1_to_p3(h, &r);
    }
    ge25519_p3_dbl(&r, h);
    ge25519_p1p1_to_p2(&s, &r);
    ge25519_p2_dbl(&r, &s);
    ge25519_p1p1_to_p2(&s, &r);
    ge25519_p2_dbl(&r, &s);
    ge25519_p1p1_to_p2(&s, &r);
    ge25519_p2_dbl(&r, &s);
    ge25519_p1p1_to_p3(h, &r);
    for (i = 0; i < 64; i += 2) {
        ge25519_cmov8(&t, G_TAB[i / 2], e[i]);
        ge25519_madd(&r, h, &t);
        ge25519_p1p1_to_p3(h, &r);
    }
}

/* g^v for a signed 64-bit v (variable time in |v|; values are hidden by h^r) */
static void g_small(ge25519_p3 *h, int64_t v)
{
    uint64_t a = v < 0 ? (uint64_t) (-(v + 1)) + 1U : (uint64_t) v;
    ge25519_p1p1 t;
    int w;
    ge25519_p3_0(h);
    for (w = 0; w < 16 && a; w++, a >>= 4) {
        unsigned int nib = (unsigned int) (a & 15U);
        if (nib) {
            ge25519_add(&t, h, &G_SMALL[w][nib]);
            ge25519_p1p1_to_p3(h, &t);
        }
    }
    if (v < 0) p3_neg(h, h);
}

/* ------------------------------------------------------------------ */
/* encoding                                                            */
/* ------------------------------------------------------------------ */

EXPORT int vd_decode(const unsigned char *enc, size_t n, ge25519_p3 *out)
{
    long i;
    int bad = 0;
#pragma omp parallel for reduction(+ : bad) schedule(static)
    for (i = 0; i < (long) n; i++)
        if (ristretto255_frombytes(&out[i], enc + 32 * i) != 0) bad++;
    return bad;
}

EXPORT void vd_encode(const ge25519_p3 *in, size_t n, unsigned char *enc)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) ristretto255_p3_tobytes(enc + 32 * i, &in[i]);
}

EXPORT void vd_from_hash(const unsigned char h[64], unsigned char out[32])
{
    ristretto255_from_hash(out, h);
}

/* ------------------------------------------------------------------ */
/* commitments and multiplications                                     */
/* ------------------------------------------------------------------ */

/* out_i = g^{v_i} h^{r_i}, v_i signed 64-bit */
EXPORT void vd_commit_small(const int64_t *v, const unsigned char *r, size_t n, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) {
        ge25519_p3 a, b;
        g_small(&a, v[i]);
        ge25519_scalarmult_base(&b, r + 32 * i);
        p3_add(&out[i], &a, &b);
    }
}

/* out_i = g^{a_i} h^{r_i}, a_i full scalar */
EXPORT void vd_commit_scalar(const unsigned char *a, const unsigned char *r, size_t n, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) {
        ge25519_p3 x, y;
        g_scalarmult(&x, a + 32 * i);
        ge25519_scalarmult_base(&y, r + 32 * i);
        p3_add(&out[i], &x, &y);
    }
}

/* out_i = h^{s_i} */
EXPORT void vd_base_mult(const unsigned char *s, size_t n, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) ge25519_scalarmult_base(&out[i], s + 32 * i);
}

/* out_i = g^{s_i} */
EXPORT void vd_g_mult(const unsigned char *s, size_t n, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) g_scalarmult(&out[i], s + 32 * i);
}

/* out_i = a_i P_i + b_i h (variable time; used only on public data or by verifiers) */
EXPORT void vd_double_mult(const unsigned char *a, const ge25519_p3 *P, const unsigned char *b,
                           size_t n, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) {
        ge25519_p2 r;
        ge25519_double_scalarmult_vartime(&r, a + 32 * i, &P[i], b + 32 * i);
        p2_to_p3(&out[i], &r);
    }
}

/* out_i = s_i P_i (constant time) */
EXPORT void vd_scalarmult(const ge25519_p3 *P, const unsigned char *s, size_t n, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) ge25519_scalarmult(&out[i], s + 32 * i, &P[i]);
}

/* out_i = P_i + sign * Q_i, sign in {+1, -1} */
EXPORT void vd_add(const ge25519_p3 *P, const ge25519_p3 *Q, size_t n, int sign, ge25519_p3 *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) {
        if (sign >= 0) p3_add(&out[i], &P[i], &Q[i]);
        else p3_sub(&out[i], &P[i], &Q[i]);
    }
}

/* out = sum_i P_i */
EXPORT void vd_sum(const ge25519_p3 *P, size_t n, ge25519_p3 *out)
{
    size_t i;
    ge25519_p3 acc;
    ge25519_p3_0(&acc);
    for (i = 0; i < n; i++) p3_add(&acc, &acc, &P[i]);
    *out = acc;
}

/* out_j = sum_i S[j][i] P_i with S in {-1, 0, 1}, j = 0..k-1 */
EXPORT void vd_proj(const ge25519_p3 *P, size_t n, const int8_t *S, size_t k, ge25519_p3 *out)
{
    ge25519_cached *C = (ge25519_cached *) malloc(n * sizeof(ge25519_cached));
    long i, j;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) ge25519_p3_to_cached(&C[i], &P[i]);
#pragma omp parallel for schedule(dynamic)
    for (j = 0; j < (long) k; j++) {
        ge25519_p3 acc;
        ge25519_p1p1 t;
        const int8_t *row = S + (size_t) j * n;
        size_t ii;
        ge25519_p3_0(&acc);
        for (ii = 0; ii < n; ii++) {
            if (row[ii] == 1) {
                ge25519_add(&t, &acc, &C[ii]);
                ge25519_p1p1_to_p3(&acc, &t);
            } else if (row[ii] == -1) {
                ge25519_sub(&t, &acc, &C[ii]);
                ge25519_p1p1_to_p3(&acc, &t);
            }
        }
        out[j] = acc;
    }
    free(C);
}

/* Pippenger multi-scalar multiplication: out = sum_i s_i P_i, scalars below 2^nbits */
EXPORT void vd_msm(const ge25519_p3 *P, const unsigned char *s, size_t n, int nbits, ge25519_p3 *out)
{
    int c, nw, w;
    ge25519_cached *C;
    ge25519_p3 *wsum;
    long ii;
    if (n == 0) {
        ge25519_p3_0(out);
        return;
    }
    if (n < 8) c = 3;
    else {
        size_t m = n;
        c = 0;
        while (m >>= 1) c++;
        c = c - 2;
        if (c < 4) c = 4;
        if (c > 16) c = 16;
    }
    nw = (nbits + c - 1) / c;
    C = (ge25519_cached *) malloc(n * sizeof(ge25519_cached));
    wsum = (ge25519_p3 *) malloc((size_t) nw * sizeof(ge25519_p3));
#pragma omp parallel for schedule(static)
    for (ii = 0; ii < (long) n; ii++) ge25519_p3_to_cached(&C[ii], &P[ii]);
#pragma omp parallel for schedule(dynamic)
    for (w = 0; w < nw; w++) {
        size_t nb = (size_t) 1 << c, b, i;
        ge25519_p3 *bk = (ge25519_p3 *) malloc(nb * sizeof(ge25519_p3));
        ge25519_p3 run, acc;
        ge25519_p1p1 t;
        int bit0 = w * c;
        for (b = 0; b < nb; b++) ge25519_p3_0(&bk[b]);
        for (i = 0; i < n; i++) {
            const unsigned char *sc = s + 32 * i;
            uint32_t dgt = 0;
            int q;
            for (q = 0; q < c; q++) {
                int bit = bit0 + q;
                if (bit < 256) dgt |= (uint32_t) ((sc[bit >> 3] >> (bit & 7)) & 1) << q;
            }
            if (dgt) {
                ge25519_add(&t, &bk[dgt], &C[i]);
                ge25519_p1p1_to_p3(&bk[dgt], &t);
            }
        }
        ge25519_p3_0(&run);
        ge25519_p3_0(&acc);
        for (b = nb - 1; b >= 1; b--) {
            p3_add(&run, &run, &bk[b]);
            p3_add(&acc, &acc, &run);
        }
        wsum[w] = acc;
        free(bk);
    }
    {
        ge25519_p3 res;
        int q;
        ge25519_p3_0(&res);
        for (w = nw - 1; w >= 0; w--) {
            for (q = 0; q < c; q++) p3_dbl(&res, &res);
            p3_add(&res, &res, &wsum[w]);
        }
        *out = res;
    }
    free(C);
    free(wsum);
}

/* ------------------------------------------------------------------ */
/* scalars mod L                                                       */
/* ------------------------------------------------------------------ */

EXPORT void vd_sc_reduce64(const unsigned char *in, size_t n, unsigned char *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) {
        unsigned char t[64];
        memcpy(t, in + 64 * i, 64);
        sc25519_reduce(t);
        memcpy(out + 32 * i, t, 32);
    }
}

/* out = a + sign * b mod L */
EXPORT void vd_sc_add(const unsigned char *a, const unsigned char *b, size_t n, int sign, unsigned char *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++)
        sc25519_muladd(out + 32 * i, b + 32 * i, sign >= 0 ? SC_ONE : SC_MINUS_ONE, a + 32 * i);
}

/* out = sum_i a_i b_i mod L */
EXPORT void vd_sc_inner(const unsigned char *a, const unsigned char *b, size_t n, unsigned char out[32])
{
    unsigned char acc[32] = {0};
    size_t i;
    for (i = 0; i < n; i++) sc25519_muladd(acc, a + 32 * i, b + 32 * i, acc);
    memcpy(out, acc, 32);
}

/* out_i = v_i mod L for signed 64-bit v_i */
EXPORT void vd_sc_from_i64(const int64_t *v, size_t n, unsigned char *out)
{
    long i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long) n; i++) {
        unsigned char t[32] = {0};
        uint64_t a = v[i] < 0 ? (uint64_t) (-(v[i] + 1)) + 1U : (uint64_t) v[i];
        int q;
        for (q = 0; q < 8; q++) t[q] = (unsigned char) (a >> (8 * q));
        if (v[i] < 0) sc25519_muladd(out + 32 * i, t, SC_MINUS_ONE, (const unsigned char *) "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        else memcpy(out + 32 * i, t, 32);
    }
}

/* add a 256-bit little-endian number into a 6-limb accumulator */
static void acc_add(uint64_t acc[6], const unsigned char *x)
{
    unsigned __int128 carry = 0;
    int q;
    for (q = 0; q < 4; q++) {
        uint64_t limb;
        memcpy(&limb, x + 8 * q, 8);
        carry += (unsigned __int128) acc[q] + limb;
        acc[q] = (uint64_t) carry;
        carry >>= 64;
    }
    for (q = 4; q < 6; q++) {
        carry += acc[q];
        acc[q] = (uint64_t) carry;
        carry >>= 64;
    }
}

static void acc_reduce(const uint64_t acc[6], unsigned char out[32])
{
    unsigned char t[64] = {0};
    memcpy(t, acc, 48);
    sc25519_reduce(t);
    memcpy(out, t, 32);
}

/* out_j = sum_i S[j][i] r_i mod L */
EXPORT void vd_sc_proj(const unsigned char *r, size_t n, const int8_t *S, size_t k, unsigned char *out)
{
    long j;
#pragma omp parallel for schedule(dynamic)
    for (j = 0; j < (long) k; j++) {
        uint64_t pos[6] = {0}, neg[6] = {0};
        unsigned char p[32], m[32];
        const int8_t *row = S + (size_t) j * n;
        size_t i;
        for (i = 0; i < n; i++) {
            if (row[i] == 1) acc_add(pos, r + 32 * i);
            else if (row[i] == -1) acc_add(neg, r + 32 * i);
        }
        acc_reduce(pos, p);
        acc_reduce(neg, m);
        sc25519_muladd(out + 32 * j, m, SC_MINUS_ONE, p);
    }
}

/* out = sum_i S[i] v_i over the integers for int64 v (exact, i128) -> written as two int64 halves */
EXPORT void vd_i64_proj(const int64_t *v, size_t n, const int8_t *S, size_t k, int64_t *out_lo, int64_t *out_hi)
{
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < (long) k; j++) {
        i128 acc = 0;
        const int8_t *row = S + (size_t) j * n;
        size_t i;
        for (i = 0; i < n; i++) acc += (i128) row[i] * v[i];
        out_lo[j] = (int64_t) (uint64_t) ((u128) acc);
        out_hi[j] = (int64_t) (acc >> 64);
    }
}

/* ------------------------------------------------------------------ */
/* ChaCha20 stream (RFC 8439 block function), key 32 bytes, nonce 12   */
/* ------------------------------------------------------------------ */

#define ROTL32(v, c) (((v) << (c)) | ((v) >> (32 - (c))))
#define QR(a, b, c, d)                                                                  \
    a += b; d ^= a; d = ROTL32(d, 16); c += d; b ^= c; b = ROTL32(b, 12);                \
    a += b; d ^= a; d = ROTL32(d, 8);  c += d; b ^= c; b = ROTL32(b, 7);

typedef struct {
    uint32_t st[16];
    unsigned char buf[64];
    int pos;
} prg_t;

static uint32_t ld32(const unsigned char *p)
{
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static void prg_init(prg_t *g, const unsigned char key[32], const unsigned char nonce[12], uint32_t ctr)
{
    int i;
    g->st[0] = 0x61707865; g->st[1] = 0x3320646e; g->st[2] = 0x79622d32; g->st[3] = 0x6b206574;
    for (i = 0; i < 8; i++) g->st[4 + i] = ld32(key + 4 * i);
    g->st[12] = ctr;
    for (i = 0; i < 3; i++) g->st[13 + i] = ld32(nonce + 4 * i);
    g->pos = 64;
}

static void prg_block(prg_t *g)
{
    uint32_t x[16];
    int i;
    memcpy(x, g->st, sizeof x);
    for (i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8], x[12]) QR(x[1], x[5], x[9], x[13])
        QR(x[2], x[6], x[10], x[14]) QR(x[3], x[7], x[11], x[15])
        QR(x[0], x[5], x[10], x[15]) QR(x[1], x[6], x[11], x[12])
        QR(x[2], x[7], x[8], x[13]) QR(x[3], x[4], x[9], x[14])
    }
    for (i = 0; i < 16; i++) {
        uint32_t v = x[i] + g->st[i];
        g->buf[4 * i] = (unsigned char) v;
        g->buf[4 * i + 1] = (unsigned char) (v >> 8);
        g->buf[4 * i + 2] = (unsigned char) (v >> 16);
        g->buf[4 * i + 3] = (unsigned char) (v >> 24);
    }
    g->st[12]++;
    g->pos = 0;
}

static void prg_bytes(prg_t *g, unsigned char *out, size_t len)
{
    while (len) {
        size_t take;
        if (g->pos == 64) prg_block(g);
        take = 64 - (size_t) g->pos;
        if (take > len) take = len;
        memcpy(out, g->buf + g->pos, take);
        g->pos += (int) take;
        out += take;
        len -= take;
    }
}

static uint64_t prg_u64(prg_t *g)
{
    unsigned char b[8];
    uint64_t v = 0;
    int i;
    prg_bytes(g, b, 8);
    for (i = 7; i >= 0; i--) v = (v << 8) | b[i];
    return v;
}

EXPORT void vd_chacha20(const unsigned char key[32], const unsigned char nonce[12], unsigned char *out, size_t len)
{
    prg_t g;
    prg_init(&g, key, nonce, 0);
    prg_bytes(&g, out, len);
}

/* n scalars uniform below 2^252 (statistically 2^-127 close to uniform mod L) */
EXPORT void vd_prg_scalars(const unsigned char key[32], const unsigned char nonce[12], size_t n, unsigned char *out)
{
    size_t i;
    prg_t g;
    prg_init(&g, key, nonce, 0);
    prg_bytes(&g, out, 32 * n);
    for (i = 0; i < n; i++) out[32 * i + 31] &= 0x0f;
}

/* ------------------------------------------------------------------ */
/* exact discrete Gaussian (Canonne, Kamath, Steinke 2020)             */
/* ------------------------------------------------------------------ */

static int bitlen128(u128 x)
{
    int b = 0;
    while (x) {
        b++;
        x >>= 1;
    }
    return b;
}

/* uniform in [0, n), n >= 1 */
static u128 prg_below(prg_t *g, u128 n)
{
    int b = bitlen128(n - 1);
    u128 mask = (b >= 128) ? ~(u128) 0 : (((u128) 1 << b) - 1);
    if (n == 1) return 0;
    for (;;) {
        u128 r = ((u128) prg_u64(g) << 64) | prg_u64(g);
        r &= mask;
        if (r < n) return r;
    }
}

/* Bernoulli(exp(-num/den)) for 0 <= num <= den (CKS Algorithm 1, gamma <= 1) */
static int bern_exp_le1(prg_t *g, u128 num, u128 den)
{
    u128 k = 1;
    for (;;) {
        if (!(prg_below(g, den * k) < num)) break;
        k++;
    }
    return (int) (k & 1);
}

/* Bernoulli(exp(-num/den)) for num >= 0 */
static int bern_exp(prg_t *g, u128 num, u128 den)
{
    while (num > den) {
        if (!bern_exp_le1(g, 1, 1)) return 0;
        num -= den;
    }
    return bern_exp_le1(g, num, den);
}

/* discrete Laplace with scale t: P(y) ~ exp(-|y|/t) (CKS Algorithm 2, s = 1) */
static int64_t dlaplace(prg_t *g, uint64_t t)
{
    for (;;) {
        u128 u = prg_below(g, t);
        u128 v = 0, x;
        int y;
        if (!bern_exp(g, u, t)) continue;
        while (bern_exp(g, 1, 1)) v++;
        x = u + (u128) t * v;
        y = (int) prg_below(g, 2);
        if (y == 1 && x == 0) continue;
        return y ? -(int64_t) x : (int64_t) x;
    }
}

/* n samples of the discrete Gaussian with variance parameter sigma2 (integer),
 * drawn from ChaCha20(key, nonce).  Deterministic given (key, nonce). */
static void dgauss_fill(const unsigned char key[32], const unsigned char nonce[12], uint64_t sigma2,
                        size_t n, int64_t *out)
{
    prg_t g;
    uint64_t t = 1;
    size_t i;
    while ((u128) t * t <= sigma2) t++; /* t = floor(sqrt(sigma2)) + 1 */
    prg_init(&g, key, nonce, 0);
    for (i = 0; i < n; i++) {
        for (;;) {
            int64_t y = dlaplace(&g, t);
            u128 ay = (u128) (y < 0 ? -y : y);
            i128 diff = (i128) (ay * t) - (i128) sigma2;
            u128 num = (u128) (diff * diff);
            u128 den = (u128) 2 * sigma2 * (u128) t * t;
            if (bern_exp(&g, num, den)) {
                out[i] = y;
                break;
            }
        }
    }
}

EXPORT void vd_dgauss(const unsigned char key[32], const unsigned char nonce[12], uint64_t sigma2,
                      size_t n, int64_t *out)
{
    dgauss_fill(key, nonce, sigma2, n, out);
}

/* out = sum over m clients of an n-vector of discrete Gaussians each, client i drawn
 * from ChaCha20(keys[i], nonce); identical to summing vd_dgauss outputs, parallel over clients. */
EXPORT void vd_dgauss_sum(const unsigned char *keys, const unsigned char nonce[12], uint64_t sigma2,
                          size_t m, size_t n, int64_t *out)
{
    memset(out, 0, n * sizeof(int64_t));
#pragma omp parallel
    {
        int64_t *acc = (int64_t *) calloc(n, sizeof(int64_t));
        int64_t *buf = (int64_t *) malloc(n * sizeof(int64_t));
        long i;
        size_t j;
#pragma omp for schedule(dynamic)
        for (i = 0; i < (long) m; i++) {
            dgauss_fill(keys + 32 * (size_t) i, nonce, sigma2, n, buf);
            for (j = 0; j < n; j++) acc[j] += buf[j];
        }
#pragma omp critical
        for (j = 0; j < n; j++) out[j] += acc[j];
        free(acc);
        free(buf);
    }
}

EXPORT int vd_num_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
