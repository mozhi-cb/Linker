#include "linker_sha256.h"

#include <string.h>

static const uint32_t round_constants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotate_right(uint32_t value, unsigned int count) {
    return (value >> count) | (value << (32u - count));
}

static uint32_t read_be32(const uint8_t *bytes) {
    return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
}

static void write_be32(uint8_t *bytes, uint32_t value) {
    bytes[0] = (uint8_t)(value >> 24);
    bytes[1] = (uint8_t)(value >> 16);
    bytes[2] = (uint8_t)(value >> 8);
    bytes[3] = (uint8_t)value;
}

static void write_be64(uint8_t *bytes, uint64_t value) {
    for (size_t i = 0; i < 8; ++i)
        bytes[i] = (uint8_t)(value >> (56u - (unsigned int)(i * 8)));
}

static void transform(linker_sha256_ctx *ctx, const uint8_t block[64]) {
    uint32_t schedule[64];
    for (size_t i = 0; i < 16; ++i)
        schedule[i] = read_be32(block + i * 4);
    for (size_t i = 16; i < 64; ++i) {
        uint32_t x = schedule[i - 15];
        uint32_t y = schedule[i - 2];
        uint32_t small0 = rotate_right(x, 7) ^ rotate_right(x, 18) ^ (x >> 3);
        uint32_t small1 = rotate_right(y, 17) ^ rotate_right(y, 19) ^ (y >> 10);
        schedule[i] = schedule[i - 16] + small0 + schedule[i - 7] + small1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1];
    uint32_t c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (size_t i = 0; i < 64; ++i) {
        uint32_t big1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
        uint32_t choice = (e & f) ^ (~e & g);
        uint32_t temp1 = h + big1 + choice + round_constants[i] + schedule[i];
        uint32_t big0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
        uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = big0 + majority;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b;
    ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f;
    ctx->state[6] += g; ctx->state[7] += h;
}

void linker_sha256_init(linker_sha256_ctx *ctx) {
    if (!ctx)
        return;
    static const uint32_t initial[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    memcpy(ctx->state, initial, sizeof(initial));
    ctx->bit_count = 0;
    ctx->block_length = 0;
}

void linker_sha256_update(linker_sha256_ctx *ctx, const void *data, size_t length) {
    if (!ctx || (!data && length != 0))
        return;
    const uint8_t *bytes = (const uint8_t *)data;
    ctx->bit_count += (uint64_t)length * 8u;
    while (length > 0) {
        size_t available = sizeof(ctx->block) - ctx->block_length;
        size_t take = length < available ? length : available;
        memcpy(ctx->block + ctx->block_length, bytes, take);
        ctx->block_length += take;
        bytes += take;
        length -= take;
        if (ctx->block_length == sizeof(ctx->block)) {
            transform(ctx, ctx->block);
            ctx->block_length = 0;
        }
    }
}

void linker_sha256_final(linker_sha256_ctx *ctx, uint8_t digest[32]) {
    if (!ctx || !digest)
        return;
    uint64_t bit_count = ctx->bit_count;
    ctx->block[ctx->block_length++] = 0x80u;
    if (ctx->block_length > 56) {
        memset(ctx->block + ctx->block_length, 0, 64 - ctx->block_length);
        transform(ctx, ctx->block);
        ctx->block_length = 0;
    }
    memset(ctx->block + ctx->block_length, 0, 56 - ctx->block_length);
    write_be64(ctx->block + 56, bit_count);
    transform(ctx, ctx->block);
    for (size_t i = 0; i < 8; ++i)
        write_be32(digest + i * 4, ctx->state[i]);
    memset(ctx, 0, sizeof(*ctx));
}

void linker_sha256_digest(const void *data, size_t length, uint8_t digest[32]) {
    linker_sha256_ctx ctx;
    linker_sha256_init(&ctx);
    linker_sha256_update(&ctx, data, length);
    linker_sha256_final(&ctx, digest);
}
