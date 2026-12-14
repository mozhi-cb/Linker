#ifndef LINKER_SHA256_H
#define LINKER_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct linker_sha256_ctx {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t block[64];
    size_t block_length;
} linker_sha256_ctx;

void linker_sha256_init(linker_sha256_ctx *ctx);
void linker_sha256_update(linker_sha256_ctx *ctx, const void *data, size_t length);
void linker_sha256_final(linker_sha256_ctx *ctx, uint8_t digest[32]);
void linker_sha256_digest(const void *data, size_t length, uint8_t digest[32]);

#endif
