#ifndef LINKER_LINKM_H
#define LINKER_LINKM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINKER_LINKM_TENSOR_HEADER_SIZE 128u
#define LINKER_LINKM_TENSOR_NAME_MAX 127u
#define LINKER_LINKM_MAX_ELEMENTS UINT64_C(16777216)
#define LINKER_LINKM_MAX_RANK 8u

typedef enum linker_linkm_dtype {
    LINKER_LINKM_F32 = 1,
    LINKER_LINKM_F64 = 2
} linker_linkm_dtype;

typedef struct linker_linkm_tensor_file {
    char name[LINKER_LINKM_TENSOR_NAME_MAX + 1u];
    linker_linkm_dtype dtype;
    uint16_t minor_version;
    uint8_t rank;
    uint64_t dimensions[LINKER_LINKM_MAX_RANK];
    size_t payload_size;
    uint8_t *payload;
} linker_linkm_tensor_file;

/* Encode/decode one LINKM v1 `.lmt` record in memory.
 * `tensor` passed to decode must be zero-initialized or previously cleared;
 * clear a successful decode with linker_linkm_tensor_file_clear.
 *
 * The payload is an opaque byte span containing row-major LE IEEE-754 data.
 * Encoding and decoding never cast or round F64 values through float32.
 * The returned encoding and decoded payload are allocated with malloc and
 * must be released by the caller (or linker_linkm_tensor_file_clear).
 */
int linker_linkm_tensor_encode(const char *name, linker_linkm_dtype dtype,
                               uint8_t rank, const uint64_t *dimensions,
                               const void *payload, size_t payload_size,
                               uint8_t **encoded, size_t *encoded_size,
                               char *error, size_t error_cap);
int linker_linkm_tensor_decode(const void *encoded, size_t encoded_size,
                               linker_linkm_tensor_file *tensor,
                               char *error, size_t error_cap);
void linker_linkm_tensor_file_clear(linker_linkm_tensor_file *tensor);
void linker_linkm_bytes_free(void *bytes);

#ifdef __cplusplus
}
#endif
#endif
