#include "linker_linkm.h"
#include "linker_sha256.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(condition, message) do { \
    if (!(condition)) { fprintf(stderr, "FAIL: %s\n", message); ++failures; } \
} while (0)

static void put_le16(uint8_t *bytes, uint16_t value) {
    bytes[0] = (uint8_t)value;
    bytes[1] = (uint8_t)(value >> 8);
}

static void put_le32(uint8_t *bytes, uint32_t value) {
    for (size_t i = 0; i < 4; ++i)
        bytes[i] = (uint8_t)(value >> (unsigned int)(i * 8));
}

static void put_le64(uint8_t *bytes, uint64_t value) {
    for (size_t i = 0; i < 8; ++i)
        bytes[i] = (uint8_t)(value >> (unsigned int)(i * 8));
}

static int encode(const char *name, linker_linkm_dtype dtype, uint8_t rank,
                  const uint64_t *dims, const uint8_t *payload, size_t payload_size,
                  uint8_t **out, size_t *out_size) {
    char error[192] = {0};
    int ok = linker_linkm_tensor_encode(name, dtype, rank, dims, payload,
        payload_size, out, out_size, error, sizeof(error));
    if (!ok)
        fprintf(stderr, "encode failed: %s\n", error);
    return ok;
}

static int decode(const uint8_t *bytes, size_t length, linker_linkm_tensor_file *out) {
    char error[192] = {0};
    int ok = linker_linkm_tensor_decode(bytes, length, out, error, sizeof(error));
    if (!ok && error[0] == '\0')
        fprintf(stderr, "decode failed without an error message\n");
    return ok;
}

static void expect_bad(const uint8_t *bytes, size_t length, const char *message) {
    linker_linkm_tensor_file tensor;
    memset(&tensor, 0, sizeof(tensor));
    CHECK(!decode(bytes, length, &tensor), message);
    linker_linkm_tensor_file_clear(&tensor);
}

static void check_sha256(void) {
    static const char expected_empty[] =
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    static const char expected_abc[] =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    uint8_t digest[32];
    char hex[65];
    linker_sha256_digest(NULL, 0, digest);
    for (size_t i = 0; i < sizeof(digest); ++i)
        snprintf(hex + i * 2, 3, "%02x", digest[i]);
    CHECK(strcmp(hex, expected_empty) == 0, "SHA-256 empty-message test vector");

    linker_sha256_ctx ctx;
    linker_sha256_init(&ctx);
    linker_sha256_update(&ctx, "a", 1);
    linker_sha256_update(&ctx, "bc", 2);
    linker_sha256_final(&ctx, digest);
    for (size_t i = 0; i < sizeof(digest); ++i)
        snprintf(hex + i * 2, 3, "%02x", digest[i]);
    CHECK(strcmp(hex, expected_abc) == 0, "streaming SHA-256 abc test vector");

    static const char expected_multiblock[] =
        "6836cf13bac400e9105071cd6af47084dfacad4e5e302c94bfed24e013afb73e";
    uint8_t repeated[128];
    memset(repeated, 'a', sizeof(repeated));
    linker_sha256_init(&ctx);
    linker_sha256_update(&ctx, repeated, 63);
    linker_sha256_update(&ctx, repeated + 63, 65);
    linker_sha256_final(&ctx, digest);
    for (size_t i = 0; i < sizeof(digest); ++i)
        snprintf(hex + i * 2, 3, "%02x", digest[i]);
    CHECK(strcmp(hex, expected_multiblock) == 0,
          "streaming SHA-256 multi-block/padding test vector");
}

static void check_f32_round_trip(void) {
    static const uint8_t payload[] = {
        0x00, 0x00, 0x80, 0x3f, /* 1.0 */
        0x00, 0x00, 0x20, 0xc0, /* -2.5 */
        0x00, 0x00, 0x00, 0x80, /* -0.0 */
        0x00, 0x00, 0x00, 0x3f  /* 0.5 */
    };
    const uint64_t dimensions[LINKER_LINKM_MAX_RANK] = {2, 2, 0, 0, 0, 0, 0, 0};
    uint8_t *encoded = NULL;
    size_t encoded_size = 0;
    CHECK(encode("layer.weight", LINKER_LINKM_F32, 2, dimensions,
                 payload, sizeof(payload), &encoded, &encoded_size), "encode F32 tensor");
    if (!encoded)
        return;
    CHECK(encoded_size == LINKER_LINKM_TENSOR_HEADER_SIZE + strlen("layer.weight") + sizeof(payload),
          "F32 file has exact header/name/payload length");
    CHECK(memcmp(encoded, "LINKMTN\0", 8) == 0, "F32 file has LINKM tensor magic");
    CHECK(encoded[8] == 128 && encoded[9] == 0, "header size is little-endian 128");
    CHECK(encoded[14] == LINKER_LINKM_F32 && encoded[15] == 2, "dtype and rank fields");
    CHECK(encoded[32] == 2 && encoded[40] == 2, "dimensions are little-endian");

    linker_linkm_tensor_file decoded;
    memset(&decoded, 0, sizeof(decoded));
    CHECK(decode(encoded, encoded_size, &decoded), "decode F32 tensor");
    CHECK(strcmp(decoded.name, "layer.weight") == 0, "F32 tensor name round-trips");
    CHECK(decoded.dtype == LINKER_LINKM_F32 && decoded.rank == 2, "F32 dtype/rank round-trip");
    CHECK(decoded.dimensions[0] == 2 && decoded.dimensions[1] == 2 &&
          decoded.dimensions[2] == 0, "F32 shape round-trips");
    CHECK(decoded.payload_size == sizeof(payload) &&
          memcmp(decoded.payload, payload, sizeof(payload)) == 0,
          "F32 payload is preserved bit-for-bit, including negative zero");
    linker_linkm_tensor_file_clear(&decoded);
    linker_linkm_bytes_free(encoded);
}

static void check_f64_round_trip(void) {
    static const uint8_t payload[] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, /* 1.0 */
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, /* -0.0 */
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00  /* smallest subnormal */
    };
    const uint64_t dimensions[LINKER_LINKM_MAX_RANK] = {3, 0, 0, 0, 0, 0, 0, 0};
    uint8_t *encoded = NULL;
    size_t encoded_size = 0;
    CHECK(encode("double.values", LINKER_LINKM_F64, 1, dimensions,
                 payload, sizeof(payload), &encoded, &encoded_size), "encode F64 tensor");
    if (!encoded)
        return;
    linker_linkm_tensor_file decoded;
    memset(&decoded, 0, sizeof(decoded));
    CHECK(decode(encoded, encoded_size, &decoded), "decode F64 tensor");
    CHECK(decoded.dtype == LINKER_LINKM_F64 && decoded.payload_size == sizeof(payload),
          "F64 dtype and payload size round-trip");
    CHECK(memcmp(decoded.payload, payload, sizeof(payload)) == 0,
          "F64 values are preserved bit-for-bit without F32 conversion");
    linker_linkm_tensor_file_clear(&decoded);

    /* A future minor version may add optional package metadata, but the v1
       tensor header and value representation remain unchanged. */
    put_le16(encoded + 12, 9);
    memset(&decoded, 0, sizeof(decoded));
    CHECK(decode(encoded, encoded_size, &decoded), "accept additive same-major tensor minor version");
    CHECK(decoded.minor_version == 9, "report tensor minor version");
    linker_linkm_tensor_file_clear(&decoded);
    linker_linkm_bytes_free(encoded);
}

static void check_scalar(void) {
    static const uint8_t zero[] = {0, 0, 0, 0};
    uint8_t *encoded = NULL;
    size_t encoded_size = 0;
    CHECK(encode("scalar", LINKER_LINKM_F32, 0, NULL, zero, sizeof(zero),
                 &encoded, &encoded_size), "encode rank-zero scalar");
    if (!encoded)
        return;
    linker_linkm_tensor_file decoded;
    memset(&decoded, 0, sizeof(decoded));
    CHECK(decode(encoded, encoded_size, &decoded), "decode rank-zero scalar");
    CHECK(decoded.rank == 0 && decoded.dimensions[0] == 0 && decoded.payload_size == 4,
          "scalar has implicit one element and all dimensions zero");
    linker_linkm_tensor_file_clear(&decoded);
    linker_linkm_bytes_free(encoded);
}

static void check_invalid_encodes(void) {
    static const uint8_t one_f32[] = {0, 0, 0x80, 0x3f};
    static const uint8_t inf_f32[] = {0, 0, 0x80, 0x7f};
    static const uint8_t inf_f64[] = {0, 0, 0, 0, 0, 0, 0xf0, 0x7f};
    const uint64_t one_shape[LINKER_LINKM_MAX_RANK] = {1, 0, 0, 0, 0, 0, 0, 0};
    uint8_t *encoded = NULL;
    size_t encoded_size = 0;
    char error[128] = {0};
    CHECK(!linker_linkm_tensor_encode("../escape", LINKER_LINKM_F32, 1, one_shape,
          one_f32, sizeof(one_f32), &encoded, &encoded_size, error, sizeof(error)),
          "reject unsafe tensor name");
    CHECK(!linker_linkm_tensor_encode("x", LINKER_LINKM_F32, 1, one_shape,
          one_f32, 3, &encoded, &encoded_size, error, sizeof(error)),
          "reject mismatched payload size");
    CHECK(!linker_linkm_tensor_encode("x", LINKER_LINKM_F32, 1, one_shape,
          inf_f32, sizeof(inf_f32), &encoded, &encoded_size, error, sizeof(error)),
          "reject F32 infinity");
    CHECK(!linker_linkm_tensor_encode("x", LINKER_LINKM_F64, 1, one_shape,
          inf_f64, sizeof(inf_f64), &encoded, &encoded_size, error, sizeof(error)),
          "reject F64 infinity");
    CHECK(!linker_linkm_tensor_encode("x", (linker_linkm_dtype)3, 1, one_shape,
          one_f32, sizeof(one_f32), &encoded, &encoded_size, error, sizeof(error)),
          "reject unknown dtype");
    CHECK(!linker_linkm_tensor_encode("x", LINKER_LINKM_F32, 9, one_shape,
          one_f32, sizeof(one_f32), &encoded, &encoded_size, error, sizeof(error)),
          "reject excessive rank");
    uint64_t oversized[LINKER_LINKM_MAX_RANK] = {LINKER_LINKM_MAX_ELEMENTS + 1u, 0, 0, 0, 0, 0, 0, 0};
    CHECK(!linker_linkm_tensor_encode("x", LINKER_LINKM_F32, 1, oversized,
          one_f32, sizeof(one_f32), &encoded, &encoded_size, error, sizeof(error)),
          "reject shape above element limit");
    uint64_t nonzero_unused[LINKER_LINKM_MAX_RANK] = {1, 1, 0, 0, 0, 0, 0, 0};
    CHECK(!linker_linkm_tensor_encode("x", LINKER_LINKM_F32, 1, nonzero_unused,
          one_f32, sizeof(one_f32), &encoded, &encoded_size, error, sizeof(error)),
          "reject nonzero unused dimension");
}

static void check_corruption_rejections(void) {
    static const uint8_t payload[] = {0, 0, 0x80, 0x3f};
    const uint64_t dimensions[LINKER_LINKM_MAX_RANK] = {1, 0, 0, 0, 0, 0, 0, 0};
    uint8_t *encoded = NULL;
    size_t encoded_size = 0;
    CHECK(encode("w", LINKER_LINKM_F32, 1, dimensions, payload, sizeof(payload),
                 &encoded, &encoded_size), "create corruption fixture");
    if (!encoded)
        return;
    uint8_t *mutated = (uint8_t *)malloc(encoded_size + 1);
    CHECK(mutated != NULL, "allocate mutation fixture");
    if (!mutated) {
        linker_linkm_bytes_free(encoded);
        return;
    }

    memcpy(mutated, encoded, encoded_size);
    mutated[0] ^= 1;
    expect_bad(mutated, encoded_size, "reject bad magic");

    memcpy(mutated, encoded, encoded_size);
    put_le16(mutated + 10, 2);
    expect_bad(mutated, encoded_size, "reject unknown major version");

    memcpy(mutated, encoded, encoded_size);
    put_le16(mutated + 8, 127);
    expect_bad(mutated, encoded_size, "reject invalid fixed-header size");

    memcpy(mutated, encoded, encoded_size);
    mutated[14] = 3;
    expect_bad(mutated, encoded_size, "reject unknown dtype id");

    memcpy(mutated, encoded, encoded_size);
    mutated[15] = 9;
    expect_bad(mutated, encoded_size, "reject rank above eight");

    memcpy(mutated, encoded, encoded_size);
    put_le32(mutated + 16, 1);
    expect_bad(mutated, encoded_size, "reject reserved flags");

    memcpy(mutated, encoded, encoded_size);
    put_le32(mutated + 20, 0);
    expect_bad(mutated, encoded_size, "reject empty name");

    memcpy(mutated, encoded, encoded_size);
    put_le64(mutated + 32, 0);
    expect_bad(mutated, encoded_size, "reject zero dimension");

    memcpy(mutated, encoded, encoded_size);
    put_le64(mutated + 40, 1);
    expect_bad(mutated, encoded_size, "reject nonzero unused dimension slot");

    memcpy(mutated, encoded, encoded_size);
    put_le64(mutated + 24, 5);
    expect_bad(mutated, encoded_size, "reject payload length inconsistent with file");

    expect_bad(encoded, encoded_size - 1, "reject truncated payload");
    memcpy(mutated, encoded, encoded_size);
    mutated[encoded_size] = 0;
    expect_bad(mutated, encoded_size + 1, "reject trailing bytes");

    memcpy(mutated, encoded, encoded_size);
    mutated[LINKER_LINKM_TENSOR_HEADER_SIZE] = '/';
    expect_bad(mutated, encoded_size, "reject invalid tensor name bytes");

    memcpy(mutated, encoded, encoded_size);
    mutated[LINKER_LINKM_TENSOR_HEADER_SIZE + 1] ^= 0x01;
    expect_bad(mutated, encoded_size, "reject corrupted payload hash");

    memcpy(mutated, encoded, encoded_size);
    mutated[LINKER_LINKM_TENSOR_HEADER_SIZE + 1] = 0;
    mutated[LINKER_LINKM_TENSOR_HEADER_SIZE + 2] = 0;
    mutated[LINKER_LINKM_TENSOR_HEADER_SIZE + 3] = 0x80;
    mutated[LINKER_LINKM_TENSOR_HEADER_SIZE + 4] = 0x7f;
    expect_bad(mutated, encoded_size, "reject non-finite corrupted payload");

    free(mutated);
    linker_linkm_bytes_free(encoded);
}

int main(void) {
    check_sha256();
    check_f32_round_trip();
    check_f64_round_trip();
    check_scalar();
    check_invalid_encodes();
    check_corruption_rejections();
    if (failures) {
        fprintf(stderr, "%d LINKM tensor-file tests failed\n", failures);
        return 1;
    }
    puts("LINKM tensor-file tests passed (F32/F64 codec, SHA-256, bounds, corruption)");
    return 0;
}
