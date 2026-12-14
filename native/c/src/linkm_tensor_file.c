#include "linker_linkm.h"
#include "linker_sha256.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LINKM_MAGIC "LINKMTN\0"
#define LINKM_MAJOR_VERSION 1u
#define LINKM_SUPPORTED_HEADER_SIZE LINKER_LINKM_TENSOR_HEADER_SIZE
#define LINKM_DTYPE_F32_BYTES 4u
#define LINKM_DTYPE_F64_BYTES 8u

enum {
    OFF_MAGIC = 0,
    OFF_HEADER_SIZE = 8,
    OFF_MAJOR = 10,
    OFF_MINOR = 12,
    OFF_DTYPE = 14,
    OFF_RANK = 15,
    OFF_FLAGS = 16,
    OFF_NAME_LENGTH = 20,
    OFF_PAYLOAD_LENGTH = 24,
    OFF_DIMENSIONS = 32,
    OFF_PAYLOAD_SHA256 = 96
};

static void set_error(char *error, size_t cap, const char *message) {
    if (error && cap)
        snprintf(error, cap, "%s", message ? message : "LINKM tensor error");
}

static uint16_t read_le16(const uint8_t *bytes) {
    return (uint16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8));
}

static uint32_t read_le32(const uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static uint64_t read_le64(const uint8_t *bytes) {
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i)
        value |= (uint64_t)bytes[i] << (unsigned int)(i * 8);
    return value;
}

static void write_le16(uint8_t *bytes, uint16_t value) {
    bytes[0] = (uint8_t)value;
    bytes[1] = (uint8_t)(value >> 8);
}

static void write_le32(uint8_t *bytes, uint32_t value) {
    for (size_t i = 0; i < 4; ++i)
        bytes[i] = (uint8_t)(value >> (unsigned int)(i * 8));
}

static void write_le64(uint8_t *bytes, uint64_t value) {
    for (size_t i = 0; i < 8; ++i)
        bytes[i] = (uint8_t)(value >> (unsigned int)(i * 8));
}

static int valid_name(const char *name, size_t *length_out) {
    if (!name || !name[0])
        return 0;
    size_t length = 0;
    for (; length <= LINKER_LINKM_TENSOR_NAME_MAX && name[length]; ++length) {
        unsigned char c = (unsigned char)name[length];
        int alpha = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        int digit = c >= '0' && c <= '9';
        if (!(alpha || (length > 0 && (digit || c == '_' || c == '.' || c == '-'))))
            return 0;
    }
    if (length == 0 || length > LINKER_LINKM_TENSOR_NAME_MAX || name[length] != '\0')
        return 0;
    if (length_out)
        *length_out = length;
    return 1;
}

static int validate_shape(linker_linkm_dtype dtype, uint8_t rank,
                          const uint64_t *dimensions, uint64_t *numel_out,
                          size_t *element_size_out, char *error, size_t error_cap) {
    if (dtype != LINKER_LINKM_F32 && dtype != LINKER_LINKM_F64) {
        set_error(error, error_cap, "unsupported LINKM tensor dtype");
        return 0;
    }
    if (rank > LINKER_LINKM_MAX_RANK || (rank > 0 && !dimensions)) {
        set_error(error, error_cap, "LINKM tensor rank is out of range");
        return 0;
    }
    uint64_t numel = 1;
    for (size_t i = 0; i < LINKER_LINKM_MAX_RANK; ++i) {
        uint64_t dimension = dimensions ? dimensions[i] : 0;
        if (i < rank) {
            if (dimension == 0 || dimension > LINKER_LINKM_MAX_ELEMENTS / numel) {
                set_error(error, error_cap, "LINKM tensor shape is invalid or exceeds the element limit");
                return 0;
            }
            numel *= dimension;
        } else if (dimension != 0) {
            set_error(error, error_cap, "unused LINKM dimensions must be zero");
            return 0;
        }
    }
    if (numel_out)
        *numel_out = numel;
    if (element_size_out)
        *element_size_out = dtype == LINKER_LINKM_F32 ? LINKM_DTYPE_F32_BYTES : LINKM_DTYPE_F64_BYTES;
    return 1;
}

static int payload_is_finite(linker_linkm_dtype dtype, const uint8_t *payload,
                             size_t elements) {
    size_t width = dtype == LINKER_LINKM_F32 ? LINKM_DTYPE_F32_BYTES : LINKM_DTYPE_F64_BYTES;
    for (size_t i = 0; i < elements; ++i) {
        if (dtype == LINKER_LINKM_F32) {
            uint32_t bits = read_le32(payload + i * width);
            if ((bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000))
                return 0;
        } else {
            uint64_t bits = read_le64(payload + i * width);
            if ((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000))
                return 0;
        }
    }
    return 1;
}

static int validate_payload(linker_linkm_dtype dtype, uint64_t numel,
                            size_t element_size, const void *payload,
                            size_t payload_size, char *error, size_t error_cap) {
    if (numel > SIZE_MAX / element_size || payload_size != (size_t)numel * element_size ||
        !payload) {
        set_error(error, error_cap, "LINKM tensor payload length does not match its shape and dtype");
        return 0;
    }
    if (!payload_is_finite(dtype, (const uint8_t *)payload, (size_t)numel)) {
        set_error(error, error_cap, "LINKM tensor payload contains a non-finite value");
        return 0;
    }
    return 1;
}

int linker_linkm_tensor_encode(const char *name, linker_linkm_dtype dtype,
                               uint8_t rank, const uint64_t *dimensions,
                               const void *payload, size_t payload_size,
                               uint8_t **encoded, size_t *encoded_size,
                               char *error, size_t error_cap) {
    if (encoded)
        *encoded = NULL;
    if (encoded_size)
        *encoded_size = 0;
    if (!encoded || !encoded_size) {
        set_error(error, error_cap, "LINKM tensor encode requires output pointers");
        return 0;
    }

    size_t name_length = 0, element_size = 0;
    uint64_t numel = 0;
    if (!valid_name(name, &name_length)) {
        set_error(error, error_cap, "LINKM tensor name is invalid");
        return 0;
    }
    if (!validate_shape(dtype, rank, dimensions, &numel, &element_size, error, error_cap) ||
        !validate_payload(dtype, numel, element_size, payload, payload_size, error, error_cap))
        return 0;
    if (name_length > SIZE_MAX - LINKM_SUPPORTED_HEADER_SIZE ||
        payload_size > SIZE_MAX - LINKM_SUPPORTED_HEADER_SIZE - name_length) {
        set_error(error, error_cap, "LINKM tensor file size overflows host limits");
        return 0;
    }

    size_t total_size = LINKM_SUPPORTED_HEADER_SIZE + name_length + payload_size;
    uint8_t *bytes = (uint8_t *)calloc(total_size, 1);
    if (!bytes) {
        set_error(error, error_cap, "out of memory encoding LINKM tensor");
        return 0;
    }
    memcpy(bytes + OFF_MAGIC, LINKM_MAGIC, sizeof(LINKM_MAGIC) - 1u);
    write_le16(bytes + OFF_HEADER_SIZE, LINKM_SUPPORTED_HEADER_SIZE);
    write_le16(bytes + OFF_MAJOR, LINKM_MAJOR_VERSION);
    write_le16(bytes + OFF_MINOR, 0);
    bytes[OFF_DTYPE] = (uint8_t)dtype;
    bytes[OFF_RANK] = rank;
    write_le32(bytes + OFF_FLAGS, 0);
    write_le32(bytes + OFF_NAME_LENGTH, (uint32_t)name_length);
    write_le64(bytes + OFF_PAYLOAD_LENGTH, (uint64_t)payload_size);
    for (size_t i = 0; i < LINKER_LINKM_MAX_RANK; ++i)
        write_le64(bytes + OFF_DIMENSIONS + i * 8u, dimensions ? dimensions[i] : 0);
    linker_sha256_digest(payload, payload_size, bytes + OFF_PAYLOAD_SHA256);
    memcpy(bytes + LINKER_LINKM_TENSOR_HEADER_SIZE, name, name_length);
    memcpy(bytes + LINKER_LINKM_TENSOR_HEADER_SIZE + name_length, payload, payload_size);

    *encoded = bytes;
    *encoded_size = total_size;
    return 1;
}

int linker_linkm_tensor_decode(const void *encoded, size_t encoded_size,
                               linker_linkm_tensor_file *tensor,
                               char *error, size_t error_cap) {
    if (tensor)
        memset(tensor, 0, sizeof(*tensor));
    if (!encoded || !tensor || encoded_size < LINKER_LINKM_TENSOR_HEADER_SIZE) {
        set_error(error, error_cap, "LINKM tensor file is shorter than its fixed header");
        return 0;
    }
    const uint8_t *bytes = (const uint8_t *)encoded;
    if (memcmp(bytes + OFF_MAGIC, LINKM_MAGIC, sizeof(LINKM_MAGIC) - 1u) != 0) {
        set_error(error, error_cap, "LINKM tensor magic is invalid");
        return 0;
    }
    if (read_le16(bytes + OFF_HEADER_SIZE) != LINKM_SUPPORTED_HEADER_SIZE) {
        set_error(error, error_cap, "unsupported LINKM tensor header size");
        return 0;
    }
    uint16_t major = read_le16(bytes + OFF_MAJOR);
    uint16_t minor = read_le16(bytes + OFF_MINOR);
    if (major != LINKM_MAJOR_VERSION) {
        set_error(error, error_cap, "unsupported LINKM tensor major version");
        return 0;
    }
    if (read_le32(bytes + OFF_FLAGS) != 0) {
        set_error(error, error_cap, "LINKM tensor has unsupported flags");
        return 0;
    }

    linker_linkm_dtype dtype = (linker_linkm_dtype)bytes[OFF_DTYPE];
    uint8_t rank = bytes[OFF_RANK];
    size_t name_length = read_le32(bytes + OFF_NAME_LENGTH);
    uint64_t payload_u64 = read_le64(bytes + OFF_PAYLOAD_LENGTH);
    if (name_length == 0 || name_length > LINKER_LINKM_TENSOR_NAME_MAX ||
        payload_u64 > SIZE_MAX || rank > LINKER_LINKM_MAX_RANK) {
        set_error(error, error_cap, "LINKM tensor header has invalid name, rank, or payload length");
        return 0;
    }
    if (name_length > encoded_size - LINKER_LINKM_TENSOR_HEADER_SIZE ||
        (size_t)payload_u64 != encoded_size - LINKER_LINKM_TENSOR_HEADER_SIZE - name_length) {
        set_error(error, error_cap, "LINKM tensor file length does not match its header");
        return 0;
    }

    char name[LINKER_LINKM_TENSOR_NAME_MAX + 1u];
    memcpy(name, bytes + LINKER_LINKM_TENSOR_HEADER_SIZE, name_length);
    name[name_length] = '\0';
    if (!valid_name(name, NULL)) {
        set_error(error, error_cap, "LINKM tensor name is invalid");
        return 0;
    }

    uint64_t dimensions[LINKER_LINKM_MAX_RANK] = {0};
    for (size_t i = 0; i < LINKER_LINKM_MAX_RANK; ++i)
        dimensions[i] = read_le64(bytes + OFF_DIMENSIONS + i * 8u);
    uint64_t numel = 0;
    size_t element_size = 0;
    if (!validate_shape(dtype, rank, dimensions, &numel, &element_size, error, error_cap) ||
        !validate_payload(dtype, numel, element_size,
                          bytes + LINKER_LINKM_TENSOR_HEADER_SIZE + name_length,
                          (size_t)payload_u64, error, error_cap))
        return 0;

    const uint8_t *payload_bytes = bytes + LINKER_LINKM_TENSOR_HEADER_SIZE + name_length;
    uint8_t digest[32];
    linker_sha256_digest(payload_bytes, (size_t)payload_u64, digest);
    if (memcmp(digest, bytes + OFF_PAYLOAD_SHA256, sizeof(digest)) != 0) {
        set_error(error, error_cap, "LINKM tensor payload SHA-256 mismatch");
        return 0;
    }

    uint8_t *payload_copy = (uint8_t *)malloc((size_t)payload_u64);
    if (!payload_copy) {
        set_error(error, error_cap, "out of memory decoding LINKM tensor");
        return 0;
    }
    memcpy(payload_copy, payload_bytes, (size_t)payload_u64);
    memcpy(tensor->name, name, name_length + 1u);
    tensor->dtype = dtype;
    tensor->minor_version = minor;
    tensor->rank = rank;
    memcpy(tensor->dimensions, dimensions, sizeof(dimensions));
    tensor->payload_size = (size_t)payload_u64;
    tensor->payload = payload_copy;
    return 1;
}

void linker_linkm_tensor_file_clear(linker_linkm_tensor_file *tensor) {
    if (!tensor)
        return;
    free(tensor->payload);
    memset(tensor, 0, sizeof(*tensor));
}

void linker_linkm_bytes_free(void *bytes) {
    free(bytes);
}
