#include "linker.h"

#include <assert.h>

int main(void) {
    const float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[] = {5.0f, 6.0f};
    float out[] = {0.0f, 0.0f};

    assert(linker_matmul_f32(a, b, out, 2, 2, 1) == LINKER_OK);
    assert(out[0] == 17.0f && out[1] == 39.0f);
    assert(linker_matmul_f32(a, b, out, 0, 2, 1) == LINKER_INVALID_ARGUMENT);
    assert(linker_matmul_f32(0, b, out, 2, 2, 1) == LINKER_INVALID_ARGUMENT);
    float inplace[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float identity[] = {1.0f, 0.0f, 0.0f, 1.0f};
    assert(linker_matmul_f32(inplace, identity, inplace, 2, 2, 2) == LINKER_OK);
    assert(inplace[0] == 1.0f && inplace[1] == 2.0f &&
           inplace[2] == 3.0f && inplace[3] == 4.0f);
    return 0;
}
