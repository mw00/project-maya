// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
// Deliberately let a uniform byte displacement wrap before adding the
// base. Disassemble only. This kernel is never loaded by the test process.
extern "C" __global__ void narrow_index(unsigned *out, const unsigned char *base,
                                         unsigned row, unsigned field) {
    unsigned offset = (row << 7) + field;
    auto address = reinterpret_cast<unsigned long long>(base) + offset;
    out[threadIdx.x] = reinterpret_cast<const unsigned *>(address)[threadIdx.x];
}

extern "C" __global__ void narrow_uniform(unsigned *out, unsigned long long first,
                                           unsigned long long limit, unsigned row, unsigned field) {
    const unsigned offset = (row << 7) + field;
    const unsigned long long address = first + offset + blockIdx.x;
    if (address < limit) {
        const unsigned i = threadIdx.x;
        out[i] = reinterpret_cast<const unsigned char *>(address)[i];
    }
}
