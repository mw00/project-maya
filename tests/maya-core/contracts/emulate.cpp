// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
#include "suite.h"
#include "q4_canon.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_mm_multi.h"
#include "q4_fitq_scratch.h"
#include "q4_exact.h"
#include "q4_os.h"
#include "q4_fitq.h"
#include "q4_steer.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_dflash2.h"
#include "src/quant/iq_tables.h"
#include "src/backend/provider.h"
#include <atomic>
#include <mutex>
#include <cinttypes>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <utility>
#include <condition_variable>
#include <set>
#include <thread>
#if defined(_WIN32)
#include <windows.h>
#else
#include <ucontext.h>
#include <unistd.h>
#include <dlfcn.h>
#endif

// One copy of the inline provider per warp width in the CPU runner. Isolate
// device templates, runtime state and the provider's C linkage.
#define JOIN_IMPL(a,b) a##b
#define JOIN(a,b) JOIN_IMPL(a,b)
#define WIDTH_SCOPE JOIN(contract_w,Q4_EMU_WARP)
#define maya_gpu_ops_v1 JOIN(contract_table_w,Q4_EMU_WARP)
namespace WIDTH_SCOPE {
namespace std = ::std;
namespace q4 { using namespace ::q4; }
#include "../gpu/emulated_provider.h"

using namespace contract;
enum class fault { ulp, tail, lane, output, local, nan, half, fused };

__global__ void planted(fault bug, float *out, int count) {
    const int i = int(threadIdx.x);
    if (bug == fault::lane) {
        float sum = i < count ? 1.f : 0.f;
        for (int d = 8; d; d /= 2) sum += q4_shfl_xor(q4_item(),sum,d);
        if (i < count) out[i] = sum;
    } else if (bug == fault::local) {
        Q4_DYNAMIC_SMEM(unsigned char, scratch);
        if (!i) scratch[count] ^= 1;
    } else if (bug == fault::output) {
        if (!i) reinterpret_cast<unsigned char *>(out+count)[0] ^= 1;
    } else if (bug == fault::half) {
        if (!i) {
            float sum = 0;
            for (float v : {8192.f,1.f,-8192.f}) sum = q4_f16_to_f32(q4_f32_to_f16(sum+v));
            out[0] = sum;
        }
    } else if (bug == fault::fused) {
        if (!i) out[0] = std::fma(1.f+0x1p-13f,1.f-0x1p-13f,-1.f);
    } else if (i < count) {
        if (bug == fault::tail && i == count-1) return;
        if (bug == fault::nan) out[i] = std::isnan(out[i]) ? 0.f : out[i];
        else out[i] = bug == fault::ulp ? std::nextafter(1.f,2.f) : 1.f;
    }
}

void controls(ledger &l) {
    auto run = [&](fault bug, int n, bool row = false) {
        probe p(l,n);
        auto *out = p.f(n,std::numeric_limits<float>::quiet_NaN());
        auto submit = [&] {
            Q4_LAUNCH(planted,dim3(1),dim3(64),n,nullptr,bug,out,n);
            auto error = hipGetLastError();
            if (error == hipErrorLaunchFailure && q4emu::last_message().find("local memory guard changed") != std::string::npos)
                throw mismatch(failure::guard,"local memory");
            if (error != hipSuccess) throw std::runtime_error(q4emu::last_message());
        };
        if (bug == fault::nan) {
            auto data = p.launch(submit,out,4);
            float value;
            std::memcpy(&value,data.data(),4);
            ieee(value,std::numeric_limits<float>::quiet_NaN());
        } else if (row) {
            l.row("lane",p.launch(submit,out,n*4),n);
        } else {
            bool precision = bug == fault::half || bug == fault::fused;
            p.check("control",submit,out,floats(n,bug == fault::fused ? 0.f : 1.f),false,
                    precision ? failure::precision : failure::reference);
        }
    };
    negative("G1 one ulp",failure::reference,[&] { run(fault::ulp,17); });
    negative("G1 missing tail",failure::reference,[&] { run(fault::tail,17); });
    run(fault::lane,1,true);
    negative("G2 batch reduction",failure::row,[&] { run(fault::lane,4,true); });
    negative("G2 changed replay",failure::repeat,[&] {
        probe p(l,1);
        auto *out = p.output(1);
        float value = 1;
        p.check("replay",[&] {
            *out = value;
            value += 1;
        },out,floats{1.f},false);
    });
    negative("G2 output byte",failure::guard,[&] { run(fault::output,7); });
    negative("G2 local byte",failure::guard,[&] { run(fault::local,7); });
    negative("G3 NaN zeroed",failure::nonfinite,[&] { run(fault::nan,1); });
    negative("G4 half sum",failure::precision,[&] { run(fault::half,1); });
    negative("G4 contraction",failure::precision,[&] { run(fault::fused,1); });
}

int check_width() {
    try {
        q4::gpu_backend_options options{};
        options.devices = {0};
        options.repeatable = true;
        for (int count : {36,82,108,170}) {
            q4emu::processors = count;
            auto device = q4::open_backend(maya_gpu_ops_v1(),options);
            const auto info = device->info(0);
            if (info.n_cu != count || info.warp != Q4_EMU_WARP)
                throw std::runtime_error("provider ignored device override");
            ledger test{*device,{},{}};
            if (count == 36) {
                controls(test);
                contract::run(*device);
            } else {
                exercise(test,1);
                linear(test,9);
            }
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"contract w%d failed: %s\n",Q4_EMU_WARP,e.what());
        return 1;
    }
}
} // namespace WIDTH_SCOPE
int main() { return WIDTH_SCOPE::check_width(); }
