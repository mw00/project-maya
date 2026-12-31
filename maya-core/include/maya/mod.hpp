// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "module_abi.h"
#include <cstdio>
#include <exception>
#include <type_traits>
#include <utility>

namespace maya::mod {

using Step = maya_step;
using Ops = maya_ops_v1;

namespace detail {
template<class F>
int call(F fn, maya_err *error = nullptr) noexcept {
    try {
        return fn();
    } catch (const std::exception &e) {
        if (error) std::snprintf(error->message, sizeof error->message, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error->message, sizeof error->message, "module callback failed");
    }
    return -1;
}

template<class T>
T &instance(maya_arch *arch) noexcept {
    return *reinterpret_cast<T *>(arch);
}

template<class T, class = void>
struct Extensions {
    static void fill(maya_module_v1 &) noexcept {}
};

template<class T>
struct Extensions<T, std::void_t<decltype(T::extensions(std::declval<maya_module_v1 &>()))>> {
    static void fill(maya_module_v1 &m) noexcept {
        static_assert(noexcept(T::extensions(m)));
        T::extensions(m);
    }
};

template<class T>
maya_module_v1 describe(const char *id) noexcept {
    static_assert(std::is_nothrow_destructible_v<T>);
    maya_module_v1 m{};
    m.abi_major = MAYA_MODULE_ABI_MAJOR;
    m.abi_minor = MAYA_MODULE_ABI_MINOR;
    m.struct_size = sizeof m;
    m.id = id;
    m.module_version = T::version;
    m.build_info = T::build_info;
    m.probe = [](const maya_file_view *view, maya_probe_result *result) {
        return call([&] { return T::probe(*view, *result); });
    };
    m.create = [](const maya_core_v1 *core, const maya_model_files *files, maya_arch **out, maya_err *err) {
        *out = nullptr;
        return call([&] {
            *out = reinterpret_cast<maya_arch *>(new T(core, files));
            return 0;
        }, err);
    };
    m.destroy = [](maya_arch *a) { delete &instance<T>(a); };
    m.geometry = [](maya_arch *a, maya_geometry *g) {
        return call([&] { return instance<T>(a).geometry(g); });
    };
    m.bind = [](maya_arch *a, maya_binder *b) {
        return call([&] { return instance<T>(a).bind(b); });
    };
    m.state = [](maya_arch *a, maya_state_layout *s) {
        return call([&] { return instance<T>(a).state(s); });
    };
    m.forward = [](maya_arch *a, maya_step *s, const maya_ops_v1 *ops) {
        if (!ops || ops->abi_major != MAYA_OPS_ABI_MAJOR || ops->struct_size < sizeof(Ops)) return -1;
#if MAYA_OPS_ABI_MINOR > 0
        if (ops->abi_minor < MAYA_OPS_ABI_MINOR) return -1;
#endif
        return call([&] { return instance<T>(a).forward(s, *ops); });
    };
    Extensions<T>::fill(m);
    return m;
}
} // namespace detail
} // namespace maya::mod

#define MAYA_MODULE(Type, Id)                                                              \
    extern "C" MAYA_EXPORT const maya_module_v1 *MAYA_ENTRY(uint32_t major) {                \
        if (major != MAYA_MODULE_ABI_MAJOR) return nullptr;                                  \
        static const auto table = ::maya::mod::detail::describe<Type>(Id);                   \
        return &table;                                                                      \
    }
