// Project Maya - nemochonk
//
// GGUF control-vector loader for refusal-direction ablation (nc_steer.h).

#include "nc_steer.h"

#include "nc_gguf.h"

#include <cmath>
#include <limits>
#include <memory>

namespace nc {
namespace {

int direction_layer(const std::string & name) {
    static const std::string prefix = "direction.";
    if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0) {
        return -1;
    }
    int64_t l = 0;
    for (size_t i = prefix.size(); i < name.size(); ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') {
            return -1;
        }
        if (l > (int64_t) std::numeric_limits<int32_t>::max() / 10) {
            return -1;
        }
        l = l * 10 + (c - '0');
    }
    return (int) l;
}

}  // namespace

steer_table load_refusal_direction(const std::string & file, const steer_load_options & opt, int64_t n_layer,
                                   int64_t n_embd, std::vector<std::string> * notes) {
    if (n_layer < 1 || n_embd < 1) {
        throw error("--ablate: the model has no layer to project (" + std::to_string((long long) n_layer) +
                    " layers)");
    }

    std::unique_ptr<gguf_model_file> f;
    try {
        f = gguf_model_file::open_file(file);
    } catch (const std::exception & e) {
        throw error(file + ": " + e.what());
    }

    std::string arch;
    if (!f->get("general.architecture", arch) || arch != "controlvector") {
        throw error(file + ": not a control vector GGUF (general.architecture is '" + arch +
                    "', expected 'controlvector')");
    }

    std::string hint;
    if (f->get("controlvector.model_hint", hint) && hint != "nemochonk" && notes != nullptr) {
        notes->push_back(file + " was made for '" + hint + "', not nemochonk");
    }

    // Read 1-based direction.<l> tensors for l in [1, n_layer].
    std::vector<const gguf_tensor *> by_layer((size_t) (n_layer + 1), nullptr);
    int found = 0;
    for (const gguf_tensor & t : f->tensors()) {
        const int l = direction_layer(t.name);
        if (l < 1 || l > (int) n_layer) {
            continue;
        }
        if (t.type != (uint32_t) T_F32 || t.nelements() != n_embd) {
            throw error(file + ": " + t.name + " must hold " + std::to_string((long long) n_embd) +
                        " f32 values (it holds " + std::to_string((long long) t.nelements()) + " of type " +
                        type_name(t.type) + ")");
        }
        if (t.data == nullptr || t.nbytes < (uint64_t) n_embd * sizeof(float)) {
            throw error(file + ": " + t.name + " has no data in the file");
        }
        if (by_layer[(size_t) l] == nullptr) {
            ++found;
        }
        by_layer[(size_t) l] = &t;
    }
    if (found == 0) {
        throw error(file + ": no direction.<layer> tensors in 1.." + std::to_string((long long) n_layer));
    }

    int want = -1;
    if (opt.layer >= 0) {
        want = opt.layer;
        if (want < 1 || want > (int) n_layer) {
            throw error("--ablate-layer " + std::to_string(want) + ": expected 1.." +
                        std::to_string((long long) n_layer));
        }
        if (by_layer[(size_t) want] == nullptr) {
            throw error(file + ": the control vector has no direction." + std::to_string(want));
        }
    } else if (found == 1) {
        for (int l = 1; l <= (int) n_layer; ++l) {
            if (by_layer[(size_t) l] != nullptr) {
                want = l;
                break;
            }
        }
    } else {
        throw error(file + ": the control vector holds " + std::to_string(found) +
                    " directions: --ablate-layer picks one");
    }

    double scale = opt.scale;
    if (!(scale > 0.0)) {
        scale = 1.0;
        float s = 0.0f;
        if (f->get("maya.ablate.scale", s)) {
            scale = (double) s;
        }
    }
    if (!std::isfinite(scale) || scale < 1e-6 || scale > 1e6) {
        throw error("--ablate-scale: a number from 1e-6 to 1e6 is needed (1 removes the component)");
    }

    const float * src = reinterpret_cast<const float *>(by_layer[(size_t) want]->data);
    double ss = 0.0;
    for (int64_t j = 0; j < n_embd; ++j) {
        const double v = (double) src[j];
        if (!std::isfinite(v)) {
            throw error(file + ": direction." + std::to_string(want) + " contains non-finite values");
        }
        ss += v * v;
    }
    if (!(ss > 0.0) || !std::isfinite(ss)) {
        throw error(file + ": direction." + std::to_string(want) + " is zero or not finite");
    }
    const double inv = 1.0 / std::sqrt(ss);
    if (!std::isfinite(inv)) {
        throw error(file + ": direction." + std::to_string(want) + " cannot be normalized");
    }

    steer_table t;
    t.kind   = steer_kind::ablation;
    t.n_embd = (int32_t) n_embd;
    t.add    = false;
    t.dir.assign((size_t) (n_layer * n_embd), 0.0f);
    t.scale.assign((size_t) n_layer, (float) scale);
    for (int64_t l = 0; l < n_layer; ++l) {
        float * dst = t.dir.data() + (size_t) l * (size_t) n_embd;
        for (int64_t j = 0; j < n_embd; ++j) {
            dst[j] = (float) ((double) src[j] * inv);
        }
    }
    return t;
}

std::string describe_steer(const steer_table & t) {
    std::string s = t.kind == steer_kind::ablation ? "ablate:" : (t.add ? "add:" : "project:");
    int first = -1, last = -1, count = 0;
    for (size_t l = 0; l < t.scale.size(); ++l) {
        if (t.scale[l] == 0.0f) {
            continue;
        }
        if (first < 0) {
            first = (int) l;
        }
        last = (int) l;
        ++count;
    }
    if (first < 0) {
        return s + "none";
    }
    s += std::to_string(first) + "-" + std::to_string(last);
    if (count != last - first + 1) {
        s += " (" + std::to_string(count) + " layers)";
    }
    return s;
}

}  // namespace nc
