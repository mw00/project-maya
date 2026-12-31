// Project Maya - Maya-Core
//
// q4_steer.h's loader: llama.cpp's `controlvector` GGUF file, and the metadata a refusal direction carries
// (maya.ablate.scale, maya.ablate.fit_layer). The arithmetic is q4_steer.h's.

#include "q4_steer.h"

#include "q4_gguf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace q4 {
namespace {

// the layer of a `direction.<l>` tensor, or -1 when the name is not one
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

// Reads every direction.<l> of a control vector file into rows (l in [1, n_layer)), each times `file_scale`.
void read_directions(const std::string & path, float file_scale, int64_t n_layer, int64_t n_embd,
                     std::vector<float> & rows, std::vector<bool> & have, std::vector<std::string> * notes) {
    std::unique_ptr<gguf_model_file> f;
    try {
        f = gguf_model_file::open_file(path);
    } catch (const std::exception & e) {
        throw error(path + ": " + e.what());
    }
    std::string arch;
    if (!f->get("general.architecture", arch) || arch != "controlvector") {
        throw error(path + ": not a control vector GGUF (general.architecture is '" + arch + "', not "
                    "'controlvector')");
    }
    std::string hint;
    if (f->get("controlvector.model_hint", hint) && hint != "qwen4exp" && notes != nullptr) {
        notes->push_back(path + " was made for '" + hint + "', not qwen4exp");
    }
    int found = 0;
    for (const gguf_tensor & t : f->tensors()) {
        const int l = direction_layer(t.name);
        if (l < 0) {
            continue;
        }
        if (l < 1 || l >= (int) n_layer) {
            continue;  // layer 0 has no vector; past the model it is ignored, as in llama.cpp
        }
        if (t.type != (uint32_t) T_F32 || t.nelements() != n_embd) {
            throw error(path + ": " + t.name + " must hold " + std::to_string((long long) n_embd) +
                        " f32 values (it holds " + std::to_string((long long) t.nelements()) + " of type " +
                        type_name(t.type) + ")");
        }
        const float * src = reinterpret_cast<const float *>(t.data);  // mapped, little endian as the host is
        if (src == nullptr || t.nbytes < (uint64_t) n_embd * sizeof(float)) {
            throw error(path + ": " + t.name + " has no data in the file");
        }
        float * dst = rows.data() + (size_t) l * (size_t) n_embd;
        for (int64_t j = 0; j < n_embd; ++j) {
            dst[j] = dst[j] + file_scale * src[j];
        }
        have[(size_t) l] = true;
        ++found;
    }
    if (found == 0) {
        throw error(path + ": no direction.<layer> tensors");
    }
}

int clamp_layer(int64_t l, int64_t n_layer) {
    if (l < 0) {
        return -1;
    }
    if (l >= n_layer) {
        return (int) (n_layer - 1);
    }
    return (int) l;
}

}  // namespace

steer_table load_control_vector(const std::vector<std::pair<std::string, float>> & files,
                                const steer_load_options & opt, int64_t n_layer, int64_t n_embd,
                                std::vector<std::string> * notes) {
    if (n_layer < 2 || n_embd < 1) {
        throw error("control vector: the model has no layer to steer (" + std::to_string((long long) n_layer) +
                    " layers)");
    }
    if (opt.single >= 0 && !opt.project) {
        throw error("control vector: --cvec-dir single needs --cvec-mode project");
    }
    std::vector<float> data((size_t) (n_layer * n_embd), 0.0f);
    std::vector<bool>  have((size_t) n_layer, false);
    for (const auto & file : files) {
        read_directions(file.first, file.second, n_layer, n_embd, data, have, notes);
    }

    // the layers a control vector can steer: the file's direction.<l> rows, 1 .. n_layer-1 (there is no direction.0)
    const std::string layers = ": of the model's layers 1.." + std::to_string((long long) n_layer - 1);
    if (opt.first >= 0 && (opt.first < 1 || (int64_t) opt.first >= n_layer)) {
        throw error("control vector: --control-vector-layer-range " + std::to_string(opt.first) + layers);
    }
    if (opt.single >= 0 && (opt.single < 1 || (int64_t) opt.single >= n_layer)) {
        throw error("control vector: --cvec-dir single:" + std::to_string(opt.single) + layers);
    }
    const int first = opt.first < 0 ? 1 : (int) opt.first;
    const int last  = opt.last <= 0 || (int64_t) opt.last >= n_layer ? (int) (n_layer - 1)
                                                                    : clamp_layer(opt.last, n_layer);
    if (first > last) {
        throw error("control vector: --control-vector-layer-range " + std::to_string(first) + " " +
                    std::to_string(last) + " covers no layer");
    }
    const int single = opt.project ? opt.single : -1;
    if (single >= 0 && !have[(size_t) single]) {
        throw error("control vector: --cvec-dir single:" + std::to_string(single) +
                    ": the vector has no direction for that layer");
    }

    steer_table t;
    t.kind   = steer_kind::control_vector;
    t.n_embd = (int32_t) n_embd;
    t.add    = !opt.project;
    t.dir.assign((size_t) (n_layer * n_embd), 0.0f);
    t.scale.assign((size_t) n_layer, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) {
            continue;
        }
        const float * d = data.data() + (size_t) src * (size_t) n_embd;
        float *       o = t.dir.data() + (size_t) l * (size_t) n_embd;
        if (t.add) {
            std::copy(d, d + n_embd, o);
            t.scale[(size_t) l] = 1.0f;
        } else {
            // the unit direction and its norm as the scale: h -= |d| (h . v) v, as the projection is meant
            float nrm = 0.0f;
            for (int64_t j = 0; j < n_embd; ++j) {
                nrm = nrm + d[j] * d[j];
            }
            nrm = std::sqrt(nrm);
            if (!(nrm > 0.0f) || !std::isfinite(nrm)) {
                continue;
            }
            t.scale[(size_t) l] = nrm;
            const float inv     = 1.0f / nrm;
            for (int64_t j = 0; j < n_embd; ++j) {
                o[j] = d[j] * inv;
            }
        }
        ++steered;
    }
    if (steered == 0) {
        throw error("control vector: no direction in layers " + std::to_string(first) + ".." +
                    std::to_string(last));
    }
    return t;
}

steer_table load_refusal_direction(const std::string & file, const steer_load_options & opt, int64_t n_layer,
                                   int64_t n_embd, std::vector<std::string> * notes) {
    if (n_layer < 2 || n_embd < 1) {
        throw error("--ablate: the model has no layer to project (" + std::to_string((long long) n_layer) +
                    " layers)");
    }
    std::vector<float> data((size_t) (n_layer * n_embd), 0.0f);
    std::vector<bool>  have((size_t) n_layer, false);
    read_directions(file, 1.0f, n_layer, n_embd, data, have, notes);

    int want = -1;
    if (opt.layer >= 0) {
        want = opt.layer;
        if (want < 1 || want >= (int) n_layer) {
            throw error("--ablate-layer " + std::to_string(want) + ": of the model's layers 1.." +
                        std::to_string((long long) n_layer - 1));
        }
        if (!have[(size_t) want]) {
            throw error(file + ": the control vector has no direction." + std::to_string(want));
        }
    } else {
        int count = 0, only = -1;
        for (int64_t l = 1; l < n_layer; ++l) {
            if (have[(size_t) l]) {
                ++count;
                only = (int) l;
            }
        }
        if (count == 1) {
            want = only;
        } else {
            throw error(file + ": the control vector holds " + std::to_string(count) +
                        " directions: --ablate-layer picks one");
        }
    }

    double scale = opt.scale;
    if (!(scale > 0.0)) {
        scale = 1.0;
        float s = 0.0f;
        std::unique_ptr<gguf_model_file> f;
        try {
            f = gguf_model_file::open_file(file);
        } catch (const std::exception & e) {
            throw error(file + ": " + e.what());
        }
        if (f->get("maya.ablate.scale", s)) {
            scale = (double) s;
        }
    }
    if (!std::isfinite(scale) || scale < 1e-6 || scale > 1e6) {
        throw error("--ablate-scale: a number from 1e-6 to 1e6 is needed (1 removes the component)");
    }

    const float * d = data.data() + (size_t) want * (size_t) n_embd;
    float         nrm = 0.0f;
    for (int64_t j = 0; j < n_embd; ++j) {
        nrm = nrm + d[j] * d[j];
    }
    nrm = std::sqrt(nrm);
    if (!(nrm > 0.0f) || !std::isfinite(nrm)) {
        throw error(file + ": direction." + std::to_string(want) + " is all zeros");
    }

    steer_table t;
    t.kind   = steer_kind::ablation;
    t.n_embd = (int32_t) n_embd;
    t.add    = false;
    t.dir.assign((size_t) (n_layer * n_embd), 0.0f);
    t.scale.assign((size_t) n_layer, 0.0f);
    const float inv = 1.0f / nrm;
    for (int64_t l = 0; l < n_layer; ++l) {  // every layer's two writes, layer 0's included (docs/SETTINGS.md)
        float * o = t.dir.data() + (size_t) l * (size_t) n_embd;
        for (int64_t j = 0; j < n_embd; ++j) {
            o[j] = d[j] * inv;
        }
        t.scale[(size_t) l] = (float) scale;
    }
    return t;
}

std::string describe_steer(const steer_table & t) {
    std::string s = t.kind == steer_kind::ablation ? "ablate:" : (t.add ? "add:" : "project:");
    int         first = -1, last = -1, count = 0;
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

}  // namespace q4
