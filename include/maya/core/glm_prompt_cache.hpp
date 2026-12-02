// include/maya/core/glm_prompt_cache.hpp - the GLM glue of the prompt cache (include/maya/core/prompt_cache.hpp).
//
// The store itself is engine-agnostic; this is what binds it to Glm5Model: the identity (pcache_identity), the save
// (slot_save) and the restore (slot_load_prefix, src/core/glm_prompt_cache_model.cu).  One store per loaded model,
// opened at its first use.  The hooks are one-line calls in generate.cpp: the slots' setup, prep_prompt and the end of
// the run, every context's with several conversations.
//
// All of these do nothing unless MAYA_PROMPT_CACHE_DIR (or the older MAYA_GLM_PROMPT_CACHE_DIR) is set,
// MAYA_GLM_NO_REUSE is not, and the model is on the fast path.
#pragma once

#include "maya/core/prompt_cache.hpp"

#include <cstdint>
#include <vector>

namespace maya::core {
class Glm5Model;
}

namespace maya::core::glmpc {

/// The store is on for this model (the directory set and writable, no MAYA_GLM_NO_REUSE).  generate.cpp then turns
/// Maya's conversation slots off: the store restores every prefix a slot would, and both would write the same
/// multi-GB state at each conversation switch.
bool engine_on(Glm5Model& model);
/// The conversation in the model (snap_tokens: the tokens of its snapshot, which stands at their count) into the
/// store, in the state the model stands in (ablated or not), when text only and at least min_tokens long.  Call
/// before the model's state is replaced.
void engine_put(Glm5Model& model, const std::vector<int32_t>& snap_tokens, bool text_only);
/// The longest stored prefix of `prompt` that stands in the request's ablate state back in the model (nothing
/// reused yet, text only): the restored token count (0: none).  On a restore snap_tokens becomes the restored
/// prefix, snap_img_hash no_images, snap_in_slot false.
size_t engine_take(Glm5Model& model, const std::vector<int32_t>& prompt, bool text_only, bool ablate,
                   std::vector<int32_t>& snap_tokens, uint64_t& snap_img_hash, bool& snap_in_slot, uint64_t no_images);

}  // namespace maya::core::glmpc
