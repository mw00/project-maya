#include "models.h"

// Inkling 2's vision tower (projector type "inkling2v"): llama.cpp's own graph from upstream commit 5c008e000
// ("mtmd : implement Inkling2 still-image encoder", #32217), in the names of the commit setup pins (clip_graph,
// clip_layer).  Copied into tools/mtmd/models/ by tools/vision/inkling2v_patch.py.
//
// ViT with a CLS token, learned position embeddings and 2D RoPE; the patches are merged before the projector.
// Inkling 2 Small's mmproj (projector type "inkling2", another converter) holds the same tower in other names
// (inkling2v_patch.py maps them at load) and its position grid as [n_embd, 32, 32] instead of [n_embd, 32*32]: the
// same values in the same order, so it is read here as the grid it is (2D files: resize_position_embeddings as before)

// [n_embd, w, h] grid -> [n_embd, width*height]: resize_position_embeddings' steps after its reshape
static ggml_tensor * inkling2_grid_pos(ggml_context * ctx0, ggml_tensor * grid, int n_embd, int width, int height) {
    if (grid->ne[1] == width && grid->ne[2] == height) {
        return ggml_reshape_2d(ctx0, grid, n_embd, width * height);
    }
    ggml_tensor * pos = ggml_permute(ctx0, grid, 2, 0, 1, 3);                                  // (w, h, n_embd)
    pos = ggml_interpolate(ctx0, pos, width, height, n_embd, 1, GGML_SCALE_MODE_BILINEAR);  // (width, height, n_embd)
    pos = ggml_permute(ctx0, pos, 1, 2, 0, 3);                                              // (n_embd, width, height)
    return ggml_cont_2d(ctx0, pos, n_embd, width * height);
}

ggml_cgraph * clip_graph_inkling2v::build() {
    const int n_pos = n_patches + 1;
    auto * pos_w = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos_w, "pos_w");
    ggml_set_input(pos_w);
    auto * pos_h = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos_h, "pos_h");
    ggml_set_input(pos_h);

    auto * cur = build_inp();
    cb(cur, "patch_embd", -1);
    ggml_tensor * grid = model.position_embeddings;
    cur = ggml_add(ctx0, cur, ggml_n_dims(grid) == 3
        ? inkling2_grid_pos(ctx0, grid, n_embd, img.nx() / patch_size, img.ny() / patch_size)
        : resize_position_embeddings(GGML_SCALE_MODE_BILINEAR));
    auto * cls = ggml_add(ctx0, model.class_embedding, model.class_position_embedding);
    cur = ggml_concat(ctx0, cls, cur, 1);
    cb(cur, "embeddings", -1);

    auto add_pos = [&](ggml_tensor * x, const clip_layer &) {
        return build_rope_2d(ctx0, x, pos_w, pos_h, hparams.rope_theta, false);
    };
    cur = build_vit(cur, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);
    cb(cur, "encoder_out", -1);

    // remove CLS token
    cur = ggml_view_2d(ctx0, cur, n_embd, n_patches, cur->nb[1], cur->nb[1]);
    cur = build_patch_merge_permute(cur, hparams.n_merge);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
