"""Use the pinned mtmd Qwen3-VL merger without loading a text model.

Maya writes the vision markers in the chat prompt. The encoder still needs the
M-RoPE grid when the Qwen4 vocabulary is absent (see strata_vision.cpp).
"""
import sys
from pathlib import Path


def patch(llama: Path):
    path = llama / "tools/mtmd/mtmd.cpp"
    source = path.read_text(encoding="utf-8")
    anchor = '''                    img_beg = "<|vision_start|>";
                    img_end = "<|vision_end|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(ctx_v);'''
    replacement = '''                    if (vocab) {
                        img_beg = "<|vision_start|>";
                        img_end = "<|vision_end|>";
                    } else {
                        pos_type = MTMD_POS_TYPE_MROPE;
                    }
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(ctx_v);'''
    if replacement in source:
        return
    if source.count(anchor) != 1:
        raise ValueError(f"{path}: cannot locate the pinned Qwen vision preprocessor")
    path.write_text(source.replace(anchor, replacement), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
