# Images on Qwen4-35B-A3B (qwen4exp)

The model ships a Qwen3-VL vision tower (`mmproj-Qwen4-35B-A3B-BF16.gguf`). The serve
APIs accept OpenAI `image_url` parts and Anthropic image blocks; the dashboard shows the
image button when the run config carries a `vision` entry.

## 1. Patch the vendor's mtmd before building the encoder

Without a text model loaded (maya-vision reads only the mmproj), the Qwen3-VL merger must
still set the M-RoPE grid. `tools/qwen/vision_patch.py` applies that one change to the
vendored llama.cpp (the fix is from PR #1540, fdematos):

    python tools/qwen/vision_patch.py third_party/llama.cpp

Then build the encoder once (10-20 min):

    cmake --build build-vision --target maya-vision      # or: ninja -C build-vision maya-vision

## 2. The run config's entries

    "args": [ ..., "--vision" ],
    "vision": {
      "exe": "/abs/path/build-vision/bin/maya-vision",
      "mmproj": "/abs/path/mmproj-Qwen4-35B-A3B-BF16.gguf",
      "gpu": true
    }

`"gpu": true` is REQUIRED for the expected behaviour: the encoder then starts when a
picture arrives, the engine lends it ~2 GB of VRAM from the expert cache (VLEND), and it
ends after the request, refilling the lent experts in ~200 ms.

Without `"gpu"`, the server starts the encoder at boot in resident mode: it loaded, then
wedged burning 180-380% CPU while warming up with the model already filling the cards, and
image requests queued behind it. Do not use resident mode on GPUs this full.

## 3. What to expect

The ready line says `images on`. A 128px synthetic image answers in ~8 s end to end
(encoder start + encode + 46-token prompt read + the answer); a 512px one is also ~8 s
(286 prompt tokens, ~80 tok/s prompt read). The encoder prints a load_hparams note that
Qwen-VL models want at least 1024 image tokens for grounding/OCR tasks; the serve path
does not expose `--image-min-tokens` yet, so rich-image grounding may be conservative -
expose it in strata_vision.cpp + the config if needed.

## 4. Verifying without a UI

    B64=$(base64 -w0 test.png)
    curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d \
      '{"model":"MODEL","messages":[{"role":"user","content":[
         {"type":"text","text":"Describe the image briefly."},
         {"type":"image_url","image_url":{"url":"data:image/png;base64,'"$B64"'"}}]}],
        "max_tokens":300}'

The engine log shows the lend cycle: `the vision encoder gets 2.09 GB of VRAM: ... 320
experts out` then `the vision encoder's VRAM is back: 320 experts (1.88 GB) refilled`.
