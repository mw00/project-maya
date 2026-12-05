# exllamav3 oracle for maya-qwen4moe's EXL3 support

`make_exl3_goldens.py` runs [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT, Copyright (c) 2025
turboderp) on the EXL3 quant of Qwen4-35B-A3B and writes `tests/qwen4moe/exl3_goldens.json`: decoded tiles of every
codebook, one matrix through its Hadamard transforms, and n-gram ring rows, which `tests/qwen4moe/test_exl3.cpp`
checks the engine's decoders against. It needs exllamav3's CUDA extension and a GPU; the test needs only the JSON.

    CUDA_VISIBLE_DEVICES=0 python make_exl3_goldens.py /path/to/Qwen4-35B-A3B-exl3-4.0bpw tests/qwen4moe/exl3_goldens.json

Used with exllamav3 v1.7.0 (dev f7e6a55c) and needmorevramog/Qwen4-35B-A3B-exl3-4.0bpw at 7ac74e66.
