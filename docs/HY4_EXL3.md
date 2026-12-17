# Hy4-Flash with the experts of an EXL3 model

`./maya.sh --experts FOLDER` starts Hy4-Flash with the routed experts of an EXL3 model. Everything else (the other
matrices, the n-gram tables, the drafter, pictures) still comes from the Maya size you set up before, so both model
folders have to stay.

**Needed:** Hy4-Flash set up once (`./maya.sh --setup --model hy4-flash-maya-s`), an NVIDIA card from the RTX 30 series
on, and an EXL3 model of Hy4-Flash whose routed experts have 1.5, 2, 2.5 or 3 bits (each layer may have its own).

## What it does not run on

- AMD and Intel GPUs, and NVIDIA cards older than the RTX 30 series: the start is refused and says why.
- Other bitrates than 1.5, 2, 2.5 and 3, and other codebooks than mul1 (EXL3's default): refused.
- Experts that do not fit into VRAM are computed by the CPU, and that needs AVX2, FMA and F16C. Without them such a
  start is refused.
- RAM: the experts outside VRAM are read from RAM, about 14 GB with K 2.5 on two 24 GB cards. With less RAM it runs, but
  reads from the drive while it answers, which is much slower. The start says how much is needed.
- Pages locked in RAM: the GPUs copy experts straight from the model file's pages in RAM, at most 30% of the RAM
  (`HY4_STREAM_DMA_MB=N`: at most N MB, `0`: none). That much less RAM is left for other programs while it runs.

## Download: leave the n-gram file out

An EXL3 model of Hy4-Flash has its n-gram tables in a file of their own, `ngram_embedding.safetensors`. Maya takes them
from the size you set up and never reads this file, so it need not be downloaded: 64.7 GB less in the model looked at.
For example turboderp's 2.5-bit model, 53.9 GB without it:

```bash
hf download turboderp/Hy4-flash-exl3 --revision sc_2.50bpw --exclude "ngram_embedding.safetensors" --local-dir Hy4-flash-exl3-2.50bpw
```

If you have the file already, it does no harm and can be deleted.

## Start

```bash
./maya.sh --experts Hy4-flash-exl3-2.50bpw
```

This writes an index of a few MB into `data/exl3` and a config of its own, copies nothing of the models, and starts.
Later `./maya.sh` alone asks which of your models to start. After a file of the EXL3 model was replaced, Maya refuses to
start until the first command has run again.
