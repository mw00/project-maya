# Hy4-Flash with the experts of an EXL3 model

`./maya.sh --experts FOLDER` starts Hy4-Flash with the routed experts of an EXL3 model. Everything else (the other
matrices, the n-gram tables, the drafter, pictures) still comes from the Maya size you set up before, so both model
folders have to stay.

**Needed:** Hy4-Flash set up once (`./maya.sh --setup --model hy4-flash-maya-s`), an NVIDIA card from the RTX 30 series
on, and an EXL3 model of Hy4-Flash whose routed experts have 2, 2.5 or 3 bits.

## Download: leave the n-gram file out

An EXL3 model of Hy4-Flash has its n-gram tables in a file of their own, `ngram_embedding.safetensors`. Maya takes them
from the size you set up and never reads this file, so it need not be downloaded: 64.7 GB less. For example
turboderp's 2.5-bit model, 53.9 GB without it:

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
