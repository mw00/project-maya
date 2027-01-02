# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/gguf-quant-blocks.md
"""Weight and companion pins from v1.2.48 (580ba5b5), maya.py and tools/*/download*.json.

GLM Flash used main plus SHA-256. Its matching commit and exact LFS sizes
are recorded here. The first digest is for the pinned download revision.
"""

from typing import NamedTuple


class Asset(NamedTuple):
    source: tuple[str, str]
    path: str
    size: int
    sha256: str
    role: str
    previous_sha256: str = ""

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[-1].removesuffix("_file")


QWEN_FITQ = ("peasantsmith/Qwen4-35B-A3B-FITQ", "8f084fb1dfc024bfffc2cb22fef8618a7b4f9eef")
QWEN_GGUF = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c")
QWEN4MOE_DRAFTER = ("peasantsmith/Qwen4-35B-A3B-Maya-GGUF", "0297d65f17075c2cffae431aecc988bc05bd722c")
IK2_WEIGHT = ("peasantsmith/Inkling-2-Mini-Maya-GGUF", "f5bef914e8098c2f9920f59050c80ea3f17a54a4")
IK2_UD = ("unsloth/Inkling-2-Mini-GGUF", "ae9327c5fbc7333116ba32eee78bb5d2bbefae4f")
IK2_VISION = ("peasantsmith/Inkling-2-Mini-Maya-GGUF", "7ab64bac7090c9f77df551ac0fac98119494a2a5")
IK2_DRAFTER = ("peasantsmith/Inkling-2-Mini-Maya-GGUF", "37027719327de5f574684b525ad88fe50c4ff222")
NEMOCHONK_WEIGHT = ("peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF", "77b6990f864d6be50f7f81b60634a82dde1594b8")
NEMOCHONK_VISION = ("peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF", "f8440a01dc6b9e546ccb53e55a2a86999c087141")
GLM53_WEIGHT = ("peasantsmith/GLM-5.3-Flash-Maya-GGUF", "5e03901b041cb83facbf323b906751039062fbcd")
GLM53_DRAFTER = ("Anbeeld/GLM-5.3-Flash-DFlash2-GGUF", "f3569acb7f9cee95e66d24442d75536eb00ab842")
DS4_WEIGHT = ("peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF", "44a69fda788a7faacb54b71e49fdbe35244bcbaa")
DS4_WEIGHT_S = ("peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF", "318f8d53de5c915e23bdbf1c9cb1d5e7336a256e")
DS4_WEIGHT_M = ("peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF", "75dcbe9759e3632d0d36cc6a437942a9d284c213")
HY4_WEIGHT = ("peasantsmith/Hy4.1-Flash-Maya-GGUF", "d6f9a0ef1fe3d755888ebb8c3c2ece3e3e753e9d")
HY4_DRAFTER = ("peasantsmith/Hy4.1-Flash-Maya-GGUF", "0c76cf2bd643eb5106d80df41575f5f74373b809")

CATALOG: dict[str, dict[str, tuple[Asset, ...]]] = {
    "qwen4moe": {
        "FITQ": (
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/model.fitq", 30174578560,
                  "ef91c387f3003f36cdcaab18b8b9fbcbb5e8ffcf02da825b2d0b9f2c6a135955", "weight"),
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/config.json", 3831,
                  "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba", "sidecar"),
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/generation_config.json", 201,
                  "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc", "sidecar"),
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/tokenizer.json", 13305274,
                  "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", "sidecar"),
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/tokenizer_config.json", 8645,
                  "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9", "sidecar"),
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/chat_template.jinja", 11897,
                  "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", "sidecar"),
            Asset(QWEN_FITQ, "Qwen4-35B-A3B-FITQ-4.0bpw/LICENSE", 11544,
                  "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a", "sidecar"),
        ),
        "UD-IQ4_XS": (
            Asset(QWEN_GGUF, "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464,
                  "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", "weight",
                  "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
            Asset(QWEN_GGUF, "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240,
                  "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "weight"),
        ),
        "Q8_0": (
            Asset(QWEN_GGUF, "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 38232743776,
                  "f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8", "weight",
                  "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04"),
            Asset(QWEN_GGUF, "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", 21760487616,
                  "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e", "weight"),
        ),
        "common": (
            Asset(QWEN_GGUF, "mmproj-BF16.gguf", 902822144,
                  "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e", "vision"),
            Asset(QWEN4MOE_DRAFTER, "MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf", 2006805984,
                  "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6", "drafter"),
        ),
    },
    "ik2": {
        "Maya-L": (
            Asset(IK2_WEIGHT, "Maya-L/Inkling-2-Mini-Maya-L-NVFP4.gguf", 17629759680,
                  "1945d7b212601f429ef9dc4f6b8208062f3b9f22a1ebbdc1665373f412ebf54a", "weight"),
        ),
        "UD-Q4_K_XL": (
            Asset(IK2_UD, "Inkling-2-Mini-UD-Q4_K_XL.gguf", 17629759456,
                  "e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15", "weight"),
        ),
        "common": (
            Asset(IK2_VISION, "vision/mmproj-Inkling-2-Mini-BF16.gguf", 641805760,
                  "2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7", "vision"),
            Asset(IK2_DRAFTER, "drafter/dspark-Inkling-2-Mini-Q8_0.gguf", 402278560,
                  "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773", "drafter"),
        ),
    },
    "nemochonk": {
        "Maya-XS": (
            Asset(NEMOCHONK_WEIGHT, "Maya-XS/NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf", 28444141024,
                  "d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d", "weight"),
        ),
        "Maya-S": (
            Asset(NEMOCHONK_WEIGHT, "Maya-S/NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf", 38628042176,
                  "72fc45471a23d6ff9d7304a3f76f75dcf0daf467035b008d39fb2adc474fdd86", "weight"),
        ),
        "Maya-M": (
            Asset(NEMOCHONK_WEIGHT, "Maya-M/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf", 44439694368,
                  "c2afe4bb13be7054a80157b44d08cba43b4bdc80a8510599bda156ade72867cf", "weight"),
            Asset(NEMOCHONK_WEIGHT, "Maya-M/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00002-of-00002.gguf", 1486456320,
                  "ed452dcadc52b7f4b52e8201aea7e4862c13f3bc04f2c29de4bfe8814045ae9f", "weight"),
        ),
        "Maya-L": (
            Asset(NEMOCHONK_WEIGHT, "Maya-L/NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf", 44087605248,
                  "5fe92c8eb2f4e664bfa79fd3c8befbe892fda778731b909708d7621f3c04080d", "weight"),
            Asset(NEMOCHONK_WEIGHT, "Maya-L/NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf", 15873604288,
                  "6680ddce9491ef6bae06fd090137b524b89076b00cef831866d6c0553e2439d1", "weight"),
        ),
        "common": (
            Asset(NEMOCHONK_VISION, "vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", 3339266208,
                  "6086fe4e1ac8693e1dcd1f702e3d61e35cddf2646f240ca47c24044270642f98", "vision"),
        ),
    },
    "glm53": {
        "Maya-S": (
            Asset(GLM53_WEIGHT, "Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf", 47835993056,
                  "e56ef50efd71d81ddf6249e08bd2ef5af96ed348c2b7a004491d46168d0ecaa7", "weight",
                  "a507f2b7b25e04624ee55c631d3b281caea7cfffc747e5247970cd5a7ea91b3f"),
            Asset(GLM53_WEIGHT, "Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00002-of-00003.gguf", 47797478080,
                  "2d65d88a69f8dc124c8d24bd33b33161ddab218918b4253ad4f500aeede84df5", "weight"),
            Asset(GLM53_WEIGHT, "Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00003-of-00003.gguf", 835121120,
                  "a6a981c4fee7a53d78bdbd97d8f465d48ddf439cf938ff90617f395e0351b5a6", "weight"),
        ),
        "common": (
            Asset(GLM53_WEIGHT, "vision/mmproj-GLM-5.3-Flash-F16.gguf", 1128046944,
                  "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882", "vision"),
            Asset(GLM53_WEIGHT, "vision/GLM-5.3-Flash-vocab.gguf", 9426880,
                  "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912", "vision"),
            Asset(GLM53_DRAFTER, "GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", 697017248,
                  "f4158ffb805b26c4fe439669c2009908a80ea89e1576ecea4d03eaded18f017c", "drafter"),
        ),
        "Maya-M": (
            Asset(GLM53_WEIGHT, "Maya-M/GLM-5.3-Flash-Maya-M-IQ2_S-00001-of-00003.gguf", 47678327584,
                  "3f740d1b1022b4a0ddad50cd861bb071dd415bde94afa1292d0476641186c638", "weight",
                  "3ac0f066ec45af3432d59b33de49bdfb29156432b627240b35769c7d02cc6c02"),
            Asset(GLM53_WEIGHT, "Maya-M/GLM-5.3-Flash-Maya-M-IQ2_S-00002-of-00003.gguf", 47820244896,
                  "285951d2afa0cd98285b03d0dc4aa68d83daf1a6f4a2594fe40b0cdd27ade485", "weight"),
            Asset(GLM53_WEIGHT, "Maya-M/GLM-5.3-Flash-Maya-M-IQ2_S-00003-of-00003.gguf", 20504990688,
                  "ebf1ce713f71207747e10eeebed87597969d8b5e1d9dd817420d2c2f7ca51e0e", "weight"),
        ),
    },
    "ds4": {
        "Maya-XS": (
            Asset(DS4_WEIGHT, "Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00001-of-00005.gguf", 47592530496,
                  "ed566685e50f25c854979ef00038eb2759f141a7c9803fbd32d1e3b9d8ace932", "weight"),
            Asset(DS4_WEIGHT, "Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00002-of-00005.gguf", 47886741408,
                  "572adff86855eae959c7047c7aa24dbc3db54a03569464b708dbe90c730c7fe7", "weight"),
            Asset(DS4_WEIGHT, "Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00003-of-00005.gguf", 21359426432,
                  "3b06f4d595663b54998d3a819d88d90bf29a39617a21cf616cb2c2f25652f5df", "weight"),
            Asset(DS4_WEIGHT, "Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf", 80641295472,
                  "eb5522d10145c7fe7a292fd80d192d04695405ad875e17c33d224395d366d20a", "weight"),
            Asset(DS4_WEIGHT, "Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf", 80643503412,
                  "f8312f9dbc60ce6442840e0dc6c3bb34c8d57b7d171d5fffc0e68a0a8d81f72c", "weight"),
            Asset(DS4_WEIGHT, "dspark/dspark-xs2.bin", 4251725568,
                  "eaed5796673b77b0b59fec15c05fa29e85dbecebbe6c8251cad0cf51043e8b9b", "drafter"),
            Asset(DS4_WEIGHT, "dspark/dspark-xs2.json", 99146,
                  "56d47ad12d6548a8d3d50a79be96451411f18d5b77064de7b8544bb2da22988f", "drafter"),
        ),
        "Maya-S": (
            Asset(DS4_WEIGHT_S, "Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00001-of-00006.gguf", 47502366464,
                  "75cd5c01adbb889bb8c47654c4abadfa6db3cf59137e6f1f3a2220379f033b10", "weight"),
            Asset(DS4_WEIGHT_S, "Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00002-of-00006.gguf", 47964269056,
                  "d02610e6190d5d9c3c5479d39f7d812904a994dd8e3d0d77e0d932f32f565bb0", "weight"),
            Asset(DS4_WEIGHT_S, "Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00003-of-00006.gguf", 47955645344,
                  "6c7606e90bc4e247f4b432dbda2c15c9fe79d25720e229774e9e9621795708a3", "weight"),
            Asset(DS4_WEIGHT_S, "Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00004-of-00006.gguf", 5893087808,
                  "3ba2b18527180c9205ef79946f184ad86cd5c3e9c2321e1e3acea43938a36405", "weight"),
            Asset(DS4_WEIGHT_S, "Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00006.gguf", 80641295472,
                  "8eed2ce41ba40ac28459bbecb7973ed6b4fb3973a1900cad31e9baa29eec3e71", "weight"),
            Asset(DS4_WEIGHT_S, "Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00006-of-00006.gguf", 80643503412,
                  "98b00639b9d132890c37f01d899e9461d1fc5467e42601022d9840c19055ef2d", "weight"),
            Asset(DS4_WEIGHT, "dspark/dspark-xs2.bin", 4251725568,
                  "eaed5796673b77b0b59fec15c05fa29e85dbecebbe6c8251cad0cf51043e8b9b", "drafter"),
            Asset(DS4_WEIGHT, "dspark/dspark-xs2.json", 99146,
                  "56d47ad12d6548a8d3d50a79be96451411f18d5b77064de7b8544bb2da22988f", "drafter"),
        ),
        "Maya-M": (
            Asset(DS4_WEIGHT_M, "Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00001-of-00006.gguf", 47707670112,
                  "b7787adac89be66b6b41f4234ab53c241d0fc6f1fba74a50ff972e22ae365a66", "weight"),
            Asset(DS4_WEIGHT_M, "Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00002-of-00006.gguf", 47979694464,
                  "3aae760d3bdd7c6189537c9f295926e2e071bccfbba22d5d14cd826e266c6fc4", "weight"),
            Asset(DS4_WEIGHT_M, "Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00003-of-00006.gguf", 47976969120,
                  "fde31aecc348d2b5f94686c198a265d8c65652a2b9d03ce93a6926a3548cbcd2", "weight"),
            Asset(DS4_WEIGHT_M, "Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00004-of-00006.gguf", 28300276576,
                  "90e0486655b8154022f6c8c33dfce18d3c3bcdd1824a4f405c7e4e7ceeb6961e", "weight"),
            Asset(DS4_WEIGHT_M, "Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00005-of-00006.gguf", 80641295472,
                  "8eed2ce41ba40ac28459bbecb7973ed6b4fb3973a1900cad31e9baa29eec3e71", "weight"),
            Asset(DS4_WEIGHT_M, "Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00006-of-00006.gguf", 80643503412,
                  "98b00639b9d132890c37f01d899e9461d1fc5467e42601022d9840c19055ef2d", "weight"),
            Asset(DS4_WEIGHT, "dspark/dspark-xs2.bin", 4251725568,
                  "eaed5796673b77b0b59fec15c05fa29e85dbecebbe6c8251cad0cf51043e8b9b", "drafter"),
            Asset(DS4_WEIGHT, "dspark/dspark-xs2.json", 99146,
                  "56d47ad12d6548a8d3d50a79be96451411f18d5b77064de7b8544bb2da22988f", "drafter"),
        ),
        "common": (
            Asset(DS4_WEIGHT, "vision/vision.bin", 970536960,
                  "7933b9cc8c44b3965e3cdf627e7060ab7354c19b053333547241ba92d011b359", "vision"),
            Asset(DS4_WEIGHT, "vision/vision.json", 19786,
                  "fa968b76e39e749f7d4a7095eaaceb2b9f38ac1a1844fa77521a6d76c7bdaedb", "vision"),
        ),
    },
    "hy4": {
        "Maya-XS-8GB": (
            Asset(HY4_WEIGHT, "Maya-XS-8GB/Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file", 43565100064,
                  "63dc212300285ae74f78e26cf0b58f0bc9b38b4f3c32f4ec0196beb340f4e02f", "weight"),
        ),
        "Maya-S": (
            Asset(HY4_WEIGHT, "Maya-S/Hy4.1-Flash-Maya-S-IQ2_S-00001-of-00002.gguf", 52970756128,
                  "2735a8f7fcb677122e5724da64f1b05392de485030a4930e67e165931157fa60", "weight"),
        ),
        "Maya-M": (
            Asset(HY4_WEIGHT, "Maya-M/Hy4.1-Flash-Maya-M-IQ3_XXS-00001-of-00002.gguf", 68391812128,
                  "74345fbd36f7fc3fdf744f73ec8384d1b63e1390287a8c41e52f37fa2194d1f8", "weight"),
        ),
        "Maya-L": (
            Asset(HY4_WEIGHT, "Maya-L/Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf", 89512229920,
                  "d5ba87e833d55151d1281e9ad7952263551362dfbeb1c456395b0d91f087cccb", "weight"),
        ),
        "common": (
            Asset(HY4_WEIGHT, "Engram/Hy4.1-Flash-engram-00002-of-00002.gguf_file", 63360616160,
                  "c05b98537a3753f2084b158a028435f0df41edf52452a21344790a17868def88", "weight"),
            Asset(HY4_WEIGHT, "Engram/Hy4.1-Flash-engram-scales.bf16", 1320012832,
                  "93d1419ee6328e04dcbcc9e1a68028022c5336d3dd9336c6f7f8aac376ba503d", "sidecar"),
            Asset(HY4_WEIGHT, "vision/mmproj-Hy4.1-Flash.gguf", 784524128,
                  "5fc9852580978978cff90a49485b3ad0d8d4daf6c8970114bcedc4e694895d44", "vision"),
            Asset(HY4_DRAFTER, "drafter/Hy4.1-Flash-drafter.dfly2", 703016096,
                  "364ffbb0d5e0eec7c6276dccf808f1edb1f8b9850acf97af63306253b7baa226", "drafter"),
        ),
    },
}
