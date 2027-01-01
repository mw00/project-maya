# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""GLM-5.3-Flash EXL3 identity checks for the glm5_3 model type."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from maya_app import registry


FLASH = {
    "format": "exl3",
    "architecture": "glm5_3",
    "block_count": 45,
    "expert_count": 288,
}


class Glm53AliasTests(unittest.TestCase):
    def test_exl3_metadata(self):
        self.assertEqual(
            registry.validate_model_variant(metadata=FLASH, require_positive_evidence=True),
            "glm53",
        )

    def test_indexed_safetensors_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"model_type": "glm5_3", "num_hidden_layers": 45, "num_experts": 288}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

            shard = root / "model-00001-of-00001.safetensors"
            tensor = "model.norm.weight"
            index = {"weight_map": {tensor: shard.name}}
            (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
            header = json.dumps({
                tensor: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            }).encode("utf-8")
            header += b" " * (-len(header) % 8)
            shard.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))

            identity = registry.inspect_safetensors_identity(root)
            self.assertIsNotNone(identity)
            for key, value in FLASH.items():
                self.assertEqual(identity[key], value)
            self.assertEqual(
                registry.validate_model_variant(file_path=root, require_positive_evidence=True),
                "glm53",
            )

    def test_invalid_flash_geometry(self):
        for change in ({"expert_count": 256}, {"block_count": 78}):
            with self.subTest(**change), self.assertRaises(registry.OutOfScopeModelError):
                registry.validate_model_variant(
                    metadata={**FLASH, **change}, require_positive_evidence=True
                )

    def test_unknown_architecture(self):
        with self.assertRaisesRegex(registry.RegistryError, "unsupported model architecture"):
            registry.validate_model_variant(
                metadata={**FLASH, "architecture": "glm5_30"}, require_positive_evidence=True
            )
