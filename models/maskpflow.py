"""SciMo-Bench models file for MaskPflow (models_file=<this file>; see the MaskPflow README).

Paths come from the environment of the call:
  MASKPFLOW_CKPTS  the released checkpoints (Hugging Face repo download): v1/ and v2/, each with
                   model.safetensors + config.json
  HEP4M_DATA       folder with Tokenized/val (the events) and Checkpoints/<truthpart VQ-VAE>

- maskpflow_v2       count-first decoding (one pass fixes the number of particles, then only
                     those slots are decoded, NULL slots dropped): the v2 recipe. v2 is decoded
                     count-first only: with NULL counting it overpredicts by ~5 particles.
- maskpflow_v1_null  standard MaskedGIT decoding (every slot decoded, NULL slots empty).
Both argmax, T = 16, linear schedule. The class is maskpflow.predictor:MaskPflow.
"""

import os

from scimo_bench.configs.models import add_model, add_type

CKPTS = os.environ.get("MASKPFLOW_CKPTS", "")
DATA = os.environ.get("HEP4M_DATA", "")
BASE = dict(
    mode="argmax", multiplicity="model", seed=0, T=16, schedule="linear", count_threshold=0.5
)

# pad_multiple 16: few distinct shapes
# (on MI300A each new fp32 shape costs ~1 s of kernel selection)
add_type(
    "maskpflow",
    family="masked",
    model="maskpflow.predictor:MaskPflow",
    env="perf",
    options=dict(
        data_dir=f"{DATA}/Tokenized/val",
        vqvae_dir=f"{DATA}/Checkpoints/vqxtrpartx128x8x1xxx3hty86rc6e3c",
        pad_multiple=16,
    ),
)

add_model(
    "maskpflow_v2",
    type="maskpflow",
    label="MaskPflow v2",
    checkpoint=f"{CKPTS}/v2",
    generation=dict(BASE, count="first", drop_null=True),
)
add_model(
    "maskpflow_v1_null",
    type="maskpflow",
    label="MaskPflow v1 (NULL count)",
    checkpoint=f"{CKPTS}/v1",
    generation=dict(BASE, count="null", drop_null=False),
)
