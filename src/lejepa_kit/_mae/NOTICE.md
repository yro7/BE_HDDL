Code copied from https://github.com/facebookresearch/mae (commit efb2a8062c206524e35e47d04501ed4f544c0ae8),
license CC BY-NC 4.0 (see LICENSE): non-commercial use, attribution to Meta Platforms, Inc.

Files copied as is, except for the patches listed here:
- models_mae.py  (models_mae.py): import made relative; `qk_scale=None` removed from the two `Block(...)` calls
                  (timm >= 1.0 no longer has that argument, the official code pins timm 0.3.2)
- pos_embed.py   (util/pos_embed.py): `np.float` replaced by `float` (removed in numpy >= 1.24)
- lr_sched.py    (util/lr_sched.py, kept to test our schedule against it)
