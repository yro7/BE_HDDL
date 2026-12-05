"""Exp 7: the public MAE and I-JEPA ViT-H/14 (ImageNet-1k), frozen, through our evaluation. An external check.

Do the robustness gaps at test time seen with our small ViT-S hold for large public models? Both checkpoints are
evaluated exactly like ours: frozen backbone, linear probe and kNN fitted on the clean Imagenette train, clean test
and the 19 x 5 corrupted tests (stored at 160 px, resized to 224 by augment.to_eval). Not a minimal pair: masking,
epochs (1600 vs 300) and recipe differ, so this checks external validity, not a cause.

  bash scripts/py.sh experiments/exp_7_pretrained_vith/run.py            # the 2 models, about 50 min each on an L40S
  bash scripts/py.sh experiments/exp_7_pretrained_vith/run.py --reeval   # redo the evals

MAE: timm's vit_huge_patch14_224.mae. I-JEPA: the official checkpoint (downloaded once into $TORCH_HOME, 10 GB),
loaded from its target_encoder, the EMA encoder the paper evaluates (timm would load the context encoder).
Output in results/runs/; checkpoint stubs and feature cache in $HDDL_RUNS/exp_7_pretrained_vith/<run>/.
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import torch  # noqa: E402

from ssl_kit import features, models, runs  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402

IJEPA_URL = "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar"
TORCH_HOME = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))
IJEPA_H14 = TORCH_HOME / "hub" / "checkpoints" / Path(IJEPA_URL).name
MODELS = {  # run name -> Adapter arguments
    "mae_vith14_in1k": dict(name="vit_huge_patch14_224.mae"),
    "ijepa_vith14_in1k": dict(name="vit_huge_patch14_gap_224", weights=IJEPA_H14, key="target_encoder"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reeval", action="store_true", help="redo the evals")
    a = ap.parse_args()

    features.BS = 128  # ViT-H at 224 px: small batches, so it can share the GPU with a training run
    q = runs.Queue()
    for run_name, spec in MODELS.items():
        with q.job(run_name):
            if "weights" in spec and not spec["weights"].exists():
                spec["weights"].parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(IJEPA_URL, str(spec["weights"]))
            r = runs.Run(HERE, run_name)
            if not r.ckpt.exists():
                models.save_pretrained(r.ckpt, res=224, dataset="imagenette", **spec)
            ev = evaluate(r, force=a.reeval)
            print(run_name, "clean linear", ev["clean"]["linear"], "knn", ev["clean"]["knn"], flush=True)
    q.finish()
