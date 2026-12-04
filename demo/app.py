"""Hugging Face demo: one Imagenette image, a corruption, and what 6 models recognize in it.

MAE, I-JEPA and LeJEPA, each trained on clean images and on images with gaussian noise (severity 5, p = 1).
Backbone frozen + the linear probe fitted on the clean train set, as in the evaluation of the project.
The corrupted image is exactly the one of the corrupted test set (same function, same seed).

Locally, from the root of the repo:  python demo/app.py   (after demo/export.py)
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]  # on the Space ssl_kit sits next to app.py, in the repo in src/
from ssl_kit import corrupt, models  # noqa: E402
from ssl_kit.augment import to_eval  # noqa: E402

torch.set_grad_enabled(False)

CLASSES = ("tanche", "springer anglais", "lecteur de cassettes", "tronçonneuse", "église", "cor d'harmonie",
           "camion poubelle", "pompe à essence", "balle de golf", "parachute")
CORRUPTIONS = {
    "gaussian_noise": "bruit gaussien (vu à l'entraînement)", "shot_noise": "bruit de grenaille",
    "impulse_noise": "bruit poivre et sel", "speckle_noise": "bruit de chatoiement",
    "defocus_blur": "flou de mise au point", "glass_blur": "flou de verre dépoli", "motion_blur": "flou de bougé",
    "zoom_blur": "flou de zoom", "gaussian_blur": "flou gaussien", "snow": "neige", "frost": "givre",
    "fog": "brouillard", "spatter": "éclaboussures", "brightness": "luminosité", "contrast": "contraste",
    "saturate": "saturation", "elastic_transform": "déformation élastique", "pixelate": "pixellisation",
    "jpeg_compression": "compression JPEG",
}
METHODS = {"mae": ("MAE", "reconstruit les pixels"), "ijepa": ("I-JEPA", "prédit des embeddings"),
           "lejepa": ("LeJEPA", "embeddings + vues augmentées")}
TRAINS = {"propre": "entraîné sur images propres", "bruit": "entraîné sur images bruitées"}
GALLERY_JSON = HERE / "images" / "gallery.json"
GALLERY = json.loads(GALLERY_JSON.read_text()) if GALLERY_JSON.exists() else []  # empty until export.py ran


def load(key):
    path = HERE / "models" / f"{key}.pt"
    if not path.exists():
        return None
    net, cfg = models.load(path, device="cpu")
    w = torch.load(path, map_location="cpu", weights_only=False)["probe"]
    probe = nn.Sequential(nn.LayerNorm(w["0.weight"].shape[0]), nn.Linear(*w["1.weight"].shape[::-1]))
    probe.load_state_dict(w)
    return net, probe.eval(), cfg["res"]


MODELS = {f"{m}_{t}": load(f"{m}_{t}") for m in METHODS for t in TRAINS}


@lru_cache(maxsize=256)
def corrupted(g, corruption, severity):
    """The image of the corrupted test set: same function and seed as corrupt.test_set."""
    img = np.array(Image.open(HERE / "images" / GALLERY[g]["file"]).convert("RGB"))
    if severity == 0:
        return img
    return corrupt.one(img, corruption, severity, corrupt.TEST_SEED, GALLERY[g]["test_index"], "test")


def predict(model, img):
    net, probe, res = model
    x = to_eval(torch.from_numpy(img).permute(2, 0, 1)[None], res)
    p = probe(net.features(x)[0]).softmax(1)[0]
    k = int(p.argmax())
    return k, float(p[k])


def card(model, img, label):
    if model is None:
        return '<div class="card off">modèle non exporté</div>'
    k, conf = predict(model, img)
    ok = k == label
    return (f'<div class="card {"ok" if ok else "ko"}"><span class="mark">{"✓" if ok else "✗"}</span>'
            f'<span class="pred">{CLASSES[k]}</span><span class="conf">{conf:.0%}</span></div>')


def run(g, corruption, severity):
    label = GALLERY[g]["label"]
    img = corrupted(g, corruption, int(severity))
    rows = "".join(
        f'<tr><th><b>{name}</b><br><small>{what}</small></th>'
        + "".join(f"<td>{card(MODELS[f'{m}_{t}'], img, label)}</td>" for t in TRAINS) + "</tr>"
        for m, (name, what) in METHODS.items())
    head = "".join(f"<th>{t}</th>" for t in TRAINS.values())
    html = (f'<p class="truth">Bonne réponse : <b>{CLASSES[label]}</b></p>'
            f'<table class="grid"><tr><th></th>{head}</tr>{rows}</table>')
    return Image.fromarray(img).resize((320, 320), Image.NEAREST), html


CSS = """
.grid {width: 100%; border-collapse: separate; border-spacing: 8px; border: none !important;}
.grid th, .grid td {border: none !important; background: transparent !important; padding: 0 !important;}
.grid th {text-align: left; font-weight: normal; color: #444; vertical-align: middle;}
.grid small {color: #777;}
.card {display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-radius: 10px; font-size: 16px;}
.card.ok {background: #e6f4ea; color: #1e6b34;}
.card.ko {background: #fdeaea; color: #a42424;}
.card.off {background: #f2f2f2; color: #888;}
.card .mark {font-size: 20px; font-weight: bold;}
.card .pred {flex: 1;}
.card .conf {font-variant-numeric: tabular-nums; color: #555;}
.truth {font-size: 16px;}
"""
LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); window.location.href = url.href; }
}"""

with gr.Blocks(title="Une image abîmée, six modèles") as demo:
    gr.Markdown(
        "# Une image abîmée, six modèles\n"
        "Choisis une image, abîme-la, et regarde ce que chaque modèle y reconnaît.\n\n"
        "Les trois modèles ont appris à voir **sans étiquettes**. Le MAE apprend en reconstruisant les pixels "
        "cachés d'une image ; I-JEPA et LeJEPA en prédisant une représentation abstraite (un *embedding*) au lieu "
        "des pixels. Chacun existe en deux versions : entraînée sur des images propres, ou sur des images couvertes "
        "de bruit gaussien. Ensuite, une même petite couche apprend les 10 classes sur des images propres.")
    if not GALLERY:
        gr.Markdown("**Démo en préparation** : les modèles et les images n'ont pas encore été envoyés.")
    else:
        sel = gr.State(0)
        gallery = gr.Gallery([str(HERE / "images" / g["file"]) for g in GALLERY], columns=10, height=150,
                             allow_preview=False, object_fit="cover", label="Images du test (une par classe)")
        with gr.Row():
            with gr.Column(scale=2):
                corruption = gr.Dropdown([(v, k) for k, v in CORRUPTIONS.items()], value="gaussian_noise",
                                         label="Corruption")
                severity = gr.Slider(0, 5, value=3, step=1, label="Sévérité (0 = image intacte)")
                shown = gr.Image(label="Ce que voient les modèles", interactive=False, height=320)
            with gr.Column(scale=3):
                result = gr.HTML()

        def pick(evt: gr.SelectData):
            return evt.index

        gallery.select(pick, None, sel).then(run, [sel, corruption, severity], [shown, result])
        corruption.change(run, [sel, corruption, severity], [shown, result])
        severity.release(run, [sel, corruption, severity], [shown, result])
        demo.load(run, [sel, corruption, severity], [shown, result])

    gr.Markdown(
        "**Ce que montre le projet.** Entraînés sur du bruit, les modèles qui prédisent des embeddings apprennent "
        "à l'ignorer (au bruit le plus fort, LeJEPA passe de 32 % à 76 % de bonnes réponses, I-JEPA de 28 % à "
        "57 %), le MAE non (17 % → 18 %). Le gain se paie sur d'autres corruptions, comme le brouillard ou le "
        "contraste : essaie-les.\n\n"
        "Une image ne fait pas une statistique : les chiffres ci-dessus portent sur les 3 925 images du test, "
        "19 corruptions et 5 sévérités. Code et résultats : "
        "[github.com/yro7/BE_HDDL](https://github.com/yro7/BE_HDDL). "
        "MAE et I-JEPA reprennent le code de Meta (licence CC BY-NC 4.0).")

if __name__ == "__main__":
    demo.launch(css=CSS, js=LIGHT, theme=gr.themes.Soft())
