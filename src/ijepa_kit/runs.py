"""Sorties d'un run : JSON (config + métriques), log .jsonl par epoch, commit git.

Plus le skip-if-done : un run dont le JSON existe déjà n'est pas relancé.
Checkpoints dans $HDDL_RUNS/<run>/, JSON et logs légers dans $HDDL_RESULTS/<run>/ (à commiter).
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path


def run_dir(name: str) -> Path:
    d = Path(os.environ["HDDL_RUNS"]) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(name: str) -> Path:
    d = Path(os.environ["HDDL_RESULTS"]) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_done(name: str) -> bool:
    return (Path(os.environ["HDDL_RESULTS"]) / name / "result.json").exists()


def git_state() -> dict:
    """Commit local et empreinte du diff. Sur gpu2 le dépôt est copié sans .git : lit le fichier .git_state écrit par sync_gpu2.sh."""
    root = Path(os.environ["HDDL_ROOT"])
    try:
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        diff = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD"], text=True)
        diff += subprocess.check_output(["git", "-C", str(root), "ls-files", "-o", "--exclude-standard"], text=True)
        return {"commit": head, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16]}
    except Exception:
        f = root / ".git_state"
        return json.loads(f.read_text()) if f.exists() else {"commit": "unknown", "diff_sha256": "unknown"}


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2))
