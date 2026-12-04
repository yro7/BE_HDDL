"""Résume le bench parallèle (bench_parallele.sh).

Débit agrégé = toutes les vues traitées par les k process / (fin du dernier - début du premier) : c'est
prudent, un process qui finit avant les autres ne gonfle pas le total.
TFLOPS = vues/s x FLOPs par vue (flops.py), à comparer aux 197 TFLOPS du matmul bf16 sur la carte.
Usage : bash scripts/py.sh experiments/exp_0_pilote/debit.py
"""

import json
import os
import statistics
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "results", "exp_0_pilote", "debit")
GFLOPS = {"resnet18": 3.51, "resnet50": 7.97}  # par vue, fwd + bwd, à 128 px (flops.py)
MATMUL = 197


def dmon(arch, tag):
    """Médiane de l'occupation SM et mémoire (%) sur les secondes où le GPU calcule vraiment."""
    p = os.path.join(D, f"dmon_{arch}_{tag}.txt")
    if not os.path.exists(p):
        return None, None
    rows = []
    for line in open(p):
        f = line.split()
        if f and not line.startswith("#") and f[1].isdigit():
            rows.append((int(f[1]), int(f[2])))
    top = max(r[0] for r in rows)
    busy = [r for r in rows if r[0] >= 0.5 * top]
    return statistics.median(r[0] for r in busy), statistics.median(r[1] for r in busy)


groups = defaultdict(list)
for line in open(os.path.join(D, "bench.jsonl")):
    r = json.loads(line)
    groups[(r["arch"], r["tag"])].append(r)

base = {}
print("arch      k  NHWC  s/pas (1 process)  vues/s total  gain  TFLOPS  % matmul  SM %  mém %  aug/pas  mémoire")
for (arch, tag), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[1][0]["channels_last"], x[1][0]["sync_n"])):
    k, cl = rs[0]["sync_n"], rs[0]["channels_last"]
    vues = sum(r["bs"] * r["V"] * (r["t1"] - r["t0"]) / r["step_s"] for r in rs)
    tot = vues / (max(r["t1"] for r in rs) - min(r["t0"] for r in rs))
    if k == 1:
        base[(arch, cl)] = tot
    tf = tot * GFLOPS[arch] / 1e3
    sm, mem = dmon(arch, tag)
    aug = f"{rs[0]['aug_s'] / rs[0]['step_s']:.0%}" if k == 1 else "-"
    print(f"{arch:9} {k}  {'oui' if cl else 'non':4}  {statistics.mean(r['step_s'] for r in rs):17.3f}  "
          f"{tot:12.0f}  {tot / base[(arch, cl)]:4.2f}  {tf:6.1f}  {tf / MATMUL:8.0%}  {sm:4}  {mem:5}  {aug:>7}  "
          f"{max(r['peak_mem_GB'] for r in rs):5.1f} Go")
