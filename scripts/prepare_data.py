"""Télécharge CIFAR-10 et l'écrit en .npy dans $HDDL_SCRATCH/data/cifar10/.

Usage : bash scripts/py.sh scripts/prepare_data.py
"""
from ijepa_kit.data import holdout_split, prepare_cifar10

out = prepare_cifar10()
bank, query = holdout_split()
print(out, "banque", len(bank), "requêtes", len(query))
