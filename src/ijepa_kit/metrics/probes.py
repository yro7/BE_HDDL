"""Performance sur la tâche : kNN, linear probe, online probe.

Le probe est entraîné une fois sur le train propre, puis appliqué à tous les jeux de test.
Sa recette (figée à la fin du pilote) est écrite dans chaque JSON.
L'online probe sert au suivi pendant l'entraînement -> il sous-estime le probe final.
"""
import torch
import torch.nn.functional as F

LINEAR_RECIPE = {"epochs": 100, "batch_size": 1024, "lr": 1e-3, "weight_decay": 1e-4, "standardize": True}


@torch.no_grad()
def knn_predict(bank, bank_y, query, k: int = 20, t: float = 0.07, num_classes: int = 10, chunk: int = 1000):
    """kNN pondéré (similarité cosinus, vote pondéré exp(sim / t)). Tenseurs sur le même device."""
    bank = F.normalize(bank, dim=1)
    query = F.normalize(query, dim=1)
    preds = []
    for i in range(0, len(query), chunk):
        sim = query[i:i + chunk] @ bank.T
        top_sim, top_idx = sim.topk(k, dim=1)
        w = (top_sim / t).exp()
        votes = torch.zeros(len(top_sim), num_classes, device=bank.device)
        votes.scatter_add_(1, bank_y[top_idx], w)
        preds.append(votes.argmax(1))
    return torch.cat(preds)


def knn_accuracy(bank, bank_y, query, query_y, **kw) -> float:
    return (knn_predict(bank, bank_y, query, **kw) == query_y).float().mean().item()


class LinearProbe:
    """Sonde linéaire sur features gelées. Les features sont standardisées avec les statistiques du train propre."""

    def __init__(self, recipe: dict = LINEAR_RECIPE, num_classes: int = 10, seed: int = 0):
        self.recipe, self.num_classes, self.seed = recipe, num_classes, seed

    def fit(self, feat, y):
        r = self.recipe
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        self.mean, self.std = feat.mean(0, keepdim=True), feat.std(0, keepdim=True) + 1e-6
        x = (feat - self.mean) / self.std
        self.lin = torch.nn.Linear(x.shape[1], self.num_classes).to(x.device)
        opt = torch.optim.AdamW(self.lin.parameters(), lr=r["lr"], weight_decay=r["weight_decay"])
        steps = r["epochs"] * ((len(x) + r["batch_size"] - 1) // r["batch_size"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(r["epochs"]):
            perm = torch.randperm(len(x), generator=g).to(x.device)
            for i in range(0, len(x), r["batch_size"]):
                idx = perm[i:i + r["batch_size"]]
                loss = F.cross_entropy(self.lin(x[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        return self

    @torch.no_grad()
    def predict(self, feat):
        return self.lin((feat - self.mean) / self.std).argmax(1)

    def accuracy(self, feat, y) -> float:
        return (self.predict(feat) == y).float().mean().item()
