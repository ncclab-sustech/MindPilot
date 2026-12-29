"""Pool retrieval step shared by the closed-loop benchmarks (Tables A.3 and A.4)."""

import numpy as np
import torch
import torch.nn.functional as F


def sample_parent_neighbors(parent_embeds, pool_embeds, pool_paths, used_paths, top_k=10):
    """
    For each parent, draw one unused pool image from its top_k nearest neighbors in CLIP space.

    The only queries are the current parents, so nothing about the target image can enter here.
    pool_embeds[i] must be the CLIP embedding of pool_paths[i]. The chosen paths are returned
    and added to used_paths.
    """
    if len(pool_embeds) != len(pool_paths):
        raise ValueError(f"{len(pool_embeds)} pool embeddings for {len(pool_paths)} pool images")

    parents = F.normalize(parent_embeds.float().cpu(), p=2, dim=1)
    pool = F.normalize(pool_embeds.float().cpu(), p=2, dim=1)
    similarity = torch.mm(parents, pool.t()).numpy()

    chosen_paths = []
    for parent_similarity in similarity:
        available = [i for i, path in enumerate(pool_paths) if path not in used_paths]
        if not available:
            break
        nearest = sorted(available, key=lambda i: parent_similarity[i], reverse=True)[:top_k]
        path = pool_paths[np.random.choice(nearest)]
        chosen_paths.append(path)
        used_paths.add(path)
    return chosen_paths
