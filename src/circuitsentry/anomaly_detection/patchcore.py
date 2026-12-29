"""PatchCore memory-bank coreset selection, JL projection, NN matching, and canonical reweighting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.random_projection import SparseRandomProjection


@dataclass(frozen=True)
class PatchCoreConfig:
    """Configuration for PatchCore memory-bank construction and scoring."""

    coreset_ratio: float = 0.01
    seed: int = 42
    nn_chunk_size: int = 4096
    gaussian_sigma: float = 4.0
    projection_dim: int | None = None  # e.g., 128 for JL SparseRandomProjection during coreset selection
    reweighting_enabled: bool = False
    reweight_neighbors: int = 9


def estimate_memory_bank_bytes(
    num_images: int,
    patches_per_image: int,
    embedding_dim: int,
    coreset_ratio: float,
    dtype_bytes: int = 4,
    projection_dim: int | None = None,
) -> dict[str, Any]:
    """Estimate raw, projected coreset-search, and retained full-dim memory-bank footprints."""
    total_raw_vectors = int(num_images * patches_per_image)
    raw_bytes = total_raw_vectors * embedding_dim * dtype_bytes
    coreset_vectors = max(1, int(round(total_raw_vectors * coreset_ratio)))
    coreset_bytes = coreset_vectors * embedding_dim * dtype_bytes
    proj_bytes = (
        total_raw_vectors * projection_dim * dtype_bytes
        if projection_dim is not None and projection_dim < embedding_dim
        else raw_bytes
    )
    return {
        "total_raw_vectors": total_raw_vectors,
        "raw_memory_mb": round(raw_bytes / (1024.0 * 1024.0), 3),
        "projected_search_mb": round(proj_bytes / (1024.0 * 1024.0), 3),
        "coreset_ratio": float(coreset_ratio),
        "coreset_vectors": coreset_vectors,
        "coreset_memory_mb": round(coreset_bytes / (1024.0 * 1024.0), 3),
        "embedding_dim": int(embedding_dim),
        "projection_dim": int(projection_dim) if projection_dim is not None else None,
    }


def build_jl_sparse_projection_matrix(
    input_dim: int,
    proj_dim: int,
    seed: int = 42,
) -> torch.Tensor:
    """Create a deterministic Johnson-Lindenstrauss SparseRandomProjection matrix (in_dim, proj_dim)."""
    if proj_dim <= 0 or proj_dim >= input_dim:
        raise ValueError(f"proj_dim must satisfy 0 < proj_dim < input_dim ({input_dim}), got {proj_dim}")
    srp = SparseRandomProjection(n_components=proj_dim, random_state=seed)
    srp.fit(np.zeros((1, input_dim), dtype=np.float32))
    # components_ has shape (proj_dim, input_dim); transpose to (input_dim, proj_dim)
    mat_t = srp.components_.T.toarray().astype(np.float32)
    return torch.from_numpy(mat_t).contiguous()


@torch.no_grad()
def project_embeddings_chunked(
    features: torch.Tensor,
    proj_dim: int,
    seed: int = 42,
    compute_device: torch.device | str | None = None,
    chunk_size: int = 65536,
) -> torch.Tensor:
    """Deterministically project float32 features into `proj_dim` dimensions for coreset search only."""
    in_dim = int(features.shape[1])
    proj_mat = build_jl_sparse_projection_matrix(input_dim=in_dim, proj_dim=proj_dim, seed=seed)
    dev = torch.device(compute_device) if compute_device is not None else features.device
    proj_mat_dev = proj_mat.to(dev, dtype=torch.float32)

    n_total = int(features.shape[0])
    out_chunks: list[torch.Tensor] = []
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        chunk = features[start:end].to(dev, dtype=torch.float32)
        out_chunks.append(chunk @ proj_mat_dev)
    return torch.cat(out_chunks, dim=0).contiguous()


@torch.no_grad()
def greedy_kcenter_coreset(
    features: torch.Tensor,
    coreset_ratio: float,
    seed: int = 42,
    compute_device: torch.device | str | None = None,
    proj_dim: int | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Select a deterministic greedy k-center coreset and return FULL-DIMENSIONAL embeddings.

    When `proj_dim` is provided and `< features.shape[1]`, JL SparseRandomProjection is used
    strictly to accelerate coreset index selection; retained bank vectors are always sliced
    from the original unprojected `features` tensor.
    """
    if features.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got {tuple(features.shape)}")
    if not (0.0 < coreset_ratio <= 1.0):
        raise ValueError(f"coreset_ratio must be in (0, 1], got {coreset_ratio}")

    n_total, in_dim = int(features.shape[0]), int(features.shape[1])
    target_k = max(1, min(n_total, int(round(n_total * coreset_ratio))))

    dev = torch.device(compute_device) if compute_device is not None else features.device

    if target_k == n_total:
        indices = np.arange(n_total, dtype=np.int64)
        return features.to(dev, dtype=torch.float32).clone(), indices

    if proj_dim is not None and proj_dim < in_dim:
        x_search = project_embeddings_chunked(
            features=features,
            proj_dim=int(proj_dim),
            seed=seed,
            compute_device=dev,
        )
    else:
        x_search = features.to(dev, dtype=torch.float32)

    rng = np.random.default_rng(seed)
    first_idx = int(rng.integers(0, n_total))

    x_norm2 = torch.sum(x_search * x_search, dim=1)  # (N,)
    min_dist2 = torch.full((n_total,), float("inf"), device=dev, dtype=torch.float32)
    selected_indices: list[int] = [first_idx]

    cur_idx = first_idx
    for _ in range(1, target_k):
        center = x_search[cur_idx]
        c_norm2 = x_norm2[cur_idx]
        dist2 = x_norm2 + c_norm2 - 2.0 * (x_search @ center)
        dist2.clamp_(min=0.0)
        min_dist2 = torch.minimum(min_dist2, dist2)
        min_dist2[cur_idx] = -1.0  # prevent re-selecting an existing center
        cur_idx = int(torch.argmax(min_dist2).item())
        selected_indices.append(cur_idx)

    idx_arr = np.asarray(selected_indices, dtype=np.int64)
    # Free search tensor before slicing original full-dimensional vectors onto device
    del x_search, x_norm2, min_dist2
    idx_tensor = torch.from_numpy(idx_arr).to(device=features.device, dtype=torch.long)
    selected_full = features.index_select(0, idx_tensor).to(dev, dtype=torch.float32).contiguous()
    return selected_full, idx_arr


@torch.no_grad()
def chunked_nearest_neighbor_search(
    query: torch.Tensor,
    bank: torch.Tensor,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact minimum Euclidean distance and nearest bank index per query vector."""
    if query.ndim != 2 or bank.ndim != 2:
        raise ValueError("query and bank must be 2D float32 tensors.")
    if query.shape[1] != bank.shape[1]:
        raise ValueError(f"Dimension mismatch: query {query.shape[1]} vs bank {bank.shape[1]}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    bank_f = bank.to(dtype=torch.float32)
    query_f = query.to(device=bank_f.device, dtype=torch.float32)
    n_query = int(query_f.shape[0])
    out_dists = torch.empty((n_query,), device=bank_f.device, dtype=torch.float32)
    out_indices = torch.empty((n_query,), device=bank_f.device, dtype=torch.long)

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        dists = torch.cdist(query_f[start:end], bank_f, p=2.0)
        min_d, min_idx = torch.min(dists, dim=1)
        out_dists[start:end] = min_d
        out_indices[start:end] = min_idx

    return out_dists, out_indices


@torch.no_grad()
def chunked_nearest_neighbor_distances(
    query: torch.Tensor,
    bank: torch.Tensor,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute exact minimum Euclidean distance from each query vector to `bank`."""
    min_d, _ = chunked_nearest_neighbor_search(query=query, bank=bank, chunk_size=chunk_size)
    return min_d


@torch.no_grad()
def compute_canonical_reweighted_scores(
    patch_embeddings: torch.Tensor,
    min_dists: torch.Tensor,
    min_bank_indices: torch.Tensor,
    memory_bank: torch.Tensor,
    batch_size: int,
    patches_per_image: int,
    reweight_neighbors: int = 9,
) -> np.ndarray:
    """Compute PatchCore image-level neighborhood-reweighted anomaly scores (Roth et al. 2022).

    For each image, identifies the highest-scoring query patch m^{test,*}, its nearest
    memory-bank vector m*, finds the `b` nearest neighbors of m* inside `memory_bank`,
    and computes:
        s = (1 - exp(||m^{test,*} - m*||) / sum_{m in N_b(m*)} exp(||m^{test,*} - m||)) * s*
    """
    if reweight_neighbors < 1:
        raise ValueError(f"reweight_neighbors must be >= 1, got {reweight_neighbors}")
    bank_dev = memory_bank.device
    flat_d = min_dists.reshape(batch_size, patches_per_image)
    flat_idx = min_bank_indices.reshape(batch_size, patches_per_image)
    x_grid = patch_embeddings.reshape(batch_size, patches_per_image, patch_embeddings.shape[1])

    max_pos = torch.argmax(flat_d, dim=1)
    k_nb = min(int(reweight_neighbors), int(memory_bank.shape[0]))
    scores = np.empty(batch_size, dtype=np.float64)

    for i in range(batch_size):
        p_pos = int(max_pos[i].item())
        d_star = float(flat_d[i, p_pos].item())
        m_star_idx = int(flat_idx[i, p_pos].item())

        if k_nb == 1:
            scores[i] = 0.0
            continue

        q_vec = x_grid[i, p_pos : p_pos + 1].to(bank_dev, dtype=torch.float32)
        m_star_vec = memory_bank[m_star_idx : m_star_idx + 1]
        # Nearest neighbors of m* in the memory bank (includes m* itself at distance 0)
        bank_dists_from_m_star = torch.cdist(m_star_vec, memory_bank, p=2.0).squeeze(0)
        nb_indices = torch.topk(bank_dists_from_m_star, k=k_nb, largest=False).indices
        nb_vecs = memory_bank.index_select(0, nb_indices)

        dists_to_nb = torch.cdist(q_vec, nb_vecs, p=2.0).squeeze(0).to(torch.float64)
        # Numerically stable ratio: exp(d_star) / sum(exp(dists_to_nb)) = 1 / sum(exp(dists_to_nb - d_star))
        denom = float(torch.sum(torch.exp(torch.clamp(dists_to_nb - d_star, min=-60.0, max=60.0))).item())
        weight = 1.0 - (1.0 / max(denom, 1.0))
        scores[i] = max(0.0, weight * d_star)

    return scores


def postprocess_patch_grid_to_orig(
    patch_grid: torch.Tensor,
    padded_hw: tuple[int, int],
    resized_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    gaussian_sigma: float,
    smooth_after_crop: bool = True,
) -> np.ndarray:
    """Upsample `(B, 1, H2, W2)` patch grid, remove padding, smooth, and map to `(B, orig_h, orig_w)`."""
    upsampled = (
        F.interpolate(patch_grid, size=padded_hw, mode="bilinear", align_corners=False)
        .squeeze(1)
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    res_h, res_w = resized_hw
    orig_h, orig_w = orig_hw
    ksize = int(2 * math.ceil(3.0 * gaussian_sigma) + 1) if gaussian_sigma > 0 else 0

    out_maps = np.empty((upsampled.shape[0], orig_h, orig_w), dtype=np.float32)
    for i in range(upsampled.shape[0]):
        m = upsampled[i]
        if smooth_after_crop:
            cropped = m[:res_h, :res_w].copy()
            if gaussian_sigma > 0:
                cropped = cv2.GaussianBlur(cropped, (ksize, ksize), sigmaX=gaussian_sigma, sigmaY=gaussian_sigma)
        else:
            if gaussian_sigma > 0:
                m = cv2.GaussianBlur(m, (ksize, ksize), sigmaX=gaussian_sigma, sigmaY=gaussian_sigma)
            cropped = m[:res_h, :res_w]
        out_maps[i] = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return out_maps


class PatchCoreDetector:
    """Exact PyTorch PatchCore detector with optional JL coreset projection and canonical reweighting."""

    def __init__(self, config: PatchCoreConfig, device: torch.device | str = "cuda") -> None:
        self.config = config
        self.device = torch.device(device)
        self.memory_bank: torch.Tensor | None = None
        self.coreset_indices: np.ndarray | None = None

    def fit_memory_bank(self, train_patch_embeddings: torch.Tensor) -> dict[str, Any]:
        """Build full-dimensional coreset memory bank exclusively from normal train_core patches."""
        bank, idx_arr = greedy_kcenter_coreset(
            train_patch_embeddings,
            coreset_ratio=self.config.coreset_ratio,
            seed=self.config.seed,
            compute_device=self.device,
            proj_dim=self.config.projection_dim,
        )
        if not torch.isfinite(bank).all():
            raise RuntimeError("Non-finite values detected in constructed memory bank.")
        self.memory_bank = bank
        self.coreset_indices = idx_arr
        proj_used = (
            self.config.projection_dim is not None
            and self.config.projection_dim < int(train_patch_embeddings.shape[1])
        )
        return {
            "raw_vectors": int(train_patch_embeddings.shape[0]),
            "bank_vectors": int(bank.shape[0]),
            "embedding_dim": int(bank.shape[1]),
            "bank_memory_mb": round(bank.numel() * 4 / (1024.0 * 1024.0), 3),
            "projection_used": bool(proj_used),
            "projection_dim": int(self.config.projection_dim) if proj_used else None,
        }

    @torch.no_grad()
    def predict_patch_nn(
        self,
        patch_embeddings: torch.Tensor,
        batch_size: int,
        grid_hw: tuple[int, int],
    ) -> dict[str, Any]:
        """Compute patch NN grid, raw max scores, and optional canonical b-neighbor reweighted scores."""
        if self.memory_bank is None:
            raise RuntimeError("PatchCoreDetector memory_bank is not fitted.")
        h2, w2 = grid_hw
        patches_per_img = h2 * w2
        expected_rows = batch_size * patches_per_img
        if int(patch_embeddings.shape[0]) != expected_rows:
            raise ValueError(f"Expected {expected_rows} patches, got {patch_embeddings.shape[0]}")

        min_dists, min_indices = chunked_nearest_neighbor_search(
            patch_embeddings,
            self.memory_bank,
            chunk_size=self.config.nn_chunk_size,
        )
        patch_grid = min_dists.reshape(batch_size, 1, h2, w2)
        raw_scores = patch_grid.flatten(start_dim=1).max(dim=1).values.cpu().numpy().astype(np.float64)
        reweighted_scores = compute_canonical_reweighted_scores(
            patch_embeddings=patch_embeddings,
            min_dists=min_dists,
            min_bank_indices=min_indices,
            memory_bank=self.memory_bank,
            batch_size=batch_size,
            patches_per_image=patches_per_img,
            reweight_neighbors=self.config.reweight_neighbors,
        )
        return {
            "patch_grid": patch_grid,
            "raw_scores": raw_scores,
            "reweighted_scores": reweighted_scores,
        }

    @torch.no_grad()
    def predict_batch(
        self,
        patch_embeddings: torch.Tensor,
        batch_size: int,
        grid_hw: tuple[int, int],
        padded_hw: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute image-level anomaly scores and `(B, H_pad, W_pad)` anomaly maps."""
        nn_out = self.predict_patch_nn(patch_embeddings, batch_size=batch_size, grid_hw=grid_hw)
        patch_grid = nn_out["patch_grid"]
        image_scores = (
            nn_out["reweighted_scores"] if self.config.reweighting_enabled else nn_out["raw_scores"]
        )

        upsampled = F.interpolate(
            patch_grid,
            size=padded_hw,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        maps_np = upsampled.cpu().numpy().astype(np.float32)

        if self.config.gaussian_sigma > 0:
            ksize = int(2 * math.ceil(3.0 * self.config.gaussian_sigma) + 1)
            for i in range(batch_size):
                maps_np[i] = cv2.GaussianBlur(
                    maps_np[i],
                    (ksize, ksize),
                    sigmaX=self.config.gaussian_sigma,
                    sigmaY=self.config.gaussian_sigma,
                )

        if not (np.isfinite(image_scores).all() and np.isfinite(maps_np).all()):
            raise RuntimeError("Non-finite PatchCore scores or anomaly maps produced.")
        return image_scores, maps_np
