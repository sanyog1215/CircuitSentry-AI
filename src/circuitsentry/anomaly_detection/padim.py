"""PaDiM multivariate Gaussian spatial modeling and Cholesky Mahalanobis scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from circuitsentry.anomaly_detection.patchcore import postprocess_patch_grid_to_orig


@dataclass(frozen=True)
class PaDiMConfig:
    """Configuration for spatial multivariate Gaussian PaDiM detector."""

    n_random_dims: int = 100
    seed: int = 42
    reg_lambda: float = 0.01
    jitter_schedule: tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2)
    gaussian_sigma: float = 4.0
    smooth_after_crop: bool = True
    use_float64_covariance: bool = True
    pos_chunk_size: int = 512
    neg_dist2_tolerance: float = -1e-6


def select_random_feature_indices(
    total_dim: int,
    num_selected: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically sample `num_selected` feature channels without replacement."""
    if not (1 <= num_selected <= total_dim):
        raise ValueError(f"num_selected must be in [1, {total_dim}], got {num_selected}")
    rng = np.random.default_rng(seed)
    idx = rng.choice(total_dim, size=num_selected, replace=False)
    return np.sort(idx.astype(np.int64))


@torch.no_grad()
def fit_spatial_gaussian_cholesky(
    features_npd: torch.Tensor,
    reg_lambda: float,
    jitter_schedule: tuple[float, ...],
    device: torch.device,
    use_float64: bool = True,
    pos_chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Estimate per-location `(mu, Sigma_reg)` and lower-triangular Cholesky factor `L`.

    Computes `Sigma = 1/(N-1) * sum_n (x_n - mu)(x_n - mu)^T + reg_lambda * I` per spatial
    position without explicitly inverting covariance matrices. Any non-SPD Cholesky failure
    triggers logged diagonal jitter escalation rather than silent failure.
    """
    if features_npd.ndim != 3:
        raise ValueError(f"Expected 3D (N, P, d) tensor, got {tuple(features_npd.shape)}")
    n_imgs, n_pos, dim = (int(features_npd.shape[0]), int(features_npd.shape[1]), int(features_npd.shape[2]))
    if n_imgs < 2:
        raise ValueError(f"At least 2 normal images required to estimate covariance, got {n_imgs}")
    if reg_lambda <= 0.0:
        raise ValueError(f"reg_lambda must be strictly positive, got {reg_lambda}")

    cov_dtype = torch.float64 if use_float64 else torch.float32
    mu_all = torch.empty((n_pos, dim), device=device, dtype=cov_dtype)
    l_all = torch.empty((n_pos, dim, dim), device=device, dtype=cov_dtype)

    eye_d = torch.eye(dim, device=device, dtype=cov_dtype)
    diag_mins: list[float] = []
    diag_medians: list[float] = []
    diag_maxs: list[float] = []
    initial_failures = 0
    final_failures = 0
    jitter_events = 0
    max_added_jitter = 0.0

    for p0 in range(0, n_pos, pos_chunk_size):
        p1 = min(p0 + pos_chunk_size, n_pos)
        x_chunk = features_npd[:, p0:p1, :].to(device=device, dtype=cov_dtype)
        mu_c = x_chunk.mean(dim=0)  # (C_p, d)
        centered = x_chunk - mu_c.unsqueeze(0)  # (N, C_p, d)
        sigma_c = torch.einsum("npd,npe->pde", centered, centered) / float(n_imgs - 1)

        diag_vals = torch.diagonal(sigma_c, dim1=1, dim2=2)
        diag_mins.append(float(diag_vals.min().item()))
        diag_medians.append(float(diag_vals.median().item()))
        diag_maxs.append(float(diag_vals.max().item()))

        sigma_reg = sigma_c + float(reg_lambda) * eye_d.unsqueeze(0)
        l_c, info = torch.linalg.cholesky_ex(sigma_reg)
        fail_mask = info != 0
        n_fail = int(fail_mask.sum().item())
        initial_failures += n_fail

        if n_fail > 0:
            for jitter in jitter_schedule:
                jitter_events += int(fail_mask.sum().item())
                max_added_jitter = max(max_added_jitter, float(jitter))
                sigma_reg[fail_mask] = sigma_reg[fail_mask] + float(jitter) * eye_d.unsqueeze(0)
                l_retry, info_retry = torch.linalg.cholesky_ex(sigma_reg[fail_mask])
                # Update positions that succeeded
                fail_indices = torch.nonzero(fail_mask, as_tuple=False).squeeze(1)
                ok_sub = info_retry == 0
                if ok_sub.any():
                    l_c[fail_indices[ok_sub]] = l_retry[ok_sub]
                fail_mask[fail_indices[ok_sub]] = False
                if not fail_mask.any():
                    break

        rem_fail = int(fail_mask.sum().item())
        final_failures += rem_fail
        if rem_fail > 0:
            raise RuntimeError(
                f"Cholesky factorization failed at {rem_fail} spatial positions even after max jitter."
            )

        mu_all[p0:p1] = mu_c
        l_all[p0:p1] = l_c

    meta = {
        "num_train_images": n_imgs,
        "num_positions": n_pos,
        "selected_dim": dim,
        "reg_lambda": float(reg_lambda),
        "cov_dtype": "float64" if use_float64 else "float32",
        "initial_cholesky_failures": initial_failures,
        "final_cholesky_failures": final_failures,
        "jitter_events": jitter_events,
        "max_added_jitter": float(max_added_jitter),
        "cov_diag_min": round(float(min(diag_mins)), 6),
        "cov_diag_median": round(float(np.median(diag_medians)), 6),
        "cov_diag_max": round(float(max(diag_maxs)), 6),
    }
    return mu_all, l_all, meta


class PaDiMDetector:
    """Spatial multivariate Gaussian anomaly detector with Cholesky Mahalanobis distance."""

    def __init__(self, config: PaDiMConfig, device: torch.device | str = "cuda") -> None:
        self.config = config
        self.device = torch.device(device)
        self.selected_indices: np.ndarray | None = None
        self.selected_indices_tensor: torch.Tensor | None = None
        self.grid_hw: tuple[int, int] | None = None
        self.mu: torch.Tensor | None = None
        self.cholesky_l: torch.Tensor | None = None
        self.fit_metadata: dict[str, Any] | None = None

    @torch.no_grad()
    def fit(
        self,
        train_patch_embeddings: torch.Tensor,
        num_images: int,
        grid_hw: tuple[int, int],
    ) -> dict[str, Any]:
        """Fit per-position Gaussians on normal `train_core` embeddings using seeded random dims."""
        h2, w2 = grid_hw
        n_pos = h2 * w2
        expected_rows = num_images * n_pos
        if int(train_patch_embeddings.shape[0]) != expected_rows:
            raise ValueError(f"Expected {expected_rows} patches, got {train_patch_embeddings.shape[0]}")

        full_dim = int(train_patch_embeddings.shape[1])
        idx_np = select_random_feature_indices(
            total_dim=full_dim,
            num_selected=self.config.n_random_dims,
            seed=self.config.seed,
        )
        idx_t = torch.from_numpy(idx_np).to(dtype=torch.long)

        x_sel = train_patch_embeddings.index_select(1, idx_t.to(train_patch_embeddings.device))
        x_npd = x_sel.reshape(num_images, n_pos, self.config.n_random_dims)

        mu, chol_l, chol_meta = fit_spatial_gaussian_cholesky(
            features_npd=x_npd,
            reg_lambda=self.config.reg_lambda,
            jitter_schedule=self.config.jitter_schedule,
            device=self.device,
            use_float64=self.config.use_float64_covariance,
            pos_chunk_size=self.config.pos_chunk_size,
        )
        if not (torch.isfinite(mu).all() and torch.isfinite(chol_l).all()):
            raise RuntimeError("Non-finite Gaussian parameters encountered after Cholesky fit.")

        state_bytes = mu.numel() * mu.element_size() + chol_l.numel() * chol_l.element_size()
        self.selected_indices = idx_np
        self.selected_indices_tensor = idx_t
        self.grid_hw = grid_hw
        self.mu = mu
        self.cholesky_l = chol_l
        self.fit_metadata = {
            **chol_meta,
            "full_dim": full_dim,
            "grid_hw": list(grid_hw),
            "seed": int(self.config.seed),
            "selected_indices": idx_np.tolist(),
            "state_memory_mb": round(state_bytes / (1024.0 * 1024.0), 3),
        }
        return self.fit_metadata

    @torch.no_grad()
    def predict_mahalanobis_grid(
        self,
        patch_embeddings: torch.Tensor,
        batch_size: int,
        grid_hw: tuple[int, int],
    ) -> dict[str, Any]:
        """Compute spatial Mahalanobis distance grid `(B, 1, H2, W2)` via triangular solves."""
        if self.mu is None or self.cholesky_l is None or self.selected_indices_tensor is None:
            raise RuntimeError("PaDiMDetector must be fitted before prediction.")
        if self.grid_hw != grid_hw:
            raise ValueError(f"Grid mismatch: fitted {self.grid_hw} vs query {grid_hw}")

        h2, w2 = grid_hw
        n_pos = h2 * w2
        expected_rows = batch_size * n_pos
        if int(patch_embeddings.shape[0]) != expected_rows:
            raise ValueError(f"Expected {expected_rows} patches, got {patch_embeddings.shape[0]}")

        idx_t = self.selected_indices_tensor.to(patch_embeddings.device)
        x_sel = patch_embeddings.index_select(1, idx_t).reshape(batch_size, n_pos, self.config.n_random_dims)

        cov_dtype = self.mu.dtype
        dist2_all = torch.empty((batch_size, n_pos), device=self.device, dtype=torch.float32)

        chunk = self.config.pos_chunk_size
        for p0 in range(0, n_pos, chunk):
            p1 = min(p0 + chunk, n_pos)
            x_c = x_sel[:, p0:p1, :].to(device=self.device, dtype=cov_dtype)
            # delta: (B, C_p, d) -> (C_p, d, B)
            delta_t = (x_c - self.mu[p0:p1].unsqueeze(0)).permute(1, 2, 0).contiguous()
            y_c = torch.linalg.solve_triangular(self.cholesky_l[p0:p1], delta_t, upper=False)
            d2_c = torch.sum(y_c * y_c, dim=1).transpose(0, 1)  # (B, C_p)
            dist2_all[:, p0:p1] = d2_c.to(dtype=torch.float32)

        if not torch.isfinite(dist2_all).all():
            raise RuntimeError("Non-finite squared Mahalanobis distances encountered.")

        min_raw_dist2 = float(dist2_all.min().item())
        if min_raw_dist2 < self.config.neg_dist2_tolerance:
            raise RuntimeError(
                f"Squared Mahalanobis distance fell below tolerance: {min_raw_dist2} < {self.config.neg_dist2_tolerance}"
            )

        dists = torch.sqrt(torch.clamp(dist2_all, min=0.0))
        patch_grid = dists.reshape(batch_size, 1, h2, w2)
        raw_grid_max = patch_grid.flatten(start_dim=1).max(dim=1).values.cpu().numpy().astype(np.float64)
        return {
            "patch_grid": patch_grid,
            "raw_grid_max": raw_grid_max,
            "min_raw_dist2": min_raw_dist2,
        }

    @torch.no_grad()
    def predict_batch(
        self,
        patch_embeddings: torch.Tensor,
        batch_size: int,
        grid_hw: tuple[int, int],
        padded_hw: tuple[int, int],
        resized_hw: tuple[int, int],
        orig_hw: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Predict original-scale anomaly maps and max spatial Mahalanobis image scores."""
        grid_out = self.predict_mahalanobis_grid(patch_embeddings, batch_size=batch_size, grid_hw=grid_hw)
        maps_orig = postprocess_patch_grid_to_orig(
            grid_out["patch_grid"],
            padded_hw=padded_hw,
            resized_hw=resized_hw,
            orig_hw=orig_hw,
            gaussian_sigma=self.config.gaussian_sigma,
            smooth_after_crop=self.config.smooth_after_crop,
        )
        image_scores = maps_orig.max(axis=(1, 2)).astype(np.float64)
        if not (np.isfinite(image_scores).all() and np.isfinite(maps_orig).all()):
            raise RuntimeError("Non-finite PaDiM anomaly scores or maps produced.")
        return image_scores, maps_orig, grid_out
