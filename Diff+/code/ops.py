"""Parameter-free operators shared by the three released main models."""

import warnings

import torch
import torch.nn as nn

try:
    from pointnet2_ext.pointnet2_module import grouping_operation as _native_grouping
except (ImportError, OSError):
    _native_grouping = None

try:
    from knn_search.knn_module import KNN as _NativeKNN
except (ImportError, OSError):
    _NativeKNN = None


def batch_symeig(matrix):
    """Solve the original CPU eigenproblem and return to the input device."""
    device = matrix.device
    cpu_matrix = matrix.cpu()
    if hasattr(torch, "linalg") and hasattr(torch.linalg, "eigh"):
        return torch.linalg.eigh(cpu_matrix, UPLO="U")[1].to(device)
    vectors = [torch.symeig(item, eigenvectors=True)[1] for item in cpu_matrix]
    return torch.stack(vectors).to(device)


def grouping_operation(features, indices):
    if _native_grouping is not None and features.is_cuda:
        return _native_grouping(features, indices)
    batches = torch.arange(features.shape[0], device=features.device)[:, None, None]
    grouped = features.transpose(1, 2)[batches, indices.long()]
    return grouped.permute(0, 3, 1, 2).contiguous()


class KNN(nn.Module):
    """Prefer the original CUDA operator; use torch.cdist when unavailable."""

    def __init__(self, k, transpose_mode=False):
        super().__init__()
        self.k = k
        self.transpose_mode = transpose_mode
        self.native = _NativeKNN(k, transpose_mode) if _NativeKNN is not None else None
        if self.native is None or _native_grouping is None:
            warnings.warn(
                "DeMo CUDA extensions are unavailable. Using PyTorch KNN/grouping; "
                "compile the extensions before comparing inference runtime.",
                RuntimeWarning,
            )

    def forward(self, reference, query):
        if self.native is not None and reference.is_cuda and query.is_cuda:
            return self.native(reference, query)
        with torch.no_grad():
            ref = reference if self.transpose_mode else reference.transpose(1, 2)
            qry = query if self.transpose_mode else query.transpose(1, 2)
            if ref.shape[1] < self.k:
                raise ValueError("KNN requires at least k reference points.")
            distances, indices = torch.cdist(qry.float(), ref.float()).topk(
                self.k, dim=-1, largest=False, sorted=True
            )
            if not self.transpose_mode:
                distances, indices = distances.transpose(1, 2), indices.transpose(1, 2)
            return distances, indices
