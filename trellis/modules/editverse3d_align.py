import torch


def align_src_to_tgt_coords(
        src_feats: torch.Tensor,  # (N_src, C)
        src_coords: torch.Tensor,  # (N_src, 3) int, in [0, R)
        tgt_coords: torch.Tensor,  # (N_tgt, 3) int, in [0, R)
        resolution: int,  # R, e.g. 64
) -> torch.Tensor:
    """
    Returns:
        src_aligned: (N_tgt, C), src features at coords matching tgt;
                     0 where tgt coord has no src match.
    """
    R = resolution
    # Encode 3D coord as int64 hash (R=64 -> R^3 = 262144, fits easily)
    src_keys = (src_coords[:, 0].long() * R + src_coords[:, 1].long()) * R + src_coords[:, 2].long()
    tgt_keys = (tgt_coords[:, 0].long() * R + tgt_coords[:, 1].long()) * R + tgt_coords[:, 2].long()

    sorted_keys, sort_idx = torch.sort(src_keys)
    pos = torch.searchsorted(sorted_keys, tgt_keys).clamp(max=sorted_keys.shape[0] - 1)
    matched = sorted_keys[pos] == tgt_keys

    src_aligned = torch.zeros(tgt_keys.shape[0], src_feats.shape[1], dtype=src_feats.dtype, device=src_feats.device)
    src_aligned[matched] = src_feats[sort_idx[pos[matched]]]
    return src_aligned
