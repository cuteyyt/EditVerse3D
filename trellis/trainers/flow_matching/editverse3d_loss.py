import torch


def region_aware_flow_loss(pred, target, mask, loss_scheme="dynamic", tau=0.8):
    """Region-aware flow-matching objective for SS and SLat training."""
    if loss_scheme not in {"mse", "mask", "hard", "dynamic"}:
        raise ValueError(f"invalid loss scheme: {loss_scheme}")
    if not 0 <= tau < 1:
        raise ValueError(f"tau must be in [0, 1), got {tau}")

    loss = (pred.float() - target.float()).square()
    if loss_scheme == "mse":
        return loss.mean()
    if loss_scheme in {"mask", "dynamic"}:
        if mask.ndim != loss.ndim or mask.shape[1] != 1 \
                or mask.shape[0] != loss.shape[0] or mask.shape[2:] != loss.shape[2:]:
            raise ValueError(
                f"mask must match loss except for its singleton channel: "
                f"loss={tuple(loss.shape)}, mask={tuple(mask.shape)}")
        mask = mask.bool()
        masked_count = mask.sum()
        outside_count = (~mask).sum()
        if masked_count == 0 or outside_count == 0:
            raise ValueError(
                f"dynamic region loss requires masked and outside elements; "
                f"masked={masked_count.item()}, outside={outside_count.item()}")
        masked = (loss * mask).sum() / masked_count
        outside = (loss * ~mask).sum() / outside_count

    if loss_scheme in {"hard", "dynamic"}:
        flat = loss.flatten()
        hard_mask = flat > torch.quantile(flat, tau)
        hard_count = hard_mask.sum()
        if hard_count == 0:
            raise ValueError("hard-example set is empty")
        hard = flat[hard_mask].mean()

    if loss_scheme == "mask":
        terms = torch.stack((masked, outside))
    elif loss_scheme == "hard":
        terms = torch.stack((loss.mean(), hard))
    else:
        terms = torch.stack((masked, outside, hard))
    if not torch.isfinite(terms).all() or torch.any(terms <= 0):
        raise FloatingPointError(
            f"region loss terms must be positive and finite, got "
            f"{terms.detach().cpu().tolist()}")

    reference = terms[0]
    return reference + sum(
        term / (term / reference).detach() for term in terms[1:])
