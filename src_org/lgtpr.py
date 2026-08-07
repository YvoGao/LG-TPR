"""Core LG-TPR operations from Equations (4)-(10) of the paper.

The functions in this module are independent of the text encoder.  Keeping the
transport and fusion logic here makes the transductive inference path explicit
and lets it be tested with small synthetic tensors.
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def squared_euclidean_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return all pairwise squared Euclidean distances between two matrices."""
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must both be rank-2 tensors")
    if x.size(-1) != y.size(-1):
        raise ValueError("x and y must have the same embedding dimension")
    return torch.cdist(x, y, p=2).square()


def initial_prototypes(
    support_embeddings: torch.Tensor,
    num_way: int,
    num_shot: int,
) -> torch.Tensor:
    """Compute support means as the initial prototypes (Equation 4)."""
    expected = num_way * num_shot
    if support_embeddings.ndim != 2 or support_embeddings.size(0) != expected:
        raise ValueError(
            "support_embeddings must have shape "
            f"[{expected}, hidden_size], got {tuple(support_embeddings.shape)}"
        )
    return support_embeddings.reshape(num_way, num_shot, -1).mean(dim=1)


def sinkhorn_transport(
    cost: torch.Tensor,
    epsilon: float = 0.1,
    iterations: int = 50,
) -> torch.Tensor:
    """Solve balanced entropic optimal transport in the log domain.

    Rows are queries and columns are episode classes.  Both marginals are
    uniform, matching Equation (7).  Log-domain updates avoid underflow when
    squared BERT distances are large.
    """
    if cost.ndim != 2 or cost.numel() == 0:
        raise ValueError("cost must be a non-empty [num_query, num_way] tensor")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if iterations <= 0:
        raise ValueError("iterations must be positive")

    num_query, num_way = cost.shape
    work_cost = cost.float()
    log_kernel = -work_cost / epsilon
    log_a = work_cost.new_full((num_query,), -math.log(num_query))
    log_b = work_cost.new_full((num_way,), -math.log(num_way))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)

    for _ in range(iterations):
        log_u = log_a - torch.logsumexp(log_kernel + log_v.unsqueeze(0), dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u.unsqueeze(1), dim=0)

    plan = torch.exp(log_u.unsqueeze(1) + log_kernel + log_v.unsqueeze(0))
    return plan.to(dtype=cost.dtype)


def transport_guided_refinement(
    support_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    relation_probabilities: torch.Tensor,
    *,
    num_way: int,
    num_shot: int,
    num_anchors: int,
    relation_cost_weight: float = 1.0,
    sinkhorn_epsilon: float = 0.1,
    sinkhorn_iterations: int = 50,
    anchor_weight: float = 1.0,
    numerical_epsilon: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Run relation-aware OT and pseudo-anchor refinement (Equations 4-8)."""
    if query_embeddings.ndim != 2:
        raise ValueError("query_embeddings must be rank 2")
    expected_relation_shape = (query_embeddings.size(0), num_way)
    if tuple(relation_probabilities.shape) != expected_relation_shape:
        raise ValueError(
            "relation_probabilities must have shape "
            f"{expected_relation_shape}, got {tuple(relation_probabilities.shape)}"
        )
    if num_anchors <= 0:
        raise ValueError("num_anchors must be positive")
    if anchor_weight < 0:
        raise ValueError("anchor_weight must be non-negative")

    prototypes = initial_prototypes(support_embeddings, num_way, num_shot)
    geometric_cost = squared_euclidean_distance(query_embeddings, prototypes)
    semantic_cost = -torch.log(relation_probabilities + numerical_epsilon)
    transport_cost = geometric_cost + relation_cost_weight * semantic_cost
    transport_plan = sinkhorn_transport(
        transport_cost,
        epsilon=sinkhorn_epsilon,
        iterations=sinkhorn_iterations,
    )

    top_r = min(num_anchors, query_embeddings.size(0))
    class_masses, class_indices = transport_plan.topk(top_r, dim=0, largest=True, sorted=True)
    selected_queries = query_embeddings[class_indices.transpose(0, 1)]
    weights = class_masses.transpose(0, 1).unsqueeze(-1)
    pseudo_anchors = (selected_queries * weights).sum(dim=1) / (
        weights.sum(dim=1) + numerical_epsilon
    )
    refined_prototypes = (
        num_shot * prototypes + anchor_weight * pseudo_anchors
    ) / (num_shot + anchor_weight)

    return {
        "initial_prototypes": prototypes,
        "geometric_cost": geometric_cost,
        "semantic_cost": semantic_cost,
        "transport_cost": transport_cost,
        "transport_plan": transport_plan,
        "pseudo_anchor_indices": class_indices.transpose(0, 1),
        "pseudo_anchors": pseudo_anchors,
        "refined_prototypes": refined_prototypes,
    }


def predictive_entropy(probabilities: torch.Tensor, epsilon: float = 1e-12) -> torch.Tensor:
    """Compute row-wise categorical entropy."""
    return -(probabilities * torch.log(probabilities + epsilon)).sum(dim=-1)


def uncertainty_aware_fusion(
    prototype_logits: torch.Tensor,
    relation_logits: torch.Tensor,
    numerical_epsilon: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse prototype and relation views using Equation (10).

    Returns the dual-view probabilities, per-query relation weight, prototype
    probabilities, and relation probabilities.
    """
    if prototype_logits.shape != relation_logits.shape:
        raise ValueError("prototype_logits and relation_logits must have identical shapes")
    prototype_probabilities = F.softmax(prototype_logits, dim=-1)
    relation_probabilities = F.softmax(relation_logits, dim=-1)
    prototype_entropy = predictive_entropy(prototype_probabilities, numerical_epsilon)
    relation_entropy = predictive_entropy(relation_probabilities, numerical_epsilon)
    relation_weight = prototype_entropy / (relation_entropy + numerical_epsilon)
    dual_probabilities = (
        prototype_probabilities + relation_weight.unsqueeze(-1) * relation_probabilities
    ) / (1.0 + relation_weight.unsqueeze(-1))
    return (
        dual_probabilities,
        relation_weight,
        prototype_probabilities,
        relation_probabilities,
    )
