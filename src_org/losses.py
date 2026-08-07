"""Training objective for LG-TPR (Equation 11)."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LGTPRLoss(nn.Module):
    """Final dual-view loss plus auxiliary relation supervision."""

    def __init__(self, relation_loss_weight: float = 1.0, epsilon: float = 1e-12):
        super().__init__()
        if relation_loss_weight < 0:
            raise ValueError("relation_loss_weight must be non-negative")
        self.relation_loss_weight = relation_loss_weight
        self.epsilon = epsilon

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        query_targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        dual_probabilities = model_outputs["dual_probabilities"]
        relation_logits = model_outputs["relation_logits"]
        if query_targets.ndim != 1:
            raise ValueError("query_targets must contain one class index per query")
        if dual_probabilities.size(0) != query_targets.size(0):
            raise ValueError("prediction and target counts do not match")

        classification_loss = F.nll_loss(
            torch.log(dual_probabilities.clamp_min(self.epsilon)),
            query_targets,
        )
        relation_loss = F.cross_entropy(relation_logits, query_targets)
        total_loss = classification_loss + self.relation_loss_weight * relation_loss
        return total_loss, {
            "classification_loss": classification_loss.detach(),
            "relation_loss": relation_loss.detach(),
        }


# Compatibility alias for code that imported the old class name.
Loss_fn = LGTPRLoss
