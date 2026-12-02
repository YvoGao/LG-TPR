"""LG-TPR encoder and episodic model.

This module implements label-conditioned representation adaptation (LCRA),
transport-guided prototype refinement (TGPR), and uncertainty-aware dual-view
prediction (UADP) as described in the accompanying paper.
"""

from typing import Dict, List

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModel, AutoTokenizer

from lgtpr import (
    initial_prototypes,
    squared_euclidean_distance,
    transport_guided_refinement,
    uncertainty_aware_fusion,
)


class LabelConditionedEncoder(nn.Module):
    """Construct task-conditioned text representations (Equations 1-3)."""

    def __init__(self, args):
        super().__init__()
        tokenizer_path = args.tokenizer_name_or_path or args.model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)

        if args.config_name_or_path:
            config = AutoConfig.from_pretrained(args.config_name_or_path)
            self.text_encoder = AutoModel.from_pretrained(
                args.model_name_or_path,
                config=config,
            )
        else:
            self.text_encoder = AutoModel.from_pretrained(args.model_name_or_path)

        self.hidden_size = self.text_encoder.config.hidden_size
        if self.hidden_size % args.attention_heads != 0:
            raise ValueError(
                f"hidden size {self.hidden_size} must be divisible by "
                f"--attention-heads={args.attention_heads}"
            )
        self.label_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=args.attention_heads,
            dropout=args.dropout_rate,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(args.dropout_rate)
        self.attention_norm = nn.LayerNorm(self.hidden_size)
        self.max_length = args.max_length
        self.use_input_label_context = not (
            args.disable_lcra or args.disable_input_label_context
        )
        self.use_label_interaction = not (
            args.disable_lcra or args.disable_label_interaction
        )
        self._freeze_encoder_layers(args.num_freeze)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _freeze_encoder_layers(self, num_freeze: int) -> None:
        """Freeze embeddings and the first ``num_freeze`` transformer blocks."""
        if num_freeze <= 0:
            return

        base_model = self.text_encoder.base_model
        embeddings = getattr(base_model, "embeddings", None)
        encoder = getattr(base_model, "encoder", None)
        layers = getattr(encoder, "layer", None)
        if layers is None:
            raise ValueError(
                "--num-freeze is currently supported for BERT-style encoders only; "
                "set --num-freeze 0 for this checkpoint"
            )
        if num_freeze > len(layers):
            raise ValueError(
                f"--num-freeze={num_freeze} exceeds the encoder depth {len(layers)}"
            )
        if embeddings is not None:
            for parameter in embeddings.parameters():
                parameter.requires_grad = False
        for layer in layers[:num_freeze]:
            for parameter in layer.parameters():
                parameter.requires_grad = False

    def _tokenize(self, text: List[str], text_pair: List[str] = None) -> Dict[str, torch.Tensor]:
        tokens = self.tokenizer(
            text,
            text_pair=text_pair,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {name: value.to(self.device) for name, value in tokens.items()}

    def forward(self, text: List[str], task_labels: List[str]) -> torch.Tensor:
        if not text:
            raise ValueError("text cannot be empty")
        if not task_labels:
            raise ValueError("task_labels cannot be empty")

        if self.use_input_label_context:
            separator = f" {self.tokenizer.sep_token} "
            label_context = separator.join(task_labels)
            text_tokens = self._tokenize(text, [label_context] * len(text))
        else:
            text_tokens = self._tokenize(text)
        contextualized_text = self.text_encoder(**text_tokens).last_hidden_state[:, 0]

        if not self.use_label_interaction:
            return contextualized_text

        label_tokens = self._tokenize(task_labels)
        label_hidden_states = self.text_encoder(**label_tokens).last_hidden_state
        label_mask = label_tokens["attention_mask"].unsqueeze(-1).to(label_hidden_states.dtype)
        token_counts = label_mask.sum(dim=1).clamp_min(1)
        label_embeddings = (label_hidden_states * label_mask).sum(dim=1) / token_counts
        expanded_labels = label_embeddings.unsqueeze(0).expand(len(text), -1, -1)
        attention_input = torch.cat(
            (contextualized_text.unsqueeze(1), expanded_labels),
            dim=1,
        )
        attended, _ = self.label_attention(
            attention_input,
            attention_input,
            attention_input,
            need_weights=False,
        )
        mixed = 0.1 * self.attention_dropout(attended) + 0.9 * attention_input
        refined = self.attention_norm(mixed)
        return refined[:, 0]


class MyModel(nn.Module):
    """Complete LG-TPR model for one transductive few-shot episode."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.encoder = LabelConditionedEncoder(args)
        hidden_size = self.encoder.hidden_size
        self.relation_predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(args.dropout_rate),
            nn.Linear(hidden_size, args.num_way),
        )

    def forward(self, text: List[str], task_labels: List[str]) -> Dict[str, torch.Tensor]:
        support_size = self.args.num_way * self.args.num_shot
        expected_query_size = self.args.num_way * self.args.num_query
        if len(text) != support_size + expected_query_size:
            raise ValueError(
                f"episode contains {len(text)} texts; expected "
                f"{support_size} support + {expected_query_size} query texts"
            )
        if len(task_labels) != self.args.num_way:
            raise ValueError(
                f"episode contains {len(task_labels)} labels; expected {self.args.num_way}"
            )

        embeddings = self.encoder(text, task_labels)
        support_embeddings = embeddings[:support_size]
        query_embeddings = embeddings[support_size:]

        # Equation (5): this single relation distribution is reused by TGPR and UADP.
        relation_logits = self.relation_predictor(query_embeddings)
        relation_probabilities = torch.softmax(relation_logits, dim=-1)

        if self.args.disable_tgpr:
            support_prototypes = initial_prototypes(
                support_embeddings,
                self.args.num_way,
                self.args.num_shot,
            )
            refinement = {
                "initial_prototypes": support_prototypes,
                "refined_prototypes": support_prototypes,
            }
        else:
            refinement = transport_guided_refinement(
                support_embeddings,
                query_embeddings,
                relation_probabilities,
                num_way=self.args.num_way,
                num_shot=self.args.num_shot,
                num_anchors=self.args.num_anchors,
                relation_cost_weight=self.args.relation_cost_weight,
                sinkhorn_epsilon=self.args.sinkhorn_epsilon,
                sinkhorn_iterations=self.args.sinkhorn_iterations,
                anchor_weight=self.args.anchor_weight,
            )

        # Equation (9): negative squared distance with temperature scaling.
        prototype_distances = squared_euclidean_distance(
            query_embeddings,
            refinement["refined_prototypes"],
        )
        prototype_logits = -prototype_distances / self.args.prototype_temperature
        if self.args.disable_uadp:
            prototype_probabilities = torch.softmax(prototype_logits, dim=-1)
            dual_probabilities = prototype_probabilities
            relation_weight = prototype_logits.new_zeros(prototype_logits.size(0))
        else:
            (
                dual_probabilities,
                relation_weight,
                prototype_probabilities,
                relation_probabilities,
            ) = uncertainty_aware_fusion(prototype_logits, relation_logits)

        return {
            "support_embeddings": support_embeddings,
            "query_embeddings": query_embeddings,
            "relation_logits": relation_logits,
            "relation_probabilities": relation_probabilities,
            "prototype_logits": prototype_logits,
            "prototype_probabilities": prototype_probabilities,
            "dual_probabilities": dual_probabilities,
            "relation_weight": relation_weight,
            **refinement,
        }


# Backward-compatible name used by older imports from this repository.
BertEncoder = LabelConditionedEncoder
