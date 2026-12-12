"""Masked node, bond and global electronic feature adapters."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any

import torch
from torch import nn

from Model.encoders import build_feature_projection


XTB_NODE_GROUPS = {
    "charge": (0, 1),
    "bonding": (2, 5),
    "dispersion": (3, 4),
}
VALID_XTB_FUSION_MODES = {
    "direct_residual",
    "scalar_gated_residual",
    "vector_gated_residual",
    "context_gated_residual",
}


def _positive_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (excluding bool)")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (excluding bool)")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _dropout_probability(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number (excluding bool)")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be a finite real number")
    if not 0.0 <= resolved < 1.0:
        raise ValueError(f"{name} must be in [0, 1)")
    return resolved


class _MaskedFeatureEncoder(nn.Module):
    def __init__(
        self,
        value_dim: int,
        hidden_dim: int,
        num_layers: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.value_dim = value_dim
        self.projection = build_feature_projection(
            value_dim * 2,
            hidden_dim,
            num_layers,
            activation,
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if values.ndim != 2 or values.shape[1] != self.value_dim:
            raise ValueError(f"Expected xTB features with shape [N, {self.value_dim}]")
        if mask.shape != values.shape:
            raise ValueError("xTB feature values and masks must have the same shape")
        mask = mask.to(device=values.device, dtype=torch.bool)
        cleaned = torch.where(
            mask,
            torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(values),
        )
        available = mask.any(dim=-1, keepdim=True)
        hidden = self.projection(torch.cat([cleaned, mask.to(values.dtype)], dim=-1))
        return hidden * available.to(hidden.dtype), available


class GasteigerFeatureAdapter(nn.Module):
    """Encode heavy-atom and attached-hydrogen charges without any xTB input."""

    def __init__(
        self, hidden_dim: int, num_layers: int = 1,
        feature_dropout: float = 0.15, activation: str = "silu",
    ) -> None:
        super().__init__()
        self.encoder = _MaskedFeatureEncoder(2, hidden_dim, num_layers, activation)
        self.feature_dropout = _dropout_probability("feature_dropout", feature_dropout)

    def forward(
        self, graph_batch: Any, node_reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = graph_batch.gasteiger_attr.to(
            device=node_reference.device, dtype=node_reference.dtype,
        )
        mask = graph_batch.gasteiger_mask.to(device=node_reference.device)
        delta, available = self.encoder(values, mask)
        # Match the xTB branch's whole-molecule feature dropout.
        if self.training and self.feature_dropout > 0:
            keep = torch.rand(
                (graph_batch.num_graphs, 1), device=node_reference.device,
            ) >= self.feature_dropout
            available = available & keep[graph_batch.batch.to(node_reference.device)]
        return delta * available.to(delta.dtype), available


class XTBFeatureAdapter(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        feature_hidden_dim: int | None = None,
        xtb_node_group_layers: int = 1,
        xtb_node_fusion_layers: int = 1,
        xtb_aux_layers: int = 1,
        xtb_feature_dropout: float = 0.15,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.hidden_dim = _positive_integer("hidden_dim", hidden_dim)
        self.feature_hidden_dim = (
            self.hidden_dim
            if feature_hidden_dim is None
            else _positive_integer("feature_hidden_dim", feature_hidden_dim)
        )
        self.xtb_node_group_layers = _nonnegative_integer(
            "xtb_node_group_layers", xtb_node_group_layers
        )
        self.xtb_node_fusion_layers = _nonnegative_integer(
            "xtb_node_fusion_layers", xtb_node_fusion_layers
        )
        self.xtb_aux_layers = _nonnegative_integer("xtb_aux_layers", xtb_aux_layers)
        self.xtb_feature_dropout = _dropout_probability(
            "xtb_feature_dropout", xtb_feature_dropout
        )
        self.force_disable = False
        self.node_group_encoders = nn.ModuleDict(
            {
                name: _MaskedFeatureEncoder(
                    value_dim=2,
                    hidden_dim=self.feature_hidden_dim,
                    num_layers=self.xtb_node_group_layers,
                    activation=activation,
                )
                for name in XTB_NODE_GROUPS
            }
        )
        self.node_fusion = build_feature_projection(
            self.feature_hidden_dim * len(XTB_NODE_GROUPS),
            self.hidden_dim,
            self.xtb_node_fusion_layers,
            activation,
        )
        self.edge_encoder = _MaskedFeatureEncoder(
            1, self.hidden_dim, self.xtb_aux_layers, activation
        )
        self.global_encoder = _MaskedFeatureEncoder(
            9, self.feature_hidden_dim, self.xtb_aux_layers, activation
        )
        self.quality_encoder = build_feature_projection(
            5, self.feature_hidden_dim, self.xtb_aux_layers, activation
        )
        self.status_embedding = nn.Embedding(3, self.feature_hidden_dim)
        self.graph_fusion = build_feature_projection(
            self.feature_hidden_dim * 3,
            self.hidden_dim,
            self.xtb_aux_layers,
            activation,
        )

    @staticmethod
    def _reference_from_parameter(parameter: torch.Tensor) -> torch.Tensor:
        dtype = parameter.dtype
        if torch.is_autocast_enabled(parameter.device.type):
            dtype = torch.get_autocast_dtype(parameter.device.type)
        return torch.empty((), device=parameter.device, dtype=dtype)

    def _graph_keep_mask(
        self,
        num_graphs: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if self.force_disable:
            return torch.zeros((num_graphs, 1), device=reference.device, dtype=reference.dtype)
        if not self.training or self.xtb_feature_dropout <= 0:
            return torch.ones((num_graphs, 1), device=reference.device, dtype=reference.dtype)
        return (
            torch.rand((num_graphs, 1), device=reference.device)
            >= self.xtb_feature_dropout
        ).to(reference.dtype)

    def forward(
        self,
        graph_batch: Any,
        node_reference: torch.Tensor | None = None,
        edge_reference: torch.Tensor | None = None,
        graph_reference: torch.Tensor | None = None,
        return_availability: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ):
        parameter = next(self.parameters())
        if node_reference is None:
            node_reference = self._reference_from_parameter(parameter)
        if edge_reference is None:
            edge_reference = node_reference
        if graph_reference is None:
            graph_reference = node_reference

        node_device, node_dtype = node_reference.device, node_reference.dtype
        edge_device, edge_dtype = edge_reference.device, edge_reference.dtype
        graph_device, graph_dtype = graph_reference.device, graph_reference.dtype
        num_nodes = int(graph_batch.atom_categorical.shape[0])
        num_edges = int(graph_batch.edge_index.shape[1])
        num_graphs = int(graph_batch.num_graphs)
        node_delta = torch.zeros((num_nodes, self.hidden_dim), device=node_device, dtype=node_dtype)
        edge_delta = torch.zeros((num_edges, self.hidden_dim), device=edge_device, dtype=edge_dtype)
        graph_delta = torch.zeros((num_graphs, self.hidden_dim), device=graph_device, dtype=graph_dtype)

        status = graph_batch.xtb_status_code.to(device=graph_device, dtype=torch.long).reshape(-1).clamp(0, 2)
        status_available = (status > 0).to(graph_dtype).unsqueeze(-1)
        keep = self._graph_keep_mask(num_graphs, graph_reference)
        graph_gate = status_available * keep
        node_batch = graph_batch.batch.to(device=node_device)

        node_values = graph_batch.xtb_node_attr.to(device=node_device, dtype=node_dtype)
        node_mask = graph_batch.xtb_node_mask.to(device=node_device)
        if node_values.ndim != 2 or node_values.shape != (num_nodes, 6):
            raise ValueError("Expected xtb_node_attr with shape [N, 6]")
        if node_mask.shape != node_values.shape:
            raise ValueError("xtb_node_mask and xtb_node_attr must have the same shape")
        group_hidden: list[torch.Tensor] = []
        group_available: list[torch.Tensor] = []
        for name, columns in XTB_NODE_GROUPS.items():
            hidden, available = self.node_group_encoders[name](
                node_values[:, columns], node_mask[:, columns]
            )
            group_hidden.append(hidden)
            group_available.append(available)
        any_node_group = torch.stack(group_available, dim=0).any(dim=0)
        fused_node = self.node_fusion(torch.cat(group_hidden, dim=-1))
        node_gate = graph_gate.to(device=node_device, dtype=node_dtype)[node_batch]
        node_available = any_node_group & (node_gate > 0)
        node_delta = fused_node.to(node_dtype) * node_available.to(node_dtype)

        edge_values = graph_batch.xtb_edge_attr.to(device=edge_device, dtype=edge_dtype)
        edge_mask = graph_batch.xtb_edge_mask.to(device=edge_device)
        encoded_edge, edge_available = self.edge_encoder(edge_values, edge_mask)
        effective_edge_available = edge_available.to(device=edge_device, dtype=torch.bool)
        if num_edges:
            edge_batch = node_batch[graph_batch.edge_index[0].to(node_device)].to(edge_device)
            edge_gate = graph_gate.to(device=edge_device, dtype=edge_dtype)[edge_batch]
            effective_edge_available = effective_edge_available & (edge_gate > 0)
            edge_delta = encoded_edge.to(edge_dtype) * effective_edge_available.to(edge_dtype)

        global_values = graph_batch.xtb_global_attr.to(device=graph_device, dtype=graph_dtype).reshape(num_graphs, 9)
        global_mask = graph_batch.xtb_global_mask.to(device=graph_device).reshape(num_graphs, 9)
        global_hidden, _ = self.global_encoder(global_values, global_mask)
        quality = torch.nan_to_num(
            graph_batch.xtb_quality.to(device=graph_device, dtype=graph_dtype).reshape(num_graphs, 5),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        quality_hidden = self.quality_encoder(quality)
        status_hidden = self.status_embedding(status).to(graph_dtype)
        graph_delta = self.graph_fusion(
            torch.cat([global_hidden, quality_hidden, status_hidden], dim=-1)
        ).to(graph_dtype) * graph_gate
        graph_available = graph_gate > 0

        deltas = (
            torch.nan_to_num(node_delta, nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(edge_delta, nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(graph_delta, nan=0.0, posinf=0.0, neginf=0.0),
        )
        if not return_availability:
            return deltas
        return (
            *deltas,
            node_available,
            effective_edge_available,
            graph_available,
        )


class XTBRepresentationFusion(nn.Module):
    """Fuse one structural representation with its masked xTB representation."""

    def __init__(
        self,
        hidden_dim: int,
        mode: str = "direct_residual",
        num_layers: int = 1,
        dropout: float = 0.0,
        activation: str = "silu",
        gate_initial_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = _positive_integer("hidden_dim", hidden_dim)
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in VALID_XTB_FUSION_MODES:
            raise ValueError(
                "xtb_fusion_mode must be one of "
                f"{sorted(VALID_XTB_FUSION_MODES)}"
            )
        self.mode = normalized_mode
        self.num_layers = _nonnegative_integer("xtb_fusion_layers", num_layers)
        self.dropout_probability = _dropout_probability(
            "xtb_fusion_dropout", dropout
        )
        self.dropout = nn.Dropout(self.dropout_probability)

        if self.mode == "direct_residual":
            return

        fusion_input_dim = self.hidden_dim * 2 + 1
        self.gate_trunk = build_feature_projection(
            fusion_input_dim,
            self.hidden_dim,
            self.num_layers,
            activation,
        )
        gate_output_dim = 1 if self.mode == "scalar_gated_residual" else self.hidden_dim
        self.gate_output = nn.Linear(self.hidden_dim, gate_output_dim)
        nn.init.zeros_(self.gate_output.weight)
        nn.init.constant_(self.gate_output.bias, float(gate_initial_bias))

        if self.mode == "context_gated_residual":
            self.context_trunk = build_feature_projection(
                fusion_input_dim,
                self.hidden_dim,
                self.num_layers,
                activation,
            )
            self.context_output = nn.Linear(self.hidden_dim, self.hidden_dim)
            nn.init.zeros_(self.context_output.weight)
            nn.init.zeros_(self.context_output.bias)

    def forward(
        self,
        structural: torch.Tensor,
        electronic: torch.Tensor,
        available: torch.Tensor,
    ) -> torch.Tensor:
        if structural.shape != electronic.shape:
            raise ValueError("Structural and xTB embeddings must have equal shapes")
        if structural.ndim != 2 or structural.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Expected structural and xTB embeddings with shape [N, {self.hidden_dim}]"
            )
        if available.ndim == 1:
            available = available.unsqueeze(-1)
        if available.shape != (structural.shape[0], 1):
            raise ValueError("Expected the xTB availability mask to have shape [N, 1]")

        available_float = available.to(
            device=structural.device,
            dtype=structural.dtype,
        )
        electronic = electronic.to(
            device=structural.device,
            dtype=structural.dtype,
        )
        if self.mode == "direct_residual":
            return structural + available_float * electronic

        fusion_input = torch.cat(
            [structural, electronic, available_float],
            dim=-1,
        )
        gate = torch.sigmoid(self.gate_output(self.gate_trunk(fusion_input)))
        candidate = electronic
        if self.mode == "context_gated_residual":
            candidate = electronic + self.context_output(
                self.context_trunk(fusion_input)
            )
        return structural + available_float * gate * self.dropout(candidate)


__all__ = [
    "VALID_XTB_FUSION_MODES",
    "XTB_NODE_GROUPS",
    "XTBFeatureAdapter",
    "XTBRepresentationFusion",
]
