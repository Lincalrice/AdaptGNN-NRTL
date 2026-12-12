"""Graph encoders, solvent adapters, and temperature-dependent NRTL parameter heads."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import (
    AttentionalAggregation,
    GATv2Conv,
    GINEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import remove_self_loops, softmax

from Model.electronic import GasteigerFeatureAdapter, XTBFeatureAdapter, XTBRepresentationFusion
from Model.encoders import (
    DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES,
    DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES,
    StructuredAtomEncoder,
    StructuredBondEncoder,
)

_COLLECT_DIAGNOSTICS = True


def set_diagnostics_enabled(enabled: bool) -> None:
    global _COLLECT_DIAGNOSTICS
    _COLLECT_DIAGNOSTICS = bool(enabled)


def diagnostics_enabled() -> bool:
    return _COLLECT_DIAGNOSTICS


VALID_ACTIVATIONS = {"silu", "swish", "relu", "gelu", "elu", "leaky_relu", "tanh"}
VALID_NRTL_HEAD_TYPES = {
    "direct_tau",
    "aspen_nrtl",
    "aspen5_centered",
    "aspen5_pair_v3",
}
VALID_NRTL_ALPHA_MODES = {
    "auto",
    "fixed",
    "constant",
    "temperature",
    "fixed_0.2",
    "fixed_0.3",
    "global_learned",
    "pair_bounded_0.1_0.5",
    "pair_bounded_0.05_0.6",
}
VALID_GRAPH_ENCODER_SHARING_MODES = {
    "all_shared",
    "family_shared",
    "role_separate",
}
FIXED_ALPHA_MODE_VALUES = {"fixed_0.2": 0.2, "fixed_0.3": 0.3}
PAIR_LEARNED_ALPHA_MODES = {
    "constant",
    "pair_bounded_0.1_0.5",
    "pair_bounded_0.05_0.6",
}
BOUNDED_LEARNED_ALPHA_MODES = PAIR_LEARNED_ALPHA_MODES | {"global_learned"}
VALID_POSITION_ENCODING_MODES = {"node_add", "none", "attention"}
VALID_LAYER_FUSION_MODES = {"last", "concat_residual"}
VALID_GRAPH_POOLINGS = {"mean", "add", "attention", "multi"}
VALID_BOUNDED_TRANSFORMS = {"tanh", "slow_tanh", "arctan"}


def make_activation(name: str = "silu") -> nn.Module:
    normalized = name.lower().strip()
    if normalized in {"silu", "swish"}:
        return nn.SiLU()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "gelu":
        return nn.GELU()
    if normalized == "elu":
        return nn.ELU()
    if normalized == "leaky_relu":
        return nn.LeakyReLU()
    if normalized == "tanh":
        return nn.Tanh()
    raise ValueError(f"activation must be one of {sorted(VALID_ACTIVATIONS)}")


def build_gine_mlp(hidden_dim: int, num_layers: int, activation: str) -> nn.Sequential:
    if num_layers <= 0:
        raise ValueError("gine_mlp_layers must be a positive integer")
    layers: list[nn.Module] = []
    for layer_index in range(num_layers):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if layer_index < num_layers - 1:
            layers.append(make_activation(activation))
    return nn.Sequential(*layers)


def build_projection_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
    activation: str,
    dropout: float = 0.0,
) -> nn.Sequential:
    if num_layers <= 0:
        raise ValueError("Projection and fusion MLPs require a positive number of layers")
    layers: list[nn.Module] = []
    in_dim = input_dim
    for layer_index in range(num_layers):
        out_dim = output_dim if layer_index == num_layers - 1 else hidden_dim
        layers.extend(
            [
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                make_activation(activation),
            ]
        )
        if dropout > 0 and layer_index < num_layers - 1:
            layers.append(nn.Dropout(dropout))
        in_dim = hidden_dim
    return nn.Sequential(*layers)


def build_hidden_mlp(
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    activation: str,
    dropout: float = 0.0,
) -> tuple[nn.Module, int]:
    if num_layers < 0:
        raise ValueError("The number of MLP layers must be nonnegative")
    if num_layers == 0:
        return nn.Identity(), input_dim
    layers: list[nn.Module] = []
    in_dim = input_dim
    for layer_index in range(num_layers):
        layers.append(nn.Linear(in_dim, hidden_dim))
        if layer_index == 0:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(make_activation(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = hidden_dim
    return nn.Sequential(*layers), hidden_dim


def build_scalar_head(
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    activation: str,
    dropout: float = 0.0,
) -> nn.Sequential:
    trunk, trunk_dim = build_hidden_mlp(input_dim, hidden_dim, num_layers, activation, dropout)
    return nn.Sequential(trunk, nn.Linear(trunk_dim, 1))


def bounded_tanh(raw: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    if not lower < upper:
        raise ValueError("Parameter bounds must satisfy lower < upper")
    center = 0.5 * (float(lower) + float(upper))
    radius = 0.5 * (float(upper) - float(lower))
    return center + radius * torch.tanh(raw)


def bounded_parameter_transform(
    raw: torch.Tensor,
    lower: float,
    upper: float,
    *,
    transform: str = "tanh",
    temperature: float = 2.0,
) -> torch.Tensor:
    """Map an unconstrained value into fixed open bounds."""

    if not lower < upper:
        raise ValueError("Parameter bounds must satisfy lower < upper")
    normalized_transform = str(transform).strip().lower()
    if normalized_transform not in VALID_BOUNDED_TRANSFORMS:
        raise ValueError(
            f"bounded_transform must be one of {sorted(VALID_BOUNDED_TRANSFORMS)}"
        )
    if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError("bounded_transform_temperature must be finite and positive")
    if normalized_transform == "tanh":
        return bounded_tanh(raw, lower, upper)
    if normalized_transform == "slow_tanh":
        normalized = torch.tanh(raw / float(temperature))
    else:
        normalized = (2.0 / math.pi) * torch.atan((math.pi / 2.0) * raw)
    center = 0.5 * (float(lower) + float(upper))
    radius = 0.5 * (float(upper) - float(lower))
    value = center + radius * normalized
    if normalized_transform == "arctan":
        lower_tensor = torch.full_like(value, float(lower))
        upper_tensor = torch.full_like(value, float(upper))
        value = torch.maximum(value, torch.nextafter(lower_tensor, upper_tensor))
        value = torch.minimum(value, torch.nextafter(upper_tensor, lower_tensor))
    return value


def bounded_transform_diagnostics(
    raw: torch.Tensor,
    *,
    transform: str = "tanh",
    temperature: float = 2.0,
) -> dict[str, torch.Tensor]:
    normalized_transform = str(transform).strip().lower()
    if normalized_transform == "tanh":
        normalized = torch.tanh(raw)
        derivative = 1.0 - normalized.square()
    elif normalized_transform == "slow_tanh":
        normalized = torch.tanh(raw / float(temperature))
        derivative = (1.0 - normalized.square()) / float(temperature)
    elif normalized_transform == "arctan":
        scaled = (math.pi / 2.0) * raw
        normalized = (2.0 / math.pi) * torch.atan(scaled)
        derivative = 1.0 / (1.0 + scaled.square())
    else:
        raise ValueError(
            f"bounded_transform must be one of {sorted(VALID_BOUNDED_TRANSFORMS)}"
        )
    return {
        "normalized_derivative": derivative.clamp_min(0.0),
        "boundary_distance_fraction": (0.5 * (1.0 - normalized.abs())).clamp_min(0.0),
    }


def inverse_bounded_transform(
    value: float,
    lower: float,
    upper: float,
    *,
    transform: str = "tanh",
    temperature: float = 2.0,
) -> float:
    if not lower < value < upper:
        if value == 0.5 * (lower + upper):
            return 0.0
        raise ValueError("Initialization targets must lie strictly inside the parameter bounds")
    normalized = (float(value) - 0.5 * (lower + upper)) / (0.5 * (upper - lower))
    normalized = min(max(normalized, -1.0 + 1e-12), 1.0 - 1e-12)
    normalized_transform = str(transform).strip().lower()
    if normalized_transform == "tanh":
        return math.atanh(normalized)
    if normalized_transform == "slow_tanh":
        return float(temperature) * math.atanh(normalized)
    if normalized_transform == "arctan":
        return (2.0 / math.pi) * math.tan((math.pi / 2.0) * normalized)
    raise ValueError(
        f"bounded_transform must be one of {sorted(VALID_BOUNDED_TRANSFORMS)}"
    )


class RoutingGraphAttention(nn.Module):
    """Graph attention whose structural relation changes scores, never values."""

    PATH_STRUCTURAL_DIM = 6
    RELATION_DIM = PATH_STRUCTURAL_DIM * 2

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or heads <= 0 or hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by gat_heads for routing attention")
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.head_dim = self.hidden_dim // self.heads
        projected_dim = self.heads * self.head_dim
        self.query = nn.Linear(hidden_dim, projected_dim, bias=False)
        self.key = nn.Linear(hidden_dim, projected_dim, bias=False)
        self.value = nn.Linear(hidden_dim, projected_dim, bias=False)
        self.edge_score = nn.Linear(hidden_dim, projected_dim, bias=False)
        self.relation_score = nn.Linear(self.RELATION_DIM, projected_dim, bias=False)
        self.attention_vector = nn.Parameter(
            torch.empty(self.heads, self.head_dim)
        )
        self.output = nn.Linear(projected_dim, hidden_dim, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.negative_slope = 0.2
        self.reset_parameters()
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def reset_parameters(self) -> None:
        for layer in (
            self.query,
            self.key,
            self.value,
            self.edge_score,
            self.relation_score,
            self.output,
        ):
            layer.reset_parameters()
        nn.init.xavier_uniform_(self.attention_vector)

    @classmethod
    def structural_relation(
        cls,
        struct_pos: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if struct_pos.ndim != 2 or struct_pos.shape[1] < cls.PATH_STRUCTURAL_DIM:
            raise ValueError("struct_pos requires six permutation-invariant path statistics")


        path_features = struct_pos[:, -cls.PATH_STRUCTURAL_DIM :]
        source_path = path_features.index_select(0, source)
        target_path = path_features.index_select(0, target)
        return torch.cat(
            [torch.abs(source_path - target_path), source_path * target_path],
            dim=-1,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        *,
        struct_pos: torch.Tensor,
        use_structural_relation: bool,
    ) -> torch.Tensor:
        edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)
        num_nodes = int(x.shape[0])
        loop_nodes = torch.arange(num_nodes, device=x.device, dtype=torch.long)
        loop_edges = torch.stack([loop_nodes, loop_nodes], dim=0)
        edge_index = torch.cat([edge_index, loop_edges], dim=1)
        loop_attr = torch.zeros(
            (num_nodes, self.hidden_dim), device=x.device, dtype=x.dtype
        )
        edge_attr = torch.cat([edge_attr, loop_attr], dim=0)
        source, target = edge_index[0], edge_index[1]

        query = self.query(x).reshape(num_nodes, self.heads, self.head_dim)
        key = self.key(x).reshape(num_nodes, self.heads, self.head_dim)
        value = self.value(x).reshape(num_nodes, self.heads, self.head_dim)
        edge_term = self.edge_score(edge_attr).reshape(
            -1, self.heads, self.head_dim
        )
        if use_structural_relation:
            relation = self.structural_relation(struct_pos, source, target)
        else:
            relation = torch.zeros(
                (source.numel(), self.RELATION_DIM), device=x.device, dtype=x.dtype
            )
        relation_term = self.relation_score(relation).reshape(
            -1, self.heads, self.head_dim
        )
        score_hidden = F.leaky_relu(
            query.index_select(0, target)
            + key.index_select(0, source)
            + edge_term
            + relation_term,
            negative_slope=self.negative_slope,
        )
        scale = math.sqrt(float(self.head_dim))
        score = (score_hidden * self.attention_vector).sum(dim=-1) / scale
        alpha = softmax(score, target, num_nodes=num_nodes)
        dropped_alpha = self.attention_dropout(alpha)
        message = dropped_alpha.unsqueeze(-1) * value.index_select(0, source)
        aggregated = torch.zeros(
            (num_nodes, self.heads, self.head_dim), device=x.device, dtype=x.dtype
        )
        aggregated.index_add_(0, target, message)

        if _COLLECT_DIAGNOSTICS:
            with torch.no_grad():
                entropy = torch.zeros(
                    (num_nodes, self.heads), device=x.device, dtype=x.dtype
                )
                entropy.index_add_(
                    0,
                    target,
                    -(alpha * alpha.clamp_min(1e-12).log()),
                )
                relation_contribution = (
                    relation_term * self.attention_vector
                ).sum(dim=-1) / scale
                self_loop = source == target
                self.last_diagnostics = {
                    "entropy": entropy.mean().detach(),
                    "self_loop_attention_ratio": (
                        alpha[self_loop].sum() / alpha.sum().clamp_min(1e-12)
                    ).detach(),
                    "structural_score_mean": relation_contribution.mean().detach(),
                    "structural_score_std": relation_contribution.std(
                        unbiased=False
                    ).detach(),
                }
        else:

            self.last_diagnostics = {}
        return self.output(aggregated.reshape(num_nodes, -1))


class MolecularGraphEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        num_layers: int | None = None,
        gine_layers: int | None = None,
        gat_layers: int = 0,
        gat_heads: int = 4,
        graph_pooling: str = "mean",
        dropout: float = 0.1,
        struct_pos_dim: int = 14,
        use_structural_position_encoding: bool = True,
        position_encoding_mode: str | None = None,
        layer_fusion_mode: str = "last",
        layer_fusion_dropout: float = 0.0,
        layer_fusion_scale: float = 0.1,
        readout_fusion_dropout: float = 0.0,
        activation: str = "silu",
        gine_mlp_layers: int = 2,
        graph_output_layers: int = 1,
        atom_encoder_layers: int = 1,
        bond_encoder_layers: int = 1,
        atom_categorical_vocab_sizes: tuple[int, ...] = DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES,
        bond_categorical_vocab_sizes: tuple[int, ...] = DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES,
        use_xtb_features: bool = True,
        use_gasteiger_features: bool = False,
        xtb_feature_hidden_dim: int | None = None,
        xtb_node_group_layers: int = 1,
        xtb_node_fusion_layers: int = 1,
        xtb_aux_layers: int = 1,
        xtb_feature_dropout: float = 0.15,
        xtb_fusion_mode: str = "direct_residual",
        xtb_fusion_layers: int = 1,
        xtb_fusion_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if gine_layers is None:
            gine_layers = 2 if num_layers is None else num_layers
        if gine_layers < 0 or gat_layers < 0:
            raise ValueError("gine_layers and gat_layers must be nonnegative integers")
        if gat_heads <= 0:
            raise ValueError("gat_heads must be a positive integer")
        if struct_pos_dim <= 0:
            raise ValueError("struct_pos_dim must be a positive integer")
        if not isinstance(use_structural_position_encoding, bool):
            raise TypeError("use_structural_position_encoding must be a boolean")
        implicit_position_mode = position_encoding_mode is None
        if position_encoding_mode is None:
            position_encoding_mode = (
                "node_add" if use_structural_position_encoding else "none"
            )
        position_encoding_mode = str(position_encoding_mode).strip().lower()
        if position_encoding_mode not in VALID_POSITION_ENCODING_MODES:
            raise ValueError(
                "position_encoding_mode must be one of "
                f"{sorted(VALID_POSITION_ENCODING_MODES)}"
            )
        if position_encoding_mode == "attention" and gat_layers < 1:
            raise ValueError("Attention-based position encoding requires at least one GAT layer")
        layer_fusion_mode = str(layer_fusion_mode).strip().lower()
        if layer_fusion_mode not in VALID_LAYER_FUSION_MODES:
            raise ValueError(
                f"layer_fusion_mode must be one of {sorted(VALID_LAYER_FUSION_MODES)}"
            )
        for name, value in (
            ("layer_fusion_dropout", layer_fusion_dropout),
            ("readout_fusion_dropout", readout_fusion_dropout),
        ):
            if not 0.0 <= float(value) < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if not math.isfinite(float(layer_fusion_scale)):
            raise ValueError("layer_fusion_scale must be finite")
        graph_pooling = graph_pooling.lower().strip()
        if graph_pooling not in VALID_GRAPH_POOLINGS:
            raise ValueError(
                f"graph_pooling must be one of {sorted(VALID_GRAPH_POOLINGS)}"
            )
        self.graph_pooling = graph_pooling
        self.position_encoding_mode = position_encoding_mode
        self.layer_fusion_mode = layer_fusion_mode
        self.layer_fusion_scale = float(layer_fusion_scale)
        self.activation_name = activation.lower().strip()
        self.atom_encoder = StructuredAtomEncoder(
            hidden_dim=hidden_dim,
            num_layers=atom_encoder_layers,
            activation=activation,
            categorical_vocab_sizes=atom_categorical_vocab_sizes,
        )
        self.bond_encoder = StructuredBondEncoder(
            hidden_dim=hidden_dim,
            num_layers=bond_encoder_layers,
            activation=activation,
            categorical_vocab_sizes=bond_categorical_vocab_sizes,
        )
        self.struct_pos_dim = int(struct_pos_dim)
        self.use_structural_position_encoding = position_encoding_mode != "none"
        self.struct_proj = (
            nn.Sequential(
                nn.Linear(struct_pos_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                make_activation(activation),
            )
            if position_encoding_mode == "node_add"
            else None
        )
        self.gine_layers = nn.ModuleList(
            GINEConv(
                build_gine_mlp(hidden_dim, gine_mlp_layers, activation),
                train_eps=True,
                edge_dim=hidden_dim,
            )
            for _ in range(gine_layers)
        )
        self.gine_norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(gine_layers))
        self.uses_routing_attention = (
            not implicit_position_mode and position_encoding_mode in {"none", "attention"}
        )
        if self.uses_routing_attention:
            self.gat_layers = nn.ModuleList(
                RoutingGraphAttention(hidden_dim, gat_heads, dropout)
                for _ in range(gat_layers)
            )
        else:
            self.gat_layers = nn.ModuleList(
                GATv2Conv(
                    hidden_dim,
                    hidden_dim,
                    heads=gat_heads,
                    concat=False,
                    edge_dim=hidden_dim,
                    dropout=dropout,
                    add_self_loops=True,
                )
                for _ in range(gat_layers)
            )
        self.gat_norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(gat_layers))
        self.activation = make_activation(activation)
        self.dropout = nn.Dropout(dropout)
        num_layer_states = 1 + int(gine_layers) + int(gat_layers)
        if self.layer_fusion_mode == "concat_residual":
            self.layer_fusion = nn.Sequential(
                nn.Linear(num_layer_states * hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                make_activation(activation),
            )
            self.layer_fusion_dropout = nn.Dropout(layer_fusion_dropout)
            self.layer_fusion_norm = nn.LayerNorm(hidden_dim)
        self.attention_pool = AttentionalAggregation(
            gate_nn=nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2 if hidden_dim >= 2 else 1),
                make_activation(activation),
                nn.Linear(hidden_dim // 2 if hidden_dim >= 2 else 1, 1),
            )
        )
        if self.graph_pooling == "multi":
            self.readout_fusion = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                make_activation(activation),
            )
            self.readout_fusion_dropout = nn.Dropout(readout_fusion_dropout)
            self.readout_norm = nn.LayerNorm(hidden_dim)
        if graph_output_layers < 0:
            raise ValueError("graph_output_layers must be a nonnegative integer")
        if graph_output_layers == 0 and embedding_dim != hidden_dim:
            raise ValueError("embedding_dim must equal hidden_dim when the graph output projection is disabled")
        self.out = nn.Identity() if graph_output_layers == 0 else build_projection_mlp(
            input_dim=hidden_dim,
            output_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=graph_output_layers,
            activation=activation,
        )
        if not isinstance(use_xtb_features, bool):
            raise TypeError("use_xtb_features must be a boolean")
        if use_xtb_features and use_gasteiger_features:
            raise ValueError("Select either xTB or Gasteiger node features")
        self.use_xtb_features = use_xtb_features
        self.use_gasteiger_features = use_gasteiger_features
        if use_xtb_features:
            self.xtb_adapter = XTBFeatureAdapter(
                hidden_dim=hidden_dim,
                feature_hidden_dim=xtb_feature_hidden_dim,
                xtb_node_group_layers=xtb_node_group_layers,
                xtb_node_fusion_layers=xtb_node_fusion_layers,
                xtb_aux_layers=xtb_aux_layers,
                xtb_feature_dropout=xtb_feature_dropout,
                activation=activation,
            )
            fusion_kwargs = {
                "hidden_dim": hidden_dim,
                "mode": xtb_fusion_mode,
                "num_layers": xtb_fusion_layers,
                "dropout": xtb_fusion_dropout,
                "activation": activation,
            }
            self.xtb_node_representation_fusion = XTBRepresentationFusion(
                **fusion_kwargs
            )
            self.xtb_edge_representation_fusion = XTBRepresentationFusion(
                **fusion_kwargs
            )
            self.xtb_graph_representation_fusion = XTBRepresentationFusion(
                **fusion_kwargs
            )
        elif use_gasteiger_features:
            self.gasteiger_adapter = GasteigerFeatureAdapter(
                hidden_dim=hidden_dim, num_layers=xtb_node_group_layers,
                feature_dropout=xtb_feature_dropout, activation=activation,
            )
            self.gasteiger_node_representation_fusion = XTBRepresentationFusion(
                hidden_dim=hidden_dim, mode=xtb_fusion_mode,
                num_layers=xtb_fusion_layers, dropout=xtb_fusion_dropout,
                activation=activation,
            )
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    @staticmethod
    def _state_diagnostics(
        x: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        prefix: str,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            values = x.detach()
            norms = values.norm(dim=-1)
            normalized = F.normalize(values, p=2.0, dim=-1)
            graph_sums = global_add_pool(normalized, batch, size=num_graphs)
            counts = global_add_pool(
                torch.ones((values.shape[0], 1), device=values.device, dtype=values.dtype),
                batch,
                size=num_graphs,
            ).squeeze(-1)
            valid_graphs = counts > 1
            cosine = values.new_zeros(())
            if bool(valid_graphs.any()):
                pair_cosine = (
                    graph_sums.square().sum(dim=-1) - counts
                ) / (counts * (counts - 1.0)).clamp_min(1.0)
                cosine = pair_cosine[valid_graphs].mean()
            return {
                f"{prefix}_embedding_norm_mean": norms.mean(),
                f"{prefix}_embedding_norm_std": norms.std(unbiased=False),
                f"{prefix}_node_cosine_similarity": cosine,
                f"{prefix}_feature_std": values.std(dim=0, unbiased=False).mean(),
            }

    def pool(self, x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        if self.graph_pooling == "mean":
            return global_mean_pool(x, batch, size=num_graphs)
        if self.graph_pooling == "add":
            return global_add_pool(x, batch, size=num_graphs)
        attention = self.attention_pool(x, index=batch, dim_size=num_graphs)
        if self.graph_pooling == "attention":
            return attention
        mean = global_mean_pool(x, batch, size=num_graphs)
        max_ = global_max_pool(x, batch, size=num_graphs)
        readout_delta = self.readout_fusion(torch.cat([mean, max_, attention], dim=-1))
        pooled = self.readout_norm(
            mean + self.readout_fusion_dropout(readout_delta)
        )
        if _COLLECT_DIAGNOSTICS:
            with torch.no_grad():
                self.last_diagnostics.update(
                    {
                        "readout_mean_branch_norm": mean.detach().norm(dim=-1).mean(),
                        "readout_max_branch_norm": max_.detach().norm(dim=-1).mean(),
                        "readout_attention_branch_norm": attention.detach().norm(dim=-1).mean(),
                        "readout_delta_norm": readout_delta.detach().norm(dim=-1).mean(),
                    }
                )
        return pooled

    def forward(self, graph_batch: Any) -> torch.Tensor:
        if graph_batch is None:
            raise ValueError("Missing graph_batch")
        x = self.atom_encoder(
            graph_batch.atom_categorical,
            graph_batch.atom_continuous,
            graph_batch.atom_flags,
        )
        edge_index = graph_batch.edge_index.to(device=x.device)
        edge_attr = self.bond_encoder(
            graph_batch.bond_categorical,
            graph_batch.bond_flags,
        ).to(device=x.device, dtype=x.dtype)
        struct_pos = graph_batch.struct_pos
        if (
            not struct_pos.is_floating_point()
            or struct_pos.ndim != 2
            or struct_pos.shape != (x.shape[0], self.struct_pos_dim)
        ):
            raise ValueError(
                "Expected struct_pos to be a "
                f"floating-point tensor with shape [N, {self.struct_pos_dim}]"
            )
        if not torch.isfinite(struct_pos).all():
            raise ValueError("struct_pos must contain only finite values")
        position_context = (
            self.struct_proj(struct_pos.to(device=x.device, dtype=x.dtype))
            if self.struct_proj is not None
            else torch.zeros_like(x)
        )
        struct_pos = struct_pos.to(device=x.device, dtype=x.dtype)

        graph_delta = None
        if hasattr(self, "xtb_adapter"):
            (
                node_delta,
                edge_delta,
                graph_delta,
                node_available,
                edge_available,
                graph_available,
            ) = self.xtb_adapter(
                graph_batch,
                node_reference=x,
                edge_reference=edge_attr,
                graph_reference=x,
                return_availability=True,
            )
            x = self.xtb_node_representation_fusion(
                x,
                node_delta,
                node_available,
            )
            edge_attr = self.xtb_edge_representation_fusion(
                edge_attr,
                edge_delta,
                edge_available,
            )

        if self.use_gasteiger_features:
            node_delta, node_available = self.gasteiger_adapter(graph_batch, x)
            x = self.gasteiger_node_representation_fusion(x, node_delta, node_available)

        batch = graph_batch.batch.to(device=x.device)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        layer_states = [x]
        if _COLLECT_DIAGNOSTICS:
            self.last_diagnostics = self._state_diagnostics(
                x, batch, num_graphs, "layer_0"
            )
        else:

            self.last_diagnostics = {}
        layer_count = 0
        for conv, norm in zip(self.gine_layers, self.gine_norms):
            residual = x
            message_input = (
                x + position_context
                if self.position_encoding_mode == "node_add"
                else x
            )
            updated = conv(message_input, edge_index, edge_attr)
            x = norm(residual + self.dropout(self.activation(updated)))
            layer_count += 1
            layer_states.append(x)
            if _COLLECT_DIAGNOSTICS:
                self.last_diagnostics.update(
                    self._state_diagnostics(
                        x, batch, num_graphs, f"layer_{layer_count}"
                    )
                )

        for gat_index, (conv, norm) in enumerate(zip(self.gat_layers, self.gat_norms)):
            residual = x
            if isinstance(conv, RoutingGraphAttention):
                updated = conv(
                    x,
                    edge_index,
                    edge_attr,
                    struct_pos=struct_pos,
                    use_structural_relation=self.position_encoding_mode == "attention",
                )
                if _COLLECT_DIAGNOSTICS:
                    self.last_diagnostics.update(
                        {
                            f"attention_{gat_index}_{name}": value
                            for name, value in conv.last_diagnostics.items()
                        }
                    )
            else:
                message_input = (
                    x + position_context
                    if self.position_encoding_mode == "node_add"
                    else x
                )
                updated = conv(message_input, edge_index, edge_attr)
            x = norm(residual + self.dropout(self.activation(updated)))
            layer_count += 1
            layer_states.append(x)
            if _COLLECT_DIAGNOSTICS:
                self.last_diagnostics.update(
                    self._state_diagnostics(
                        x, batch, num_graphs, f"layer_{layer_count}"
                    )
                )

        if layer_count == 0 and self.position_encoding_mode == "node_add":
            x = x + position_context
            layer_states[0] = x
        if self.layer_fusion_mode == "concat_residual":
            x_last = x
            layer_delta = self.layer_fusion(torch.cat(layer_states, dim=-1))
            x = self.layer_fusion_norm(
                x_last
                + self.layer_fusion_scale
                * self.layer_fusion_dropout(layer_delta)
            )
            if _COLLECT_DIAGNOSTICS:
                with torch.no_grad():
                    last_norm = x_last.detach().norm(dim=-1).mean()
                    delta_norm = layer_delta.detach().norm(dim=-1).mean()
                    self.last_diagnostics.update(
                        {
                            "layer_fusion_delta_norm": delta_norm,
                            "layer_fusion_x_last_norm": last_norm,
                            "layer_fusion_delta_to_last_ratio": (
                                delta_norm / last_norm.clamp_min(1e-12)
                            ),
                            "layer_fusion_scale": x.new_tensor(self.layer_fusion_scale),
                        }
                    )
        pooled = self.pool(x, batch, num_graphs)
        if graph_delta is not None:
            pooled = self.xtb_graph_representation_fusion(
                pooled,
                graph_delta,
                graph_available,
            )
        return self.out(pooled)


class RoleAdapter(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_layers: int = 1,
        dropout: float = 0.1,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if num_layers < 0:
            raise ValueError("role_adapter_layers must be a nonnegative integer")
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                    make_activation(activation),
                    nn.Dropout(dropout),
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x


class DESRatioInteractionFusion(nn.Module):
    """Fuse ordered HBA/HBD embeddings with explicit DES formulation ratios."""

    RATIO_FEATURE_DIM = 4

    def __init__(
        self,
        embedding_dim: int,
        ratio_hidden_dim: int | None = None,
        ratio_encoder_layers: int = 2,
        interaction_layers: int = 2,
        ratio_gate_layers: int = 1,
        fusion_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        ratio_hidden_dim = int(ratio_hidden_dim or embedding_dim)
        if ratio_hidden_dim <= 0:
            raise ValueError("des_ratio_hidden_dim must be a positive integer")
        for name, value in (
            ("des_ratio_encoder_layers", ratio_encoder_layers),
            ("des_interaction_layers", interaction_layers),
            ("des_ratio_gate_layers", ratio_gate_layers),
            ("des_fusion_layers", fusion_layers),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.embedding_dim = int(embedding_dim)
        self.ratio_encoder = build_projection_mlp(
            input_dim=self.RATIO_FEATURE_DIM,
            output_dim=self.embedding_dim,
            hidden_dim=ratio_hidden_dim,
            num_layers=ratio_encoder_layers,
            activation=activation,
            dropout=dropout,
        )
        self.interaction = build_projection_mlp(
            input_dim=self.embedding_dim * 4,
            output_dim=self.embedding_dim,
            hidden_dim=self.embedding_dim,
            num_layers=interaction_layers,
            activation=activation,
            dropout=dropout,
        )
        self.ratio_gate_trunk, ratio_gate_output_dim = build_hidden_mlp(
            input_dim=self.embedding_dim,
            hidden_dim=ratio_hidden_dim,
            num_layers=ratio_gate_layers - 1,
            activation=activation,
            dropout=dropout,
        )
        self.ratio_gate_output = nn.Linear(ratio_gate_output_dim, self.embedding_dim)
        self.fusion = build_projection_mlp(
            input_dim=self.embedding_dim * 4,
            output_dim=self.embedding_dim,
            hidden_dim=self.embedding_dim,
            num_layers=fusion_layers,
            activation=activation,
            dropout=dropout,
        )
        self.delta_dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(self.embedding_dim)

    def interaction_features(self, hba_embedding: torch.Tensor, hbd_embedding: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [hba_embedding, hbd_embedding, hba_embedding * hbd_embedding,
             torch.abs(hba_embedding - hbd_embedding)], dim=-1,
        )

    def fusion_features(self, hba, hbd, ratio, weighted_hba, weighted_hbd,
                        gated_interaction, ratio_embedding, partner_embedding):
        return torch.cat([weighted_hba, weighted_hbd, gated_interaction, ratio_embedding], dim=-1)

    def ratio_gate_features(self, hba, hbd, ratio_embedding):
        return ratio_embedding

    def forward(
        self,
        hba_embedding: torch.Tensor,
        hbd_embedding: torch.Tensor,
        ratio_features: torch.Tensor,
        partner_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hba_embedding.shape != hbd_embedding.shape:
            raise ValueError("HBA and HBD embeddings must have matching shapes")
        if hba_embedding.ndim != 2 or hba_embedding.shape[-1] != self.embedding_dim:
            raise ValueError("Expected HBA and HBD embeddings with shape [N, embedding_dim]")
        if ratio_features.shape != (hba_embedding.shape[0], self.RATIO_FEATURE_DIM):
            raise ValueError("Expected DES ratio_features with shape [N, 4]")
        if not torch.isfinite(ratio_features).all():
            raise ValueError("DES ratio_features contains non-finite values")

        weights = ratio_features[:, :2].clamp_min(0.0)
        weight_sum = weights.sum(dim=-1, keepdim=True)
        if bool((weight_sum <= 0.0).any()):
            raise ValueError("DES HBA and HBD weights must have a positive sum")
        weights = weights / weight_sum
        hba_weight = weights[:, :1]
        hbd_weight = weights[:, 1:2]

        ratio_embedding = self.ratio_encoder(ratio_features)
        interaction_embedding = self.interaction(self.interaction_features(hba_embedding, hbd_embedding))
        ratio_gate = torch.sigmoid(
            self.ratio_gate_output(self.ratio_gate_trunk(
                self.ratio_gate_features(hba_embedding, hbd_embedding, ratio_embedding)))
        )
        mixing_strength = (4.0 * hba_weight * hbd_weight).clamp(0.0, 1.0)
        gated_interaction = mixing_strength * ratio_gate * interaction_embedding
        weighted_hba = hba_weight * hba_embedding
        weighted_hbd = hbd_weight * hbd_embedding
        weighted_base = weighted_hba + weighted_hbd
        fusion_delta = self.fusion(
            self.fusion_features(
                hba_embedding, hbd_embedding, ratio_features, weighted_hba, weighted_hbd,
                gated_interaction, ratio_embedding, partner_embedding,
            )
        )
        return self.output_norm(weighted_base + self.delta_dropout(fusion_delta))


class DESStoichiometricMean(nn.Module):

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.output_norm = nn.LayerNorm(self.embedding_dim)

    def forward(self, hba_embedding, hbd_embedding, ratio_features, partner_embedding=None):
        if hba_embedding.shape != hbd_embedding.shape:
            raise ValueError("HBA and HBD embeddings must have matching shapes")
        if ratio_features.shape != (len(hba_embedding), DESRatioInteractionFusion.RATIO_FEATURE_DIM):
            raise ValueError("Expected DES ratio_features with shape [N, 4]")
        if not torch.isfinite(ratio_features).all():
            raise ValueError("DES ratio_features contains non-finite values")
        weights = ratio_features[:, :2].clamp_min(0.0)
        total = weights.sum(dim=-1, keepdim=True)
        if bool((total <= 0).any()):
            raise ValueError("DES HBA and HBD weights must have a positive sum")
        weights = weights / total
        return self.output_norm(weights[:, :1] * hba_embedding + weights[:, 1:2] * hbd_embedding)


class DESPairInteraction(nn.Module):
    """Zero-initialized pair-specific DES residual before the NRTL head."""

    def __init__(self, embedding_dim: int, dropout: float, activation: str):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(5 * embedding_dim + 4, embedding_dim),
            make_activation(activation),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(embedding_dim, embedding_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def interaction_features(self, a, b, partner, recipe):
        return torch.cat([a, b, partner, a * partner, b * partner, recipe], dim=-1)

    def forward(self, components, positions, hba, hbd, ratio, owner, weight):
        batch_size, n_components, width = components.shape
        member_positions = positions.index_select(0, owner)
        partner = components.index_select(0, member_positions[:, 0])
        a = hba.index_select(0, owner)[:, None, :].expand_as(partner)
        b = hbd[:, None, :].expand_as(partner)
        recipe = ratio.index_select(0, owner)[:, None, :].expand(-1, n_components, -1)
        hidden = self.hidden(self.interaction_features(a, b, partner, recipe))
        member_delta = self.output(hidden)
        delta = components.new_zeros((len(positions), n_components, width)).index_add(
            0, owner, member_delta * weight[:, None, None],
        )
        result = components[:, :, None, :].expand(batch_size, n_components, n_components, width).clone()
        result[positions[:, 0], positions[:, 1], :, :] += delta
        return result


class DESBilinearPairInteraction(DESPairInteraction):
    """Low-rank bilinear HBA/HBD/partner interaction branch weighted by DES recipe ratios."""

    def __init__(self, embedding_dim: int, dropout: float, activation: str):
        super().__init__(embedding_dim, dropout, activation)
        rank = max(4, embedding_dim // 4)
        self.projections = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, rank, bias=False))
            for _ in range(3)
        ])
        self.hidden = nn.Sequential(
            nn.Linear(3 * embedding_dim + 3 * rank + 4, embedding_dim),
            make_activation(activation), nn.Dropout(dropout),
        )

    def interaction_features(self, a, b, partner, recipe):
        u, v, w = [projection(value) for projection, value in zip(self.projections, (a, b, partner))]
        fractions = recipe[..., :2] / recipe[..., :2].sum(-1, keepdim=True)
        xa, xb = fractions[..., :1], fractions[..., 1:2]
        return torch.cat([a, b, partner, 4 * xa * xb * u * v, xa * u * w, xb * v * w, recipe], dim=-1)


class ComponentEmbeddingLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        gine_layers: int = 2,
        gat_layers: int = 0,
        gat_heads: int = 4,
        graph_pooling: str = "mean",
        share_graph_encoder: bool = False,
        graph_encoder_sharing_mode: str | None = None,
        role_adapter_layers: int = 1,
        dropout: float = 0.1,
        activation: str = "silu",
        gine_mlp_layers: int = 2,
        graph_output_layers: int = 1,
        use_structural_position_encoding: bool = True,
        position_encoding_mode: str | None = None,
        layer_fusion_mode: str = "last",
        layer_fusion_dropout: float = 0.0,
        layer_fusion_scale: float = 0.1,
        readout_fusion_dropout: float = 0.0,
        il_fusion_layers: int = 2,
        des_role_adapter_layers: int | None = None,
        des_ratio_hidden_dim: int | None = None,
        des_ratio_encoder_layers: int = 2,
        des_interaction_layers: int = 2,
        des_ratio_gate_layers: int = 1,
        des_fusion_layers: int = 2,
        des_member_pooling: str = "pool_then_interaction",
        des_pair_context: bool = False,
        des_pair_context_mode: str = "mlp",
        atom_encoder_layers: int = 1,
        bond_encoder_layers: int = 1,
        atom_categorical_vocab_sizes: tuple[int, ...] = DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES,
        bond_categorical_vocab_sizes: tuple[int, ...] = DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES,
        use_xtb_features: bool = True,
        use_gasteiger_features: bool = False,
        xtb_feature_hidden_dim: int | None = None,
        xtb_node_group_layers: int = 1,
        xtb_node_fusion_layers: int = 1,
        xtb_aux_layers: int = 1,
        xtb_feature_dropout: float = 0.15,
        xtb_fusion_mode: str = "direct_residual",
        xtb_fusion_layers: int = 1,
        xtb_fusion_dropout: float = 0.0,
        adapt_mode: str = "full",
        des_adapt_mode: str = "full",
    ) -> None:
        super().__init__()
        if adapt_mode not in {"full", "none_sum"}:
            raise ValueError("adapt_mode must be full or none_sum")
        self.adapt_mode = adapt_mode
        if des_adapt_mode not in {"full", "weighted_mean"}:
            raise ValueError("des_adapt_mode must be full or weighted_mean")
        if des_adapt_mode == "weighted_mean" and (
            des_pair_context or des_member_pooling != "pool_then_interaction"
        ):
            raise ValueError("The weighted_mean ablation requires pool_then_interaction with des_pair_context disabled")
        self.des_adapt_mode = des_adapt_mode
        self.embedding_dim = embedding_dim
        encoder_kwargs = {
            "hidden_dim": hidden_dim,
            "embedding_dim": embedding_dim,
            "gine_layers": gine_layers,
            "gat_layers": gat_layers,
            "gat_heads": gat_heads,
            "graph_pooling": graph_pooling,
            "dropout": dropout,
            "activation": activation,
            "gine_mlp_layers": gine_mlp_layers,
            "graph_output_layers": graph_output_layers,
            "use_structural_position_encoding": use_structural_position_encoding,
            "position_encoding_mode": position_encoding_mode,
            "layer_fusion_mode": layer_fusion_mode,
            "layer_fusion_dropout": layer_fusion_dropout,
            "layer_fusion_scale": layer_fusion_scale,
            "readout_fusion_dropout": readout_fusion_dropout,
            "atom_encoder_layers": atom_encoder_layers,
            "bond_encoder_layers": bond_encoder_layers,
            "atom_categorical_vocab_sizes": atom_categorical_vocab_sizes,
            "bond_categorical_vocab_sizes": bond_categorical_vocab_sizes,
            "use_xtb_features": use_xtb_features,
            "use_gasteiger_features": use_gasteiger_features,
            "xtb_feature_hidden_dim": xtb_feature_hidden_dim,
            "xtb_node_group_layers": xtb_node_group_layers,
            "xtb_node_fusion_layers": xtb_node_fusion_layers,
            "xtb_aux_layers": xtb_aux_layers,
            "xtb_feature_dropout": xtb_feature_dropout,
            "xtb_fusion_mode": xtb_fusion_mode,
            "xtb_fusion_layers": xtb_fusion_layers,
            "xtb_fusion_dropout": xtb_fusion_dropout,
        }
        if graph_encoder_sharing_mode is None:
            resolved_sharing_mode = (
                "all_shared" if bool(share_graph_encoder) else "family_shared"
            )
        else:
            resolved_sharing_mode = str(graph_encoder_sharing_mode).strip().lower()
            if resolved_sharing_mode not in VALID_GRAPH_ENCODER_SHARING_MODES:
                raise ValueError(
                    "graph_encoder_sharing_mode must be one of "
                    f"{sorted(VALID_GRAPH_ENCODER_SHARING_MODES)}"
                )
            if bool(share_graph_encoder) and resolved_sharing_mode != "all_shared":
                raise ValueError(
                    "share_graph_encoder=True requires "
                    "graph_encoder_sharing_mode=all_shared"
                )
        self.graph_encoder_sharing_mode = resolved_sharing_mode
        self.share_graph_encoder = resolved_sharing_mode == "all_shared"
        if resolved_sharing_mode == "all_shared":
            self.shared_encoder = MolecularGraphEncoder(**encoder_kwargs)
        elif resolved_sharing_mode == "family_shared":
            self.neutral_encoder = MolecularGraphEncoder(**encoder_kwargs)
            self.ion_encoder = MolecularGraphEncoder(**encoder_kwargs)
            self.des_encoder = MolecularGraphEncoder(**encoder_kwargs)
        else:
            self.neutral_encoder = MolecularGraphEncoder(**encoder_kwargs)
            self.cation_encoder = MolecularGraphEncoder(**encoder_kwargs)
            self.anion_encoder = MolecularGraphEncoder(**encoder_kwargs)
            self.hba_encoder = MolecularGraphEncoder(**encoder_kwargs)
            self.hbd_encoder = MolecularGraphEncoder(**encoder_kwargs)
        resolved_des_role_layers = (
            role_adapter_layers
            if des_role_adapter_layers is None
            else int(des_role_adapter_layers)
        )
        if adapt_mode == "none_sum":
            self.neutral_adapter = nn.Identity()
            self.cation_adapter = nn.Identity()
            self.anion_adapter = nn.Identity()
        else:
            self.neutral_adapter = RoleAdapter(embedding_dim, role_adapter_layers, dropout, activation)
            self.cation_adapter = RoleAdapter(embedding_dim, role_adapter_layers, dropout, activation)
            self.anion_adapter = RoleAdapter(embedding_dim, role_adapter_layers, dropout, activation)
        self.hba_adapter = RoleAdapter(
            embedding_dim,
            resolved_des_role_layers,
            dropout,
            activation,
        )
        self.hbd_adapter = RoleAdapter(
            embedding_dim,
            resolved_des_role_layers,
            dropout,
            activation,
        )
        self.il_fusion = None if adapt_mode == "none_sum" else build_projection_mlp(
            input_dim=embedding_dim * 2,
            output_dim=embedding_dim,
            hidden_dim=embedding_dim,
            num_layers=il_fusion_layers,
            activation=activation,
            dropout=dropout,
        )
        self.des_fusion = DESRatioInteractionFusion(
            embedding_dim=embedding_dim,
            ratio_hidden_dim=des_ratio_hidden_dim,
            ratio_encoder_layers=des_ratio_encoder_layers,
            interaction_layers=des_interaction_layers,
            ratio_gate_layers=des_ratio_gate_layers,
            fusion_layers=des_fusion_layers,
            dropout=dropout,
            activation=activation,
        )
        if des_adapt_mode == "weighted_mean":

            fusion = DESStoichiometricMean(embedding_dim)
            fusion.output_norm = self.des_fusion.output_norm
            self.hba_adapter = nn.Identity()
            self.hbd_adapter = nn.Identity()
            self.des_fusion = fusion
        if des_member_pooling not in {"pool_then_interaction", "interaction_then_pool"}:
            raise ValueError(f"Unknown DES member pooling order: {des_member_pooling}")
        self.des_member_pooling = des_member_pooling
        self.des_pair_fusion = None
        if des_pair_context_mode not in {"mlp", "bilinear"}:
            raise ValueError(f"Unknown DES pair interaction mode: {des_pair_context_mode}")
        if des_pair_context:
            with torch.random.fork_rng(devices=[]):
                context_class = DESBilinearPairInteraction if des_pair_context_mode == "bilinear" else DESPairInteraction
                self.des_pair_fusion = context_class(embedding_dim, dropout, activation)
        self.last_graph_diagnostics: dict[str, torch.Tensor] = {}
        self._graph_diagnostic_records: list[dict[str, torch.Tensor]] = []

    def _fuse_des_members(self, hba, hbd, ratio_features, owner, weight):
        """Pool multi-donor HBD embeddings before or after HBA-HBD ratio fusion."""
        if hbd.shape[0] == hba.shape[0]:
            return self.des_fusion(hba, hbd, ratio_features)
        if self.des_member_pooling == "interaction_then_pool":
            member_embeddings = self.des_fusion(
                hba.index_select(0, owner), hbd, ratio_features.index_select(0, owner),
            )
            return torch.zeros_like(hba).index_add(0, owner, member_embeddings * weight[:, None])
        pooled = torch.zeros_like(hba).index_add(0, owner, hbd * weight[:, None])
        return self.des_fusion(hba, pooled, ratio_features)

    def _encoder_for_role(self, role: str) -> MolecularGraphEncoder:
        if role not in {"neutral", "cation", "anion", "ion", "hba", "hbd", "des"}:
            raise ValueError(f"Unknown graph encoder role: {role}")
        if self.graph_encoder_sharing_mode == "all_shared":
            return self.shared_encoder
        if self.graph_encoder_sharing_mode == "role_separate":
            if role in {"ion", "des"}:
                raise ValueError(
                    f"role_separate requires a specific role instead of the {role!r} family"
                )
            return getattr(self, f"{role}_encoder")
        if role == "neutral":
            return self.neutral_encoder
        if role in {"cation", "anion", "ion"}:
            return self.ion_encoder
        return self.des_encoder

    def _encode_graph_batch(
        self,
        role: str,
        graph_batch: Any,
        adapter: nn.Module,
    ) -> torch.Tensor:
        encoder = self._encoder_for_role(role)
        encoded = encoder(graph_batch)
        if encoder.last_diagnostics:
            self._graph_diagnostic_records.append(dict(encoder.last_diagnostics))
        return adapter(encoded)

    def _finalize_graph_diagnostics(self) -> None:
        names = sorted(
            {
                name
                for record in self._graph_diagnostic_records
                for name in record
            }
        )
        self.last_graph_diagnostics = {}
        for name in names:
            values = [record[name] for record in self._graph_diagnostic_records if name in record]
            if values:
                self.last_graph_diagnostics[name] = torch.stack(values).mean().detach()

    def forward(self, batch: dict[str, Any], *, return_pair_context: bool = False):
        self._graph_diagnostic_records = []
        component_mask = batch["component_mask"]
        batch_size, max_components = component_mask.shape

        neutral_graph_batch = batch.get("neutral_graph_batch")
        neutral_embeddings = None
        if neutral_graph_batch is not None:
            neutral_embeddings = self._encode_graph_batch(
                "neutral", neutral_graph_batch, self.neutral_adapter
            )

        cation_graph_batch = batch.get("cation_graph_batch")
        anion_graph_batch = batch.get("anion_graph_batch")
        cation_embeddings = None
        anion_embeddings = None
        if cation_graph_batch is not None:
            cation_embeddings = self._encode_graph_batch(
                "cation", cation_graph_batch, self.cation_adapter
            )
        if anion_graph_batch is not None:
            anion_embeddings = self._encode_graph_batch(
                "anion", anion_graph_batch, self.anion_adapter
            )

        hba_graph_batch = batch.get("hba_graph_batch")
        hbd_graph_batch = batch.get("hbd_graph_batch")
        hba_embeddings = None
        hbd_embeddings = None
        if hba_graph_batch is not None:
            hba_embeddings = self._encode_graph_batch(
                "hba", hba_graph_batch, self.hba_adapter
            )
        if hbd_graph_batch is not None:
            hbd_embeddings = self._encode_graph_batch(
                "hbd", hbd_graph_batch, self.hbd_adapter
            )

        embedding_reference = next(
            (
                embeddings
                for embeddings in (
                    neutral_embeddings,
                    cation_embeddings,
                    anion_embeddings,
                    hba_embeddings,
                    hbd_embeddings,
                )
                if embeddings is not None
            ),
            None,
        )
        if embedding_reference is None:
            parameter_reference = next(self.parameters())
            device = parameter_reference.device
            dtype = parameter_reference.dtype
        else:
            device = embedding_reference.device
            dtype = embedding_reference.dtype
        component_embeddings = torch.zeros(
            (batch_size, max_components, self.embedding_dim),
            dtype=dtype,
            device=device,
        )

        if neutral_embeddings is not None:
            positions = batch["neutral_component_positions"].to(device=device)
            graph_indices = batch.get("neutral_graph_indices")
            if graph_indices is None:
                graph_indices = torch.arange(len(positions), device=device)
            else:
                graph_indices = graph_indices.to(device=device)
            occurrence_embeddings = neutral_embeddings.index_select(0, graph_indices)
            component_embeddings[positions[:, 0], positions[:, 1]] = occurrence_embeddings

        slot_count = batch_size * max_components
        cation_by_slot = torch.zeros(
            (slot_count, self.embedding_dim),
            dtype=dtype,
            device=device,
        )
        anion_by_slot = torch.zeros_like(cation_by_slot)
        cation_present = torch.zeros(slot_count, dtype=torch.bool, device=device)
        anion_present = torch.zeros_like(cation_present)
        if cation_embeddings is not None:
            positions = batch["cation_component_positions"].to(device=device)
            graph_indices = batch.get("cation_graph_indices")
            if graph_indices is None:
                graph_indices = torch.arange(len(positions), device=device)
            else:
                graph_indices = graph_indices.to(device=device)
            occurrence_embeddings = cation_embeddings.index_select(0, graph_indices)
            flat_positions = positions[:, 0] * max_components + positions[:, 1]
            cation_by_slot = cation_by_slot.index_copy(
                0,
                flat_positions,
                occurrence_embeddings,
            )
            cation_present[flat_positions] = True
        if anion_embeddings is not None:
            positions = batch["anion_component_positions"].to(device=device)
            graph_indices = batch.get("anion_graph_indices")
            if graph_indices is None:
                graph_indices = torch.arange(len(positions), device=device)
            else:
                graph_indices = graph_indices.to(device=device)
            occurrence_embeddings = anion_embeddings.index_select(0, graph_indices)
            flat_positions = positions[:, 0] * max_components + positions[:, 1]
            anion_by_slot = anion_by_slot.index_copy(
                0,
                flat_positions,
                occurrence_embeddings,
            )
            anion_present[flat_positions] = True

        ionic_positions = batch["ionic_component_positions"].to(device=device)
        if ionic_positions.numel():
            ionic_slots = (
                ionic_positions[:, 0] * max_components + ionic_positions[:, 1]
            )
            complete_ion_pair = (
                cation_present.index_select(0, ionic_slots)
                & anion_present.index_select(0, ionic_slots)
            )
            valid_positions = ionic_positions[complete_ion_pair]
            valid_slots = ionic_slots[complete_ion_pair]
            if valid_slots.numel():
                cation = cation_by_slot.index_select(0, valid_slots)
                anion = anion_by_slot.index_select(0, valid_slots)
                if self.adapt_mode == "none_sum":
                    il_embeddings = cation + anion
                else:
                    il_embeddings = self.il_fusion(
                        torch.cat([cation, anion], dim=-1)
                    )
                component_embeddings[
                    valid_positions[:, 0],
                    valid_positions[:, 1],
                ] = il_embeddings

        pair_embeddings = None
        des_positions = batch.get("des_component_positions")
        if des_positions is None:
            des_positions = torch.empty((0, 2), dtype=torch.long, device=device)
        else:
            des_positions = des_positions.to(device=device)
        if des_positions.numel():
            if hba_embeddings is None or hbd_embeddings is None:
                raise ValueError("DES positions require HBA and HBD graph embeddings")
            hba_positions = batch["hba_component_positions"].to(device=device)
            hbd_positions = batch["hbd_component_positions"].to(device=device)
            if not torch.equal(hba_positions, des_positions) or not torch.equal(
                hbd_positions,
                des_positions,
            ):
                raise ValueError("DES, HBA and HBD component positions are misaligned")
            hba_graph_indices = batch.get("hba_graph_indices")
            hbd_graph_indices = batch.get("hbd_graph_indices")
            if hba_graph_indices is None:
                hba_graph_indices = torch.arange(len(des_positions), device=device)
            else:
                hba_graph_indices = hba_graph_indices.to(device=device)
            if hbd_graph_indices is None:
                hbd_graph_indices = torch.arange(len(des_positions), device=device)
            else:
                hbd_graph_indices = hbd_graph_indices.to(device=device)
            hba_occurrences = hba_embeddings.index_select(0, hba_graph_indices)
            hbd_occurrences = hbd_embeddings.index_select(0, hbd_graph_indices)
            ratio_features = batch["des_ratio_features"].to(device=device, dtype=dtype)
            if ratio_features.shape[0] != des_positions.shape[0]:
                raise ValueError("DES ratio_features and component positions have different lengths")
            des_embeddings = self._fuse_des_members(
                hba_occurrences,
                hbd_occurrences,
                ratio_features,
                batch["hbd_pool_owner"].to(device=device),
                batch["hbd_pool_weight"].to(device=device, dtype=dtype),
            )
            component_embeddings[
                des_positions[:, 0],
                des_positions[:, 1],
            ] = des_embeddings
            if return_pair_context:
                if hasattr(self.des_fusion, "pair_context"):
                    pair_fusion = self.des_fusion.pair_context
                elif self.des_pair_fusion is not None:
                    pair_fusion = self.des_pair_fusion
                else:
                    raise ValueError("DES pair context requested without des_pair_context=True")
                pair_embeddings = pair_fusion(
                    component_embeddings, des_positions, hba_occurrences, hbd_occurrences,
                    ratio_features, batch["hbd_pool_owner"].to(device=device),
                    batch["hbd_pool_weight"].to(device=device, dtype=dtype),
                )

        self._finalize_graph_diagnostics()
        if return_pair_context:
            return component_embeddings, pair_embeddings
        return component_embeddings


class PairNRTLHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        tau_limit: float = 8.0,
        fixed_alpha: float = 0.3,
        activation: str = "silu",
        pair_head_layers: int = 2,
        nrtl_head_type: str = "direct_tau",
        nrtl_alpha_mode: str = "auto",
        pair_trunk_layers: int | None = None,
        symmetric_pair_trunk_layers: int | None = None,
        parameter_head_layers: int = 1,
        tau_t0_min: float = -8.0,
        tau_t0_max: float = 8.0,
        tau_t1_min: float = -2000.0,
        tau_t1_max: float = 2000.0,
        tau_t2_min: float = -2.0,
        tau_t2_max: float = 2.0,
        tau_t3_min: float = -0.02,
        tau_t3_max: float = 0.02,
        alpha_min: float = 0.05,
        alpha_max: float = 0.8,
        alpha_a0_min: float = 0.2,
        alpha_a0_max: float = 0.5,
        alpha_a1_min: float = -2e-4,
        alpha_a1_max: float = 2e-4,
        nrtl_temperature_min_K: float = 250.0,
        nrtl_temperature_max_K: float = 500.0,
        tau_center_min: float = -12.0,
        tau_center_max: float = 12.0,
        tau_slope_scaled_min: float = -8.0,
        tau_slope_scaled_max: float = 8.0,
        bounded_transform: str = "tanh",
        bounded_transform_temperature: float = 2.0,
        stable_parameter_head_init: bool = False,
        tau_center_initial: float = 0.0,
        tau_slope_scaled_initial: float = 0.0,
        alpha_initial: float = 0.3,
    ) -> None:
        super().__init__()
        if pair_head_layers < 0:
            raise ValueError("pair_head_layers must be a nonnegative integer")
        if parameter_head_layers < 0:
            raise ValueError("parameter_head_layers must be a nonnegative integer")
        normalized_head_type = nrtl_head_type.lower().strip()
        if normalized_head_type not in VALID_NRTL_HEAD_TYPES:
            raise ValueError(f"nrtl_head_type must be one of {sorted(VALID_NRTL_HEAD_TYPES)}")
        normalized_alpha_mode = nrtl_alpha_mode.lower().strip()
        if normalized_alpha_mode not in VALID_NRTL_ALPHA_MODES:
            raise ValueError(f"nrtl_alpha_mode must be one of {sorted(VALID_NRTL_ALPHA_MODES)}")
        self.tau_limit = float(tau_limit)
        self.nrtl_head_type = normalized_head_type
        self.bounded_transform = str(bounded_transform).strip().lower()
        if self.bounded_transform not in VALID_BOUNDED_TRANSFORMS:
            raise ValueError(
                f"bounded_transform must be one of {sorted(VALID_BOUNDED_TRANSFORMS)}"
            )
        self.bounded_transform_temperature = float(bounded_transform_temperature)
        if (
            not math.isfinite(self.bounded_transform_temperature)
            or self.bounded_transform_temperature <= 0.0
        ):
            raise ValueError("bounded_transform_temperature must be finite and positive")
        if not isinstance(stable_parameter_head_init, bool):
            raise TypeError("stable_parameter_head_init must be a boolean")
        self.stable_parameter_head_init = stable_parameter_head_init
        self.tau_center_initial = float(tau_center_initial)
        self.tau_slope_scaled_initial = float(tau_slope_scaled_initial)
        self.alpha_initial = float(alpha_initial)
        if normalized_alpha_mode == "auto":
            if normalized_head_type == "aspen_nrtl":
                normalized_alpha_mode = "temperature"
            elif normalized_head_type in {"aspen5_centered", "aspen5_pair_v3"}:
                normalized_alpha_mode = "constant"
            else:
                normalized_alpha_mode = "fixed"
        fixed_modes = {"fixed", *FIXED_ALPHA_MODE_VALUES}
        if normalized_head_type == "direct_tau" and normalized_alpha_mode not in fixed_modes:
            raise ValueError("direct_tau requires fixed alpha; aspen_nrtl supports learned alpha parameters")
        aspen5_modes = {
            *FIXED_ALPHA_MODE_VALUES,
            *BOUNDED_LEARNED_ALPHA_MODES,
        }
        if normalized_head_type in {"aspen5_centered", "aspen5_pair_v3"} and normalized_alpha_mode not in aspen5_modes:
            raise ValueError(
                "Aspen5 alpha mode must be fixed, globally learned or bounded per pair"
            )
        self.nrtl_alpha_mode = normalized_alpha_mode
        self.is_aspen5_head = normalized_head_type in {
            "aspen5_centered",
            "aspen5_pair_v3",
        }
        self.fixed_alpha = float(
            FIXED_ALPHA_MODE_VALUES.get(normalized_alpha_mode, fixed_alpha)
        )
        self.tau_bounds = {
            "t0": (float(tau_t0_min), float(tau_t0_max)),
            "t1": (float(tau_t1_min), float(tau_t1_max)),
            "t2": (float(tau_t2_min), float(tau_t2_max)),
            "t3": (float(tau_t3_min), float(tau_t3_max)),
        }
        pair_mode_bounds = {
            "pair_bounded_0.1_0.5": (0.1, 0.5),
            "pair_bounded_0.05_0.6": (0.05, 0.6),
        }
        resolved_alpha_bounds = pair_mode_bounds.get(
            normalized_alpha_mode,
            (float(alpha_min), float(alpha_max)),
        )
        self.alpha_min, self.alpha_max = resolved_alpha_bounds
        self.alpha_a0_bounds = (float(alpha_a0_min), float(alpha_a0_max))
        self.alpha_a1_bounds = (float(alpha_a1_min), float(alpha_a1_max))
        self.tau_center_bounds = (float(tau_center_min), float(tau_center_max))
        self.tau_slope_scaled_bounds = (
            float(tau_slope_scaled_min),
            float(tau_slope_scaled_max),
        )
        temperature_min = float(nrtl_temperature_min_K)
        temperature_max = float(nrtl_temperature_max_K)
        if temperature_min <= 0.0 or temperature_max <= temperature_min:
            raise ValueError("NRTL design temperatures must satisfy 0 < min_K < max_K")
        inverse_min_temperature = 1.0 / temperature_min
        inverse_max_temperature = 1.0 / temperature_max
        inverse_center = 0.5 * (inverse_min_temperature + inverse_max_temperature)
        inverse_scale = 0.5 * (inverse_min_temperature - inverse_max_temperature)
        self.register_buffer("inverse_temperature_center", torch.tensor(inverse_center, dtype=torch.float64))
        self.register_buffer("inverse_temperature_scale", torch.tensor(inverse_scale, dtype=torch.float64))
        self.nrtl_temperature_min_K = temperature_min
        self.nrtl_temperature_max_K = temperature_max
        for lower, upper in [
            *self.tau_bounds.values(),
            (self.alpha_min, self.alpha_max),
            self.alpha_a0_bounds,
            self.alpha_a1_bounds,
            self.tau_center_bounds,
            self.tau_slope_scaled_bounds,
        ]:
            if not lower < upper:
                raise ValueError("NRTL parameter bounds must satisfy min < max")

        direct_input_dim = embedding_dim * 4 + 1
        if normalized_head_type == "direct_tau":
            layers: list[nn.Module] = []
            if pair_head_layers == 0:
                layers.append(nn.Linear(direct_input_dim, 1))
            else:
                in_dim = direct_input_dim
                for layer_index in range(pair_head_layers):
                    layers.append(nn.Linear(in_dim, hidden_dim))
                    if layer_index == 0:
                        layers.append(nn.LayerNorm(hidden_dim))
                    layers.append(make_activation(activation))
                    in_dim = hidden_dim
                layers.append(nn.Linear(hidden_dim, 1))
            self.net = nn.Sequential(*layers)
        else:
            pair_input_dim = embedding_dim * 4
            if pair_trunk_layers is None:
                pair_trunk_layers = pair_head_layers
            self.pair_trunk, trunk_dim = build_hidden_mlp(
                pair_input_dim,
                hidden_dim,
                int(pair_trunk_layers),
                activation,
            )
            tau_parameter_names = (
                ("center", "slope_scaled")
                if self.is_aspen5_head
                else ("t0", "t1", "t2", "t3")
            )
            self.tau_parameter_heads = nn.ModuleDict(
                {
                    name: build_scalar_head(
                        trunk_dim,
                        hidden_dim,
                        parameter_head_layers,
                        activation,
                    )
                    for name in tau_parameter_names
                }
            )
            self.alpha_heads = nn.ModuleDict()
            v3_pair_alpha = (
                normalized_head_type == "aspen5_pair_v3"
                and self.nrtl_alpha_mode in PAIR_LEARNED_ALPHA_MODES
            )
            if (
                self.nrtl_alpha_mode in PAIR_LEARNED_ALPHA_MODES | {"temperature"}
                and not v3_pair_alpha
            ):
                self.alpha_heads["a0"] = build_scalar_head(
                    trunk_dim,
                    hidden_dim,
                    parameter_head_layers,
                    activation,
                )
            if self.nrtl_alpha_mode == "temperature":
                self.alpha_heads["a1"] = build_scalar_head(
                    trunk_dim,
                    hidden_dim,
                    parameter_head_layers,
                    activation,
                )
            if self.nrtl_alpha_mode == "global_learned":
                self.global_alpha_raw = nn.Parameter(torch.zeros(()))
            if normalized_head_type == "aspen5_pair_v3":
                if symmetric_pair_trunk_layers is None:
                    symmetric_pair_trunk_layers = int(pair_trunk_layers)
                self.symmetric_pair_trunk, symmetric_trunk_dim = build_hidden_mlp(
                    embedding_dim * 3,
                    hidden_dim,
                    int(symmetric_pair_trunk_layers),
                    activation,
                )
                if self.nrtl_alpha_mode in PAIR_LEARNED_ALPHA_MODES:
                    self.alpha_heads["a0"] = build_scalar_head(
                        symmetric_trunk_dim,
                        hidden_dim,
                        parameter_head_layers,
                        activation,
                    )
        if self.stable_parameter_head_init:
            self.initialize_parameter_heads()

    @staticmethod
    def _final_linear(module: nn.Module) -> nn.Linear:
        linears = [child for child in module.modules() if isinstance(child, nn.Linear)]
        if not linears:
            raise ValueError("Missing the final linear layer in the NRTL parameter head")
        return linears[-1]

    def _initialize_scalar_head(
        self,
        head: nn.Module,
        target: float,
        bounds: tuple[float, float],
    ) -> None:
        final = self._final_linear(head)
        raw_bias = inverse_bounded_transform(
            float(target),
            *bounds,
            transform=self.bounded_transform,
            temperature=self.bounded_transform_temperature,
        )
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, raw_bias)

    def initialize_parameter_heads(self) -> None:
        if self.nrtl_head_type == "direct_tau":
            self._initialize_scalar_head(
                self.net, 0.0, (-self.tau_limit, self.tau_limit)
            )
            return
        for name, head in self.tau_parameter_heads.items():
            if name == "center":
                target = self.tau_center_initial
                bounds = self.tau_center_bounds
            elif name == "slope_scaled":
                target = self.tau_slope_scaled_initial
                bounds = self.tau_slope_scaled_bounds
            else:
                target = 0.0
                bounds = self.tau_bounds[name]
            self._initialize_scalar_head(head, target, bounds)
        for name, head in self.alpha_heads.items():
            if name == "a0":
                bounds = (
                    self.alpha_a0_bounds
                    if self.nrtl_alpha_mode == "temperature"
                    else (self.alpha_min, self.alpha_max)
                )
                target = self.alpha_initial
            else:
                bounds = self.alpha_a1_bounds
                target = 0.0
            self._initialize_scalar_head(head, target, bounds)
        if hasattr(self, "global_alpha_raw"):
            raw = inverse_bounded_transform(
                self.alpha_initial,
                self.alpha_min,
                self.alpha_max,
                transform=self.bounded_transform,
                temperature=self.bounded_transform_temperature,
            )
            with torch.no_grad():
                self.global_alpha_raw.fill_(raw)

    def transform_bounded(
        self,
        raw: torch.Tensor,
        lower: float,
        upper: float,
    ) -> torch.Tensor:
        return bounded_parameter_transform(
            raw,
            lower,
            upper,
            transform=self.bounded_transform,
            temperature=self.bounded_transform_temperature,
        )

    def transform_diagnostics(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        return bounded_transform_diagnostics(
            raw,
            transform=self.bounded_transform,
            temperature=self.bounded_transform_temperature,
        )

    def directed_tau(self, emb_i: torch.Tensor, emb_j: torch.Tensor, temperature_K: torch.Tensor) -> torch.Tensor:
        inv_t_scaled = ((1.0 / temperature_K.clamp_min(1.0)) - (1.0 / 343.15)) * 10000.0
        if inv_t_scaled.dim() == 1:
            inv_t_scaled = inv_t_scaled.unsqueeze(-1)
        features = torch.cat(
            [emb_i, emb_j, torch.abs(emb_i - emb_j), emb_i * emb_j, inv_t_scaled],
            dim=-1,
        )
        raw = self.net(features).squeeze(-1)
        return self.transform_bounded(raw, -self.tau_limit, self.tau_limit)

    def directed_pair_hidden(self, emb_i: torch.Tensor, emb_j: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            [emb_i, emb_j, torch.abs(emb_i - emb_j), emb_i * emb_j],
            dim=-1,
        )
        return self.pair_trunk(features)

    def symmetric_pair_hidden(self, emb_i: torch.Tensor, emb_j: torch.Tensor) -> torch.Tensor:
        """Permutation-invariant pair representation for symmetric alpha prediction."""

        features = torch.cat(
            [emb_i + emb_j, torch.abs(emb_i - emb_j), emb_i * emb_j],
            dim=-1,
        )
        return self.symmetric_pair_trunk(features)

    def bounded_tau_coefficients(
        self,
        hidden: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        coefficients: dict[str, torch.Tensor] = {}
        raw_coefficients: dict[str, torch.Tensor] = {}
        for name, head in self.tau_parameter_heads.items():
            if name == "center":
                lower, upper = self.tau_center_bounds
            elif name == "slope_scaled":
                lower, upper = self.tau_slope_scaled_bounds
            else:
                lower, upper = self.tau_bounds[name]
            raw = head(hidden).squeeze(-1)
            raw_coefficients[name] = raw
            coefficients[name] = self.transform_bounded(raw, lower, upper)
        return coefficients, raw_coefficients

    def normalized_inverse_temperature(self, temperature_K: torch.Tensor) -> torch.Tensor:
        temperature = temperature_K.clamp_min(1.0)
        center = self.inverse_temperature_center.to(device=temperature.device, dtype=temperature.dtype)
        scale = self.inverse_temperature_scale.to(device=temperature.device, dtype=temperature.dtype)
        return ((1.0 / temperature) - center) / scale

    def aspen5_tau_from_coefficients(
        self,
        coefficients: dict[str, torch.Tensor],
        temperature_K: torch.Tensor,
    ) -> torch.Tensor:
        normalized_temperature = self.normalized_inverse_temperature(
            temperature_K.to(device=coefficients["center"].device, dtype=coefficients["center"].dtype)
        )
        return coefficients["center"] + coefficients["slope_scaled"] * normalized_temperature

    def aspen5_native_parameters(
        self,
        center: torch.Tensor,
        slope_scaled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inverse_center = self.inverse_temperature_center.to(device=center.device, dtype=center.dtype)
        inverse_scale = self.inverse_temperature_scale.to(device=center.device, dtype=center.dtype)
        aspen_b = slope_scaled / inverse_scale
        aspen_a = center - aspen_b * inverse_center
        return aspen_a, aspen_b

    @staticmethod
    def tau_from_coefficients(coefficients: dict[str, torch.Tensor], temperature_K: torch.Tensor) -> torch.Tensor:
        temperature = temperature_K.to(device=next(iter(coefficients.values())).device).clamp_min(1.0)
        return (
            coefficients["t0"]
            + coefficients["t1"] / temperature
            + coefficients["t2"] * torch.log(temperature)
            + coefficients["t3"] * temperature
        )

    def bounded_alpha_from_raw(
        self,
        raw: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        alpha = self.transform_bounded(raw, self.alpha_min, self.alpha_max)
        transform_diagnostics = self.transform_diagnostics(raw)
        normalized_derivative = transform_diagnostics["normalized_derivative"]
        return alpha, {
            "value": alpha,
            "raw": raw,
            "normalized_derivative": normalized_derivative,
            "normalized_tanh_derivative": normalized_derivative,
            "bounded_output_derivative": (
                0.5 * (self.alpha_max - self.alpha_min) * normalized_derivative
            ),
            "boundary_distance_fraction": transform_diagnostics[
                "boundary_distance_fraction"
            ],
        }

    def alpha_from_hidden(self, hidden: torch.Tensor, temperature_K: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.nrtl_alpha_mode in {"fixed", *FIXED_ALPHA_MODE_VALUES}:
            alpha = torch.full(
                (hidden.shape[0],),
                self.fixed_alpha,
                dtype=hidden.dtype,
                device=hidden.device,
            )
            return alpha, {}
        if self.nrtl_alpha_mode == "global_learned":
            raw = self.global_alpha_raw.to(device=hidden.device, dtype=hidden.dtype).expand(
                hidden.shape[0]
            )
            if self.nrtl_head_type == "aspen_nrtl":
                alpha = self.transform_bounded(raw, self.alpha_min, self.alpha_max)
                return alpha, {"a0": alpha}
            return self.bounded_alpha_from_raw(raw)
        if self.nrtl_alpha_mode in PAIR_LEARNED_ALPHA_MODES:
            raw_a0 = self.alpha_heads["a0"](hidden).squeeze(-1)
            if self.nrtl_head_type == "aspen_nrtl":
                alpha = self.transform_bounded(raw_a0, self.alpha_min, self.alpha_max)
                return alpha, {"a0": alpha}
            return self.bounded_alpha_from_raw(raw_a0)
        raw_a0 = self.alpha_heads["a0"](hidden).squeeze(-1)
        raw_a1 = self.alpha_heads["a1"](hidden).squeeze(-1)
        a0 = self.transform_bounded(raw_a0, *self.alpha_a0_bounds)
        a1 = self.transform_bounded(raw_a1, *self.alpha_a1_bounds)
        alpha_unclamped = a0 + a1 * temperature_K.to(device=hidden.device, dtype=hidden.dtype).clamp_min(1.0)
        alpha = alpha_unclamped.clamp(self.alpha_min, self.alpha_max)
        return alpha, {"a0": a0, "a1": a1, "unclamped": alpha_unclamped}

    @staticmethod
    def matrix_stats(values: torch.Tensor, valid_mask: torch.Tensor, prefix: str) -> dict[str, torch.Tensor]:
        diagnostic_values = values.detach()
        valid = valid_mask.to(device=diagnostic_values.device)
        if not valid.any():
            zero = diagnostic_values.sum() * 0.0
            return {
                f"{prefix}_mean": zero,
                f"{prefix}_std": zero,
                f"{prefix}_min": zero,
                f"{prefix}_max": zero,
                f"{prefix}_abs_mean": zero,
                f"{prefix}_abs_max": zero,
            }
        selected = diagnostic_values[valid]
        return {
            f"{prefix}_mean": selected.mean(),
            f"{prefix}_std": selected.std(unbiased=False),
            f"{prefix}_min": selected.min(),
            f"{prefix}_max": selected.max(),
            f"{prefix}_abs_mean": selected.abs().mean(),
            f"{prefix}_abs_max": selected.abs().max(),
        }

    @staticmethod
    def bounded_parameter_stats(
        values: torch.Tensor,
        raw: torch.Tensor,
        valid_mask: torch.Tensor,
        prefix: str,
        bounds: tuple[float, float],
        derivative: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        valid = valid_mask.to(device=values.device)
        if not bool(valid.any()):
            zero = values.detach().sum() * 0.0
            return {
                f"{prefix}_boundary_5pct_ratio": zero,
                f"{prefix}_boundary_1pct_ratio": zero,
                f"{prefix}_derivative_below_0_1_ratio": zero,
                f"{prefix}_derivative_below_0_01_ratio": zero,
            }
        selected = values.detach()[valid]
        selected_derivative = derivative.detach()[valid]
        lower, upper = bounds
        width = float(upper) - float(lower)
        distance_fraction = torch.minimum(
            selected - float(lower), float(upper) - selected
        ) / width
        return {
            f"{prefix}_boundary_5pct_ratio": (distance_fraction < 0.05).to(values.dtype).mean(),
            f"{prefix}_boundary_1pct_ratio": (distance_fraction < 0.01).to(values.dtype).mean(),
            f"{prefix}_derivative_below_0_1_ratio": (selected_derivative < 0.1).to(values.dtype).mean(),
            f"{prefix}_derivative_below_0_01_ratio": (selected_derivative < 0.01).to(values.dtype).mean(),
        }

    def parameter_payload(
        self,
        tau: torch.Tensor,
        alpha: torch.Tensor,
        pair_mask: torch.Tensor,
        parameters: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        stats: dict[str, torch.Tensor] = {}
        if _COLLECT_DIAGNOSTICS:
            stats.update(self.matrix_stats(tau, pair_mask, "tau"))
            stats.update(self.matrix_stats(alpha, pair_mask, "alpha"))
            for name, value in parameters.items():
                stats.update(self.matrix_stats(value, pair_mask, name))
        bounds: dict[str, tuple[float, float]] = {}
        if "tau_center" in parameters:
            bounds["tau_center"] = self.tau_center_bounds
        if "tau_slope_scaled" in parameters:
            bounds["tau_slope_scaled"] = self.tau_slope_scaled_bounds
        for name, value_bounds in self.tau_bounds.items():
            parameter_name = f"tau_{name}"
            if parameter_name in parameters:
                bounds[parameter_name] = value_bounds
        if "alpha_C" in parameters and "alpha_C_raw" in parameters:
            bounds["alpha_C"] = (self.alpha_min, self.alpha_max)
        for name, value_bounds in bounds.items():
            raw = parameters.get(f"{name}_raw")
            derivative = parameters.get(f"{name}_normalized_derivative")
            if derivative is None:
                derivative = parameters.get(f"{name}_normalized_tanh_derivative")
            if _COLLECT_DIAGNOSTICS and isinstance(raw, torch.Tensor) and isinstance(
                derivative, torch.Tensor
            ):
                stats.update(
                    self.bounded_parameter_stats(
                        parameters[name], raw, pair_mask, name, value_bounds, derivative
                    )
                )
        return {"parameters": parameters, "stats": stats, "bounds": bounds}

    def forward(
        self,
        component_embeddings: torch.Tensor,
        component_mask: torch.Tensor,
        temperature_K: torch.Tensor,
        return_parameters: bool = False,
        pair_component_embeddings: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        batch_size, max_components, _ = component_embeddings.shape
        def pair_embedding(i, j):
            if pair_component_embeddings is None:
                return component_embeddings[:, i, :]
            return pair_component_embeddings[:, i, j, :]
        tau = torch.zeros(
            (batch_size, max_components, max_components),
            dtype=component_embeddings.dtype,
            device=component_embeddings.device,
        )
        alpha = torch.zeros_like(tau)
        pair_mask = component_mask[:, :, None] & component_mask[:, None, :]
        diagonal = torch.eye(max_components, dtype=torch.bool, device=component_embeddings.device).unsqueeze(0)
        pair_mask = pair_mask.to(component_embeddings.device) & ~diagonal
        parameter_matrices: dict[str, torch.Tensor] = {}
        if self.nrtl_head_type == "aspen_nrtl":
            for name in ("tau_t0", "tau_t1", "tau_t2", "tau_t3"):
                parameter_matrices[name] = torch.zeros_like(tau)
                parameter_matrices[f"{name}_raw"] = torch.zeros_like(tau)
                parameter_matrices[f"{name}_normalized_derivative"] = torch.zeros_like(tau)
                parameter_matrices[f"{name}_normalized_tanh_derivative"] = torch.zeros_like(tau)
                parameter_matrices[f"{name}_boundary_distance_fraction"] = torch.zeros_like(tau)
            if self.nrtl_alpha_mode in BOUNDED_LEARNED_ALPHA_MODES | {"temperature"}:
                parameter_matrices["alpha_a0"] = torch.zeros_like(tau)
            if self.nrtl_alpha_mode == "temperature":
                parameter_matrices["alpha_a1"] = torch.zeros_like(tau)
                parameter_matrices["alpha_unclamped"] = torch.zeros_like(tau)
        elif self.is_aspen5_head:
            for name in (
                "tau_center",
                "tau_slope_scaled",
                "tau_center_raw",
                "tau_slope_scaled_raw",
                "tau_center_normalized_derivative",
                "tau_slope_scaled_normalized_derivative",
                "tau_center_normalized_tanh_derivative",
                "tau_slope_scaled_normalized_tanh_derivative",
                "tau_center_boundary_distance_fraction",
                "tau_slope_scaled_boundary_distance_fraction",
                "aspen_A",
                "aspen_B",
                "alpha_C",
            ):
                parameter_matrices[name] = torch.zeros_like(tau)
            if self.nrtl_alpha_mode in BOUNDED_LEARNED_ALPHA_MODES:
                for name in (
                    "alpha_C_raw",
                    "alpha_C_normalized_derivative",
                    "alpha_C_normalized_tanh_derivative",
                    "alpha_C_bounded_output_derivative",
                    "alpha_C_boundary_distance_fraction",
                ):
                    parameter_matrices[name] = torch.zeros_like(tau)

        if self.nrtl_head_type == "direct_tau":
            for i in range(max_components):
                for j in range(max_components):
                    if i == j:
                        continue
                    valid = component_mask[:, i] & component_mask[:, j]
                    if not valid.any():
                        continue
                    tau_ij = self.directed_tau(
                        pair_embedding(i, j),
                        pair_embedding(j, i),
                        temperature_K.to(component_embeddings.device),
                    )
                    tau[:, i, j] = torch.where(valid, tau_ij, tau[:, i, j])
                    alpha[:, i, j] = torch.where(
                        valid,
                        torch.full_like(tau_ij, self.fixed_alpha),
                        alpha[:, i, j],
                    )
            if return_parameters:
                return tau, alpha, self.parameter_payload(tau, alpha, pair_mask, parameter_matrices)
            return tau, alpha

        for i in range(max_components):
            for j in range(max_components):
                if i == j:
                    continue
                valid = component_mask[:, i] & component_mask[:, j]
                if not valid.any():
                    continue
                hidden_ij = self.directed_pair_hidden(
                    pair_embedding(i, j),
                    pair_embedding(j, i),
                )
                coefficients, raw_coefficients = self.bounded_tau_coefficients(hidden_ij)
                if self.is_aspen5_head:
                    tau_ij = self.aspen5_tau_from_coefficients(
                        coefficients,
                        temperature_K.to(component_embeddings.device, dtype=component_embeddings.dtype),
                    )
                else:
                    tau_ij = self.tau_from_coefficients(
                        coefficients,
                        temperature_K.to(component_embeddings.device, dtype=component_embeddings.dtype),
                    )
                tau[:, i, j] = torch.where(valid, tau_ij, tau[:, i, j])
                for key, value in coefficients.items():
                    parameter_name = f"tau_{key}"
                    parameter_matrices[parameter_name][:, i, j] = torch.where(
                        valid,
                        value,
                        parameter_matrices[parameter_name][:, i, j],
                    )
                for key, value in raw_coefficients.items():
                    raw_name = f"tau_{key}_raw"
                    if raw_name in parameter_matrices:
                        parameter_matrices[raw_name][:, i, j] = torch.where(
                            valid,
                            value,
                            parameter_matrices[raw_name][:, i, j],
                        )
                    transform_diagnostics = self.transform_diagnostics(value)
                    for suffix, diagnostic_value in (
                        (
                            "normalized_derivative",
                            transform_diagnostics["normalized_derivative"],
                        ),
                        (
                            "normalized_tanh_derivative",
                            transform_diagnostics["normalized_derivative"],
                        ),
                        (
                            "boundary_distance_fraction",
                            transform_diagnostics["boundary_distance_fraction"],
                        ),
                    ):
                        diagnostic_name = f"tau_{key}_{suffix}"
                        if diagnostic_name in parameter_matrices:
                            parameter_matrices[diagnostic_name][:, i, j] = torch.where(
                                valid,
                                diagnostic_value,
                                parameter_matrices[diagnostic_name][:, i, j],
                            )
                if self.is_aspen5_head:
                    aspen_a, aspen_b = self.aspen5_native_parameters(
                        coefficients["center"],
                        coefficients["slope_scaled"],
                    )
                    parameter_matrices["aspen_A"][:, i, j] = torch.where(
                        valid, aspen_a, parameter_matrices["aspen_A"][:, i, j]
                    )
                    parameter_matrices["aspen_B"][:, i, j] = torch.where(
                        valid, aspen_b, parameter_matrices["aspen_B"][:, i, j]
                    )

        for i in range(max_components):
            for j in range(i + 1, max_components):
                valid = component_mask[:, i] & component_mask[:, j]
                if not valid.any():
                    continue
                if self.nrtl_head_type == "aspen5_pair_v3":
                    symmetric_hidden = self.symmetric_pair_hidden(
                        pair_embedding(i, j),
                        pair_embedding(j, i),
                    )
                else:
                    hidden_ij = self.directed_pair_hidden(
                        pair_embedding(i, j),
                        pair_embedding(j, i),
                    )
                    hidden_ji = self.directed_pair_hidden(
                        pair_embedding(j, i),
                        pair_embedding(i, j),
                    )
                    symmetric_hidden = 0.5 * (hidden_ij + hidden_ji)
                alpha_pair, alpha_parameters = self.alpha_from_hidden(
                    symmetric_hidden,
                    temperature_K.to(component_embeddings.device, dtype=component_embeddings.dtype),
                )
                alpha[:, i, j] = torch.where(valid, alpha_pair, alpha[:, i, j])
                alpha[:, j, i] = torch.where(valid, alpha_pair, alpha[:, j, i])
                for name, value in alpha_parameters.items():
                    if self.is_aspen5_head:
                        matrix_name = {
                            "value": "alpha_C",
                            "raw": "alpha_C_raw",
                            "normalized_derivative": "alpha_C_normalized_derivative",
                            "normalized_tanh_derivative": "alpha_C_normalized_tanh_derivative",
                            "bounded_output_derivative": "alpha_C_bounded_output_derivative",
                            "boundary_distance_fraction": "alpha_C_boundary_distance_fraction",
                        }[name]
                    else:
                        matrix_name = f"alpha_{name}"
                    parameter_matrices[matrix_name][:, i, j] = torch.where(
                        valid,
                        value,
                        parameter_matrices[matrix_name][:, i, j],
                    )
                    parameter_matrices[matrix_name][:, j, i] = torch.where(
                        valid,
                        value,
                        parameter_matrices[matrix_name][:, j, i],
                    )

        if self.is_aspen5_head:
            parameter_matrices["alpha_C"] = alpha.clone()

        if return_parameters:
            return tau, alpha, self.parameter_payload(tau, alpha, pair_mask, parameter_matrices)
        return tau, alpha


def clean_composition(x: torch.Tensor, component_mask: torch.Tensor | None = None) -> torch.Tensor:
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if component_mask is not None:
        x_clean = x_clean * component_mask.to(dtype=x_clean.dtype, device=x_clean.device)
    sums = x_clean.sum(dim=-1, keepdim=True)
    return torch.where(sums > 0, x_clean / sums.clamp_min(1e-12), x_clean)


def compute_nrtl_ln_gamma(
    x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    x_clean = clean_composition(x, component_mask)
    g = torch.exp((-alpha * tau).clamp(min=-50.0, max=50.0))
    if component_mask is not None:
        mask = component_mask.to(dtype=x.dtype, device=x.device)
        pair_mask = mask[:, :, None] * mask[:, None, :]
        g = torch.where(pair_mask > 0, g, torch.zeros_like(g))
        diagonal = torch.eye(g.size(1), dtype=g.dtype, device=g.device).unsqueeze(0)
        g = torch.where(diagonal > 0, torch.ones_like(g), g)

    denom = torch.einsum("bk,bki->bi", x_clean, g).clamp_min(1e-12)
    term1 = torch.einsum("bj,bji,bji->bi", x_clean, tau, g) / denom
    x_j = x_clean.unsqueeze(1)
    denom_j = denom.unsqueeze(1)
    term1_j = term1.unsqueeze(1)
    term2 = torch.sum(x_j * g / denom_j * (tau - term1_j), dim=2)
    ln_gamma = term1 + term2
    if component_mask is not None:
        ln_gamma = ln_gamma * component_mask.to(dtype=ln_gamma.dtype, device=ln_gamma.device)
    return torch.nan_to_num(ln_gamma, nan=0.0, posinf=50.0, neginf=-50.0)


def log_activity_from_ln_gamma(
    x: torch.Tensor,
    ln_gamma: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    x_clean = clean_composition(x, component_mask)
    log_activity = torch.log(x_clean.clamp_min(eps)) + ln_gamma
    if component_mask is not None:
        log_activity = log_activity * component_mask.to(dtype=log_activity.dtype, device=log_activity.device)
    return torch.nan_to_num(log_activity, nan=0.0, posinf=50.0, neginf=-50.0)


class NRTLActivityModel(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        gine_layers: int = 2,
        gat_layers: int = 0,
        gat_heads: int = 4,
        graph_pooling: str = "mean",
        share_graph_encoder: bool = False,
        graph_encoder_sharing_mode: str | None = None,
        role_adapter_layers: int = 1,
        tau_limit: float = 8.0,
        fixed_alpha: float = 0.3,
        activation: str = "silu",
        gine_mlp_layers: int = 2,
        graph_output_layers: int = 1,
        use_structural_position_encoding: bool = True,
        position_encoding_mode: str | None = None,
        layer_fusion_mode: str = "last",
        layer_fusion_dropout: float = 0.0,
        layer_fusion_scale: float = 0.1,
        readout_fusion_dropout: float = 0.0,
        il_fusion_layers: int = 2,
        des_role_adapter_layers: int | None = None,
        des_ratio_hidden_dim: int | None = None,
        des_ratio_encoder_layers: int = 2,
        des_interaction_layers: int = 2,
        des_ratio_gate_layers: int = 1,
        des_fusion_layers: int = 2,
        des_member_pooling: str = "pool_then_interaction",
        des_pair_context: bool = False,
        des_pair_context_mode: str = "mlp",
        pair_head_layers: int = 2,
        nrtl_head_type: str = "direct_tau",
        nrtl_alpha_mode: str = "auto",
        pair_trunk_layers: int | None = None,
        symmetric_pair_trunk_layers: int | None = None,
        parameter_head_layers: int = 1,
        tau_t0_min: float = -8.0,
        tau_t0_max: float = 8.0,
        tau_t1_min: float = -2000.0,
        tau_t1_max: float = 2000.0,
        tau_t2_min: float = -2.0,
        tau_t2_max: float = 2.0,
        tau_t3_min: float = -0.02,
        tau_t3_max: float = 0.02,
        alpha_min: float = 0.05,
        alpha_max: float = 0.8,
        alpha_a0_min: float = 0.2,
        alpha_a0_max: float = 0.5,
        alpha_a1_min: float = -2e-4,
        alpha_a1_max: float = 2e-4,
        nrtl_temperature_min_K: float = 250.0,
        nrtl_temperature_max_K: float = 500.0,
        tau_center_min: float = -12.0,
        tau_center_max: float = 12.0,
        tau_slope_scaled_min: float = -8.0,
        tau_slope_scaled_max: float = 8.0,
        bounded_transform: str = "tanh",
        bounded_transform_temperature: float = 2.0,
        stable_parameter_head_init: bool = False,
        tau_center_initial: float = 0.0,
        tau_slope_scaled_initial: float = 0.0,
        alpha_initial: float = 0.3,
        atom_encoder_layers: int = 1,
        bond_encoder_layers: int = 1,
        atom_categorical_vocab_sizes: tuple[int, ...] = DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES,
        bond_categorical_vocab_sizes: tuple[int, ...] = DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES,
        use_xtb_features: bool = True,
        use_gasteiger_features: bool = False,
        xtb_feature_hidden_dim: int | None = None,
        xtb_node_group_layers: int = 1,
        xtb_node_fusion_layers: int = 1,
        xtb_aux_layers: int = 1,
        xtb_feature_dropout: float = 0.15,
        xtb_fusion_mode: str = "direct_residual",
        xtb_fusion_layers: int = 1,
        xtb_fusion_dropout: float = 0.0,
        adapt_mode: str = "full",
        des_adapt_mode: str = "full",
    ) -> None:
        super().__init__()
        resolved_graph_encoder_sharing_mode = (
            "all_shared" if bool(share_graph_encoder) else "family_shared"
        )
        if graph_encoder_sharing_mode is not None:
            resolved_graph_encoder_sharing_mode = str(
                graph_encoder_sharing_mode
            ).strip().lower()
            if (
                resolved_graph_encoder_sharing_mode
                not in VALID_GRAPH_ENCODER_SHARING_MODES
            ):
                raise ValueError(
                    "graph_encoder_sharing_mode must be one of "
                    f"{sorted(VALID_GRAPH_ENCODER_SHARING_MODES)}"
                )
            if (
                bool(share_graph_encoder)
                and resolved_graph_encoder_sharing_mode != "all_shared"
            ):
                raise ValueError(
                    "share_graph_encoder=True requires "
                    "graph_encoder_sharing_mode=all_shared"
                )
        self.model_config = {
            "adapt_mode": adapt_mode,
            "hidden_dim": hidden_dim,
            "embedding_dim": embedding_dim,
            "dropout": dropout,
            "gine_layers": gine_layers,
            "gat_layers": gat_layers,
            "gat_heads": gat_heads,
            "graph_pooling": graph_pooling,
            "share_graph_encoder": resolved_graph_encoder_sharing_mode == "all_shared",
            "graph_encoder_sharing_mode": resolved_graph_encoder_sharing_mode,
            "role_adapter_layers": role_adapter_layers,
            "tau_limit": tau_limit,
            "fixed_alpha": fixed_alpha,
            "activation": activation,
            "gine_mlp_layers": gine_mlp_layers,
            "graph_output_layers": graph_output_layers,
            "use_structural_position_encoding": use_structural_position_encoding,
            "position_encoding_mode": position_encoding_mode,
            "layer_fusion_mode": layer_fusion_mode,
            "layer_fusion_dropout": layer_fusion_dropout,
            "layer_fusion_scale": layer_fusion_scale,
            "readout_fusion_dropout": readout_fusion_dropout,
            "il_fusion_layers": il_fusion_layers,
            "des_role_adapter_layers": (
                role_adapter_layers
                if des_role_adapter_layers is None
                else des_role_adapter_layers
            ),
            "des_ratio_hidden_dim": des_ratio_hidden_dim,
            "des_ratio_encoder_layers": des_ratio_encoder_layers,
            "des_interaction_layers": des_interaction_layers,
            "des_ratio_gate_layers": des_ratio_gate_layers,
            "des_fusion_layers": des_fusion_layers,
            "des_member_pooling": des_member_pooling,
            "des_pair_context": des_pair_context,
            "des_pair_context_mode": des_pair_context_mode,
            "pair_head_layers": pair_head_layers,
            "nrtl_head_type": nrtl_head_type,
            "nrtl_alpha_mode": nrtl_alpha_mode,
            "pair_trunk_layers": pair_trunk_layers,
            "symmetric_pair_trunk_layers": symmetric_pair_trunk_layers,
            "parameter_head_layers": parameter_head_layers,
            "tau_t0_min": tau_t0_min,
            "tau_t0_max": tau_t0_max,
            "tau_t1_min": tau_t1_min,
            "tau_t1_max": tau_t1_max,
            "tau_t2_min": tau_t2_min,
            "tau_t2_max": tau_t2_max,
            "tau_t3_min": tau_t3_min,
            "tau_t3_max": tau_t3_max,
            "alpha_min": alpha_min,
            "alpha_max": alpha_max,
            "alpha_a0_min": alpha_a0_min,
            "alpha_a0_max": alpha_a0_max,
            "alpha_a1_min": alpha_a1_min,
            "alpha_a1_max": alpha_a1_max,
            "nrtl_temperature_min_K": nrtl_temperature_min_K,
            "nrtl_temperature_max_K": nrtl_temperature_max_K,
            "tau_center_min": tau_center_min,
            "tau_center_max": tau_center_max,
            "tau_slope_scaled_min": tau_slope_scaled_min,
            "tau_slope_scaled_max": tau_slope_scaled_max,
            "bounded_transform": bounded_transform,
            "bounded_transform_temperature": bounded_transform_temperature,
            "stable_parameter_head_init": stable_parameter_head_init,
            "tau_center_initial": tau_center_initial,
            "tau_slope_scaled_initial": tau_slope_scaled_initial,
            "alpha_initial": alpha_initial,
            "atom_encoder_layers": atom_encoder_layers,
            "bond_encoder_layers": bond_encoder_layers,
            "atom_categorical_vocab_sizes": list(atom_categorical_vocab_sizes),
            "bond_categorical_vocab_sizes": list(bond_categorical_vocab_sizes),
            "use_xtb_features": use_xtb_features,
            "use_gasteiger_features": use_gasteiger_features,
            "xtb_feature_hidden_dim": xtb_feature_hidden_dim,
            "xtb_node_group_layers": xtb_node_group_layers,
            "xtb_node_fusion_layers": xtb_node_fusion_layers,
            "xtb_aux_layers": xtb_aux_layers,
            "xtb_feature_dropout": xtb_feature_dropout,
            "xtb_fusion_mode": xtb_fusion_mode,
            "xtb_fusion_layers": xtb_fusion_layers,
            "xtb_fusion_dropout": xtb_fusion_dropout,
        }

        if des_adapt_mode != "full":
            self.model_config["des_adapt_mode"] = des_adapt_mode
        self.component_embedding = ComponentEmbeddingLayer(
            adapt_mode=adapt_mode,
            des_adapt_mode=des_adapt_mode,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
            gine_layers=gine_layers,
            gat_layers=gat_layers,
            gat_heads=gat_heads,
            graph_pooling=graph_pooling,
            share_graph_encoder=resolved_graph_encoder_sharing_mode == "all_shared",
            graph_encoder_sharing_mode=resolved_graph_encoder_sharing_mode,
            role_adapter_layers=role_adapter_layers,
            activation=activation,
            gine_mlp_layers=gine_mlp_layers,
            graph_output_layers=graph_output_layers,
            use_structural_position_encoding=use_structural_position_encoding,
            position_encoding_mode=position_encoding_mode,
            layer_fusion_mode=layer_fusion_mode,
            layer_fusion_dropout=layer_fusion_dropout,
            layer_fusion_scale=layer_fusion_scale,
            readout_fusion_dropout=readout_fusion_dropout,
            il_fusion_layers=il_fusion_layers,
            des_role_adapter_layers=des_role_adapter_layers,
            des_ratio_hidden_dim=des_ratio_hidden_dim,
            des_ratio_encoder_layers=des_ratio_encoder_layers,
            des_interaction_layers=des_interaction_layers,
            des_ratio_gate_layers=des_ratio_gate_layers,
            des_fusion_layers=des_fusion_layers,
            des_member_pooling=des_member_pooling,
            des_pair_context=des_pair_context,
            des_pair_context_mode=des_pair_context_mode,
            atom_encoder_layers=atom_encoder_layers,
            bond_encoder_layers=bond_encoder_layers,
            atom_categorical_vocab_sizes=atom_categorical_vocab_sizes,
            bond_categorical_vocab_sizes=bond_categorical_vocab_sizes,
            use_xtb_features=use_xtb_features,
            use_gasteiger_features=use_gasteiger_features,
            xtb_feature_hidden_dim=xtb_feature_hidden_dim,
            xtb_node_group_layers=xtb_node_group_layers,
            xtb_node_fusion_layers=xtb_node_fusion_layers,
            xtb_aux_layers=xtb_aux_layers,
            xtb_feature_dropout=xtb_feature_dropout,
            xtb_fusion_mode=xtb_fusion_mode,
            xtb_fusion_layers=xtb_fusion_layers,
            xtb_fusion_dropout=xtb_fusion_dropout,
        )
        self.pair_head = PairNRTLHead(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            tau_limit=tau_limit,
            fixed_alpha=fixed_alpha,
            activation=activation,
            pair_head_layers=pair_head_layers,
            nrtl_head_type=nrtl_head_type,
            nrtl_alpha_mode=nrtl_alpha_mode,
            pair_trunk_layers=pair_trunk_layers,
            symmetric_pair_trunk_layers=symmetric_pair_trunk_layers,
            parameter_head_layers=parameter_head_layers,
            tau_t0_min=tau_t0_min,
            tau_t0_max=tau_t0_max,
            tau_t1_min=tau_t1_min,
            tau_t1_max=tau_t1_max,
            tau_t2_min=tau_t2_min,
            tau_t2_max=tau_t2_max,
            tau_t3_min=tau_t3_min,
            tau_t3_max=tau_t3_max,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            alpha_a0_min=alpha_a0_min,
            alpha_a0_max=alpha_a0_max,
            alpha_a1_min=alpha_a1_min,
            alpha_a1_max=alpha_a1_max,
            nrtl_temperature_min_K=nrtl_temperature_min_K,
            nrtl_temperature_max_K=nrtl_temperature_max_K,
            tau_center_min=tau_center_min,
            tau_center_max=tau_center_max,
            tau_slope_scaled_min=tau_slope_scaled_min,
            tau_slope_scaled_max=tau_slope_scaled_max,
            bounded_transform=bounded_transform,
            bounded_transform_temperature=bounded_transform_temperature,
            stable_parameter_head_init=stable_parameter_head_init,
            tau_center_initial=tau_center_initial,
            tau_slope_scaled_initial=tau_slope_scaled_initial,
            alpha_initial=alpha_initial,
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        pair_embeddings = None
        if (self.component_embedding.des_pair_fusion is not None
                or hasattr(self.component_embedding.des_fusion, "pair_context")):
            component_embeddings, pair_embeddings = self.component_embedding(batch, return_pair_context=True)
        else:
            component_embeddings = self.component_embedding(batch)
        component_mask = batch["component_mask"].to(component_embeddings.device)
        temperature_K = batch["temperature_K"].to(
            device=component_embeddings.device,
            dtype=component_embeddings.dtype,
        )
        tau, alpha, parameter_payload = self.pair_head(
            component_embeddings,
            component_mask,
            temperature_K,
            return_parameters=True,
            pair_component_embeddings=pair_embeddings,
        )
        output = {
            "component_embeddings": component_embeddings,
            "tau": tau,
            "alpha": alpha,
            "nrtl_parameters": parameter_payload["parameters"],
            "nrtl_parameter_stats": parameter_payload["stats"],
            "nrtl_parameter_bounds": parameter_payload["bounds"],
            "gnn_representation_stats": self.component_embedding.last_graph_diagnostics,
        }
        if "composition_x" in batch:
            composition_x = batch["composition_x"].to(
                device=component_embeddings.device,
                dtype=component_embeddings.dtype,
            )
            ln_gamma_all = compute_nrtl_ln_gamma(composition_x, tau, alpha, component_mask)
            target_index = batch["target_component_index"].to(component_embeddings.device)
            sample_index = torch.arange(target_index.numel(), device=component_embeddings.device)
            ln_gamma_pred = ln_gamma_all[sample_index, target_index]
            output.update(
                {
                    "ln_gamma_pred": ln_gamma_pred,
                    "ln_gamma_all": ln_gamma_all,
                }
            )
        if "phase1_x" in batch and "phase2_x" in batch:
            phase1_x = batch["phase1_x"].to(
                device=component_embeddings.device,
                dtype=component_embeddings.dtype,
            )
            phase2_x = batch["phase2_x"].to(
                device=component_embeddings.device,
                dtype=component_embeddings.dtype,
            )
            phase1_ln_gamma = compute_nrtl_ln_gamma(phase1_x, tau, alpha, component_mask)
            phase2_ln_gamma = compute_nrtl_ln_gamma(phase2_x, tau, alpha, component_mask)
            phase1_log_activity = log_activity_from_ln_gamma(phase1_x, phase1_ln_gamma, component_mask)
            phase2_log_activity = log_activity_from_ln_gamma(phase2_x, phase2_ln_gamma, component_mask)
            output.update(
                {
                    "phase1_ln_gamma_all": phase1_ln_gamma,
                    "phase2_ln_gamma_all": phase2_ln_gamma,
                    "phase1_log_activity": phase1_log_activity,
                    "phase2_log_activity": phase2_log_activity,
                    "tieline_log_activity_residual": phase1_log_activity - phase2_log_activity,
                }
            )
        return output


def activity_mse_loss(output: dict[str, torch.Tensor], batch: dict[str, Any]) -> torch.Tensor:
    target = batch["target_ln_gamma"].to(output["ln_gamma_pred"].device)
    mask = torch.isfinite(target)
    if not mask.any():
        return output["ln_gamma_pred"].sum() * 0.0
    return torch.mean((output["ln_gamma_pred"][mask] - target[mask]) ** 2)


def tieline_activity_mse_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, Any],
    min_mole_fraction: float = 1e-8,
) -> torch.Tensor:

    _ = min_mole_fraction
    phase1_x = clean_composition(
        batch["phase1_x"].to(output["phase1_ln_gamma_all"].device),
        batch["component_mask"].to(output["phase1_ln_gamma_all"].device),
    )
    phase2_x = clean_composition(
        batch["phase2_x"].to(output["phase2_ln_gamma_all"].device),
        batch["component_mask"].to(output["phase2_ln_gamma_all"].device),
    )
    if "tieline_log_activity_residual" in output:
        residual = output["tieline_log_activity_residual"]
    else:
        phase1_log_activity = log_activity_from_ln_gamma(
            phase1_x,
            output["phase1_ln_gamma_all"],
            batch["component_mask"].to(output["phase1_ln_gamma_all"].device),
        )
        phase2_log_activity = log_activity_from_ln_gamma(
            phase2_x,
            output["phase2_ln_gamma_all"],
            batch["component_mask"].to(output["phase2_ln_gamma_all"].device),
        )
        residual = phase1_log_activity - phase2_log_activity
    component_mask = batch["component_mask"].to(device=residual.device)
    valid = (
        component_mask
        & torch.isfinite(phase1_x)
        & torch.isfinite(phase2_x)
        & torch.isfinite(residual)
    )
    if not valid.any():
        return residual.sum() * 0.0
    return torch.mean(residual[valid] ** 2)


def nrtl_task_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, Any],
    activity_weight: float = 1.0,
    tieline_weight: float = 1.0,
) -> torch.Tensor:
    task_type = batch.get("task_type")
    if task_type == "activity_coefficient":
        return float(activity_weight) * activity_mse_loss(output, batch)
    if task_type == "tieline_equilibrium":
        return float(tieline_weight) * tieline_activity_mse_loss(output, batch)
    raise ValueError(f"Unknown task type for the NRTL loss: {task_type}")
