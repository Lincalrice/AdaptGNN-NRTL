"""Structured atom and bond encoders."""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import torch
from torch import nn


DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES = (120, 8, 10, 10, 11, 9, 5, 6)
DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES = (7, 8)
ATOM_CONTINUOUS_DIM = 4
ATOM_FLAG_DIM = 2
BOND_FLAG_DIM = 2


def _activation(name: str) -> nn.Module:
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
    raise ValueError(f"Unknown activation: {name}")


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (excluding bool)")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _positive_integer(name: str, value: int) -> int:
    resolved = _nonnegative_integer(name, value)
    if resolved == 0:
        raise ValueError(f"{name} must be a positive integer")
    return resolved


def build_feature_projection(
    input_dim: int,
    output_dim: int,
    num_layers: int,
    activation: str,
) -> nn.Sequential:
    resolved_layers = _nonnegative_integer("num_layers", num_layers)
    if resolved_layers == 0:
        return nn.Sequential(nn.Linear(input_dim, output_dim))
    layers: list[nn.Module] = []
    in_dim = input_dim
    for _ in range(resolved_layers):
        layers.extend(
            [
                nn.Linear(in_dim, output_dim),
                nn.LayerNorm(output_dim),
                _activation(activation),
            ]
        )
        in_dim = output_dim
    return nn.Sequential(*layers)


def _validate_vocab_sizes(name: str, values: Sequence[int], expected_columns: int) -> tuple[int, ...]:
    if len(values) != expected_columns:
        raise ValueError(f"{name} must contain {expected_columns} vocabulary sizes")
    return tuple(_positive_integer(f"{name}[{index}]", value) for index, value in enumerate(values))


def _validate_categorical(
    name: str,
    values: torch.Tensor,
    vocab_sizes: tuple[int, ...],
) -> None:
    if values.dtype != torch.long:
        raise TypeError(f"{name} must have dtype torch.long")
    if values.ndim != 2 or values.shape[1] != len(vocab_sizes):
        raise ValueError(f"Expected {name} with shape [N, {len(vocab_sizes)}]")
    for column, vocab_size in enumerate(vocab_sizes):
        if values.shape[0] and ((values[:, column] < 0).any() or (values[:, column] >= vocab_size).any()):
            raise ValueError(f"{name} contains out-of-vocabulary IDs in column {column}")


def _validate_floating(name: str, values: torch.Tensor, columns: int) -> None:
    if not values.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if values.ndim != 2 or values.shape[1] != columns:
        raise ValueError(f"Expected {name} with shape [N, {columns}]")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")


class StructuredAtomEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 1,
        activation: str = "silu",
        categorical_vocab_sizes: Sequence[int] = DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES,
        categorical_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden_dim = _positive_integer("hidden_dim", hidden_dim)
        self.num_layers = _nonnegative_integer("atom_encoder_layers", num_layers)
        self.categorical_vocab_sizes = _validate_vocab_sizes(
            "atom_categorical_vocab_sizes", categorical_vocab_sizes, 8
        )
        if categorical_embedding_dim is None:
            categorical_embedding_dim = max(4, hidden_dim // 8)
        categorical_embedding_dim = _positive_integer(
            "atom_categorical_embedding_dim", categorical_embedding_dim
        )
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(vocab_size, categorical_embedding_dim)
            for vocab_size in self.categorical_vocab_sizes
        )
        self.continuous_encoder = build_feature_projection(
            ATOM_CONTINUOUS_DIM, hidden_dim, self.num_layers, activation
        )
        self.flags_projection = nn.Linear(ATOM_FLAG_DIM, hidden_dim)
        fusion_dim = len(self.categorical_vocab_sizes) * categorical_embedding_dim + hidden_dim * 2
        self.fusion = build_feature_projection(fusion_dim, hidden_dim, self.num_layers, activation)

    def forward(
        self,
        atom_categorical: torch.Tensor,
        atom_continuous: torch.Tensor,
        atom_flags: torch.Tensor,
    ) -> torch.Tensor:
        _validate_categorical("atom_categorical", atom_categorical, self.categorical_vocab_sizes)
        _validate_floating("atom_continuous", atom_continuous, ATOM_CONTINUOUS_DIM)
        _validate_floating("atom_flags", atom_flags, ATOM_FLAG_DIM)
        if atom_categorical.shape[0] != atom_continuous.shape[0] or atom_categorical.shape[0] != atom_flags.shape[0]:
            raise ValueError("Atom feature fields have different node counts")
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        categorical = atom_categorical.to(device=device)
        continuous = atom_continuous.to(device=device, dtype=dtype)
        flags = atom_flags.to(device=device, dtype=dtype)
        categorical_hidden = torch.cat(
            [embedding(categorical[:, index]) for index, embedding in enumerate(self.categorical_embeddings)],
            dim=-1,
        )
        return self.fusion(
            torch.cat(
                [categorical_hidden, self.continuous_encoder(continuous), self.flags_projection(flags)],
                dim=-1,
            )
        )


class StructuredBondEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 1,
        activation: str = "silu",
        categorical_vocab_sizes: Sequence[int] = DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES,
        categorical_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden_dim = _positive_integer("hidden_dim", hidden_dim)
        self.num_layers = _nonnegative_integer("bond_encoder_layers", num_layers)
        self.categorical_vocab_sizes = _validate_vocab_sizes(
            "bond_categorical_vocab_sizes", categorical_vocab_sizes, 2
        )
        if categorical_embedding_dim is None:
            categorical_embedding_dim = max(4, hidden_dim // 4)
        categorical_embedding_dim = _positive_integer(
            "bond_categorical_embedding_dim", categorical_embedding_dim
        )
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(vocab_size, categorical_embedding_dim)
            for vocab_size in self.categorical_vocab_sizes
        )
        self.flags_projection = nn.Linear(BOND_FLAG_DIM, hidden_dim)
        fusion_dim = len(self.categorical_vocab_sizes) * categorical_embedding_dim + hidden_dim
        self.fusion = build_feature_projection(fusion_dim, hidden_dim, self.num_layers, activation)

    def forward(self, bond_categorical: torch.Tensor, bond_flags: torch.Tensor) -> torch.Tensor:
        _validate_categorical("bond_categorical", bond_categorical, self.categorical_vocab_sizes)
        _validate_floating("bond_flags", bond_flags, BOND_FLAG_DIM)
        if bond_categorical.shape[0] != bond_flags.shape[0]:
            raise ValueError("Bond feature fields have different edge counts")
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        categorical = bond_categorical.to(device=device)
        flags = bond_flags.to(device=device, dtype=dtype)
        categorical_hidden = torch.cat(
            [embedding(categorical[:, index]) for index, embedding in enumerate(self.categorical_embeddings)],
            dim=-1,
        )
        return self.fusion(torch.cat([categorical_hidden, self.flags_projection(flags)], dim=-1))


__all__ = [
    "ATOM_CONTINUOUS_DIM",
    "ATOM_FLAG_DIM",
    "BOND_FLAG_DIM",
    "DEFAULT_ATOM_CATEGORICAL_VOCAB_SIZES",
    "DEFAULT_BOND_CATEGORICAL_VOCAB_SIZES",
    "StructuredAtomEncoder",
    "StructuredBondEncoder",
    "build_feature_projection",
]
