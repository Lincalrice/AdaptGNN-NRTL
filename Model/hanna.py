"""Multicomponent HANNA excess Gibbs energy and activity coefficients."""
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LipschitzLinearLayer(nn.Module):
    """Linear layer with a learned Lipschitz bound and spectral normalization."""

    def __init__(self, in_features, out_features, bias=True, n_power_iterations=2):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.ci = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
        self.n_power_iterations = n_power_iterations
        self.eps = 1e-12
        self.register_buffer("_u", F.normalize(torch.randn(out_features), dim=0))
        self.register_buffer("_v", F.normalize(torch.randn(in_features), dim=0))
        self._power_iteration(self.linear.weight)

    @torch.no_grad()
    def _power_iteration(self, weight):
        u, v = self._u, self._v
        for _ in range(self.n_power_iterations):
            v = F.normalize(torch.mv(weight.transpose(0, 1), u), dim=0)
            u = F.normalize(torch.mv(weight, v), dim=0)
        self._u.copy_(u)
        self._v.copy_(v)

    def forward(self, x):
        weight = self.linear.weight
        if self.training:
            self._power_iteration(weight)
        u, v = self._u.detach().clone(), self._v.detach().clone()
        singular = u.dot(torch.mv(weight, v))
        scaled = weight / (singular + self.eps) * F.softplus(self.ci)
        return F.linear(x, scaled, self.linear.bias)


class HANNA_Multicomponent(nn.Module):
    def __init__(self, Embedding_ChemBERT=384, nodes=96, gamma=100):
        super(HANNA_Multicomponent, self).__init__()

        self.Embedding_ChemBERT = Embedding_ChemBERT  # Embedding size
        self.nodes = nodes  # Number of nodes in hidden layers
        self.gamma = gamma  # Fixed gamma parameter for RBF kernel

        self.theta = nn.Sequential(
            LipschitzLinearLayer(self.Embedding_ChemBERT, self.nodes),
            nn.SiLU(),
        )

        self.alpha = nn.Sequential(
            LipschitzLinearLayer(self.nodes + 2, self.nodes),
            nn.SiLU(),
            LipschitzLinearLayer(self.nodes, self.nodes),
            nn.SiLU(),
        )

        self.phi = nn.Sequential(
            LipschitzLinearLayer(self.nodes, self.nodes),
            nn.SiLU(),
            LipschitzLinearLayer(self.nodes, 1)
        )

    def rbf_similarity(self, x, y):
        squared_diff = (x - y) ** 2
        squared_distance = squared_diff.sum(dim=-1)  # Sum over feature dimension

        rbf_sim = torch.exp(-self.gamma * squared_distance)
        return rbf_sim

    def forward(self, temperature, mole_fractions, E_i):
        batch_size, num_components, _ = E_i.shape  # E_i: [B, N, E]

        temperature = temperature.view(batch_size, 1)  # Shape: [B, 1]
        mole_fractions = mole_fractions.view(batch_size, num_components - 1)  # Shape: [B, N-1]

        E_i.requires_grad_(True)
        temperature.requires_grad_(True)
        mole_fractions.requires_grad_(True)

        mole_fraction_N = 1 - mole_fractions.sum(dim=1, keepdim=True)  # Shape: [B, 1]
        mole_fractions_complete = torch.cat([mole_fractions, mole_fraction_N], dim=1)  # [B, N]

        theta_E_i = self.theta(E_i)  # [B, N, nodes]

        theta_E_i_expanded_i = theta_E_i.unsqueeze(2)  # [B, N, 1, nodes]
        theta_E_i_expanded_j = theta_E_i.unsqueeze(1)  # [B, 1, N, nodes]

        rbf_sim_matrix = self.rbf_similarity(theta_E_i_expanded_i, theta_E_i_expanded_j)  # [B, N, N]

        mole_fractions_expanded = mole_fractions_complete.unsqueeze(1)  # [B, 1, N]
        adjustment_terms = mole_fractions_expanded * rbf_sim_matrix  # [B, N, N]
        x_i_adjusted = adjustment_terms.sum(dim=2)  # [B, N]

        pairs = list(combinations(range(num_components), 2))
        idx_i, idx_j = zip(*pairs)
        idx_i = torch.tensor(idx_i, device=E_i.device)
        idx_j = torch.tensor(idx_j, device=E_i.device)
        K = len(idx_i)  # number of unique pairs

        x_i_adjusted_i = x_i_adjusted[:, idx_i]  # [B, K]
        x_i_adjusted_j = x_i_adjusted[:, idx_j]  # [B, K]

        Xi_ij = (1 + x_i_adjusted_i - x_i_adjusted_j) / 2  # [B, K]
        Xj_ij = (1 + x_i_adjusted_j - x_i_adjusted_i) / 2  # [B, K]

        T_expanded = temperature.unsqueeze(1).expand(-1, K, -1)   # [B, K, 1]

        theta_E_i_paired = theta_E_i[:, idx_i, :]  # [B, K, nodes]
        theta_E_j_paired = theta_E_i[:, idx_j, :]  # [B, K, nodes]

        Xi_ij_expanded = Xi_ij.unsqueeze(-1)  # [B, K, 1]
        Xj_ij_expanded = Xj_ij.unsqueeze(-1)  # [B, K, 1]

        c_i_new = torch.cat([
            theta_E_i_paired,   # [B, K, nodes]
            Xi_ij_expanded,    # [B, K, 1]
            T_expanded          # [B, K, 1]
        ], dim=-1)  # [B, K, nodes + 2]

        c_j_new = torch.cat([
            theta_E_j_paired,   # [B, K, nodes]
            Xj_ij_expanded,    # [B, K, 1]
            T_expanded          # [B, K, 1]
        ], dim=-1)  # [B, K, nodes + 2]

        alpha_c_i_new = self.alpha(c_i_new)  # [B, K, nodes]
        alpha_c_j_new = self.alpha(c_j_new)  # [B, K, nodes]

        alpha_c_ij = alpha_c_i_new + alpha_c_j_new  # [B, K, nodes]

        gE_NN_ij = self.phi(alpha_c_ij).squeeze(-1)  # [B, K]

        rbf_ij = rbf_sim_matrix[:, idx_i, idx_j]  # [B, K]

        x_i_paired = mole_fractions_complete[:, idx_i]  # [B, K]
        x_j_paired = mole_fractions_complete[:, idx_j]  # [B, K]
        correction_factor = x_i_paired * x_j_paired * (1 - rbf_ij)  # [B, K]

        gE_ij = gE_NN_ij * correction_factor  # [B, K]

        gE_binary = gE_ij.sum(dim=1)  # [B]

        gE = gE_binary.clone()  # [B]

        dgE_dxi = torch.autograd.grad(
            outputs=gE,
            inputs=mole_fractions,
            grad_outputs=torch.ones_like(gE),
            create_graph=True,
            retain_graph=True
        )[0]  # [B, N-1]

        sum_xj_dgE_dxj = torch.sum(
            mole_fractions * dgE_dxi,
            dim=1,
            keepdim=True
        )  # [B, 1]

        ln_gamma_i = gE.unsqueeze(1) + dgE_dxi - sum_xj_dgE_dxj  # [B, N-1]

        ln_gamma_N = gE - sum_xj_dgE_dxj.squeeze(1)  # [B]

        ln_gammas = torch.cat([ln_gamma_i, ln_gamma_N.unsqueeze(1)], dim=1)  # [B, N]

        return ln_gammas, gE
