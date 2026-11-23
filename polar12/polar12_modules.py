"""Extend a MACE-POLAR-1 model's 6 A message passing to 12 A, exactly.

POLAR-1's interaction block (RealAgnosticResidualNonLinearInteractionBlock)
computes tp_weights = MLP([Bessel(r), src, tgt]) * envelope(r) with the
envelope applied *after* the MLP. The extended block computes

    tp_weights = MLP_6 ([B_6(r),  src, tgt]) * env_6(r)      (original, unchanged)
               + MLP_12([B_12(r), src, tgt]) * env_12(r)     (new, last layer zero)

so at initialisation the model is POLAR-1 to floating-point precision, while
MLP_12's last layer receives gradient from the first step. The edge density
(the learned message normalisation) stays on the 6 A neighbours, as in POLAR-1.
MLP_12 starts as a copy of MLP_6 with its Bessel columns mapped exactly:
B_6,n(r) = sqrt(2) * B_12,2n(r) (needs num_bessel_long >= 2 * num_bessel).

Saved models pickle these classes as ``polar12_modules.*``: put polar12/ on
sys.path (or PYTHONPATH) and import this module before torch.load.
"""
import copy
import math

import torch
from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock as _NLBlock
from mace.modules.radial import BesselBasis, PolynomialCutoff
from mace.tools.scatter import scatter_sum


class DualRadialEmbedding(torch.nn.Module):
    """Edge features [B_6(r), env_6(r), B_12(r)]; the returned cutoff is env_12(r)."""

    def __init__(self, short, r_max_long: float, num_bessel_long: int):
        super().__init__()
        self.short = short
        self.bessel_long = BesselBasis(r_max=r_max_long, num_basis=num_bessel_long)
        self.cutoff_long = PolynomialCutoff(r_max=r_max_long, p=int(short.cutoff_fn.p))
        self.out_dim = short.out_dim
        self.apply_cutoff = False

    # mace's extract_config_mace_model (called when run_train saves) reads these;
    # they describe the 6 A branch, so its config.yaml cannot rebuild this model
    @property
    def bessel_fn(self):
        return self.short.bessel_fn

    @property
    def cutoff_fn(self):
        return self.short.cutoff_fn

    def forward(self, edge_lengths, node_attrs, edge_index, atomic_numbers):
        s = self.short
        feats = torch.cat([s.bessel_fn(edge_lengths), s.cutoff_fn(edge_lengths),
                           self.bessel_long(edge_lengths)], dim=-1)
        return feats, self.cutoff_long(edge_lengths)


class LongRangeNLInteraction(_NLBlock):
    """POLAR-1 nonlinear interaction block plus a zero-initialised 12 A branch.

    Forward is mace 0.3.16's RealAgnosticResidualNonLinearInteractionBlock.forward
    with only the edge-feature split and the tp_weights / edge_density lines changed.
    """

    def forward(self, node_attrs, node_feats, edge_attrs, edge_feats, edge_index,
                cutoff=None, lammps_class=None, lammps_natoms=(0, 0), first_layer=False):
        ns = self.n_short
        b6, env6, b12 = edge_feats[:, :ns], edge_feats[:, ns:ns + 1], edge_feats[:, ns + 1:]
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_tp(node_feats)
        node_feats = self.linear_up(node_feats)
        node_feats_res = self.linear_res(node_feats)
        node_feats_attrs = torch.cat([node_feats, node_attrs], dim=-1)
        node_feats_attrs = self.handle_lammps(node_feats_attrs, lammps_class=lammps_class,
                                              lammps_natoms=lammps_natoms, first_layer=first_layer)
        node_feats = node_feats_attrs[:, : node_feats.shape[-1]]
        node_attrs = node_feats_attrs[:, node_feats.shape[-1]:]
        src = self.source_embedding(node_attrs)[edge_index[0]]
        tgt = self.target_embedding(node_attrs)[edge_index[1]]
        x6 = torch.cat([b6, src, tgt], dim=-1)
        x12 = torch.cat([b12, src, tgt], dim=-1)
        tp_weights = (self.conv_tp_weights(x6) * env6
                      + self.conv_tp_weights_long(x12) * cutoff)
        edge_density = torch.tanh(self.density_fn(x6) ** 2) * env6
        density = scatter_sum(src=edge_density, index=edge_index[1], dim=0, dim_size=num_nodes)

        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(node_feats[edge_index[0]], edge_attrs, tp_weights)
            message = scatter_sum(src=mji, index=edge_index[1], dim=0, dim_size=num_nodes)

        message = self.truncate_ghosts(message, n_real)
        density = self.truncate_ghosts(density, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        node_feats_res = self.truncate_ghosts(node_feats_res, n_real)
        message = self.linear_1(message) / (density * self.beta + self.alpha)
        message = message + node_feats_res
        message = self.equivariant_nonlin(message)
        message = self.linear_2(message)
        return self.reshape(message), sc


def extend_to_long(model, r_max_long: float = 12.0, num_bessel_long: int = 16):
    """Convert a POLAR-1 PolarMACE in place to 12 A message passing; returns it."""
    ns = model.radial_embedding.out_dim
    assert num_bessel_long >= 2 * ns, "exact Bessel mapping needs num_bessel_long >= 2*num_bessel"
    assert not getattr(model.radial_embedding, "apply_cutoff", True), "expects apply_cutoff=False"
    model.radial_embedding = DualRadialEmbedding(model.radial_embedding, r_max_long, num_bessel_long)
    for blk in model.interactions:
        assert type(blk) is _NLBlock, type(blk)
        blk.__class__ = LongRangeNLInteraction
        blk.n_short = ns
        long = copy.deepcopy(blk.conv_tp_weights)
        first = long.net[0]
        n_nodes = first.in_features - ns
        new = torch.nn.Linear(num_bessel_long + n_nodes, first.out_features, bias=True)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, num_bessel_long:] = first.weight[:, ns:]
            for n in range(1, ns + 1):                    # B_6,n = sqrt(2) * B_12,2n
                new.weight[:, 2 * n - 1] = math.sqrt(2.0) * first.weight[:, n - 1]
            new.bias.copy_(first.bias)
            long.net[-1].weight.zero_()
            long.net[-1].bias.zero_()
        long.net[0] = new.to(first.weight.dtype)
        blk.conv_tp_weights_long = long
    model.r_max.fill_(r_max_long)                         # graph cutoff used by calculators
    return model


def freeze_foundation(model):
    """Train only the zero-initialised 12 A branch: every parameter POLAR-1 already
    had (embeddings, 6 A MLPs, products, readouts, charge model) is frozen, so the
    6 A part of the model stays the foundation by construction. Returns
    (n_trainable, n_total)."""
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for blk in model.interactions:
        for p in blk.conv_tp_weights_long.parameters():
            p.requires_grad = True
            n += p.numel()
    return n, sum(p.numel() for p in model.parameters())
