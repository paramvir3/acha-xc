r"""A :math:`\lambda`-resolved transformer for the adiabatic-connection curve.

Instead of predicting the single coupling-averaged scalar
:math:`\Phi=\int_0^1\varphi(\lambda)\,\mathrm d\lambda`, this module predicts the
whole curve :math:`W_\lambda` on a Gauss--Legendre grid, with the two exact
endpoints supplied as **frozen tokens** rather than produced as outputs.

The parametrization
-------------------
Write the curve as a descent from the exchange endpoint towards the
strong-coupling one,

.. math::

    W_{\lambda_q} = w_0 - (w_0-w_\infty)\,S_q,
    \qquad
    S_q=\sum_{p\le q}s_p ,

and take the increments :math:`s_p` from a softmax over :math:`Q+1` logits, the
extra logit absorbing whatever is left over:

.. math::

    s_p = \frac{e^{z_p}}{\sum_{p'=1}^{Q+1}e^{z_{p'}}}
    \;\;\Longrightarrow\;\;
    s_p>0,\qquad \sum_{p=1}^{Q}s_p<1 .

Three exact properties follow immediately, for **any** parameters:

``monotonicity``
    :math:`S_q` is non-decreasing, so :math:`W_\lambda` is non-increasing --
    which is the statement :math:`\partial W_\lambda/\partial\lambda\le0` that
    the Hellmann--Feynman theorem and the variational principle require.
``both bounds``
    :math:`0\le S_q\le1` gives :math:`w_\infty\le W_{\lambda_q}\le w_0`.
    The partial sums are strictly below one in exact arithmetic, because the
    leftover logit always carries positive mass; the closed interval is stated
    because a saturated softmax can reach one by rounding.
``the exchange endpoint``
    :math:`S\to0` as :math:`\lambda\to0`, so :math:`W_0=w_0`.

The energy is then the quadrature
:math:`E_{\rm xc}=\sum_q v_q W_{\lambda_q}
= w_0-(w_0-w_\infty)\sum_q v_q S_q`, which matches the scalar form exactly on
identifying :math:`\sum_q v_q S_q = 1-\Phi`.

Why the output is a *difference*
--------------------------------
The uniform-gas limit of the host functional is currently exact to
:math:`10^{-16}`, because :math:`\Phi` is anchored on the closed-form value that
reproduces LSDA.  Replacing that anchor by a :math:`Q`-node quadrature of
:math:`(1+a\lambda)^{-1/2}` would inject the quadrature error of that rule into
an exact condition -- trading an exact limit for an approximate one.

So the module returns

.. math::

    d = \sum_q v_q S_q^{\rm net} - \sum_q v_q S_q^{\rm anchor},
    \qquad
    S^{\rm anchor}(\lambda) = 1-\left(1+a\lambda\right)^{-1/2},

the two curves evaluated on the **same** nodes with the **same** weights.  Any
quadrature bias is common to both and cancels identically, so :math:`d\to0`
exactly when the network reproduces the analytic shape, and the host applies it
as a bounded correction to the closed-form anchor.  :math:`d\in(-1,1)` by
construction, since both sums lie in :math:`[0,1)`.

The tokens
----------
:math:`Q+2` tokens per grid point: one per coupling node, plus a frozen token at
each endpoint.  The endpoint tokens carry the dimensionless correlation
strength :math:`\eta=(w_0-w_\infty)/|w_0|` rather than either energy density on
its own, so the representation is invariant under uniform coordinate scaling.
They are *inputs*, never outputs -- which is the point of the design: the
endpoints cannot be violated because the network is never asked to produce them.
"""

from __future__ import annotations

import torch
from torch import nn


def gauss_legendre_unit_interval(
    n_nodes: int, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Nodes and weights of the :math:`Q`-point rule on :math:`[0,1]`.

    Obtained from the standard :math:`[-1,1]` rule by
    :math:`\lambda=(x+1)/2`, :math:`v=w/2`, so the weights sum to one.
    """

    if n_nodes < 1:
        raise ValueError("n_nodes must be positive")
    import numpy as np

    # The project's own gauss_legendre_coupling_constants is tabulated for at
    # most four nodes; the curve here wants eight, so the rule is generated.
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(int(n_nodes))
    nodes = torch.from_numpy(np.ascontiguousarray(raw_nodes)).to(torch.float64)
    weights = torch.from_numpy(np.ascontiguousarray(raw_weights)).to(torch.float64)
    return (0.5 * (nodes + 1.0)).to(dtype), (0.5 * weights).to(dtype)


def anchor_descent(
    shape: torch.Tensor, nodes: torch.Tensor
) -> torch.Tensor:
    r"""The analytic descent :math:`S^{\rm anchor}(\lambda)=1-(1+a\lambda)^{-1/2}`.

    ``shape`` is :math:`a` with shape ``[N]``; returns ``[N, Q]``.
    """

    return 1.0 - torch.rsqrt(1.0 + shape.unsqueeze(-1).clamp(min=0.0) * nodes)


class LambdaCurveTransformer(nn.Module):
    r"""Predict the adiabatic-connection curve, return a bounded correction.

    A single pre-norm self-attention layer over :math:`Q+2` tokens followed by a
    position-wise MLP.  :math:`Q` is small (eight by default), so the attention
    is a :math:`10\times10` problem per grid point: the cost is
    :math:`O(N\,(Q+2)^2 d)` and stays linear in the grid.

    The correction is multiplied by an output gain initialized to zero, so an
    untrained module returns exactly zero and the host functional reduces to
    whatever it would be with the scalar head -- which for the adiabatic
    connection is exactly LSDA.  This is not the same as zero-initializing the
    logit layer: a softmax of zeros is *uniform*, which is a perfectly ordinary
    descent and gives a large correction.
    """

    def __init__(
        self,
        embedding_dim: int,
        n_nodes: int = 8,
        model_dim: int = 32,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if model_dim % n_heads != 0:
            raise ValueError("model_dim must be divisible by n_heads")
        nodes, weights = gauss_legendre_unit_interval(n_nodes)
        self.register_buffer("nodes", nodes)
        self.register_buffer("weights", weights)
        self.n_nodes = n_nodes
        self.model_dim = model_dim

        self.context = nn.Linear(embedding_dim, model_dim)
        # one learned embedding per coupling node, plus the two endpoint tokens
        self.node_embedding = nn.Parameter(torch.randn(n_nodes, model_dim) * 0.02)
        self.endpoint_embedding = nn.Parameter(torch.randn(2, model_dim) * 0.02)
        # the endpoints enter through the dimensionless correlation strength
        self.endpoint_scale = nn.Linear(1, model_dim)

        self.norm_attention = nn.LayerNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim, n_heads, batch_first=True, bias=True
        )
        self.norm_mlp = nn.LayerNorm(model_dim)
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, 2 * model_dim),
            nn.SiLU(),
            nn.Linear(2 * model_dim, model_dim),
        )
        # Q + 1 logits: Q increments and one leftover, so the increments sum to
        # strictly less than one and the curve can never overshoot w_inf.
        self.logits = nn.Linear(model_dim, 1)
        self.leftover = nn.Parameter(torch.zeros(model_dim))
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        # Zero-initialised logits do NOT give a zero correction.  A softmax of
        # zeros is UNIFORM, s_p = 1/(Q+1), which is a uniform descent
        # S = (0.111, 0.222, ..., 0.889) -- nothing like the analytic anchor
        # S = (0.006, 0.028, ..., 0.201).  Since the module returns the
        # DIFFERENCE of the two, the correction starts around 0.3 rather than
        # zero, and an untrained host functional is then far from the LSDA it
        # is supposed to reduce to: measured -1.68 Eh on N2, and a 522 kcal/mol
        # atomization error before a single gradient step.
        #
        # The output gain fixes it in the standard way: initialised to zero, so
        # the correction is exactly zero at initialisation whatever the softmax
        # does, and training grows it.
        self.output_gain = nn.Parameter(torch.zeros(()))

    def descent(self, h: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        r"""Return the cumulative descent :math:`S_q`, shape ``[N, Q]``."""

        n_grid = h.shape[0]
        context = self.context(h).unsqueeze(1)                       # [N, 1, d]
        endpoint = self.endpoint_embedding.unsqueeze(0) + self.endpoint_scale(
            eta.unsqueeze(-1).unsqueeze(-1)
        )                                                            # [N, 2, d]
        coupling = context + self.node_embedding.unsqueeze(0)        # [N, Q, d]
        tokens = torch.cat([endpoint[:, :1], coupling, endpoint[:, 1:]], dim=1)

        normed = self.norm_attention(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + attended
        tokens = tokens + self.mlp(self.norm_mlp(tokens))

        coupling_tokens = tokens[:, 1 : 1 + self.n_nodes]            # [N, Q, d]
        node_logits = self.logits(coupling_tokens).squeeze(-1)       # [N, Q]
        leftover = self.logits(self.leftover.expand(n_grid, 1, -1)).squeeze(-1)
        increments = torch.softmax(
            torch.cat([node_logits, leftover], dim=-1), dim=-1
        )[..., : self.n_nodes]
        # Mathematically the partial sums are strictly below one, since the
        # leftover logit always carries positive mass.  In floating point a
        # saturated softmax can accumulate to 1 + 2e-16, which would place
        # W_lambda just below w_inf and break an exact bound.  Clamping is
        # therefore exact rather than approximate: it restores a value the
        # arithmetic was only allowed to reach by rounding.
        return torch.cumsum(increments, dim=-1).clamp(min=0.0, max=1.0)

    def forward(
        self, h: torch.Tensor, eta: torch.Tensor, shape: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return ``(correction, descent)``.

        ``correction`` is
        :math:`\sum_q v_q\left(S_q^{\rm net}-S_q^{\rm anchor}\right)\in(-1,1)`,
        computed on identical nodes and weights so that no quadrature bias
        survives the subtraction.
        """

        descent = self.descent(h, eta)
        anchor = anchor_descent(shape, self.nodes)
        correction = torch.sum(self.weights * (descent - anchor), dim=-1)
        return self.output_gain * correction, descent


def curve_from_descent(
    w0: torch.Tensor, w_inf: torch.Tensor, descent: torch.Tensor
) -> torch.Tensor:
    r"""Reconstruct :math:`W_{\lambda_q}=w_0-(w_0-w_\infty)S_q`, shape ``[N, Q]``.

    Provided for inspection and for tests of monotonicity and the bounds; the
    energy itself never needs the curve, only its quadrature.
    """

    return w0.unsqueeze(-1) - (w0 - w_inf).unsqueeze(-1) * descent


class LambdaCurveMLP(nn.Module):
    r"""The control for :class:`LambdaCurveTransformer`: same output, no attention.

    The transformer's :math:`Q` coupling tokens are the shared context
    :math:`c(h)` plus a *fixed* learned embedding per node, and its two endpoint
    tokens carry :math:`\eta`.  Every token is therefore a function of
    :math:`(h,\eta)` alone, so the attention cannot see anything that a
    :math:`(Q+1)`-output network on :math:`(h,\eta)` cannot; it is a particular
    parametrization of the same function class.  Whether that parametrization
    trains better is an empirical question, and this module is how it is asked.

    Everything except the token mixing is identical: the same Gauss--Legendre
    nodes, the same softmax over :math:`Q+1` logits with a leftover, the same
    zero-initialized output gain, and the same difference against the analytic
    descent.  So monotonicity, both bounds, the exact uniform-gas limit and the
    cancellation of quadrature bias hold here for exactly the reasons they hold
    there.
    """

    def __init__(self, embedding_dim: int, n_nodes: int = 8, model_dim: int = 32) -> None:
        super().__init__()
        nodes, weights = gauss_legendre_unit_interval(n_nodes)
        self.register_buffer("nodes", nodes)
        self.register_buffer("weights", weights)
        self.n_nodes = n_nodes
        self.model_dim = model_dim
        self.net = nn.Sequential(
            nn.Linear(embedding_dim + 1, 2 * model_dim),
            nn.SiLU(),
            nn.Linear(2 * model_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, n_nodes + 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.output_gain = nn.Parameter(torch.zeros(()))

    def descent(self, h: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        r"""Return the cumulative descent :math:`S_q`, shape ``[N, Q]``."""

        logits = self.net(torch.cat([h, eta.unsqueeze(-1)], dim=-1))
        increments = torch.softmax(logits, dim=-1)[..., : self.n_nodes]
        # clamped for the same reason as in LambdaCurveTransformer.descent
        return torch.cumsum(increments, dim=-1).clamp(min=0.0, max=1.0)

    def forward(
        self, h: torch.Tensor, eta: torch.Tensor, shape: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(correction, descent)``; see :meth:`LambdaCurveTransformer.forward`."""

        descent = self.descent(h, eta)
        anchor = anchor_descent(shape, self.nodes)
        correction = torch.sum(self.weights * (descent - anchor), dim=-1)
        return self.output_gain * correction, descent


#: ``lambda_head`` values accepted by the adiabatic-connection functional.
LAMBDA_HEADS = {"transformer": LambdaCurveTransformer, "mlp": LambdaCurveMLP}
