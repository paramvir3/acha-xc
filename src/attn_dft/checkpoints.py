r"""One place that builds a functional from a configuration, and reloads it.

Every script used to construct its own model.  The four copies drifted apart:

* ``scripts/evaluate_acha.py`` always built the hole model, whatever the
  checkpoint said, and **never loaded the state dict** -- so every number it
  printed was the accuracy of a freshly initialised functional;
* ``scripts/pretrain_exact_conditions.py`` could only produce the hole model,
  so the documented pipeline, Stage 1 into ``--architecture semilocal-ac``,
  failed when the weights were loaded;
* ``scripts/train_acha.py`` passed one ``--deviation-scale`` to two models for
  which it means different things: a fractional pair-factor change for the hole
  model, and the bound on the logit of :math:`\Phi` for the adiabatic-connection
  model, whose own default is 4.0 rather than the 0.35 the flag supplied.

The configuration is now written into every checkpoint and the model is rebuilt
from it by the same function that built it, with a strict state-dict load.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

#: Architectures in order of preference; the first is the production functional.
ARCHITECTURES = ("bounded-mgga", "semilocal-ac", "hole")

#: Names written by earlier versions of the scripts.
_LEGACY_NAMES = {"acha-radial-v4": "hole", "ACHARadialHoleFunctional": "hole",
                 "SemilocalACFunctional": "semilocal-ac", "BoundedMetaGGA": "bounded-mgga"}

#: ``deviation_scale`` when none is given.  The numbers are not comparable: for
#: ``bounded-mgga`` it bounds |ln(e_c / e_c^r2SCAN)|, so correlation stays within
#: a factor e of r2SCAN's; for ``hole`` it bounds the fractional change of the
#: pair factor per basis element (0.35 is what ``train_acha.py`` has always
#: used); for ``semilocal-ac`` it bounds the logit of Phi, and 4.0 is the class
#: default and the value every recorded ablation used.
DEFAULT_DEVIATION_SCALE = {"bounded-mgga": 1.0, "hole": 0.35, "semilocal-ac": 4.0}

#: ``(hidden_dim, num_layers)`` when none is given.
#: bounded-mgga, fitted pointwise from r2SCAN to SCAN on ten molecules with three
#: seeds: 16 x 1 reached 2.3 mEh in E_xc but only by letting correlation absorb
#: 9 mEh of exchange error; 16 x 2 and 32 x 2 closed 85 and 75 % of the exchange
#: gap through exchange.  16 x 2 costs 2.6 us per point for energy and potential on
#: one thread in float64 (1.6 in float32).
#: semilocal-ac and hole: two hidden layers of 32, which fitted pointwise to
#: SCAN on five molecules matched 3 x 128 at half the cost per point.
DEFAULT_NETWORK = {"bounded-mgga": (16, 2), "semilocal-ac": (32, 2), "hole": (32, 2)}

#: Every key that determines the model, with its default.
MODEL_CONFIG_DEFAULTS: dict[str, Any] = {
    "architecture": "bounded-mgga",
    # None resolves per architecture through DEFAULT_NETWORK.
    "hidden_dim": None,
    "num_layers": None,
    "nonlocal_mode": "local",   # neither nonlocal block has yet beaten it
    "attention_cutoff": 4.0,
    "gate_scale": 4.0,
    "deviation_scale": None,
    # Off by default: the learned pairwise term is indexed by nuclear charge
    # and position, so trained jointly on thermochemistry it can act as a
    # bond-pair correction rather than a dispersion correction.
    "use_dispersion": False,
    # semilocal-ac only
    "feature_map": "mobius",
    # bound on the exchange sub-model's shape deviation, in pair-factor units
    "exchange_deviation_scale": 0.15,
    # hole only
    "n_coupling_nodes": 3,
    "max_log_scale": 0.5,
    "enforce_lieb_oxford": True,
    "exchange_only": False,
    # bounded-mgga only: e_xc >= min(w_infty, anchor) for the learned correlation
    "enforce_sce_floor": True,
    # bounded-mgga only: read the density matrix averaged over the exchange hole
    "averaged_density_matrix": False,
}


def normalize_architecture(name: str) -> str:
    """Map a current or legacy architecture name onto :data:`ARCHITECTURES`."""

    name = _LEGACY_NAMES.get(name, name)
    if name not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {name!r}; expected one of {ARCHITECTURES}")
    return name


def model_config(source: Mapping[str, Any]) -> dict[str, Any]:
    """The complete, resolved model configuration contained in ``source``.

    ``source`` may be a checkpoint, a dict, or ``vars(args)``.  Missing keys take
    :data:`MODEL_CONFIG_DEFAULTS`; ``deviation_scale=None`` resolves to the
    architecture's own default, so the value actually used is always recorded.
    """

    if int(source.get("lambda_nodes") or 0) > 0:
        raise ValueError(
            "this checkpoint uses the lambda-curve head (lambda_nodes > 0), which was "
            "removed in Phase 1 of the November 2026 review; it cannot be rebuilt"
        )
    config = {key: source.get(key, default) for key, default in MODEL_CONFIG_DEFAULTS.items()}
    if source.get("architecture") is None and source.get("model") is not None:
        config["architecture"] = source["model"]
    config["architecture"] = normalize_architecture(config["architecture"])
    if config["deviation_scale"] is None:
        config["deviation_scale"] = DEFAULT_DEVIATION_SCALE[config["architecture"]]
    hidden, layers = DEFAULT_NETWORK[config["architecture"]]
    if config["hidden_dim"] is None:
        config["hidden_dim"] = hidden
    if config["num_layers"] is None:
        config["num_layers"] = layers
    return config


def build_model(config: Mapping[str, Any]) -> nn.Module:
    """Construct the functional described by ``config`` (see :func:`model_config`)."""

    from .ac_interpolation import SemilocalACFunctional
    from .bounded_mgga import BoundedMetaGGA
    from .model import ACHARadialHoleFunctional

    config = model_config(config)
    if config["architecture"] == "bounded-mgga":
        return BoundedMetaGGA(
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            gate_scale=config["gate_scale"],
            deviation_scale=config["deviation_scale"],
            enforce_lieb_oxford=config["enforce_lieb_oxford"],
            enforce_sce_floor=config["enforce_sce_floor"],
            averaged_density_matrix=config["averaged_density_matrix"],
        )
    common = {
        "hidden_dim": config["hidden_dim"],
        "num_layers": config["num_layers"],
        "nonlocal_mode": config["nonlocal_mode"],
        "attention_cutoff": config["attention_cutoff"],
        "gate_scale": config["gate_scale"],
        "deviation_scale": config["deviation_scale"],
        "use_dispersion": config["use_dispersion"],
    }
    if config["architecture"] == "semilocal-ac":
        return SemilocalACFunctional(
            **common,
            feature_map=config["feature_map"],
            exchange_deviation_scale=config["exchange_deviation_scale"],
        )
    return ACHARadialHoleFunctional(
        **common,
        n_coupling_nodes=config["n_coupling_nodes"],
        max_log_scale=config["max_log_scale"],
        enforce_lieb_oxford=config["enforce_lieb_oxford"],
        exchange_only=config["exchange_only"],
    )


def checkpoint_payload(
    model: nn.Module, config: Mapping[str, Any], **metadata: Any
) -> dict[str, Any]:
    """A checkpoint that :func:`load_model` can rebuild exactly."""

    resolved = model_config(config)
    return {
        **metadata,
        **resolved,
        "model": type(model).__name__,
        "dtype": "float64" if next(model.parameters()).dtype == torch.float64 else "float32",
        "state_dict": model.state_dict(),
    }


def read_checkpoint(path: str | Path, trusted: bool = False) -> dict[str, Any]:
    """Read a checkpoint file without executing code from it.

    A checkpoint written by :func:`checkpoint_payload` holds only tensors and
    plain Python values, so it loads with ``weights_only=True``, which refuses
    any pickled object that would run code on load.  A file that needs more
    than that was not written by this package; ``trusted=True`` loads it with
    the full unpickler, which executes whatever the file contains, so use it
    only for a file whose source you trust.
    """

    try:
        return torch.load(path, map_location="cpu", weights_only=not trusted)
    except pickle.UnpicklingError as error:
        raise ValueError(
            f"{path} contains objects other than tensors and plain Python values, "
            "so loading it could execute code.  Checkpoints written by acha-xc never "
            "do.  If you trust the file's source, pass trusted=True "
            "(--trust-checkpoint on the command line)."
        ) from error


def load_model(
    checkpoint: Mapping[str, Any] | str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    trusted: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model a checkpoint describes and load its weights strictly.

    ``checkpoint`` is a payload or a path; a path is read by
    :func:`read_checkpoint`, safely unless ``trusted=True``.  ``dtype`` defaults
    to the one recorded in the checkpoint.  Returns the model and the resolved
    configuration.
    """

    if not isinstance(checkpoint, Mapping):
        checkpoint = read_checkpoint(checkpoint, trusted=trusted)
    if "state_dict" not in checkpoint:
        raise ValueError("checkpoint has no state_dict")
    config = model_config(checkpoint)
    model = build_model(config)
    recorded = checkpoint.get("model")
    if recorded is not None and recorded != type(model).__name__:
        raise ValueError(
            f"checkpoint records model {recorded!r} but its configuration builds "
            f"{type(model).__name__!r}"
        )
    if dtype is None:
        dtype = torch.float32 if checkpoint.get("dtype") == "float32" else torch.float64
    model = model.to(device=torch.device(device), dtype=dtype)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    # The analytic buffers of the radial basis are in the state dict, so the
    # load just overwrote them -- with float32-rounded values if the checkpoint
    # was saved in float32.  `.to` re-derives them from the float64 master (see
    # LocalRadialHoleTransport._apply), which makes the result independent of
    # the precision the checkpoint happened to be written in.
    model = model.to(device=torch.device(device), dtype=dtype)
    return model, config
