"""Global compute-backend configuration for ionax.

A single :class:`ComputeConfig` instance controls JAX device placement and the
optional Warp GPU backend.  Load it once at the top of a run script from a
Hydra / OmegaConf config node and pass it down to every compute function.

Typical use
-----------
In a Hydra application::

    # configs/compute/cpu_float64.yaml
    use_warp:    false
    warp_device: cpu
    jax_device:  cpu
    dtype:       float64

    # cli.py
    @hydra.main(config_path="../../configs", config_name="config")
    def main(cfg):
        from ionax.compute_config import ComputeConfig
        compute = ComputeConfig.from_omegaconf(cfg.compute)
        compute.enable_jax_x64()     # must be first JAX call
        compute.apply_jax_device()   # wires up JAX globally
        ...

CLI override to switch to GPU for one run::

    ionax compute=cuda_float32
    ionax compute.jax_device=gpu compute.use_warp=true compute.warp_device=cuda:0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ComputeConfig:
    """Unified backend settings propagated to all compute functions.

    Attributes
    ----------
    use_warp : bool
        Enable NVIDIA Warp kernels for esFMT and the Scharfetter-Gummel
        operator.  Silently falls back to JAX if warp-lang is not installed.
    warp_device : str
        Warp device string passed to every ``wp.launch`` call, e.g. ``"cpu"``
        or ``"cuda:0"``.
    jax_device : str
        JAX platform name.  Accepted values: ``"cpu"``, ``"gpu"``, ``"tpu"``.
    dtype : str
        Floating-point precision: ``"float32"`` or ``"float64"`` (default).
        JAX compute is unaffected unless ``enable_jax_x64()`` is called.
    """

    use_warp:    bool = False
    warp_device: str  = "cpu"
    jax_device:  str  = "cpu"
    dtype:       str  = "float64"

    @property
    def np_dtype(self) -> type:
        return np.float32 if self.dtype == "float32" else np.float64

    def apply_jax_device(self) -> None:
        """Set JAX's global default device.  Call once before any JAX arrays."""
        import jax
        try:
            devices = jax.devices(self.jax_device)
        except RuntimeError as exc:
            raise RuntimeError(
                f"ComputeConfig.apply_jax_device: JAX could not find device "
                f"'{self.jax_device}'. Available: "
                f"{[d.platform for d in jax.devices()]}."
            ) from exc
        jax.config.update("jax_default_device", devices[0])

    def enable_jax_x64(self) -> None:
        """Enable 64-bit JAX (must be called before the first JAX operation)."""
        import jax
        jax.config.update("jax_enable_x64", True)

    @classmethod
    def from_omegaconf(cls, cfg) -> "ComputeConfig":
        """Build from a Hydra / OmegaConf DictConfig node (``cfg.compute``)."""
        from omegaconf import OmegaConf
        d = OmegaConf.to_container(cfg, resolve=True)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def cpu_float64(cls) -> "ComputeConfig":
        return cls(use_warp=False, warp_device="cpu", jax_device="cpu", dtype="float64")

    @classmethod
    def cuda_float32(cls) -> "ComputeConfig":
        return cls(use_warp=True, warp_device="cuda:0", jax_device="gpu", dtype="float32")

    def __repr__(self) -> str:
        return (f"ComputeConfig(use_warp={self.use_warp}, "
                f"warp_device={self.warp_device!r}, "
                f"jax_device={self.jax_device!r}, "
                f"dtype={self.dtype!r})")
