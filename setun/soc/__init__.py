"""LiteX SoC integration, CSRs, and deterministic CSR map exporters for Setun."""

from setun.soc.bridges import (
    AvalonMMSlaveToWishboneMaster,
    WishboneBurstToAvalonMM,
    WishboneBurstToLiteDRAM,
    attach_ternary_accel,
)
from setun.soc.ternary_accel import (
    DEFAULT_CSR_HEADER,
    DEFAULT_CSR_JSON,
    TernaryAccel,
    export_soc_csr_artifacts,
)

__all__ = [
    "AvalonMMSlaveToWishboneMaster",
    "DEFAULT_CSR_HEADER",
    "DEFAULT_CSR_JSON",
    "TernaryAccel",
    "WishboneBurstToAvalonMM",
    "WishboneBurstToLiteDRAM",
    "attach_ternary_accel",
    "export_soc_csr_artifacts",
]
