"""Minimal Python UART/DMA/Etherbone hardware test harness for Setun (Task 3.3a).

Strictly scoped to driving hardware tests and simulation/board transport (`AccelDriver`).
No host language compiler, freestanding runtime, or model-serving code belongs in this package.
"""

from setun.runtime.driver import (
    VALID_BACKENDS,
    AccelDriver,
    AccelHardwareError,
    AsyncAccelDriver,
    CocotbWishboneBackend,
    CSRLayout,
    EtherboneBackend,
    PerfMetrics,
    RefBusBackend,
    add_backend_argument,
    open_backend,
)

__all__ = [
    "VALID_BACKENDS",
    "AccelDriver",
    "AccelHardwareError",
    "AsyncAccelDriver",
    "CSRLayout",
    "CocotbWishboneBackend",
    "EtherboneBackend",
    "PerfMetrics",
    "RefBusBackend",
    "add_backend_argument",
    "open_backend",
    "HybridDecodeSummary",
    "HybridM0Runner",
    "open_m0_backend",
    "run_m0_greedy",
    "TraceDiffResult",
    "TraceEntry",
    "TraceRecorder",
    "deserialize_trace",
    "diff_traces",
    "format_diff_report",
    "load_trace",
    "save_trace",
    "serialize_trace",
    "M1Session",
    "SessionTurnResult",
    "argmax_sample",
    "open_m1_session",
    "M1LaunchSchedule",
    "ProjectionSchedule",
    "TileLaunchDescriptor",
    "compile_m1_schedule",
    "load_m1_schedule",
    "save_m1_schedule",
    "BenchmarkResult",
    "format_benchmark_json",
    "format_benchmark_markdown",
    "run_benchmark",
    "EdgeExportReport",
    "MmapScheduleView",
    "export_m1_edge_bundle",
    "verify_and_inspect_edge_bundle",
]

from setun.runtime.bench import (
    BenchmarkResult,
    format_benchmark_json,
    format_benchmark_markdown,
    run_benchmark,
)
from setun.runtime.edge_abi import (
    EdgeExportReport,
    MmapScheduleView,
    export_m1_edge_bundle,
    verify_and_inspect_edge_bundle,
)
from setun.runtime.m0_runner import (
    HybridDecodeSummary,
    HybridM0Runner,
    open_m0_backend,
    run_m0_greedy,
)
from setun.runtime.schedule import (
    M1LaunchSchedule,
    ProjectionSchedule,
    TileLaunchDescriptor,
    compile_m1_schedule,
    load_m1_schedule,
    save_m1_schedule,
)
from setun.runtime.session import (
    M1Session,
    SessionTurnResult,
    argmax_sample,
    open_m1_session,
)
from setun.runtime.trace import (
    TraceDiffResult,
    TraceEntry,
    TraceRecorder,
    deserialize_trace,
    diff_traces,
    format_diff_report,
    load_trace,
    save_trace,
    serialize_trace,
)
