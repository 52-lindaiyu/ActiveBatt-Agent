"""Adaptive Hardware Watchdog & Resource Limiter (MUST be imported BEFORE numpy/torch/matplotlib!)."""

from __future__ import annotations

import gc
import os

# Lock BLAS/OpenMP/joblib thread pools BEFORE C-runtime initialization (honor caller override for parallel shards!)
_N_THREADS = os.environ.get("OMP_NUM_THREADS") or str(min(6, max(1, os.cpu_count() or 2)))
os.environ.setdefault("OMP_NUM_THREADS", _N_THREADS)
os.environ.setdefault("MKL_NUM_THREADS", _N_THREADS)
os.environ.setdefault("OPENBLAS_NUM_THREADS", _N_THREADS)
os.environ.setdefault("NUMEXPR_MAX_THREADS", _N_THREADS)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", _N_THREADS)

from dataclasses import dataclass, field
from typing import Dict

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore

if torch is not None:
    try:
        torch.set_num_threads(int(_N_THREADS))
        torch.set_num_interop_threads(min(2, int(_N_THREADS)))
    except RuntimeError:
        pass
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.72, 0)
        except RuntimeError:
            pass
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass


@dataclass
class HardwareTelemetryTracker:
    soft_flush_pct: float = 82.0
    hard_abort_pct: float = 88.0
    peak_sys_ram_pct: float = 0.0
    peak_proc_rss_mb: float = 0.0
    peak_gpu_vram_pct: float = 0.0
    peak_gpu_used_mb: float = 0.0
    flush_events: int = 0
    _proc: object = field(
        default_factory=lambda: psutil.Process(os.getpid()) if psutil is not None else None,
        repr=False,
    )

    def _sample(self) -> tuple[float, float, float, float]:
        ram_pct, rss_mb = 0.0, 0.0
        if psutil is not None and self._proc is not None:
            ram_pct = float(psutil.virtual_memory().percent)
            rss_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
        vram_pct, vram_mb = 0.0, 0.0
        if torch is not None and torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_b = total_b - free_b
            vram_pct = float(used_b) / max(float(total_b), 1.0) * 100.0
            vram_mb = float(used_b) / (1024.0 * 1024.0)
        return ram_pct, rss_mb, vram_pct, vram_mb

    def check(self, tag: str = "") -> Dict[str, float]:
        ram_pct, rss_mb, vram_pct, vram_mb = self._sample()
        if ram_pct >= self.soft_flush_pct or vram_pct >= self.soft_flush_pct:
            self.flush_events += 1
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            ram_pct, rss_mb, vram_pct, vram_mb = self._sample()

        self.peak_sys_ram_pct = max(self.peak_sys_ram_pct, ram_pct)
        self.peak_proc_rss_mb = max(self.peak_proc_rss_mb, rss_mb)
        self.peak_gpu_vram_pct = max(self.peak_gpu_vram_pct, vram_pct)
        self.peak_gpu_used_mb = max(self.peak_gpu_used_mb, vram_mb)

        if ram_pct >= self.hard_abort_pct or vram_pct >= self.hard_abort_pct:
            raise MemoryError(
                f"[HW_GUARD ABORT @ {tag}] Safety ceiling (<{self.hard_abort_pct:.1f}%) breached! "
                f"SysRAM={ram_pct:.1f}% (RSS={rss_mb:.1f}MB), VRAM={vram_pct:.1f}% ({vram_mb:.1f}MB)."
            )
        return {
            "sys_ram_pct": round(ram_pct, 2),
            "proc_rss_mb": round(rss_mb, 2),
            "gpu_vram_pct": round(vram_pct, 2),
            "gpu_used_mb": round(vram_mb, 2),
        }

    def summary_dict(self) -> Dict[str, float]:
        self.check("final_summary")
        return {
            "hard_ceiling_pct": self.hard_abort_pct,
            "peak_sys_ram_pct": round(self.peak_sys_ram_pct, 2),
            "peak_proc_rss_mb": round(self.peak_proc_rss_mb, 2),
            "peak_gpu_vram_pct": round(self.peak_gpu_vram_pct, 2),
            "peak_gpu_used_mb": round(self.peak_gpu_used_mb, 2),
            "flush_events": int(self.flush_events),
        }


GLOBAL_HW_GUARD = HardwareTelemetryTracker()
