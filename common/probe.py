"""common/probe.py — timer, catatan lingkungan, suhu dan clock GPU.

HANYA stdlib + numpy. Dipanggil ketiga lengan dan penjadwal, sehingga batas
pengukuran waktunya identik (kekurangan 15) dan setiap run membawa catatan
lingkungan yang lengkap (kekurangan 30) termasuk versi CUDA dan cuDNN yang
dibutuhkan pembelaan pada Bagian 1E.
"""

import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional

FIELDS = ("temperature.gpu", "clocks.current.sm", "clocks.current.memory",
          "utilization.gpu", "power.draw", "memory.used")


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def gpu_sample() -> Dict[str, Any]:
    """Satu cuplikan suhu, clock, utilisasi, dan daya. {} kalau nvidia-smi tak ada."""
    if not nvidia_smi_available():
        return {}
    try:
        keluar = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except Exception:
        return {}
    baris = keluar.strip().splitlines()
    if not baris:
        return {}
    nilai = [v.strip() for v in baris[0].split(",")]
    keluar_dict: Dict[str, Any] = {"t": time.time()}
    for k, v in zip(FIELDS, nilai):
        try:
            keluar_dict[k.replace("clocks.current.", "clock_").replace(".", "_")] = float(v)
        except ValueError:
            keluar_dict[k.replace("clocks.current.", "clock_").replace(".", "_")] = None
    return keluar_dict


def gpu_static_info() -> Dict[str, Any]:
    if not nvidia_smi_available():
        return {}
    try:
        keluar = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pci.bus_id",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except Exception:
        return {}
    b = [v.strip() for v in keluar.strip().splitlines()[0].split(",")]
    return {"gpu_name": b[0], "driver_version": b[1],
            "gpu_memory_total": b[2], "pci_bus_id": b[3] if len(b) > 3 else None}


def base_environment() -> Dict[str, Any]:
    """Catatan lingkungan yang tidak bergantung framework."""
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "waktu_mulai": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "waktu_mulai_unix": time.time(),
    }
    try:
        import numpy as _np
        info["numpy"] = _np.__version__
    except Exception:
        pass
    info.update(gpu_static_info())
    return info


class Stopwatch:
    """Timer dengan batas eksplisit dan hook sinkronisasi GPU.

    Kekurangan 15 dan 16: sinkronisasi dilakukan tepat sekali sebelum timer
    mulai dan tepat sekali sebelum timer berhenti — tidak pernah di dalam
    wilayah yang diukur.
    """

    def __init__(self, sync: Optional[Callable[[], None]] = None) -> None:
        self._sync = sync or (lambda: None)
        self.t0 = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "Stopwatch":
        self._sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self._sync()
        self.elapsed = time.perf_counter() - self.t0
        return None


class ThermalLog:
    """Kumpulan cuplikan suhu dan clock sepanjang satu run."""

    def __init__(self) -> None:
        self.samples: List[Dict[str, Any]] = []

    def sample(self, tahap: str) -> Dict[str, Any]:
        s = gpu_sample()
        if s:
            s["tahap"] = tahap
            self.samples.append(s)
        return s

    def summary(self) -> Dict[str, Any]:
        if not self.samples:
            return {}
        def rata(k):
            v = [s[k] for s in self.samples if s.get(k) is not None]
            return float(sum(v) / len(v)) if v else None
        def maks(k):
            v = [s[k] for s in self.samples if s.get(k) is not None]
            return float(max(v)) if v else None
        return {
            "suhu_rata": rata("temperature_gpu"), "suhu_maks": maks("temperature_gpu"),
            "clock_sm_rata": rata("clock_sm"), "clock_sm_maks": maks("clock_sm"),
            "clock_mem_rata": rata("clock_memory"),
            "daya_rata": rata("power_draw"),
            # Utilisasi ikut diringkas karena clock SM yang rendah pada satu
            # lengan bisa berarti dua hal yang sangat berbeda: GPU tercekik
            # termal, atau GPU memang kurang jenuh karena antrean kerjanya
            # sering kosong. Tanpa angka utilisasi, keduanya tidak terbedakan.
            "utilisasi_rata": rata("utilization_gpu"),
            "utilisasi_maks": maks("utilization_gpu"),
            "n_cuplikan": len(self.samples),
        }


if __name__ == "__main__":
    import json
    print(json.dumps({"env": base_environment(), "gpu": gpu_sample()}, indent=2))
