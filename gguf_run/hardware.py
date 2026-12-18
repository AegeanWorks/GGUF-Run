"""Cross-platform system RAM and GPU VRAM hardware detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import re
import subprocess
import threading
import time
from typing import Optional


@dataclass(frozen=True)
class HardwareInfo:
    """Snapshot of host memory and GPU VRAM available for local inference."""

    total_ram_gb: float
    free_ram_gb: float
    total_vram_gb: float
    free_vram_gb: float
    gpu_name: Optional[str] = None
    unified_memory: bool = False
    vram_source: str = "none"


_HARDWARE_CACHE_TTL_SECONDS = 60.0
_HARDWARE_CACHE: dict[tuple[str, str, str], tuple[float, HardwareInfo]] = {}
_HARDWARE_CACHE_LOCK = threading.Lock()


def _clear_hardware_cache() -> None:
    with _HARDWARE_CACHE_LOCK:
        _HARDWARE_CACHE.clear()


# Apple Silicon reports unified memory; Metal can use roughly 75% of RAM as GPU memory.
APPLE_UNIFIED_VRAM_RATIO = 0.75
# system_profiler reports total VRAM only; assume 80% is free for the estimate.
MACOS_DISPLAY_FREE_RATIO = 0.8
_LIST_DEVICES_RE = re.compile(
    r"^\s*[^\s:]+:\s*(.+?)\s*\(\s*(\d+)\s*MiB\s*,\s*(\d+)\s*MiB\s+free\)",
    re.MULTILINE,
)
def _to_gb(value: float, unit: str) -> float:
    return value / 1024.0 if unit.lower() == "mib" else value


def parse_llama_list_devices(output: str) -> Optional[tuple[str, float, float]]:
    """Parse `llama-server --list-devices` output and return the largest GPU."""
    best: Optional[tuple[str, float, float]] = None
    for match in _LIST_DEVICES_RE.finditer(output):
        name = match.group(1).strip()
        total_gb = round(int(match.group(2)) / 1024.0, 2)
        free_gb = round(int(match.group(3)) / 1024.0, 2)
        if best is None or total_gb > best[1]:
            best = (name, total_gb, free_gb)
    if best is not None:
        return best
    for line in output.splitlines():
        if "free" not in line.lower() and "mib" not in line.lower() and "gib" not in line.lower():
            continue
        m = re.search(
            r"([^\s:]+)\s*:\s*(.+?)\s*(?:total\s*)?(\d+(?:\.\d+)?)\s*(MiB|GiB|GB)\s*[,;]?\s*(?:free\s*)?(\d+(?:\.\d+)?)\s*(MiB|GiB|GB)",
            line,
            re.IGNORECASE,
        )
        if not m:
            continue
        name = m.group(2).strip()
        total_gb = round(_to_gb(float(m.group(3)), m.group(4)), 2)
        free_gb = round(_to_gb(float(m.group(5)), m.group(6)), 2)
        if best is None or total_gb > best[1]:
            best = (name, total_gb, free_gb)
    return best


def _run_capture(argv: list[str], timeout: float = 5.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return None


def _detect_ram_windows() -> tuple[float, float]:
    """Read total and available physical RAM via Win32 GlobalMemoryStatusEx (<0.1ms)."""
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            total_gb = round(status.ullTotalPhys / (1024.0 ** 3), 2)
            free_gb = round(status.ullAvailPhys / (1024.0 ** 3), 2)
            return total_gb, free_gb
    except (AttributeError, OSError, ImportError):
        return 0.0, 0.0
    return 0.0, 0.0


def _detect_ram_linux() -> tuple[float, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0.0, 0.0
    total_kb = 0
    avail_kb = 0
    try:
        text = meminfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0, 0.0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    return round(total_kb / (1024.0 * 1024.0), 2), round(avail_kb / (1024.0 * 1024.0), 2)


def _detect_ram_macos() -> tuple[float, float]:
    total_out = _run_capture(["sysctl", "-n", "hw.memsize"], timeout=3.0)
    total_gb = 0.0
    if total_out and total_out.strip().isdigit():
        total_gb = round(int(total_out.strip()) / (1024.0 ** 3), 2)
    vm_out = _run_capture(["vm_stat"], timeout=3.0)
    free_gb = round(total_gb * 0.65, 2) if total_gb > 0 else 0.0
    if vm_out:
        page_match = re.search(r"page size of (\d+) bytes", vm_out)
        page_size = int(page_match.group(1)) if page_match else 4096
        free_pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{label}:\s+(\d+)\.", vm_out)
            if m:
                free_pages += int(m.group(1))
        if free_pages > 0:
            free_gb = round((free_pages * page_size) / (1024.0 ** 3), 2)
    return total_gb, min(free_gb, total_gb) if total_gb > 0 else free_gb


def _detect_vram_nvidia_smi() -> Optional[tuple[str, float, float]]:
    out = _run_capture(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=4.0,
    )
    if not out:
        return None
    best: Optional[tuple[str, float, float]] = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                total_gb = round(float(parts[1]) / 1024.0, 2)
                free_gb = round(float(parts[2]) / 1024.0, 2)
            except ValueError:
                continue
            if best is None or total_gb > best[1]:
                best = (parts[0], total_gb, free_gb)
    return best


def _detect_vram_rocm_smi() -> Optional[tuple[str, float, float]]:
    """Fallback GPU VRAM probe for AMD ROCm hosts via rocm-smi."""
    out = _run_capture(["rocm-smi", "--showmeminfo", "vram", "--csv"], timeout=4.0)
    if not out:
        return None
    best: Optional[tuple[str, float, float]] = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            total_b = int(parts[1])
            used_b = int(parts[2])
            if total_b > 0:
                total_gb = round(total_b / (1024.0 ** 3), 2)
                free_gb = round(max(0, total_b - used_b) / (1024.0 ** 3), 2)
                if best is None or total_gb > best[1]:
                    best = ("AMD ROCm GPU", total_gb, free_gb)
    return best


_SP_VRAM_RE = re.compile(r"VRAM \((?:Total|Dynamic, Max)\):\s*(\d+(?:\.\d+)?)\s*(MB|GB)", re.IGNORECASE)
_SP_CHIPSET_RE = re.compile(r"Chipset Model:\s*(.+)")


def _parse_system_profiler_vram(output: str) -> Optional[tuple[str, float, float]]:
    """Parse `system_profiler SPDisplaysDataType` VRAM lines, keeping the largest GPU."""
    current_name: Optional[str] = None
    best: Optional[tuple[str, float, float]] = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        chip = _SP_CHIPSET_RE.search(line)
        if chip:
            current_name = chip.group(1).strip()
            continue
        vram = _SP_VRAM_RE.search(line)
        if not vram:
            continue
        value = float(vram.group(1))
        unit = vram.group(2).lower()
        total_gb = round(value / 1024.0 if unit == "mb" else value, 2)
        if total_gb <= 0:
            continue
        free_gb = round(total_gb * MACOS_DISPLAY_FREE_RATIO, 2)
        name = current_name or "macOS GPU"
        if best is None or total_gb > best[1]:
            best = (name, total_gb, free_gb)
    return best


def _detect_vram_macos_displays() -> Optional[tuple[str, float, float]]:
    """Best-effort VRAM probe for Intel/discrete GPUs on macOS via system_profiler."""
    if platform.system().lower() != "darwin":
        return None
    out = _run_capture(["system_profiler", "SPDisplaysDataType"], timeout=6.0)
    if not out:
        return None
    return _parse_system_profiler_vram(out)


def detect_hardware(
    llama_server_path: Optional[Path] = None,
    *,
    force_refresh: bool = False,
) -> HardwareInfo:
    """Detect hardware once per process for ~60 s; rescans reuse the snapshot."""
    sys_name = platform.system().lower()
    key = (
        sys_name,
        platform.machine().lower(),
        str(llama_server_path) if llama_server_path else "",
    )
    now = time.monotonic()
    if not force_refresh:
        with _HARDWARE_CACHE_LOCK:
            cached = _HARDWARE_CACHE.get(key)
            if cached is not None and now - cached[0] < _HARDWARE_CACHE_TTL_SECONDS:
                return cached[1]
    info = _detect_hardware_uncached(llama_server_path, sys_name)
    if info.total_ram_gb > 0.0 or info.total_vram_gb > 0.0:
        with _HARDWARE_CACHE_LOCK:
            _HARDWARE_CACHE[key] = (now, info)
    return info


def _detect_hardware_uncached(
    llama_server_path: Optional[Path],
    sys_name: str,
) -> HardwareInfo:
    """Detect system RAM and GPU VRAM using the best available local probe."""
    if sys_name == "windows":
        total_ram, free_ram = _detect_ram_windows()
    elif sys_name == "darwin":
        total_ram, free_ram = _detect_ram_macos()
    else:
        total_ram, free_ram = _detect_ram_linux()

    # Apple Silicon unified memory: Metal can use ~75% of RAM as GPU memory.
    if sys_name == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        usable_vram = round(total_ram * APPLE_UNIFIED_VRAM_RATIO, 2)
        free_vram = round(min(free_ram, usable_vram), 2)
        return HardwareInfo(
            total_ram_gb=total_ram,
            free_ram_gb=free_ram,
            total_vram_gb=usable_vram,
            free_vram_gb=free_vram,
            gpu_name="Apple Silicon (Unified)",
            unified_memory=True,
            vram_source="apple-unified",
        )

    gpu_name: Optional[str] = None
    total_vram = 0.0
    free_vram = 0.0
    source = "none"

    if llama_server_path and llama_server_path.is_file():
        out = _run_capture([str(llama_server_path), "--list-devices"], timeout=6.0)
        if out:
            parsed = parse_llama_list_devices(out)
            if parsed:
                gpu_name, total_vram, free_vram = parsed
                source = "llama-server"

    if total_vram <= 0.0:
        nv = _detect_vram_nvidia_smi()
        if nv:
            gpu_name, total_vram, free_vram = nv
            source = "nvidia-smi"
    if total_vram <= 0.0:
        rocm = _detect_vram_rocm_smi()
        if rocm:
            gpu_name, total_vram, free_vram = rocm
            source = "rocm-smi"
    if total_vram <= 0.0 and sys_name == "darwin":
        mac_gpu = _detect_vram_macos_displays()
        if mac_gpu:
            gpu_name, total_vram, free_vram = mac_gpu
            source = "system_profiler"

    return HardwareInfo(
        total_ram_gb=total_ram,
        free_ram_gb=free_ram,
        total_vram_gb=total_vram,
        free_vram_gb=free_vram,
        gpu_name=gpu_name,
        unified_memory=False,
        vram_source=source,
    )
