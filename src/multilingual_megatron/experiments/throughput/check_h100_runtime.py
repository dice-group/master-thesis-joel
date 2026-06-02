import argparse
import csv
import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        return 127, repr(exc)
    return int(proc.returncode), (proc.stdout or "") + (proc.stderr or "")


def _module_status(name: str) -> tuple[str, str]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return "fail", repr(exc)
    version = getattr(module, "__version__", "")
    location = getattr(module, "__file__", "")
    detail = str(version or location or "ok")
    return "ok", detail


def _torch_status() -> dict[str, Any]:
    row: dict[str, Any] = {
        "check": "torch_cuda",
        "status": "fail",
        "detail": "",
    }
    try:
        import torch
    except Exception as exc:
        row["detail"] = repr(exc)
        return row

    row.update(
        {
            "status": "ok" if torch.cuda.is_available() else "fail",
            "detail": torch.__version__,
            "torch_cuda": getattr(torch.version, "cuda", ""),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        }
    )
    if torch.cuda.is_available():
        row["device_name"] = torch.cuda.get_device_name(0)
        row["capability"] = ".".join(str(item) for item in torch.cuda.get_device_capability(0))
    return row


def _ldconfig_rows() -> list[dict[str, Any]]:
    code, out = _run(["/sbin/ldconfig", "-p"])
    if code != 0:
        return [{"check": "ldconfig_cuda_runtime", "status": "skip", "detail": out.strip()}]
    hits = [line.strip() for line in out.splitlines() if "libcudart.so" in line or "libcudnn" in line or "libnvrtc" in line]
    detail = " | ".join(hits[:20])
    status = "warn" if any("libcudart.so.13" in line for line in hits) else "ok"
    return [{"check": "ldconfig_cuda_runtime", "status": status, "detail": detail}]


def _nvidia_smi_row() -> dict[str, Any]:
    code, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    return {
        "check": "nvidia_smi",
        "status": "ok" if code == 0 else "fail",
        "detail": out.strip().replace("\n", " | "),
    }


def _rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "check": "python",
            "status": "ok",
            "detail": sys.version.replace("\n", " "),
            "executable": sys.executable,
            "platform": platform.platform(),
            "bridge_runtime_mode": os.environ.get("BRIDGE_RUNTIME_MODE", ""),
        },
        _nvidia_smi_row(),
        _torch_status(),
    ]
    for name in [
        "transformer_engine",
        "transformer_engine.pytorch",
        "apex",
        "megatron.core",
        "megatron.bridge",
    ]:
        status, detail = _module_status(name)
        rows.append({"check": f"import:{name}", "status": status, "detail": detail})
    rows.extend(_ldconfig_rows())
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_md(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# H100 Runtime Gate", "", "| check | status | detail |", "|---|---:|---|"]
    for row in rows:
        detail = str(row.get("detail", "")).replace("|", "\\|")
        lines.append(f"| `{row.get('check', '')}` | `{row.get('status', '')}` | {detail} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-csv", type=Path, default=Path("reports/h100_runtime_gate.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("reports/h100_attention_backend_audit.md"))
    args = parser.parse_args()

    rows = _rows()
    _write_csv(args.output_csv, rows)
    _write_md(args.output_md, rows)
    for row in rows:
        print(f"{row.get('check')}: {row.get('status')} {row.get('detail', '')}")
    failed = [row for row in rows if row.get("status") == "fail"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
