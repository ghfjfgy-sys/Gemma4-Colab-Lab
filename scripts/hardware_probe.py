#!/usr/bin/env python3
"""Short, read-only hardware inventory for a freshly allocated Colab runtime."""
import json
import os
import platform
import shutil
import subprocess
import sys
import time

result = {
    "requested_accelerator": os.environ.get("COLAB_PROBE_ACCELERATOR", "unknown"),
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "started_unix": int(time.time()),
}

def command_output(command):
    if not shutil.which(command[0]):
        return None
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return (completed.stdout or completed.stderr).strip()[:6000]
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"

result["nvidia_smi"] = command_output(["nvidia-smi"])
try:
    import torch
    result["pytorch"] = torch.__version__
    result["cuda_available"] = torch.cuda.is_available()
    result["cuda_device_count"] = torch.cuda.device_count()
    result["cuda_devices"] = [
        {
            "name": torch.cuda.get_device_name(i),
            "memory_total_bytes": torch.cuda.get_device_properties(i).total_memory,
        }
        for i in range(torch.cuda.device_count())
    ]
except Exception as exc:
    result["pytorch_error"] = f"{type(exc).__name__}: {exc}"

try:
    import torch_xla
    result["torch_xla"] = getattr(torch_xla, "__version__", "installed")
    try:
        import torch_xla.core.xla_model as xm
        result["xla_devices"] = [str(device) for device in xm.get_xla_supported_devices()]
    except Exception as exc:
        result["xla_device_error"] = f"{type(exc).__name__}: {exc}"
except Exception as exc:
    result["torch_xla_error"] = f"{type(exc).__name__}: {exc}"

try:
    import tensorflow as tf
    result["tensorflow"] = tf.__version__
    result["tensorflow_tpus"] = [device.name for device in tf.config.list_logical_devices("TPU")]
except Exception as exc:
    result["tensorflow_tpu_check"] = f"{type(exc).__name__}: {exc}"

print("HARDWARE_RESULT:" + json.dumps(result, ensure_ascii=False), flush=True)
