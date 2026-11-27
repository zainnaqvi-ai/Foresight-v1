"""Confirm local runtime versions and execute a known calculation on the NVIDIA GPU."""

from importlib.metadata import version
from pathlib import Path
import sys


def main():
    print(f"Python {sys.version.split()[0]} in {sys.executable}")
    expected = Path(__file__).resolve().parents[1] / ".venv"
    if Path(sys.prefix).resolve() != expected or sys.prefix == sys.base_prefix:
        raise RuntimeError(f"Run this command with {expected / 'Scripts' / 'python.exe'}.")
    for package in ("Pillow", "pillow-heif", "numpy", "torch", "torchvision", "onnx"):
        print(f"{package} {version(package)}")
    import torch
    import torchvision
    if (torch.__version__, torchvision.__version__, torch.version.cuda) != (
            "2.9.1+cu128", "0.24.1+cu128", "12.8"):
        raise RuntimeError("The installed builds differ from the requested cu128 configuration.")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch could not access the NVIDIA GPU.")
    device = torch.cuda.get_device_properties(0)
    print(f"{device.name}, {device.total_memory / 2**30:.2f} GiB, CUDA {torch.version.cuda}")
    with torch.inference_mode():
        matrix = torch.tensor([[1, 2], [3, 4]], device="cuda", dtype=torch.float32)
        product = matrix @ matrix
        torch.cuda.synchronize()
        result = product.cpu().tolist()
    if result != [[7.0, 10.0], [15.0, 22.0]]:
        raise RuntimeError(f"Unexpected GPU matrix product {result}.")
    print(f"GPU calculation passed on {product.device}: {result}")


if __name__ == "__main__":
    main()
