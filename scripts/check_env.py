"""Print the training environment: Python, PyTorch, CUDA and GPU.

Run this first on any new machine (laptop, Colab) so results can be tied to
the hardware that produced them.
"""

import platform
import sys

import torch
import torchvision


def main() -> int:
    print(f"python       {sys.version.split()[0]} ({platform.system()})")
    print(f"torch        {torch.__version__}")
    print(f"torchvision  {torchvision.__version__}")
    print(f"cuda build   {torch.version.cuda}")
    print(f"cuda avail   {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("No CUDA device: training will run on CPU (fine for tests, too slow to train).")
        return 0

    props = torch.cuda.get_device_properties(0)
    print(f"gpu          {props.name}, {props.total_memory / 1024**3:.1f} GB")
    print(f"bf16 support {torch.cuda.is_bf16_supported()}")

    # A tiny matmul under autocast proves the CUDA kernels actually run,
    # not just that the driver is visible.
    x = torch.randn(512, 512, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        y = x @ x
    torch.cuda.synchronize()
    print(f"autocast ok  dtype={y.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
