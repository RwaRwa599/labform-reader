import subprocess, sys

gpu = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(sys.version)
print(gpu.stdout or gpu.stderr)
if gpu.returncode != 0:
    raise SystemExit(
        "Needs a GPU. Runtime → Change runtime type → T4 GPU, "
        "then Runtime → Restart session, then run this cell again."
    )

!python3 -m pip install -U "protobuf>=6.31.1"
!python3 -m pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
!python3 -m pip install -U "paddleocr[doc-parser]>=3.4.0" opencv-python-headless
!python3 -m pip install -U "nvidia-nccl-cu12>=2.23"
!python3 -m pip install -U torch --index-url https://download.pytorch.org/whl/cu126
!python3 -m pip install "transformers==4.51.3" accelerate bitsandbytes timm einops sentencepiece qwen-vl-utils torchvision pillow
!python3 -m pip install -U "protobuf>=6.31.1"
print("install done")
import transformers, google.protobuf
print("transformers", transformers.__version__, "protobuf", google.protobuf.__version__)
