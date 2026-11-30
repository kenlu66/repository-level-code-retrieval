$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Test-Path ".venv/Scripts/python.exe")) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Install Python 3.12 first." }
}
$py = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
& $py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch install failed." }
& $py -m pip install -r requirements-codebert-neural.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency install failed." }
& $py -c "import torch, transformers; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0), transformers.__version__)"
if ($LASTEXITCODE -ne 0) { throw "CUDA check failed. Check NVIDIA driver." }
