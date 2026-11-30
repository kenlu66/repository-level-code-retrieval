$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
if (!(Test-Path $py)) { throw "Run SETUP_CUDA.ps1 first." }
& $py -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "CUDA check failed." }
$cache = & $py -c "from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)"
if ($LASTEXITCODE -ne 0) { throw "Could not determine the Hugging Face cache directory." }
& $py scripts/download_codebert.py --cache-dir $cache
if ($LASTEXITCODE -ne 0) { throw "CodeBERT download/cache check failed." }
$out = "data/processed/codebert/shared_random_" + (Get-Date -Format "yyyyMMdd_HHmmss")
& $py scripts/train_codebert.py --train-pairs shared_50train_25dev/train/random.jsonl --strategy random --dev-instances shared_50train_25dev/dev/instances.jsonl --output-dir $out --cache-dir $cache --seed 42 --device cuda --precision fp32 --batch-size 1 --accumulation-steps 4 --learning-rate 2e-5 --updates 164 --eval-every 82
if ($LASTEXITCODE -ne 0) { throw "Training failed. Check the output above." }
Write-Host "Results: $out"
