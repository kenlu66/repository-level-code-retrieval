# Hard Negative 训练包（Windows / RTX 3070 Laptop）

本包保留 experiment2-milestone 原始代码和全部三组共享数据。未修改模型、负采样或评估逻辑。新增两个 PowerShell 脚本。数据包声明目标 commit 为 1abfbcb6d7a1e5db254f61e391c19265d27560a9；原 ZIP 无 Git 元数据，无法独立验证 commit。

## 运行步骤
1. 安装 Python 3.12（含 Windows py launcher），更新 NVIDIA 驱动。插电运行。
2. 解压本 ZIP，在 cs7643-hard-ready 文件夹中打开 PowerShell。
3. 执行 `powershell -ExecutionPolicy Bypass -File .\SETUP_CUDA.ps1`。
4. 执行 `powershell -ExecutionPolicy Bypass -File .\RUN_HARD.ps1`。

首次安装依赖及下载 CodeBERT 权重需要联网；`RUN_HARD.ps1` 会先把固定版本的模型下载/复用到 Hugging Face 默认缓存，再从同一缓存训练，避免缓存目录不一致。不需要重新下载 SWE-bench 或历史仓库。CUDA wheel 选用 PyTorch 2.8.0 cu126。若环境安装或 CUDA 检查失败，先解决报错再运行训练。

## 统一实验设置
40 train issues / 328 pairs；25 dev issues；seed 42；lr 2e-5；batch 1；accumulation 4；164 updates；每 82 updates 评估；CUDA FP32（当前 RTX 3070 运行 FP16 时出现非有限梯度，因此改用 FP32）。记录设备和精度，与组员统一；比较不同训练策略时应使用相同精度。原始数据包 README 和 manifest 均保留。

## 结果
输出至 data/processed/codebert/shared_hard_<时间戳>/，包括 report.json、training.jsonl、best/。将结果与组员共享；当前只有 Dev，并非独立 Test。重复运行会生成新目录，避免覆盖。未提供已下载模型权重或训练 checkpoint。

## 验证范围
已检查压缩包、数据行数、训练 CLI 与脚本参数。未在 Windows/RTX 3070 上安装依赖或运行训练，不能保证首次运行无环境问题。
