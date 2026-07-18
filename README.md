# Gemma 3 270M SVG Logo LoRA

使用 Transformers + PEFT 对 Gemma 3 270M 做 LoRA SFT，根据详细文字提示生成 SVG Logo，并用自定义 `reward.py` 在验证集上对比基座与微调模型。

## 环境（全部在本目录）

```powershell
cd E:\work\1926\demo1
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
# 若 torch 未带 CUDA，按本机 CUDA 另行安装官方 wheel
```

模型权重下载到 `./gemma3-270m`（已 gitignore）：

```powershell
python -c "from modelscope import snapshot_download; snapshot_download('google/gemma-3-270m-it', local_dir='./gemma3-270m')"
```

## 常用命令

```powershell
# 数据检查
python student_kit/inspect_data.py --train-path train.jsonl --valid-path valid.jsonl --model-path ./gemma3-270m

# 单元测试
pytest -q

# 正式训练
python student_kit/train_peft.py --model-path ./gemma3-270m --gradient-checkpointing

# 评测基座 / 适配器
python student_kit/eval_self.py --model-path ./gemma3-270m --output ./outputs/results_base.json --generations-path ./outputs/generated_base.jsonl
python student_kit/eval_self.py --model-path ./gemma3-270m --adapter-path ./adapter --output ./outputs/results_adapter.json --generations-path ./outputs/generated_adapter.jsonl
python student_kit/eval_self.py --compare --output ./results.json
```

## 目录说明

- `reward.py` / `student_kit/`：奖励与训练评测脚本
- `adapter/`：最终 LoRA 适配器
- `train_config.yaml`：真实训练配置
- `results.json` / `report.md`：验证集自评与报告
