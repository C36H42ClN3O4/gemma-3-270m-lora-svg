# Gemma 3 270M SVG Logo LoRA 实验报告

## 1. 任务理解

使用 Gemma 3 270M，根据详细文字提示生成完整、可渲染的 SVG Logo。通过 LoRA SFT 学习 assistant SVG，并用可程序化 `reward.py` 作为验证集代理指标，比较基座与微调模型。

## 2. 数据集说明

| 分割 | 数量 | 用途 |
|---|---:|---|
| train.jsonl | 219 | LoRA SFT |
| valid.jsonl | 17 | 调参与自评 |
| test.jsonl | 不提供 | 老师私有 |

assistant SVG 字符长度：train 419–5348，valid 934–3758。全对话 token 长度最大约 3535，`max_length=4096` 时训练样本跳过数为 0。

## 3. reward 设计

`student_kit/reward.py` 提供 `compute_reward` / `evaluate_svg`。奖励归一化到 `[0,1]`，硬门槛优先：无有效 SVG、无闭合标签、含 script/外链等直接低分或 0 分。不把损坏 SVG 自动修复后给高分。

## 4. reward 分项及设计理由

| 分项 | 权重 | 理由 |
|---|---:|---|
| validity | 0.25 | 必须是完整可解析 SVG |
| structure | 0.10 | 根元素与图元结构 |
| canvas | 0.10 | 256×256 viewBox 规范 |
| visibility | 0.15 | 至少有可见图元 |
| prompt_alignment | 0.15 | 形状关键词与标签对应 |
| color_alignment | 0.10 | 提示色与 fill/stroke 对齐 |
| safety | 0.10 | 拒绝脚本与外部资源 |
| anti_degeneracy | 0.05 | 惩罚重复刷量与极端长度 |

## 5. 模型与 LoRA 配置

- 基座：`google/gemma-3-270m-it`（本地 `./gemma3-270m`）
- LoRA rank=16, alpha=32, dropout=0.05
- target_modules：`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
- 可训练参数约 3.80M / 总参数约 272M（约 1.40%）
- 精度：bf16；gradient checkpointing；batch=1；grad_accum=8；lr=1e-4；epochs=4；seed=42

详见 `train_config.yaml`。

## 6. assistant-only loss 实现方式

使用 chat template 分别编码 `system+user`（带 generation prompt）与完整 messages。`labels` 中 prompt 段全部置为 `-100`，仅保留 assistant token；padding 对应 label 也为 `-100`。

## 7. 截断处理方式

`max_length=4096`。超过上限的样本跳过，不把半截 SVG 当训练目标。本次训练 `skipped_too_long=0`。

## 8. 训练实验记录

| Epoch | train_loss | val_loss |
|---:|---:|---:|
| 1 | 1.1375 | 0.8866 |
| 2 | 0.8137 | 0.7931 |
| 3 | 0.7500 | 0.7637 |
| 4 | 0.7252 | 0.7522 |

最终 adapter 取 validation loss 最低的 epoch 4，保存到 `./adapter`。

## 9. 基座与微调结果对比

验证集 17 条，生成参数：temperature=0，do_sample=false，max_new_tokens=2048，seed=42。

| 指标 | base | adapter | delta |
|---|---:|---:|---:|
| mean_reward | 0.145 | 0.500 | +0.356 |
| median_reward | 0.000 | 0.613 | — |
| valid_xml_rate | 0.176 | 0.706 | +0.529 |
| closing_svg_rate | 0.176 | 0.706 | +0.529 |
| visible_drawing_rate | 0.176 | 0.706 | +0.529 |

基座常输出截断/无效内容（14/17 截断，仅 3/17 成功提取 SVG）；LoRA 后 12/17 可提取完整 SVG，截断降至 5/17。

## 10. 成功案例

见 `outputs/examples/success_*`。例如 valid#1：基座 reward=0，适配器约 0.90（合法 viewBox、多种可见图元）；valid#8/#16 也从 0 提升到约 0.83。

## 11. 失败案例

见 `outputs/examples/fail_*`。典型问题：

- 仍缺少 `</svg>`（如 #9、#14），说明 `max_new_tokens=2048` 对部分复杂目标仍不足；
- 个别样本出现越界坐标或重复图元惩罚（如 #0）；
- 少数基座偶然高分的样本，适配器反而下降（如 #14）。

## 12. 是否出现过拟合或输出退化

验证 loss 持续下降至 epoch 4，未见明显上升。未见全体固定模板输出；主要失败仍是截断而非完全重复刷分。数据仅 219 条，仍有过拟合风险，但当前验证集代理指标整体显著提升。

## 13. 自定义 reward 与实际视觉质量是否一致

reward 能较好区分“能否解析/是否闭合/是否有可见图元”，与结构化质量一致。对复杂构图与审美细节覆盖有限：颜色/形状关键词匹配偏粗，不能替代老师侧视觉评审。部分截断输出 reward=0 是合理的。

## 14. 局限性

- 数据量小，复杂 logo 仍易截断；
- 8GB 显存限制了更大 batch / 更长生成；
- reward 是代理指标，不等于最终视觉分数；
- 未做 GRPO；未重新蒸馏数据。

## 15. 复现命令

```powershell
cd E:\work\1926\demo1
.\.venv\Scripts\Activate.ps1

# 依赖（已在本目录 .venv）
# pip install -r requirements.txt
# 模型：./gemma3-270m

pytest -q
python student_kit/train_peft.py --model-path ./gemma3-270m --gradient-checkpointing
python student_kit/eval_self.py --model-path ./gemma3-270m --output ./outputs/results_base.json --generations-path ./outputs/generated_base.jsonl
python student_kit/eval_self.py --model-path ./gemma3-270m --adapter-path ./adapter --output ./outputs/results_adapter.json --generations-path ./outputs/generated_adapter.jsonl
python student_kit/eval_self.py --compare --output ./results.json
```
