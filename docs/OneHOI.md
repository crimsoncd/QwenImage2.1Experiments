# OneHOI 风格的关系条件图层生成

依据用户提供的 OneHOI v1（arXiv:2604.14062，§3.1–3.4、§4.1、附录 A）。这是对 Qwen-Image-2.1 的适配，不是 Flux.1 Kontext 原论文权重或训练结果复现。

## 架构

输入：已有场景 stepNN.png、目标图层提示词、当前 case 的完整 layout_relation.json。输出：同画布上的单个 RGBA 图层。GT 只用于 VAE 编码后的 Flow Matching 监督；不会读取其他图层 GT 作为关系条件。

1. **结构化关系**：每条有向边构成 `<source, relation, destination>`。source/object/relation 使用独立 Qwen3-VL 文本序列（替代 T5），每个角色默认最多 32 token。未参与边的节点贡献 object-only 序列。保留显式双向边，不推断逆关系；背景和未来图层也可作为计划条件。
2. **RelationEncoder**：文本特征 LayerNorm，与 64 维可学习 role、64 维固定正弦 instance、256 维 bbox Fourier 特征拼接，经过 512 维瓶颈 MLP，再以零初始化 tanh gate 残差注入。坐标缺失模式将 bbox 特征清零。
3. **Action Grounding**：主体和客体分别定位到自己的框，关系 token 定位到两个框的精确并集，不能用包围两者的大矩形代替。关系 token 的 Fourier box 使用最小包围框，注意力使用精确并集。
4. **Structured Attention**：同一实例中 S↔R、O↔R 和各角色内部连通；S↔O、跨实例、全局文本↔关系序列直接连接均禁止。图像↔关系序列双向按区域连通。旧文本/参考图/目标图之间保留 Qwen 原来的 block-causal 连接，而不是改成 Flux 全局双向连接。
5. **Relation RoPE**：同一实例所有角色共享 `(0, T+n, T+n)`，T 为所有图像潜空间网格尺寸的最大值。Qwen 原始图像位置编码不变。关系序列在每一 DiT block 中参与计算，输出前去掉关系 token。
6. **训练**：冻结 VAE/Qwen3-VL；DiT 使用 rank 64 LoRA，RelationEncoder 从头训练，标准 scheduler-weighted latent Flow Matching MSE。默认 layout dropout=.25、关系转 object-only=.25、prompt dropout=.30；object 标签始终保留，不会产生全空条件。参考场景始终保留，未混合训练无参考图的生成任务。

关系 token 会读取当前 noisy target，因此不能跨去噪步缓存它或已经受其影响的前缀。关系模式自动关闭 KV cache，并使用 dense SDPA 布尔 mask；暂不提供 FlexAttention 加速。mask 内存为 O(sequence²)，超过 16384 token 明确报错。建议先从 512 画布开始。并未加入额外的关系分类或像素 alpha loss；透明度通过原始四通道 VAE 的潜空间训练学习，真实效果需验证。

## 数据约定

```text
dataset/
  metadata.json
  0002/
    layout_relation.json
    step00.png ... step04.png
    gt01.png   ... gt05.png
```

兼容上传的 `image / prompt / edit_image` JSON 数组。默认 `gtNN.png` 对应 `layout.order == NN`；自定义命名用整数 `target_order` 明确指定。该映射根据样例推定，若预处理跳过了某些 order，请显式提供 target_order，不能按行号关联。每条记录可用 `relation_path` 指向另一关系文件。每个 case 必须有自己的关系文件，上传的港口示例不能广播到全部 case。

bbox 默认按 0–1000 标注归一化，可用 `--bbox-scale` 修改（假定 x/y 同一尺度）。输入和 GT 必须为相同完整画布，GT 必须显式带 alpha。loader 同步缩放到 32 对齐，不中心裁剪，因此归一化框仍有效。`previous_order_mask` 仅表示顺序，不能当作遮挡可见性标签。`--old-root` 做绝对路径前缀迁移；前缀不匹配会报错，不静默猜路径。

训练/验证必须按 case 分组划分，避免同一场景不同步骤泄漏到验证集。当前训练器只读取你指定的训练 metadata，不自动拆分。

## 安装、检查和训练

在仓库根目录使用具备 CUDA 的 PyTorch 环境，安装与该 PyTorch 兼容的 torchvision（Qwen3-VL 图像 processor 需要），再安装：

```bash
pip install -r requirements-onehoi.txt
python train_onehoi.py \
  --model-dir /models/Qwen-Image-2.1 \
  --metadata /data/dataset/metadata.json --data-root /data/dataset \
  --old-root /remote-home/Zhangkaile/dev/Normal2/QwenImage2.1DatasetPrepare/datasets/1011-PreliminaryTest \
  --output-dir outputs/onehoi --preflight
```

preflight 遍历全部关系、输入图片和 GT，不加载模型；失败时先修正数据。正式训练去掉 `--preflight`：

```bash
accelerate launch train_onehoi.py \
  --model-dir /models/Qwen-Image-2.1 \
  --metadata /data/dataset/metadata.json --data-root /data/dataset \
  --old-root /remote-home/Zhangkaile/dev/Normal2/QwenImage2.1DatasetPrepare/datasets/1011-PreliminaryTest \
  --output-dir outputs/onehoi --epochs 5 --rank 64 \
  --max-pixels 262144 --gradient-accumulation-steps 4
```

每卡 microbatch=1，有效 batch 为卡数×梯度累积步数；max-steps 按优化器更新计数。默认 bf16，CPU 单元测试用 fp32。每轮保存 `step-N/adapter.safetensors`（LoRA + relation encoder）、配置和 Accelerate state。到达 max-steps 也保存。可用 `--resume outputs/onehoi/step-N/state` 恢复完整 epoch 边界的状态；中途截断 epoch 的 checkpoint 可推理，但恢复训练会明确报错，避免默默跳过该轮剩余数据。多卡、断点恢复尚未在实际 GPU 验证。

## 推理

不需要 GT，只需带目标框的已有场景和关系标注：

```bash
python inference_onehoi.py \
  --model-dir /models/Qwen-Image-2.1 \
  --checkpoint outputs/onehoi/step-1000 \
  --reference /data/dataset/0002/step02.png \
  --relations /data/dataset/0002/layout_relation.json --target-order 3 \
  --prompt 'Generate only the cargo ship with containers as a transparent RGBA layer, matching the reference scene.' \
  --width 512 --height 512 --output outputs/ship.png
```

推理必须加载完整 adapter（同时包括关系编码器和 LoRA），不能只用旧 CLI 的 `--lora` 融合。生成结果是独立图层，未自动叠加；需要根据 case 的真实叠放顺序合成，不能将 behind/in_front 当作同义的简单追加。当前实现接受 bbox 标注，不实现论文任意形状 mask 的输入接口。

## 验证范围

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

CPU 测试覆盖路径迁移、case 隔离、RGBA 保留、非法关系、精确并集、注意力拓扑、实例 RoPE、小型真实 DiT 前反向/梯度检查点、真实 Flow Matching 路径（图像/文本编码用轻量替身）、LoRA 更新及 adapter 保存加载。未提供训练图像/权重，环境也没有 CUDA；测试不代表完整 Qwen 模型已训练成功或关系生成质量已提升。后续应在按 case 隔离的验证集比较原模型与本适配的目标框 IoU、alpha 边缘质量、关系一致性和合成后遮挡效果。
