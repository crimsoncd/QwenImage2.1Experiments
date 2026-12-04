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

## 按测试集 case 逐层推理与可视化

`test_onehoi.py` 会读取与训练集相同结构的 metadata 和各 case 的关系 JSON，从每个文件夹的 **background.png** 开始，按目标 `order` 升序自回归生成。后续 reference 是此前**模型预测**叠加后的画布，不读取 metadata 中已有的 step 图，也不读取 GT 图像；metadata 的 `image` 路径仅用于识别 case 和目标编号，GT 文件可以不存在。若某些目标没有出现在 metadata 中，不会自行补造提示词或生成这些目标。

```bash
python test_onehoi.py \
  --model-dir /models/Qwen-Image-2.1 \
  --checkpoint outputs/onehoi/step-1000 \
  --metadata /data/test/metadata.json \
  --data-root /data/test \
  --output-dir outputs/onehoi_test \
  --width 512 --height 512 --steps 40 --seed 42
```

若 metadata 使用旧机器上的绝对路径，添加 `--old-root /旧机器上的测试集根目录`（对应新 `--data-root`）。可先加 `--preflight` 检查全部关系、prompt、背景和输出目录，无需加载模型权重；仍需 checkpoint 的 config.json 读取 bbox 尺度。`--case 0002` 可只测指定子文件夹，支持重复传入；嵌套文件夹用相对路径，如 `--case subset/0002`。模型和 adapter 仅加载一次。

每一步：

1. 在干净的累积画布副本上画当前 bbox 红框，作为这一层的 reference。
2. 使用 metadata 对应 prompt 和当前 case 的关系图生成完整画布 RGBA prediction。
3. 按归一化 bbox 转换的像素区域裁取 prediction，在同一位置 alpha 合成到画布。不会将完整 prediction 缩小进 bbox，也不会将红框叠加到结果；框外预测保存在原始 prediction 中但不参与合成。
4. 每个 case 完成后绘制横向步骤列、纵向 reference / prediction / canvas 三行的 visualization.png。透明区域在图中用白色显示，独立 PNG 保留真实 alpha。缩略图保持长宽比；`--cell-size` 控制可视化单元格大小，默认 320。

```text
outputs/onehoi_test/
  run_config.json
  0002/
    initial_canvas.png
    step01_reference.png
    step01_prediction.png   # 未裁切的模型输出
    step01_placed.png       # bbox 内有效 RGBA，其余透明
    step01_canvas.png       # 本步合成结果
    ...
    final.png
    steps.json             # 每步目标、bbox、像素 bbox、稳定随机种子、文件名
    visualization.png
```

background.png 会同步缩放到指定尺寸；归一化 bbox 不变。生成顺序以 `order` 为准，不按关系标签重新排序。每步种子由总 seed、case 相对路径和 order 稳定派生，单独选 case 不改变该 case 的种子（不同 GPU 的数值结果不保证逐位一致）。输出保留 case 的完整相对路径，避免不同子目录同名 case 冲突。已有非空 case 输出目录会报错，重新运行请换 output-dir，防止混入旧结果。

此脚本是生成与可视化工具，不自动计算定量指标。CPU 集成测试使用模拟预测器验证多 case、自回归反馈、顺序、bbox 合成和可视化；真实模型推理仍需要 CUDA、基础权重和训练后的完整 OneHOI adapter。

## 关系分支诊断（无需重新训练）

`diagnose_onehoi.py` 固定一个 case 的某一层，默认比较三组：

- `on`：原始完整关系。
- `objects_only`：等价于所有节点 `is_related=false`，保留物体名称、bbox、token 和对应注意力。
- `off`：`relation_condition=None`，完全旁路关系分支，但保留同一套训练后 LoRA。

该脚本不训练、不改权重、不做 bbox 裁切/合成，也不使用各组前几层的不同预测。默认使用 metadata 中该层的 edit_image 和 prompt；也可指定此前测试保存的 `step02_reference.png`，保证只研究生成人物这一步。参考图（包括已有红框）保持不变，不根据变体 JSON 重画。默认 cfg=1、无 KV cache、SDPA，与测试脚本一致。

```bash
python diagnose_onehoi.py \
  --model-dir /models/Qwen-Image-2.1 \
  --checkpoint outputs/onehoi/step-29820 \
  --metadata /data/test/metadata.json --data-root /data/test \
  --case 0002 --target-order 2 \
  --reference outputs/onehoi_test/0002/step02_reference.png \
  --relations /data/test/0002/layout_relation_original.json \
  --output-dir outputs/diagnose_case0002 \
  --width 512 --height 512 --steps 40 --seeds 42
```

将 case、checkpoint、reference 替换为实际值。`--relations` 应指向原始 watering/原始 bbox 的布局；如果 case 的默认 layout_relation.json 就是原版，可省略。不要用全 false 的布局作为 control，脚本会拒绝无边 control。支持 `--old-root` 迁移 metadata 绝对路径。GT 图像不需要存在。

可在同一次实验加入你已有的编辑版本：

```bash
  --variant-layout facing=/data/variants/facing.json \
  --variant-layout bbox_right=/data/variants/bbox_right.json
```

所有组使用相同 prompt、参考图、初始噪声和步数；变体仅改变结构化条件。可以用 `--prompt-file` 统一替换所有组的 prompt，另跑一次去除关系描述但保留目标身份的实验。不要把两次实验的不同 prompt 结果当作单因素对照。

脚本运行方式：先生成 on 的完整轨迹，并记录第 0、steps//2、steps-1 步的 latent；在这些**完全相同的 latent 和 timestep**上分别计算各组预测速度，并重复计算 on（`on_repeat`）作为数值重复性基线。之后，objects_only/off/变体分别从相同初始噪声生成自己的图层。默认需要三次完整图层生成外加少量探针计算；额外变体各增加一次生成。

输出：

- `inputs.json`：实际 prompt、解析后的 graph、变体、命令参数、训练配置、代码版本、运行精度环境。
- `reference_*.png`：所有组共用的实际参考图。
- `parameters.json`：关系编码器和 LoRA 参数 dtype、RMS、最大值、零值比例、非有限数统计，gate 和 tanh(gate)。默认没有初始化快照，不能仅凭这些数值证明训练期间发生了更新。
- `conditions.json`：每组实际 token 数、roles、instances、boxes、regions、文本特征 SHA256、编码器残差强度和投影后特征强度；可以检查改动是否确实改变了编码输入。
- `seed-42/on.png`、`objects_only.png`、`off.png` 等：未裁切 RGBA 输出。
- `seed-42/comparison.png`：各组预测与对白底图像的绝对差值图（固定放大 4 倍）。
- `seed-42/metrics.json`、`summary.json`：同 latent 的速度差异（全图和 control 目标 bbox），各图层 alpha/预乘 RGB/白底 RGB 的 MAE。初始噪声和 prompt 特征也记录 SHA256。

如有早期 checkpoint，添加 `--compare-checkpoint outputs/onehoi/step-2982` 会逐参数报告两个 checkpoint 的实际差异。应使用同架构、同训练任务的 checkpoint；它是“早期到晚期的更新”，不等于相对随机初始化的变化。不读取巨大的 optimizer state，也不猜测原始随机初始化。

**请回传** `inputs.json`、`parameters.json`、`conditions.json`、`summary.json` 和 `seed-*/comparison.png`。先以单个 seed 跑通；需要确认稳定性时用 `--seeds 42 123 456`。

解释结果时先对照各 probe 的 `on_repeat`：off 也近乎无变化提示分支影响弱；off 有影响但 objects_only 与 on 接近，提示关系标签贡献弱于物体条件；速度有变化但交互不正确，提示语义/空间控制尚未学好。没有通用数值阈值能据此认定“学会关系”。gate 只控制编码器残差，不控制 token、mask、RoPE 的整条路径。这里也没有通过修改 BF16 精度来干预 checkpoint，避免混入新的实验变量。
