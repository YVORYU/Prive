# PrivSteg

**隐私保护的深度图像隐写。** PrivSteg 在图像中嵌入 30 位二进制消息，同时让编码图像在 CLIP 与
DINOv2 特征空间中偏离载体图像，使基于内容的图像检索（CBIR）无法把已发布图像关联回原始照片。

论文：*PrivSteg: Feature-Space Evasion for Deep Image Steganography against Content-Based Image
Retrieval*（Signal Processing: Image Communication）。

## 方法要点

- **双残差编码器** —— 消息头（`msg_head`）与隐私头（`prv_head`）分别产生受预算约束的残差，
  消息嵌入与隐私逃逸不再争抢同一容量预算。
- **独立隐私支路** —— `prv_trunk` 用空洞卷积（膨胀率 1/3/9/27，感受野 81×81）直接从载体图像
  提取特征，绕开仅为消息目标训练、且在 Phase 2 全程冻结的共享主干。
- **低通 + 纹理感知残差** —— 隐私残差先约束在 96×96 场再双三次上采样（结构性消除高频条纹），
  并按逐图分位数归一化的纹理掩码加权。
- **逃逸 + 定向重定向** —— CLIP 与 DINOv2 特征空间的二次 Hinge 逃逸，配合 memory bank
  难负样本重定向，避免逃逸图像落向另一张敏感图像附近。
- **两阶段训练** —— Phase 1 学习消息嵌入与信道鲁棒性；Phase 2（Sprint → Balance → Refine）
  加入隐私目标，并通过内环蒸馏把逐图逃逸方向蒸进单次前向。
- **发布期精修** —— 评估流程可在 100% 比特准确率门控下逐图优化 96×96 残差场，并执行门控
  低频色度投影。

## 仓库结构

```
PrivSteg/
├── config.py                 # 超参数、损失权重与调度
├── train.py                  # 训练入口（new / continue）
├── trainer.py                # 训练器：冻结、蒸馏、恢复、特征记忆库
├── noise_argparser.py        # 噪声层字符串解析
├── requirements.txt          # Python 依赖（训练 + 评估）
├── models/
│   ├── encoder.py            # 双残差编码器（含 prv_trunk）
│   ├── decoder.py            # 消息解码器
│   ├── content_recognizer.py # 冻结的 CLIP 特征提取器
│   └── revision_baselines/   # 对比用的第三方 WAM / MaskMark 源码
├── losses/                   # SSIM 损失与 CLIP/DINOv2 逃逸-重定向损失
├── noise_layers/             # JPEG、缩放、量化、裁剪、Dropout 噪声层
├── data/                     # 数据集：递归读图 + 随机消息
└── val/                      # 论文口径评估与报告
    ├── paper_eval.py         # 评估主入口
    ├── paper_protocol.json   # 协议默认值（模型、信道、精修）
    └── README.md             # 评估协议细节
```

## 安装

需要 Python ≥ 3.8、PyTorch ≥ 2.0。

```bash
git clone git@github.com:YVORYU/Prive.git PrivSteg
cd PrivSteg
pip install -r requirements.txt
```

`requirements.txt` 覆盖训练与评估（`val/requirements.txt` 是评估部分的子集）。CLIP 未发布在
PyPI，需从源码安装：

```bash
pip install git+https://github.com/openai/CLIP.git
```

DINOv2 ViT-S/14 权重默认放在 `models/dinov2_vits14_pretrain.pth`；缺失时训练会告警并回退到
随机初始化，正式实验请下载 Meta 官方权重。训练好的 checkpoint 不入库，见
[releases](https://github.com/YVORYU/Prive/releases)。

## 数据

数据集根目录下按子目录递归读取图像：

```
dataset/
├── train/    # 训练图像
└── val/      # 验证图像
```

支持 `.png`、`.jpg`、`.jpeg`、`.bmp`。论文使用 MS COCO 与 CelebA，需从原始来源自行下载。

## 训练

```bash
# 从零训练（默认即深逃逸配方）
python train.py new --data-dir ./dataset --name my_experiment

# 从已有 checkpoint 热启动（仅加载权重，训练计划以本次命令行为准）
python train.py new --data-dir ./dataset --name warm \
  --continue-from-folder ./experiments/my_experiment

# 断点续训（沿用绝对轮次）
python train.py continue --folder ./experiments/my_experiment

# CPU 冒烟测试
python train.py new --data-dir ./dataset --name smoke \
  --epochs-phase1 1 --epochs-phase2 0 --batch-size 1 --num-workers 0
```

常用参数：`--size 256`、`--message 30`、`--epochs-phase1 150`、`--epochs-phase2 100`、
`--sprint-epochs 40`、`--refine-epochs 30`、`--prv-budget 0.08`、`--privacy-margin-end 0.50`、
`--distill-steps 10`、`--noise "jpeg+resize(0.8,1.2)+quant"`。

训练输出到 `experiments/<name>/`：

```
config.json、train.log、checkpoints/（最新、最佳、定期快照）、tensorboard/
```

Phase 2 最佳 checkpoint 在比特准确率 ≥ 0.90 的约束下最小化 `clip_sim + dino_sim`。

## 评估

```bash
# 完整论文口径评估（必须使用新的输出目录）
python -B val/paper_eval.py -c other/checkpoint_best.pth --device cuda -o results/run_01

# 只预览协议与组合，不加载模型
python -B val/paper_eval.py --dry-run

# 从已有结果重新生成报告
python -B val/paper_eval.py --report-only -o results/run_01
```

默认协议为 1000 个测试查询对 1000 张图库、30 个独立消息位、四个检索骨干（CLIP、DINOv2、
ResNet-50、ViT-B/16），阶段包括 `encode`、`trustmark`、`wam`、`maskmark`、`retrieval`、
`channels`、`ablations`、`report`。可用 `--stages`、`--systems`、`--skip-reviewer-suite`、
`--num-images` 缩减。每个 checkpoint 使用独立新目录。信道、精修与统计细节见
[`val/README.md`](val/README.md)。

## 关键配置

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `image_size` | 256 | 图像尺寸 |
| `message_length` | 30 | 嵌入消息位数 |
| `msg_budget` / `prv_budget` | 0.04 / 0.08 | 残差幅值预算 |
| `prv_lowres_size` | 96 | 隐私残差的低分辨率约束尺寸 |
| `privacy_margin_end` | 0.50 | CLIP 逃逸 margin 终值 |
| `dino_escape_margin_end` | 0.20 | DINOv2 逃逸 margin 终值 |
| `phase2_sprint_epochs` / `phase2_refine_epochs` | 40 / 30 | Phase 2 各段轮数 |
| `distill_inner_steps` / `distill_weight` | 10 / 25.0 | 内环蒸馏 |
| `noise_config` | `jpeg+resize(0.8,1.2)+quant` | 训练信道模拟 |

## 适用范围

逃逸能力针对两个冻结的白盒编码器（CLIP ViT-B/32 与 DINOv2 ViT-S/14）标定，不构成对任意检索
骨干的保证。对抗性隐写分析不在本次发布范围内。
