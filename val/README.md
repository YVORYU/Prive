# val：主验证与免训练审稿补充

唯一入口为 `val/paper_eval.py`，协议版本 `val-reviewer-v10`。
已移除数据审计阶段，不读取训练集、不计算跨集合重复，也不依赖训练配置JSON。
输出目录不受 `val/` 限制。缺少官方验证模型时按需下载，不自动安装Python依赖，不启动训练。
旧协议结果只读保留，新版本必须使用新输出目录，不能将历史记录改标为v10。

**所有checkpoint统一使用CLIP主导、DINO辅助的精修与论文解码门控。**
按作者最新要求，DINO margin随CLIP同步，默认均为.60，DINO权重仍为.5。
候选选优、早停、色度投影保留完美干净解码条件；只输出各骨干独立结果，
不计算或记录联合逃逸。DINO边界由论文的.20改为.60，属于明确的返修设置调整。

## 运行

在项目根目录执行：

```powershell
python -B val/paper_eval.py --checkpoint "标准模型/checkpoint_best.pth" --device cuda -o results/standard_full
```

默认1000测试查询／1000原图图库、30独立消息位、四检索骨干、12个发布条件。
测试／验证目录可用 `--cover-dir`、`--validation-dir` 指定。
标准模型运行一次完整流程；无蒸馏、5步蒸馏、CLIP重定向0.80／0.88分别使用：

```powershell
python -B val/paper_eval.py --checkpoint "变体模型/checkpoint_best.pth" --systems privsteg --stages encode,retrieval,report --skip-reviewer-suite --device cuda -o results/variant_clean
```

每个checkpoint必须使用独立新目录。缩减实验的整体 `complete=false` 表示未跑信道等阶段；
检查 `publication_complete`、各骨干检索记录及 `status.json`，不要冒充完整主验证。
五模型使用相同图片、消息、图库和发布优化设置；跨checkpoint统计需要另行按图像配对汇总，
当前报告只自动比较同一运行内的条件。失败解码不筛掉。

```powershell
python -B val/paper_eval.py --dry-run
python -B val/paper_eval.py --report-only -o results/standard_full
```

`--dry-run`只展示协议、组合数，不下载／加载模型；`--report-only`只读取已有结果。
同一协议可按阶段续跑；改变代码、模型、数据或科学设置必须另用新目录。
`.running`防并发写；处理残留锁前必须确认没有对应运行进程。

## 八个阶段

| 阶段 | 内容 |
|---|---|
| encode | PrivSteg direct／论文CLIP主导精修，PNG保存后重载评估 |
| trustmark | TrustMark Q direct／matched PGD／free PGD |
| wam | WAM-COCO，同上 |
| maskmark | MaskMark-D/32，同上 |
| retrieval | CLIP、DINO、ResNet-50、ViT-B/16分别排名和逃逸统计 |
| channels | 默认4种信道，各自解码、质量、四骨干排名 |
| ablations | 固定checkpoint，验证集上的18个去重条件 |
| report | 配对统计、成本、协议差异、CSV与Markdown/HTML报告 |

运行时不生成英文逐条回复稿；手工回应方案见 [REVIEWER_RESPONSE_PLAN.md](REVIEWER_RESPONSE_PLAN.md)。
数据集直接采用作者已有说明：COCO＋CelebA，train为7000＋3000，
validation/test各700＋300，从来源训练池以seed42顺序随机划分并排除此前已选图片。
原稿ImageNet为误写。不要求新增来源材料；本流程不再执行数据集审计。

## 信道：只保留足够回答R3.6的4个默认条件

| 名称 | 参数／目的 |
|---|---|
| jpeg | 与训练裸`jpeg`完全相同的`JpegCompression`噪声层；DCT截断近似，不是真实JPEG Q75 |
| resize | 随机尺度[0.8,1.2)，bilinear缩放后恢复256×256；align_corners=False，antialias=False |
| quant | 动态min/max映射到[0,255]，10项Fourier rounding，再映射回原范围 |
| resize_dct | 0.8倍缩放→恢复原尺寸→DCT近似，测试连续变换；不是实际JPEG压缩 |

默认随机resize每图8次，确定性jpeg／quant各计算一次、组合一次，`channel_seed=43`。
确定性变换重复8次与一次的图内均值相同，不伪造8个独立样本；
`channel_config.*`同时记录请求次数、实际计算次数和等价说明。
独立条件均从同一发布PNG出发；
只有显式组合才串行。随机resize的参数跨方法配对并逐trial保存。
`jpeg+resize(0.8,1.2)+quant`在此表示三项**分别评测**，不是随机选一或三项串行。
按照作者最终确认，JPEG单项指训练中裸`jpeg`对应的噪声，不是真实压缩Q75。
其实现为`noise_layers.jpeg_compression.JpegCompression`：
8×8 DCT、Y/U/V保留25/9/9系数后重建，没有标准JPEG质量因子。
组合沿用原先固定0.8倍缩放并恢复尺寸，再施加同一个噪声实现。
不再额外列一个重复的独立`dct`条件，也不默认测试实际JPEG编码／解码。
报告必须称为训练JPEG近似／模拟噪声，不能赋予Q75或真实JPEG压缩的含义。
真实JPEG操作仍可通过`jpeg50/jpeg75/jpeg90`显式选择，非默认流程。
细节见 [REVIEWER_CHANNEL_PROTOCOL.md](REVIEWER_CHANNEL_PROTOCOL.md)。
主实验默认产生132000个实际图像—条件—信道trial、528000行四骨干信道CSV；
骨干重复行不是额外独立图像。先图内trial平均，再跨图统计。
分信道均值不是旧论文“随机三选一、共8次”的混合均值，不可直接混用。

## ablations：18个条件，不是重跑18遍完整验证

| 类别 | 新增去重条件 |
|---|---:|
| message_only／learned_direct／learned_refined／zero_refined | 4 |
| 五项参数各三个值，默认点共享，每项只新增两个 | 10 |
| 零／学习初始化各30／60／150步；150步与默认条件共享 | 4 |
| **总计** | **18，其中16个需优化，2个仅前向** |

每个条件只做固定验证集100查询／1000图库、干净PNG、CLIP＋DINO排名、
解码、PSNR/SSIM/色差和成本。**不重跑外部SOTA、信道、迁移骨干，不训练模型。**
因此默认是1800个图像—条件输出，其中1600个精修任务，而不是18遍完整的1000图主验证。
每个需优化的条件从规定起点独立执行，不把150步轨迹直接当作独立30／60步实验。
相同条件已完成的图片支持断点复用，图库特征在该套件中缓存共享。

单因素值：

- 隐私预算：.04／.06／.08；
- CLIP／DINO margin同步：.40／.50／.60，DINO权重固定.5；
- 发布搜索场：48／96／128；
- 色差θ：2／4／6；
- 掩码下限：.05／.15／.30。

这属于发布期敏感性，不是训练参数扫描。message_only／零初始化也不是独立训练的单残差模型。
额外的0／5／10教师步数、0.80／0.85／0.88重定向目标来自作者分别训练的checkpoint，
不由这个套件生成。可通过 `--ablation-queries`、`--ablation-gallery-size`、
`--ablation-steps`显式缩小套件，使用新输出目录。

## 模型设置与下载

不再提供训练配置路径参数，也不会寻找或检查训练目录的 `config.json`。
加载编码器所需的非权重设置在 `paper_protocol.json` 的 `model` 中明确配置，
默认256px、30bit、消息预算.04、原生隐私预算.08、字段96、既定噪声配置。
`model.noise_config`只控制精修损失中的噪声，沿用原配方；
其中`jpeg`与当前信道评测的`jpeg`使用相同`JpegCompression`噪声实现。
不修改任何已训练权重；所有模型使用相同发布精修和论文解码门控，但DINO边界按最新要求与CLIP一致。
该精修配置中的`+`仍表示随机选一，与上面的三项分别评测应明确区分。
这不是训练配方核验。五模型按同一推理协议比较；若这些非权重设置实际不同，应显式修改评估配置。
编码器／解码器仍strict加载，不跳过参数，不随机初始化缺失权重。

- PrivSteg checkpoint：作者自行提供，不能下载替代。
- CLIP ViT-B/32：缺少时从官方URL下载并校验URL内的SHA256。
- DINOv2 ViT-S/14：缺少时下载Meta官方权重，加载后记录SHA256。
- ResNet-50／ViT-B/16：缺少时下载torchvision官方IMAGENET1K_V1，校验哈希前缀。
- TrustMark Q：使用官方包下载逻辑，复核官方校验值与权重。
- WAM／MaskMark：首次实际使用时准备官方源码／权重，复用有效manifest并保存来源、版本和哈希。

已有损坏文件不会静默换成随机模型；下载失败会明确报错。第三方资产目录有不明文件或
不完整下载时不自动删除，按错误提示使用新空目录。只运行PrivSteg干净对照不会下载外部SOTA资产。
网络连通性、上游服务可用性和相应许可仍由实际环境决定。
所需Python依赖见 `val/requirements.txt`；安装前人工审查，不在运行时自动安装。

## 科学协议与产物

PrivSteg：CLIP主导的加权escape损失，margin .60/.60、CLIP/DINO权重1/.5，
最多150步、lr .1、预算.08；message/privacy/visual/色差权重20/12/15/200、θ4。
在完美干净解码的有限候选中选CLIP相似度最低者；没有可行候选时保留有限终态并如实报告。
CLIP sim≤.405且完美解码才早停；色度投影要求完美解码且CLIP sim≤.40。
候选利用每次已计算的前向结果选优，日志间隔不跳过候选。
外部模型：纯CLIP cosine、全分辨率零delta、Adam lr .05、最多150步；
matched新增delta cap .08／free无cap；原生完美解码候选选优，不足则direct回退。
TrustMark保留BCH_5：30独立位＋31固定零数据位，100网络位；WAM/MaskMark为30＋2／32位。
这不是等原生包长度、等ECC、等优化器或等总失真的比较。

逃逸按每个骨干分别判定：对应原图rank>1。没有跨骨干交集、联合成功率或联合目标统计。
ResNet/ViT只测迁移，不能由分别的逃逸率推断同时保护能力。
这保留论文的精修形式与解码门控，但不是历史结果逐值复现：DINO边界已与CLIP同步，检索扩展为1000／1000，
TrustMark信息载荷改为30独立位，信道改为分项统计并增加组合，新消融只扩展训练变体。
主产物为 `comparison.csv`、`details.csv`、`retrieval_details.csv`、`summary.json`、
`cost_comparison.csv`、`environment.json`、`report.md/html`。
信道参数见 `channel_config.*`、`channel_protocol.md`，分项结果见 `channel_trials.csv`。
附属实验见 `supplement/comparison.csv`、`summary.json`、`report.md`、`tradeoffs.png`。
