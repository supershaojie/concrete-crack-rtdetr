# LCBR B4 EfficientViT-M0 复现与验收

## 模型与对照范围

实验 ID 为 `lcbr_b4_efficientvit_m0_v1_e200_b16_seed42`，分支为 `exp-lcbr-kd-efficientvit-m0-v1`。母版为 C19 + LIF-Down v1，BASE 为 `a0459d6a652cb702699087c88fa39a3e4c4087ec`，Tree 为 `f0733a0224d6412fef8c33b42871d2035f9eb5a1`。单类 0 表示 crack。全程纯监督，无教师、蒸馏、外部初始化权重或额外特征融合。

依据 Liu 等人的 [CVPR 2023 EfficientViT](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_EfficientViT_Memory_Efficient_Vision_Transformer_With_Cascaded_Group_Attention_CVPR_2023_paper.pdf)，采用 [Microsoft/Cream 检测版 M0](https://github.com/microsoft/Cream/blob/4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9/EfficientViT/downstream/efficientvit.py#L444-L452)。固定提交 `4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9` 的文件原始字节 SHA256 实核为 `27a8f435f43f5e48c4ebb2d4e518b25da4199a84b0a211f6e4472a7a19d05935`。源码署名 Copyright (c) 2022 Microsoft，作者 Xinyu Liu，[许可证为 MIT](https://github.com/microsoft/Cream/blob/4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9/LICENSE)。检测版的 Q 深度卷积核是 **7、5、3、3**，[分类版 M0](https://github.com/microsoft/Cream/blob/4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9/EfficientViT/classification/model/build.py#L10-L18) 和下游类默认值都是四个 5。采用仓库内独立 PyTorch 类，无需 MMCV、MMDetection 或预训练下载。

- 宽度 1.0×，Stem 四层 3×3 Conv-BN，前三层接 ReLU。仅将第四层步长从 2 改为 1，得到 2/2/2/1。640 输入依次为 8×320²、16×160²、32×80²、64×80²。两次过渡分别在 64→128 和 128→192 之间执行，每次保留前后各一组残差 DW 和 FFN。中间 PatchMerging 包含 4 倍扩张、逐通道步长 2 卷积、SE 和投影，SE 各为 256→64→256、512→128→512。
- 三阶段主块数 1/2/3，每块五次残差按 DW、FFN、窗口 CGA、DW、FFN 执行。取主块结束处的 64/128/192 通道输出，后续过渡不会原地覆盖。三处投影仅调整原卷积核的输入宽度。特征步长 8/16/32。
- CGA 每头 Q、K 维度 16，V 为通道数的四分之一。后一头先加上一头输出。逐头求 QᵀK / 4 加偏置的 softmax，计算 VAᵀ 后拼接并投影。每块独立维护 4×49 可训练参数，按 7×行差绝对值 + 列差绝对值即时查表，持久 Long 索引为 49×49，不保留跨调用的偏置缓存。底部、右侧补零到 7 的倍数，逆分窗后裁剪，不加掩码。每图每块窗口数为 144/36/9。
- 保持母版 AIFI 的 FFN 1024、8 头，RepC3 和 FPN/PAN 不变。LIFDown 仍在融合 P3 到 P4 的路径中于 BN 前相加，第二次下采样仍用普通 Conv。CBR 从检测头内部投影前取融合 P3，使用末层查询和精修前框，只调整最后一层框。Decoder 为 300 查询、3 层、8 头、4 采样点。匹配器、辅助与去噪监督、损失与验证逻辑沿用母版。
- 保留文件的 Git Blob 分别为 LIFDown `f81c99eaa623b67615307c7c18c1148ffbf7d5d2`、CBR `0ee2885f64d529d6563903f4dff34ff3ab137f4e`、母版 YAML `b4c6db7e186d9bae9e7cabec40eeee57e1858a45`。

## 逐层前向记录

以下为实际 1×3×640×640 hook。省略批维，from 使用 YAML 原始相对索引。母版第 0–7 层由三层 ConvNormLayer、MaxPool2d 和四个 Blocks 组成，依次输出 32×320²、32×320²、64×320²、64×160²、64×160²、128×80²、256×40²、512×20²。母版缓存为 `[5,6,10,11,15,16,19,22,25]`，B4 为 `[0,0,0,1,2,6,7,11,12,15,18,21]`，三个 Index 复用第 0 层一次前向的结果。

| 原层 | 原 from | B4 层 | B4 from | 模块 | B4 输出 | B4 参数 |
|---:|:---|---:|:---|:---|:---|---:|
| 0–7 | -1 | 0 | -1 | EfficientViTM0Backbone | 64×80²、128×40²、192×20² | 2,155,680 |
| 5 | -1 | 1 | 0 | Index 0 | 64×80² | 0 |
| 6 | -1 | 2 | 0 | Index 1 | 128×40² | 0 |
| 7 | -1 | 3 | 0 | Index 2 | 192×20² | 0 |
| 8 | -1 | 4 | -1 | Conv 投影 P5 | 256×20² | 49,664 |
| 9 | -1 | 5 | -1 | AIFI | 256×20² | 789,760 |
| 10 | -1 | 6 | -1 | Conv Y5 | 256×20² | 66,048 |
| 11 | -1 | 7 | -1 | Upsample | 256×40² | 0 |
| 12 | 6 | 8 | 2 | Conv 投影 P4 | 256×40² | 33,280 |
| 13 | -2,-1 | 9 | -2,-1 | Concat | 512×40² | 0 |
| 14 | -1 | 10 | -1 | RepC3 | 256×40² | 657,920 |
| 15 | -1 | 11 | -1 | Conv Y4 | 256×40² | 66,048 |
| 16 | -1 | 12 | -1 | Upsample | 256×80² | 0 |
| 17 | 5 | 13 | 1 | Conv 投影 P3 | 256×80² | 16,896 |
| 18 | -2,-1 | 14 | -2,-1 | Concat | 512×80² | 0 |
| 19 | -1 | 15 | -1 | RepC3 融合 P3 | 256×80² | 657,920 |
| 20 | -1 | 16 | -1 | LIFDown | 256×40² | 611,440 |
| 21 | -1,15 | 17 | -1,11 | Concat | 512×40² | 0 |
| 22 | -1 | 18 | -1 | RepC3 融合 P4 | 256×40² | 657,920 |
| 23 | -1 | 19 | -1 | Conv 下采样 | 256×20² | 590,336 |
| 24 | -1,10 | 20 | -1,6 | Concat | 512×20² | 0 |
| 25 | -1 | 21 | -1 | RepC3 融合 P5 | 256×20² | 657,920 |
| 26 | 19,22,25 | 22 | 15,18,21 | RTDETRDecoderCBR | 300×5 | 3,963,573 |

## 参数与计算量

| 项目 | 文档静态值 | 本机实测 |
|:---|---:|---:|
| 骨干累计至 Stem | 24,648 | 24,648 |
| 累计至 P3 | 69,068 | 69,068 |
| 累计至 P4 | 565,204 | 565,204 |
| 累计至 P5 | 2,155,680 | 2,155,680 |
| 112 对 Conv-BN 的卷积权重 | 1,961,432 | 1,961,432 |
| BN 输出通道数 | 14,136 | 14,136 |
| SE 权重及偏置 | 164,800 | 164,800 |
| CGA 偏置 | 1,176 | 1,176 |
| 融合后骨干 | 2,141,544 | 2,141,544 |
| 三个 1×1 投影卷积核 | 98,304 | 98,304 |
| 整网未融合 | 10,974,405 | 10,974,405 |
| 整网融合后 | 10,755,469 | 10,755,469 |

| 实验及依据 | 骨干未融合 | 骨干融合后 | 整网未融合 | 整网融合后 | 融合后 GFLOPs |
|:---|---:|---:|---:|---:|---:|
| 母版，历史实测 | 11,199,968 | 11,199,968 | 20,149,765 | 19,944,965 | 58.7091056 |
| B1 StarNet-S050，交付实测 | 413,472 | 411,456 | 9,191,237 | 8,984,421 | 25.6806000 |
| B2 FasterNet-T0，交付实测 | 2,216,020 | 2,211,180 | 11,079,801 | 10,870,161 | 29.9234416 |
| B3 MobileNetV4-Conv-Small ×1.5，实施文档静态估算 | 2,490,960 | 2,475,504 | 11,321,973 | 11,101,717 | 未引用 |
| **B4 EfficientViT-M0 ×1.0，本次实测** | **2,155,680** | **2,141,544** | **10,974,405** | **10,755,469** | **28.590067264** |

相对 B2，骨干未融合少 60,340（2.7229%），融合后少 69,636（3.1493%）。整网未融合少 105,396（0.9512%），融合后少 114,692（1.0551%），计算量少 1.333374336 GFLOPs（4.4560%）。相对 B3 静态估计，融合后整网少 346,248（3.1189%）。对照来源为 B1 交付 `ca466a353fec7029e84d8ad1ecfaee280e4ea84f` 和 B2 交付 `2ebde0e253ca0fec99162cd8439706dccaf6e175`。文献参数仅供量级对照，不能据此推断特征接法相同。

整网未融合 10,974,405 项均可训练，含骨干 2,155,680。部署副本在 eval 中实际调用 `model.fuse()`，158 个 BN 留下 LIF 的 BN 和头内三个投影 BN。骨干全部 112 对卷积已折叠。折叠后的卷积禁用梯度，整网与骨干仍带 `requires_grad` 的参数各为 5,530,749 和 165,976。部署参数按所有参数求和，不含 Long 索引、运行统计和梯度。

统一口径为 nc=1、融合 FP32 单图 640、ultralytics-thop 2.1.6 实际前向 14,295,033,632 MACs × 2 / 10⁹。独立探针显示 THOP 对 CGA 两次函数式矩阵乘法计 0，按六块窗口数 144、36、36、9、9、9 与每窗 49²×(64+C) 另计 94,042,368 MACs（0.188084736 GFLOPs），未并入主表。其他函数式注意力、grid_sample、Haar 分解、SE 门控、加法等也可能漏计。

## 初始化与训练配方

1. 以两个独立 CPU RNG 作用域分别重放 seed 42，构造随机单类母版和 RTDETRTrainer 实际构建的学生。按 19 个非骨干节点的语义、入边顺序、类型、配置、参数或缓冲区身份、形状和 dtype 匹配。共享三投影的 BN，独立生成三处卷积核。LIF 的 O_proj 和 CBR 的 offset_out 均从零开始。保留 Conv2d 原生随机初值。骨干 BN 的 eps 为 1e-5，momentum 为 0.1，偏置为 0。主块 30 个和过渡 FFN 4 个 BN 的 γ 为 0，其他 78 个为 1，含过渡 DW。
2. 骨干为 350 个参数张量、342 个缓冲区，共 692 项。共享 411 项含 273 个参数张量共 8,720,421 个标量及 138 个缓冲区。独立构建 695 项。整网 626 个参数张量、480 个缓冲区，共 1,106 项。Trainer 重建后逐键、逐值相等，缺失、额外、重复、类型或形状不符均为 0。按母版键排序，各连续 CPU 张量的原始字节先取 SHA256，再把每项的键、冒号、十六进制摘要和换行拼接后取总 SHA256。
3. PyTorch 2.7.1+cu118 的共享 SHA256 为 `5e72cd8b5662a117cb1b4ee0b3f758f1cb0c39572430cbb11cb20e1e0848a1de`，与 B2 对照一致。B4 全量 SHA256 为 `19b4a60baa3c55f0e88bf365f4d2c4af9a57bd4d038bfaeb0291101444447f78`。实际部署比较服务器本次预检与启动摘要。AdamW 原生 weight 组 223 个张量、衰减 0.0001，bn 组 170 个和 bias 组 233 个均无衰减。六个 attention_biases 都在 bias 组，Long 索引不入组。每个可训练张量恰好入组一次。
4. 归档 `training/args.yaml` 和 `metadata/launch/actual_train_args.yaml` 实核 SHA256 均为 `31029c8d3bcf0e2dc3cb7107fa7db316f37cd954eba21bf4fc854e2070fc476b`。核对仓库 `docs/c19_lif_v1` 的 resolved_formal_config、c2_args 及 recipe_diff 全部 109 个字段的类型与值。归档实参相对仓库计划仅 model 路径包含额外的 `-gatefix`。以归档为准，首次运行默认只改 model（B4 YAML）、pretrained（False）、project、name、save_dir（B4 目录与实验 ID）。显式另选 data 或 device 才追加这两类差异。断点恢复时 model、resume 均指向本组 last.pt。生成的预检计划和每次启动的 actual_train_args.yaml 用于复核。
5. 固定 200 轮上限、batch 16、640、workers 8、seed 42、deterministic=True、amp=True、cache=False、初次 resume=False、backbone_init=random。AdamW 的 lr0=0.0005、lrf=0.01、momentum=0.937、weight_decay=0.0001。预热 5 轮、余弦调度、patience=50、multi_scale=0.0。mosaic=0.8、mixup=0.05、cutmix=0、close_mosaic=10、flipud=0.2、fliplr=0.5，HSV 为 0.015/0.5/0.35，degrees=5、translate=0.1、scale=0.4、shear=1.5、perspective=0.0002。不自动降 batch 或从故障静默重训。

## 数据与验收证据

历史 dataset_inventory.json 的 SHA256 为 `8567e1b4d1aae5f168fb18b633ed4357c7f0aba56c0041a6570647fb542d0446`。按仓库原校验代码只读复核本地 crack_det，三组路径与标签内容全部一致。未对全量图像像素作身份校验。旧 split_manifest.csv 的 Val 与 Test 数量写反，未据此调整划分。

| 集合 | 图像 | 标注框 | split_paths_sha256 | label_inventory_sha256 |
|---|---:|---:|---|---|
| Train | 6,048 | 45,573 | `dc649b74f626d6fc6411fa55143f16d26562482cc838688529f215066b5f6c77` | `9670978ddfb70e47e0805a04cd6160f72d86d3f82a0c06158a865de966e2267d` |
| Val | 1,728 | 12,840 | `ced5eb266b3447cd74f2975cbc6daf48c5ae5b1324390aab2bce0c4e0a13cf03` | `0acca604d6d32e06cc7761947774529c97deee724a6cd0eaed910d05a29c61fd` |
| Test | 864 | 6,663 | `ec02d70a082a61552c7851ce22ea9187608f7aa5641f627e59dcdf4d8b349184` | `1fd97357e0928f316204804936136c0250a4b0d8d14157c8e9e6ab56b9c92c51` |

本机 Windows、Python 3.9.25、Torch 2.7.1+cu118、torchvision 0.22.1+cu118、Ultralytics 8.4.21 工作树源码、CUDA 11.8、RTX 2060 6 GiB。THOP 2.1.6 安装于独立验收目录，原环境的 2.0.18 保留。以下均为本地有限验收。

| 检查 | 观测 |
|:---|:---|
| 拓扑 | 原 YAML 与 B4 均走原生 RT-DETR。640 正方形和 640×608 整网均返回 1×300×5。矩形三尺度为 80×76、40×38、20×19。641×609 单骨干为 81×77、41×39、21×20。每次仅调用一次骨干。 |
| 窗口与级联 | 用坐标输入覆盖 7×7、5×6、8×13、14×21、80×80、40×40、20×20，分窗与逆变换逐值一致。非零投影和非均匀偏置副本逐头独立核验。六块 GPU 最大输出误差 8.94×10⁻⁸，梯度误差 5.25×10⁻⁶，atol=3×10⁻⁵、rtol=2×10⁻⁴。首头 V 增加 0.25，下一头输入同增 0.25。 |
| 精度与重载 | 24 个头均实测有限。AMP 下 QKV 卷积输出 FP16，注意力内部局部关闭 autocast，QᵀK、加偏置、softmax、VAᵀ 为 FP32，再转回 FP16。eval 后原位改偏置、EMA、重载、设备切换、半精度、切回训练均与新实例核对。 |
| 两步更新 | 仅取两张真实 Train 图片、共 6 框，替换数据入口，走实际 B4Trainer、母版匹配损失、反向与 optimizer_step。CPU FP32 损失 72.6994 / 72.9387，GPU FP32 为 72.8311 / 72.9319，GPU AMP 为 72.8665 / 72.8050。三者均由 step 钩子实计两次。AMP 小批量诊断和容量探测的初始 scale 为 128，正式训练沿用原生 scaler。 |
| 梯度 | 两步后所有 112 个骨干 BN 统计均更新两次。第二步确认 Stem、两过渡、24 组 QKV、6 张偏置表、3 处投影、LIF 和 CBR 均有非零梯度与参数变化。GPU FP32 全空及混空损失为 348.3359、59.4133，反向有限。另有 CPU 合成样本两步更新。 |
| 融合 | GPU FP32 初值副本和非零投影副本保存重载逐值一致。两次 Top-300 顺序均相同，截断处无并列，框与分类最大误差分别为 0 / 7.15×10⁻⁷ 和 5.96×10⁻⁸ / 7.15×10⁻⁷。CPU 非零副本有 4 个位置换序，候选集合一致，按候选 ID 对齐后框与分类误差 2.98×10⁻⁸ / 8.35×10⁻⁷。均通过母版固定查询回放。 |
| 运行与缓存 | 在临时目录验证了原生断点保存、恢复至第 2 轮起点、优化器、EMA、调度和早停，拒绝重复启动、过期 gate、坏哈希、缺失或半写权重。验证首轮无断点归档、失败和中断退出状态、独立模拟评估、ZIP 回读及防覆盖。Windows spawn 子进程绕过伪 .npy，共享缓存不读写，破损 JPEG 拒绝自动修复。真实目录前后 17,293 项元数据摘要均为 `a50309caa8213ea8b74d18b70d609bf114c325025345313a393830a0574a5bc0`。 |
| 本地速度 | 随机初值融合 FP32、合成输入预置 GPU，每种 batch 预热 20 批、计时 100 批并同步。batch 1 平均 40.93 ms、P50 39.59 ms、P95 50.92 ms，峰值已分配 131.50 MiB。batch 16 为 63.73 图/秒，峰值已分配 1,006.55 MiB。这是桌面环境连通性数据，未排除显示负载。正式速度应在空闲时用同机同环境和 best.pt 复测。 |
| 待验 | 本机缺少可用的 Linux tmux。需在 AutoDL 单独执行 tmux-selftest 和真实 B16/640 AMP 容量预检，随后再确认正式日志中的首批与首轮验证。已在 Git Bash 实测同一管道的 20 次回车刷新、验证行、stderr 和 traceback，worker/tee 退出码组合 0/0、1/0、0/1、130/0 均正确处理。本次未登录服务器，未启动正式训练，未跑正式独立 Val 或 Test，暂无 B4 精度、早停轮次或训练后速度。 |

训练内 Val fitness 决定 best.pt。独立 Val 用于筛选，冻结后才可在相同 best.pt 哈希下独立 Test。两者使用 `corrected_sorted_conf_mask_v1`，FP32、imgsz=640、batch=16、workers=0、conf=0.001、iou=0.7、max_det=300、augment=False、rect=False、seed=42。按各自集合的平滑 F1 峰值下标取同一工作点的成对 P/R、F1 及置信度，保存 mAP50、AP75、mAP50–95 和原始预测。母版历史独立 Val/Test 的 mAP50–95 为 52.454272% / 52.200902%。历史教师基于受控预训练初始化，B4 基于随机初始化，比较时需单列此差异，未设超越母版的门槛。

## 本地复核与服务器接口

使用项目自身的 Python 环境和 ultralytics-thop 2.1.6，在工作树根目录执行以下命令。第一个命令用合成数据，给 check 追加 --data 和现有 crack_det 的绝对 YAML 路径即可替换为两张 Train 样本。第二个命令仅用临时样例验证运行流程。两者均不签发服务器 gate。

```bash
python -B tools/lcbr_b4.py check --device cpu
python -B tools/check_lcbr_b4_ops.py
```

服务器在独立工作树使用 Bash。外部手册固定交付 SHA，加载 `tools/lcbr_b4_env.sh` 时将其作为唯一参数传入。环境脚本校验 HEAD 与父对象，提供 `b4_prepare_thop`、`b4_check_gate` 和 `b4` 函数。也可从外部设置完整 B4_SHA 后直接运行 `bash tools/autodl_lcbr_b4.sh` 加动作。

- 默认 B4_ROOT 为 `/root/autodl-tmp/projects/LCBR-DETR-KD`，B4_PYTHON 为 `/root/miniconda3/envs/rtdetr/bin/python`，B4_DATA 为 `/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml`，B4_DEVICE 为 0。按 B4_ID 隔离 runs、outputs、logs、cache、locks 及 downloads 下的文件名。
- `tmux-selftest` 使用临时 socket 和模拟 worker 检查回车刷新、验证行、stderr、重连及成功、异常、中断的退出码。`preflight` 核验源码、配方、数据与初值，在临时目录执行真实 Trainer 的 B16/640 AMP 一步，记录显存、有限性及实际 step。状态为 passed 且命令退出 0 后才可另行启动训练。
- `train` 与 `start` 等价。仅用一个。获取实验锁后，worker 重核证据摘要与计划。用 `status` 检查 PID、会话、日志、轮次和退出码。主窗只读查看命令为 `tmux attach -r -t lcbr_b4_efficientvit_m0_v1`。按 Ctrl+B，松开后按 d 脱离。不要用 Ctrl+C 脱离。
- `resume` 只接受本实验有完整记录且未完成的 last.pt。保留 EMA、优化器、AMP scaler、调度、完成轮数及早停计数。首轮中断无完整轮次且无任何疑似权重时，可显式执行 `archive-first --confirm` 保存现场，再重新预检。脚本拒绝覆盖已有实验。
- 完成后依次单独调用 `val`、`complexity`、`speed` 和 `pack`，输出带时间戳的 ZIP 与 SHA256 校验文件。冻结选择后才可显式调用 `test --frozen`，之后再次 `pack`。打包只收集实验材料，不自动发起 Test。

## 上游许可声明

```text
MIT License
Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.


THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```
