# B3 MobileNetV4-Conv-Small ×1.5

单类混凝土裂缝检测，纯监督。分支 `exp-lcbr-kd-mobilenetv4-v1` 直接基于
`a0459d6a652cb702699087c88fa39a3e4c4087ec`，父 Tree 为 `f0733a0224d6412fef8c33b42871d2035f9eb5a1`。
运行时只需要本分支、原 crack_det 和原 RT-DETR 环境。训练、继续训练、独立评估均须分别发起。

## 结构依据与实现

- [Qin 等，MobileNetV4 v1 表 10](https://arxiv.org/html/2404.10518v1) 给出 Conv-S 的核、深度和扩展维度。
- [TensorFlow Model Garden v2.20.0 的 ConvSmall 配置](https://github.com/tensorflow/models/blob/v2.20.0/official/vision/modeling/backbones/mobilenet.py#L605-L645)
  和 [UIB](https://github.com/tensorflow/models/blob/v2.20.0/official/vision/modeling/layers/nn_blocks.py#L863-L1044)
  用于核对端点、卷积顺序与 middle_dw_downsample。Copyright 2025 The TensorFlow Authors，Apache-2.0。
- [timm v1.0.22 非 Hybrid 的 small 路径](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/models/mobilenetv3.py#L861-L895)
  用于交叉核对块数、扩展比及 960 通道尾层的边界。Copyright 2019 Ross Wightman，Apache-2.0。
  本仓库按拓扑独立实现，不导入参考库，不拉取外部权重。序列化沿用本仓库原生 PyTorch 类。

本实验在训练前固定 `width_mult=1.5`，仅缩放一次，整网 `width_multiple=depth_multiple=1.0`。
这是项目的对照设定。不能据此推断其他论文中的 MobileNet V4 子型号或宽度，也不将其列作官方独立型号。
骨干 5 个普通卷积后接 6+6 个 UIB。每块按起始 DW、扩展 1×1、中间 DW、线性投影执行，零核省去该算子及 BN。
普通卷积、扩展、中间 DW 使用 ReLU，另两处保持线性。只在步长 1 且通道不变时相加，共 10 条恒等残差。
S3.1、S4.1 仅中间 DW 使用步长 2。640 输入的扩展输出依次为 288×80×80、864×40×40。
P3、P4、P5 取 S2b、S3.6、S4.6，无尾卷积、池化、分类头或额外输出归一化。

PyTorch 使用奇数核对称 `padding=k//2`，偶数输入的跨步采样边界可能与 TensorFlow SAME 不同。
卷积无偏置，按本组规则用零均值高斯和标准差 `sqrt(2 / (kH*kW*Cout/groups))` 初始化。
BN 仿射参数 1/0。全局初始化之后仅将 B3 骨干 BN 恢复至 eps=1e-5、momentum=0.1。
使用显式激活的原生 Conv，因此整网调用 `fuse()` 会处理全部 44 对。LIF 增量先加到卷积输出再过 BN，仍排除于融合。
CBR 使用第 15 层的 256 通道融合 P3。原 LIF、CBR、解码器、匹配器和损失实现保持不变。

## 构建与初始化

[模型 YAML](../ultralytics-main/ultralytics/cfg/models/rt-detr/rtdetr-mobilenetv4-conv-small-1p5x-cbr-lif-down.yaml)
经 RTDETRTrainer.get_model → RTDETRDetectionModel → parse_model 构建。第 0 层只执行一次，三个 Index 共用多尺度输出。
下表来自 B=1、640×640 原生前向。from 使用 YAML 相对或绝对索引，输出省略批次维。
缓存索引为 `[0,0,0,1,2,6,7,11,12,15,18,21]`。同一索引的多次引用不重复执行模块。

| B3 层 | 母版层 | from | 操作 | 640 输出 | 未融合参数 | 融合参数 | 融合后可训练参数 |
|---:|---:|---|---|---|---:|---:|---:|
| 0 | 0–7 | -1 | MobileNetV4ConvSmall | 96×80×80、144×40×40、192×20×20 | 2,490,960 | 2,475,504 | 0 |
| 1 | 取特征 | 0 | Index | 96×80×80 | 0 | 0 | 0 |
| 2 | 取特征 | 0 | Index | 144×40×40 | 0 | 0 | 0 |
| 3 | 取特征 | 0 | Index | 192×20×20 | 0 | 0 | 0 |
| 4 | 8 | -1 | Conv | 256×20×20 | 49,664 | 49,408 | 0 |
| 5 | 9 | -1 | AIFI | 256×20×20 | 789,760 | 789,760 | 789,760 |
| 6 | 10 | -1 | Conv | 256×20×20 | 66,048 | 65,792 | 0 |
| 7 | 11 | -1 | Upsample | 256×40×40 | 0 | 0 | 0 |
| 8 | 12 | 2 | Conv | 256×40×40 | 37,376 | 37,120 | 0 |
| 9 | 13 | [-2, -1] | Concat | 512×40×40 | 0 | 0 | 0 |
| 10 | 14 | -1 | RepC3 | 256×40×40 | 657,920 | 607,104 | 0 |
| 11 | 15 | -1 | Conv | 256×40×40 | 66,048 | 65,792 | 0 |
| 12 | 16 | -1 | Upsample | 256×80×80 | 0 | 0 | 0 |
| 13 | 17 | 1 | Conv | 256×80×80 | 25,088 | 24,832 | 0 |
| 14 | 18 | [-2, -1] | Concat | 512×80×80 | 0 | 0 | 0 |
| 15 | 19 | -1 | RepC3 | 256×80×80 | 657,920 | 607,104 | 0 |
| 16 | 20 | -1 | LIFDown | 256×40×40 | 611,440 | 611,440 | 611,440 |
| 17 | 21 | [-1, 11] | Concat | 512×40×40 | 0 | 0 | 0 |
| 18 | 22 | -1 | RepC3 | 256×40×40 | 657,920 | 607,104 | 0 |
| 19 | 23 | -1 | Conv | 256×20×20 | 590,336 | 590,080 | 0 |
| 20 | 24 | [-1, 6] | Concat | 512×20×20 | 0 | 0 | 0 |
| 21 | 25 | -1 | RepC3 | 256×20×20 | 657,920 | 607,104 | 0 |
| 22 | 26 | [15, 18, 21] | RTDETRDecoderCBR | 300×5 | 3,963,573 | 3,963,573 | 3,963,573 |

独立的 CPU RNG 上下文以 42 构造未训练的单类母版与学生。逐层校验头部角色、输入边顺序、类型、
参数与缓冲区的名称、形状和 dtype。公共 411 项包含 273 个参数张量共 8,720,421 个标量和 138 个缓冲区。
独立 267 项包含骨干 264 项和三投影卷积核，投影 BN 属公共部分。初始 LIF O_proj 和 CBR offset_out 为零。
本地 PyTorch 2.7.1+cu118 的母版键序共享 SHA256 为
`5e72cd8b5662a117cb1b4ee0b3f758f1cb0c39572430cbb11cb20e1e0848a1de`，
学生全量为 `9b1ecf413e1792b60f536cbd2398454a336fcac6b4dd34999b48a2930e93d478`。
算法对每个连续 CPU 张量的原始字节计算 SHA256，将按键排序的 `key:hex_digest\n` 拼接后再取 SHA256。
实际 worker 使用本机预检摘要。AdamW 按每个参数只出现一次检查覆盖。首次启动不允许加载任何检查点。

| 对象 | 未融合参数 | 融合后参数 | 融合后 GFLOPs |
|---|---:|---:|---:|
| B3 骨干 | 2,490,960 | 2,475,504 | 6.3075072 |
| 三投影核 | 110,592 | 110,592 | 计入整网 |
| 其余公共部分 | 8,720,421 | 8,515,621 | 计入整网 |
| B3 整网 | 11,321,973 | 11,101,717 | 30.788184 |

统计用 ultralytics-thop 2.1.6 实跑融合后 FP32、1×3×640×640，GFLOPs 等于 2×MACs/10⁹。
44 个骨干卷积逐个用实际输出尺寸复算。函数式注意力、grid_sample、Haar、拼接、插值和残差相加等可能漏计。
测速使用相同 GPU 上预置的 FP32 输入，预热 20 批再计时 100 批，batch 1 每批同步，batch 16 整段同步。

## 验收与运行边界

```bash
python -B tools/lcbr_b3.py check --device cpu
python -B tools/check_lcbr_b3_ops.py
```

以上本地验收不生成正式 gate。可对 check 显式传入 `--data`、`--device 0` 和新的 `--report` 文件路径。
未训练 BN 的初始统计有放大误差，冷启动记录中间超差项并要求最终框、logits 及候选集通过。
另外在两次真实 AdamW 更新并检查空目标后测试保存重载、融合和固定查询重放。原生锚点在无效位置使用正无穷，
测试先逐项验证 valid_mask、候选 ID、锚点和有限增量，再只对诊断副本中的这些参考框标记做占位比较。
所有其他非有限值均拒绝。保留原 FP32 容差 atol=2e-5、rtol=2e-4，以及原始模型输入输出。

配方由 [母版配置](c19_lif_v1/resolved_formal_config.yaml)、c2_args.yaml、recipe_diff.json 与历史实际训练的
109 项规范化哈希共同核验。默认只改 model、pretrained、project、name、save_dir。数据或设备显式改动会记录。
使用原 Train/Val/Test 的 6048/1728/864 张图和 45573/12840/6663 个框，核对相对路径及标签内容。
不依赖 split_manifest.csv。禁止修复 JPEG、加载或保存共享标签缓存和使用旁路 .npy。以训练内 Val fitness 保存 best.pt。

AutoDL 入口为 `bash tools/autodl_lcbr_b3.sh`。由外部传入交付提交完整 B3_SHA，或 source
`tools/lcbr_b3_env.sh` 并把完整 SHA 作为唯一参数。该文件只设定环境和函数，不会自动训练。
默认根目录为 `/root/autodl-tmp/projects/LCBR-DETR-KD`，实验 ID 为
`lcbr_b3_mobilenetv4_conv_small_1p5x_v1_e200_b16_seed42`。保持 B3_ROOT、B3_DATA、B3_PYTHON、B3_DEVICE、B3_DEPS 一致。

| 操作 | 行为 |
|---|---|
| selftest | 独立 tmux socket 和模拟 worker，检查主窗、日志、重连、互斥及退出状态 |
| preflight | 单独目录执行真实数据 B16/640 AMP 一步容量检查，不进入 epoch 循环 |
| train 或 start | 预检退出 0 且 gate 通过后只选其一。锁内复核提交、计划、证据和初值 |
| status | 查看动作、进程、会话、退出码、日志尾部及轮次记录 |
| resume | 仅接受本组完整 last.pt。校验 best/last/CSV 与断点记录，恢复 EMA、AdamW、scaler、调度与早停 |
| archive-first | 无已完成轮、权重或活跃任务时显式归档首轮现场。重新预检后才可从头启动 |
| val、complexity、speed、pack | 训练完成后分别执行，保留每次归档及校验文件 |
| test --frozen | 用户冻结方案后显式调用，必须与独立 Val 共用同一份 best.pt 和数据配置，之后可再打包 |

训练及恢复的前台 Python 通过 tee 同步写原始日志，使用 `tmux attach -r -t lcbr_b3_mobilenetv4_conv_small_1p5x_v1`。
按 Ctrl+B，松开后按小写 d 脱离。不要用 Ctrl+C。训练与预检均检查 worker 和日志退出码。
独立 Val/Test 用 corrected_sorted_conf_mask_v1、FP32、640、batch 16、workers 0、conf 0.001、IoU 0.7、
max_det 300、augment=False、rect=False、seed 42。P/R 和 F1 来自各自同一条平滑 F1 曲线峰值所在工作点。
归档包含逐图证据、原始精度、度量设置、模型 YAML、版本、配方、初始化、训练和检查记录，未测 Test 单独标记。
