# LCBR B5 · ConvNeXtV2-Atto ×0.8

单类混凝土裂缝检测，`0=crack`。分支 `exp-lcbr-kd-convnextv2-atto-v1` 从
`a0459d6a652cb702699087c88fa39a3e4c4087ec` 直接派生，母版 Tree 为
`f0733a0224d6412fef8c33b42871d2035f9eb5a1`。实验 ID 为
`lcbr_b5_convnextv2_atto_0p8x_v1_e200_b16_seed42`。本组仅用监督信号训练，所有权重来自本次随机初始化。

## 骨干和连线

参考 [Meta 模型](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py)
和 [稠密 LN、GRN](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/utils.py#L79-L116)。
[MIT 版权声明](ConvNeXtV2-MIT.txt)随代码保留。原始文件的 SHA256 依次为
`c553af39d6ed5e89d1ceec4598fb48001c3757f7a547c535812291ecb6fc2f1a`、
`f7eca4be0696ccdae8b7a05387870cacc66d6408a7acc44b0b7f1ae56b2df631`。

[新骨干](../ultralytics-main/ultralytics/nn/modules/convnextv2_atto.py)固定深度 2、2、6、2。
把官方 Atto 通道 40、80、160、320 缩为 32、64、128、256。[单类 YAML](../ultralytics-main/ultralytics/cfg/models/rt-detr/rtdetr-convnextv2-atto-0p8x-cbr-lif-down.yaml)不缩放检测端。
Stem 先做 4×4/s4 卷积后做通道 LN，过渡先 LN 后做 2×2/s2 卷积。每块依次为 7×7 DW、通道 LN、四倍 Linear、GELU、GRN、Linear 与残差相加。无分类尾、额外输出 LN 或随机深度。
GRN 逐样本逐通道计算空间 L2 范数，用各通道均值加 1e-6 作分母。低精度输入在 GRN 内提升至 FP32 后还原，FP64 保留。

下表为 640 输入的 hook 记录，省略批维。来源使用绝对层号。骨干只计算一次，原始 P3、P4、P5 直接取各阶段末块的残差输出。

| B5 层 | 来源 | 运算 | 输出 | 母版层 |
|---:|---|---|---|---|
| 0 | RGB | Atto ×0.8，首阶段 32×160×160 | 三个端点 | 0–7 |
| 1 | 0[0] | Index | 64×80×80 | 5 |
| 2 | 0[1] | Index | 128×40×40 | 6 |
| 3 | 0[2] | Index | 256×20×20 | 7 |
| 4 | 3 | P5 投影含 BN | 256×20×20 | 8 |
| 5 | 4 | AIFI，1024、8 头 | 256×20×20 | 9 |
| 6 | 5 | Y5 | 256×20×20 | 10 |
| 7 | 6 | 上采样 | 256×40×40 | 11 |
| 8 | 2 | P4 投影含 BN | 256×40×40 | 12 |
| 9 | 7,8 | Concat | 512×40×40 | 13 |
| 10 | 9 | RepC3 | 256×40×40 | 14 |
| 11 | 10 | Y4 | 256×40×40 | 15 |
| 12 | 11 | 上采样 | 256×80×80 | 16 |
| 13 | 1 | P3 投影含 BN | 256×80×80 | 17 |
| 14 | 12,13 | Concat | 512×80×80 | 18 |
| 15 | 14 | RepC3，融合 P3 | 256×80×80 | 19 |
| 16 | 15 | LIFDown，BN 前相加 | 256×40×40 | 20 |
| 17 | 16,11 | Concat | 512×40×40 | 21 |
| 18 | 17 | RepC3，融合 P4 | 256×40×40 | 22 |
| 19 | 18 | 普通 Conv 下采样 | 256×20×20 | 23 |
| 20 | 19,6 | Concat | 512×20×20 | 24 |
| 21 | 20 | RepC3，融合 P5 | 256×20×20 | 25 |
| 22 | 15,18,21 | RTDETRDecoderCBR | 300×5（推理） | 26 |

CBR 取层 15 输出、末层查询及精修前框。原检测头保留 3 层解码器、8 头、4 采样点、匹配和去噪监督。
部署融合仅处理原来可融合的层，保留 LIF 的 BN、头内三处 BN、骨干 LN 和 GRN。B5 的融合判断检查实际可融合层，避免 16 个 LN 干扰计数。

## 初始化和预算

[初始化工具](../tools/lcbr_b5_init.py)分别在两个 CPU RNG 作用域以 42 构造未训练单类母版和 B5。
按头部角色、边序、类型、参数或缓冲区身份、形状及 dtype 复制共享状态，逐键记录哈希。
骨干 Conv 和 Linear 权重使用 std 0.02 截断正态，偏置为零。LN 单位仿射，GRN 双零，LIF 输出投影与 CBR 输出层为零。
骨干 136 项和三个投影卷积核单独初始化，投影 BN 共享。全部 550 项中，共享 273 个参数张量和 138 个缓冲区。
AdamW 参数组按权重、归一化、偏置排序，分别 147、98、167 个张量。24 个 GRN 仿射张量随归一化组无衰减。
本地 PyTorch 2.7.1+cu118 实测未融合 11,022,277、融合 10,817,477，纯骨干均为 2,187,168。
单张 640 FP32 融合后用 ultralytics-thop 2.1.6 测得 30.2326896 GFLOPs，纯骨干卷积和 Linear 独立计得 2,903,859,200 MACs。
函数式注意力、grid_sample、Haar、GRN、部分归一化、GELU、逐元素运算等可能漏计。

[数据与配方](../tools/lcbr_b5_data.py)核对历史 109 项，首次仅改变模型、预训练开关和三个输出定位字段。
显式更换设备与数据路径会写入差异。Train、Val、Test 图像分别为 6048、1728、864，标注框为 45573、12840、6663。
验证路径与标签内容指纹。只读数据进程跳过共享标签与图像缓存，发现待修复 JPEG 即拒绝。
训练预算 200 轮，patience 50，B16/640，workers 8，AMP，AdamW，lr0 0.0005，lrf 0.01，衰减 0.0001，warmup 5 轮，余弦调度。
训练内 Val fitness 选 best。随机初始化与历史受控母版的差异应在精度表注明。

## 使用与验收

B5 独立检出后，在仓库根目录使用已有 RT-DETR 环境及指定的 THOP 执行以下本地验收。可给 check 增加 `--data` 和本地绝对 YAML 路径以用两张 Train 图替代合成图。仅这些测试不会签发服务器 gate。

```bash
python -B tools/lcbr_b5.py check --device cpu
python -B tools/lcbr_b5.py check --device 0
python -B tools/check_lcbr_b5_ops.py
python -B tools/check_lcbr_b5_runtime.py
```

AutoDL 从交付手册取得外部固定 SHA。按手册拉取，进入独立工作树。加载 `source tools/env_lcbr_b5.sh "$B5_SHA"` 后用 `b5_dependencies` 检查隔离依赖。
如需修改 `B5_DEVICE` 或 `B5_DATA`，在每次 source 后显式 export 并保持一致。
`b5 selftest` 在私有 tmux 服务中验证前台进度、只读连接、脱离、重连和故障返回。预期故障会打印 traceback，结束时应看到两项 PASSED。
`b5 preflight` 做真实 B16/640 AMP 单步、代码环境、数据、初始化与小样本验收。成功退出且 `b5_gate` 通过后才能单独执行 `b5 train`。别名 `b5 start` 共用入口。
`b5 status` 显示动作、PID、会话、预检状态、日志、进度和退出码。任务提交后还须检查实际首批。
使用 `tmux attach -r -t lcbr_b5_convnextv2_atto_0p8x_v1`，Ctrl+B 松开后按 d 脱离。不要按 Ctrl+C 脱离。

`b5 resume` 仅接受本实验的完整 last.pt 及配套的 CSV、best、哈希、优化器顺序和剩余预算。恢复 EMA、优化器、scaler、调度和早停计数。中断批次的数据流无法逐字节重放。
首轮中断且无轮次和权重时，检查状态后可显式 `b5 archive-first --confirm`。归档保留日志与 SHA256 清单，重新预检后再启动。
完成后分别执行 `b5 val`、`b5 complexity`、`b5 speed`、`b5 pack`。独立评估采用 corrected_sorted_conf_mask_v1，在该集合平滑 F1 峰值取 P/R 对。
仅在方案冻结且已完成独立 Val 后才执行 `b5 test --frozen`，再次 `b5 pack` 生成新包。各次 ZIP 含 MANIFEST.json，外部 .sha256 可校验，目录为 `$B5_ROOT/downloads`。
