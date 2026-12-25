# LCBR-DETR-KD · B2 FasterNet-T0

纯监督 crack 检测对照。唯一分支 `exp-lcbr-kd-fasternet-t0-v1`，直接父提交为 `a0459d6a652cb702699087c88fa39a3e4c4087ec`，父树为 `f0733a0224d6412fef8c33b42871d2035f9eb5a1`。
入口校验外部传入的完整提交 SHA、父提交、工作树、导入路径和原始文件。无蒸馏、教师或外部预训练输入。

## 架构与实测层表

[作者配置](https://github.com/JierunChen/FasterNet/blob/25b5dc75d047d61878dc59061d31ef4608507950/cfg/fasternet_t0.yaml)
和[作者代码](https://github.com/JierunChen/FasterNet/blob/25b5dc75d047d61878dc59061d31ef4608507950/models/fasternet.py)
的版本均为 `25b5dc75d047d61878dc59061d31ef4608507950`。源文件的 Microsoft 版权与 MIT 声明保存在
[fasternet_t0.py](../../ultralytics-main/ultralytics/nn/modules/fasternet_t0.py)。
对照 Partial_conv3、MLPBlock、BasicStage、PatchEmbed、PatchMerging 与 forward_det，在本地使用 PyTorch 和可融合 Conv。
RGB 4×4/s4 无填充首层，三次 2×2/s2 无填充合并。每个块保存原输入，对前 1/4 通道做普通无偏置 3×3，再按原次序拼接。
升维到 2C、BN、GELU、降回 C，最后相加。训练与推理均走 split_cat。无 DropPath、层缩放、分类头或 Stage 1 输出 BN。
骨干内部 BN 沿用作者默认 eps=1e-5、momentum=0.1，检测部分保留仓库设置。

[模型 YAML](../../ultralytics-main/ultralytics/cfg/models/rt-detr/rtdetr-fasternet-t0-cbr-lif-down.yaml)
在第 0 层只执行一次骨干。下表按 640×640、NCHW（省略批维）列出绝对输入层号。母版中的 0–4 含三卷积、池化和第一阶段。
4 个阶段实测块数为 1/2/8/2，PConv 通道分别为 10/20/40/80。
三个输出 BN 的输入是对应阶段末块的输出，主干后续合并使用同一份未经过输出 BN 的特征。

| 母版层 | 母版来源 | B2 层 | B2 来源 | 运算 | B2 输出 |
|---|---|---|---|---|---|
| 0–4 | RGB | 0 内部 | RGB | PatchEmbed、Stage 1 | 40×160×160 |
| 5 | 4 | 1 | 0[0] | Stage 2 → norm2 → Index | 80×80×80 |
| 6 | 5 | 2 | 0[1] | Stage 3 → norm4 → Index | 160×40×40 |
| 7 | 6 | 3 | 0[2] | Stage 4 → norm6 → Index | 320×20×20 |
| 8 | 7 | 4 | 3 | P5 投影 | 256×20×20 |
| 9 | 8 | 5 | 4 | AIFI，1024、8 头 | 256×20×20 |
| 10 | 9 | 6 | 5 | Y5 | 256×20×20 |
| 11 | 10 | 7 | 6 | 上采样 | 256×40×40 |
| 12 | 6 | 8 | 2 | P4 投影 | 256×40×40 |
| 13 | 11,12 | 9 | 7,8 | Concat | 512×40×40 |
| 14 | 13 | 10 | 9 | RepC3 | 256×40×40 |
| 15 | 14 | 11 | 10 | Y4 | 256×40×40 |
| 16 | 15 | 12 | 11 | 上采样 | 256×80×80 |
| 17 | 5 | 13 | 1 | P3 投影 | 256×80×80 |
| 18 | 16,17 | 14 | 12,13 | Concat | 512×80×80 |
| 19 | 18 | 15 | 14 | RepC3，融合 P3 | 256×80×80 |
| 20 | 19 | 16 | 15 | LIFDown，BN 前相加 | 256×40×40 |
| 21 | 20,15 | 17 | 16,11 | Concat | 512×40×40 |
| 22 | 21 | 18 | 17 | RepC3，融合 P4 | 256×40×40 |
| 23 | 22 | 19 | 18 | 普通 Conv | 256×20×20 |
| 24 | 23,10 | 20 | 19,6 | Concat | 512×20×20 |
| 25 | 24 | 21 | 20 | RepC3，融合 P5 | 256×20×20 |
| 26 | 19,22,25 | 22 | 15,18,21 | RTDETRDecoderCBR | 300×5（eval） |

CBR 使用第 15 层输出、末层 300×256 查询与精修前 300×4 框。保留 3 层 Decoder、8 头、4 采样点、原匹配器、辅助与去噪损失。
保留 LIFDown 的预 BN 残差与融合排除。LIFDown 和 CBR 的 blob 分别为
`f81c99eaa623b67615307c7c18c1148ffbf7d5d2` 与 `0ee2885f64d529d6563903f4dff34ff3ab137f4e`。

## 配方与可比性

[配方代码](../../tools/lcbr_b2_data.py)逐项核对仓库内的 C2、母版与 recipe_diff。归档的 training/args.yaml 与
metadata/launch/actual_train_args.yaml 均为 SHA256 `31029c8d3bcf0e2dc3cb7107fa7db316f37cd954eba21bf4fc854e2070fc476b`。
母版正式运行时仅初始化路径相对已提交的 resolved_formal_config.yaml 切换到 gatefix 工作树。B2 的所有差异如下。

| 字段 | B2 与原因 |
|---|---|
| model | 从受控 R18 初始化文件改为 B2 YAML，模型直接定义单类，母版运行时同为单类 |
| pretrained | True → False，另在初始化记录中声明 backbone_init=random |
| project、name、save_dir | 隔离 B2 的运行、日志与权重 |
| data、device | 默认与历史一致。显式覆盖时记录路径或 GPU 索引差异，数据指纹仍须相同 |
| resume | 首次为 False。只在显式 resume 时将 resume、model 设为本次受核验的 last.pt |

其余沿用母版。200 轮上限、patience 50、batch 16、640、workers 8、seed 42、deterministic 与 AMP 开启，AdamW，
lr0=0.0005、lrf=0.01、momentum=0.937、weight_decay=0.0001、warmup_epochs=5、cos_lr=True。
原在线增强与损失完整保留。训练内 Val fitness 选择 best.pt。B2 使用副本做 AMP 有限性检查，禁止自动缩小 batch、自动重载权重和静默关闭 AMP。
显式恢复使用该仓库的 EMA、优化器、scaler、轮次和学习率调度恢复路径，额外恢复早停计数。断点恢复不承诺重放被中断时的数据加载器随机流。

[初始化](../../tools/lcbr_b2_init.py)在两个隔离的 CPU RNG 上下文中分别置 seed=42，构造无权重的 nc=1 母版与原生 Trainer 学生。
逐节点核对类型、参数、具名输入边、参数或缓冲区角色、形状和 dtype，仅复制语义相符的状态。T0 卷积截断正态 std=0.02，BN 仿射初值 1/0。
原投影卷积输入通道改变，沿用学生构造初值，投影 BN 共享。LIF 的 O_proj 和 CBR 的 offset_out 全零。
B1 方案只读核对，未导入其文件。按相同规则从母版独立重算共享状态，不依赖 B1 训练产物。

本地 Torch 2.7.1+cu118 重建结果为 411 项共享（273 个参数张量共 8,720,421 个参数，另有 138 个缓冲区），146 项独立构造（骨干 143 项和 3 个投影卷积核），无遗漏或额外状态。
按母版键排序，将每个键、冒号、原始连续 CPU 字节的 SHA256 和换行依次拼接，再取 SHA256。共享摘要
`5e72cd8b5662a117cb1b4ee0b3f758f1cb0c39572430cbb11cb20e1e0848a1de`。
B2 全量按自身键计算为 `741a06310f1f21128490a6e4dc1411ce99c8670798af7ae041799d7c49c6d42e`。
服务器重新计算并在启动时比对本机预检值，避免假定不同版本随机数实现完全一致。

数据只复用原目录。Train、Val、Test 分别为 6048/45573、1728/12840、864/6663（图像/框）。
六个相对路径和标签内容指纹由母版函数计算并与归档常量比对，未哈希全部图像像素。不使用 split_manifest.csv。
在独立进程中禁止加载及落盘共享标签缓存，拒绝来源不明的图像 .npy 和需要修复的 JPEG。

## 本地验收

从独立工作树根目录运行。可省略 --data 使用合成 GT，或传原始数据 YAML 核对三份清单并只取两张训练图做小批检查。
`--report` 后给一个未占用的临时文件路径可保留详细结果。测试不产生正式预检通行记录。

```bash
python tools/lcbr_b2.py check --device cpu
python tools/lcbr_b2.py check --device 0 --data "$B2_DATA"
python tools/check_lcbr_b2_ops.py
python tools/lcbr_b2.py complexity
```

Windows，Python 3.9.25，Torch 2.7.1+cu118，RTX 2060。CPU 合成及真实训练小批、GPU 真实训练小批（2 图 6 框）均通过。
对 13 个 PConv 独立核对旁路逐元素一致、输入未改写、梯度有限非零，另用 640 逐层 hook 验证分支、实际通道和输出。
AdamW 包含 359 个参数张量（骨干 83），每个出现一次。GPU FP32 两步损失约 73.51、56.43，AMP 约 73.44、56.33。
首步零初始化投影已有梯度，LIF 和 CBR 的上游梯度均从零变为非零。骨干首步最大改变量约 0.000500008。
空目标 FP32 反向、临时保存重载和 FP32 融合检查通过。原诊断协议跟踪实际 Top-K，并用固定查询重放。
CPU、CUDA 候选均一致，框最大误差分别为 2.98e-8、5.96e-8。
另以合成数据检查 Trainer 保存和恢复、缓存隔离、预检拒绝、原生独立验证路径、归档回读和防覆盖。
这些是有限工程测试，未跑正式训练、独立 Val/Test 或服务器速度测试。

| 模型 | 未融合参数 | 融合参数 | 融合后 GFLOPs |
|---|---:|---:|---:|
| T0 骨干 | 2,216,020 | 2,211,180 | 未单独测量 |
| B2 整网 | 11,079,801 | 10,870,161 | 29.9234416 |
| 同机母版复核 | 20,149,765 | 19,944,965 | 58.7091056 |

nc=1、融合后 FP32、实际 1×3×640×640 前向、ultralytics-thop 2.1.6，按 2×MACs 计。B2 为 14,961,720,800 MACs。
模块钩子可能漏计函数式注意力、grid_sample、Haar、拼接、插值与残差相加。骨干合并 17 个 Conv-BN 对，主检测路径沿用原融合。
保留 3 个骨干输出 BN、第 16 层 LIF BN 和检测头的 3 个输入投影 BN。

## AutoDL 操作

使用已配好的 Linux CUDA 环境与 tmux。历史环境为 Python 3.10.13、Torch 2.1.2+cu121。先从交付记录取得完整 SHA，
通过环境变量传入。以下命令只拉取 B2，不切换共享仓库或既有工作树。首次创建工作树前核实目标路径未被占用。
若已有本实验工作树，保留其内容并单独核对路径、HEAD 和状态。浅克隆必须有父提交对象。

```bash
set -euo pipefail
export B2_ROOT=/root/autodl-tmp/projects/LCBR-DETR-KD
export B2_PYTHON=/root/miniconda3/envs/rtdetr/bin/python
export B2_DATA=/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml
export B2_DEVICE=0
: "${B2_SHA:?export B2_SHA from the delivery record}"
branch=exp-lcbr-kd-fasternet-t0-v1
repo="$B2_ROOT/repo"
wt="$B2_ROOT/worktrees/fasternet-t0"
mkdir -p "$B2_ROOT/worktrees"
if [ ! -e "$repo" ]; then
    git clone --no-checkout --single-branch --branch "$branch" https://github.com/supershaojie/concrete-crack-rtdetr.git "$repo"
fi
git -C "$repo" remote get-url origin
git -C "$repo" fetch --no-tags origin "refs/heads/$branch:refs/remotes/origin/$branch"
test "$(git -C "$repo" rev-parse "refs/remotes/origin/$branch")" = "$B2_SHA"
test "$(git -C "$repo" rev-parse "$B2_SHA^")" = a0459d6a652cb702699087c88fa39a3e4c4087ec
if [ ! -e "$wt" ]; then git -C "$repo" worktree add --detach "$wt" "$B2_SHA"; fi
cd "$wt"
test "$(git rev-parse HEAD)" = "$B2_SHA"
test -z "$(git status --porcelain)"
bash tools/autodl_lcbr_b2.sh preflight
```

若当前环境 THOP 版本不符，可显式准备独立目录，无须修改基础环境。准备后重新执行预检。每次调用均保留相同的环境变量。

```bash
export B2_DEPS="$B2_ROOT/deps/lcbr_b2_fasternet_t0_v1/thop216"
"$B2_PYTHON" -m pip install --no-deps --target "$B2_DEPS" ultralytics-thop==2.1.6
bash tools/autodl_lcbr_b2.sh preflight
```

预检检查 CUDA、导入、Git、配方、指纹、重建、640 完整检查、AMP，以及临时真实 Trainer 的单批 B16/640 前反向和优化器容量。
不会进入 epoch 循环。只有预检退出码为 0 且 gate.json 显示 passed 后才可单独启动。worker 通过同一实验锁校验预检文件哈希及计划。
启动和恢复进入独立 tmux 会话，每次命令产生唯一日志。选择一块有足够余量的卡，其他任务可共存。

```bash
id=lcbr_b2_fasternet_t0_v1_e200_b16_seed42
bash tools/autodl_lcbr_b2.sh train
bash tools/autodl_lcbr_b2.sh status
tmux attach -t lcbr_b2_fasternet_t0_v1
```

只在训练中断且上次保存的 CSV、best.pt、last.pt 与记录一致时，单独使用 `bash tools/autodl_lcbr_b2.sh resume`。
拒绝自动查找最近一次训练、无优化器的已完成权重、变更的预检计划和已用尽预算的断点。遇到部分写入、损坏或无有效断点时保留现场。

训练成功后，独立 Val 用于比较，速度与复杂度分开记录。先归档已有结果也可保留后续 Test 的决策空间。

```bash
bash tools/autodl_lcbr_b2.sh val
bash tools/autodl_lcbr_b2.sh complexity
bash tools/autodl_lcbr_b2.sh speed
bash tools/autodl_lcbr_b2.sh pack
```

仅在方案冻结并明确决定执行 Test 后使用以下命令。再次打包使用新的文件名。

```bash
bash tools/autodl_lcbr_b2.sh test --frozen
bash tools/autodl_lcbr_b2.sh pack
```

独立评估均使用同一 best.pt 及 SHA256。FP32，imgsz=640，batch=16，workers=0，conf=0.001，iou=0.7，
max_det=300，augment=False，rect=False，seed=42。沿用 corrected_sorted_conf_mask_v1，记录 mAP50、AP75、mAP50–95，
P/R 取各自平滑 F1 曲线的最大值工作点。速度为常驻 GPU 张量的融合 FP32 纯前向，预热 20 批，计时 100 批。
batch 1 每次同步统计平均、P50、P95 延迟，batch 16 整段同步报告图像/秒，两者均记录峰值显存。

| 位置（相对 B2_ROOT） | 内容 |
|---|---|
| `runs/$id/` | 训练 args.yaml、results.csv、weights/best.pt 和 last.pt |
| `outputs/$id/` | 预检报告、初始化、环境、实际配方、指纹、checkpoint.json 实际完成轮次及权重哈希、val/test/speed |
| `logs/$id/` | 每次命令独立日志 |
| `locks/$id.lock` | Linux 进程锁，进程结束时内核释放 |
| `downloads/` | 按 ID 和时间区分的 ZIP、成员 MANIFEST.json 与包外 SHA256 |
