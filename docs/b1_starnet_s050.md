# B1 · StarNet-S050 + 原 LIF-Down + CBR

实验 ID 为 `lcbr_b1_starnet_s050_v1_e200_b16_seed42`，只做 crack 单类监督训练。
母版 `codex/rtdetr-c19-lif-v1` 固定在 `a0459d6a652cb702699087c88fa39a3e4c4087ec`，
tree 为 `f0733a0224d6412fef8c33b42871d2035f9eb5a1`。新分支为 `exp-lcbr-kd-starnet-s050-v1`。
本次交付未在 AutoDL 启动训练，未产生独立 Val、Test 或正式速度指标。

## 模型与来源

[作者源码](https://github.com/ma-xu/Rewrite-the-Stars/blob/f5b6085e9a5577dec3804a8a0a3933bca6c6c7a3/imagenet/starnet.py#L22-L80)
和 [S050 工厂](https://github.com/ma-xu/Rewrite-the-Stars/blob/f5b6085e9a5577dec3804a8a0a3933bca6c6c7a3/imagenet/starnet.py#L124-L126)
对应源码 blob `2e37aa376c39c457e22df05cd5a363701d7452ad`。
[Apache-2.0 声明](../ultralytics-main/ultralytics/nn/modules/starnet_s050.LICENSE) 随模块保留。
[作者答复](https://github.com/ma-xu/Rewrite-the-Stars/issues/8) 与 [timm 型号表](https://huggingface.co/docs/timm/main/models/starnet#architectures)
均未提供本实验可用的 S050 预训练权重。工厂直接构造网络。实现不依赖 timm，不下载权重。

[模型 YAML](../ultralytics-main/ultralytics/cfg/models/rt-detr/rtdetr-starnet-s050-cbr-lif-down.yaml) 固定宽度和深度。
Stem 使用 3×3/2 ConvBN 和 ReLU6。四次 3×3/2 下采样后各有 1、1、3、1 个 Block。
每块先做带 BN 的 7×7 深度卷积，用双 1×1 将通道扩展到三倍，计算 ReLU6(f1) × f2。
再经带 BN 的 1×1 投影、无 BN 的 7×7 深度卷积并加回输入。drop path 为 0。
35 个卷积均保留 bias，骨干 BN 保持 PyTorch 默认 eps=1e-5、momentum=0.1。
去除分类 norm、池化及全连接层。一个前向中每阶段执行一次。

### 640 输入逐层对应表

两网均由仓库 RTDETRDetectionModel 按 nc=1 实测。表中尺寸省略批维，C×S² 代表 C×S×S。
来源列给出绝对层号。原 0–3 的三卷积和池化由新 stem 与 Stage 1 下采样共同替代。

| 母版层 | 来源 | 母版输出 | B1 层 | 来源 | B1 输出 | B1 算子 | B1 参数 |
|---|---|---|---|---|---|---|---:|
| 0 | 图像 | 32×320² | 0 | 图像 | 32×320² | Stem | 960 |
| 1 | 0 | 32×320² | — | — | — | 移除 | — |
| 2 | 1 | 64×320² | — | — | — | 移除 | — |
| 3 | 2 | 64×160² | — | — | — | 无独立池化 | — |
| 4 | 3 | 64×160² | 1 | 0 | 16×160² | Stage 1 | 8,736 |
| 5 | 4 | 128×80² | 2 | 1 | 32×80² | Stage 2 | 17,472 |
| 6 | 5 | 256×40² | 3 | 2 | 64×40² | Stage 3 | 150,528 |
| 7 | 6 | 512×20² | 4 | 3 | 128×20² | Stage 4 | 235,776 |
| 8 | 7 | 256×20² | 5 | 4 | 256×20² | P5 投影 | 33,280 |
| 9 | 8 | 256×20² | 6 | 5 | 256×20² | AIFI | 789,760 |
| 10 | 9 | 256×20² | 7 | 6 | 256×20² | Y5 | 66,048 |
| 11 | 10 | 256×40² | 8 | 7 | 256×40² | 上采样 | 0 |
| 12 | 6 | 256×40² | 9 | 3 | 256×40² | P4 投影 | 16,896 |
| 13 | 11,12 | 512×40² | 10 | 8,9 | 512×40² | 拼接 | 0 |
| 14 | 13 | 256×40² | 11 | 10 | 256×40² | RepC3 | 657,920 |
| 15 | 14 | 256×40² | 12 | 11 | 256×40² | Y4 | 66,048 |
| 16 | 15 | 256×80² | 13 | 12 | 256×80² | 上采样 | 0 |
| 17 | 5 | 256×80² | 14 | 2 | 256×80² | P3 投影 | 8,704 |
| 18 | 16,17 | 512×80² | 15 | 13,14 | 512×80² | 拼接 | 0 |
| 19 | 18 | 256×80² | 16 | 15 | 256×80² | RepC3 / P3 | 657,920 |
| 20 | 19 | 256×40² | 17 | 16 | 256×40² | LIFDown | 611,440 |
| 21 | 20,15 | 512×40² | 18 | 17,12 | 512×40² | 拼接 | 0 |
| 22 | 21 | 256×40² | 19 | 18 | 256×40² | RepC3 / P4 | 657,920 |
| 23 | 22 | 256×20² | 20 | 19 | 256×20² | Conv /2 | 590,336 |
| 24 | 23,10 | 512×20² | 21 | 20,7 | 512×20² | 拼接 | 0 |
| 25 | 24 | 256×20² | 22 | 21 | 256×20² | RepC3 / P5 | 657,920 |
| 26 | 19,22,25 | 300×5 | 23 | 16,19,22 | 300×5 | RTDETRDecoderCBR | 3,963,573 |

缓存层为 2、3、7、8、12、13、16、19、22。AIFI 采用 FFN 1024、8 头。
LIF 的 256×80² 输入下采样到 256×40²，原残差在 BN 前相加。CBR 取第 16 层的 256×80² 融合特征，
末层查询为 300×256，精修前后框均为 300×4。Decoder 保留 3 层、8 头、4 采样点与 300 个普通查询。
原 Hungarian 匹配、VFL、L1、GIoU、辅助与去噪项保持不变。
入口同时核验原 YAML 及 LIF、CBR Git Blob，后两者依次为
`f81c99eaa623b67615307c7c18c1148ffbf7d5d2` 和 `0ee2885f64d529d6563903f4dff34ff3ab137f4e`。

## 初始化、配方和数据

`backbone_init=random`。在两个独立的 CPU RNG 上下文中分别用 seed 42 构造单类母版和 B1。
按层功能、输入边、模块类型、构造参数、参数或缓冲区身份、后缀与形状核对非骨干状态。
复制 411 项，含 8,720,421 个可训练标量。骨干及三处输入投影卷积核单独初始化 158 项，含 470,816 个标量。
三处投影的 BN 参数和缓冲区共享。LIF O_proj 和 CBR offset_out 为零。
Trainer 跳过外层自动权重选择，由原 get_model 构造学生，再严格载入并比对全部 569 项。
本机初值 SHA256 为 `cebd5c5d482d21c71e2f45de94d1289ec0d397c81decd32541c37e9852baf1b2`。
跨环境以同一环境内重建、预检、正式启动的实测值互验。初始化明细见运行目录 initialization.json。
原生 AdamW 覆盖全部 380 个参数张量，冻结、缺失、重复、意外项均为 0。

历史 training/args.yaml 和 metadata/launch/actual_train_args.yaml 的 SHA256 同为
`31029c8d3bcf0e2dc3cb7107fa7db316f37cd954eba21bf4fc854e2070fc476b`。
[原配方](c19_lif_v1/resolved_formal_config.yaml) 规范化 LF 并还原归档中的 gatefix 模型路径后逐字节匹配。
旧路径仅用于校验。B1 默认共更改 5 个字段，model 指向新 YAML、pretrained=false、project/name/save_dir 隔离输出。
指定数据 YAML 或其他 GPU 时，另记录 data/device 差异。恢复时 model/resume 指向本次 last.pt。
每次构造 Trainer 核对全部 109 个字段的类型和值。初始化差异会影响与历史模型的比较。

保留 200 轮上限、batch 16、640、workers 8、确定性、AMP、patience 50、cos_lr、
AdamW、lr0 0.0005、lrf 0.01、momentum 0.937、weight_decay 0.0001、warmup 5 轮以及全部增强。
禁用自动减 batch 和异常自动换权重。AMP 自检使用一次性 B1 副本，关闭外部日志集成与在线资源查找。
数据按原目录读取，缓存只在进程中使用，屏蔽共享标签缓存、图像缓存及 JPEG 自动修复。
[核验配置](../configs/b1_inventory.json) 只含计数和 6 个指纹。Train、Val、Test 的图像/框数分别为
6048/45573、1728/12840、864/6663。核对路径和标签字节，未对图像像素做哈希。不使用 split_manifest.csv。

## 本地验收

Windows、Python 3.9.25、Torch 2.7.1+cu118、RTX 2060 6 GiB。可在仓库根执行下列本地检查。
`--data` 可选，省略时只做模型、合成样本及打包检查。check 不创建服务器预检通过标记。

```bash
python -B tools/lcbr_b1.py check --sha "$(git rev-parse HEAD)" --root "$(mktemp -d)" --data /absolute/path/crack.yaml
```

| nc=1 模型 | 骨干未融合 | 骨干融合后 | 整网未融合 | 整网融合后 | 整网 GFLOPs |
|---|---:|---:|---:|---:|---:|
| C19 + LIF | 11,199,968 | 11,199,968 | 20,149,765 | 19,944,965 | 58.7091056 |
| B1 | 413,472 | 411,456 | 9,191,237 | 8,984,421 | 25.6806000 |

实测融合后 FP32 单次 1×3×640×640，ultralytics-thop 2.1.6 的 MACs × 2，不按比例外推。
B1 实测 12,840,300,000 MACs。融合 StarNet ConvBN、常规 Conv 和 RepConv，保留 LIF 与头内三处 BN。
母版原 ConvNormLayer 保留。参数直接按模型张量统计。THOP 未完整覆盖函数式乘法、注意力矩阵运算、Haar 和 grid_sample。

CPU 与 CUDA 的 FP32 前向、两步反传、空目标、重载和融合通过。CUDA AMP 两步及空目标通过。
首步两处输出投影有梯度，零初始化使上游首步为零，次步均非零。
640 下逐项核对原生无效锚点掩码与参考框正无穷，真实输出有限。Top-K 截止存在并列，
按候选 ID 对齐并固定 ID 重放，另复用原 160×192 张量诊断。未依赖其他分支的历史对象。
Windows 容量试验仅将 workers 设为 0，读取真实训练图像，完成一次 B16/640 AMP 前后向，无优化器更新。
合成单图 Val、检查点恢复、计时路径与压缩包回读只用于验证代码。正式 Linux 多进程、独立 Val/Test、速度及完整归档待服务器执行。

本机验收数据取自一次有合法 GT 的临时模型测试。各项值用于检查计算路径，不能作为精度指标。

| 模式 | 第一步总损失 | 第二步总损失 | 空目标损失 | 融合框最大绝对差 | 分类 logits 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 129.302002 | 66.758133 | 298.189178 | 8.94e-8 | 9.54e-7 |
| CUDA FP32 | 127.664795 | 66.711418 | 258.318207 | 1.12e-8 | 7.15e-7 |
| CUDA AMP | 127.898117 | 67.329376 | 262.766998 | 未测 | 未测 |

## AutoDL 操作

以下在服务器 Bash 中由操作者执行。先将 B1_SHA 替换成交付的完整 SHA。
主仓库目录可复用同一 origin 的独立 repo。若目标工作树已存在，先只读核查归属和 HEAD，
不要覆盖。下列命令用于新工作树。

```bash
set -euo pipefail
export B1_SHA='<交付的40位提交SHA>'
export B1_ROOT=/root/autodl-tmp/projects/LCBR-DETR-KD
export B1_PYTHON=/root/miniconda3/envs/rtdetr/bin/python
export B1_DEVICE=0
export B1_DATA=/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml
branch=exp-lcbr-kd-starnet-s050-v1
origin=https://github.com/supershaojie/concrete-crack-rtdetr.git
repo="$B1_ROOT/repo"
wt="$B1_ROOT/worktrees/starnet-s050"
mkdir -p "$B1_ROOT"/{worktrees,runs,outputs,logs,downloads}
if [[ ! -e "$repo" ]]; then
    git clone --no-checkout --single-branch --branch "$branch" "$origin" "$repo"
fi
test "$(git -C "$repo" remote get-url origin)" = "$origin"
git -C "$repo" fetch --no-tags origin "refs/heads/$branch"
test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$B1_SHA"
git -C "$repo" worktree add --detach "$wt" "$B1_SHA"
cd "$wt"
test "$(git rev-parse HEAD)" = "$B1_SHA"
command -v tmux
"$B1_PYTHON" -c 'import torch,thop; print(torch.__version__,torch.version.cuda,thop.__version__)'
```

若环境的 ultralytics-thop 版本不符，可只在项目内安装指定版本。B1_DEPS 在本次实验所有命令中都要保持一致。

```bash
export B1_DEPS="$B1_ROOT/deps/starnet-s050-thop216"
"$B1_PYTHON" -m pip install --no-deps --target "$B1_DEPS" ultralytics-thop==2.1.6
```

默认数据根为 `/root/autodl-tmp/projects/Crack_RTDETR/datasets/crack_det`。
迁移时指定 B1_DATA，YAML 需使用绝对 path、images/train、images/val、images/test 及 `names: {0: crack}`。
预检执行模型测试、数据指纹、原生 Trainer 初始化及真实 AMP B16/640 容量检查，记录 Python、Torch、CUDA、GPU、
导入路径和提交。预检不会调度训练。**服务器 preflight 返回成功且 status 中 gate 为 PASSED 后才允许启动。**

```bash
bash tools/autodl_b1.sh preflight
bash tools/autodl_b1.sh status
```

正式启动时选择 start。只有中断且已保存未完成的完整轮次才选择 resume，两者分开执行。

```bash
bash tools/autodl_b1.sh start
bash tools/autodl_b1.sh status
tmux attach -t lcbr_b1_starnet_s050_v1_e200_b16_seed42
```

```bash
bash tools/autodl_b1.sh resume
```

start/resume 只负责投递同名 tmux 会话，实际运行状态以 status、日志及退出码为准。
Linux 文件锁按实验 ID 隔离，无需独占 GPU。启动前重查环境、数据、预检文件哈希和固定 SHA。
恢复时只接收本次已核验的 last.pt，使用原生 EMA、优化器、GradScaler、轮次恢复，另恢复早停状态。
原生断点不保证随机增强序列逐位延续。遇到损坏的半轮记录、已被剥离优化器的最终权重或输出目录冲突时停止，
保留现场。completed.json 记录实际完成轮次和最终哈希。

训练内原生 Val fitness 选择 best.pt。完成后依次执行独立 Val、复杂度、速度和打包。
预检阶段已经记录复杂度，独立 complexity 命令可单独复测。

```bash
bash tools/autodl_b1.sh val
bash tools/autodl_b1.sh complexity
bash tools/autodl_b1.sh speed
bash tools/autodl_b1.sh pack
```

方案冻结后才执行以下命令。没有 Test 时 pack 保留独立 Val，之后可以生成另一个含 Test 的新包。

```bash
bash tools/autodl_b1.sh test --frozen
bash tools/autodl_b1.sh pack
```

独立 Val/Test 锁定同一 best.pt 的 SHA256、数据、配置和提交。使用 FP32、640、batch 16、workers 0、
conf 0.001、iou 0.7、max_det 300、augment=false、rect=false、seed 42。
应用 `corrected_sorted_conf_mask_v1`。统计 mAP50、AP75、mAP50–95 和逐阈值 AP。
P/R 与置信度取各集合自身平滑平均 F1 最大处。速度使用融合 FP32、GPU 常驻输入，预热 20 次后测 100 次。
batch 1 每次同步，batch 16 整段同步，分别记录平均延时、吞吐和峰值分配显存，不含读盘及后处理。

`$B1_ROOT` 下以实验 ID 隔离 runs、outputs、logs、cache。runs 下包含 args.yaml、initialization.json、
results.csv 和 weights/{best,last}.pt。outputs 下按动作和 UTC 时间留存报告，val.json/test.json/speed.json
记录报告相对路径及 SHA256。downloads 下的归档以实验 ID 和时间命名，内含 MANIFEST.json，
回读校验每项后写入外部 .sha256。无操作会自动运行独立 Test。
