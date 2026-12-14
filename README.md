# SO-101 小羊入篮 · ACT 训练与真机评估

用 SO-101 主从臂录制示范，在 Mac mini 上训练 Action Chunking Transformer（ACT），再由 Windows 端的单台从臂依据双相机画面完成抓放。正式训练集为 **50 段、16,515 帧**。最终检查点为 **50,000 步**。

[英文研究稿 PDF](paper/pdf/ACT_SO101_Workshop.pdf) · [论文源码](paper/main.tex) · [结果表](paper/data/) · [文件与依赖说明](INDEX.md)

**离线复核**　用 Python 3.9 或更新版本，在仓库根目录运行下面的命令。只用标准库，不需要机械臂、训练集或模型权重。

```bash
python paper/reproduce.py
```

程序复算统计表和夹爪开合事件。六段录像中有两段可确认入篮，两段未入篮，两段证据不足。这些录像不能用来估计整体成功率。

| 初始摆位 · 0 | 接近 · 149 | 抬升 · 178 | 放置 · 245 | 撤爪 · 298 |
|:---:|:---:|:---:|:---:|:---:|
| ![小羊在篮外](paper/figures/r0-top-0.jpg) | ![夹爪接近玩偶](paper/figures/r0-top-149.jpg) | ![玩偶离桌](paper/figures/r0-top-178.jpg) | ![玩偶进入篮内](paper/figures/r0-top-245.jpg) | ![撤爪后留在篮内](paper/figures/r0-top-298.jpg) |
| ![腕部初始图](paper/figures/r0-wrist-0.jpg) | ![腕部接近图](paper/figures/r0-wrist-149.jpg) | ![腕部夹持图](paper/figures/r0-wrist-178.jpg) | ![腕部松爪图](paper/figures/r0-wrist-245.jpg) | ![腕部撤离图](paper/figures/r0-wrist-298.jpg) |

图中为同一段实机记录 R0。第一行是俯视，第二行是腕部。数字为从 0 开始的记录帧号。

> 这里保留训练脚本、脱敏配置、逐窗口误差和论文插图。训练与实机部分记录原实验的做法，需自行准备合适的设备、软件环境及私有数据。

## 1. 目标

模型可以学到合爪的时机，但“合爪后再打开”也会出现在空抓或放偏时。这里把任务拆成三个可观察阶段。

1. **抓取**　从臂接近玩偶，合爪后能将其带离桌面。
2. **搬运**　玩偶随夹爪移动到篮子上方。
3. **放置**　夹爪松开并撤离，篮子仍支撑玩偶的躯干，直到录像结束。头部或四肢可以露出篮沿。

本项目同时回答两个问题。模型能多准确地预测人工示范的关节目标？实机录像能否确认放置成功？第 7 节分开报告这两类证据。

## 2. 硬件配置

| 组件 | 本次配置 | 作用 |
|---|---|---|
| 主臂 | SO-101 Leader，`leader_01`，COM18 | 只在遥操作采集时使用 |
| 从臂 | SO-101 Follower，`follower_01`，COM17 | 五个臂关节和一个夹爪，6 个 STS3215 舵机 |
| 腕部相机 | `wrist`，本次成功运行映射为 0 | 观察夹爪接触、夹持、松开 |
| 俯视相机 | `top`，本次成功运行映射为 1 | 观察玩偶、篮子和末端的相对位置 |
| 采集与部署 | Windows，Intel Core Ultra 7 155H，CPU 推理，LeRobot 0.7.0 | 两路 OpenCV，1280 × 720，MJPG，目标 30 Hz |
| 训练 | Mac mini M4，16 GB 统一内存，PyTorch MPS | 训练脚本开启 MPS 算子回退，batch size 4 |

主机规格依据本机记录和 训练环境记录，MPS、批量大小等另与保存的配置核对。没有记录独立的相机型号。硬件与标定可参考 [Hugging Face SO-101 指南](https://huggingface.co/docs/lerobot/so101)。

**真机注意事项。** 下文录制和评估命令都会连接电机，连接阶段就可能改变扭矩。先确认机座固定、运动与可能下落范围无人、可从范围外切断电源。重新连接后要核对串口、标定 ID、双相机角色及方向。通信或扭矩异常时停止并断电检查，勿直接重试。只读检查不能验证带载状态。[设备安全说明](https://wiki.seeedstudio.com/lerobot_so100m_new/)

## 3. 模型配置

模型依据[原始 ACT 论文](https://www.roboticsproceedings.org/rss19/p016.html)与 [LeRobot ACT 实现](https://huggingface.co/docs/lerobot/act)。数值来自 [model_config.json](evidence/model_config.json) 和 [隐去用户名的训练配置](evidence/train_config.redacted.json)。

| 项目 | 参数 |
|---|---|
| 单次观测 | `n_obs_steps=1`，腕部和俯视各一帧 RGB 图像，外加 6 维关节状态 |
| 图像 | 每路输入 `[B, 3, 720, 1280]`，共享 ResNet-18，ImageNet-1K V1 初始化 |
| Transformer | 隐藏维 512，8 个注意力头，编码器 4 层，解码器 1 层，前馈层 3200，ReLU，dropout 0.1 |
| CVAE | 训练时使用，潜变量 32 维，变分编码器 4 层，KL 权重 10。推理时使用零潜变量 |
| 预测动作 | `[B, 100, 6]`，`chunk_size=100`，`n_action_steps=100`，时间集成关闭 |
| 预处理 | 图像、状态、动作均采用均值和标准差归一化，图像使用 ImageNet 统计量，图像增强关闭 |
| 损失 | 有效动作元素的平均绝对误差加上 10 倍 KL 散度，忽略片尾填充项 |

状态和动作的分量顺序一致。前五维为角度，单位是度。最后一维为夹爪开度，0 表示闭合端，100 表示张开端。

```text
shoulder_pan.pos → shoulder_lift.pos → elbow_flex.pos
→ wrist_flex.pos → wrist_roll.pos → gripper.pos
```

`observation.state` 是当时的实测值，`action` 是目标位置。输出经过反归一化后表示绝对目标，不能再累加到读数上。在此配置下，同步推理每批计划 100 步，按 30 Hz 名义上覆盖约 3.33 秒。实际指令间隔还受相机、推理与串口耗时影响。该策略没有语言输入，任务字符串作为数据标签保留。

## 4. 训练集的录制命令与文件格式

### 4.1 原始采集入口

原实验的外部脚本 `record_dataset.py` 先预览 0、1 两路画面。选中能看到夹爪的腕部视角后，它把另一路映射为俯视，再调用 `lerobot-record`。脚本里的原始参数为 50 段、每段上限 25 秒、段间复位 15 秒。旧笔记中另有其他建议值，这里以录制脚本和落盘数据为准。原任务标签为 `Put the sheep into the basket`，末尾没有句号。

原实验的采集程序位于独立的实验室工具目录，未随仓库分发。[可选入口](record_dataset.sh) 通过环境变量 `SO101_LAB_SCRIPTS` 定位该目录。下一节给出了使用 LeRobot 采集的命令，示例中数据路径相对于当前工作目录。

### 4.2 等价的录制命令

示例采用独立数据集名。执行前先核对相机映射。PowerShell 的反引号必须是每行最后一个字符。

```powershell
$bin = "$HOME\.conda\envs\lerobot\Scripts"
$name = "sheep_v2"
$root = "$PWD/datasets/$name"
if (Test-Path $root) { throw "请选择未使用的数据集目录" }
$cams = "{wrist: {type: opencv, index_or_path: 0, width: 1280, height: 720, fps: 30, fourcc: 'MJPG', backend: DSHOW, warmup_s: 3}, top: {type: opencv, index_or_path: 1, width: 1280, height: 720, fps: 30, fourcc: 'MJPG', backend: DSHOW, warmup_s: 3}}"
& "$bin\lerobot-record.exe" `
  --robot.type=so101_follower --robot.port=COM17 --robot.id=follower_01 `
  --robot.cameras="$cams" `
  --teleop.type=so101_leader --teleop.port=COM18 --teleop.id=leader_01 `
  --dataset.repo_id="$name" --dataset.root="$root" `
  --dataset.num_episodes=50 --dataset.episode_time_s=25 --dataset.reset_time_s=15 `
  --dataset.fps=30 --dataset.single_task="Put the sheep into the basket" `
  --dataset.push_to_hub=false --display_data=true --play_sounds=false
```

### 4.3 LeRobotDataset v3.0 目录

```text
datasets/sheep_v1/
├── data/chunk-000/file-000.parquet … file-003.parquet
├── meta/
│   ├── info.json
│   ├── stats.json
│   ├── tasks.parquet
│   └── episodes/chunk-000/file-000.parquet … file-003.parquet
└── videos/
    ├── observation.images.wrist/chunk-000/file-000.mp4 … file-003.mp4
    └── observation.images.top/chunk-000/file-000.mp4 … file-004.mp4
```

| 数据 | 格式和内容 |
|---|---|
| `data/*.parquet`（分片目录下） | 每行一帧。状态和动作均为 `float32[6]`，另有 `timestamp`、`frame_index`、`episode_index`、`index`、`task_index` |
| `meta/info.json`、`stats.json` | 特征顺序、视频编码、采样率、路径模板及训练所用统计量 |
| `meta/tasks.parquet` | 任务索引到英文标签的映射，正式集只有一个任务 |
| `meta/episodes/` | 每段的全局行范围、长度，以及各相机视频分片和时间偏移 |
| `videos/` | 训练集实际存为 AV1 编码 MP4，1280 × 720、30 fps。相机采集时的 MJPG 是输入格式。实机评估录像使用 H.264 |

两路录像的分片数量可以不同。取某段第 `k` 帧时，先查该段的 `dataset_from_index + k`，再用每个视角自己的 `from_timestamp + k/30` 定位画面。第 0 段有 429 帧，表中范围为 `[0,429)`，两个视角均从 0 秒开始。参见 [LeRobotDataset v3.0 说明](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)。

正式集共 20 个文件，50 段，16,515 帧，每段 220 至 576 帧，折合约 9 分 10.5 秒的名义记录长度。全部用于训练。清洗前的 27 段备份、`test_run`、`sheep_test`、`sheep_test1` 和六份 rollout 均不属于这 50 段。

## 5. 训练过程与训练命令

### 5.1 从头训练

把 `datasets/sheep_v1` 整个目录放到 Mac 项目的 `datasets/` 下，保留第 4 节的层级。准备好装有 LeRobot 的 `$HOME/.venvs/lerobot` 环境和视觉骨干缓存。原始入口为 [train_act.sh](train_act.sh)，在全新项目中可用 `bash train_act.sh sheep_v1`。已有训练结果时，使用下面的等价训练参数，单独写到 `act_sheep_v1_repro`。两种入口选一个即可。

```bash
# 在仓库根目录运行
source "$HOME/.venvs/lerobot/bin/activate"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/pretrained/torch"
lerobot-train \
  --dataset.repo_id=sheep_v1 \
  --dataset.root="$PWD/datasets/sheep_v1" \
  --policy.type=act \
  --output_dir="$PWD/outputs/act_sheep_v1_repro" \
  --job_name=act_sheep_v1_repro \
  --policy.device=mps \
  --policy.push_to_hub=false \
  --steps=50000 --batch_size=4 --save_freq=5000 \
  --policy.optimizer_lr=5e-6 \
  --trackio.enable=false
```

| 设置 | 实际值 |
|---|---|
| 训练输入 | 每个样本用当前双视图与状态监督接下来 100 个目标，片尾补齐并屏蔽 |
| 优化器 | AdamW，β = (0.9, 0.999)，权重衰减 0.0001，梯度范数上限 10 |
| 学习率 | 视觉骨干 0.00001，其他参数 0.000005，未配置学习率调度器 |
| 运行 | 随机种子 1000，4 个数据加载进程，batch size 4，未开启 AMP |
| 数据划分 | 正式集 50 段全部参与训练，当时没有单独留出验证集 |
| 保存间隔 | 原脚本每 5,000 步保存。末段配置为每 1,000 步保存 |

### 5.2 断点续训

[续训脚本](resume_act.sh) 从仓库根目录解析数据和检查点路径。它检查重复进程、解析 `last`、检查必要文件，达到 50,000 步就退出。以下展示同一项目下的恢复命令，假定已经完成上述环境初始化、确认原进程退出且检查点完整。迁移机器时先核对 `train_config.json` 中的数据、输出和检查点路径。

```bash
CHECKPOINT_DIR="$(cd "$PWD/outputs/act_sheep_v1/checkpoints/last" && pwd -P)"
lerobot-train \
  --config_path="$CHECKPOINT_DIR/pretrained_model/train_config.json" \
  --resume=true --policy.device=mps --batch_size=4 --steps=50000 \
  2>&1 | tee -a "$PWD/outputs/act_sheep_v1/resume.log"
```

`--steps` 指累计目标步数。当前 `last` 已到 50,000 步，无需再执行恢复命令。原工程最后一次从 45,000 步恢复，余下 5,000 步用时 **2 小时 35 分 50 秒**。该时长只覆盖最后一段。

### 5.3 读训练日志

本地训练日志 `resume.log` 的末行记录训练结束。50,000 次更新，每次 4 个样本，共约 200,000 次样本抽取，折合 12.11 遍正式集。末次日志的训练 loss 为 **0.123**，其中 L1 为 0.110，KL 为 0.001。分项分别取整到三位小数，代回公式可能与总值有差异。归一化空间中的损失不能直接解释为关节角度或成功率。

[日志指标摘录](evidence/resume_metrics.csv) 有 152 行，从记录的第 4.89 遍开始，包含多次恢复期间的训练日志。开头缺失的区间没有补值。

## 6. 训练 outputs 与归档

本机推理传入 `050000/pretrained_model` 整个目录。`model.safetensors` 长 206,699,768 字节。完整检查点共 11 个文件，619,563,939 字节。整理时逐文件核对了 `last` 与 `050000`，内容一致。见 [SHA-256 摘要](evidence/checkpoint.sha256)。

私有库的 [模型卡](hub/model/README.md) 与 [数据集卡](hub/dataset/README.md) 已备好。[数据文件摘要](evidence/datasets.sha256) 还涵盖较早的 4 条示范和全部 6 段实机记录。

```text
outputs/act_sheep_v1/
├── resume.log
└── checkpoints/
    ├── 005000 … 045000           # 每 5,000 步一份
    ├── 046000 … 049000           # 每 1,000 步一份
    ├── 050000/
    │   ├── pretrained_model/
    │   │   ├── config.json
    │   │   ├── model.safetensors
    │   │   ├── policy_preprocessor.json
    │   │   ├── policy_preprocessor_step_3_normalizer_processor.safetensors
    │   │   ├── policy_postprocessor.json
    │   │   ├── policy_postprocessor_step_0_unnormalizer_processor.safetensors
    │   │   └── train_config.json
    │   └── training_state/
    │       ├── optimizer_param_groups.json
    │       ├── optimizer_state.safetensors
    │       ├── rng_state.safetensors
    │       └── training_step.json
    └── last/
```

- **部署**需要策略权重、网络配置、预处理与后处理配置及对应的统计量。`pretrained/torch/hub/checkpoints/resnet18-f37072fd.pth` 是视觉骨干初始化缓存。最终学到的抓放策略保存在上面的 `model.safetensors` 中。
- **续训**还需训练配置、优化器、随机数状态与步数。`010000`、`015000` 本地副本的优化器文件不完整，`015000` 的策略可用于离线比较。`020000` 的策略文件截断。`045000`、`046000` 有全零权重张量，复用这些版本前应和训练机原件核验。仅凭这些副本无法判断异常发生在哪个环节。
- **归档建议**把最终部署目录存入 Hugging Face 私有模型库，上传前核对 `train_config.json` 内的本机路径。把完整 `sheep_v1` 存入私有数据集仓库，保留其必要的双视角视频。六份实机评估录像连同对应的 `meta/` 和 `data/` 另存私人网盘。完整续训状态在本地和受限备份各保留一份。

## 7. 模型效果与复核

### 7.1 实机是否完成了抓放

**有两段录像能确认小羊入篮。** 在 R0，玩偶于第 178 帧已离桌，第 245 帧可见放入篮内，到第 298 帧夹爪已撤开。下表列出全部六段，帧号从零开始。点末帧可直接看图。

| 记录 | 本地目录 | 帧数 | 末帧 | 观察结果 |
|---|---|---:|---|---|
| R0 | `rollout` | 299 | [298](paper/figures/r0-top-298.jpg) | **入篮**。夹爪撤离后，玩偶留在篮中 |
| R1 | `rollout1` | 220 | [219](paper/figures/r1-top-219.jpg) | **未入篮**。已提起，最终落在篮旁 |
| R2 | `rollout2` | 101 | [100](paper/figures/r2-top-100.jpg) | **未判定**。录像在合爪时结束 |
| R3 | `rollout3` | 201 | [200](paper/figures/r3-top-200.jpg) | **未判定**。到达篮沿，夹爪仍遮挡释放区域 |
| R4 | `rollout4` | 237 | [236](paper/figures/r4-top-236.jpg) | **未入篮**。夹爪撤走，玩偶还在桌上 |
| R5 | `rollout5` | 248 | [247](paper/figures/r5-top-247.jpg) | **入篮**。躯干由篮内支撑，头部露出篮沿 |

每段从两路各抽看 12 帧，并复查关键事件与结尾。R0 对应的命令使用 `last`。其余五份记录缺少可独立核验的权重版本和完整运行参数。这是回顾性案例，六段未必覆盖全部尝试，所以 **2 段入篮、2 段未入篮、2 段未判定** 不能用来估计某个检查点的成功率。

从第 50 帧开始，依次找夹爪开度 ≥20、≤5、≥20 的三个时刻，有 5 段满足，包括 R1、R4 两次未入篮。判断放置要看撤爪后的玩偶位置。[逐段标注](paper/data/outcomes.csv) · [实测开度](paper/data/grippers.csv)

### 7.2 50,000 步的离线预测

从每条示范的第 0 帧开始，每隔 100 帧取一个完整的 100 步片段，最多看前 500 帧。每段只给模型起点的两张图和实测状态。比较反归一化预测与人工目标，分别统计前 10 步和全部 100 步。对照方法把起点实测状态重复到每个未来时刻，只用于离线计算。所有数值均为平均绝对误差，越小越好。

先在同一条示范内平均各片段，再让每条示范权重相同。正式集 50 条共 139 段。较早采集的 `sheep_test` 与 `sheep_test1` 各 2 条，共 19 段。

| 数据 | 步数 | 五关节 · 保持姿态 | 五关节 · ACT | 夹爪 · 保持开度 | 夹爪 · ACT |
|---|---:|---:|---:|---:|---:|
| 正式训练示范 | 10 | 7.77° | **3.73°** | 11.42 | **3.82** |
| 正式训练示范 | 100 | 21.38° | **3.69°** | 16.88 | **3.35** |
| 较早示范 | 10 | **4.30°** | 15.30° | 9.33 | **9.20** |
| 较早示范 | 100 | **17.34°** | 21.69° | 25.51 | **18.96** |

在 4 条较早示范的 100 步预测中，ACT 的夹爪误差全部低于对照，五关节误差全部高于对照。这能解释为什么单看开合顺序容易高估抓放能力。关节目标也可能有多条可行路径，离线误差无法直接判定实际抓取成败。

### 7.3 是否训练过头

三个检查点共同评估的正式集子集为第 0、7、14、21、28、35、42、49 条，共 23 段。另加相同的 4 条较早示范，共比较 42 段。下表仍按示范等权，预测长度均为 100 步。

| 步数 | 训练子集关节 | 较早示范关节 | 训练子集夹爪 | 较早示范夹爪 |
|---:|---:|---:|---:|---:|
| 15,000 | 6.13° | 22.32° | 6.40 | 19.08 |
| 35,000 | 4.54° | 23.24° | 3.84 | 19.06 |
| 50,000 | 3.87° | 21.69° | 3.41 | 18.96 |

原 `compare_act_sheep.py` 的 `--summary` 对每个片段等权，因此 50,000 步输出 3.83° 和 21.92°。上表对每条示范等权得到 3.87° 和 21.69°。第 7.2 节的 3.69° 来自全部 50 条训练示范。

**现有结果不足以判定第 50,000 步过拟合。** 训练误差持续降低，较早示范的关节误差在 35,000 步升高后回落。两组起始姿态也有差异。例如第 15 帧腕部俯仰超过 80° 的比例，较早示范为 4/4，训练集为 1/50。该阈值由事后观察选取。下一轮可按采集批次预留整组新示范，再对相同摆位随机轮换模型，完整记录中止和失败。

**关于停顿。** 同步执行在消费完一组 100 步动作后需要重新推理。旧对照中 50,000 步模型的离线推理中位用时为 1.79 秒。这个数没有计入真机控制全过程。录像帧号无法还原每次发指令的时间，需另记单调时钟、原始目标、实际发送目标及关节反馈，才能区分换批等待、限幅和总线异常。

### 7.4 在本机复核，无需接机械臂

[离线复核程序](paper/reproduce.py) 直接读取 [论文数据](paper/data/)。运行 `python paper/reproduce.py` 可以对照各表的误差、示范长度、实机标注及开合帧号。运行 `python paper/reproduce.py --figures` 会重新写入论文的三份 TikZ 图源。

[论文用逐窗口误差](paper/data/window_scores.csv) 包含最终模型的 158 行和另两个模型各 42 行，共 242 行。[离线推理脚本](evidence/evaluate_final.py) 和 [制表脚本](evidence/build_tables.py) 依赖原工程与私有数据。重新推理请在新的工作副本中保留原始结果，评估脚本发现已有 `final_windows.csv` 会停止。

### 7.5 实机评估命令

以下按留存的 [LeRobot episodic 部署方式](https://huggingface.co/docs/lerobot/v0.7.0/inference) 整理。原 R0 输出目录为 `datasets/rollout`。示例只将输出目录改成带时间的名称，避免覆盖。标签沿用当时的 `Put the sheep into the target area`。它和训练标签措辞不同，ACT 的输入中没有文本。

**执行会连接真机。** 先完成第 2 节检查，核对两路画面和初始摆位。用界面提示控制开始与停止。30 秒是单次时长上限，模型没有自行判断入篮的终止信号。需要离线演示时请用第 7.4 节。

```powershell
$bin = "$HOME\.conda\envs\lerobot\Scripts"
$env:TORCH_HOME = "$PWD\pretrained\torch"
$run = "rollout_" + (Get-Date -Format "yyyyMMdd_HHmmss")
$cams = "{wrist: {type: opencv, index_or_path: 0, width: 1280, height: 720, fps: 30, fourcc: 'MJPG'}, top: {type: opencv, index_or_path: 1, width: 1280, height: 720, fps: 30, fourcc: 'MJPG'}}"
& "$bin\lerobot-rollout.exe" `
  --strategy.type=episodic `
  --policy.path="$PWD/outputs/act_sheep_v1/checkpoints/last/pretrained_model" `
  --robot.type=so101_follower --robot.port=COM17 --robot.id=follower_01 `
  --robot.cameras="$cams" `
  --dataset.repo_id=local/rollout_act_sheep_v1 `
  --dataset.root="$PWD/datasets/$run" `
  --dataset.single_task="Put the sheep into the target area" `
  --dataset.num_episodes=1 --dataset.episode_time_s=30 `
  --dataset.push_to_hub=false --dataset.no_stamp=true `
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 `
  --dataset.rgb_encoder.vcodec=h264 --display_data=true
```
