---
library_name: lerobot
tags:
- lerobot
- act
- imitation-learning
- so101
- robotics
---

# ACT · SO-101 小羊入篮

这是一个单臂、双相机的模仿学习策略。任务是从桌面夹起毛绒小羊，将它放进编织篮，松爪后撤离。模型绑定本项目的关节标定和观察视角，不能保证在新摆位或不同硬件上完成任务。

## 输入与输出

每次观察包括 `observation.images.wrist` 和 `observation.images.top` 两路 RGB 图像，每路 3 × 720 × 1280，以及 `observation.state` 的 6 个实测位置。状态和动作以同一顺序排列。

```text
shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos,
wrist_flex.pos, wrist_roll.pos, gripper.pos
```

前五维以度为单位，最后一维为 0–100 的夹爪开度。策略给出 100 × 6 个绝对位置目标，训练记录频率为 30 Hz。预处理器和后处理器的 JSON 与 safetensors 需配套保存。模型没有文本输入。原始回归值可能超出物理范围，使用前先进行离线核查。

## 训练与评估

使用本地 `sheep_v1` 全部 50 条双视图示范，共 16,515 帧。ResNet-18 视觉骨干与 ACT，隐藏维度 512，8 个注意力头，4 层编码器，1 层解码器，潜变量维度 32，KL 权重 10。Mac MPS 训练，batch size 4，AdamW，视觉骨干学习率 1e-5，其余参数 5e-6，累计 50,000 步。`model.safetensors` 的 SHA-256 如下。

```text
c2b463d23b4f941e8e12b5bcda60e68b0ed1e9e75dafe31c4183c4266bfb5fb2
```

下表为反归一化后、每段 100 步的平均绝对误差。每条示范的权重相同。

| 来源 | 示范数 | 窗口数 | 五关节 | 夹爪 |
|---|---:|---:|---:|---:|
| 训练集 | 50 | 139 | 3.69° | 3.35 |
| 较早采集的同任务示范 | 4 | 19 | 21.69° | 18.96 |

较早示范的起始姿态与节奏都有差异。训练时未预留独立验证集。现有六段实机录像只能用于案例分析，其中两段确认入篮，两段未入篮，两段结尾不足以判定。只有一段有指向 `last` 的明确命令记录，不宜据此估计本模型的实机成功率。

[ACT 原论文](https://www.roboticsproceedings.org/rss19/p016.html) · [LeRobot ACT](https://huggingface.co/docs/lerobot/act)
