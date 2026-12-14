---
tags:
- lerobot
- robotics
- so101
- imitation-learning
---

# sheep_v1 · SO-101 小羊入篮示范

单任务、双相机、主从遥操作数据，原任务文本为 `Put the sheep into the basket`。操作者使用 SO-101 Leader 控制 SO-101 Follower，完成接近、夹持、搬运、放置和撤爪动作。该版本用于训练本项目的 ACT 策略。

| 属性 | 值 |
|---|---|
| 格式 | LeRobotDataset v3.0，`so_follower` |
| 规模 | 50 条示范，16,515 帧，名义频率 30 Hz |
| 时长 | 共约 550.5 秒，单条 220–576 帧，中位数 311.5 帧 |
| 视角 | `observation.images.wrist`、`observation.images.top`，各 1280 × 720，AV1 编码 MP4 |
| 记录 | `observation.state` 为实测关节位置，`action` 为遥操作目标，各为 float32[6] |
| 划分 | 50 条均用于原训练，无独立验证集和测试集 |

前五维依次为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll` 的角度，最后为 `gripper` 的标定开度。文件内每项关节名以 `.pos` 结尾。角度以度计，开度按 0–100 表示。

## 数据组织

- `data/` 包含 4 个 Parquet 分片，记录逐帧数值、时间戳、帧号、示范索引、全局索引与任务索引。
- `meta/` 包含特征描述、统计量、任务表和各示范的行范围与视频偏移。
- `videos/` 包含 4 个腕部和 5 个俯视视频分片。各路独立分片，读取时按示范元数据定位。

较早的试录、清洗前备份和策略运行录像均未并入此数据集。场景集中于单个玩偶、容器和固定设备。换相机、标定或初始姿态时需要重新评估。视频呈现实验现场，对外分发前需复查画面与授权。

[LeRobotDataset v3.0 格式](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
