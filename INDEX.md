# ACT 实验文件与依赖

从 [项目说明](README.md) 或 [论文草稿](paper/pdf/ACT_SO101_Workshop.pdf) 开始。原始录像与模型保留在单独的私有归档中。

## 只用本仓库

| 目标 | 文件 |
| --- | --- |
| 复算表格和开合帧号 | [paper/reproduce.py](paper/reproduce.py) 使用 Python 标准库，在仓库根目录运行 `python paper/reproduce.py` |
| 查看原始统计输入 | [逐窗口误差](paper/data/window_scores.csv)、[示范长度](paper/data/demonstrations.csv)、[夹爪曲线](paper/data/grippers.csv)、[逐段标注](paper/data/outcomes.csv) |
| 对照多个训练步数 | [三个检查点共用的 42 个窗口](evidence/checkpoint_comparison.csv) 和 [最终检查点 158 个窗口](evidence/final_windows.csv) |
| 查看模型与训练设置 | [网络配置](evidence/model_config.json)、[脱敏训练配置](evidence/train_config.redacted.json)、[训练指标摘录](evidence/resume_metrics.csv) |
| 阅读数据与模型说明 | [数据集卡](hub/dataset/README.md) 和 [模型卡](hub/model/README.md) |
| 编译英文研究稿 | [构建说明](paper/README.md) 和 [文稿源文件](paper/main.tex) |

## 依赖外部资料的步骤

- [训练](train_act.sh) 与 [续训](resume_act.sh) 保留了原实验的 Mac MPS 配置。需要准备 LeRobot 环境、`datasets/sheep_v1/` 和所需的模型依赖。续训还要自行恢复完整的检查点。脱敏 JSON 只用来查阅。
- [采集入口](record_dataset.sh) 和 [生成新预测](evidence/evaluate_final.py) 依赖仓库外的实验室工具。环境变量 `SO101_LAB_SCRIPTS` 指向含 `record_dataset.py` 和 `compare_act_sheep.py` 的工具目录。重新推理前要在单独工作副本中配置数据和模型路径，保留已有结果。
- [制表脚本](evidence/build_tables.py) 需要 NumPy、pandas、PyArrow，以及 `datasets/` 下的正式集、两组早期示范和六段实机数据。它在 `evidence/` 写入新表。论文使用的输入固定在 `paper/data/`，替换之前请逐项比较。
- [模型校验清单](evidence/checkpoint.sha256) 相对于 `outputs/act_sheep_v1/checkpoints/050000/`。[数据校验清单](evidence/datasets.sha256) 相对于包含 `datasets/` 的目录。两份清单用于核对私有备份。
