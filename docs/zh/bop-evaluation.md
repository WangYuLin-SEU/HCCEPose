# BOP 评测

本页使用本仓库根目录中的准备、训练或评测脚本。请按[安装说明](installation.md#公开训练与渲染源码)准备对应依赖，再从仓库根目录执行命令。应用推理使用根目录的 `s4_p3_*.py` 示例。

[评测脚本](https://github.com/WangYuLin-SEU/HCCEPose/blob/main/s4_p2_test_bf_pbr_bop_challenge.py)为 BOP 的七个核心数据集生成分割和位姿预测。随仓库提供的配置使用 LM-O，物体 ID 为 `[1, 5, 6, 8, 9, 10, 11, 12]`，骨干网络设置为 `efficientnet_key=1`。检测框来自 BOP 2023 提供的 [GDRNPP 检测结果](https://bop.felk.cvut.cz/media/data/bop_datasets_extra/bop23_default_detections_for_task1.zip)。如果换用其他数据集，请同时替换数据集路径、检测 JSON 和模型权重，并检查骨干网络配置。

```bash
python s4_p2_test_bf_pbr_bop_challenge.py
```

LM-O 的两个输出文件位于数据集目录下。CSV 中的运行时间填为 `-1`，表示未记录耗时。要得到基准分数，还需用官方评测工具为这些预测打分或提交到 BOP。

## 本地评分

随附工具包会从 `det6d_lmo-test.csv`、`seg2d_lmo-test.json` 这类文件名解析数据集和划分。先为导出的文件准备评分副本，保留原文件的内容和名称：

```python
import os
import shutil

dataset_path = os.path.join("data", "lmo")
results_path = os.path.join("outputs", "bop")
os.makedirs(results_path, exist_ok=True)
shutil.copyfile(os.path.join(dataset_path, "det6d_lmo.csv"),
                os.path.join(results_path, "det6d_lmo-test.csv"))
shutil.copyfile(os.path.join(dataset_path, "seg2d_lmo.json"),
                os.path.join(results_path, "seg2d_lmo-test.json"))
```

解压工具包后，从仓库根目录调用实际的评分入口：

```bash
export BOP_PATH="$PWD/data"
python bop_toolkit/scripts/eval_bop19_pose.py --results_path=outputs/bop --result_filenames=det6d_lmo-test.csv --renderer_type=vispy
python bop_toolkit/scripts/eval_bop22_coco.py --results_path=outputs/bop --result_filenames=seg2d_lmo-test.json --ann_type=segm
```

`BOP_PATH` 指向包含 `lmo/` 的数据根，而不是 `lmo/` 本身。请按实际位置设置 `dataset_path` 和 `BOP_PATH`。完整评分还需要官方测试数据、评测模型、真值及目标列表。JSON 命令评估的是分割结果；`--results_path` 指定预测文件目录。历史下载结果保留现有名称。

## 预训练权重

| 数据集 | 权重 |
|----------|---------------|
| **LM-O** | [Hugging Face - LM-O](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/lmo/HccePose) |
| **YCB-V** | [Hugging Face - YCB-V](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/ycbv/HccePose) |
| **T-LESS** | [Hugging Face - T-LESS](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/tless/HccePose) |
| **TUD-L** | [Hugging Face - TUD-L](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/tudl/HccePose) |
| **HB** | [Hugging Face - HB](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/hb/HccePose) |
| **ITODD** | [Hugging Face - ITODD](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/itodd/HccePose) |
| **IC-BIN** | [Hugging Face - IC-BIN](https://huggingface.co/datasets/SEU-WYL/HccePose/tree/4e482e540314622981ccd4fce5beddac7f9d3e1d/icbin/HccePose) |

部分物体的最佳检查点标为第 `0` 轮。我们先训练只预测前表面的 HccePose，再从已有权重开始联合训练前后表面。第 `0` 轮表示在这次训练的检查点中，起始权重就取得了最高分。

## LM-O 提交结果

我们在 2025 年 10 月 20 日提交了以下两个文件。6D 定位分数与 2024 年的提交一致。修复分割实现中的问题后，2D 分割分数提高了 0.002。

- 2D 分割结果：[seg2d_lmo.json](https://huggingface.co/datasets/SEU-WYL/HccePose/blob/4e482e540314622981ccd4fce5beddac7f9d3e1d/lmo/seg2d_lmo.json)
- 6D 位姿结果：[det6d_lmo.csv](https://huggingface.co/datasets/SEU-WYL/HccePose/blob/4e482e540314622981ccd4fce5beddac7f9d3e1d/lmo/det6d_lmo.csv)

<img src="../assets/figures/BOP-website-lmo.png" width="100%" alt="BOP LM-O 测试结果">

## 历史榜单截图

<img src="../assets/figures/bop-6D-loc.png" width=100% alt="历史 BOP 6D 定位榜单">
<img src="../assets/figures/bop-2D-seg.png" width=100% alt="历史 BOP 2D 分割榜单">
