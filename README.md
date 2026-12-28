# LSTM 时间序列练习

**简体中文** · [English](README.en.md) · [项目详情](https://a279679426.github.io/lstm-stock-study.html)

## PyTorch LSTM 做下一步预测时，输入张量应该怎么排？

用 120 个合成观测值练习 PyTorch LSTM 的张量形状、时间顺序切分和下一步预测。

```mermaid
flowchart LR
  A["120 个观测值"] --> B["80 个训练点"] --> C["79 对输入与目标"] --> D["训练损失"]
```

## 快速开始

使用能安装 PyTorch 的 Python 环境。下面的命令读取内置 `sample.csv` 并训练五轮。

```sh
python -m pip install -r requirements.txt
python train.py --epochs 5
```

按时间顺序取前 67% 共 80 个点训练。前 79 个点作为输入，后移一步的 79 个点作为目标。检查终端中的形状和每轮损失。

## 使用说明

用 `--csv` 指向包含 step 和 Close 两列的文件，`--plot` 显示曲线。脚本输出训练损失，未计算独立测试误差或交易收益。

## 相关文件

[sample.csv](sample.csv) · [train.py](train.py) · [requirements.txt](requirements.txt)
