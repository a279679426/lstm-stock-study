# PyTorch LSTM 时间序列练习 / lstm-stock-study

简体中文 · [English](README.en.md)

**用合成序列演示 LSTM 输入维度、时间切分和下一步训练目标。**

Small PyTorch LSTM example with synthetic sequences.

适合从解释模型输入输出入手学习时序预测。

## 当前范围

练习示例，训练结果应在实际环境中重新验证。

---

<!-- catalog-intro-end -->
## LSTM Stock Study · 时间序列练习

用合成序列练习 PyTorch LSTM 输入维度、时间切分和下一步预测。

A small PyTorch LSTM exercise using a synthetic series and shifted training targets.

## 五轮样例

```sh
python -m pip install -r requirements.txt
python train.py --epochs 5
```

[sample.csv](sample.csv) 是 120 个合成观测值，第一列为步号，第二列为 Close。也可用 `--csv path/to/file.csv` 指定相同结构的自有数据，`--plot` 显示曲线。

按原时间顺序取前 67% 用于训练，输入从首个观测至倒数第二个观测，目标向后移动一步。脚本打印训练损失，未报告独立测试误差或策略收益。
