import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
import numpy as np
import torch.nn as nn

import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--csv', type=Path, default=Path(__file__).with_name('sample.csv'))
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--plot', action='store_true')
args = parser.parse_args()
torch.manual_seed(7)
data = pd.read_csv(args.csv, index_col=0)
print(data.head())
print(data.shape)
timeseries = data[["Close"]].values.astype('float32')
if args.plot:
    plt.plot(timeseries)
    plt.show()

train_size = int(len(timeseries) * 0.67)
test_size = len(timeseries) - train_size
train, test = timeseries[:train_size], timeseries[train_size:]
print(train.shape)
print(test.shape)
train_tensor = torch.FloatTensor(train).view(-1, train.shape[0], 1)
test_tensor = torch.FloatTensor(test).view(-1, test.shape[0], 1)
print(train_tensor.shape)
print(test_tensor.shape)

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        #LSTM层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,batch_first=True)

        #输出层
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        #初始化h0和c0
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).requires_grad_()

        #LSTM的向前传播，此时我们关注的是所有时间步上的输出，还是最后一个时间步上的输出？
        #所有时间步上的输出，因此我们要输出的是output，而不是hn和cn
        output, (_, _) = self.lstm(x, (h0.detach(), c0.detach()))

        #output的结构为[batch_size, seq_len, hidden_size]
        #因此我们要取出对我们有用的维度
        out = self.fc(output[:, :, :])
        return out

input_size = 1
hidden_size = 100
num_layers = 5
output_size = 1
learning_rate = 0.001
num_epochs = args.epochs

#实例化模型
model = LSTMModel(input_size, hidden_size, num_layers, output_size)

#定义损失函数与优化算法
criterion = nn.MSELoss(reduction="mean")
optimizer = torch.optim.Adam(model.parameters(), lr=
learning_rate)

#开始进行训练的循环
for epoch in range(num_epochs):
    outputs = model(train_tensor[:, :-1, :])
    optimizer.zero_grad()
    loss = criterion(outputs, train_tensor[:, 1:, :])
    loss.backward()
    optimizer.step()

    if (epoch+1) % 1 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

print("训练完成")
