import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nn.net import Net

data = pd.read_csv("data/xor.csv")
data.columns = data.columns.str.strip()
x = data[['x1', 'x2']].values.T
y = data['y'].values.reshape(1, -1)

net = Net(lr=0.1)

losses = []

for i in range(5000):
    l = net.step(x, y)
    losses.append(l)

    if i % 500 == 0:
        print(i, l)

plt.plot(losses)
plt.xlabel("steps")
plt.ylabel("loss")

plt.tight_layout()
import os
print("Saving to:", os.path.abspath("plots/loss.png"))

plt.savefig("plots/loss.png", dpi=150)
plt.close()


print("final preds:")
print(net.forward(x).round())
