import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ffnet(nn.Module):
    def __init__(self, num_features, num_layers, num_hidden, device="cuda"):
        super(ffnet, self).__init__()

        num_hidden_out = num_hidden

        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(num_features, num_hidden_out))
        for i in range(num_layers):
            num_hidden_in = num_hidden_out
            num_hidden_out = int(np.ceil(num_hidden_out/2))
            self.layers.append(nn.Linear(num_hidden_in, num_hidden_out))

        self.layers.append(nn.Linear(num_hidden_out, 1))
        self.device = torch.device(device)
        self.to(self.device)


    def forward(self, x):

        x = x.to(self.device)

        for i in range(len(self.layers)-1):
            x = F.relu(self.layers[i](x))

        x = self.layers[-1](x)
        return x