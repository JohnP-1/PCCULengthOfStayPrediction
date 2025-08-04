import torch
from torch import nn
import torch.nn.functional as F


class RegressionModule(nn.Module):
    def __init__(
            self,
            input_dim,
            hidden_dim,
            n_layers,
            output_dim,
            dropout,
            device="cuda",
    ):
        super(RegressionModule, self).__init__()
        self.device = torch.device(device)
        self.dropout = []
        self.hidden = []
        self.act = []
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.device = torch.device(device)

        for i in range(self.n_layers+1):
            if i == 0:
                self.hidden.append(nn.Linear(input_dim, hidden_dim).to(self.device))
                self.act.append(nn.LeakyReLU().to(self.device))
            else:
                self.hidden.append(nn.Linear(hidden_dim, hidden_dim).to(self.device))
                self.act.append(nn.LeakyReLU().to(self.device))
            self.dropout.append(nn.Dropout(dropout).to(self.device))

        self.output = nn.Linear(hidden_dim, output_dim).to(self.device)
        self.to(self.device)

    def forward(self, X, **kwargs):

        for i in range(self.n_layers):
            X = self.act[i](self.hidden[i](X))
            X = self.dropout[i](X)

        X = self.output(X)
        return X

class ClassificationModule(nn.Module):
    def __init__(
            self,
            input_dim,
            hidden_dim,
            n_layers,
            output_dim,
            dropout,
            device="cuda",
    ):
        super(ClassificationModule, self).__init__()
        self.device = torch.device(device)
        self.dropout = []
        self.hidden = []
        self.act = []
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.device = torch.device(device)

        for i in range(self.n_layers+1):
            if i == 0:
                self.hidden.append(nn.Linear(input_dim, hidden_dim).to(self.device))
                self.act.append(nn.LeakyReLU().to(self.device))
            else:
                self.hidden.append(nn.Linear(hidden_dim, hidden_dim).to(self.device))
                self.act.append(nn.LeakyReLU().to(self.device))
            self.dropout.append(nn.Dropout(dropout))

        self.output = nn.Linear(hidden_dim, output_dim).to(self.device)
        self.softmax = nn.Softmax(dim=-1)
        self.to(self.device)

    def forward(self, X, **kwargs):
        for i in range(self.n_layers):
            X = self.act[i](self.hidden[i](X))
            X = self.dropout[i](X)

        X = self.output(X)
        return X
