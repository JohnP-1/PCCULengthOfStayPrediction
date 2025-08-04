from torch.nn import Linear, Dropout
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphConv, global_mean_pool, global_add_pool, EdgePooling, ChebConv, BatchNorm
from torch_geometric.loader import DataLoader
import time
import numpy as np


class GCN_model(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 hidden_channels,
                 out_channels,
                 global_channels,
                 batch_size,
                 dropout,
                 lr,
                 seed,
                 device='GPU'):
        super(GCN_model, self).__init__()

        self.set_device(device)
        torch.manual_seed(seed)
        self.batch_size = batch_size
        self.lr = lr

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.global_channels = global_channels
        self.dropout = dropout

        # graph layers
        self.conv1 = GCNConv(self.in_channels, self.hidden_channels)
        self.conv2 = GCNConv(self.hidden_channels, self.hidden_channels)
        self.conv3 = GCNConv(self.hidden_channels, self.hidden_channels)

        # final_layers
        self.linear2 = Linear(self.hidden_channels+self.global_channels, self.hidden_channels+self.global_channels)
        self.dropout2 = Dropout(p=self.dropout)
        self.linear3 = Linear(self.hidden_channels+self.global_channels, self.out_channels)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        # self.criterion = torch.nn.MSELoss()
        self.criterion = torch.nn.BCEWithLogitsLoss()

    def set_device(self, device):

        if device == 'GPU':
            is_cuda = torch.cuda.is_available()
            # If we have a GPU available, we'll set our device to GPU. We'll use this device variable later in our code.
            if is_cuda:
                self.device = torch.device("cuda")
                print(torch.device("cuda"))
                print("GPU is available")
            else:
                self.device = torch.device("cpu")
                print("GPU not available, CPU used")
        else:
            self.device = torch.device("cpu")

    def forward(self, x, edge_index, global_data, batch):

        # Make sure tensors are on the correct device:
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        batch = batch.to(self.device)
        global_data = global_data.to(self.device)

        x = self.conv1.forward(x=x, edge_index=edge_index)
        x = F.leaky_relu(x)

        x = self.conv2.forward(x=x, edge_index=edge_index)
        x = F.leaky_relu(x)

        x = self.conv3.forward(x=x, edge_index=edge_index)
        x = F.leaky_relu(x)

        # 2. Readout layer
        x = global_add_pool(x, batch)  # [batch_size, hidden_channels]

        # 3. Add in the final layers to incorporate the global information
        x = torch.concat([x, global_data], axis=1)
        x = self.linear2(x)
        x = self.dropout2(x)
        x = F.leaky_relu(x)
        x = self.linear3(x)

        return x

    def train_epoch(self, loader, out_dimension):
        self.train()
        for i, graph in enumerate(loader):  # Iterate in batches over the training dataset.
            self.optimizer.zero_grad()
            out = self.forward(graph.x, graph.edge_index, graph.global_data, graph.batch)  # Perform a single forward pass.
            y = graph.y[:, out_dimension].to(self.device)
            out = torch.squeeze(out).to(self.device)
            loss = self.criterion(out, y)  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.
             # Clear gradients.

    def test_epoch(self, loader, out_dimension):
        self.eval()
        with torch.no_grad():
            loss = 0
            for i, graph in enumerate(loader):  # Iterate in batches over the training/test dataset.
                out = self.forward(graph.x, graph.edge_index, graph.global_data, graph.batch)
                y = graph.y[:, out_dimension].to(self.device)
                out = torch.squeeze(out).to(self.device)
                loss += self.criterion(out, y)

        return loss / len(loader)  # Return the MSE loss

    def train_model(self, loader_train, loader_val, out_dimension, n_epochs=10):
        self.to(self.device)
        time_start = time.time()
        for epoch in range(0, n_epochs):
            self.train_epoch(loader_train, out_dimension)
            if epoch % 100 == 0:
                train_acc = self.test_epoch(loader_train, out_dimension)
                test_acc = self.test_epoch(loader_val, out_dimension)
                print(f'Epoch: {epoch+1}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f} in {time.time()-time_start:.1f}s')
                time_start = time.time()

    def predict(self, loader):
        self.eval()
        preds = []

        for graph in loader:  # Iterate in batches over the training/test dataset.
            out = torch.sigmoid(self.forward(graph.x, graph.edge_index, graph.global_data, graph.batch))
            preds.append(np.round(out.detach().cpu().numpy()).astype(np.int32))

        preds = np.vstack(preds)

        return preds

    def predict_proba(self, loader):
        self.eval()
        preds = []

        for graph in loader:  # Iterate in batches over the training/test dataset.
            out = torch.sigmoid(self.forward(graph.x, graph.edge_index, graph.global_data, graph.batch))
            preds.append(out.detach().cpu().numpy())

        preds = np.vstack(preds)

        return preds

    def get_outputs(self, loader, target_dim):

        actual = []

        for graph in loader:  # Iterate in batches over the training/test dataset.

            actual.append(graph.y[:, target_dim].reshape((-1, 1)))

        actual = np.vstack(actual)

        return actual
