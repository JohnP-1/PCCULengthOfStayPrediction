from torch.nn import Linear
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GraphConv, global_mean_pool, EdgePooling, ChebConv, BatchNorm, GATConv
from torch_geometric.loader import DataLoader
import time
import numpy as np


class GAT_model(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 hidden_channels,
                 edge_channels,
                 out_channels,
                 batch_size,
                 dropout,
                 lr,
                 seed,
                 device='GPU'):
        super(GAT_model, self).__init__()

        self.set_device(device)
        torch.manual_seed(seed)
        self.batch_size = batch_size
        self.lr = lr

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.edge_channels = edge_channels
        self.out_channels = out_channels
        self.dropout = dropout

        self.conv1 = GATConv(in_channels=self.in_channels, out_channels=self.hidden_channels, edge_dim=self.edge_channels)
        self.dropout1 = torch.nn.Dropout(p=self.dropout)
        self.conv2 = GATConv(self.hidden_channels, self.hidden_channels, edge_dim=self.edge_channels)
        self.dropout2 = torch.nn.Dropout(p=self.dropout)
        self.conv3 = GATConv(self.hidden_channels, self.hidden_channels, edge_dim=self.edge_channels)
        self.dropout3 = torch.nn.Dropout(p=self.dropout)
        self.linear1 = Linear(self.hidden_channels, self.hidden_channels)
        self.linear2 = Linear(self.hidden_channels, self.out_channels)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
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

    def forward(self, x, edge_index, edge_data, batch):

        # Make sure tensors are on the correct device:
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_data = edge_data.to(self.device)
        batch = batch.to(self.device)

        x = self.conv1.forward(x=x, edge_index=edge_index, edge_attr=edge_data)
        x = F.leaky_relu(x)

        x = self.conv2.forward(x=x, edge_index=edge_index, edge_attr=edge_data)
        x = F.leaky_relu(x)

        x = self.conv3.forward(x=x, edge_index=edge_index, edge_attr=edge_data)
        x = F.leaky_relu(x)

        x = self.linear1(x)
        x = F.leaky_relu(x)

        # 2. Readout layer
        x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

        x = self.linear2(x)
        # x = F.relu(x)

        return x

    def train_epoch(self, loader, out_dimension):
        self.train()
        for i, data in enumerate(loader):  # Iterate in batches over the training dataset.
            self.optimizer.zero_grad()
            out = self.forward(data.x, data.edge_index, data.edge_attributes, data.batch)  # Perform a single forward pass.
            y = data.y[:, out_dimension].to(self.device)
            out = torch.squeeze(out).to(self.device)
            loss = self.criterion(out, y)  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.

    def test_epoch(self, loader, out_dimension):
        self.eval()
        with torch.no_grad():
            loss = 0
            for i, graph in enumerate(loader):  # Iterate in batches over the training/test dataset.
                out = self.forward(graph.x, graph.edge_index, graph.edge_attributes, graph.batch)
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
            out = torch.sigmoid(self.forward(graph.x, graph.edge_index, graph.edge_attributes, graph.batch))

            preds.append(np.round(out.detach().cpu().numpy()).astype(np.int32))

        preds = np.vstack(preds)

        return preds

    def get_outputs(self, loader, target_dim):

        actual = []

        for graph in loader:  # Iterate in batches over the training/test dataset.

            actual.append(graph.y[:, target_dim].reshape((-1, 1)))

        actual = np.vstack(actual)

        return actual
