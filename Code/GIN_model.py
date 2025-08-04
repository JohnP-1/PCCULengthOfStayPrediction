from torch.nn import Linear
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphConv, global_mean_pool, EdgePooling, ChebConv, GIN, BatchNorm
from torch_geometric.loader import DataLoader
import time


class GIN_model(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 hidden_channels,
                 num_layers,
                 out_channels,
                 batch_size,
                 dropout,
                 lr,
                 seed,
                 device='GPU'):
        super(GIN_model, self).__init__()

        self.set_device(device)
        torch.manual_seed(seed)
        self.batch_size = batch_size
        self.lr = lr

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.out_channels = out_channels
        self.dropout = dropout

        self.model = GIN(in_channels=self.in_channels,
                         hidden_channels=self.hidden_channels,
                         num_layers=self.num_layers,
                         out_channels=self.out_channels,
                         dropout=self.dropout,
                         norm=BatchNorm(self.hidden_channels),
                         jk='max')

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        self.criterion = torch.nn.MSELoss()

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

    def forward(self, x, edge_index, edge_attr, batch):

        # Make sure tensors are on the correct device:
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_attr = edge_attr.to(self.device)
        batch = batch.to(self.device)
        # print(x.shape, edge_index.shape)
        x = self.model.forward(x=x, edge_index=edge_index, edge_attr=edge_attr)

        # 2. Readout layer
        x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

        return x

    def train_epoch(self, loader):
        self.train()
        for i, data in enumerate(loader):  # Iterate in batches over the training dataset.

            out = self.forward(data.x, data.edge_index, data.edge_attr, data.batch)  # Perform a single forward pass.
            out = torch.flatten(out)
            # print(out.shape, data.y.shape)
            loss = self.criterion(out, data.y.to(self.device))  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.
            self.optimizer.zero_grad()  # Clear gradients.

    def test_epoch(self, loader):
        self.eval()
        with torch.no_grad():
            loss = 0
            for i, graph in enumerate(loader):  # Iterate in batches over the training/test dataset.
                # print(f'Testing batch {i+1} of {len(loader)}, memory usage={torch.cuda.memory_usage(device=self.device)}')
                out = self.forward(graph.x, graph.edge_index, graph.edge_attr, graph.batch)
                out = torch.flatten(out)
                loss += self.criterion(out, graph.y.to(self.device))

        return loss / len(loader)  # Return the MSE loss

    def train_model(self, loader_train, loader_val, n_epochs=100):
        self.to(self.device)
        time_start = time.time()
        for epoch in range(0, n_epochs):
            self.train_epoch(loader_train)
            if epoch % 5 == 0:
                train_acc = self.test_epoch(loader_train)
                test_acc = self.test_epoch(loader_val)
                print(f'Epoch: {epoch+1}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f} in {time.time()-time_start:.1f}s')
                time_start = time.time()

    def predict(self, loader):
        self.eval()
        preds = []
        actual = []
        for graph in loader:  # Iterate in batches over the training/test dataset.
            out = self.forward(graph.x, graph.edge_index, graph.edge_attr, graph.batch)
            for i in range(out.shape[0]):
                preds.append(out[i].item())
                actual.append(graph.y[i].item())

        return preds, actual
