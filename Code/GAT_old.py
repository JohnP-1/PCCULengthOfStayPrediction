from torch.nn import Linear
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphConv, global_mean_pool, EdgePooling, ChebConv, BatchNorm, GATConv, global_add_pool
from torch_geometric.loader import DataLoader
import time


class GAT(torch.nn.Module):
    def __init__(self, num_features1, num_features2, hidden_size, embedding_size, target_size, num_edge_features, batch_size, lr, dropout, seed, device='GPU'):
        super(GAT, self).__init__()

        self.set_device(device)
        torch.manual_seed(seed)
        self.batch_size = batch_size
        self.lr = lr
        self.dropout = dropout

        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.target_size = target_size
        self.num_edge_features = num_edge_features
        self.conv1 = GATConv(self.num_features1, self.hidden_size, edge_dim=self.num_edge_features, dropout=self.dropout)
        self.conv2 = GATConv(self.hidden_size, self.hidden_size, edge_dim=self.num_edge_features, dropout=self.dropout)

        #Linear Layers
        self.linear1 = Linear(self.hidden_size, self.hidden_size)
        self.linear2 = Linear(self.hidden_size, self.hidden_size)

        #For demographic data
        self.linear3 = Linear(self.num_features2, self.embedding_size).to(self.device)
        self.norm5 = BatchNorm(self.hidden_size)

        # For combined data
        self.linear4 = Linear(self.hidden_size+self.embedding_size, self.target_size).to(self.device)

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

    def forward(self, x, x2, edge_index, edge_attr, batch):

        x = torch.nan_to_num(x)
        x2 = torch.nan_to_num(x2)
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_attr = edge_attr.to(self.device).type(torch.FloatTensor)
        batch = batch.to(self.device)

        x = self.conv1(x.to(self.device), edge_index.to(self.device), edge_attr=edge_attr.to(self.device))

        x = F.relu(x)
        x = self.conv2(x.to(self.device), edge_index.to(self.device), edge_attr=edge_attr.to(self.device))

        x = F.relu(x)
        x = global_add_pool(x.to(self.device), batch.to(self.device))  # [batch_size, hidden_channels]
        x = self.linear1(x.to(self.device))
        x = F.relu(x)
        x = self.linear2(x.to(self.device))
        x = F.relu(x)

        x2 = x2.to(self.device)
        x2 = self.linear3(x2.to(self.device))
        x2 = F.relu(x2)
        x = torch.concat([x, x2], axis=1)

        x = self.linear4(x.to(self.device))
        x = F.relu(x)

        return x

    def train_epoch(self, loader):
        self.train()
        for i, data in enumerate(loader):  # Iterate in batches over the training dataset.
            out = self.forward(data.x, data.global_data, data.edge_index, data.edge_attributes, data.batch)  # Perform a single forward pass.
            out = torch.flatten(out)
            loss = self.criterion(out, data.y[:, 3].to(self.device))  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.
            self.optimizer.zero_grad()  # Clear gradients.

    def test_epoch(self, loader):
        self.eval()
        with torch.no_grad():
            loss = 0
            for i, graph in enumerate(loader):  # Iterate in batches over the training/test dataset.
                out = self.forward(graph.x, graph.global_data, graph.edge_index, graph.edge_attributes, graph.batch)
                out = torch.flatten(out)
                loss += self.criterion(out, graph.y[:, 3].to(self.device))

        return loss / len(loader)  # Return the MSE loss

    def train_model(self, loader_train, loader_val, n_epochs=100):
        self.to(self.device)
        time_start = time.time()
        for epoch in range(0, n_epochs):
            self.train_epoch(loader_train)
            if epoch % 100 == 0:
                train_acc = self.test_epoch(loader_train)
                test_acc = self.test_epoch(loader_val)
                print(f'Epoch: {epoch+1}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f} in {time.time()-time_start:.1f}s')
                time_start = time.time()

    def predict(self, loader):
        self.eval()
        preds = []
        actual = []
        for graph in loader:  # Iterate in batches over the training/test dataset.
            out = self.forward(graph.x, graph.global_data, graph.edge_index, graph.edge_attributes, graph.batch)
            for i in range(out.shape[0]):
                preds.append(out[i].item())
                actual.append(graph.y[i, 3].item())

        return preds, actual
