import numpy as np
import torch
import random
import torch_geometric
# from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler


class Dataset():

    def __init__(self):
        self.graphs = {}
        self.graph_ids = []
        self.patient_ids = {}
        self.global_data = {}
        self.node_StandardScaler = None
        self.edge_StandardScaler = None
        global_StandardScaler = None

    def add_graph(self, graph, graph_id, patient_id, global_data, y):

        nodes = set()
        node_dict_name2idx = {}
        node_dict_idx2name = {}
        n_nodes = 0

        # if not np.isnan(y):

        node_matrix = np.zeros((len(graph.nodes), graph.nodes[list(graph.nodes)[0]]['data'].shape[1]))
        # print(type(graph.nodes))
        for i, node in enumerate(graph.nodes):
            if node not in nodes:
                node_dict_name2idx[node] = n_nodes
                node_dict_idx2name[n_nodes] = node
                n_nodes += 1
            node_matrix[i, :] = graph.nodes[node]['data']

        node_matrix = torch.tensor(node_matrix, dtype=torch.float)

        edges_0 = []
        edges_1 = []
        edge_attributes = []

        for i, edge in enumerate(graph.edges):
            edges_0.append(node_dict_name2idx[edge[0]])
            edges_1.append(node_dict_name2idx[edge[1]])
            if i == 0:
                edge_attributes = graph.edges[edge]['data'].values
            else:
                edge_attributes = np.vstack((edge_attributes, graph.edges[edge]['data'].values))

        edge_index = torch.tensor([edges_0, edges_1], dtype=torch.long)
        edge_attributes = torch.tensor(edge_attributes, dtype=torch.long)

        y = torch.tensor(y, dtype=torch.float)

        data = Data(x=node_matrix, edge_index=edge_index, y=y, edge_attributes=edge_attributes)
        data['global_data'] = torch.tensor(global_data, dtype=torch.float)

        self.graph_ids.append(graph_id)
        self.graphs[graph_id] = data
        self.patient_ids[graph_id] = patient_id
        self.global_data[graph_id] = torch.tensor(global_data, dtype=torch.float)


    def split(self, idxs, split=0.7, shuffle=True, seed=42):
        ''' Returns the graph_ids in each plit as a list'''

        random.seed(seed)
        n = int(len(idxs)*split)

        if shuffle:
            idxs = sorted(idxs)
        # graph_ids_shuffled = sorted(self.graph_ids, key=lambda k: random.random())

        return idxs[:n], idxs[n:]


    def combine_datasets(self, datasets):

        for dataset in datasets:
            for graph_id in dataset['Dataset'].graph_ids:
                self.graph_ids.append(graph_id)
                self.graphs[graph_id] = dataset['Dataset'].graphs[graph_id]
                self.patient_ids[graph_id] = dataset['Dataset'].patient_ids[graph_id]
                self.global_data[graph_id] = dataset['Dataset'].global_data[graph_id]

    def fit_standard_scaler(self, idxs):

        data_nodes = []
        data_edges = []
        data_globals = []

        for idx in idxs:
            data_node = self.graphs[idx].x.data
            data_edge = self.graphs[idx].edge_attributes.data
            data_global = self.graphs[idx].global_data.data

            data_node[torch.isinf(data_node)] = 0
            data_edge[torch.isinf(data_edge)] = 0
            data_global[torch.isinf(data_global)] = 0

            data_nodes.append(data_node)
            data_edges.append(data_edge)
            data_globals.append(data_global)

        data_nodes = torch.concat(data_nodes, dim=0)
        data_edges = torch.concat(data_edges, dim=0)
        data_globals = torch.concat(data_globals, dim=0)

        self.node_StandardScaler = StandardScaler().fit(data_nodes.numpy())
        self.edge_StandardScaler = StandardScaler().fit(data_edges.numpy())
        self.global_StandardScaler = StandardScaler().fit(data_globals.numpy())

    def scale_data_nodes(self, idxs):

        for idx in idxs:
            graph_temp = self.graphs[idx]
            graph_temp_node = graph_temp.x.data

            graph_temp_node[torch.isinf(graph_temp_node)] = 0

            if self.node_StandardScaler is not None:
                graph_temp.x.data = torch.tensor(self.node_StandardScaler.transform(graph_temp_node), dtype=torch.float)

            self.graphs[idx] = graph_temp

    def scale_data_edges(self, idxs):

        for idx in idxs:
            # print(all_patient_graphs.graphs[idx].x, all_patient_graphs.graphs[idx].edge_attributes.data)
            graph_temp = self.graphs[idx]
            graph_temp_edge = graph_temp.edge_attributes.data

            graph_temp_edge[torch.isinf(graph_temp_edge)] = 0

            if graph_temp_edge.shape[0] > 0:
                graph_temp.edge_attributes.data = torch.tensor(self.edge_StandardScaler.transform(graph_temp_edge),
                                                               dtype=torch.float)

            self.graphs[idx] = graph_temp

    def scale_data_global(self, idxs):

        for idx in idxs:
            # print(all_patient_graphs.graphs[idx].x, all_patient_graphs.graphs[idx].edge_attributes.data)
            graph_temp = self.graphs[idx]
            graph_temp_global = graph_temp.global_data.data

            graph_temp_global[torch.isinf(graph_temp_global)] = 0

            if self.global_StandardScaler is not None:
                graph_temp.global_data.data = torch.tensor(self.global_StandardScaler.transform(graph_temp_global),
                                                           dtype=torch.float)

            self.graphs[idx] = graph_temp

    def select_idxs(self, targets=[0]):

        selected_idxs = []

        for idx in self.graph_ids:
            sample_time = int(idx.split('_')[-1])

            if sample_time in targets:
                selected_idxs.append(idx)

        return selected_idxs

    def get_y(self, idxs, target_column=0):

        y_list = []
        for idx in idxs:
            y_list.append(self.graphs[idx].y[:, target_column].numpy())

        return y_list

    def filter_los(self, idxs, max_los):

        filtered_idxs = []

        for idx in idxs:
            if self.graphs[idx].y[:,0] <= max_los:

                filtered_idxs.append(idx)

        return filtered_idxs





