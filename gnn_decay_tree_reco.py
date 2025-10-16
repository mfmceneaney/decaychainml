# pip install torch torch-geometric numpy networkx scikit-learn

import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv
import networkx as nx
import numpy as np
from sklearn.metrics import classification_report

# ---- 1. Simulate Toy Decay Event ----

def generate_toy_event(num_nodes=6):
    G = nx.DiGraph()

    for i in range(num_nodes):
        px, py, pz = np.random.randn(3)
        E = np.sqrt(px**2 + py**2 + pz**2 + 0.14**2)  # assume pi mass
        charge = np.random.choice([-1, 1])
        pid = np.random.randint(0, 3)  # e/pi/mu

        G.add_node(i, 
                   feat=np.array([px, py, pz, E, charge], dtype=np.float32),
                   pid=pid)

    true_edges = [(0, 1), (0, 2), (2, 3), (2, 4), (4, 5)]
    G.add_edges_from(true_edges)

    # Sample negative edges
    all_pairs = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if i != j]
    negative_edges = [e for e in all_pairs if e not in true_edges][:len(true_edges)]

    edges = true_edges + negative_edges
    edge_labels = [1]*len(true_edges) + [0]*len(negative_edges)

    x = torch.tensor([G.nodes[n]['feat'] for n in G.nodes], dtype=torch.float)
    y = torch.tensor([G.nodes[n]['pid'] for n in G.nodes], dtype=torch.long)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_label = torch.tensor(edge_labels, dtype=torch.float)

    return Data(x=x, y=y, edge_index=edge_index, edge_label=edge_label)

def generate_dataset(n=100):
    return [generate_toy_event() for _ in range(n)]

# ---- 2. GNN Model ----

class GNNDecayNet(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.node_head = Linear(hidden_channels, num_classes)
        self.edge_head = Linear(hidden_channels * 2, 1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return self.node_head(x), x

    def predict_edges(self, x, edge_index):
        src, dst = edge_index
        edge_feat = torch.cat([x[src], x[dst]], dim=1)
        return torch.sigmoid(self.edge_head(edge_feat)).squeeze()

# ---- 3. Physics Constraint Losses ----

def compute_charge_conservation(edge_index, edge_preds, charges):
    src, dst = edge_index
    loss = 0.0
    for p in torch.unique(src[edge_preds > 0.5]):
        children = dst[(src == p) & (edge_preds > 0.5)]
        if len(children) > 0:
            q_parent = charges[p]
            q_sum = charges[children].sum()
            loss += (q_parent - q_sum).abs()
    return loss

def compute_momentum_conservation(edge_index, edge_preds, momenta):
    src, dst = edge_index
    loss = 0.0
    for p in torch.unique(src[edge_preds > 0.5]):
        children = dst[(src == p) & (edge_preds > 0.5)]
        if len(children) > 0:
            p_parent = momenta[p]
            p_sum = momenta[children].sum(dim=0)
            loss += F.mse_loss(p_parent, p_sum)
    return loss

def compute_mass_range_loss(momenta, pid):
    pid_mass_ranges = {
        0: (0.0003, 0.0006),   # e
        1: (0.135, 0.15),      # pi
        2: (0.105, 0.115)      # mu
    }
    loss = 0.0
    for i in range(len(pid)):
        p = momenta[i]
        mass = torch.norm(p)
        mmin, mmax = pid_mass_ranges[int(pid[i])]
        if mass < mmin:
            loss += (mmin - mass)**2
        elif mass > mmax:
            loss += (mass - mmax)**2
    return loss

# ---- 4. Training + Evaluation ----

def train(model, loader, optimizer):
    model.train()
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        node_logits, node_embed = model(batch.x, batch.edge_index)
        node_loss = F.cross_entropy(node_logits, batch.y)

        edge_preds = model.predict_edges(node_embed, batch.edge_index)
        edge_loss = F.binary_cross_entropy(edge_preds, batch.edge_label)

        pxpy_pz = batch.x[:, 0:3]
        charge = batch.x[:, 4]

        charge_loss = compute_charge_conservation(batch.edge_index, edge_preds, charge)
        momentum_loss = compute_momentum_conservation(batch.edge_index, edge_preds, pxpy_pz)
        mass_loss = compute_mass_range_loss(pxpy_pz, batch.y)

        physics_loss = charge_loss + momentum_loss + mass_loss
        loss = node_loss + edge_loss + 0.1 * physics_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    y_true, y_pred, edge_true, edge_pred = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            node_logits, node_embed = model(batch.x, batch.edge_index)
            node_preds = node_logits.argmax(dim=1)
            y_true.append(batch.y)
            y_pred.append(node_preds)

            edge_preds = model.predict_edges(node_embed, batch.edge_index)
            edge_true.append(batch.edge_label)
            edge_pred.append((edge_preds > 0.5).float())

    y_true = torch.cat(y_true)
    y_pred = torch.cat(y_pred)
    print("\nNode Classification:\n", classification_report(y_true, y_pred, target_names=["e", "pi", "mu"]))

    edge_true = torch.cat(edge_true)
    edge_pred = torch.cat(edge_pred)
    precision = (edge_true * edge_pred).sum() / (edge_pred.sum() + 1e-6)
    recall = (edge_true * edge_pred).sum() / (edge_true.sum() + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    print(f"Edge F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")

# ---- 5. Decode Predicted Graph to Tree ----

def decode_decay_tree(edge_index, edge_preds, threshold=0.5):
    """Convert predicted edges into a decay tree structure"""
    G = nx.DiGraph()
    src, dst = edge_index
    for i in range(edge_preds.shape[0]):
        if edge_preds[i] > threshold:
            G.add_edge(int(src[i]), int(dst[i]))
    return G

def print_decay_tree(G):
    """Print tree from root down"""
    roots = [n for n in G.nodes if G.in_degree(n) == 0]
    for root in roots:
        print(f"Decay Tree Root: {root}")
        for path in nx.bfs_edges(G, root):
            print(f"{path[0]} → {path[1]}")

# ---- 6. Run the Full Pipeline ----

def main():
    dataset = generate_dataset(200)
    train_loader = DataLoader(dataset[:160], batch_size=16)
    test_loader = DataLoader(dataset[160:], batch_size=16)

    model = GNNDecayNet(in_channels=5, hidden_channels=32, num_classes=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(1, 21):
        loss = train(model, train_loader, optimizer)
        print(f"Epoch {epoch} Loss: {loss:.4f}")

    evaluate(model, test_loader)

    # Decode and print a sample tree
    print("\nExample Decay Tree from Predicted Graph:")
    sample = generate_toy_event()
    model.eval()
    with torch.no_grad():
        _, node_embed = model(sample.x, sample.edge_index)
        edge_probs = model.predict_edges(node_embed, sample.edge_index)
        G = decode_decay_tree(sample.edge_index, edge_probs)
        print_decay_tree(G)

if __name__ == "__main__":
    main()
