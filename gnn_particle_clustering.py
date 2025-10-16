import torch
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.cluster import AgglomerativeClustering

# ---- Stage 1: Basic GNN for node embedding and edge classification ---- #

class GNNEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return x

class EdgeClassifier(torch.nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.lin = torch.nn.Linear(hidden_channels * 2, 1)  # concat embeddings of two nodes

    def forward(self, x, edge_index):
        # x: node embeddings, edge_index: candidate edges (2 x E)
        src, dst = edge_index
        edge_feat = torch.cat([x[src], x[dst]], dim=1)
        logits = self.lin(edge_feat).squeeze(-1)
        return logits

# ---- Stage 2: Insert intermediate nodes by clustering children with common parents ---- #

def insert_intermediate_nodes(node_feats, edge_index, edge_probs, threshold=0.5):
    """
    Given predicted edges with probabilities, cluster children sharing parents and insert intermediates.

    Args:
        node_feats (Tensor): node features (N x F)
        edge_index (Tensor): predicted edges (2 x E)
        edge_probs (Tensor): probabilities of edges (E,)
        threshold (float): cutoff for edge existence

    Returns:
        new_node_feats, new_edge_index -- augmented graph with intermediate nodes
    """

    # Select edges above threshold as predicted
    mask = edge_probs > threshold
    edges = edge_index[:, mask]

    # Build adjacency list from predicted edges
    from collections import defaultdict
    parent_to_children = defaultdict(list)
    for p, c in edges.t().tolist():
        parent_to_children[p].append(c)

    # Cluster children by similarity to insert intermediate nodes
    # Here, naive clustering: if multiple children share same parent, group them
    new_nodes = []
    new_edges = []
    next_node_id = node_feats.size(0)

    # Start with old graph edges
    new_edges.extend(edges.t().tolist())

    # For each parent group with >1 child, insert an intermediate node
    for parent, children in parent_to_children.items():
        if len(children) > 1:
            # Insert intermediate node
            interm_feat = node_feats[children].mean(dim=0, keepdim=True)  # simple average feature
            new_nodes.append(interm_feat)
            interm_id = next_node_id
            next_node_id += 1

            # Connect intermediate node to children
            for c in children:
                new_edges.append([interm_id, c])
            # Connect parent to intermediate node (replacing direct parent->children edges)
            new_edges.append([parent, interm_id])

            # Remove direct parent->children edges (already added, will fix after)

            # Remove these edges from new_edges (to avoid duplicates)
            new_edges = [e for e in new_edges if not (e[0] == parent and e[1] in children)]

    if len(new_nodes) > 0:
        new_nodes = torch.cat(new_nodes, dim=0)
        new_node_feats = torch.cat([node_feats, new_nodes], dim=0)
    else:
        new_node_feats = node_feats

    new_edge_index = torch.tensor(new_edges, dtype=torch.long).t().contiguous()
    return new_node_feats, new_edge_index

# ---- Toy Dataset ---- #

def make_sample():
    # Simulated final-state particles, 5 nodes with 3 features each (px, py, pz)
    x = torch.randn((5, 3))
    # Candidate edges: fully connected (except self)
    src = []
    dst = []
    for i in range(5):
        for j in range(5):
            if i != j:
                src.append(i)
                dst.append(j)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    # Ground truth edges: let's say edges 0->1, 0->2, 2->3
    y_edges = torch.zeros(edge_index.size(1))
    for i, (s, d) in enumerate(zip(src, dst)):
        if (s, d) in [(0, 1), (0, 2), (2, 3)]:
            y_edges[i] = 1
    return Data(x=x, edge_index=edge_index, y_edge=y_edges)

# ---- Training loop ---- #

def train(model, classifier, loader, optimizer, device):
    model.train()
    classifier.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        x_embed = model(data.x, data.edge_index)
        logits = classifier(x_embed, data.edge_index)
        loss = F.binary_cross_entropy_with_logits(logits, data.y_edge)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ---- Evaluation ---- #

@torch.no_grad()
def evaluate(model, classifier, data, device):
    model.eval()
    classifier.eval()
    data = data.to(device)
    x_embed = model(data.x, data.edge_index)
    logits = classifier(x_embed, data.edge_index)
    probs = torch.sigmoid(logits)

    # Insert intermediate nodes
    new_x, new_edge_index = insert_intermediate_nodes(x_embed, data.edge_index, probs, threshold=0.5)
    return new_x, new_edge_index, probs

# ---- Main ---- #

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = [make_sample() for _ in range(100)]
    loader = DataLoader(dataset, batch_size=10)

    model = GNNEncoder(in_channels=3, hidden_channels=64).to(device)
    classifier = EdgeClassifier(hidden_channels=64).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=1e-3)

    for epoch in range(30):
        loss = train(model, classifier, loader, optimizer, device)
        print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

    # Test on one sample
    test_data = make_sample()
    new_x, new_edge_index, edge_probs = evaluate(model, classifier, test_data, device)
    print("New nodes:", new_x.shape[0])
    print("New edges:", new_edge_index.shape[1])

    print("Edges:")
    for i in range(new_edge_index.shape[1]):
        print(f"{new_edge_index[0, i].item()} -> {new_edge_index[1, i].item()} (prob: {edge_probs[i].item():.3f})")

if __name__ == "__main__":
    main()
