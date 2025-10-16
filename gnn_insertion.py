import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from sklearn.cluster import AgglomerativeClustering
from collections import defaultdict

# --- New Model: Intermediate Node Attribute Predictor ---

class IntermediateNodePredictor(torch.nn.Module):
    def __init__(self, input_dim=8, hidden_dim=16, attr_dim=4):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, attr_dim)
        )
    
    def forward(self, cluster_embeddings):
        # cluster_embeddings: (num_clusters, input_dim)
        return self.mlp(cluster_embeddings)  # predict attributes per cluster

# --- Updated insertion function to use learned model ---

def insert_intermediate_nodes_learned(
    node_feats, edge_index, edge_probs, intermediate_model, threshold=0.5, device='cpu'
):
    """
    Insert intermediate nodes by clustering children and predicting attributes with learned model.
    
    Args:
        node_feats (Tensor): (N, F) node embeddings
        edge_index (Tensor): (2, E) predicted edges
        edge_probs (Tensor): (E,) predicted edge probabilities
        intermediate_model (torch.nn.Module): model predicting intermediate node attributes
        threshold (float): probability cutoff for edges
        device: torch device
    
    Returns:
        new_node_feats (Tensor), new_edge_index (Tensor)
    """
    mask = edge_probs > threshold
    edges = edge_index[:, mask]

    # Build parent -> children dict
    parent_to_children = defaultdict(list)
    for p, c in edges.t().tolist():
        parent_to_children[p].append(c)

    new_nodes = []
    new_edges = []
    next_node_id = node_feats.size(0)
    new_edges.extend(edges.t().tolist())  # start with existing edges

    for parent, children in parent_to_children.items():
        if len(children) > 1:
            # Extract embeddings of children nodes
            child_embeds = node_feats[children]

            # Cluster children embeddings to group by intermediate particle
            # (You can adjust n_clusters or linkage as needed)
            clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=1.0)
            clusters = clustering.fit_predict(child_embeds.cpu())

            # For each cluster, predict intermediate node attrs
            cluster_to_children = defaultdict(list)
            for idx, c in enumerate(children):
                cluster_to_children[clusters[idx]].append(c)

            for cluster_id, cluster_children in cluster_to_children.items():
                # Aggregate embeddings for cluster
                cluster_embeds = node_feats[cluster_children]
                cluster_repr = cluster_embeds.mean(dim=0, keepdim=True).to(device)

                # Predict intermediate node attributes
                interm_attrs = intermediate_model(cluster_repr)  # (1, attr_dim)
                new_nodes.append(interm_attrs)

                interm_id = next_node_id
                next_node_id += 1

                # Connect parent -> intermediate node
                new_edges.append([parent, interm_id])
                # Connect intermediate node -> children in cluster
                for c in cluster_children:
                    new_edges.append([interm_id, c])

                # Remove direct parent->children edges
                new_edges = [e for e in new_edges if not (e[0] == parent and e[1] in cluster_children)]

    if new_nodes:
        new_nodes = torch.cat(new_nodes, dim=0)
        new_node_feats = torch.cat([node_feats, new_nodes], dim=0)
    else:
        new_node_feats = node_feats

    new_edge_index = torch.tensor(new_edges, dtype=torch.long).t().contiguous()
    return new_node_feats, new_edge_index

# --- Example usage in evaluation ---

def evaluate_with_intermediate_model(
    model, classifier, intermediate_model, data, device
):
    model.eval()
    classifier.eval()
    intermediate_model.eval()

    data = data.to(device)
    with torch.no_grad():
        x_embed = model(data.x, data.edge_index)
        logits = classifier(x_embed, data.edge_index)
        probs = torch.sigmoid(logits)

        new_x, new_edge_index = insert_intermediate_nodes_learned(
            x_embed, data.edge_index, probs, intermediate_model, threshold=0.5, device=device
        )
    return new_x, new_edge_index, probs

# --- Notes on training ---

# For training intermediate_model, you need ground truth clusters of children per intermediate node
# and corresponding intermediate node attributes (momenta, PID, vertex, etc.)

# Losses:
# - Regression loss on intermediate node attributes (MSE, L1)
# - Optionally classification loss for PID (cross-entropy)
# - Edge consistency loss (if you train end-to-end)

# --- Summary ---

# Stage 1: Train GNN + edge classifier to predict edges on input graph
# Stage 2: For clusters of children from Stage 1 predictions, train intermediate_model to predict inserted node attrs
