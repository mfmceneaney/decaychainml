import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.cluster import AgglomerativeClustering
from collections import defaultdict

def train_epoch(
    gnn_encoder, edge_classifier, interm_predictor,
    data_loader, optim_gnn, optim_edge, optim_interm,
    device
):
    gnn_encoder.train()
    edge_classifier.train()
    interm_predictor.train()

    total_edge_loss = 0
    total_interm_loss = 0

    for data in data_loader:
        data = data.to(device)

        # ---- Stage 1: Encode nodes and predict edges ----
        node_embeds = gnn_encoder(data.x, data.edge_index)
        logits = edge_classifier(node_embeds, data.edge_index)
        edge_labels = data.edge_label.float()

        edge_loss = F.binary_cross_entropy_with_logits(logits, edge_labels)

        # Backprop edge prediction
        optim_gnn.zero_grad()
        optim_edge.zero_grad()
        edge_loss.backward()
        optim_gnn.step()
        optim_edge.step()

        total_edge_loss += edge_loss.item()

        # ---- Stage 2: Predict intermediate node attributes ----
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            # Threshold predicted edges to get discrete edges
            pred_edges_mask = probs > 0.5
            pred_edges = data.edge_index[:, pred_edges_mask]

            # Build parent->children dictionary from predicted edges
            parent_to_children = defaultdict(list)
            for p, c in pred_edges.t().tolist():
                parent_to_children[p].append(c)

        # Prepare inputs and targets for intermediate node predictor
        cluster_embeddings = []
        cluster_targets = []

        for parent, children in parent_to_children.items():
            if len(children) < 2:
                continue  # no cluster needed if only one child

            # Cluster children embeddings (agglomerative clustering with distance threshold)
            child_embeds = node_embeds[children].cpu()
            clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=1.0)
            cluster_ids = clustering.fit_predict(child_embeds)

            # For each cluster, aggregate embeddings and get corresponding target intermediate attrs
            clusters = defaultdict(list)
            for i, cid in enumerate(cluster_ids):
                clusters[cid].append(children[i])

            for cid, cluster_nodes in clusters.items():
                cluster_embed = node_embeds[cluster_nodes].mean(dim=0)
                cluster_embeddings.append(cluster_embed)

                # Ground truth intermediate attributes for this cluster
                # Assuming you have a mapping cluster_id -> ground truth attr tensor:
                # This is simplified: your real setup may need mapping child nodes to GT clusters
                gt_attr = data.interm_attrs[parent][cid].to(device)
                cluster_targets.append(gt_attr)

        if cluster_embeddings:
            cluster_embeddings = torch.stack(cluster_embeddings)
            cluster_targets = torch.stack(cluster_targets)

            pred_attrs = interm_predictor(cluster_embeddings)
            interm_loss = F.mse_loss(pred_attrs, cluster_targets)

            optim_interm.zero_grad()
            interm_loss.backward()
            optim_interm.step()

            total_interm_loss += interm_loss.item()

    return total_edge_loss / len(data_loader), total_interm_loss / max(1, len(data_loader))

# --- Usage ---

# Models
gnn_encoder = GNNEncoder(...)
edge_classifier = EdgeClassifier(...)
interm_predictor = IntermediateNodePredictor(...)

# Optimizers
optim_gnn = torch.optim.Adam(gnn_encoder.parameters(), lr=1e-3)
optim_edge = torch.optim.Adam(edge_classifier.parameters(), lr=1e-3)
optim_interm = torch.optim.Adam(interm_predictor.parameters(), lr=1e-3)

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gnn_encoder.to(device)
edge_classifier.to(device)
interm_predictor.to(device)

for epoch in range(1, num_epochs + 1):
    edge_loss, interm_loss = train_epoch(
        gnn_encoder, edge_classifier, interm_predictor,
        train_loader, optim_gnn, optim_edge, optim_interm,
        device
    )
    print(f"Epoch {epoch} - Edge loss: {edge_loss:.4f}, Intermediate loss: {interm_loss:.4f}")
