# Cell 66b - Model Definitions Only (no training, no file changes)
# Re-declares, verbatim, the four model classes Cell 67 needs, so that the
# training cells 30, 31, 31b and 34 do not have to be re-run. Cell 31 in
# particular deletes every results/runs/E6_lam* folder before retraining;
# re-running it would destroy the lambda-sweep checkpoints used in the paper.
#
# Sources: GraphReadoutGATv2 (Cell 30), AlignedGATv2 (Cell 31),
# node_attention_from_edges (Cell 31b, source aggregation), MSAGraphNet (Cell 34).

import torch
import torch.nn.functional as F
import timm
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class GraphReadoutGATv2(torch.nn.Module):
    """Same depth and readout as GraphReadoutGCN, with GATv2 attention.

    Hidden sizes are kept at 512/256/128 in total width: each layer splits its
    output across heads so the parameter count stays comparable to E4 and the
    comparison is not confounded by capacity.
    """

    def __init__(self, in_dim, hidden=(512, 256, 128), heads=4,
                 n_classes=2, dropout=0.3):
        super().__init__()
        dims = [in_dim] + list(hidden)
        self.convs = torch.nn.ModuleList()
        for i in range(len(hidden)):
            # out_channels per head, so heads * out_channels == hidden[i]
            per_head = dims[i + 1] // heads
            self.convs.append(
                GATv2Conv(dims[i], per_head, heads=heads, concat=True,
                          dropout=dropout)
            )
        self.dropout = dropout
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden[-1] * 2, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(128, n_classes),
        )

    def forward(self, x, edge_index, batch, return_attention=False):
        attentions = []
        for conv in self.convs:
            if return_attention:
                x, (att_idx, att_w) = conv(x, edge_index,
                                           return_attention_weights=True)
                attentions.append((att_idx, att_w))
            else:
                x = conv(x, edge_index)
            x = torch.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        pooled = torch.cat([global_mean_pool(x, batch),
                            global_max_pool(x, batch)], dim=1)
        logits = self.head(pooled)

        return (logits, attentions) if return_attention else logits


def node_attention_from_edges(att_index, att_weights, num_nodes):
    """Reduce per-edge, per-head attention to one saliency score per node.

    Aggregates by SOURCE: for edge (j -> i) with weight alpha_ij, the weight is
    credited to j, so saliency[j] is the total attention neighbours pay to j.
    Aggregating by destination would return ~1.0 everywhere, because GATv2
    already normalises incoming attention per node.
    """
    src = att_index[0]
    w = att_weights.mean(dim=1)                       # average over heads
    saliency = torch.zeros(num_nodes, device=w.device, dtype=w.dtype)
    saliency.index_add_(0, src, w)
    return saliency


class AlignedGATv2(GraphReadoutGATv2):
    """GraphReadoutGATv2 that also exposes node saliency for the alignment
    loss. The architecture is unchanged; only the forward signature differs."""

    def forward(self, x, edge_index, batch, need_saliency=False):
        attentions = []
        for conv in self.convs:
            x, (att_idx, att_w) = conv(x, edge_index,
                                       return_attention_weights=True)
            attentions.append((att_idx, att_w))
            x = torch.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        pooled = torch.cat([global_mean_pool(x, batch),
                            global_max_pool(x, batch)], dim=1)
        logits = self.head(pooled)

        if not need_saliency:
            return logits

        att_idx, att_w = attentions[-1]               # final layer
        saliency = node_attention_from_edges(att_idx, att_w, x.size(0))
        return logits, saliency



class MSAGraphNet(torch.nn.Module):
    """Global-local fusion: EfficientNet-B0 on the whole image, GATv2 with
    mask-supervised attention on the superpixel graph, concatenated before a
    shared classifier head.

    Concatenation rather than cross-attention: with 985 training graphs, the
    simpler fusion is the honest starting point, and it keeps the contribution
    of fusion itself interpretable.
    """

    def __init__(self, node_dim, hidden=(320, 160, 96), heads=4,
                 n_classes=2, dropout=0.3, cnn_dim=256):
        super().__init__()

        # Global branch
        self.cnn = timm.create_model('efficientnet_b0', pretrained=True,
                                     num_classes=0, drop_rate=dropout)
        self.cnn_proj = torch.nn.Linear(self.cnn.num_features, cnn_dim)

        # Local branch, identical to the E6 trunk
        dims = [node_dim] + list(hidden)
        self.convs = torch.nn.ModuleList()
        for i in range(len(hidden)):
            self.convs.append(
                GATv2Conv(dims[i], dims[i + 1] // heads, heads=heads,
                          concat=True, dropout=dropout))
        self.dropout = dropout

        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden[-1] * 2 + cnn_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(128, n_classes),
        )

    def forward(self, x, edge_index, batch, image, need_saliency=False):
        # Local branch
        h = x
        attentions = []
        for conv in self.convs:
            h, (att_idx, att_w) = conv(h, edge_index,
                                       return_attention_weights=True)
            attentions.append((att_idx, att_w))
            h = torch.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        local = torch.cat([global_mean_pool(h, batch),
                           global_max_pool(h, batch)], dim=1)

        # Global branch
        glob = torch.relu(self.cnn_proj(self.cnn(image)))

        logits = self.head(torch.cat([local, glob], dim=1))

        if not need_saliency:
            return logits

        att_idx, att_w = attentions[-1]
        saliency = node_attention_from_edges(att_idx, att_w, h.size(0))
        return logits, saliency


E5B_HIDDEN = (320, 160, 96)
print("Model classes defined: GraphReadoutGATv2, AlignedGATv2, "
      "node_attention_from_edges (source), MSAGraphNet")
