# Graph2Vec Classification Assignment
# 
# This script implements Graph2Vec for graph classification using the AIDS dataset.
# The approach involves two main steps:
# 1. Convert graphs to embeddings using Graph2Vec
# 2. Use neural network classifier for classification
#
# We use the AIDS dataset and remove isomorphic graphs to ensure uniqueness.
# The isomorphism testing uses clustering coefficient as node labels.
#
# Implementation steps:
# 1. Load AIDS dataset from TUDataset library
# 2. Remove isomorphic graphs using structural isomorphism testing
# 3. Generate graph embeddings using Graph2Vec (WL kernel and anonymous walks)
# 4. Train neural network classifier on embeddings
# 5. Evaluate model performance

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.datasets import TUDataset
import networkx as nx
from tqdm import tqdm
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import random
import collections

# Helper functions for structural features
def _bin_continuous(values, bins=8):
    vals = list(values.values())
    if not vals: return {k:0 for k in values}
    lo, hi = min(vals), max(vals)
    if hi == lo: return {k:0 for k in values}
    span = (hi - lo) + 1e-12
    return {k: int(np.clip(np.floor(bins*(v-lo)/span), 0, bins-1)) for k,v in values.items()}

def assign_structural_as_label(g, method='clustering', bins=8):
    """Write a NON-DEGREE structural feature into node attribute 'label'."""
    if method == 'clustering':
        lab = _bin_continuous(nx.clustering(g), bins=bins)
    elif method == 'betweenness':
        lab = _bin_continuous(nx.betweenness_centrality(g, normalized=True), bins=bins)
    elif method == 'core':
        lab = nx.core_number(g)  # already integer
    else:
        raise ValueError("method must be 'clustering', 'betweenness', or 'core'")
    nx.set_node_attributes(g, lab, 'label')

def weisfeiler_lehman_hash(graph):
    """Weisfeiler-Lehman hash function for isomorphism testing"""
    colors = {node: data.get('label', 0) for node, data in graph.nodes(data=True)}

    for _ in range(len(graph.nodes())): # Iterate enough times for convergence
        new_colors = {}
        for node in graph.nodes():
            neighbor_colors = sorted([colors[nbr] for nbr in graph.neighbors(node)])
            signature = (colors[node], tuple(neighbor_colors))
            new_colors[node] = hash(signature) # Hash the signature to get a new color

        if new_colors == colors:
            break
        colors = new_colors

    canonical_hash = str(sorted(colors.values()))
    return canonical_hash

# Load the AIDS dataset
print("Loading and preprocessing the dataset...")
dataset = TUDataset(root='/tmp/AIDS', name='AIDS', use_node_attr=True)

unique_graphs = []
unique_labels = []
seen_graphs = []

# Remove isomorphic graphs to ensure dataset uniqueness
for i, data in enumerate(tqdm(dataset, desc="Removing isomorphic graphs")):
    # Convert PyG graph to NetworkX for isomorphism checks
    g = nx.Graph()
    # Add nodes and edges
    g.add_nodes_from(range(data.num_nodes))
    edges = data.edge_index.t().tolist()
    g.add_edges_from(edges)

    # Check if a structurally identical graph has already been seen
    is_new = True
    for seen_g in seen_graphs:
        if is_isomorphic(g, seen_g):
            is_new = False
            break

    if is_new:
        unique_graphs.append(g)
        unique_labels.append(data.y.item())
        seen_graphs.append(g)

print(f"\nOriginal graphs: {len(dataset)}")
print(f"Unique graphs (after removing isomorphisms): {len(unique_graphs)}")

def is_isomorphic(g1, g2):
    """
    Check if two graphs are structurally isomorphic using Weisfeiler-Lehman hash.
    Uses clustering coefficient as node labels.
    """
    # Create copies to avoid modifying original graphs
    g1_copy = g1.copy()
    g2_copy = g2.copy()
    
    # Assign structural labels using clustering coefficient
    assign_structural_as_label(g1_copy, method='clustering', bins=8)
    assign_structural_as_label(g2_copy, method='clustering', bins=8)
    
    # Get WL hashes
    hash1 = weisfeiler_lehman_hash(g1_copy)
    hash2 = weisfeiler_lehman_hash(g2_copy)
    
    # Graphs are isomorphic if they have the same WL hash
    return hash1 == hash2

# Generate Graph2Vec embeddings
# The WL kernel function creates documents by collecting node labels from all iterations
print("\nGenerating Graph2Vec embeddings...")

def wl_kernel_labeling(graph, iterations=2):
    """
    Applies the Weisfeiler-Lehman (WL) kernel labeling.
    This generates a canonical representation of subgraphs to be used
    as 'words' for Doc2Vec.
    """
    current_labels = {node: str(graph.degree(node)) for node in graph.nodes()}
    all_labels = []

    for _ in range(iterations):
        new_labels = {}
        for node in graph.nodes():
            neighbor_labels = sorted([current_labels[neighbor] for neighbor in graph.neighbors(node)])
            new_label = current_labels[node] + "".join(neighbor_labels)
            new_labels[node] = new_label

        # Hash new labels to get a consistent representation
        label_mapping = {label: i for i, label in enumerate(sorted(set(new_labels.values())))}
        current_labels = {node: str(label_mapping[new_labels[node]]) for node in graph.nodes()}
        all_labels.extend(list(current_labels.values()))

    return all_labels

# Create documents for Doc2Vec using WL kernel labels
documents = []
for i, g in enumerate(tqdm(unique_graphs, desc="Creating graph documents")):
    labels = wl_kernel_labeling(g, iterations=3)
    documents.append(TaggedDocument(labels, [i]))

# Train the Doc2Vec model
embedding_dim = 128
model = Doc2Vec(documents, vector_size=embedding_dim, window=5, min_count=1, workers=4, epochs=10)

# Get the graph embeddings
embeddings = np.array([model.dv[i] for i in range(len(unique_graphs))])
labels = np.array(unique_labels)

print(f"Generated embeddings with dimension: {embedding_dim}")

# Train neural network classifier
print("\nTraining the neural network classifier...")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    embeddings, labels, test_size=0.2, random_state=42, stratify=labels
)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# Create TensorDatasets and DataLoaders
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# Define the neural network model
class GraphClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GraphClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Instantiate the model, loss function, and optimizer
input_dim = embedding_dim
hidden_dim = 64
output_dim = dataset.num_classes
model = GraphClassifier(input_dim, hidden_dim, output_dim)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
epochs = 50
for epoch in tqdm(range(epochs), desc="Training model"):
    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

# Evaluate the model
print("\nEvaluating the model...")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

# Calculate metrics
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

print("Classification Report:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")


def generate_anonymous_walks(graph, walk_length=5, num_walks=10):
    """
    Generates anonymous random walks for a given graph.
    
    Each walk is represented as a sequence of integers where each integer
    represents how many times a node has been visited in that walk.
    """
    all_walks = []
    nodes = list(graph.nodes())
    if not nodes:
        return []

    for _ in range(num_walks):
        # Start walk from a random node
        current_node = random.choice(nodes)
        walk_path = [current_node]

        # Track how many times each node has been visited in this walk
        visit_counts = {current_node: 1}
        anonymous_walk = [1] # First node is always visited once

        # Generate the anonymous walk
        for step in range(1, walk_length):
            # Get neighbors of current node
            neighbors = list(graph.neighbors(current_node))
            if not neighbors:
                # Can't continue if no neighbors
                break
            
            # Randomly choose next node from neighbors
            next_node = random.choice(neighbors)
            walk_path.append(next_node)
            
            # Update visit count for next node
            if next_node in visit_counts:
                visit_counts[next_node] += 1
            else:
                visit_counts[next_node] = 1
            
            # Add visit count to anonymous walk
            anonymous_walk.append(visit_counts[next_node])
            
            # Move to next node
            current_node = next_node

        # Convert the anonymous walk to a string for Doc2Vec
        all_walks.append([str(val) for val in anonymous_walk])

    return all_walks
