# Graph2Vec Classification Experiments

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
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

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

def generate_anonymous_walks(graph, walk_length=5, num_walks=10):
    """
    Generates a set of anonymous random walks for a given graph.

    Each anonymous walk is a sequence of integers where each integer represents
    the number of times a node has been visited so far in the walk.
    """
    all_walks = []
    nodes = list(graph.nodes())
    if not nodes:
        return []

    for _ in range(num_walks):
        # Start walk from a random node
        current_node = random.choice(nodes)
        walk_path = [current_node]

        # Track visit count for each node in this specific walk
        visit_counts = {current_node: 1}
        anonymous_walk = [1] # The first node is always visited once

        # Generate the anonymous walk
        for step in range(1, walk_length):
            # Get neighbors of current node
            neighbors = list(graph.neighbors(current_node))
            if not neighbors:
                # If no neighbors, we can't continue the walk
                break
            
            # Choose next node randomly from neighbors
            next_node = random.choice(neighbors)
            walk_path.append(next_node)
            
            # Update visit count for the next node
            if next_node in visit_counts:
                visit_counts[next_node] += 1
            else:
                visit_counts[next_node] = 1
            
            # Add the visit count to anonymous walk
            anonymous_walk.append(visit_counts[next_node])
            
            # Move to next node
            current_node = next_node

        # Convert the anonymous walk to a string for Doc2Vec
        all_walks.append([str(val) for val in anonymous_walk])

    return all_walks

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

def train_and_evaluate_classifier(embeddings, labels, embedding_dim, hidden_dim=64, epochs=50):
    """Train and evaluate the neural network classifier"""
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

    # Instantiate the model, loss function, and optimizer
    input_dim = embedding_dim
    output_dim = len(set(labels))
    model = GraphClassifier(input_dim, hidden_dim, output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # Evaluation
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

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def load_and_preprocess_data():
    """Load AIDS dataset and remove isomorphic graphs"""
    print("Loading and preprocessing the dataset...")
    dataset = TUDataset(root='/tmp/AIDS', name='AIDS', use_node_attr=True)

    unique_graphs = []
    unique_labels = []
    seen_graphs = []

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
    
    return unique_graphs, unique_labels

def experiment_a_wl_kernel(unique_graphs, unique_labels, embedding_dim=128):
    """Test WL Kernel with specified embedding dimension"""
    print(f"\n=== Experiment A: WL Kernel with {embedding_dim} embedding dimension ===")
    
    # Create documents for Doc2Vec using WL kernel labels
    documents = []
    for i, g in enumerate(tqdm(unique_graphs, desc="Creating WL documents")):
        labels = wl_kernel_labeling(g, iterations=3)
        documents.append(TaggedDocument(labels, [i]))

    # Train the Doc2Vec model
    model = Doc2Vec(documents, vector_size=embedding_dim, window=5, min_count=1, workers=4, epochs=10)

    # Get the graph embeddings
    embeddings = np.array([model.dv[i] for i in range(len(unique_graphs))])
    
    # Train and evaluate classifier
    results = train_and_evaluate_classifier(embeddings, unique_labels, embedding_dim)
    
    print(f"Results for WL Kernel (dim={embedding_dim}):")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}")
    
    return results

def experiment_b_vary_embedding_dimensions(unique_graphs, unique_labels):
    """Test different embedding dimensions (16 to 1024, steps of 2^x)"""
    print(f"\n=== Experiment B: Varying Embedding Dimensions ===")
    
    embedding_dims = [16, 32, 64, 128, 256, 512, 1024]
    results = []
    
    for dim in embedding_dims:
        print(f"\nTesting embedding dimension: {dim}")
        result = experiment_a_wl_kernel(unique_graphs, unique_labels, dim)
        result['embedding_dim'] = dim
        result['method'] = 'WL_Kernel'
        results.append(result)
    
    return results

def experiment_c_anonymous_walks(unique_graphs, unique_labels, embedding_dim=128, walk_length=5, num_walks=10):
    """Test Anonymous Walks with specified parameters"""
    print(f"\n=== Experiment C: Anonymous Walks (dim={embedding_dim}, walk_len={walk_length}, num_walks={num_walks}) ===")
    
    # Create documents for Doc2Vec using anonymous walks
    documents = []
    for i, g in enumerate(tqdm(unique_graphs, desc="Creating anonymous walk documents")):
        walks = generate_anonymous_walks(g, walk_length=walk_length, num_walks=num_walks)
        # Combine all walks from a graph into one document
        document_words = []
        for walk in walks:
            document_words.extend(walk)
        documents.append(TaggedDocument(document_words, [i]))

    # Train the Doc2Vec model
    model = Doc2Vec(documents, vector_size=embedding_dim, window=5, min_count=1, workers=4, epochs=10)

    # Get the graph embeddings
    embeddings = np.array([model.dv[i] for i in range(len(unique_graphs))])
    
    # Train and evaluate classifier
    results = train_and_evaluate_classifier(embeddings, unique_labels, embedding_dim)
    
    print(f"Results for Anonymous Walks (dim={embedding_dim}, walk_len={walk_length}, num_walks={num_walks}):")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}")
    
    return results

def experiment_d_vary_walk_length(unique_graphs, unique_labels, embedding_dim=128, num_walks=10):
    """Test different walk lengths from 5 to 105 with step of 10"""
    print(f"\n=== Experiment D: Varying Walk Length ===")
    
    walk_lengths = list(range(5, 106, 10))  # 5, 15, 25, ..., 105
    results = []
    
    for walk_len in walk_lengths:
        print(f"\nTesting walk length: {walk_len}")
        result = experiment_c_anonymous_walks(unique_graphs, unique_labels, embedding_dim, walk_len, num_walks)
        result['walk_length'] = walk_len
        result['num_walks'] = num_walks
        result['method'] = 'Anonymous_Walks'
        results.append(result)
    
    return results

def experiment_e_vary_num_walks(unique_graphs, unique_labels, embedding_dim=128, walk_length=5):
    """Test different numbers of walks from 10 to 1010 with step of 100"""
    print(f"\n=== Experiment E: Varying Number of Walks ===")
    
    num_walks_list = list(range(10, 1011, 100))  # 10, 110, 210, ..., 1010
    results = []
    
    for num_walks in num_walks_list:
        print(f"\nTesting number of walks: {num_walks}")
        result = experiment_c_anonymous_walks(unique_graphs, unique_labels, embedding_dim, walk_length, num_walks)
        result['walk_length'] = walk_length
        result['num_walks'] = num_walks
        result['method'] = 'Anonymous_Walks'
        results.append(result)
    
    return results

def create_visualizations(all_results):
    """Create charts for all experiments"""
    print("\n=== Creating Visualizations ===")
    
    # Convert results to DataFrame for plotting
    df_list = []
    for result in all_results:
        df_list.append(result)
    
    df = pd.DataFrame(df_list)
    
    # Set up plotting
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Graph2Vec Classification Results', fontsize=16)
    
    # Plot 1: Embedding Dimensions vs Performance
    if 'embedding_dim' in df.columns:
        embedding_results = df[df['method'] == 'WL_Kernel'].copy()
        if not embedding_results.empty:
            axes[0, 0].plot(embedding_results['embedding_dim'], embedding_results['accuracy'], 'o-', label='Accuracy')
            axes[0, 0].plot(embedding_results['embedding_dim'], embedding_results['f1'], 's-', label='F1 Score')
            axes[0, 0].set_xlabel('Embedding Dimension')
            axes[0, 0].set_ylabel('Score')
            axes[0, 0].set_title('WL Kernel: Embedding Dimension vs Performance')
            axes[0, 0].legend()
            axes[0, 0].set_xscale('log', base=2)
            axes[0, 0].grid(True)
    
    # Plot 2: Walk Length vs Performance
    if 'walk_length' in df.columns:
        walk_length_results = df[df['method'] == 'Anonymous_Walks'].copy()
        if not walk_length_results.empty:
            # Group by walk_length and take mean if multiple results
            walk_agg = walk_length_results.groupby('walk_length').agg({
                'accuracy': 'mean',
                'f1': 'mean'
            }).reset_index()
            
            axes[0, 1].plot(walk_agg['walk_length'], walk_agg['accuracy'], 'o-', label='Accuracy')
            axes[0, 1].plot(walk_agg['walk_length'], walk_agg['f1'], 's-', label='F1 Score')
            axes[0, 1].set_xlabel('Walk Length')
            axes[0, 1].set_ylabel('Score')
            axes[0, 1].set_title('Anonymous Walks: Walk Length vs Performance')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
    
    # Plot 3: Number of Walks vs Performance
    if 'num_walks' in df.columns:
        num_walks_results = df[df['method'] == 'Anonymous_Walks'].copy()
        if not num_walks_results.empty:
            # Group by num_walks and take mean if multiple results
            walks_agg = num_walks_results.groupby('num_walks').agg({
                'accuracy': 'mean',
                'f1': 'mean'
            }).reset_index()
            
            axes[1, 0].plot(walks_agg['num_walks'], walks_agg['accuracy'], 'o-', label='Accuracy')
            axes[1, 0].plot(walks_agg['num_walks'], walks_agg['f1'], 's-', label='F1 Score')
            axes[1, 0].set_xlabel('Number of Walks')
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].set_title('Anonymous Walks: Number of Walks vs Performance')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
    
    # Plot 4: Method Comparison
    method_comparison = df.groupby('method').agg({
        'accuracy': 'mean',
        'precision': 'mean',
        'recall': 'mean',
        'f1': 'mean'
    }).reset_index()
    
    if not method_comparison.empty:
        x = range(len(method_comparison))
        width = 0.2
        axes[1, 1].bar([i - width for i in x], method_comparison['accuracy'], width, label='Accuracy')
        axes[1, 1].bar(x, method_comparison['precision'], width, label='Precision')
        axes[1, 1].bar([i + width for i in x], method_comparison['recall'], width, label='Recall')
        axes[1, 1].bar([i + 2*width for i in x], method_comparison['f1'], width, label='F1')
        axes[1, 1].set_xlabel('Method')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Method Comparison')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(method_comparison['method'])
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('graph2vec_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df

def find_best_parameters(df):
    """Find the best parameter combinations"""
    print("\n=== Finding Best Parameters ===")
    
    # Look at anonymous walks results
    anonymous_results = df[df['method'] == 'Anonymous_Walks'].copy()
    
    if anonymous_results.empty:
        print("No anonymous walks results found.")
        return None
    
    # Find the best F1 score
    best_f1_idx = anonymous_results['f1'].idxmax()
    best_result = anonymous_results.loc[best_f1_idx]
    
    print(f"Best F1 Score: {best_result['f1']:.4f}")
    print(f"Best Walk Length: {best_result.get('walk_length', 'N/A')}")
    print(f"Best Number of Walks: {best_result.get('num_walks', 'N/A')}")
    print(f"Accuracy: {best_result['accuracy']:.4f}")
    print(f"Precision: {best_result['precision']:.4f}")
    print(f"Recall: {best_result['recall']:.4f}")
    
    return best_result

def main():
    """Run all experiments"""
    print("Starting Graph2Vec Classification Experiments")
    print("=" * 50)
    
    # Load and preprocess data
    unique_graphs, unique_labels = load_and_preprocess_data()
    
    all_results = []
    
    # Run Experiment A: WL Kernel baseline
    result_a = experiment_a_wl_kernel(unique_graphs, unique_labels, 128)
    result_a['method'] = 'WL_Kernel'
    result_a['embedding_dim'] = 128
    all_results.append(result_a)
    
    # Run Experiment B: Test different embedding dimensions
    results_b = experiment_b_vary_embedding_dimensions(unique_graphs, unique_labels)
    all_results.extend(results_b)
    
    # Run Experiment C: Anonymous walks baseline
    result_c = experiment_c_anonymous_walks(unique_graphs, unique_labels, 128, 5, 10)
    result_c['method'] = 'Anonymous_Walks'
    result_c['embedding_dim'] = 128
    result_c['walk_length'] = 5
    result_c['num_walks'] = 10
    all_results.append(result_c)
    
    # Run Experiment D: Test different walk lengths
    results_d = experiment_d_vary_walk_length(unique_graphs, unique_labels, 128, 10)
    all_results.extend(results_d)
    
    # Run Experiment E: Test different numbers of walks
    results_e = experiment_e_vary_num_walks(unique_graphs, unique_labels, 128, 5)
    all_results.extend(results_e)
    
    # Create visualizations and analyze results
    df = create_visualizations(all_results)
    
    # Find best parameter combinations
    best_params = find_best_parameters(df)
    
    # Save results to CSV file
    df.to_csv('graph2vec_experiment_results.csv', index=False)
    print(f"\nResults saved to 'graph2vec_experiment_results.csv'")
    
    return df, best_params

if __name__ == "__main__":
    results_df, best_params = main()
