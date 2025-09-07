# Graph2Vec Classification Assignment

This assignment implements Graph2Vec for graph classification using the AIDS dataset. The project compares two different approaches for creating graph embeddings and evaluates their performance across various parameter configurations.

## Project Overview

The main goal is to implement and compare two document construction methods for Graph2Vec:
1. **WL Kernel Method**: Using Weisfeiler-Lehman kernel labels as documents
2. **Anonymous Walks Method**: Using anonymous random walks as document sentences

## Assignment Requirements

### Functions to Implement

1. **`is_isomorphic(g1, g2)`**: Check if two graphs are structurally isomorphic
2. **`generate_anonymous_walks(graph, walk_length=5, num_walks=10)`**: Generate anonymous random walks

### Experiments to Conduct

- **Experiment A**: WL Kernel with 128 embedding dimension
- **Experiment B**: Vary embedding dimensions (16, 32, 64, 128, 256, 512, 1024)
- **Experiment C**: Anonymous Walk with 128 embedding dimension
- **Experiment D**: Vary walk length (5 to 105, step of 10)
- **Experiment E**: Vary number of walks (10 to 1010, step of 100)

## Files Structure

- `main2-template.py`: Main implementation with required functions
- `graph2vec_experiments.py`: Complete experiment suite
- `requirements.txt`: Python dependencies
- `graph2vec_experiment_results.csv`: Experimental results
- `graph2vec_results.png`: Performance visualizations

## How to Run

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run experiments:
```bash
python graph2vec_experiments.py
```

## Results

The experiments generate performance metrics (Accuracy, Precision, Recall, F1) for different parameter configurations and identify the best parameter combinations for each method.

## Implementation Notes

- Uses clustering coefficient for isomorphism testing (from previous task)
- Implements Doc2Vec for graph embedding generation
- Neural network classifier for final classification
- 80/20 train/test split for evaluation
