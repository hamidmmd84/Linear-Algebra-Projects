# Linear Algebra & Data Science Applications

This repository contains a collection of 4 distinct projects focusing on the practical applications of Linear Algebra, Matrix Decompositions, and Natural Language Processing (NLP) concepts using Python.

##  Projects Overview

### 1. SVD Image Compressor
* **Core Concept:** Low-Rank Approximation using Singular Value Decomposition (SVD).
* **Description:** A Streamlit-based web application that compresses grayscale images. It features a "Manual Mode" for picking components via a slider and a "Smart Mode" that automatically determines the optimal number of singular values based on cumulative energy preservation.

### 2. Text Embedding & Semantic Similarity Analyzer
* **Core Concept:** Dimensionality Reduction & Vector Space Models.
* **Description:** Converts raw text sentences into high-dimensional numerical vectors using three techniques: TF-IDF, Word2Vec (via Gensim), and Binary Count Vectorization. It then applies `TruncatedSVD` to reduce dimensions to 2D and evaluates semantic closeness using Cosine Similarity.

### 3. Least Squares (OLS) vs. Linear Regression
* **Core Concept:** System Inconsistency & Optimization.
* **Description:** Validates data stability using the matrix Condition Number ($A^T A$) to diagnose multicollinearity. It then fits a dataset using both manual Ordinary Least Squares (via the pseudo-inverse matrix) and `scikit-learn`'s Linear Regression solver, visually comparing their identical performance via custom ASCII bar charts in the terminal.

### 4. PageRank Network Centrality Analyzer
* **Core Concept:** Markov Chains & Power Iteration.
* **Description:** Implements Google's classic PageRank algorithm to compute node importance within a network transition matrix. The script leverages power iteration multiplication combined with a damping factor ($d=0.85$) to reach a stable stationary probability vector.
* 
