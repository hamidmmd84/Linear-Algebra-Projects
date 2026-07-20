import numpy as np

def compute_pagerank(M, d=0.85, max_iter=100, tol=1e-6):
    N = M.shape[0]
    v = np.ones(N) / N

    for i in range(max_iter):
        v_next = d * (M @ v) + (1 - d) / N

        if np.linalg.norm(v_next - v, 1) < tol:
            print(f"Algorithm converged successfully in {i+1} iterations.")
            return v_next

        v = v_next
    print("Reached maximum iterations without perfect convergence.")
    return v

if __name__ == "__main__":
    print("=" * 50)
    print("PAGERANK NETWORK CENTRALITY ANALYZER")
    print("=" * 50)

    M = np.array([[0, 0.5, 1, 0], [0.5, 0, 0, 0], [0.5, 0, 0, 1], [0, 0.5, 0, 0]])

    pagerank_scores = compute_pagerank(M)

    print("\nNode Centrality Scores (PageRank):")
    for node, score in enumerate(pagerank_scores):
        print(f"Node {node} Centrality: {score:.6f}")
    print(f"\nSum of scores (Must be 1.0): {np.sum(pagerank_scores):.2f}")
    print("=" * 50)