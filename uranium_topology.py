import numpy as np
import scipy.linalg as la
from uranium_core import initialize_uranium238_network, compute_heavy_energy_matrix

def run_uranium_macro_audit():
    print("="*60)
    print("SUNDANCE HEAVY TERMINAL: INITIALIZING 238-U MULTI-CORE AUDIT")
    print("="*60)
    
    # 1. Initialize the 238-body multi-core network
    coords, loop_types = initialize_uranium238_network()
    print(f"[SUCCESS] Macro-Network Factored: {len(coords)} x {len(coords)} Matrix Generated.")
    
    # 2. Extract Total Energy Matrix (H) using the expanded horizon operators
    print("[RUNNING] Computing heavy phase retardation and horizon matrices...")
    H = compute_heavy_energy_matrix(coords, loop_types)
    
    # 3. Build Adjacency and Graph Laplacian Matrix
    Adjacency = np.abs(np.minimum(H, 0.0))
    np.fill_diagonal(Adjacency, 0.0)
    
    Degree = np.diag(np.sum(Adjacency, axis=1))
    Laplacian = Degree - Adjacency
    
    # 4. Eigenvalue Decomposition
    print("[RUNNING] Resolving heavy graph spectral radius...")
    eigenvalues, eigenvectors = la.eigh(Laplacian)
    
    # Sort ascending
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # 5. Extract Fiedler tracking parameters
    fiedler_val = eigenvalues[1]
    fiedler_vec = eigenvectors[:, 1]
    
    print("\n--- MACRO-NUCLEAR INTEGRITY TELEMETRY ---")
    print(f"Spectral Graph Radius (Max Eigenvalue): {eigenvalues[-1]:.4f}")
    print(f"Fiedler Structural Connection Value  : {fiedler_val:.4f}")
    
    # 6. Analyze the Block Factorization Split
    positive_nodes = np.sum(fiedler_vec > 1e-5)
    negative_nodes = np.sum(fiedler_vec < -1e-5)
    
    print("\n--- FIEDLER HEAVY FACTORIZATION MAP ---")
    print(f"Core Anchor Group Nodes (+) : {positive_nodes}")
    print(f"Auxiliary Cap Group Nodes (-): {negative_nodes}")
    
    print("\n[ANALYSIS]: Telemetry monitoring successfully logged.")
    print("Ready to analyze block-diagonal structural fragmentation limits.")
    print("="*60)

if __name__ == "__main__":
    run_uranium_macro_audit()
