import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize
from uranium_core import initialize_uranium238_network

def compute_oriented_heavy_matrix_vectorized(coords, loop_types, angles, r_cutoff=2.8, a=0.15):
    """
    Supercharged Vectorized H matrix computation using pure NumPy broadcasting.
    Eliminates slow nested Python loops.
    """
    A = len(coords)
    lambda_c = 0.2103  
    
    # 1. Vectorized construction of 3D orientation vectors
    thetas = angles[0::2]
    phis = angles[1::2]
    
    # Shape (A, 3)
    orientations = np.stack([
        np.sin(thetas) * np.cos(phis),
        np.sin(thetas) * np.sin(phis),
        np.cos(thetas)
    ], axis=-1)
    
    # 2. Vectorized distance matrix computation (A, A)
    # Reconstructs Euclidean distances instantly using broadcasting
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    r_matrix = np.linalg.norm(diff, axis=-1)
    
    # 3. Compute continuous boundary operators simultaneously
    f_cut_matrix = 1.0 / (1.0 + np.exp((r_matrix - r_cutoff) / a))
    
    # True Dot-Product Angular Alignment Matrix (A, A) via Matrix Multiplication
    angular_alignment_matrix = np.dot(orientations, orientations.T)
    
    alpha_matrix = r_matrix / lambda_c
    phase_modulation_matrix = np.cos(alpha_matrix)
    
    # 4. Compute Total Off-Diagonal Magnetic Induction Tensor
    H = -12.5 / (r_matrix + 0.1) * f_cut_matrix * phase_modulation_matrix * angular_alignment_matrix
    
    # 5. Inject Localized Coulomb Repulsion (Proton-Proton Only)
    is_proton = np.array([1.0 if t == 'p' else 0.0 for t in loop_types])
    proton_mask = is_proton[:, np.newaxis] * is_proton[np.newaxis, :]
    
    E_coul_matrix = 1.44 / (r_matrix + 0.05) * proton_mask
    H += E_coul_matrix
    
    # 6. Establish Diagonal Self-Energies
    diag_energies = np.array([938.27 if t == 'p' else 939.57 for t in loop_types])
    np.fill_diagonal(H, diag_energies)
            
    return H

def uranium_objective(angles, coords, loop_types):
    """Target function: minimizes the ground state floor (maximizes entrainment)."""
    H = compute_oriented_heavy_matrix_vectorized(coords, loop_types, angles)
    Adjacency = np.abs(np.minimum(H, 0.0))
    np.fill_diagonal(Adjacency, 0.0)
    Degree = np.diag(np.sum(Adjacency, axis=1))
    Laplacian = Degree - Adjacency
    
    eigenvalues = la.eigvalsh(Laplacian)
    return eigenvalues[-1]  

def run_uranium_optimization():
    print("="*60)
    print("SUNDANCE SUPERCHARGED OPTIMIZER: INITIATING 238-U VECHTORIZED DESCENT")
    print("="*60)
    
    # 1. Fetch baseline Uranium-238 coordinates
    coords, loop_types = initialize_uranium238_network()
    A = len(coords)
    
    # Random seeding to break the Zero-Gradient Lock across 476 angles
    np.random.seed(42)  
    initial_angles = np.random.uniform(0.01, 0.1, 2 * A)
    
    bounds = [(0, np.pi), (0, 2*np.pi)] * A
        
    print("[RUNNING] Minimizing 476-DOF structural phase alignment vectors...")
    # Capped at 5 iterations for testing; notice how fast it clears now
    res = minimize(uranium_objective, initial_angles, args=(coords, loop_types),
                   method='L-BFGS-B', bounds=bounds, options={'maxiter': 5})
    
    optimized_angles = res.x
    
    # 2. Extract telemetry post-optimization
    H_opt = compute_oriented_heavy_matrix_vectorized(coords, loop_types, optimized_angles)
    Adjacency = np.abs(np.minimum(H_opt, 0.0))
    np.fill_diagonal(Adjacency, 0.0)
    Degree = np.diag(np.sum(Adjacency, axis=1))
    Laplacian = Degree - Adjacency
    eigenvalues, _ = la.eigh(Laplacian)
    
    print("\n--- HEAVY OPTIMIZATION RESULTS SUMMARY ---")
    print(f"Optimized Spectral Graph Radius: {eigenvalues[-1]:.4f}")
    print(f"Optimized Fiedler Value       : {eigenvalues[1]:.4f}")  # FIX APPLIED HERE
    
    # 3. Data File Generator Export
    filename = "sundance_uranium_telemetry.txt"
    with open(filename, "w") as f:
        f.write("=== SUNDANCE HEAVY TELEMETRY EXPORT ===\n")
        f.write(f"Target Nucleus: 238-U multi-core network\n")
        f.write(f"Optimized Spectral Graph Radius: {eigenvalues[-1]:.6f}\n")
        f.write(f"Optimized Fiedler Value       : {eigenvalues[1]:.6f}\n")  # FIX APPLIED HERE
            
    print(f"\n[EXPORT SUCCESS]: Telemetry data successfully saved to {filename}")
    print("="*60)

if __name__ == "__main__":
    run_uranium_optimization()
