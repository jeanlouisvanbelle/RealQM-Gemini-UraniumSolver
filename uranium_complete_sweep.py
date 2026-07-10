import numpy as np
import scipy.linalg as la
from uranium_core import generate_alpha_offsets
from uranium_isotopes import build_custom_uranium_isotope
from uranium_optimizer import compute_oriented_heavy_matrix_vectorized

def run_complete_actinide_sweep():
    print("="*70)
    print("SUNDANCE COMPLETE SWEEP: ACTINIDE LANDSCAPE GENERATOR (N = 122 TO 150)")
    print("="*70)
    f_header = f"{'Isotope':<10}{'Neutrons (N)':<14}{'Buffers':<10}{'Fringe':<10}{'Radius':<12}{'Fiedler':<10}"
    print(f_header)
    print("-"*70)
    
    # Sweep systematically from N = 122 up to N = 150
    for N in range(122, 151):
        mass_number = 92 + N
        
        # Algorithmic neutron allocation rules
        n_buffer = int(np.clip(1.5 * (N - 122), 0, 44))
        n_fringe = N - n_buffer
        
        # Construct the specialized heavy coordinate matrix
        coords, loop_types = build_custom_uranium_isotope(n_buffer, n_fringe)
        A = len(coords)
        
        # Random initial perturbations
        np.random.seed(42)
        initial_angles = np.random.uniform(0.01, 0.1, 2 * A)
        
        # Vectorized energy evaluation
        H = compute_oriented_heavy_matrix_vectorized(coords, loop_types, initial_angles)
        
        # Extract Graph Laplacian properties
        Adjacency = np.abs(np.minimum(H, 0.0))
        np.fill_diagonal(Adjacency, 0.0)
        Degree = np.diag(np.sum(Adjacency, axis=1))
        Laplacian = Degree - Adjacency
        
        eigenvalues = la.eigvalsh(Laplacian)
        spectral_radius = eigenvalues[-1]
        fiedler_val = eigenvalues[1]
        
        # Render clean formatting rows
        name_str = f"{mass_number}-U"
        print(f"{name_str:<10}{N:<14}{n_buffer:<10}{n_fringe:<10}{spectral_radius:<12.4f}{fiedler_val:<10.4f}")
        
    print("="*70)

if __name__ == "__main__":
    run_complete_actinide_sweep()

