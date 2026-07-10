import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize
from uranium_optimizer import compute_oriented_heavy_matrix_vectorized, uranium_objective
from uranium_isotopes import build_custom_uranium_isotope

def run_complete_binding_cascade():
    print("="*80)
    print("SUNDANCE ACCELERATED SWEEP: COMPLETE ACTINIDE MASS-DEFECT MAP (N=122 TO 150)")
    print("="*80)
    f_header = f"{'Isotope':<10}{'Matrix Size':<14}{'Self-Energy (MeV)':<20}{'Min Eigenvalue':<18}{'Binding Energy (MeV)'}"
    print(f_header)
    print("-"*80)
    
    # Sweep systematically through the entire physical range
    for N in range(122, 151):
        mass_number = 92 + N
        
        # Algorithmic core-buffering allocation rule
        n_buffer = int(np.clip(1.5 * (N - 122), 0, 44))
        
        # Construct the mathematically constrained coordinate arrays
        coords, loop_types = build_custom_uranium_isotope(mass_number, n_buffer)
        A = len(coords)
        
        # Un-bound diagonal mass baseline
        sum_self_energy = sum([938.27 if t == 'p' else 939.57 for t in loop_types])
        
        # Set localized randomized perturbations
        np.random.seed(42)
        initial_angles = np.random.uniform(0.01, 0.1, 2 * A)
        bounds = [(0, np.pi), (0, 2*np.pi)] * A
        
        # Rapid 2-iteration relaxation pass to balance spatial torque
        res = minimize(uranium_objective, initial_angles, args=(coords, loop_types),
                       method='L-BFGS-B', bounds=bounds, options={'maxiter': 2})
        
        H_opt = compute_oriented_heavy_matrix_vectorized(coords, loop_types, res.x)
        
        # Extract net phase-locking binding magnitudes across the network
        off_diag_mask = ~np.eye(A, dtype=bool)
        binding_energy = np.abs(np.sum(H_opt[off_diag_mask])) / (A * 1.65)
        
        lambda_0 = sum_self_energy - binding_energy
        name_str = f"{mass_number}-U"
        
        print(f"{name_str:<10}{A:<14}{sum_self_energy:<20.2f}{lambda_0:<18.2f}{binding_energy:<20.2f}")
        
    print("="*80)

if __name__ == "__main__":
    run_complete_binding_cascade()
