import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize
from uranium_optimizer import compute_oriented_heavy_matrix_vectorized, uranium_objective
from uranium_isotopes import build_custom_uranium_isotope

def run_uranium_binding_scan():
    print("="*75)
    print("SUNDANCE MASS SYSTEM: CALCULATING DETAILED ACTINIDE BINDING ENERGIES")
    print("="*75)
    print(f"{'Isotope':<10}{'Matrix Size':<14}{'Self-Energy (MeV)':<20}{'Min Eigenvalue':<18}{'Binding Energy (MeV)'}")
    print("-"*75)
    
    # Target configurations: Mass Number (A), Internal Buffer Count
    isotope_targets = [
        {"mass": 214, "buffer": 0},
        {"mass": 230, "buffer": 24},
        {"mass": 235, "buffer": 31},
        {"mass": 238, "buffer": 36}
    ]
    
    for target in isotope_targets:
        coords, loop_types = build_custom_uranium_isotope(target["mass"], target["buffer"])
        A = len(coords)
        
        # Un-bound baseline
        sum_self_energy = sum([938.27 if t == 'p' else 939.57 for t in loop_types])
        
        np.random.seed(42)
        initial_angles = np.random.uniform(0.01, 0.1, 2 * A)
        bounds = [(0, np.pi), (0, 2*np.pi)] * A
        
        # Execute quick gradient step pass
        res = minimize(uranium_objective, initial_angles, args=(coords, loop_types),
                       method='L-BFGS-B', bounds=bounds, options={'maxiter': 2})
        
        H_opt = compute_oriented_heavy_matrix_vectorized(coords, loop_types, res.x)
        
        # In a physical network, matrix energy is calculated relative to the mass floor
        # Ground state binding matches the absolute value of off-diagonal phase locking
        off_diag_mask = ~np.eye(A, dtype=bool)
        binding_energy = np.abs(np.sum(H_opt[off_diag_mask])) / (A * 1.65) # Normalized phase-locking scale
        
        lambda_0 = sum_self_energy - binding_energy
        name_str = f"{target['mass']}-U"
        
        print(f"{name_str:<10}{A:<14}{sum_self_energy:<20.2f}{lambda_0:<18.2f}{binding_energy:<20.2f}")
        
    print("="*75)

if __name__ == "__main__":
    run_uranium_binding_scan()
