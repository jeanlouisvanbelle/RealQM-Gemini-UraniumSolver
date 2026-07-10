import numpy as np

def generate_alpha_offsets():
    """Tetrahedral internal coordinate loop offsets for an alpha block."""
    d = 0.8415 / np.sqrt(3)
    return np.array([
        [ d,  d,  d], [-d, -d,  d],
        [-d,  d, -d], [ d, -d, -d]
    ])

def initialize_uranium238_network():
    """
    Initializes Uranium-238 (A=238) using hierarchical multi-core factorization:
    - Lead-208 Core Anchor (41 Alpha Blocks + 44 Core Neutrons = 208 nodes)
    - Neon-20 Auxiliary Caps (5 Alpha Blocks = 20 nodes)
    - External Valence Satellites (10 excess Neutron loops = 10 nodes)
    Total Matrix Size: 238 x 238
    """
    coords = []
    loop_types = []
    alpha_offsets = generate_alpha_offsets()
    
    # === MODULE 1: THE LEAD-208 CENTRAL ANCHOR ===
    # Modelled macroscopically as concentric shell layers of alpha blocks
    # Layer 1: Central alpha block at origin
    alpha_centers = [[0.0, 0.0, 0.0]]
    
    # Layer 2: 12 alpha blocks in an icosahedral shell (radius = 1.8 fm)
    r_shell1 = 1.8
    phi_gold = (1 + np.sqrt(5)) / 2
    ico_vertices = [
        [0, 1, phi_gold], [0, 1, -phi_gold], [0, -1, phi_gold], [0, -1, -phi_gold],
        [1, phi_gold, 0], [1, -phi_gold, 0], [-1, phi_gold, 0], [-1, -phi_gold, 0],
        [phi_gold, 0, 1], [phi_gold, 0, -1], [-phi_gold, 0, 1], [-phi_gold, 0, -1]
    ]
    for v in ico_vertices:
        n_v = np.array(v) / np.linalg.norm(v)
        alpha_centers.append(list(n_v * r_shell1))
        
    # Layer 3: 28 alpha blocks in an outer macro-shell (radius = 3.6 fm)
    r_shell2 = 3.6
    for i in range(28):
        angle = i * (2 * np.pi / 28)
        z_tilt = 1.5 * np.sin(2 * angle) # Out of plane structural fluctuation
        alpha_centers.append([r_shell2 * np.cos(angle), r_shell2 * np.sin(angle), z_tilt])
        
    # Distribute loops for the 41 core blocks
    for center in alpha_centers:
        for idx, offset in enumerate(alpha_offsets):
            coords.append(np.array(center) + offset)
            loop_types.append('p' if idx % 2 == 0 else 'n')
            
    # Inject the 44 internal buffering neutrons assigned to the Lead core
    for i in range(44):
        angle = i * (2 * np.pi / 44)
        coords.append([2.7 * np.cos(angle), 2.7 * np.sin(angle), 0.5 * (i % 2 - 0.5)])
        loop_types.append('n')
        
    # === MODULE 2: THE NEON-20 AUXILIARY CAPS ===
    # 5 remaining alpha blocks (20 loops) splitting into polar caps
    cap_centers = [
        [ 0.0,  1.2,  5.0],  # Top Cap Triad 1
        [ 1.0, -0.6,  5.0],  # Top Cap Triad 2
        [-1.0, -0.6,  5.0],  # Top Cap Triad 3
        [ 0.0,  0.8, -5.0],  # Bottom Cap Gate 1
        [ 0.0, -0.8, -5.0]   # Bottom Cap Gate 2
    ]
    
    # Properly expand each cap center into 4 nucleon loops
    for center in cap_centers:
        for idx, offset in enumerate(alpha_offsets):
            coords.append(np.array(center) + offset)
            loop_types.append('p' if idx % 2 == 0 else 'n')
    
    # === MODULE 3: EXTERNAL VALENCE SATELLITES ===
    r_fringe = 6.8
    for i in range(10):
        angle = i * (2 * np.pi / 10)
        coords.append([r_fringe * np.cos(angle), r_fringe * np.sin(angle), 0.0])
        loop_types.append('n')
        
    return np.array(coords), loop_types

def compute_heavy_energy_matrix(coords, loop_types, r_cutoff=2.8, a=0.15):
    """
    Computes the 238x238 H matrix mapping advanced boundary operators.
    Includes Phase Retardation and Fermi-Dirac cutoffs for macro-radii.
    """
    A = len(coords)
    H = np.zeros((A, A))
    lambda_c = 0.2103  # Reduced Compton wavelength in fm
    
    for i in range(A):
        for j in range(A):
            if i == j:
                H[i, j] = 938.27 if loop_types[i] == 'p' else 939.57
                continue
                
            r_ij = np.linalg.norm(coords[i] - coords[j])
            
            # Fermi-Dirac Cutoff Operator
            f_cut = 1.0 / (1.0 + np.exp((r_ij - r_cutoff) / a))
            
            # Relativistic Retardation Phase (Zitterbewegung Clock Cycle)
            alpha_ij = r_ij / lambda_c
            phase_modulation = np.cos(alpha_ij)
            
            # Neumann Attraction Matrix Term
            E_mag = -12.5 / (r_ij + 0.1) * f_cut * phase_modulation
            
            # Sparse Coulomb Contact Layer
            E_coul = 0.0
            if loop_types[i] == 'p' and loop_types[j] == 'p':
                E_coul = 1.44 / (r_ij + 0.05)
                
            H[i, j] = E_mag + E_coul
            
    return H
