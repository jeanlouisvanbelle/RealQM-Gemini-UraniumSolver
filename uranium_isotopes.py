import numpy as np

def build_custom_uranium_isotope(mass_number, n_buffer_neutrons):
    """
    Dynamically builds a Uranium isotope by enforcing strict mass bounds.
    Total loops must equal exactly mass_number (A).
    """
    from uranium_core import generate_alpha_offsets
    
    coords = []
    loop_types = []
    alpha_offsets = generate_alpha_offsets()
    
    # 1. Core 41 Alpha Blocks (164 loops)
    alpha_centers = [[0.0, 0.0, 0.0]]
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
        
    r_shell2 = 3.6
    for i in range(28):
        angle = i * (2 * np.pi / 28)
        z_tilt = 1.5 * np.sin(2 * angle)
        alpha_centers.append([r_shell2 * np.cos(angle), r_shell2 * np.sin(angle), z_tilt])
        
    for center in alpha_centers:
        for idx, offset in enumerate(alpha_offsets):
            coords.append(np.array(center) + offset)
            loop_types.append('p' if idx % 2 == 0 else 'n')
            
    # 2. Polar Neon-20 Caps (20 loops)
    cap_centers = [[0.0, 1.2, 5.0], [1.0, -0.6, 5.0], [-1.0, -0.6, 5.0], [0.0, 0.8, -5.0], [0.0, -0.8, -5.0]]
    for center in cap_centers:
        for idx, offset in enumerate(alpha_offsets):
            coords.append(np.array(center) + offset)
            loop_types.append('p' if idx % 2 == 0 else 'n')
            
    # 3. Core Buffering Neutrons (Variable)
    if n_buffer_neutrons > 0:
        for i in range(n_buffer_neutrons):
            angle = i * (2 * np.pi / n_buffer_neutrons)
            coords.append([2.7 * np.cos(angle), 2.7 * np.sin(angle), 0.5 * (i % 2 - 0.5)])
            loop_types.append('n')
            
    # 4. Dynamic Outer Fringe Satellites (Enforces Exact Mass Constraints)
    core_populated_nodes = 164 + 20 + n_buffer_neutrons
    n_fringe_neutrons = mass_number - core_populated_nodes
    
    if n_fringe_neutrons > 0:
        r_fringe = 6.8
        for i in range(n_fringe_neutrons):
            angle = i * (2 * np.pi / n_fringe_neutrons)
            coords.append([r_fringe * np.cos(angle), r_fringe * np.sin(angle), 0.0])
            loop_types.append('n')
            
    return np.array(coords), loop_types
