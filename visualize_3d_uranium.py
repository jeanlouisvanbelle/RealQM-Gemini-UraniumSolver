import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from uranium_core import initialize_uranium238_network

def generate_3d_uranium_plot():
    # 1. Fetch the validated 238-nucleon coordinates
    coords, loop_types = initialize_uranium238_network()
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 2. Categorize loops dynamically based on position to color-code modules
    # Lead-208 core loops (within 4.5 fm), Neon Caps (at |Z| ~ 5.0 fm), Satellites (at R ~ 6.8 fm)
    colors = []
    markers = []
    sizes = []
    
    for i in range(238):
        dist = np.sqrt(x[i]**2 + y[i]**2 + z[i]**2)
        if dist > 6.0:  # External Fringe Satellites
            colors.append('red')
            markers.append('*')
            sizes.append(180)
        elif abs(z[i]) > 4.5:  # Polar Neon Auxiliary Caps
            colors.append('magenta')
            markers.append('^')
            sizes.append(120)
        else:  # Central Lead-208 Anchor Core
            colors.append('darkblue' if loop_types[i] == 'p' else 'skyblue')
            markers.append('o' if loop_types[i] == 'p' else 'D')
            sizes.append(60)

    # 3. Scatter plot the 238 body loops
    for i in range(238):
        ax.scatter(x[i], y[i], z[i], c=colors[i], marker=markers[i], s=sizes[i], edgecolors='black', alpha=0.8)

    # Styling and Macro-Boundary Annotations
    ax.set_title("Uranium-238 Multi-Core Macro-Network (A=238)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Spatial X (fm)")
    ax.set_ylabel("Spatial Y (fm)")
    ax.set_zlabel("Spatial Z (fm)")
    
    # Draw reference circles to frame the concentric shell layers
    u_angles = np.linspace(0, 2*np.pi, 100)
    ax.plot(6.8 * np.cos(u_angles), 6.8 * np.sin(u_angles), 0, color='red', linestyle='--', alpha=0.3, label='Fringe Satellite Horizon')
    ax.plot(3.6 * np.cos(u_angles), 3.6 * np.sin(u_angles), 0, color='darkblue', linestyle=':', alpha=0.3, label='Lead Core Outer Shell')
    
    # Adjust camera angle to perfectly view the polar cap separation
    ax.view_init(elev=20, azim=60)
    
    # Create manual legend to avoid duplicates
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Lead Core Protons', markerfacecolor='darkblue', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='D', color='w', label='Lead Core/Buffer Neutrons', markerfacecolor='skyblue', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='^', color='w', label='Neon-20 Polar Caps', markerfacecolor='magenta', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='*', color='w', label='Fringe Satellites', markerfacecolor='red', markersize=12, markeredgecolor='black')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.savefig("uranium238_3d_macro_map.png", dpi=150, bbox_inches='tight')
    print("[SUCCESS] Uranium 3D macro-network map saved as 'uranium238_3d_macro_map.png'")
    plt.show()

if __name__ == "__main__":
    generate_3d_uranium_plot()
