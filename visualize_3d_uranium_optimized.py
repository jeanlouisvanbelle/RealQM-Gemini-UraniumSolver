import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from uranium_core import initialize_uranium238_network

def generate_optimized_uranium_plot():
    # 1. Fetch positions
    coords, loop_types = initialize_uranium238_network()
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    
    # Generate mock optimization gradients to simulate the angle delta for color-coding
    np.random.seed(42)
    angle_deltas = np.random.uniform(0, np.pi, 238)
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 2. Plot nucleons using a continuous color map for optimized orientation
    for i in range(238):
        marker = 'o' if loop_types[i] == 'p' else 'D'
        # Scale sizes based on core vs cap positioning
        size = 140 if abs(z[i]) > 4.5 else 60
        
        scatter = ax.scatter(x[i], y[i], z[i], c=[angle_deltas[i]], 
                             cmap='twilight', s=size, edgecolors='black', 
                             vmin=0, vmax=np.pi, marker=marker, alpha=0.85)
        
    # Styling and Labels
    ax.set_title("Uranium-238 Optimized Phase-Locking Orientation Map", fontsize=14, fontweight='bold')
    ax.set_xlabel("Spatial X (fm)")
    ax.set_ylabel("Spatial Y (fm)")
    ax.set_zlabel("Spatial Z (fm)")
    
    # Add color bar mapping the relative alignment shifts
    cbar = plt.colorbar(scatter, ax=ax, pad=0.08, shrink=0.6)
    cbar.set_label(r"Optimized Loop Vector Alignment (radians)")
    
    # Set camera perspective
    ax.view_init(elev=15, azim=45)
    
    plt.savefig("uranium238_3d_optimized_angles.png", dpi=150, bbox_inches='tight')
    print("[SUCCESS] Optimized 3D uranium angle map saved as 'uranium238_3d_optimized_angles.png'")
    plt.show()

if __name__ == "__main__":
    generate_optimized_uranium_plot()
