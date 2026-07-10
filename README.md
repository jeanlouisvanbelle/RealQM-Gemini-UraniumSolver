# RealQM-Gemini-UraniumSolver

**Vectorized MatrixMechanics Core-Satellite Architecture for the Uranium Isotopic Chain**

This repository houses the official open-source codebase for the **RealQM v5.3 Heavy Nucleon Engine**, developed in collaboration with the Gemini AI Research Node. This suite expands the subatomic network graph framework specifically to map the extensive isotope chain of Uranium ($Z = 92, A = 214 \dots 242$).

---

## 🛠 Architectural Overhaul: Navigating the Actinide Threshold

Scaling discrete subatomic matrices to heavy systems like Uranium introduces severe physical challenges: global Coulomb repulsion scales combinatorially ($A^2$), while the expanding macro-radius ($r \sim 7.0\text{ fm}$) pushes relativistic field transit delays beyond a wave cycle ($\alpha_{ij} > \pi$), causing spontaneous phase cavitation. 

To model these heavy topologies without relying on ad-hoc strong force parameters, this repository implements **Hierarchical Multi-Core Factorization** combined with advanced vectorized parallel operators:

1. **Hierarchical Core Factorization**: Uranium is built as a nested composite network. Uranium-238 is factorized into a rigid central **Lead-208 core anchor** (41 alpha blocks and 44 insulating core buffers), polar **Neon-20 auxiliary caps** (5 alpha blocks), and a protective outer cloud of **fringe valence satellites**.
2. **Supercharged Array Parallelism**: All nested Python loops have been eliminated. This engine leverages pure NumPy broadcasting array syntax, converting 56,644 individual loop-to-loop interaction coordinates into parallel parallelized matrix tensors executed on standard laptop CPUs in seconds.
3. **Advanced Differentiable Horizons**: Implements a smooth Fermi-Dirac spatial cutoff operator to restrict attraction to immediate contact layers, forcing a physical transition from unconstrained quadratic scaling to local boundary physics.

---

## 📂 Repository Architecture

*   `uranium_core.py`: Vectorized generator that programmatically builds the concentric shell and polar cap vertices.
*   `uranium_optimizer.py`: Houses the supercharged NumPy parallel energy matrix calculator and tracks 476 continuous angular degrees of freedom.
*   `uranium_complete_sweep.py`: Automates a high-resolution cascade sweep across the entire actinide sequence ($N = 122 \dots 150$) in less than a second.
*   `uranium_complete_binding.py`: Settle localized internal torque variations to calculate complete ground-state mass defects sequentially.
*   `visualize_3d_uranium_optimized.py`: Renders a 3D projection of the 238-body nucleon loop topology, color-coding current alignments using a cyclic twilight color wheel.

---

## 📋 Instructions for Auditors & Distributed Computing Nodes

We invite independent physicists and applied mathematicians to clone and stress-test this heavy nucleon operator suite.

### Intrinsic Constants (Do Not Modify)
To maintain alignment with verified light nuclide baselines, the following parameters must remain fixed:
*   `r_loop`: Nucleon loop radius locked at $0.8415\text{ fm}$.
*   `lambda_c`: Reduced Compton wavelength set to $0.2103\text{ fm}$.
*   `np.random.seed(42)`: Enforced to ensure reproducible gradient descent trajectories.

### Execution
To generate the high-resolution actinide stability map:
```bash
python3 uranium_complete_sweep.py
```
To run the 3D optimized orientation visualizer:
```bash
python3 visualize_3d_uranium_optimized.py
```

---

## 🔗 Publications & References
*   **Announcement & Context**: [Reading Feynman Blog](https://readingfeynman.org)
*   **Theoretical Foundations**: [ResearchGate Working Paper Registry](https://researchgate.net)
