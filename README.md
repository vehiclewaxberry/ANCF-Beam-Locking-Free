# ANCF Locking-Free Beam Element — Paper Reproduction

Complete numerical reproduction of **Nachbagauer et al. (2011)** "A new locking-free formulation for planar, shear deformable, linear and quadratic beam finite elements based on the Absolute Nodal Coordinate Formulation" (Multibody System Dynamics, 26:245–263).

Includes theoretical unification with **Auricchio et al. (2008)** geometrically exact beam model via extended polar decomposition.

## Dual Implementation

| Language | Directory | Files | Lines | Status |
|----------|-----------|-------|-------|--------|
| Python | `Example reproduction program_python/` | 12 .py + 1 .html | ~3000 | All verified |
| MATLAB | `MATLAB_ANCF_Solver/` | 23 .m | 2328 | All verified |

Both implementations produce identical numerical results, cross-validated to machine precision.

## Reproduced Content

- **Table 1 & 3**: Cantilever beam small/large deformation (8-digit match)
- **Table 4**: Three strain energy formulations — Poisson locking demonstrated (6.7% error in Standard CM)
- **Table 5-7**: Simply-supported beam eigenfrequencies and 9 mode shapes
- **Fig. 6**: Convergence analysis — quadratic ANCF O(n⁴) vs linear O(n²)
- **Fig. 8/9**: Reduced vs full integration — shear locking mechanism
- **Flexible pendulum**: Gerstmayr & Shabana (2006) dynamics benchmark, energy drift < 5×10⁻⁶
- **Auricchio unification**: RSVQ strains ≡ polar decomposition strains to machine precision (< 5×10⁻¹⁶)

## Key Results

### Poisson Locking (Table 4, 2000 linear elements)
| Formulation | u_y (m) | Error | Locked? |
|------------|---------|-------|---------|
| Standard CM | 0.6627 | -6.7% | Yes |
| Enhanced CM | 0.7152 | +0.66% | No |
| **RSVQ** | **0.7106** | **0.00003%** | **No** |

### MATLAB Performance Optimization
Analytical gradient replaces complex-step differentiation: **148× speedup** (140s → 0.9s for ne=4).

## Quick Start

### Python
```bash
cd "Example reproduction program_python"
pip install numpy scipy matplotlib sympy
python ancf_cantilever_python_solver.py
```

### MATLAB
```matlab
cd MATLAB_ANCF_Solver
main_cantilever_fast          % Table 1 & 3 (~1s)
main_formulation_comparison   % Poisson locking
main_eigenfrequency           % Table 5
```

## References

1. Nachbagauer K, et al. (2011). Multibody Syst Dyn, 26:245–263.
2. Auricchio F, et al. (2008). Int J Solids Struct, 45:4766–4781.
3. Gerstmayr J, Shabana AA (2006). Nonlinear Dyn, 45:109–130.

## License

Educational/academic use. Original papers are copyrighted by their respective publishers.
