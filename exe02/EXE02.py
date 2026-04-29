"""
Exercise 2: Forward Time Central Space (FTCS) — Heat Equation
=============================================================
PDE:   ∂u/∂t = ε ∂²u/∂x²,   x ∈ (−1,1),  t > 0
BCs:   u(−1,t) = gL(t),  u(1,t) = gR(t)
IC:    u(x,0) = η(x)
 
Exact solution (N=3, α=[1,4,16], a=[1,1,1], b=[0,0,0], ε=0.1):
    u(x,t) = Σᵢ exp(−ε αᵢ² t) cos(αᵢ x)
 
FTCS scheme:
    u_i^{n+1} = u_i^n + r (u_{i−1}^n − 2u_i^n + u_{i+1}^n)
    r = ε k / h²
 
Stability (von Neumann):        r ≤ 1/2   ⟺   k ≤ h²/(2ε)
Discrete maximum principle:     r ≤ 1/2   (same condition!)
Convergence (Lax-Richtmyer):   O(k) + O(h²) = O(h²)  when k = O(h²)
"""


import numpy as np
import matplotlib.pyplot as plt


#Define Exact solution

def u_exact(x,t ,eps=0.1,alphas=(1,4,16) ):
    u = np.zeros_like(np.asarray(x, dtype=float))
    for a in alphas:
        u += np.exp(-eps * a**2 * t) * np.cos(a * x)
    return u



# FTCS Solver 
def solve_FTCS(N, eps=0.1, T=0.1 , r_target=0.4):
    """
    FTCS solver for the heat equation on x ∈ [−1,1].
 
    Parameters
    ----------
    N        : number of spatial intervals  (N+1 grid points)
    eps      : diffusion coefficient
    T        : final time
    r_target : stability ratio r = ε k/h²  (must be < 0.5)
 
    Returns
    -------
    x, u, u_ex, h, k, r
    """

    assert r_target < 0.5, "Stability requires r < 0.5"
    h=2.0/N
    x = np.linspace(-1, 1, N+1)
    k = r_target * h**2/eps
    M  = max(1, int(np.ceil(T / k))); k = T / M
    r  = eps * k / h**2
    
    u = u_exact(x,0,eps)

    for n in range (M):
        u_new = u.copy()
        u_new[1:-1]   = u[1:-1] + r * (u[:-2] - 2*u[1:-1] + u[2:])
        t_new         = (n + 1) * k
        u_new[0]      = u_exact(np.array([-1.0]), t_new, eps)[0]
        u_new[-1]     = u_exact(np.array([ 1.0]), t_new, eps)[0]
        u             = u_new
 
    return x, u, u_exact(x, T, eps), h, k, r
 
# ─── Stability derivation printout ──────────────────────────────────────────
def print_stability_analysis():
    print("=" * 60)
    print("Stability Analysis — FTCS Heat Equation")
    print("=" * 60)
    print("Von Neumann: assume u_j^n = g^n * exp(i ξ j h)")
    print("  g(ξ) = 1 − 2r(1 − cos(ξ h))")
    print("  Worst case at ξh = π:  g_min = 1 − 4r")
    print("  |g| ≤ 1  ⟺  −1 ≤ 1 − 4r ≤ 1")
    print("         ⟺  0 ≤ r ≤ 1/2")
    print()
    print("Discrete max. principle:")
    print("  u_i^{n+1} = r·u_{i-1}^n + (1−2r)·u_i^n + r·u_{i+1}^n")
    print("  All coefficients ≥ 0  ⟺  1−2r ≥ 0  ⟺  r ≤ 1/2")
    print("  => Same condition as von Neumann ✓")
    print()
    print("Convergence (Lax-Richtmyer theorem):")
    print("  Consistent: τ = O(k) + O(h²)")
    print("  Stable:     r ≤ 1/2")
    print("  => Convergent with rate O(k) + O(h²) = O(h²) when k = O(h²) ✓")
    print()

# ─── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
 
    print_stability_analysis()
 
    eps = 0.1; T = 0.1
 
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Exercise 2: FTCS Heat Equation', fontsize=13, fontweight='bold')
 
    # 1. Solution plot
    x, u, ue, h, k, r = solve_FTCS(80, eps, T)
    axes[0].plot(x, ue, 'k--', lw=2,  label='Exact')
    axes[0].plot(x, u,  'b-',  lw=1.5, label=f'FTCS  N=80  (r={r:.3f})')
    axes[0].set_title(f'Solution at T={T}')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('u(x,T)')
    axes[0].legend(); axes[0].grid(True)
 
    # 2. Convergence test
    N_vals = [20, 40, 80, 160, 320]
    errs, hs = [], []
 
    print(f"{'N':>5} | {'h':>8} | {'k':>10} | {'r':>6} | {'Error':>12} | {'Order':>8}")
    print("-" * 62)
    for i, N in enumerate(N_vals):
        _, u, ue, h, k, r = solve_FTCS(N, eps, T)
        err = np.max(np.abs(u - ue)); errs.append(err); hs.append(h)
        if i > 0:
            order = np.log(errs[i-1]/errs[i]) / np.log(hs[i-1]/hs[i])
            print(f"{N:5d} | {h:8.5f} | {k:10.2e} | {r:6.4f} | {err:12.4e} | {order:8.3f}")
        else:
            print(f"{N:5d} | {h:8.5f} | {k:10.2e} | {r:6.4f} | {err:12.4e} | {'—':>8}")
 
    axes[1].loglog(hs, errs, '-o', label='FTCS Error',  color='blue')
    axes[1].loglog(hs, [errs[2]*(hh/hs[2])**2 for hh in hs],
                   '--', label='O(h²)', color='orange')
    axes[1].set_title('Convergence  (O(h²) expected)')
    axes[1].set_xlabel('h'); axes[1].set_ylabel('Max Error')
    axes[1].legend(); axes[1].grid(True, which='both')
 
    # 3. Von Neumann stability diagram
    r_v  = np.linspace(0, 0.65, 300)
    g_max = np.abs(1 - 4 * r_v)
    axes[2].plot(r_v, g_max, 'b-', lw=2, label='|g|_max  at ξh=π')
    axes[2].axhline(y=1.0, color='k', linestyle='--', lw=1.5, label='|g|=1  (limit)')
    axes[2].axvline(x=0.5, color='r', linestyle='--', lw=1.5, label='r=0.5  (limit)')
    axes[2].fill_between(r_v[r_v <= 0.5], 0, g_max[r_v <= 0.5],
                         alpha=0.15, color='green', label='Stable region')
    axes[2].set_xlim(0, 0.65); axes[2].set_ylim(0, 1.8)
    axes[2].set_title('Von Neumann Stability  |g| vs r')
    axes[2].set_xlabel('r = εk/h²'); axes[2].set_ylabel('|g|_max')
    axes[2].legend(fontsize=9); axes[2].grid(True)
 
    plt.tight_layout()
    plt.savefig('Assignment02/exe02/Ex2_FTCS.png', dpi=150)
    plt.show()
    print("\nSaved: Ex2_FTCS.png")
