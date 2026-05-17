import numpy as np
import matplotlib.pyplot as plt

def burgers_solver(nx, t_final, eps, u0, gL, gR, cfl_conv=0.25, cfl_diff=0.20):
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    u = u0(x).copy()
    
    t = 0.0
    n = 0
    max_steps = 3000000
    
    while t < t_final and n < max_steps:
        umax = np.max(np.abs(u))
        dt_conv = cfl_conv * dx / (umax + 1e-12)
        dt_diff = cfl_diff * dx**2 / eps
        dt = min(dt_conv, dt_diff, t_final - t)
        
        u_new = u.copy()
        f = 0.5 * u**2
        
        for j in range(2, nx-2):
            # Higher-order (3rd-order upwind) convective term
            conv = (2*f[j+1] - 9*f[j] + 18*f[j-1] - 11*f[j-2]) / (6 * dx)
            
            # 4th-order central diffusion term
            diff = (-u[j+2] + 16*u[j+1] - 30*u[j] + 16*u[j-1] - u[j-2]) / (12 * dx**2)
            
            u_new[j] = u[j] - dt * conv + eps * dt * diff
        
        u_new[0] = gL(t + dt)
        u_new[-1] = gR(t + dt)
        
        u = u_new.copy()
        t += dt
        n += 1
        
    
    return x, u, t


def homogeneous():
    eps = 0.01 / np.pi
    t_target = 1.6037 / np.pi
    nxs = [2001, 4001, 8001, 16001]                 
    errors = []
    dxs = []
    u_exact = -152.00516
    
    u0 = lambda x: -np.sin(np.pi * x)
    gL = lambda t: 0.0
    gR = lambda t: 0.0
    
    for nx in nxs:
        x, u, t_reached = burgers_solver(nx, t_target, eps, u0, gL, gR)
        idx0 = np.argmin(np.abs(x))
        dx = x[1] - x[0]
        dudx0 = (u[idx0+1] - u[idx0-1]) / (2 * dx)
        errors.append(np.abs(u_exact-dudx0))
        dxs.append(t_target / (nx-1))
        
        print(f"Using {nx} points")    
        print(f'Final time reached: {t_reached:.6f}')
        print(f'Estimated du/dx at x=0: {dudx0:.5f}')
    
    plt.figure(figsize=(8, 6))
    plt.loglog(dxs, errors, 'o-', label='homogenouos grid error')
    plt.loglog(dxs, [5e7 * i**2 for i in dxs], '--', label='Order 2 reference')
    plt.title('Homogenous grid error Convergence')
    plt.xlabel(r'$\Delta x$')
    plt.ylabel('Error')
    plt.grid(True, which='both')
    plt.legend()
    plt.savefig("exe04/04_04.png")
    plt.show()

    return x, u, dudx0


if __name__ == "__main__":
    homogeneous()
