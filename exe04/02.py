import numpy as np
import matplotlib.pyplot as plt

def burgers_solver(nx, t_final, eps, u0, gL, gR, cfl_conv=0.35, cfl_diff=0.45):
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
        
        for j in range(1, nx-1):
            conv = (f[j] - f[j-1]) / dx
            diff = (u[j+1] - 2*u[j] + u[j-1]) / (dx * dx)
            u_new[j] = u[j] - dt * conv + eps * dt * diff
        
        u_new[0] = gL(t + dt)
        u_new[-1] = gR(t + dt)
        
        u = u_new.copy()
        t += dt
        n += 1
        
        if np.any(np.isnan(u)) or np.any(np.isinf(u)) or np.max(np.abs(u)) > 1e5:
            print(f"Instability detected at step {n}, time {t:.4f}")
            break
    
    return x, u, t


def exact_u(x, t, eps):
    return -np.tanh((x + 0.5 - t) / (2 * eps)) + 1


def verification_convergence():
    eps = 0.01
    t_final = 0.5
    nxs = [101, 201, 401, 801]
    errors = []
    dxs = []
    
    u0 = lambda x: exact_u(x, 0, eps)
    gL = lambda t: exact_u(-1, t, eps)
    gR = lambda t: exact_u(1, t, eps)

    for nx in nxs:
        x_num, u_num, t_reached = burgers_solver(nx, t_final, eps, u0, gL, gR)
        u_ex = exact_u(x_num, t_reached, eps)
        err = np.max(np.abs(u_num - u_ex))
        errors.append(err)
        dxs.append(2.0/(nx-1))
        print(f'nx = {nx:4d}, dx = {dxs[-1]:.5f}, L∞ error = {err:.2e}, t = {t_reached:.4f}')

    plt.figure(figsize=(8, 6))
    plt.loglog(dxs, errors, 'o-', label='Scheme error')
    plt.loglog(dxs, [15* i for i in dxs], '--', label='Order 1 reference')
    plt.loglog(dxs, [3.5* i**(2/3) for i in dxs], '--', label='Order 2/3 reference')
    plt.title('Forward in time, 2nd order central in space convergence study')
    plt.xlabel(r'$\Delta x$')
    plt.ylabel('Error')
    plt.grid(True, which='both')
    plt.legend()
    plt.savefig("exe04/04_02.png")
    plt.show()
   
    
    return dxs, errors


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
        x, u, t_reached = burgers_solver(nx, t_target, eps, u0, gL, gR, cfl_conv=0.3)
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
    plt.savefig("exe04/04_03.png")
    plt.show()

    return x, u, dudx0


if __name__ == "__main__":
    verification_convergence()

    homogeneous()

