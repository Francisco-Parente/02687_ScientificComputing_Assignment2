import numpy as np
import matplotlib.pyplot as plt

def ftbs_solver(nx, a=0.5, t_final=2.0, cfl=0.8):
    L = 2.0
    dx = L / nx
    dt = cfl * dx / abs(a)
    x = np.linspace(-1.0, 1.0, nx, endpoint=False)
    
    u = np.sin(2 * np.pi * x)
    lam = a * dt / dx       
    
    nt = int(t_final / dt)
    
    for n in range(nt):
        u_new = u.copy()
        for i in range(nx):
            if a >= 0:
                i_prev = (i - 1) % nx
                u_new[i] = u[i] - lam * (u[i] - u[i_prev])
            else:
                i_next = (i + 1) % nx
                u_new[i] = u[i] - lam * (u[i_next] - u[i])  
        u = u_new.copy()
    
    return x, u, dx, t_final  


def convergence_study():
    nxs = [50, 100, 200, 400, 800, 1600]
    dxs = []
    errors = []
    t_final = 2.0
    a = 0.5
   
    for nx in nxs:
        x, u_num, dx, _ = ftbs_solver(nx, a=a, t_final=t_final, cfl=0.8)
        u_exact = np.sin(2 * np.pi * (x - a * t_final))
        err_inf = np.max(np.abs(u_num - u_exact))
        dxs.append(dx)
        errors.append(err_inf)
   
    plt.figure(figsize=(8, 6))
    plt.loglog(dxs, errors, 'o-', label='FTBS L∞ error')
    plt.loglog(dxs, 5 * np.array(dxs), '--', label='Order 1 reference')
    plt.title('FTBS Convergence (a=0.5, CFL=0.8)')
    plt.xlabel(r'$\Delta x$')
    plt.ylabel(r'$L^\infty$ Error')
    plt.grid(True, which='both')
    plt.legend()
    plt.savefig("exe03/03_02.png")
    plt.show()
   
    return dxs, errors


def long_time_simulation():
    nx = 200                   
    a = 0.5
    cfl = 0.8
    periods = 40
    T = periods / a             
    
    x, u_num, dx, t_reached = ftbs_solver(nx, a=a, t_final=T, cfl=cfl)
    u_exact = np.sin(2 * np.pi * (x - a * t_reached))
   
    plt.figure(figsize=(9, 6))
    plt.plot(x, u_exact, 'k--', label='Exact solution')
    plt.plot(x, u_num, label='FTBS numerical solution')
    plt.title('Advection after 40 wave periods (CFL=0.8, 100 pts/wavelength)')
    plt.xlabel('x')
    plt.ylabel('u')
    plt.grid(True)
    plt.legend()
    plt.savefig("exe03/03_03.png")
    plt.show()
   
    print('Final time reached:', t_reached)
    print('Maximum amplitude after 40 periods:', np.max(np.abs(u_num)))


if __name__ == "__main__":
    convergence_study()
    long_time_simulation()
