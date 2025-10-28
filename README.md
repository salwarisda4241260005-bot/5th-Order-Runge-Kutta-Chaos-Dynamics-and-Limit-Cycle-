# 5th-Order-Runge-Kutta-Chaos-Dynamics-and-Limit-Cycle-
Modeling Chaos Dynamics and Limit Cycles in Economic Growth and Energy Price Systems with Fifth-Order Runge Kutta (Runge Kutta Felhberg, Butcher 5, and Butcher 6)  

#===case 1====
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ODE SYSTEM (Jabbari Economic–Energy Model)
def jabbari_system_ode(t, u, a1, a2, a3, b1, b2, b3, C1, C2, c, d1, d2, L):
    x, y, z = u
    dxdt = a1*x + a2*(c - y) + a3*(z - d1)
    dydt = -b1*y + b2*x - b3*z*(1 - z/d2)
    dzdt = C1*z*(1 - z/L) + C2*y*z
    return np.array([dxdt, dydt, dzdt])

# RKF45 METHOD (5th Order)
def rkf45_step(t, y, h, f, *args):
    k1 = h*f(t, y, *args)
    k2 = h*f(t + 1/4*h, y + 1/4*k1, *args)
    k3 = h*f(t + 3/8*h, y + (3/32)*k1 + (9/32)*k2, *args)
    k4 = h*f(t + 12/13*h, y + (1932/2197)*k1 - (7200/2197)*k2 + (7296/2197)*k3, *args)
    k5 = h*f(t + h, y + (439/216)*k1 - 8*k2 + (3680/513)*k3 - (845/4104)*k4, *args)
    k6 = h*f(t + 1/2*h, y - (8/27)*k1 + 2*k2 - (3544/2565)*k3 +
              (1859/4104)*k4 - (11/40)*k5, *args)
    return y + (16/135)*k1 + (6656/12825)*k3 + \
           (28561/56430)*k4 - (9/50)*k5 + (2/55)*k6

# RK5 BUTCHER-5 METHOD
def rk5_butcher5_step(t, y, h, f, *args):
    k1 = f(t, y, *args)
    k2 = f(t+(1/5)*h, y+(1/5)*h*k1, *args)
    k3 = f(t+(2/5)*h, y+(2/5)*h*k2, *args)
    k4 = f(t+(3/4)*h, y+h*((161/192)*k1-(19/12)*k2+(287/192)*k3), *args)
    k5 = f(t+h, y+h*((-27/28)*k1+(19/7)*k2-(291/196)*k3+(36/49)*k4), *args)
    return y + h*((7/48)*k1 + (475/1008)*k3 + (2/7)*k4 + (7/72)*k5)

# RK5 BUTCHER-6 METHOD
def rk5_butcher6_step(t, y, h, f, *args):
    k1 = f(t, y, *args)
    k2 = f(t+(1/10)*h, y+(1/10)*h*k1, *args)
    k3 = f(t+(1/5)*h, y+h*((11/260)*k1+(41/260)*k2), *args)
    k4 = f(t+(3/10)*h, y+h*((-3/170)*k1+(63/340)*k2+(9/68)*k3), *args)
    k5 = f(t+(3/4)*h, y+h*((13035/544)*k1-(75447/1088)*k2+
                           (9009/136)*k3-(1287/64)*k4), *args)
    k6 = f(t+h, y+h*((-165709/918)*k1+(733747/1326)*k2-
                     (638689/1122)*k3+(32053/162)*k4-
                     (5320/11583)*k5), *args)
    return y + h*((5/54)*k1+(250/567)*k4+(32/81)*k5+(1/14)*k6)

# SIMULATION SETTINGS
params = (0.3, 0.5563, 0.15, 0.4, 0.6073, 0.3,
          0.3, 0.06, 2.7, 1.5, 1.5, 1.9)
y0 = np.array([0.8, 0.05, 0.09])
t0, tf = 0, 100
h = 0.1
t_vals = np.arange(t0, tf + h, h)
n_steps = len(t_vals)

methods = {
    'RKF45': rkf45_step,
    'RK5_Butcher5': rk5_butcher5_step,
    'RK5_Butcher6': rk5_butcher6_step
}

# RUN SIMULATION
print("Jabbari Simulation – Case 1")
results, times = {}, {}

for name, func in methods.items():
    Y = np.zeros((n_steps, len(y0)))
    Y[0] = y0
    t_start = time.time()
    for i in range(n_steps-1):
        Y[i+1] = func(t_vals[i], Y[i], h, jabbari_system_ode, *params)
    times[name] = time.time() - t_start
    results[name] = Y
    print(f"{name} completed in {times[name]:.3f} seconds")

# ERROR ANALYSIS
ref = results['RKF45']
error_rkf45 = np.zeros_like(ref)
error_butcher5 = np.abs(results['RK5_Butcher5'] - ref)
error_butcher6 = np.abs(results['RK5_Butcher6'] - ref)

print("\nMaximum absolute errors:")
print(f"RKF45        : x={np.max(error_rkf45[:,0]):.2e}, y={np.max(error_rkf45[:,1]):.2e}, z={np.max(error_rkf45[:,2]):.2e}")
print(f"RK5 Butcher-5: x={np.max(error_butcher5[:,0]):.2e}, y={np.max(error_butcher5[:,1]):.2e}, z={np.max(error_butcher5[:,2]):.2e}")
print(f"RK5 Butcher-6: x={np.max(error_butcher6[:,0]):.2e}, y={np.max(error_butcher6[:,1]):.2e}, z={np.max(error_butcher6[:,2]):.2e}")

comparison_df = pd.DataFrame({
    't': t_vals,
    'x_vals_RKF45': ref[:,0],
    'x_vals_Butcher5': results['RK5_Butcher5'][:,0],
    'x_vals_Butcher6': results['RK5_Butcher6'][:,0],
    'y_vals_RKF45': ref[:,1],
    'y_vals_Butcher5': results['RK5_Butcher5'][:,1],
    'y_vals_Butcher6': results['RK5_Butcher6'][:,1],
    'z_vals_RKF45': ref[:,2],
    'z_vals_Butcher5': results['RK5_Butcher5'][:,2],
    'z_vals_Butcher6': results['RK5_Butcher6'][:,2],
})

error_df = pd.DataFrame({
    't': t_vals,
    'absolute_error_x_RKF45': error_rkf45[:,0],
    'absolute_error_y_RKF45': error_rkf45[:,1],
    'absolute_error_z_RKF45': error_rkf45[:,2],
    'absolute_error_x_Butcher5': error_butcher5[:,0],
    'absolute_error_y_Butcher5': error_butcher5[:,1],
    'absolute_error_z_Butcher5': error_butcher5[:,2],
    'absolute_error_x_Butcher6': error_butcher6[:,0],
    'absolute_error_y_Butcher6': error_butcher6[:,1],
    'absolute_error_z_Butcher6': error_butcher6[:,2],
})

print("\nComparison Results of RKF45, RK5 Butcher-5, RK5 Butcher-6 ===")
print(comparison_df.head(15))
print("\nAbsolute Error Table ===")
print(error_df.head(15))

# Save DataFrame to Excel
file_name = "Case1_Jabbari_RKF45_B5_B6_FAST.xlsx"
with pd.ExcelWriter(file_name) as writer:
    comparison_df.to_excel(writer, sheet_name='Comparison', index=False)
    error_df.to_excel(writer, sheet_name='Absolute_Error', index=False)

print(f"\nResults and error data saved to: {file_name}")

# PLOTTING
t = t_vals
x = ref[:, 0]
y = ref[:, 1]
z = ref[:, 2]

# --- Time Series & 3D Phase ---
fig1 = plt.figure(figsize=(12, 5))
fig1.suptitle('Jabbari Model – Case 1', fontsize=12)

ax1 = fig1.add_subplot(1, 2, 1)
ax1.plot(t, x, lw=0.6, label='x(t) Supply')
ax1.plot(t, y, lw=0.6, label='y(t) Price')
ax1.plot(t, z, lw=0.6, label='z(t) Growth')
ax1.set_xlabel('Time')
ax1.set_ylabel('Variable Value')
ax1.set_title('A. Combined Time Series')
ax1.legend(fontsize=7)

ax2 = fig1.add_subplot(1, 2, 2, projection='3d')
ax2.plot(x, y, z, lw=0.5, color='magenta')
ax2.set_xlabel('X(t)')
ax2.set_ylabel('Y(t)')
ax2.set_zlabel('Z(t)')
ax2.set_title('B. 3D Phase Diagram (Chaotic Attractor)')
ax2.set_xlim([-100, 50])
ax2.set_ylim([-70, 70])
ax2.set_zlim([0, 12])
ax2.view_init(elev=15, azim=240)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# --- 2D Phase ---
fig2, axs = plt.subplots(1, 3, figsize=(12, 4))
fig2.suptitle('2D Phase Diagrams of Jabbari Model', fontsize=12)

axs[0].plot(x, y, 'g', lw=0.5)
axs[0].set_xlabel('x(t)')
axs[0].set_ylabel('y(t)')
axs[0].set_title('Phase y(t) vs x(t)')

axs[1].plot(x, z, 'c', lw=0.5)
axs[1].set_xlabel('x(t)')
axs[1].set_ylabel('z(t)')
axs[1].set_title('Phase z(t) vs x(t)')

axs[2].plot(y, z, 'r', lw=0.5)
axs[2].set_xlabel('y(t)')
axs[2].set_ylabel('z(t)')
axs[2].set_title('Phase z(t) vs y(t)')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# --- Individual Time Series ---
fig3, axs = plt.subplots(1, 3, figsize=(12, 4))
fig3.suptitle('Individual Time Series of Jabbari Model', fontsize=12)

axs[0].plot(t, x, 'b', lw=0.5)
axs[0].set_title('x(t) – Energy Supply')

axs[1].plot(t, y, 'r', lw=0.5)
axs[1].set_title('y(t) – Energy Price')

axs[2].plot(t, z, 'g', lw=0.5)
axs[2].set_title('z(t) – GDP Growth')

for ax in axs:
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

#===case 3====
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ODE SYSTEM (Jabbari Economic–Energy Model)
def jabbari_system_ode(t, u, a1, a2, a3, b1, b2, b3, C1, C2, c, d1, d2, L):
    x, y, z = u
    dxdt = a1*x + a2*(c - y) + a3*(z - d1)
    dydt = -b1*y + b2*x - b3*z*(1 - z/d2)
    dzdt = C1*z*(1 - z/L) + C2*y*z
    return np.array([dxdt, dydt, dzdt])

# RKF45 METHOD (5th Order)
def rkf45_step(t, y, h, f, *args):
    k1 = h*f(t, y, *args)
    k2 = h*f(t + 1/4*h, y + 1/4*k1, *args)
    k3 = h*f(t + 3/8*h, y + (3/32)*k1 + (9/32)*k2, *args)
    k4 = h*f(t + 12/13*h, y + (1932/2197)*k1 - (7200/2197)*k2 + (7296/2197)*k3, *args)
    k5 = h*f(t + h, y + (439/216)*k1 - 8*k2 + (3680/513)*k3 - (845/4104)*k4, *args)
    k6 = h*f(t + 1/2*h, y - (8/27)*k1 + 2*k2 - (3544/2565)*k3 +
              (1859/4104)*k4 - (11/40)*k5, *args)
    return y + (16/135)*k1 + (6656/12825)*k3 + \
           (28561/56430)*k4 - (9/50)*k5 + (2/55)*k6

# RK5 BUTCHER-5 METHOD
def rk5_butcher5_step(t, y, h, f, *args):
    k1 = f(t, y, *args)
    k2 = f(t+(1/5)*h, y+(1/5)*h*k1, *args)
    k3 = f(t+(2/5)*h, y+(2/5)*h*k2, *args)
    k4 = f(t+(3/4)*h, y+h*((161/192)*k1-(19/12)*k2+(287/192)*k3), *args)
    k5 = f(t+h, y+h*((-27/28)*k1+(19/7)*k2-(291/196)*k3+(36/49)*k4), *args)
    return y + h*((7/48)*k1 + (475/1008)*k3 + (2/7)*k4 + (7/72)*k5)

# RK5 BUTCHER-6 METHOD
def rk5_butcher6_step(t, y, h, f, *args):
    k1 = f(t, y, *args)
    k2 = f(t+(1/10)*h, y+(1/10)*h*k1, *args)
    k3 = f(t+(1/5)*h, y+h*((11/260)*k1+(41/260)*k2), *args)
    k4 = f(t+(3/10)*h, y+h*((-3/170)*k1+(63/340)*k2+(9/68)*k3), *args)
    k5 = f(t+(3/4)*h, y+h*((13035/544)*k1-(75447/1088)*k2+
                           (9009/136)*k3-(1287/64)*k4), *args)
    k6 = f(t+h, y+h*((-165709/918)*k1+(733747/1326)*k2-
                     (638689/1122)*k3+(32053/162)*k4-
                     (5320/11583)*k5), *args)
    return y + h*((5/54)*k1+(250/567)*k4+(32/81)*k5+(1/14)*k6)

# SIMULATION SETTINGS (Case 3)
params = (0.3, 0.5563, 0.15, 0.4, 0.6073, 0.3,
          0.3, 0.06, 2.7, 1.7, 1.5, 1.9)
y0 = np.array([0.5, 0.8, 0.9])
t0, tf = 0, 100
h = 0.1
t_vals = np.arange(t0, tf + h, h)
n_steps = len(t_vals)
methods = {
    'RKF45': rkf45_step,
    'RK5_Butcher5': rk5_butcher5_step,
    'RK5_Butcher6': rk5_butcher6_step
}
results, times = {}, {}
print("Simulation of Jabbari Model – Case 3")

# Run each method with h = 0.1
for name, func in methods.items():
    Y = np.zeros((n_steps, len(y0)))
    Y[0] = y0
    t_start = time.time()
    for i in range(n_steps - 1):
        Y[i + 1] = func(t_vals[i], Y[i], h, jabbari_system_ode, *params)
    times[name] = time.time() - t_start
    results[name] = Y
    print(f"{name} completed in {times[name]:.3f} seconds")

# Generate a reference RKF45 solution (small step for accuracy)
h_ref = 0.001
t_ref_vals = np.arange(t0, tf + h_ref, h_ref)
Y_ref = np.zeros((len(t_ref_vals), len(y0)))
Y_ref[0] = y0
for i in range(len(t_ref_vals) - 1):
    Y_ref[i + 1] = rkf45_step(t_ref_vals[i], Y_ref[i], h_ref, jabbari_system_ode, *params)

# Interpolate reference solution to match t_vals
Y_ref_interp = np.array([np.interp(t_vals, t_ref_vals, Y_ref[:, j]) for j in range(3)]).T

# Compute absolute errors against reference solution
error_rkf45 = np.abs(results['RKF45'] - Y_ref_interp)
error_butcher5 = np.abs(results['RK5_Butcher5'] - Y_ref_interp)
error_butcher6 = np.abs(results['RK5_Butcher6'] - Y_ref_interp)

# Display maximum absolute errors
print("\nMaximum absolute errors (relative to reference solution):")
print(f"RKF45        : x={np.max(error_rkf45[:,0]):.6e}, y={np.max(error_rkf45[:,1]):.6e}, z={np.max(error_rkf45[:,2]):.6e}")
print(f"RK5 Butcher-5: x={np.max(error_butcher5[:,0]):.6e}, y={np.max(error_butcher5[:,1]):.6e}, z={np.max(error_butcher5[:,2]):.6e}")
print(f"RK5 Butcher-6: x={np.max(error_butcher6[:,0]):.6e}, y={np.max(error_butcher6[:,1]):.6e}, z={np.max(error_butcher6[:,2]):.6e}")

# Create DataFrames for comparison and error analysis
comparison_df = pd.DataFrame({
    't': t_vals,
    'x_RKF45': results['RKF45'][:,0],
    'x_Butcher5': results['RK5_Butcher5'][:,0],
    'x_Butcher6': results['RK5_Butcher6'][:,0],
    'y_RKF45': results['RKF45'][:,1],
    'y_Butcher5': results['RK5_Butcher5'][:,1],
    'y_Butcher6': results['RK5_Butcher6'][:,1],
    'z_RKF45': results['RKF45'][:,2],
    'z_Butcher5': results['RK5_Butcher5'][:,2],
    'z_Butcher6': results['RK5_Butcher6'][:,2],
})

error_df = pd.DataFrame({
    't': t_vals,
    'abs_err_x_RKF45': error_rkf45[:,0],
    'abs_err_y_RKF45': error_rkf45[:,1],
    'abs_err_z_RKF45': error_rkf45[:,2],
    'abs_err_x_Butcher5': error_butcher5[:,0],
    'abs_err_y_Butcher5': error_butcher5[:,1],
    'abs_err_z_Butcher5': error_butcher5[:,2],
    'abs_err_x_Butcher6': error_butcher6[:,0],
    'abs_err_y_Butcher6': error_butcher6[:,1],
    'abs_err_z_Butcher6': error_butcher6[:,2],
})

print("\nComparison of RKF45, RK5 Butcher-5, and RK5 Butcher-6 methods ===")
print(comparison_df.head(15))
print("\nAbsolute Error Table ===")
print(error_df.head(15))

# Save results to Excel
file_name = "Case3_Jabbari_RKF45_B5_B6_FAST.xlsx"
with pd.ExcelWriter(file_name) as writer:
    comparison_df.to_excel(writer, sheet_name='Comparison', index=False)
    error_df.to_excel(writer, sheet_name='Absolute_Error', index=False)

print(f"\nResults and error data saved to: {file_name}")

# PLOTTING RESULTS
t_plot = t_vals
x_plot = results['RKF45'][:, 0]
y_plot = results['RKF45'][:, 1]
z_plot = results['RKF45'][:, 2]
x_plot = results['RK5_Butcher5'][:, 0]
y_plot = results['RK5_Butcher5'][:, 1]
z_plot = results['RK5_Butcher5'][:, 2]
x_plot = results['RK5_Butcher6'][:, 0]
y_plot = results['RK5_Butcher6'][:, 1]
z_plot = results['RK5_Butcher6'][:, 2]

fig = plt.figure(figsize=(18, 12))
plt.suptitle('Nonlinear Dynamics of the Economic–Energy Model', fontsize=16)

# (A) 3D Limit Cycle
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
ax1.plot(x_plot, y_plot, z_plot, lw=1.0, color='red')
n_total = len(x_plot)
n_thick = int(n_total * 0.1)
ax1.plot(x_plot[-n_thick:], y_plot[-n_thick:], z_plot[-n_thick:], lw=3.0, color='red')
ax1.set_xlabel('x(t) - Supply')
ax1.set_ylabel('y(t) - Price')
ax1.set_zlabel('z(t) - Growth')
ax1.set_title('1. 3D Limit Cycle')
ax1.view_init(elev=15, azim=240)

# (B) Time Series Plot
plt.subplot(2, 3, 2)
plt.plot(t_plot, x_plot, 'r', lw=1, label='x - Supply')
plt.plot(t_plot, y_plot, 'b', lw=1, label='y - Price')
plt.plot(t_plot, z_plot, 'g', lw=1, label='z - Growth')
plt.xlabel('Time')
plt.ylabel('Value')
plt.title('2. Time Evolution')
plt.legend()
plt.grid(True)

# (C) 2D Phase Projections
plt.subplot(2, 3, 4)
plt.plot(x_plot, y_plot, 'b-', lw=1.5)
plt.xlabel('x - Supply')
plt.ylabel('y - Price')
plt.title('3. x vs y')
plt.grid(True)

plt.subplot(2, 3, 5)
plt.plot(x_plot, z_plot, 'g-', lw=1)
plt.xlabel('x - Supply')
plt.ylabel('z - Growth')
plt.title('4. x vs z')
plt.grid(True)

plt.subplot(2, 3, 6)
plt.plot(y_plot, z_plot, 'purple', lw=1)
plt.xlabel('y - Price')
plt.ylabel('z - Growth')
plt.title('5. y vs z')
plt.grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
