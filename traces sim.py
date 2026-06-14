import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from MPC_Final_Project import simulate_three_point_turn

# ----------------------------
# Parameters
# ----------------------------
L = 2.6
Ts = 0.1

v_max = 1.5
v_min = -1.5

road_width =  8.0

car_length = 2.7
car_width  = 1.2

x0 = np.array([0.0, 0.0, 0.0, 0.0])

# ----------------------------
# Dynamics (for checks if needed)
# ----------------------------
def step_dynamics(x, u, Ts, L, v_min, v_max):
    X, Y, psi, v = x
    a, delta = u

    Xn = X + Ts * v * np.cos(psi)
    Yn = Y + Ts * v * np.sin(psi)
    psin = psi + Ts * v/L * np.tan(delta)
    vn = np.clip(v + Ts * a, v_min, v_max)

    return np.array([Xn, Yn, psin, vn])

# ----------------------------
# Get trajectory
# ----------------------------
X_total, U_total, X_step1, X_step2 = simulate_three_point_turn()
xs       = X_total
X_traj   = xs[:, 0]
Y_traj   = xs[:, 1]
psi_traj = xs[:, 2]

N = xs.shape[0] - 1
step1_end = X_step1.shape[0] - 1

# -------------------------------------------------------
# Plot inputs
# -------------------------------------------------------
a_seq     = U_total[:, 0]
delta_seq = U_total[:, 1]
steps     = np.arange(U_total.shape[0])

plt.figure(figsize=(10,5))
plt.subplot(2,1,1)
plt.plot(steps[:step1_end],   a_seq[:step1_end],   color="blue",   label="Step 1")
plt.plot(steps[step1_end-1:], a_seq[step1_end-1:], color="blue", label="Step 2")
plt.axhline(0, color='black', linewidth=0.5)
plt.ylabel("a")
plt.title("MPC Input Sequence")
plt.legend()
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(steps[:step1_end],   delta_seq[:step1_end],   color="blue",   label="Step 1")
plt.plot(steps[step1_end-1:], delta_seq[step1_end-1:], color="blue", label="Step 2")
plt.axhline(0, color='black', linewidth=0.5)
plt.xlabel("Timestep")
plt.ylabel("delta")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ----------------------------
# Car rectangle helper
# ----------------------------
def car_corners(X, Y, psi, length, width):
    half_L = length / 2
    half_W = width  / 2

    corners_local = np.array([
        [ +half_L, +half_W ],
        [ +half_L, -half_W ],
        [ -half_L, -half_W ],
        [ -half_L, +half_W ],
        [ +half_L, +half_W ],
    ])

    R = np.array([
        [np.cos(psi), -np.sin(psi)],
        [np.sin(psi),  np.cos(psi)]
    ])

    corners_world = (R @ corners_local.T).T
    corners_world[:, 0] += X
    corners_world[:, 1] += Y

    return corners_world[:, 0], corners_world[:, 1]

# ----------------------------
# Animation with box traces
# ----------------------------
fig, ax = plt.subplots()

ax.axhline(+road_width/2, linestyle='--', color='gray')
ax.axhline(-road_width/2, linestyle='--', color='gray')

ax.plot(X_step1[:, 0], X_step1[:, 1], 'b-',           alpha=0.3, label='Step 1')
ax.plot(X_step2[:, 0], X_step2[:, 1], color='b', alpha=0.3, label='Step 2')

(car_body,) = ax.plot([], [], 'k-', linewidth=2)

# Trace settings
trace_every = 3   # leave a box every 15 frames
max_traces  = 75   # keep at most 25 old boxes
trace_lines = []   # list of Line2D objects for traces

ax.set_aspect('equal')
#ax.set_xlim(X_traj.min() - 3, X_traj.max() + 3)
ax.set_xlim(-7, 7)

ax.set_ylim(Y_traj.min() - 3, Y_traj.max() + 3)
ax.grid(True)
#ax.legend()

def init():
    car_body.set_data([], [])
    for ln in trace_lines:
        ln.remove()
    trace_lines.clear()
    return (car_body,)

def update(frame):
    X   = X_traj[frame]
    Y   = Y_traj[frame]
    psi = psi_traj[frame]

    cx, cy = car_corners(X, Y, psi, car_length, car_width)
    car_body.set_data(cx, cy)

    # Color current car & traces based on phase
    if frame < step1_end:
        car_body.set_color('blue')
        trace_color = 'blue'
    else:
        car_body.set_color('blue')
        trace_color = 'blue'

    # Leave a ghost outline every trace_every frames
    if frame % trace_every == 0:
        (ln,) = ax.plot(cx, cy, '-', linewidth=1, alpha=1.0, color=trace_color)
        trace_lines.append(ln)

        # Keep only the most recent max_traces
        if len(trace_lines) > max_traces:
            old = trace_lines.pop(0)
            old.remove()

        # Fade older traces progressively
        for i, ln_i in enumerate(trace_lines):
            ln_i.set_alpha(0.05 + 0.50 * (i / max(1, len(trace_lines)-1)))

    if frame % 50 == 0:
        print("Frame:", frame)

    # With blit=True, return all artists that might change
    return (car_body, *trace_lines)

ani = FuncAnimation(
    fig, update, frames=N, init_func=init,
    interval=Ts*1000, blit=True
)

plt.show()

# ----------------------------
# Final error vs some reference (optional)
# ----------------------------
xref = np.array([0.0, 0.0, np.pi, 0.0])
error = X_total[-1] - xref
print(f"\nFinal state error: {error}")
print(f"Final position error (X, Y): ({error[0]:.4f}, {error[1]:.4f})")
print(f"Final heading error: {error[2]:.4f} rad ({np.degrees(error[2]):.2f} deg)")
print(f"Final velocity error: {error[3]:.4f}")
