import casadi as ca
import numpy as np

# ---------------------------------------------------------------------------
# Global parameters
# ---------------------------------------------------------------------------
Vmax = 1.5
Vmin = -1.5

road_width = 8.0

car_length = 2.7
car_width  = 1.2
half_L = car_length / 2.0
half_W = car_width  / 2.0

Ymax = road_width / 2
Ymin = -Ymax


# ---------------------------------------------------------------------------
# 1. Car model: discrete-time dynamics x_{k+1} = f_disc(x_k, u_k)
# ---------------------------------------------------------------------------

class CarModel:
    def __init__(self, dt: float):
        self.dt = dt
        self.nx = 4      # [X, Y, psi, v]
        self.nu = 2      # [a, delta]
        self._build_dynamics()

    def _build_dynamics(self):
        x = ca.SX.sym("x", self.nx)
        u = ca.SX.sym("u", self.nu)

        X, Y, psi, v = x[0], x[1], x[2], x[3]
        a, delta     = u[0], u[1]

        dt = self.dt
        L  = 2.6

        # Forward Euler kinematic bicycle
        X_next   = X   + dt * v * ca.cos(psi)
        Y_next   = Y   + dt * v * ca.sin(psi)
        psi_next = psi + dt * v/L * ca.tan(delta)
        v_next   = v   + dt * a

        x_next = ca.vertcat(X_next, Y_next, psi_next, v_next)
        self.f_disc = ca.Function("f_disc", [x, u], [x_next])


# ---------------------------------------------------------------------------
# 2. Stage & terminal cost (distance objective + slack penalty)
# ---------------------------------------------------------------------------

def build_cost_functions(model: CarModel):
    nx, nu = model.nx, model.nu

    x  = ca.SX.sym("x", nx)
    u  = ca.SX.sym("u", nu)
    s  = ca.SX.sym("s", 4)      # 4 slack components: [road_lower, road_upper, v_min, v_max]
    xr = ca.SX.sym("xr", nx)

    # Stage weights: zero on X
    Q = ca.diag(ca.SX([0.0, 8.0, 15.0, 0.2]))
    R = ca.diag(ca.SX([0.3, 1.5]))

    # Terminal weights: zero on X, large on Y, psi, v
    P = ca.diag(ca.SX([
        0.0,
        1e3 * 8.0,
        1e3 * 15.0,
        1e3 * 0.2
    ]))

    # Slack penalty (big)
    kappa = 7e3

    # Stage cost: tracking + input effort + slack penalty
    e  = x - xr
    l  = ca.mtimes([e.T, Q, e]) + ca.mtimes([u.T, R, u]) + kappa * ca.dot(s, s)

    # Terminal cost: tracking on (Y, psi, v) + reward for large X
    eN   = x - xr
    X_N  = x[0]
    alpha = 50.0  # distance reward weight
    V_f  = ca.mtimes([eN.T, P, eN]) - alpha * X_N

    l_fun  = ca.Function("l",  [x, u, s, xr], [l])
    Vf_fun = ca.Function("Vf", [x, xr],       [V_f])

    return l_fun, Vf_fun


# ---------------------------------------------------------------------------
# 3. MPC builder with soft road/velocity bounds
# ---------------------------------------------------------------------------

def build_mpc(model: CarModel, N: int):
    nx, nu = model.nx, model.nu

    l_fun, Vf_fun = build_cost_functions(model)

    # Decision variables
    X = ca.SX.sym("X", nx, N+1)
    U = ca.SX.sym("U", nu, N)
    S = ca.SX.sym("S", 4,  N)   # 4 slacks per stage

    # Parameters
    x0_param   = ca.SX.sym("x0",   nx)
    xref_param = ca.SX.sym("xref", nx)

    cost = 0
    g    = []
    g_lb = []
    g_ub = []

    # Initial condition
    g.append(X[:, 0] - x0_param)
    g_lb += [0.0]*nx
    g_ub += [0.0]*nx

    for k in range(N):
        xk = X[:, k]
        uk = U[:, k]
        sk = S[:, k]

        Xk, Yk, psik, vk = xk[0], xk[1], xk[2], xk[3]

        # Stage cost
        cost += l_fun(xk, uk, sk, xref_param)

        # Dynamics
        x_next = model.f_disc(xk, uk)
        g.append(X[:, k+1] - x_next)
        g_lb += [0.0]*nx
        g_ub += [0.0]*nx

        # Road & velocity constraints (softened by slack)
        offset_y = ca.fabs(half_W * ca.cos(psik)) + ca.fabs(half_L * ca.sin(psik))

        h1 = (Ymin + offset_y) - Yk  # <= s1
        h2 = Yk - (Ymax - offset_y)  # <= s2
        h3 = Vmin - vk               # <= s3
        h4 = vk - Vmax               # <= s4

        h_k = ca.vertcat(h1, h2, h3, h4)

        # Soften: h_k - s_k <= 0, s_k >= 0
        g.append(h_k - sk)
        g_lb += [-ca.inf]*4
        g_ub += [0.0]*4

    # Terminal cost
    xN = X[:, N]
    cost += Vf_fun(xN, xref_param)

    g = ca.vertcat(*g)

    # Stack decision variables
    w = ca.vertcat(
        ca.reshape(X, -1, 1),
        ca.reshape(U, -1, 1),
        ca.reshape(S, -1, 1),
    )

    # Variable bounds
    w_lb = []
    w_ub = []

    # X bounds
    X_min = [-ca.inf, -ca.inf, -ca.inf, -ca.inf]
    X_max = [ ca.inf,  ca.inf,  ca.inf,  ca.inf]
    for _ in range(N+1):
        w_lb += X_min
        w_ub += X_max

    # U bounds
    a_min, a_max = -3.0, 3.0
    d_min, d_max = -np.deg2rad(30), np.deg2rad(30)
    for _ in range(N):
        w_lb += [a_min, d_min]
        w_ub += [a_max, d_max]

    # Slack bounds: s >= 0 (no upper bound)
    for _ in range(N):
        w_lb += [0.0]*4
        w_ub += [ca.inf]*4

    w_lb = ca.DM(w_lb)
    w_ub = ca.DM(w_ub)
    g_lb = ca.DM(g_lb)
    g_ub = ca.DM(g_ub)

    nlp = {
        "x": w,
        "f": cost,
        "g": g,
        "p": ca.vertcat(x0_param, xref_param),
    }

    opts = {
        "ipopt.print_level": 0,
        "ipopt.max_iter": 80,
        "print_time": 0
    }

    solver = ca.nlpsol("solver", "ipopt", nlp, opts)
    n_w = w.size()[0]

    return solver, n_w, w_lb, w_ub, g_lb, g_ub, nx, nu, N


# ---------------------------------------------------------------------------
# 4. Solution unpacking
# ---------------------------------------------------------------------------

def unpack_solution(w_opt, nx, nu, N):
    offset = 0

    X_opt = np.array(w_opt[offset : offset + nx*(N+1)]).reshape((N+1, nx))
    offset += nx*(N+1)

    U_opt = np.array(w_opt[offset : offset + nu*N]).reshape((N, nu))
    offset += nu*N

    S_opt = np.array(w_opt[offset : offset + 4*N]).reshape((4, N))
    offset += 4*N

    return X_opt, U_opt, S_opt


# ---------------------------------------------------------------------------
# 5. Dynamics simulation (NumPy)
# ---------------------------------------------------------------------------

def step_dynamics_np(x, u, Ts, L, v_min, v_max):
    X, Y, psi, v = x
    a, delta = u

    Xn   = X   + Ts * v * np.cos(psi)
    Yn   = Y   + Ts * v * np.sin(psi)
    psin = psi + Ts * v/L * np.tan(delta)
    vn   = np.clip(v + Ts * a, v_min, v_max)

    return np.array([Xn, Yn, psin, vn])


# ---------------------------------------------------------------------------
# 6. Warm start shifting
# ---------------------------------------------------------------------------

def warm_start_shift(w_prev, nx, nu, N):
    X_opt, U_opt, S_opt = unpack_solution(w_prev, nx, nu, N)

    X_shift = np.vstack([X_opt[1:], X_opt[-1:]])
    U_shift = np.vstack([U_opt[1:], U_opt[-1:]])
    S_shift = np.hstack([S_opt[:, 1:], S_opt[:, -1:]])

    w0 = np.concatenate([
        X_shift.reshape(-1),
        U_shift.reshape(-1),
        S_shift.reshape(-1),
    ])

    return w0


# ---------------------------------------------------------------------------
# 7. Three-point turn simulation (distance objective)
# ---------------------------------------------------------------------------

def simulate_three_point_turn():
    dt = 0.1
    N  = 100

    model = CarModel(dt)
    solver, n_w, w_lb, w_ub, g_lb, g_ub, nx, nu, N = build_mpc(model, N)

    # STEP 1: forward + turning
    x = np.array([0.0, 0.0, 0.0, 0.0])
    xref_step1 = np.array([0.0, 0.0, np.pi, 0.0])  # X_ref ignored in cost

    Tsim_step1  = 12.0
    steps_step1 = int(Tsim_step1 / dt)
    X_step1     = np.zeros((steps_step1+1, nx))
    U_step1     = np.zeros((steps_step1,   nu))
    X_step1[0]  = x

    w0 = np.zeros(n_w)

    for t in range(steps_step1):
        p_val = np.concatenate([x, xref_step1])

        sol = solver(
            x0  = w0,
            lbx = w_lb,
            ubx = w_ub,
            lbg = g_lb,
            ubg = g_ub,
            p   = p_val,
        )
        w_opt = sol["x"].full().squeeze()
        X_pred, U_pred, S_pred = unpack_solution(w_opt, nx, nu, N)

        u0 = U_pred[0]
        U_step1[t] = u0

        x = step_dynamics_np(x, u0, dt, L=2.6, v_min=Vmin, v_max=Vmax)
        X_step1[t+1] = x

        w0 = warm_start_shift(w_opt, nx, nu, N)

    # STEP 2: reverse / complete maneuver
    xref_step2 = np.array([0.0, 0.0, np.pi, 0.0])

    Tsim_step2  = 12.0
    steps_step2 = int(Tsim_step2 / dt)
    X_step2     = np.zeros((steps_step2+1, nx))
    U_step2     = np.zeros((steps_step2,   nu))
    X_step2[0]  = x

    w0 = np.zeros(n_w)

    for t in range(steps_step2):
        p_val = np.concatenate([x, xref_step2])

        sol = solver(
            x0  = w0,
            lbx = w_lb,
            ubx = w_ub,
            lbg = g_lb,
            ubg = g_ub,
            p   = p_val,
        )
        w_opt = sol["x"].full().squeeze()
        X_pred, U_pred, S_pred = unpack_solution(w_opt, nx, nu, N)

        u0 = U_pred[0]
        U_step2[t] = u0

        x = step_dynamics_np(x, u0, dt, L=2.6, v_min=Vmin, v_max=Vmax)
        X_step2[t+1] = x

        w0 = warm_start_shift(w_opt, nx, nu, N)

    X_total = np.vstack([X_step1, X_step2[1:]])
    U_total = np.vstack([U_step1, U_step2])

    return X_total, U_total, X_step1, X_step2


# ---------------------------------------------------------------------------
# 8. One-shot solve (distance objective)
# ---------------------------------------------------------------------------

def solve_one_shot():
    dt = 0.1
    N  = 400

    model = CarModel(dt)
    solver, n_w, w_lb, w_ub, g_lb, g_ub, nx, nu, N = build_mpc(model, N)

    x0   = np.array([0.0, 0.0, 0.0, 0.0])
    xref = np.array([0.0, 0.0, 0.0, 0.0])  # X_ref ignored

    p_val = np.concatenate([x0, xref])
    w0    = np.zeros(n_w)

    sol = solver(
        x0  = w0,
        lbx = w_lb,
        ubx = w_ub,
        lbg = g_lb,
        ubg = g_ub,
        p   = p_val,
    )

    w_opt = sol["x"].full().squeeze()
    X_opt, U_opt, S_opt = unpack_solution(w_opt, nx, nu, N)

    return X_opt, U_opt, S_opt


if __name__ == "__main__":
    X_opt, U_opt, S_opt = solve_one_shot()
    print("Optimal states shape:", X_opt.shape)
    print("Optimal inputs shape:", U_opt.shape)
    print("Optimal slacks shape:", S_opt.shape)
