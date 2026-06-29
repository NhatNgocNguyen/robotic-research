"""MPC safety filter from Behavior-based_Navigation (Acados required)."""

import contextlib
import math
import os
import time

import numpy as np


@contextlib.contextmanager
def _suppress_acados_output():
    """Silence Acados C printf and acados_template Python prints."""
    import ctypes
    import sys

    libc = ctypes.CDLL(None)
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        saved_stdout_fd = os.dup(1)
        saved_stderr_fd = os.dup(2)
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            libc.fflush(None)
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)
            libc.fflush(None)

try:
    import casadi as ci
    import scipy.linalg
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
except ImportError as exc:
    raise ImportError(
        "Acados MPC is required for behavior-based training (same as the paper repo). "
        "Install CasADi and acados_template, then rebuild acados with Python bindings. "
        "See Behavior-based_Navigation/README.md or hawkbot-sim README."
    ) from exc


class MPCFilter:
    """Paper filter_mpc: RL actions are filtered before reaching the robot."""

    def __init__(self):
        self.run_once = True
        self.acados_solver = None
        self.n_horizon = 0
        self.u_calc = []

    def kine_model(self, agent_idx):
        x = ci.SX.sym("x")
        y = ci.SX.sym("y")
        phi = ci.SX.sym("phi")
        v = ci.SX.sym("v")
        phidot = ci.SX.sym("phidot")
        xdot = ci.SX.sym("xdot")
        ydot = ci.SX.sym("ydot")
        phid = ci.SX.sym("phid")
        obs_x = ci.SX.sym("obs_x")
        obs_y = ci.SX.sym("obs_y")
        x_1 = ci.SX.sym("x_1")
        y_1 = ci.SX.sym("y_1")
        x_2 = ci.SX.sym("x_2")
        y_2 = ci.SX.sym("y_2")

        states = ci.vertcat(x, y, phi)
        statesdot = ci.vertcat(xdot, ydot, phid)
        u = ci.vertcat(v, phidot)

        dist = ci.sqrt((x - obs_x) ** 2 + (y - obs_y) ** 2)
        dist1 = ci.sqrt((x - x_1) ** 2 + (y - y_1) ** 2)
        dist2 = ci.sqrt((x - x_2) ** 2 + (y - y_2) ** 2)
        fn_dist = 1 / (ci.exp(10 * dist))
        fn_dist1 = 1 / (ci.exp(10 * dist1))
        fn_dist2 = 1 / (ci.exp(10 * dist2))
        p = ci.vertcat(obs_x, obs_y, x_1, y_1, x_2, y_2)
        f_expl = ci.vertcat(v * ci.cos(phi), v * ci.sin(phi), phidot)

        model = AcadosModel()
        model.f_expl_expr = f_expl
        model.x = states
        model.xdot = statesdot
        model.u = u
        model.p = p
        model.name = f"kine_ode_{agent_idx}"
        model.cost_y_expr = ci.vertcat(u, fn_dist, fn_dist1, fn_dist2)
        model.cost_y_expr_e = ci.vertcat(fn_dist, fn_dist1, fn_dist2)
        return model

    def acado_set(self, x0, agent_idx):
        ocp = AcadosOcp()
        n_horizon = 20
        model = self.kine_model(agent_idx)
        nu = model.u.size()[0]
        ny = nu + 3
        nye = 3

        ocp.model = model
        ocp.dims.N = n_horizon
        ocp.dims.np = model.p.size()[0]
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.parameter_values = np.array([5, 5, 5, 5, 5, 5])

        w_dist = 4
        r1 = np.diag([10, 10])
        ocp.cost.W_0 = scipy.linalg.block_diag(r1, w_dist, w_dist, w_dist)
        r2 = np.diag([0.001, 0.001])
        ocp.cost.W = scipy.linalg.block_diag(r2, w_dist, w_dist, w_dist)
        ocp.cost.W_e = scipy.linalg.block_diag(w_dist, w_dist, w_dist)
        ocp.cost.yref = np.zeros((ny,))
        ocp.cost.yref_e = np.zeros((nye,))

        vmax = 0.75
        phidotmax = 0.75
        ocp.constraints.idxbu = np.array([0, 1])
        ocp.constraints.lbu = np.array([0, -phidotmax])
        ocp.constraints.ubu = np.array([vmax, phidotmax])
        ocp.constraints.idxbx = np.array([0, 1, 2])
        ocp.constraints.lbx = np.array([-4.65, -4.65, -math.pi])
        ocp.constraints.ubx = np.array([4.65, 4.65, math.pi])
        ocp.constraints.x0 = x0

        ocp.solver_options.qp_solver = "FULL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.nlp_solver_type = "SQP"
        ocp.solver_options.sim_method_num_stages = 4
        ocp.solver_options.sim_method_num_steps = 3
        ocp.solver_options.qp_solver_cond_N = n_horizon
        ocp.solver_options.tf = 2
        ocp.solver_options.print_level = 0

        pkg_dir = os.path.dirname(__file__)
        json_path = os.path.join(pkg_dir, f"acados_ocp_agent{agent_idx}.json")
        code_gen_dir = os.path.join(pkg_dir, "acados_codegen", f"agent_{agent_idx}")
        os.makedirs(code_gen_dir, exist_ok=True)
        ocp.code_gen_dir = code_gen_dir

        with _suppress_acados_output():
            solver = AcadosOcpSolver(ocp, json_file=json_path, build=True, generate=True)
        self.n_horizon = n_horizon
        return solver

    def run_mpc(self, u_rl, x0, obs_x, obs_y, x_1, y_1, x_2, y_2, agent_idx):
        if self.run_once:
            self.acados_solver = self.acado_set(x0, agent_idx)
            self.acados_solver.options_set("print_level", 0)
            self.acados_solver.options_set("qp_print_level", 0)
            self.u_calc = np.zeros((self.n_horizon, 2))
            self.run_once = False

        ydes = np.array(u_rl)
        yrf = np.append(ydes, [0, 0, 0])
        params = np.array([obs_x, obs_y, x_1, y_1, x_2, y_2])

        self.acados_solver.set(0, "yref", yrf)
        self.acados_solver.set(0, "p", params)
        self.acados_solver.set(0, "x", x0)
        self.acados_solver.set(0, "u", np.array(u_rl))
        self.acados_solver.set(0, "lbx", x0)
        self.acados_solver.set(0, "ubx", x0)

        for j in range(1, self.n_horizon):
            self.acados_solver.set(j, "yref", np.zeros(5))
            self.acados_solver.set(j, "p", params)
            self.acados_solver.set(j, "u", self.u_calc[j])

        self.acados_solver.set(self.n_horizon, "yref", np.zeros(3))
        self.acados_solver.set(self.n_horizon, "p", params)
        self.acados_solver.set(self.n_horizon, "x", np.zeros(3))

        with _suppress_acados_output():
            status = self.acados_solver.solve()
        if status != 0:
            return list(np.asarray(u_rl, dtype=np.float64))
        return list(self.acados_solver.get(0, "u"))


def create_mpc_filter():
    return MPCFilter()
