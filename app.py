import streamlit as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# 1. Page Configuration & Theme
# ============================================================
st.set_page_config(page_title="Spin Coating Simulator", page_icon="💿", layout="wide")

plt.rcParams.update({
    "figure.facecolor": "#0e1117", "axes.facecolor": "#0e1117",
    "axes.edgecolor": "#555555", "axes.labelcolor": "#cccccc",
    "axes.titlecolor": "#ffffff", "xtick.color": "#888888",
    "ytick.color": "#888888", "grid.color": "#333333",
    "grid.linestyle": "--", "text.color": "#ffffff",
    "legend.facecolor": "#1a1a2e", "legend.edgecolor": "#555555",
})

st.markdown("""
<div style='text-align:center; padding:10px 0'>
  <h1 style='font-size:32px; margin:0'>Spin Coating Thin-Film Simulator</h1>
  <p style='color:#888; font-size:14px; margin:4px 0'>
    Coupled Emslie-Meyerhofer Dynamics · Radial Airflow · RK4 Solver
  </p>
</div>
<hr style='border-color:#333; margin:10px 0 20px 0'>
""", unsafe_allow_html=True)

# ============================================================
# 2. Physics Engine & RK4 Solver
# ============================================================
def get_viscosity(mu0, c, n):
    phi = np.clip(1.0 - c, 1e-8, 1.0)
    return mu0 * (phi ** -n)

def calculate_derivatives(h, c, omega_arr, rho, mu0, E_arr, n):
    """
    E_arr is now a spatially varying array representing radial airflow.
    """
    mu = get_viscosity(mu0, c, n)
    A = rho * (omega_arr ** 2) / 3.0 
    
    dhdt_flow = -(A * h**3) / mu
    dhdt = dhdt_flow - E_arr
    
    dcdt = (c * E_arr) / h 
    return dhdt, dcdt

def rk4_integration_step(h, c, dt, omega_arr, rho, mu0, E_arr, n):
    k1h, k1c = calculate_derivatives(h, c, omega_arr, rho, mu0, E_arr, n)
    k2h, k2c = calculate_derivatives(h + dt*k1h/2, c + dt*k1c/2, omega_arr, rho, mu0, E_arr, n)
    k3h, k3c = calculate_derivatives(h + dt*k2h/2, c + dt*k2c/2, omega_arr, rho, mu0, E_arr, n)
    k4h, k4c = calculate_derivatives(h + dt*k3h, c + dt*k3c, omega_arr, rho, mu0, E_arr, n)

    h_next = h + (dt / 6.0) * (k1h + 2*k2h + 2*k3h + k4h)
    c_next = c + (dt / 6.0) * (k1c + 2*k2c + 2*k3c + k4c)
    return h_next, c_next

@st.cache_data(show_spinner="Computing fluid dynamics...")
def execute_simulation(rpm, h0_um, mu0_mPas, E_nm_s, n_exp, c0, R_mm):
    omega = rpm * 2.0 * np.pi / 60.0
    h0, mu0, E, R = h0_um * 1e-6, mu0_mPas * 1e-3, E_nm_s * 1e-9, R_mm * 1e-3
    rho = 1000.0  

    MU_GEL_LIMIT = 1000.0 * mu0
    T_MAX, dt = 80.0, 0.02
    N_nodes = 50

    r_nodes = np.linspace(0, R, N_nodes + 1)
    r_frac = r_nodes / R if R > 0 else np.zeros_like(r_nodes)
    
    # 1. Edge Bead Resistance (Max 15% instead of a rigged 5%)
    edge_resistance = 1.0 + 0.15 * np.exp(-((1.0 - r_frac) / 0.04)**2)
    omega_arr = omega / edge_resistance

    # 2. Radial Airflow Effect (Evaporation is faster at the edge, scaling with RPM)
    airflow_factor = 0.3 * (rpm / 2000.0) 
    E_arr = E * (1.0 + airflow_factor * (r_frac)**2)

    h_vec = np.ones(N_nodes + 1) * h0
    c_vec = np.ones(N_nodes + 1) * c0
    
    t, t_gel = 0.0, None
    history_t, history_h_center, history_c_center = [], [], []
    profile_snapshots = []
    capture_schedule = [0.0, 2.0, 5.0, 10.0, 20.0] 

    while t <= T_MAX:
        mu_center = get_viscosity(mu0, c_vec[0], n_exp)
        
        history_t.append(t)
        history_h_center.append(h_vec[0] * 1e6)
        history_c_center.append(c_vec[0])
        
        if capture_schedule and t >= capture_schedule[0]:
            profile_snapshots.append((t, h_vec.copy() * 1e6))
            capture_schedule.pop(0)

        if mu_center >= MU_GEL_LIMIT or c_vec[0] >= 0.98 or h_vec[0] <= 1e-9:
            t_gel = t
            profile_snapshots.append((t, h_vec.copy() * 1e6))
            break

        h_vec, c_vec = rk4_integration_step(h_vec, c_vec, dt, omega_arr, rho, mu0, E_arr, n_exp)
        h_vec = np.clip(h_vec, 1e-10, None)
        c_vec = np.clip(c_vec, 0.0, 0.999)
        t += dt

    A_ana = rho * omega**2 / 3.0
    h_ana = (h0 / np.sqrt(1.0 + (2.0 * A_ana * h0**2 / mu0) * np.array(history_t))) * 1e6

    h_final = h_vec * 1e6
    valid_idx = int(N_nodes * 0.95)
    valid_h = h_final[:valid_idx]
    
    # Removed the artificial 100.0% clipping to allow realistic error scaling
    mean_h = np.mean(valid_h)
    diff = np.max(valid_h) - np.min(valid_h)
    uniformity = (diff / mean_h) * 50.0 if mean_h > 0 else 0.0

    return dict(
        t=np.array(history_t), h_center=np.array(history_h_center), 
        c_center=np.array(history_c_center), h_ana=h_ana, 
        r_mm=r_nodes * 1e3, h_final=h_final, profiles=profile_snapshots,
        t_gel=t_gel, final_center=h_final[0], uniformity=uniformity
    )

@st.cache_data(show_spinner="Mapping parameter space...")
def run_exploration_sweep(h0_um, mu0_mPas, E_nm_s, n_exp, c0, R_mm, grid_size):
    omegas = np.linspace(1000, 5000, grid_size)
    mus = np.linspace(50, 1000, grid_size)
    O_grid, M_grid = np.meshgrid(omegas, mus)
    H_out = np.zeros_like(O_grid)
    U_out = np.zeros_like(O_grid)

    for i in range(grid_size):
        for j in range(grid_size):
            res = execute_simulation(O_grid[i, j], h0_um, M_grid[i, j], E_nm_s, n_exp, c0, R_mm)
            H_out[i, j] = res["final_center"]
            U_out[i, j] = res["uniformity"]
            
    return O_grid, M_grid, H_out, U_out

# ============================================================
# 3. Sidebar Inputs
# ============================================================
with st.sidebar:
    st.header("Process Parameters")
    rpm_in = st.slider("Rotation Speed (RPM)", 500, 6000, 3000, step=100)
    mu0_in = st.slider("Initial Viscosity (cP/mPa·s)", 10, 1000, 100, step=10)
    h0_in = st.slider("Dispense Thickness (um)", 1.0, 50.0, 10.0, step=1.0)
    
    st.markdown("---")
    st.header("Fluid Properties")
    c0_in = st.slider("Initial Solid Fraction", 0.05, 0.50, 0.20, step=0.01)
    n_in = st.slider("Viscosity Exponent (n)", 1.0, 5.0, 2.0, step=0.1)
    E_in = st.slider("Evaporation Rate (nm/s)", 10, 500, 150, step=10)
    R_in = st.number_input("Wafer Radius (mm)", value=150)

# Run Main Simulation
data = execute_simulation(rpm_in, h0_in, mu0_in, E_in, n_in, c0_in, R_in)

# ============================================================
# 4. Main Dashboard Output
# ============================================================
m1, m2, m3 = st.columns(3)
m1.metric("Final Target Thickness", f"{data['final_center']:.3f} um")

is_spec_met = data["uniformity"] <= 2.0
m2.metric(
    "Radial Uniformity (EEZ applied)", 
    f"+/- {data['uniformity']:.2f} %", 
    delta="Passes Spec" if is_spec_met else "Fails Spec", 
    delta_color="normal" if is_spec_met else "inverse"
)
m3.metric("Estimated Gelation Time", f"{data['t_gel']:.2f} s" if data['t_gel'] else "N/A")

st.markdown("---")

tab1, tab2, tab3 = st.tabs([
    "1. Transient Evolution View", 
    "2. Model Validation", 
    "3. Process Optimization (Map)"
])

with tab1:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    colors = ["#334155", "#64748b", "#94a3b8", "#38bdf8", "#0ea5e9"]
    for idx, (t_val, h_prof) in enumerate(data["profiles"]):
        c_idx = min(idx, len(colors)-1)
        is_final = (idx == len(data["profiles"]) - 1)
        label = f"Final state" if is_final else f"t = {t_val:.1f} s"
        ax1.plot(data["r_mm"], h_prof, color=colors[c_idx], lw=3.0 if is_final else 1.5, label=label)
    
    ax1.axhspan(data["final_center"] * 0.98, data["final_center"] * 1.02, alpha=0.1, color="#10b981", label="+/- 2% Tolerance")
    ax1.set_xlabel("Wafer Radius (mm)")
    ax1.set_ylabel("Film Thickness (um)")
    ax1.set_title("Radial Thickness Profile Evolution")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True)

    ax2.plot(data["t"], data["h_center"], color="#06b6d4", lw=2.5, label="Thickness h(t)")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(data["t"], data["c_center"], color="#f59e0b", lw=2.5, label="Solid Fraction c(t)")
    
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Thickness (um)", color="#06b6d4")
    ax2_twin.set_ylabel("Solid Fraction", color="#f59e0b")
    ax2.set_title("Center Point Dynamics")
    
    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right", fontsize=9)
    ax2.grid(True)
    
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

with tab2:
    st.markdown("### Theoretical Baseline Verification")
    st.markdown("Validates the numerical solver against the exact **Emslie-Bonner-Peck (1958)** analytical solution under ideal, zero-evaporation conditions.")
    
    val_data = execute_simulation(rpm_in, h0_in, mu0_in, 0.0, 1.0, c0_in, R_in)
    
    fig2, ax_v = plt.subplots(figsize=(10, 5))
    ax_v.plot(val_data["t"], val_data["h_center"], color="#38bdf8", lw=4, label="Numerical FDM (RK4)")
    ax_v.plot(val_data["t"], val_data["h_ana"], color="#f43f5e", lw=2, ls="--", label="Exact Analytical Solution")
    
    ax_v.set_xlabel("Time (s)")
    ax_v.set_ylabel("Thickness (um)")
    ax_v.set_title(f"Baseline Convergence Check (RPM: {rpm_in})")
    ax_v.legend(loc="upper right")
    ax_v.grid(True)
    st.pyplot(fig2, use_container_width=True)

with tab3:
    st.markdown("### Multivariate Process Design Space")
    
    c1, c2 = st.columns([1, 4])
    with c1:
        st.markdown("<br>", unsafe_allow_html=True)
        sweep_btn = st.button("Generate Map", type="primary", use_container_width=True)
        st.caption("Executes parallel simulations across the operational grid to find the optimal process window.")
        
    with c2:
        if sweep_btn:
            O, M, H_grid, U_grid = run_exploration_sweep(h0_in, mu0_in, E_in, n_in, c0_in, R_in, grid_size=12)
            
            fig3, (ax_h, ax_u) = plt.subplots(1, 2, figsize=(14, 5))
            
            im_h = ax_h.pcolormesh(O, M, H_grid, cmap="viridis", shading="gouraud")
            plt.colorbar(im_h, ax=ax_h, label="Final Thickness (um)")
            ax_h.set_title("Thickness Sweet Spot Map")
            ax_h.set_xlabel("Rotation Speed (RPM)")
            ax_h.set_ylabel("Initial Viscosity (cP)")
            
            # vmin/vmax scaled to highlight the realistic 0-10% error range
            im_u = ax_u.pcolormesh(O, M, U_grid, cmap="RdYlGn_r", shading="gouraud", vmin=0, vmax=10)
            plt.colorbar(im_u, ax=ax_u, label="Uniformity Error (+/- %)")
            cs = ax_u.contour(O, M, U_grid, levels=[2.0], colors=["white"], linewidths=2)
            ax_u.clabel(cs, fmt=" Spec Boundary (2%%)", inline=True, fontsize=10)
            
            ax_u.set_title("Uniformity Tolerance Map")
            ax_u.set_xlabel("Rotation Speed (RPM)")
            ax_u.set_ylabel("Initial Viscosity (cP)")
            
            plt.tight_layout()
            st.pyplot(fig3, use_container_width=True)
        else:
            st.info("Click 'Generate Map' to visualize the parameter space constraints.")