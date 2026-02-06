
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# Streamlit Page Setup
# =========================================================
st.set_page_config(page_title="Mohr Circle Web App", layout="wide")

st.title("Mohr Circle and Rock Mechanics Sign Conventions on a Plane")
st.markdown(
    """
    ### **MIN_ENG – 5823 – Rock Mechanics**  
    **Instructor:** Dr. Taghi Sherizadeh  
    **TA:** Akhror Narmatov  

    ---

    **Normal Stresses**  
    • Compression is positive (**+**)  
    • Tension is negative (**−**)  

    **Shear Stresses**  
    • Counter-clockwise (C.C.W) is positive (**+**)  
    • Clockwise (C.W) is negative (**−**)  

    **Shear Sign Convention**  
    • Positive if it acts on a **Positive face** in a **Negative direction**,  
    • or on a **Negative face** in a **Positive direction**
    """
)

# =========================================================
# Core Math (kept consistent with your notebook)
# =========================================================

def stress_on_plane(theta_deg, sigma_x, sigma_y, tau_xy):
    """
    Returns (sigma_n, tau_nt) on a plane whose outward normal is at angle theta
    measured from +x axis, CCW positive.

    Rock mechanics convention:
      - compression positive for normal stress
      - tau_xy sign: τxy>0 means on +x face acts toward -y
    """
    theta = np.deg2rad(theta_deg)
    A = (sigma_x + sigma_y) / 2.0
    B = (sigma_x - sigma_y) / 2.0

    sigma_n = A + B*np.cos(2*theta) + tau_xy*np.sin(2*theta)
    tau_nt  = -B*np.sin(2*theta) + tau_xy*np.cos(2*theta)
    return sigma_n, tau_nt

def stress_rotated_axes(theta_deg, sigma_x, sigma_y, tau_xy):
    """
    Stresses in rotated axes (x', y') where x' is obtained by rotating x by +theta (CCW).
    θ is the angle from +x to +x' (equivalently the normal to the +x' face).
    Rock mechanics sign: compression +, and τx'y' sign follows same rule as τxy.
    """
    th = np.deg2rad(theta_deg)
    A = (sigma_x + sigma_y)/2
    B = (sigma_x - sigma_y)/2

    sigma_xp = A + B*np.cos(2*th) + tau_xy*np.sin(2*th)
    tau_xpyp = -B*np.sin(2*th) + tau_xy*np.cos(2*th)
    sigma_yp = A - B*np.cos(2*th) - tau_xy*np.sin(2*th)
    return sigma_xp, sigma_yp, tau_xpyp

def wrap_180(angle_deg):
    """Wrap angle to (-90, +90] degrees for cleaner reporting."""
    a = (angle_deg + 90) % 180 - 90
    if np.isclose(a, -90):
        a = 90.0
    return a

# =========================================================
# Stress Element Drawing (same logic as your notebook)
# =========================================================

STYLE = {
    "L": 2.0,
    "offset_n": 0.30,
    "offset_t": 0.12,
    "n_len": 0.55,
    "t_len_frac": 0.80,
    "head_w": 0.05,
    "head_l": 0.07,
    "lw_box": 2,
    "lw_arrow": 2,
    "lbl_dx": 0.08,
    "lbl_dy": 0.10,
    "inner_axis_len": 0.50,
    "inner_axis_head_w": 0.05,
    "inner_axis_head_l": 0.06,
    "pad": 1.9,
}

def rot2d(theta_deg):
    th = np.deg2rad(theta_deg)
    return np.array([[np.cos(th), -np.sin(th)],
                     [np.sin(th),  np.cos(th)]])

def draw_rotated_element(ax, theta_deg, sigma_x, sigma_y, tau_xy, style=STYLE):
    L = style["L"]
    half = L/2
    Rm = rot2d(theta_deg)

    offset_n = style["offset_n"]
    offset_t = style["offset_t"]
    n_len = style["n_len"]
    t_len = style["t_len_frac"] * L

    hw = style["head_w"]
    hl = style["head_l"]
    lw_box = style["lw_box"]
    lw_arrow = style["lw_arrow"]
    lbl_dx = style["lbl_dx"]
    lbl_dy = style["lbl_dy"]

    sxp, syp, txpyp = stress_rotated_axes(theta_deg, sigma_x, sigma_y, tau_xy)

    # rotated square
    corners_local = np.array([[-half, -half],
                              [ half, -half],
                              [ half,  half],
                              [-half,  half],
                              [-half, -half]])
    corners_global = (Rm @ corners_local.T).T
    ax.plot(corners_global[:,0], corners_global[:,1], linewidth=lw_box, color="black")

    # internal axes x', y'
    ia = style["inner_axis_len"]
    x_axis = Rm @ np.array([ia, 0.0])
    y_axis = Rm @ np.array([0.0, ia])
    ax.arrow(0, 0, x_axis[0], x_axis[1], head_width=style["inner_axis_head_w"], head_length=style["inner_axis_head_l"],
             length_includes_head=True, color="black", linewidth=1)
    ax.arrow(0, 0, y_axis[0], y_axis[1], head_width=style["inner_axis_head_w"], head_length=style["inner_axis_head_l"],
             length_includes_head=True, color="black", linewidth=1)
    ax.text(x_axis[0]*1.08, x_axis[1]*1.08, "x′", fontsize=10)
    ax.text(y_axis[0]*1.08, y_axis[1]*1.08, "y′", fontsize=10)

    # local unit vectors in global coords
    exg = Rm @ np.array([1.0, 0.0])
    eyg = Rm @ np.array([0.0, 1.0])

    # face centers (global)
    Cpxg = Rm @ np.array([ half, 0.0])
    Cnxg = Rm @ np.array([-half, 0.0])
    Cpyg = Rm @ np.array([0.0,  half])
    Cnyg = Rm @ np.array([0.0, -half])

    def arrow_head_to_point(P_head, v_dir, length, color):
        tail = P_head - v_dir * length
        ax.arrow(tail[0], tail[1], v_dir[0]*length, v_dir[1]*length,
                 head_width=hw, head_length=hl, length_includes_head=True,
                 color=color, linewidth=lw_arrow)

    # NORMALS (compression + points INTO element)
    outward = exg
    v = (-exg) if sxp >= 0 else (+exg)
    P_head = Cpxg + outward*offset_n
    arrow_head_to_point(P_head, v, n_len, "blue")
    ax.text(P_head[0] + lbl_dx, P_head[1] + lbl_dy, f"σx′={sxp:.2f}", color="blue", fontsize=9)

    outward = -exg
    v = (+exg) if sxp >= 0 else (-exg)
    P_head = Cnxg + outward*offset_n
    arrow_head_to_point(P_head, v, n_len, "blue")
    ax.text(P_head[0] - 0.95, P_head[1] + lbl_dy, f"σx′={sxp:.2f}", color="blue", fontsize=9)

    outward = eyg
    v = (-eyg) if syp >= 0 else (+eyg)
    P_head = Cpyg + outward*offset_n
    arrow_head_to_point(P_head, v, n_len, "blue")
    ax.text(P_head[0] + lbl_dx, P_head[1] + lbl_dy, f"σy′={syp:.2f}", color="blue", fontsize=9)

    outward = -eyg
    v = (+eyg) if syp >= 0 else (-eyg)
    P_head = Cnyg + outward*offset_n
    arrow_head_to_point(P_head, v, n_len, "blue")
    ax.text(P_head[0] + lbl_dx, P_head[1] - lbl_dy, f"σy′={syp:.2f}", color="blue", fontsize=9)

    # SHEARS (your sign convention)
    def shear_arrow_at_face(center_global, outward_normal_global, dir_global, text, text_shift):
        P0 = center_global + outward_normal_global * offset_t
        tail = P0 - dir_global*(t_len/2)
        ax.arrow(tail[0], tail[1], dir_global[0]*t_len, dir_global[1]*t_len,
                 head_width=hw, head_length=hl, length_includes_head=True,
                 color="red", linewidth=lw_arrow)
        ax.text(P0[0] + text_shift[0], P0[1] + text_shift[1], text, color="red", fontsize=9)

    dir_s = (-eyg) if txpyp >= 0 else (+eyg)
    shear_arrow_at_face(Cpxg, exg, dir_s, f"τ={txpyp:.2f}", text_shift=(lbl_dx, 0))

    dir_s = (+eyg) if txpyp >= 0 else (-eyg)
    shear_arrow_at_face(Cnxg, -exg, dir_s, f"τ={txpyp:.2f}", text_shift=(-0.95, 0))

    dir_s = (-exg) if txpyp >= 0 else (+exg)
    shear_arrow_at_face(Cpyg, eyg, dir_s, f"τ={txpyp:.2f}", text_shift=(0, lbl_dy))

    dir_s = (+exg) if txpyp >= 0 else (-exg)
    shear_arrow_at_face(Cnyg, -eyg, dir_s, f"τ={txpyp:.2f}", text_shift=(0, -lbl_dy))

    pad = style["pad"]
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-pad*half, pad*half)
    ax.set_ylim(-pad*half, pad*half)
    ax.axis("off")

    return sxp, syp, txpyp

# =========================================================
# Sidebar Inputs
# =========================================================
st.sidebar.header("Inputs")

sigma_x = st.sidebar.number_input("σx (MPa)", value=44.0, step=1.0)
sigma_y = st.sidebar.number_input("σy (MPa)", value=76.0, step=1.0)
tau_xy  = st.sidebar.number_input("τxy (MPa)", value=30.0, step=1.0)

theta_deg = st.sidebar.slider("θ (deg) — plane NORMAL angle", -90.0, 90.0, 15.0, 0.5)

# =========================================================
# Mohr Circle Params
# =========================================================
C = 0.5*(sigma_x + sigma_y)
R = np.sqrt(((sigma_x - sigma_y)/2.0)**2 + tau_xy**2)
sigma_1 = C + R
sigma_3 = C - R

P_x = (sigma_x,  tau_xy)
P_y = (sigma_y, -tau_xy)

phi = np.linspace(0, 2*np.pi, 600)
sigma_circle = C + R*np.cos(phi)
tau_circle   = R*np.sin(phi)

# =========================================================
# Angles: principal + max shear
# =========================================================
two_theta_p_deg = np.rad2deg(np.arctan2(2*tau_xy, (sigma_x - sigma_y)))
theta_p_deg  = wrap_180(0.5 * two_theta_p_deg)
theta_p2_deg = wrap_180(theta_p_deg + 90)

sx_a = stress_rotated_axes(theta_p_deg,  sigma_x, sigma_y, tau_xy)[0]
sx_b = stress_rotated_axes(theta_p2_deg, sigma_x, sigma_y, tau_xy)[0]
theta_sigma1 = theta_p_deg if sx_a >= sx_b else theta_p2_deg
theta_sigma3 = theta_p2_deg if sx_a >= sx_b else theta_p_deg

theta_s1 = wrap_180(theta_sigma1 + 45)
theta_s2 = wrap_180(theta_sigma1 - 45)

tau_s1 = stress_rotated_axes(theta_s1, sigma_x, sigma_y, tau_xy)[2]
tau_s2 = stress_rotated_axes(theta_s2, sigma_x, sigma_y, tau_xy)[2]

if tau_s1 >= 0 and tau_s2 < 0:
    theta_shear = theta_s1
elif tau_s2 >= 0 and tau_s1 < 0:
    theta_shear = theta_s2
else:
    theta_shear = theta_s1 if tau_s1 >= tau_s2 else theta_s2

# =========================================================
# Mohr mapping: from Px, clockwise by 2θ
# =========================================================
phi0 = np.arctan2(tau_xy, (sigma_x - C))
phi_theta = phi0 - np.deg2rad(2*theta_deg)

sigma_pt = C + R*np.cos(phi_theta)
tau_pt   = R*np.sin(phi_theta)

sigma_op = 2*C - sigma_pt
tau_op   = -tau_pt

sigma_xp, sigma_yp, tau_xpyp = stress_rotated_axes(theta_deg, sigma_x, sigma_y, tau_xy)

# =========================================================
# Layout
# =========================================================

st.subheader("Results")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Center, C (MPa)", f"{C:.2f}")
c2.metric("Radius, R (MPa)", f"{R:.2f}")
c3.metric("σ₁ (MPa)", f"{sigma_1:.2f}")
c4.metric("σ₃ (MPa)", f"{sigma_3:.2f}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("θ (deg)", f"{theta_deg:.2f}")
c6.metric("2θ (deg)", f"{2*theta_deg:.2f}")
c7.metric("σ(θ) (MPa)", f"{sigma_pt:.2f}")
c8.metric("τ(θ) (MPa)", f"{tau_pt:.2f}")


colL, colR = st.columns([1.1, 1.0], gap="large")

with colL:
    st.subheader("Mohr Circle (linked to θ)")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(sigma_circle, tau_circle, linewidth=2)

    ax.axhline(0, linewidth=1)
    ax.axvline(0, linewidth=1)

    ax.scatter(C, 0, s=70)
    ax.scatter(*P_x, s=70)
    ax.scatter(*P_y, s=70)
    ax.scatter(sigma_1, 0, s=80)
    ax.scatter(sigma_3, 0, s=80)

    ax.text(sigma_1, 0, f"  σ₁={sigma_1:.2f}", va="bottom")
    ax.text(sigma_3, 0, f"  σ₃={sigma_3:.2f}", va="bottom")
    ax.text(C, 0, f"  C={C:.2f}", va="bottom")

    ax.text(P_x[0], P_x[1], f"  Px({sigma_x:.0f},{tau_xy:.0f})", va="bottom")
    ax.text(P_y[0], P_y[1], f"  Py({sigma_y:.0f},{-tau_xy:.0f})", va="top")

    ax.scatter(C, +R, s=70)
    ax.scatter(C, -R, s=70)
    ax.text(C, +R, f"  +τmax={R:.2f}", va="bottom")
    ax.text(C, -R, f"  -τmax={-R:.2f}", va="top")

    ax.plot([sigma_3, sigma_1], [0, 0], linewidth=2, color="black", label="Principal diameter")
    ax.plot([P_x[0], P_y[0]], [P_x[1], P_y[1]], linewidth=2, color="red", label="x–y face diameter")

    ax.plot([C, C], [-R, +R], linestyle="--", linewidth=2, color="green", label="Max shear stress")


    ax.plot([sigma_op, sigma_pt], [tau_op, tau_pt], linewidth=3, color="deepskyblue",
            label=f"Transformed (θ={theta_deg:.1f}°, 2θ={2*theta_deg:.1f}°)")

    ax.text(sigma_pt, tau_pt, f"  P(θ)\n  σ={sigma_pt:.2f}\n  τ={tau_pt:.2f}", va="bottom", color="black")
    ax.text(sigma_op, tau_op, f"  P(θ)\n  σ={sigma_op:.2f}\n  τ={tau_op:.2f}", va="top", color="black")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Normal stress σ (compression +)")
    ax.set_ylabel("Shear stress τ (positive downward)")
    ax.set_title("Mohr Circle (Rock Mechanics Convention)")
    ax.invert_yaxis()

    margin = 0.18 * R if R > 0 else 10
    ax.set_xlim(min(sigma_3, sigma_x, sigma_y) - margin,
                max(sigma_1, sigma_x, sigma_y) + margin)
    ax.set_ylim(R + margin, -R - margin)

    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)

    st.pyplot(fig)

    st.caption(
        f"Consistency check:  Mohr σ={sigma_pt:.3f}, τ={tau_pt:.3f}  |  "
        f"Rotated axes σx′={sigma_xp:.3f}, τx′y′={tau_xpyp:.3f}"
    )

with colR:
    st.subheader("Stress Elements")

    fig2, axes = plt.subplots(2, 2, figsize=(9, 8))

    draw_rotated_element(axes[0,0], 0.0, sigma_x, sigma_y, tau_xy, STYLE)
    axes[0,0].set_title("1) Unrotated (θ = 0°)", fontsize=11)

    draw_rotated_element(axes[0,1], theta_deg, sigma_x, sigma_y, tau_xy, STYLE)
    axes[0,1].set_title(f"2) Rotated (θ = {theta_deg:.1f}°)", fontsize=11)

    draw_rotated_element(axes[1,0], theta_sigma1, sigma_x, sigma_y, tau_xy, STYLE)
    axes[1,0].set_title(f"3) At σ₁ (θ = {theta_sigma1:.2f}°)", fontsize=11)

    draw_rotated_element(axes[1,1], theta_shear, sigma_x, sigma_y, tau_xy, STYLE)
    axes[1,1].set_title(f"4) At τmax (θ = {theta_shear:.2f}°)", fontsize=11)

    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown(
        f"**Key angles (plane NORMAL, from +x, CCW +):**  \n"
        f"- θσ₁ = **{theta_sigma1:.3f}°** (τ=0, gives σ₁)  \n"
        f"- θσ₃ = **{theta_sigma3:.3f}°** (τ=0, gives σ₃)  \n"
        f"- θs1 = **{theta_s1:.3f}°**, τ = {tau_s1:.3f}  \n"
        f"- θs2 = **{theta_s2:.3f}°**, τ = {tau_s2:.3f}  \n"
        f"- chosen θshear = **{theta_shear:.3f}°** (prefers τ>0)"
    )
