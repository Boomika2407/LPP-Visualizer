import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import itertools
import pandas as pd

st.set_page_config(page_title="LPP Visualizer", layout="wide")

def main():
    st.title("LPP Visualizer 📈")
    
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "📖 Tutorial", "💡 Examples", "⚙️ Solver"])
    
    with tab1:
        home_page()
    with tab2:
        tutorial_page()
    with tab3:
        examples_page()
    with tab4:
        solver_page()

def home_page():
    st.markdown("### Welcome to the Linear Programming Problem Visualizer!")
    st.write("Linear Programming is a mathematical method for determining a way to achieve the best outcome (such as maximum profit or lowest cost) in a given mathematical model for some list of requirements represented as linear relationships.")
    st.markdown("#### Basic Concepts:")
    st.markdown("- **Objective Function:** The linear function that needs to be optimized (maximized or minimized). For example: $Z = 3x_1 + 4x_2$.")
    st.markdown(r"- **Constraints:** The linear equations or inequalities that restrict the choice of variables. Example: $x_1 + x_2 \le 4$.")
    st.markdown("- **Feasible Region:** The set of all valid points that satisfy all the given constraints simultaneously. It is graphically represented as the shaded region.")

def tutorial_page():
    st.header("Tutorial: How to use the LPP Solver")
    st.markdown(r"""
    ### Step-by-step Instructions:
    1. Navigate to the **Solver** page using the sidebar.
    2. Choose your objective: **Maximize** or **Minimize**.
    3. Enter the coefficients for your Objective Function ($Z = ax_1 + bx_2$).
    4. Provide the number of constraints you have (excluding the standard non-negativity $x_1 \ge 0, x_2 \ge 0$).
    5. Enter the coefficients, inequality type ($\le, \ge, =$), and constant value for each constraint.
    6. Click the **Solve** button. The application will compute corner points, evaluate them, and plot the graphical solution for you!
    
    ### Sample Problem Example
    **Objective:** Maximize $Z = 3x_1 + 2x_2$
    
    **Constraints:**
    - $2x_1 + x_2 \le 18$
    - $2x_1 + 3x_2 \le 42$
    - $3x_1 + x_2 \le 24$
    
    If you enter this exactly as stated into the tool and click Solve, you will see a shaded polygon outlining valid pairs of $(x_1, x_2)$ and the optimal point highlighted where $Z$ is maximum.
    """)

def examples_page():
    st.header("Examples")
    
    st.markdown("### Example 1: Manufacturing Problem")
    st.write("**Objective:** Maximize Profit $Z = 40x_1 + 30x_2$")
    st.write("**Constraints:**")
    st.write(r"- $x_1 + 2x_2 \le 16$  (Machine A hours)")
    st.write(r"- $x_1 + x_2 \le 9$   (Machine B hours)")
    st.write(r"- $3x_1 + 2x_2 \le 24$ (Machine C hours)")
    st.write("**Answer:** Optimal Solution is $(x_1, x_2) = (6, 3)$ with Max Profit $Z = 330$")
    
    st.divider()

    st.markdown("### Example 2: Diet Problem")
    st.write("**Objective:** Minimize Cost $Z = 2x_1 + 3x_2$")
    st.write("**Constraints:**")
    st.write(r"- $x_1 + 2x_2 \ge 10$ (Vitamin A)")
    st.write(r"- $2x_1 + x_2 \ge 8$  (Vitamin B)")
    st.write("**Answer:** Minimum Cost $Z = 14$ at $(x_1, x_2) = (2, 4)$")

def get_intersections(lines):
    # lines: list of (a, b, c) -> a*x1 + b*x2 = c
    points = []
    for (l1, l2) in itertools.combinations(lines, 2):
        A = np.array([[l1[0], l1[1]], [l2[0], l2[1]]])
        b = np.array([l1[2], l2[2]])
        try:
            pt = np.linalg.solve(A, b)
            points.append(pt)
        except np.linalg.LinAlgError:
            pass # parallel or identical
    return points

def is_feasible(pt, constraints, tol=1e-6):
    x1, x2 = pt
    # non-negativity
    if x1 < -tol or x2 < -tol:
        return False
    for a, b, eq_type, c in constraints:
        val = a * x1 + b * x2
        if eq_type == '<=' and val > c + tol: return False
        if eq_type == '>=' and val < c - tol: return False
        if eq_type == '==' and abs(val - c) > tol: return False
    return True

def solver_page():
    st.header("Graphical LPP Solver")
    
    col1, col2 = st.columns(2)
    with col1:
        opt_type = st.radio("Optimization Type", ["Maximize", "Minimize"])
    with col2:
        st.write("Objective Function $Z = c_1 x_1 + c_2 x_2$")
        c1 = st.number_input("x1 Coefficient ($c_1$)", value=3.0, step=1.0)
        c2 = st.number_input("x2 Coefficient ($c_2$)", value=4.0, step=1.0)
        
    st.subheader("Constraints")
    st.write(r"We automatically apply non-negativity constraints: $x_1 \ge 0, x_2 \ge 0$")
    
    num_constraints = st.number_input("Number of constraints", min_value=1, max_value=10, value=2, step=1)
    
    df_init = pd.DataFrame([{
        "a": 1.0,
        "b": 1.0,
        "type": "<=",
        "c": 4.0
    } for _ in range(int(num_constraints))])
    
    edited_df = st.data_editor(
        df_init,
        column_config={
            "type": st.column_config.SelectboxColumn(
                "Inequality",
                options=["<=", ">=", "=="],
                required=True
            )
        },
        use_container_width=True,
        hide_index=True
    )
    
    if st.button("Solve LPP", type="primary"):
        solve_and_plot(opt_type, c1, c2, edited_df)

def solve_and_plot(opt_type, c1, c2, constraints_df):
    constraints = []
    equations = []
    
    # Add user constraints
    for _, row in constraints_df.iterrows():
        a = float(row['a'])
        b = float(row['b'])
        eq_type = row['type']
        c = float(row['c'])
        constraints.append((a, b, eq_type, c))
        equations.append((a, b, c))
        
    # Implicit non-negativity for plotting intersections
    equations.append((1, 0, 0)) # x1 = 0
    equations.append((0, 1, 0)) # x2 = 0
    
    # Implicit infinity boundaries to detect unboundedness (M = 10000)
    M = 10000.0
    equations.append((1, 0, M))
    equations.append((0, 1, M))
    # We add these dummy bounds to constraints so they limit the feasible region
    # ONLY for intersection math, not for user visible graphing
    calc_constraints = constraints + [(1, 0, "<=", M), (0, 1, "<=", M)]
    
    intersections = get_intersections(equations)
    
    # Filter feasible points
    feasible_points = []
    for pt in intersections:
        if is_feasible(pt, calc_constraints):
            feasible_points.append(pt)
            
    if not feasible_points:
        st.error("**Solution Type:** Infeasible")
        st.error("No valid feasible region exists that satisfies all constraints simultaneously.")
        return
        
    unique_feasible = np.unique(np.round(feasible_points, decimals=4), axis=0)
    
    best_val = -np.inf if opt_type == "Maximize" else np.inf
    best_pt = None
    all_evals = []
    
    for pt in unique_feasible:
        val = c1 * pt[0] + c2 * pt[1]
        all_evals.append((val, pt))
        
        if opt_type == "Maximize":
            if val > best_val:
                best_val = val
                best_pt = pt
        else:
            if val < best_val:
                best_val = val
                best_pt = pt
                
    if best_pt is not None and (best_pt[0] >= M - 1 or best_pt[1] >= M - 1):
        st.warning("**Solution Type:** Unbounded")
        st.info("The feasible region and exact optimal solution extend directly to infinity.")
        return
        
    optimal_points = [p for v, p in all_evals if abs(v - best_val) < 1e-4]
    
    if len(optimal_points) > 1:
        st.success("**Solution Type:** Multiple Optimal Solutions")
        st.info(f"**Optimal Value ($Z$):** {best_val:.4g}")
        st.info(f"**Optimal Corner Points:** {', '.join([f'({p[0]:.4g}, {p[1]:.4g})' for p in optimal_points])}")
        best_pt = optimal_points[0] # Take one for reference
    else:
        st.success("**Solution Type:** Optimal")
        st.info(f"**Optimal Solution:** $(x_1, x_2) = ({best_pt[0]:.4g}, {best_pt[1]:.4g})$")
        st.info(f"**Optimal Value ($Z$):** {best_val:.4g}")

    # Plot Graphical Method
    fig, ax = plt.subplots(figsize=(8,6))
    
    plot_points = [pt for pt in unique_feasible if pt[0] < M/2 and pt[1] < M/2]
    max_x = max([pt[0] for pt in plot_points]) * 1.5 if len(plot_points) > 0 and max([pt[0] for pt in plot_points]) > 0 else 10
    max_y = max([pt[1] for pt in plot_points]) * 1.5 if len(plot_points) > 0 and max([pt[1] for pt in plot_points]) > 0 else 10
    
    x_vals = np.linspace(0, max_x, 400)
    
    for (a, b, eq_type, c) in constraints:
        if b != 0:
            y_vals = (c - a * x_vals) / b
            ax.plot(x_vals, y_vals, label=f"${a}x_1 + {b}x_2 {eq_type} {c}$", linestyle='dashed')
        else:
            ax.axvline(x=c/a, label=f"${a}x_1 {eq_type} {c}$", linestyle='dashed')
            
    # Highlight feasible region
    if len(plot_points) >= 3:
        try:
            hull = ConvexHull(plot_points)
            ordered_pts = np.array(plot_points)[hull.vertices]
            ax.fill(ordered_pts[:,0], ordered_pts[:,1], color='green', alpha=0.3, label='Feasible Region')
        except:
            pass
    elif len(plot_points) == 2:
        ax.plot([plot_points[0][0], plot_points[1][0]], [plot_points[0][1], plot_points[1][1]], color='green', linewidth=4, alpha=0.5, label='Feasible Segment')
    elif len(plot_points) == 1:
        ax.plot(plot_points[0][0], plot_points[0][1], marker='o', color='green', markersize=10, label='Feasible Point')

    for pt in plot_points:
        ax.plot(pt[0], pt[1], 'bo')
        
    if best_pt is not None:
        ax.plot(best_pt[0], best_pt[1], 'r*', markersize=15, label='Optimal Point')
        
    ax.set_xlim((0, max_x))
    ax.set_ylim((0, max_y))
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("LPP Graphical Solution")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True)
    
    st.pyplot(fig)
    
    with st.expander("Show all Feasible Corner Points Details"):
        st.write(pd.DataFrame([{"$x_1$": p[0], "$x_2$": p[1], "Z Value": v} for v, p in all_evals if p[0] < M/2 and p[1] < M/2]))

if __name__ == "__main__":
    main()
