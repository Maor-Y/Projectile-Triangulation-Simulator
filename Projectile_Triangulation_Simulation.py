# -*- coding: utf-8 -*-
"""
==============================================================================
Projectile Triangulation and Interception Simulation (Final Version)
==============================================================================

This script conducts a comprehensive Monte Carlo simulation to analyze the
accuracy and robustness of a 2D triangulation system for predicting the 
trajectory and interception time of a projectile.

This project combines analytical physics formulas with statistical simulation to
evaluate system performance under noisy, real-world conditions.

Key Features:
-------------
- **PDF Report Generation:** Can automatically generate a detailed PDF report of
  the entire simulation run, including a title page, a consolidated performance
  summary table, and all generated plots.
- **Dual Simulation Modes:** Can be run in 'FULL_ANALYSIS' mode for comprehensive
  statistical analysis or 'SINGLE_RUN' mode for a detailed visual inspection.
- **Memory Efficient:** When generating PDF reports, figures are saved and closed
  sequentially to keep memory usage low, even for very long reports.
- **Robust Data Filtering:** Implements a multi-stage filtering pipeline to handle
  catastrophic outliers caused by geometric instability.
- **Sensitivity Analysis:** Systematically tests different levels of sensor noise
  and outlier filtering to find the optimal system configuration.

How to Use:
-----------
1. Set the parameters in the `CONFIG` class below.
2. To generate a PDF report, set `CONFIG.GENERATE_PDF_REPORT = True`.
3. Run the script. The PDF will be saved in the same directory.

"""

# =============================================================================
# LIBRARIES
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import pdist
import sys
from datetime import datetime
from matplotlib.backends.backend_pdf import PdfPages

# =============================================================================
# SIMULATION CONTROL & CONFIGURATION
# =============================================================================
class CONFIG:
    SIMULATION_MODE = 'FULL_ANALYSIS'
    GENERATE_PDF_REPORT = True
    PERCENTILE_LEVELS_TO_TEST = [15, 10, 5, 2, 1]
    NUM_ITERATIONS = 1000
    SENSOR_ERROR_LEVELS_DEG = np.arange(0.01, 0.21, 0.04)
    GRAVITY, SENSOR_BASELINE_DISTANCE = 9.8, 0.085
    TARGET_RANGE, TRAJECTORY_AZIMUTH_ANGLE = 10.0, 30.0
    LAUNCH_HEIGHT, INITIAL_SPEED = 1.7, 10.0
    TIME_STEP, MAX_SIMULATION_TIME = 0.001, 25.0
    FRAME_RATE, NUM_CAMERA_SAMPLES = 30, 10
    
    if SIMULATION_MODE == 'SINGLE_RUN':
        NUM_ITERATIONS = 1
        SENSOR_ERROR_LEVELS_DEG = np.array([0.1])
        PERCENTILE_LEVELS_TO_TEST = [10]

# =============================================================================
# SECTION 1: CORE CALCULATION FUNCTIONS
# =============================================================================

def calculate_launch_angle(initial_speed, gravity, target_range, launch_height, trajectory_choice='-'):
    """
    Calculates the required launch angle to hit a target at a given range and height.
    This function implements the general analytical solution for a projectile's
    launch angle, accounting for a difference in launch and landing height.

    The formula is derived from the trajectory equation y(x) and solves for theta:
    
      θ = arctan( (v² ± sqrt(v⁴ - g(g*x² + 2*y*v²))) / (g*x) )

    In our coordinate system, the launch point is the origin (0,0), so the target
    at horizontal distance 'R' and height difference '-h' corresponds to:
    x = target_range
    y = -launch_height

    Args:
        initial_speed (float): The scalar launch speed of the projectile (v).
        gravity (float): The acceleration due to gravity (g).
        target_range (float): The horizontal distance to the target (x).
        launch_height (float): The initial launch height (h).
        trajectory_choice (str): Chooses the high ('+') or low ('-') trajectory,
                                 corresponding to the ± in the formula.

    Returns:
        float: The required launch angle in degrees.
    """
    # Assign variables for clarity, matching the formula's terms
    v_sq = initial_speed**2
    v_quad = initial_speed**4
    
    # The "discriminant" is the term inside the square root. If it's negative,
    # the target is physically unreachable with the given initial speed.
    discriminant = v_quad - gravity * (gravity * target_range**2 - 2 * launch_height * v_sq)
    if discriminant < 0: 
        sys.exit("Error: Target is unreachable. The initial speed is not great enough.")
    
    sqrt_val = np.sqrt(discriminant)
    
    # The ± in the formula gives two possible solutions: a high, arcing trajectory
    # and a low, direct trajectory. We typically choose the faster, lower one.
    if trajectory_choice == '+':
        numerator = v_sq + sqrt_val
    else: # Default to the low trajectory
        numerator = v_sq - sqrt_val
        
    # The formula gives the tangent of the angle, so we use arctan to convert back.
    tan_theta = numerator / (gravity * target_range)
    
    # Convert the final angle from radians to degrees for readability.
    return np.degrees(np.arctan(tan_theta))


def calculate_angle_from_points_2d(target_point, sensor_point, other_sensor_point):
    """
    Calculates the angle at `sensor_point` in the triangle formed by three points.
    This function implements the Law of Cosines to find an internal angle of a 
    triangle given the coordinates of its three vertices.

    The Law of Cosines formula is:
    
      C = arccos( (a² + b² - c²) / (2ab) )
      
    Where, for a triangle with vertices P1, P2, P3:
    - The angle at P2 is being calculated.
    - 'a' is the distance between P1 and P2.
    - 'b' is the distance between P3 and P2.
    - 'c' is the distance between P1 and P3.

    Args:
        target_point (np.array): 2D coordinates of the projectile (P1).
        sensor_point (np.array): 2D coordinates of the sensor where the angle is measured (P2).
        other_sensor_point (np.array): 2D coordinates of the other sensor (P3).
        
    Returns:
        float: The calculated angle in degrees.
    """
    # Calculate the lengths of the triangle's sides.
    # pdist returns a 1-element array, so we index [0] to get a scalar value.
    side_a = pdist([target_point, sensor_point])[0]
    side_b = pdist([other_sensor_point, sensor_point])[0]
    side_c = pdist([target_point, other_sensor_point])[0]
    
    # A small epsilon prevents division by zero if two points are identical.
    epsilon = 1e-9
    
    # Directly implement the Law of Cosines formula.
    cos_angle = (side_a**2 + side_b**2 - side_c**2) / (2 * side_a * side_b + epsilon)
    
    # Clamp the value to the valid range [-1.0, 1.0] to prevent floating-point
    # precision errors from causing a crash in the arccos function.
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    return np.degrees(np.arccos(cos_angle))


def calculate_range_from_angles(baseline, angle_1_rad, angle_2_rad):
    """
    Calculates range from the midpoint using a non-standard triangulation formula.
    This function is a direct implementation of the provided mathematical model
    for determining the distance to a target from the midpoint of the sensor baseline.

    The formula is:
    
      R(d,α₁,α₂) = (d / 2sin(α₁+α₂)) * √[4(sin²α₁)(sin²α₂) + sin²(α₂-α₁)]
      
    Where:
    - 'd' is the sensor baseline.
    - 'α₁' and 'α₂' are the angles from the sensors.

    Args:
        baseline (float): The distance between the two sensors (d).
        angle_1_rad (np.array): Array of angles from sensor 1 in RADIANS (α₁).
        angle_2_rad (np.array): Array of angles from sensor 2 in RADIANS (α₂).
        
    Returns:
        np.array: An array of calculated ranges.
    """
    # Suppress warnings for division by zero, which is expected when lines of
    # sight are parallel (α₁ + α₂ ≈ π). This results in an `inf` value, which
    # is correctly handled later as an invalid measurement.
    with np.errstate(divide='ignore', invalid='ignore'):
        sum_of_angles = angle_1_rad + angle_2_rad
        
        # Implement the terms of the formula
        right_term = np.sin(angle_2_rad - angle_1_rad)**2
        left_term = 4 * np.sin(angle_1_rad)**2 * np.sin(angle_2_rad)**2
        sqrt_term = np.sqrt(left_term + right_term)
        amplitude = baseline / (2 * np.sin(sum_of_angles))
        
        return amplitude * sqrt_term


def remove_outliers_by_percentile(data, lower_percentile, upper_percentile):
    """
    Filters a dataset by removing values outside the specified percentiles.
    This is a simple but effective method to reject extreme outliers from
    a noisy dataset before performing a regression or other analysis.

    Args:
        data (np.array): The input data array.
        lower_percentile (int): The lower percentile bound (0-100).
        upper_percentile (int): The upper percentile bound (0-100).
        
    Returns:
        tuple: (filtered_data, kept_indices)
    """
    if len(data) == 0: return data, np.array([], dtype=int)
    
    # Calculate the value thresholds for the given percentiles.
    lower_bound = np.percentile(data, lower_percentile)
    upper_bound = np.percentile(data, upper_percentile)
    
    # Create a boolean mask to select only the data within the bounds.
    mask = (data >= lower_bound) & (data <= upper_bound)
    
    return data[mask], np.where(mask)[0]

# =============================================================================
# SECTION 2: PLOTTING & REPORTING FUNCTIONS
# =============================================================================

def apply_standard_plot_style(ax, title, xlabel, ylabel):
    """Applies a consistent, professional style to a Matplotlib plot axes."""
    ax.set_title(title, fontsize=14); ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12); ax.grid(True, linestyle='--', alpha=0.6)
    if ax.get_legend_handles_labels()[1]: ax.legend(fontsize=10)

def create_pdf_title_page(config):
    """Creates the main title page for the PDF report."""
    fig = plt.figure(figsize=(8.5, 11)); fig.clf()
    config_text = "Simulation Configuration:\n\n"
    config_text += f"Mode: {config.SIMULATION_MODE}\n"
    config_text += f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    config_text += "--- Key Parameters ---\n"
    if config.SIMULATION_MODE == 'FULL_ANALYSIS':
        config_text += f"Iterations per Run: {config.NUM_ITERATIONS}\n"
        config_text += f"Percentiles Tested: {config.PERCENTILE_LEVELS_TO_TEST}\n"
        config_text += f"Sensor Error Range: {config.SENSOR_ERROR_LEVELS_DEG[0]:.2f}° to {config.SENSOR_ERROR_LEVELS_DEG[-1]:.2f}°\n\n"
    else:
        config_text += f"Sensor Error: {config.SENSOR_ERROR_LEVELS_DEG[0]}°\n"
        config_text += f"Percentile Cutoff: {config.PERCENTILE_LEVELS_TO_TEST[0]}%\n\n"
    config_text += "--- Physical Setup ---\n"
    config_text += f"Initial Speed: {config.INITIAL_SPEED} m/s\n"
    config_text += f"Target Range: {config.TARGET_RANGE} m\n"
    config_text += f"Launch Height: {config.LAUNCH_HEIGHT} m\n"
    config_text += f"Sensor Baseline: {config.SENSOR_BASELINE_DISTANCE} m\n"
    fig.text(0.5, 0.95, "Simulation Analysis Report", ha='center', va='top', size=20, weight='bold')
    fig.text(0.1, 0.5, config_text, ha='left', va='center', size=11, fontfamily='monospace')
    return fig

def create_consolidated_summary_table(config, all_stat_data):
    """Creates a single page with one large table summarizing all results."""
    fig = plt.figure(figsize=(8.5, 11)); fig.clf()
    row_labels = [f"{err:.3f}" for err in config.SENSOR_ERROR_LEVELS_DEG]
    col_labels = [f"Filter ({p}%)" for p in config.PERCENTILE_LEVELS_TO_TEST]
    cell_text = []
    for error_deg in config.SENSOR_ERROR_LEVELS_DEG:
        row_data = []
        for percentile in config.PERCENTILE_LEVELS_TO_TEST:
            if percentile in all_stat_data and error_deg in all_stat_data[percentile]:
                stat_data = all_stat_data[percentile][error_deg]
                mean_gap, std_gap = np.mean(stat_data[:, 1]), np.std(stat_data[:, 1])
                row_data.append(f"Mean: {mean_gap:+.2f}\nSTD: {std_gap:.2f}")
            else:
                row_data.append("N/A")
        cell_text.append(row_data)
    if not cell_text: return None
    ax = plt.gca(); ax.get_xaxis().set_visible(False); ax.get_yaxis().set_visible(False); plt.box(on=None)
    table = plt.table(cellText=cell_text, rowLabels=row_labels, colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 2)
    plt.suptitle("Performance Summary: 'Hit-Time Gap' [s]", fontsize=16)
    plt.title("Rows: Sensor Error [deg], Columns: Percentile Filter Strength", fontsize=10)
    return fig

def create_separator_page(title):
    """Creates a simple separator page for the PDF report."""
    fig = plt.figure(figsize=(8.5, 11)); fig.clf()
    fig.text(0.5, 0.5, title, ha='center', va='center', size=24, weight='bold', color='gray', alpha=0.8)
    return fig

def generate_success_rate_plots(error_levels, all_results):
    """Generates two versions of the success rate plot: full and zoomed."""
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    for p, rates in all_results.items(): ax1.plot(error_levels, rates, '-o', markersize=5, label=f'Remove Top/Bottom {p}%')
    apply_standard_plot_style(ax1, 'System Success Rate vs. Sensor Noise (Full View)', 'Std Dev of Angle Error [degrees]', 'Success Rate [%]')
    ax1.set_ylim(bottom=70, top=101)
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    for p, rates in all_results.items(): ax2.plot(error_levels, rates, '-o', markersize=5, label=f'Remove Top/Bottom {p}%')
    apply_standard_plot_style(ax2, 'System Success Rate vs. Sensor Noise (Zoomed View)', 'Std Dev of Angle Error [degrees]', 'Success Rate [%]')
    ax2.set_ylim(bottom=90, top=101); ax2.set_xlim(0, 0.1)
    return [fig1, fig2]

def plot_final_histograms(stat_data, error_deg, percentile):
    """Generates the three final histograms for the statistical analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6)); title = f"Statistical Distributions (Error STD: {error_deg:.3f}°, Percentile Cutoff: {percentile}%)"
    fig.suptitle(title, fontsize=16); metrics = ['Measured Hit-Time', 'Hit-Time Gap', 'Estimated Slope (Speed)']
    for i, ax in enumerate(axes):
        data = stat_data[:, i]; mean, std = np.mean(data), np.std(data)
        ax.hist(data, bins=50, edgecolor='black', density=True, label=f'{metrics[i]} Data')
        xmin, xmax = ax.get_xlim(); x_fit = np.linspace(xmin, xmax, 100); p_fit = stats.norm.pdf(x_fit, mean, std)
        ax.plot(x_fit, p_fit, 'r-', linewidth=2, label='Gaussian Fit')
        stats_text = f'Mean: {mean:.2f}\nSTD: {std:.2f}'; ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=12, va='top', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))
        apply_standard_plot_style(ax, f'Distribution of {metrics[i]}', '', 'Density')
    plt.tight_layout(rect=[0, 0, 1, 0.95]); return fig

def plot_projectile_trajectory_3d(time, x, y, z):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8)); fig.suptitle("Projectile Trajectory Components vs. Time", fontsize=16)
    axes[0].plot(time, x, c='r', label='X position'); apply_standard_plot_style(axes[0], '', '', 'X [m]')
    axes[1].plot(time, y, c='g', label='Y position'); apply_standard_plot_style(axes[1], '', '', 'Y [m]')
    axes[2].plot(time, z, c='b', label='Z position (Height)'); apply_standard_plot_style(axes[2], '', 'Time [s]', 'Z [m]')
    plt.tight_layout(rect=[0, 0, 1, 0.96]); return fig
def plot_observed_angles(time, a1_true, a2_true, a1_measured=None, a2_measured=None):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7)); fig.suptitle("Observed Sensor Angles vs. Time", fontsize=16)
    axes[0].plot(time, a1_true, c='dodgerblue', label='True Angle 1'); 
    if a1_measured is not None: axes[0].plot(time, a1_measured, c='orangered', linestyle='--', alpha=0.7, label='Measured Angle 1')
    apply_standard_plot_style(axes[0], 'Sensor 1', '', 'Angle [deg]')
    axes[1].plot(time, a2_true, c='dodgerblue', label='True Angle 2'); 
    if a2_measured is not None: axes[1].plot(time, a2_measured, c='orangered', linestyle='--', alpha=0.7, label='Measured Angle 2')
    apply_standard_plot_style(axes[1], 'Sensor 2', 'Time [s]', 'Angle [deg]')
    plt.tight_layout(rect=[0, 0, 1, 0.96]); return fig
def plot_range_comparison(t_true, r_true, t_filt, r_filt, t_cap, r_cap):
    fig, ax = plt.subplots(figsize=(12, 8)); ax.plot(t_filt, r_filt, c='orangered', alpha=0.8, label='Measured Range (Filtered)'); ax.plot(t_true, r_true, c='black', linestyle='--', linewidth=2, label='Analytical (True) Range'); ax.scatter(t_cap, r_cap, c='dodgerblue', marker='o', s=80, edgecolors='black', zorder=5, label='Simulated Camera Captures'); apply_standard_plot_style(ax, 'Range Comparison', 'Time [s]', 'Range from Midpoint [m]'); ax.set_xlim(0, max(t_true) * 1.1 if len(t_true) > 0 else 1); ax.set_ylim(0, max(r_true) * 1.1 if len(r_true) > 0 else 1); plt.tight_layout(); return fig
def plot_trajectory_fit(t_cap, r_cap, reg_params):
    fig, ax = plt.subplots(figsize=(10, 7)); fit_time = np.array([0, t_cap.max() * 1.1]); fit_line = reg_params.intercept + reg_params.slope * fit_time; ax.plot(t_cap, r_cap, 'o', color='dodgerblue', markersize=8, label='Captured Data Points'); ax.plot(fit_time, fit_line, '--r', label='Linear Regression Fit'); stats_text = f'R-squared: {reg_params.rvalue**2:.4f}\nSlope: {reg_params.slope:.2f} m/s'; ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=12, va='top', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5)); apply_standard_plot_style(ax, 'Trajectory Estimation', 'Time [s]', 'Measured Range [m]'); plt.tight_layout(); return fig

# =============================================================================
# SECTION 3: MAIN SIMULATION LOGIC
# =============================================================================

def run_simulation_iteration(true_data, noise_std_dev_rad, percentile_cutoff):
    """
    Runs a single iteration of the noisy measurement and fitting process.
    This function represents one complete "event" in the Monte Carlo simulation.
    It simulates sensor noise, calculates a measured trajectory, filters it,
    and attempts to estimate the projectile's path.

    Args:
        true_data (dict): A dictionary containing the ground-truth trajectory data.
        noise_std_dev_rad (float): The standard deviation of the sensor noise in radians.
        percentile_cutoff (int): The percentile value for outlier rejection.

    Returns:
        dict: A dictionary containing the results of the iteration, including a
              'success' flag and all relevant data for analysis and plotting.
    """
    # --- Step A: Unpack ground-truth data ---
    time_axis, range_a, alpha_1_true_rad, alpha_2_true_rad = \
        true_data['time_axis'], true_data['range_2d_analytical'], true_data['alpha_1_true_rad'], true_data['alpha_2_true_rad']
    
    # --- Step B: Simulate noisy sensor measurements ---
    # We model sensor error by adding random noise drawn from a normal (Gaussian)
    # distribution with a mean of 0 and a configurable standard deviation.
    rng = np.random.default_rng()
    error_1 = rng.normal(0, noise_std_dev_rad, len(alpha_1_true_rad))
    error_2 = rng.normal(0, noise_std_dev_rad, len(alpha_2_true_rad))
    alpha_1_measured_rad = alpha_1_true_rad + error_1
    alpha_2_measured_rad = alpha_2_true_rad + error_2
    
    # --- Step C: Calculate the measured range from the noisy angles ---
    range_m = calculate_range_from_angles(CONFIG.SENSOR_BASELINE_DISTANCE, alpha_1_measured_rad, alpha_2_measured_rad)

    # --- Step D: Robust Data Filtering Pipeline ---
    # This multi-stage process is critical for handling the catastrophic errors
    # that occur when the triangulation geometry is unstable.
    
    # 1. Remove non-finite values (inf, NaN) that result from division by zero.
    finite_mask = np.isfinite(range_m)
    range_m_clean, range_a_clean, time_clean = range_m[finite_mask], range_a[finite_mask], time_axis[finite_mask]
    
    # 2. Remove cases where the analytical range is near zero to prevent division-by-zero
    #    errors when calculating the normalized error in the next step.
    non_zero_mask = range_a_clean > 1e-6
    range_m_clean, range_a_clean, time_clean = range_m_clean[non_zero_mask], range_a_clean[non_zero_mask], time_clean[non_zero_mask]
    
    # 3. Filter by percentile on the normalized error to remove statistical outliers.
    if len(range_m_clean) > CONFIG.NUM_CAMERA_SAMPLES:
        normalized_error = (range_m_clean - range_a_clean) / range_a_clean
        _, kept_indices = remove_outliers_by_percentile(normalized_error, percentile_cutoff, 100 - percentile_cutoff)
        range_m_filtered, time_filtered = range_m_clean[kept_indices], time_clean[kept_indices]
        
        # --- Step E: Simulate Camera Captures ---
        # We sample the filtered data at a fixed frame rate to simulate a real camera.
        frame_step = int(1 / (CONFIG.FRAME_RATE * CONFIG.TIME_STEP))
        capture_indices = np.arange(0, len(range_m_filtered), frame_step)[:CONFIG.NUM_CAMERA_SAMPLES]
        time_captures, range_captures = time_filtered[capture_indices], range_m_filtered[capture_indices]

        # --- Step F: Attempt Trajectory Fit ---
        # We need at least two valid capture points to fit a line.
        if len(time_captures) > 1:
            # If successful, return all data needed for analysis and plotting.
            return {"success": True, "regression_params": stats.linregress(time_captures, range_captures),
                    "alpha_1_measured_rad": alpha_1_measured_rad, "alpha_2_measured_rad": alpha_2_measured_rad,
                    "time_filtered": time_filtered, "range_filtered": range_m_filtered,
                    "time_captures": time_captures, "range_captures": range_captures}
            
    # If any stage of the filtering or sampling fails to produce enough data,
    # this iteration is considered a failure.
    return {"success": False}

def setup_and_run_true_trajectory():
    """
    Calculates launch parameters and simulates the perfect, noiseless trajectory.
    This function runs once at the beginning of the simulation to establish the
    "ground truth" that all noisy iterations will be compared against.
    
    Returns:
        dict: A dictionary containing all ground-truth data (time axis,
              positions, ranges, and ideal sensor angles).
    """
    # --- Step 1: Calculate the optimal launch angle for the given target ---
    print("\nSTEP 1 & 2: Calculating Launch Parameters and Simulating True Trajectory...")
    launch_angle_deg = calculate_launch_angle(CONFIG.INITIAL_SPEED, CONFIG.GRAVITY, CONFIG.TARGET_RANGE, CONFIG.LAUNCH_HEIGHT)
    print(f"  > Optimal Launch Angle (Theta): {launch_angle_deg:.2f} degrees")
    
    # --- Step 2: Resolve the initial velocity into X, Y, and Z components ---
    azimuth_rad, launch_angle_rad = np.radians(CONFIG.TRAJECTORY_AZIMUTH_ANGLE), np.radians(launch_angle_deg)
    v_z = CONFIG.INITIAL_SPEED * np.sin(launch_angle_rad)
    v_xy_plane = CONFIG.INITIAL_SPEED * np.cos(launch_angle_rad)
    v_x, v_y = v_xy_plane * np.sin(azimuth_rad), -v_xy_plane * np.cos(azimuth_rad)
    initial_position = np.array([-CONFIG.TARGET_RANGE * np.sin(azimuth_rad), CONFIG.TARGET_RANGE * np.cos(azimuth_rad), CONFIG.LAUNCH_HEIGHT])
    
    # --- Step 3: Simulate the 3D path using Euler's method for numerical integration ---
    position, velocity = initial_position.copy(), np.array([v_x, v_y, v_z])
    true_trajectory = []
    while position[2] > 0 and position[1] >= 0: # Stop if it hits the ground or passes the target plane
        true_trajectory.append(position.copy())
        velocity[2] -= CONFIG.GRAVITY * CONFIG.TIME_STEP
        position += velocity * CONFIG.TIME_STEP
    true_trajectory = np.array(true_trajectory)
    time_axis = CONFIG.TIME_STEP * np.arange(len(true_trajectory))
    
    # --- Step 4: Calculate the ideal, noiseless sensor angles for the true path ---
    print("STEP 3: Simulating Ideal (Noiseless) Sensor Observations...")
    s1_pos, s2_pos = np.array([-CONFIG.SENSOR_BASELINE_DISTANCE / 2, 0]), np.array([CONFIG.SENSOR_BASELINE_DISTANCE / 2, 0])
    angles_true_deg = np.array([[calculate_angle_from_points_2d(p[:2], s1_pos, s2_pos), 
                                 calculate_angle_from_points_2d(p[:2], s2_pos, s1_pos)] for p in true_trajectory])
    
    # --- Step 5: Package and return all ground-truth data ---
    return {
        "time_axis": time_axis, "x_pos": true_trajectory[:, 0], "y_pos": true_trajectory[:, 1], "z_pos": true_trajectory[:, 2],
        "range_2d_analytical": np.sqrt(true_trajectory[:, 0]**2 + true_trajectory[:, 1]**2),
        "alpha_1_true_deg": angles_true_deg[:, 0], "alpha_2_true_deg": angles_true_deg[:, 1],
        "alpha_1_true_rad": np.radians(angles_true_deg[:, 0]), "alpha_2_true_rad": np.radians(angles_true_deg[:, 1]),
        "v_xy_plane": v_xy_plane
    }

def main():
    """Main function to orchestrate the simulation, analysis, and reporting."""
    # This is the main controller of the script. It uses the settings from the
    # CONFIG class to decide which simulation mode to run and how to present the results.
    
    print(f"--- Starting Simulation in {CONFIG.SIMULATION_MODE} mode ---")
    if CONFIG.SIMULATION_MODE == 'FULL_ANALYSIS': 
        print(f"  > Iterations: {CONFIG.NUM_ITERATIONS}, Percentiles: {CONFIG.PERCENTILE_LEVELS_TO_TEST}")
    else: 
        print(f"  > Sensor Error: {CONFIG.SENSOR_ERROR_LEVELS_DEG[0]}°, Percentile Cutoff: {CONFIG.PERCENTILE_LEVELS_TO_TEST[0]}%")
    
    # First, we establish the ground truth by running one perfect simulation.
    true_data = setup_and_run_true_trajectory()
    
    print(f"\nSTEP 4: Starting Monte Carlo simulation...")
    
    # --- SINGLE_RUN Mode Logic ---
    if CONFIG.SIMULATION_MODE == 'SINGLE_RUN':
        # This mode is designed for a quick, detailed look at a single simulation event.
        # It will retry until it finds a run with enough valid data to create a fit.
        max_attempts, attempt, single_run_data = 100, 0, None
        while attempt < max_attempts:
            result = run_simulation_iteration(true_data, np.radians(CONFIG.SENSOR_ERROR_LEVELS_DEG[0]), CONFIG.PERCENTILE_LEVELS_TO_TEST[0])
            if result["success"]:
                print(f"  > Successful fit found on attempt {attempt + 1}."); single_run_data = result; break
            attempt += 1
        
        print("\nSTEP 5 & 6: Generating Plots and Handling Final Output...")
        figures_to_report = []
        if single_run_data:
            figures_to_report.extend([
                plot_projectile_trajectory_3d(true_data['time_axis'], true_data['x_pos'], true_data['y_pos'], true_data['z_pos']),
                plot_observed_angles(true_data['time_axis'], true_data['alpha_1_true_deg'], true_data['alpha_2_true_deg'], np.degrees(single_run_data["alpha_1_measured_rad"]), np.degrees(single_run_data["alpha_2_measured_rad"])),
                plot_range_comparison(true_data['time_axis'], true_data['range_2d_analytical'], single_run_data["time_filtered"], single_run_data["range_filtered"], single_run_data["time_captures"], single_run_data["range_captures"]),
                plot_trajectory_fit(single_run_data["time_captures"], single_run_data["range_captures"], single_run_data["regression_params"])
            ])
            if CONFIG.GENERATE_PDF_REPORT:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S"); filename = f"Simulation_Report_{timestamp}.pdf"
                with PdfPages(filename) as pdf:
                    pdf.savefig(create_pdf_title_page(CONFIG)); plt.close()
                    for fig in figures_to_report: pdf.savefig(fig); plt.close(fig)
                print(f"  > Report successfully saved as: {filename}")
            else:
                plt.show()
        else: 
            print("  > WARNING: Could not achieve a successful fit. No plots generated.")

    # --- FULL_ANALYSIS Mode Logic ---
    else: 
        all_success_rates, all_stat_data, example_run_data = {}, {}, {}
        for percentile in CONFIG.PERCENTILE_LEVELS_TO_TEST:
            print(f"\n--- Analyzing with {percentile}% Percentile Cutoff ---")
            success_rates_per_error, last_run_for_percentile = [], None
            for error_deg in CONFIG.SENSOR_ERROR_LEVELS_DEG:
                print(f"  > Testing Angle Error STD = {error_deg:.3f} degrees...")
                statistical_results = []
                for _ in range(CONFIG.NUM_ITERATIONS):
                    result = run_simulation_iteration(true_data, np.radians(error_deg), percentile)
                    if result["success"]:
                        analytical_hit_time = CONFIG.TARGET_RANGE / true_data['v_xy_plane']
                        measured_hit_time = np.abs(CONFIG.TARGET_RANGE / result["regression_params"].slope)
                        hit_time_gap = measured_hit_time - analytical_hit_time
                        statistical_results.append([measured_hit_time, hit_time_gap, result["regression_params"].slope])
                        last_run_for_percentile = result
                if statistical_results:
                    stat_data = np.array(statistical_results)
                    if percentile not in all_stat_data: all_stat_data[percentile] = {}
                    all_stat_data[percentile][error_deg] = stat_data
                    success_mask = np.abs(stat_data[:, 1]) <= 0.75
                    success_prob = 100 * np.sum(success_mask) / len(stat_data)
                    success_rates_per_error.append(success_prob)
                else: success_rates_per_error.append(0)
            all_success_rates[percentile] = success_rates_per_error
            if last_run_for_percentile: example_run_data[percentile] = last_run_for_percentile
        
        print("\nSTEP 5 & 6: Generating Plots and Handling Final Output...")
        if CONFIG.GENERATE_PDF_REPORT:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S"); filename = f"Simulation_Report_{timestamp}.pdf"
            print(f"  > Generating PDF report: {filename}. This may take a moment...")
            with PdfPages(filename) as pdf:
                pdf.savefig(create_pdf_title_page(CONFIG)); plt.close()
                pdf.savefig(create_consolidated_summary_table(CONFIG, all_stat_data)); plt.close()
                pdf.savefig(plot_projectile_trajectory_3d(true_data['time_axis'], true_data['x_pos'], true_data['y_pos'], true_data['z_pos'])); plt.close()
                pdf.savefig(plot_observed_angles(true_data['time_axis'], true_data['alpha_1_true_deg'], true_data['alpha_2_true_deg'])); plt.close()
                success_plots = generate_success_rate_plots(CONFIG.SENSOR_ERROR_LEVELS_DEG, all_success_rates)
                for fig in success_plots: pdf.savefig(fig); plt.close(fig)
                for percentile in CONFIG.PERCENTILE_LEVELS_TO_TEST:
                    pdf.savefig(create_separator_page(f"Detailed Analysis for {percentile}% Filter")); plt.close()
                    if percentile in example_run_data:
                        run_data = example_run_data[percentile]
                        pdf.savefig(plot_range_comparison(true_data['time_axis'], true_data['range_2d_analytical'], run_data["time_filtered"], run_data["range_filtered"], run_data["time_captures"], run_data["range_captures"])); plt.close()
                    if percentile in all_stat_data:
                        for error_deg, stat_data in all_stat_data[percentile].items():
                            pdf.savefig(plot_final_histograms(stat_data, error_deg, percentile)); plt.close()
            print(f"  > Report successfully saved.")
        else:
            if all_success_rates:
                generate_success_rate_plots(CONFIG.SENSOR_ERROR_LEVELS_DEG, all_success_rates)
                last_p, last_e = CONFIG.PERCENTILE_LEVELS_TO_TEST[-1], CONFIG.SENSOR_ERROR_LEVELS_DEG[-1]
                if last_p in all_stat_data and last_e in all_stat_data[last_p]:
                    plot_final_histograms(all_stat_data[last_p][last_e], last_e, last_p)
            plt.show()

    print("\n--- Simulation complete. ---")

if __name__ == "__main__":
    main()