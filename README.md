# Projectile Triangulation and Interception Simulator

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A comprehensive Monte Carlo simulation built with Python to analyze the accuracy and robustness of a 2D triangulation system for predicting the trajectory and interception time of a projectile.

This project combines analytical physics formulas with statistical analysis to evaluate system performance under noisy, real-world conditions, culminating in automated PDF report generation for in-depth analysis.

![Success Rate Comparison](https://i.imgur.com/your_success_rate_plot_url.png)
*(Example output: Comparing the success rate of different outlier rejection filters)*

---

## Overview

This simulation models a complete end-to-end system for projectile tracking. It addresses a classic engineering problem: how does random sensor error affect the ability to predict the path of a moving object? The project explores the relationship between sensor noise, geometric instability in triangulation, and the effectiveness of different data filtering techniques.

The core of the analysis involves a Monte Carlo simulation that runs thousands of iterations to produce statistically significant results, which are then compiled into a detailed, multi-page PDF report.

## Key Features

-   **Dual Simulation Modes:**
    -   `FULL_ANALYSIS`: For comprehensive statistical runs over a range of sensor noise and filter settings.
    -   `SINGLE_RUN`: For a detailed visual inspection of a single projectile flight and measurement event.
-   **End-to-End Physical Modeling:**
    -   Calculates the optimal launch angle based on target range and height.
    -   Simulates the projectile's true 3D path using a step-by-step Euler method.
    -   Models the ideal angles observed by two sensors and injects realistic Gaussian noise.
-   **Advanced Data Filtering & Analysis:**
    -   Implements a robust pipeline to filter out `inf`/`NaN` values and remove statistical outliers using a configurable percentile-based method.
    -   Performs linear regression on simulated camera captures to estimate the projectile's trajectory and predict the "hit time."
-   **Automated PDF Report Generation:**
    -   Generates a professional, multi-page PDF report summarizing the entire simulation run.
    -   Includes a title page with all configuration parameters, a consolidated performance summary table, and all generated plots for easy sharing and analysis.

---

## How to Use

### 1. Installation

First, clone the repository and navigate into the project directory. It is highly recommended to use a virtual environment.

```bash
git clone https://github.com/YourUsername/Projectile-Interception-Simulator.git
cd Projectile-Interception-Simulator

# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

# Install the required libraries
pip install -r requirements.txt
```

### 2. Configuration

All simulation parameters can be easily adjusted in the `CONFIG` class at the top of the `Projectile_Triangulation_Simulation.py` script.

**Key Inputs to Configure:**

-   `SIMULATION_MODE`: Switch between `'FULL_ANALYSIS'` and `'SINGLE_RUN'`.
-   `GENERATE_PDF_REPORT`: Set to `True` to save a PDF report or `False` to display plots on screen.
-   `PERCENTILE_LEVELS_TO_TEST`: A list of filter strengths to test (e.g., `[15, 10, 5, 2, 1]`).
-   `NUM_ITERATIONS`: The number of Monte Carlo iterations to run for each data point (e.g., `10000`).
-   `SENSOR_ERROR_LEVELS_DEG`: The range of sensor noise levels to test (e.g., `np.arange(0.01, 0.21, 0.02)`).

### 3. Running the Simulation

Simply execute the Python script from your terminal:

```bash
python Projectile_Triangulation_Simulation.py
```

The script will print its progress to the console. Upon completion, it will either display the plots on screen or save a timestamped PDF report in the project's root directory.

---

## Future Work

This project provides a robust framework for simulation and analysis. The next logical step is to enhance its usability by developing a graphical user interface (GUI).

-   **Ongoing Task: GUI Development:**
    -   Build a GUI using a framework like **Tkinter**, **PyQt**, or **Dear PyGui**.
    -   The GUI will allow users to intuitively set all `CONFIG` parameters (simulation mode, physical constants, iteration counts, etc.) without editing the script.
    -   It will include options to select which plots to include in the final PDF report, allowing for customized document generation.
    -   A "Run Simulation" button will trigger the backend script, and a progress bar will provide real-time feedback.

This will transition the project from a powerful script for engineers into an accessible tool for a broader audience.

## License

This project is licensed under the Unlicense. See the LICENSE file for details.