# scripts/01_generate_synthetic_data.py
# scripts/generate_synthetic_data.py

import pybamm
import pandas as pd
import os
import sys
import numpy as np
from pathlib import Path

def setup_model():
    """
    Sets up the base PyBaMM model and default parameters.
    Using SPM - the simplest and most stable model.
    """
    model = pybamm.lithium_ion.SPM()
    params = model.default_parameter_values.copy()
    return model, params

def check_solution(solution):
    """
    Checks if a simulation was successful.
    """
    if solution is None:
        print(f"FATAL: Solution is None", file=sys.stderr)
        return False
        
    if hasattr(solution, 'termination') and "solver failed" in solution.termination.lower():
        print(f"ERROR: Solver failed. Reason: {solution.termination}", file=sys.stderr)
        return False
        
    return True

def run_simulation(model, parameter_values, experiment, npts=500):
    """A robust wrapper for running a PyBaMM simulation and extracting data."""
    solver = pybamm.CasadiSolver(mode="safe")
    
    sim = pybamm.Simulation(
        model, 
        experiment=experiment, 
        parameter_values=parameter_values, 
        solver=solver
    )
    
    try:
        # Use npts parameter to control output resolution
        solution = sim.solve(npts=npts)
    except Exception as e:
        print(f"ERROR: An exception occurred during simulation: {e}", file=sys.stderr)
        return []

    if not check_solution(solution):
        return []

    # Extract data - return list of dataframes (one per cycle)
    try:
        cycle_dataframes = []
        
        # Loop through all cycles in the solution
        for cycle_num, cycle_solution in enumerate(solution.cycles, start=1):
            # Get data for this cycle and flatten to 1D
            time = np.ravel(cycle_solution["Time [s]"].data)
            voltage = np.ravel(cycle_solution["Terminal voltage [V]"].data)
            current = np.ravel(cycle_solution["Current [A]"].data)
            temperature = np.ravel(cycle_solution["Cell temperature [C]"].data)
            
            # Find the minimum length to ensure all arrays match
            min_len = min(len(time), len(voltage), len(current), len(temperature))
            
            # Truncate all arrays to the same length
            time = time[:min_len]
            voltage = voltage[:min_len]
            current = current[:min_len]
            temperature = temperature[:min_len]
            
            # Create dataframe for this cycle
            cycle_df = pd.DataFrame({
                'Time[s]': time,
                'Voltage[V]': voltage,
                'Current[A]': current,
                'Temperature[C]': temperature,
                'Cycle_Number': cycle_num,
            })
            cycle_dataframes.append(cycle_df)
        
        if not cycle_dataframes:
            print(f"FATAL: No cycle data extracted", file=sys.stderr)
            return []
        
        total_points = sum(len(df) for df in cycle_dataframes)
        print(f"Successfully extracted {total_points:,} data points from {len(cycle_dataframes)} cycles")
            
        return cycle_dataframes
        
    except Exception as e:
        print(f"ERROR: Failed to extract data from solution: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return []

def save_individual_cycles(cycle_dataframes, label, output_dir, cycle_offset=0):
    """
    Save each cycle as an individual CSV file.
    
    Args:
        cycle_dataframes: List of DataFrames, one per cycle
        label: Label for this data (0 or 1)
        output_dir: Directory to save CSV files
        cycle_offset: Offset for cycle numbering to ensure uniqueness
    
    Returns:
        Number of cycles saved
    """
    saved_count = 0
    for i, cycle_df in enumerate(cycle_dataframes):
        # Skip the first cycle (conditioning)
        if i == 0:
            continue
            
        # Calculate global cycle number
        global_cycle_num = cycle_offset + i
        
        # Add label column
        cycle_df['Label'] = label
        cycle_df['Cycle_Number'] = global_cycle_num
        
        # Save to individual CSV
        filename = f"cycle_{global_cycle_num:06d}.csv"
        filepath = Path(output_dir) / filename
        cycle_df.to_csv(filepath, index=False)
        saved_count += 1
    
    return saved_count

def generate_data_with_conditioning(model, params, num_cycles, label, output_dir, cycle_offset):
    """
    Generates data and saves each cycle individually.
    """
    cycle_steps = [
        "Discharge at C/10 until 2.5 V",
        "Rest for 1 hour",
        "Charge at C/10 until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 1 hour",
    ]
    
    # Create experiment with explicit period
    experiment = pybamm.Experiment(
        cycle_steps * (num_cycles + 1),
        period=f"{24 * (num_cycles + 1)} hours"
    )
    
    # Use higher resolution: 500 points per step
    cycle_dataframes = run_simulation(model, params, experiment, npts=500)
    
    if not cycle_dataframes:
        return 0
    
    # Save individual cycles
    saved_count = save_individual_cycles(cycle_dataframes, label, output_dir, cycle_offset)
    return saved_count

def generate_critical_data(model, params, label, output_dir, cycle_offset):
    """Generate critical/abnormal data with high C-rate discharge."""
    print("Simulating: Critical/Abnormal Scenario")
    critical_params = params.copy()
    critical_params["Total heat transfer coefficient [W.m-2.K-1]"] = 1
    
    experiment = pybamm.Experiment(
        [
            "Discharge at C/10 until 2.5 V",
            "Rest for 30 minutes",
            "Charge at C/10 until 4.2 V",
            "Hold at 4.2 V until C/100",
            "Rest for 10 minutes",
            "Discharge at 3C until 2.5 V"
        ],
        period="48 hours"
    )
    
    solver = pybamm.CasadiSolver(mode="safe")
    sim = pybamm.Simulation(model, experiment=experiment, parameter_values=critical_params, solver=solver)
    
    try:
        # Very high resolution for critical events to capture rapid changes
        solution = sim.solve(npts=1000)
    except Exception as e:
        print(f"ERROR: An exception occurred during simulation: {e}", file=sys.stderr)
        return 0

    if not check_solution(solution):
        return 0

    try:
        cycle_dataframes = []
        
        # Loop through all cycles
        for cycle_num, cycle_solution in enumerate(solution.cycles, start=1):
            time = np.ravel(cycle_solution["Time [s]"].data)
            voltage = np.ravel(cycle_solution["Terminal voltage [V]"].data)
            current = np.ravel(cycle_solution["Current [A]"].data)
            temperature = np.ravel(cycle_solution["Cell temperature [C]"].data)
            
            # Find the minimum length
            min_len = min(len(time), len(voltage), len(current), len(temperature))
            
            # Truncate all arrays to the same length
            time = time[:min_len]
            voltage = voltage[:min_len]
            current = current[:min_len]
            temperature = temperature[:min_len]
            
            cycle_df = pd.DataFrame({
                'Time[s]': time,
                'Voltage[V]': voltage,
                'Current[A]': current,
                'Temperature[C]': temperature,
                'Cycle_Number': cycle_num,
            })
            cycle_dataframes.append(cycle_df)
        
        if not cycle_dataframes:
            print(f"FATAL: No critical cycle data extracted", file=sys.stderr)
            return 0
        
        total_points = sum(len(df) for df in cycle_dataframes)
        print(f"Successfully extracted {total_points:,} critical data points")
        
        # Save individual cycles
        saved_count = save_individual_cycles(cycle_dataframes, label, output_dir, cycle_offset)
        return saved_count
        
    except Exception as e:
        print(f"ERROR: Failed to extract critical data: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 0

def main():
    output_dir = Path("data/raw/pybamm_cycles")
    
    # Create output directory
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        print(f"Created directory: {output_dir}")
    else:
        print(f"Using existing directory: {output_dir}")
    
    base_model, base_params = setup_model()
    
    # Track statistics
    total_normal_cycles = 0
    total_abnormal_cycles = 0
    current_cycle_offset = 0
    
    print("="*60)
    print("GENERATING NORMAL DATA (Target: 10,000 cycles)")
    print("="*60)
    
    # Generate normal data in batches to reach ~10,000 cycles
    num_normal_batches = 90  # 90 batches × ~340 cycles ≈ 30,600 cycles
    for batch in range(num_normal_batches):
        print(f"\nNormal Batch {batch+1}/{num_normal_batches}")
        saved = generate_data_with_conditioning(
            base_model, base_params, num_cycles=20, label=0, 
            output_dir=output_dir, cycle_offset=current_cycle_offset
        )
        total_normal_cycles += saved
        current_cycle_offset += 450  # Increment offset for next batch
        print(f"  Saved {saved} cycles (Total normal: {total_normal_cycles})")
    
    print("\n" + "="*60)
    print("GENERATING ABNORMAL DATA (Target: 10,000 cycles)")
    print("="*60)
    
    # Generate abnormal data: mix of fault conditions and critical scenarios
    # Split: 80% fault (SEI growth), 20% critical (thermal/short circuit)
    num_fault_batches = 90  # 90 batches × ~340 cycles ≈ 30,600 cycles
    num_critical_batches = 800  # 800 batches × ~6 cycles ≈ 4,800 cycles
    
    # Fault data (accelerated degradation - Label 1)
    for batch in range(num_fault_batches):
        print(f"\nFault Batch {batch+1}/{num_fault_batches}")
        fault_params = base_params.copy()
        # Vary the SEI growth rate for diversity
        fault_params["SEI kinetic rate constant [m.s-1]"] *= (3 + 2 * np.random.rand())
        saved = generate_data_with_conditioning(
            base_model, fault_params, num_cycles=20, label=1,
            output_dir=output_dir, cycle_offset=current_cycle_offset
        )
        total_abnormal_cycles += saved
        current_cycle_offset += 450
        print(f"  Saved {saved} cycles (Total abnormal: {total_abnormal_cycles})")
    
    # Critical data (thermal runaway scenarios - Label 1)
    for batch in range(num_critical_batches):
        if batch % 20 == 0:
            print(f"\nCritical Batch {batch+1}/{num_critical_batches}")
        saved = generate_critical_data(
            base_model, base_params, label=1,
            output_dir=output_dir, cycle_offset=current_cycle_offset
        )
        total_abnormal_cycles += saved
        current_cycle_offset += 10
        if batch % 20 == 0:
            print(f"  Total abnormal cycles so far: {total_abnormal_cycles}")
    
    # Generate summary statistics
    print("\n" + "="*60)
    print("GENERATING SUMMARY STATISTICS")
    print("="*60)
    
    # Count files and calculate total rows
    csv_files = list(output_dir.glob("cycle_*.csv"))
    total_files = len(csv_files)
    
    print(f"\nCounting data points from {total_files} CSV files...")
    total_rows = 0
    normal_rows = 0
    abnormal_rows = 0
    
    for i, csv_file in enumerate(csv_files):
        if i % 1000 == 0:
            print(f"  Processing file {i+1}/{total_files}...")
        df = pd.read_csv(csv_file)
        total_rows += len(df)
        if df['Label'].iloc[0] == 0:
            normal_rows += len(df)
        else:
            abnormal_rows += len(df)
    
    print(f"\n{'='*60}")
    print(f"DATA GENERATION COMPLETE!")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}")
    print(f"Total CSV files: {total_files:,}")
    print(f"\nCycle distribution:")
    print(f"  Normal (Label 0): {total_normal_cycles:,} cycles")
    print(f"  Abnormal (Label 1): {total_abnormal_cycles:,} cycles")
    print(f"  Total: {total_normal_cycles + total_abnormal_cycles:,} cycles")
    print(f"\nRow distribution:")
    print(f"  Normal (Label 0): {normal_rows:,} rows ({normal_rows/total_rows*100:.1f}%)")
    print(f"  Abnormal (Label 1): {abnormal_rows:,} rows ({abnormal_rows/total_rows*100:.1f}%)")
    print(f"  Total: {total_rows:,} rows")
    
    # Calculate estimated training samples
    window_size = 100
    estimated_samples = total_rows - (total_files * (window_size - 1))
    print(f"\nEstimated training samples (window size {window_size}): ~{estimated_samples:,}")
    
    print(f"\n✓ All cycles saved as individual CSV files!")

if __name__ == "__main__":
    main()