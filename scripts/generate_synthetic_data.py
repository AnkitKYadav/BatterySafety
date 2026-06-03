# scripts/generate_synthetic_data.py

import pybamm
import pandas as pd
import os
import sys
import numpy as np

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
        return pd.DataFrame()

    if not check_solution(solution):
        return pd.DataFrame()

    # Extract data - need to get all cycles
    try:
        all_data = []
        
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
            all_data.append(cycle_df)
        
        if not all_data:
            print(f"FATAL: No cycle data extracted", file=sys.stderr)
            return pd.DataFrame()
        
        df = pd.concat(all_data, ignore_index=True)
        
        if len(df) < 10:
            print(f"FATAL: Simulation produced only {len(df)} data points", file=sys.stderr)
            return pd.DataFrame()
        
        print(f"Successfully extracted {len(df):,} data points from {len(all_data)} cycles")
            
        return df
        
    except Exception as e:
        print(f"ERROR: Failed to extract data from solution: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def generate_data_with_conditioning(model, params, num_cycles, label):
    """
    Generates data with explicit time periods set.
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
    df = run_simulation(model, params, experiment, npts=500)
    
    if not df.empty:
        # Discard first cycle as conditioning
        df = df[df['Cycle_Number'] > 1].copy()
        df['Cycle_Number'] = df['Cycle_Number'] - 1
        df['Label'] = label
        
    return df

def generate_critical_data(model, params, label):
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
        return pd.DataFrame()

    if not check_solution(solution):
        return pd.DataFrame()

    try:
        all_data = []
        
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
            all_data.append(cycle_df)
        
        if not all_data:
            print(f"FATAL: No critical cycle data extracted", file=sys.stderr)
            return pd.DataFrame()
        
        df = pd.concat(all_data, ignore_index=True)
        
        if len(df) < 10:
            print(f"FATAL: Critical simulation produced only {len(df)} data points", file=sys.stderr)
            return pd.DataFrame()
        
        print(f"Successfully extracted {len(df):,} critical data points")
        df['Label'] = label
        return df
        
    except Exception as e:
        print(f"ERROR: Failed to extract critical data: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def main():
    output_dir = "data/raw"
    output_path = os.path.join(output_dir, "pybamm_synthetic_data.csv")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    base_model, base_params = setup_model()
    
    # Target: ~10,000 cycles for normal, ~10,000 for abnormal
    # Each batch generates ~340 cycles, so we need multiple batches
    
    all_normal_data = []
    all_abnormal_data = []
    
    print("="*60)
    print("GENERATING NORMAL DATA (Target: 10,000 cycles)")
    print("="*60)
    
    # Generate normal data in batches to reach ~10,000 cycles
    num_normal_batches = 90  # 90 batches × ~340 cycles ≈ 30,600 cycles
    for batch in range(num_normal_batches):
        print(f"\nNormal Batch {batch+1}/{num_normal_batches}")
        df_normal = generate_data_with_conditioning(base_model, base_params, num_cycles=20, label=0)
        if not df_normal.empty:
            # Offset cycle numbers to be unique across batches
            df_normal['Cycle_Number'] = df_normal['Cycle_Number'] + (batch * 350)
            all_normal_data.append(df_normal)
    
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
        df_fault = generate_data_with_conditioning(base_model, fault_params, num_cycles=20, label=1)
        if not df_fault.empty:
            # Offset cycle numbers
            df_fault['Cycle_Number'] = df_fault['Cycle_Number'] + (10500 + batch * 350)
            all_abnormal_data.append(df_fault)
    
    # Critical data (thermal runaway scenarios - Label 1)
    for batch in range(num_critical_batches):
        if batch % 20 == 0:
            print(f"\nCritical Batch {batch+1}/{num_critical_batches}")
        df_critical = generate_critical_data(base_model, base_params, label=1)
        if not df_critical.empty:
            # Offset cycle numbers
            df_critical['Cycle_Number'] = df_critical['Cycle_Number'] + (18900 + batch * 10)
            all_abnormal_data.append(df_critical)
    
    # Combine all data
    print("\n" + "="*60)
    print("COMBINING AND FINALIZING DATASET")
    print("="*60)
    
    if not all_normal_data:
        sys.exit("ERROR: Failed to generate any normal data.")
    if not all_abnormal_data:
        sys.exit("ERROR: Failed to generate any abnormal data.")
    
    final_df = pd.concat(all_normal_data + all_abnormal_data, ignore_index=True)
    final_df = final_df.dropna()
    
    # Get actual cycle counts
    normal_cycles = final_df[final_df['Label'] == 0]['Cycle_Number'].nunique()
    abnormal_cycles = final_df[final_df['Label'] == 1]['Cycle_Number'].nunique()
    
    print(f"\n{'='*60}")
    print(f"DATA GENERATION COMPLETE!")
    print(f"{'='*60}")
    print(f"Total rows: {len(final_df):,}")
    print(f"Total cycles: {final_df['Cycle_Number'].nunique():,}")
    print(f"\nCycle distribution:")
    print(f"  Normal (Label 0): {normal_cycles:,} cycles")
    print(f"  Abnormal (Label 1): {abnormal_cycles:,} cycles")
    print(f"\nRow distribution:")
    for label, count in final_df['Label'].value_counts().sort_index().items():
        label_name = {0: "Normal", 1: "Abnormal"}[label]
        percentage = (count / len(final_df)) * 100
        print(f"  {label_name} (Label {label}): {count:,} rows ({percentage:.1f}%)")
    
    # Calculate estimated training samples
    window_size = 100
    total_cycles = final_df['Cycle_Number'].nunique()
    estimated_samples = len(final_df) - (total_cycles * (window_size - 1))
    print(f"\nEstimated training samples (window size {window_size}): ~{estimated_samples:,}")
    
    print(f"\nSaving combined dataset to {output_path}")
    final_df.to_csv(output_path, index=False)
    print("✓ Data saved successfully!")

if __name__ == "__main__":
    main()
