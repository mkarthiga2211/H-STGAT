import pandapower as pp
import pandapower.networks as nw
import numpy as np
import pandas as pd
from pathlib import Path

# Project path setup
BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "phase1_aligned.csv"

def simulate_time_series(n_steps=100):
    """
    Simulates the IEEE 118-Bus system with random load variations.
    """
    net = nw.case118()
    results = []
    
    print(f"Starting steady-state simulation for {n_steps} steps...")
    
    for t in range(n_steps):
        # Apply random fluctuations (±5%) to all loads
        net.load.p_mw = net.load.p_mw * (1 + np.random.uniform(-0.05, 0.05, size=len(net.load)))
        net.load.q_mvar = net.load.q_mvar * (1 + np.random.uniform(-0.05, 0.05, size=len(net.load)))
        
        try:
            pp.runpp(net)
            # Record voltage magnitudes for all buses
            v_res = net.res_bus.vm_pu.values.tolist()
            results.append(v_res + [0]) # Label 0 = Normal
        except:
            continue
            
    return results

def inject_fault(net, line_index, fault_type='three_phase'):
    """
    Injects specific faults into the network.
    """
    if fault_type == 'line_to_ground':
        # Simulate by adding a high load/low resistance branch to a node
        bus_idx = net.line.at[line_index, 'from_bus']
        pp.create_load(net, bus=bus_idx, p_mw=500, q_mvar=300) 
        print(f"Injected L-G fault at Bus {bus_idx}")
    
    elif fault_type == 'three_phase':
        # Simulate by taking a line out of service (contingency)
        net.line.at[line_index, 'in_service'] = False
        print(f"Injected Three-Phase fault on Line {line_index}")
        
    try:
        pp.runpp(net)
        return net.res_bus.vm_pu.values.tolist() + [1] # Label 1 = Fault
    except:
        # If power flow fails to converge, we treat it as a critical failure
        return [0] * len(net.bus) + [1]

def generate_training_data():
    """Run simulation and fault injection to create the synchronized dataset."""
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Normal Operation
    normal_data = simulate_time_series(50)
    
    # 2. Fault Situations
    net = nw.case118()
    fault_data = []
    
    # Inject faults across 10 random lines
    lines_to_fault = np.random.choice(net.line.index, 10, replace=False)
    for idx in lines_to_fault:
        # Refresh network for each fault simulation
        temp_net = nw.case118()
        fault_type = 'three_phase' if np.random.rand() > 0.5 else 'line_to_ground'
        res = inject_fault(temp_net, idx, fault_type)
        fault_data.append(res)
        
    # Combine and save
    columns = [f"bus_{i}_v_pu" for i in range(118)] + ["label"]
    df = pd.DataFrame(normal_data + fault_data, columns=columns)
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Phase 1 Aligned dataset created at: {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_training_data()
