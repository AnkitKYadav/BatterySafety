# Test script to check pickle structure
import pickle
from pathlib import Path

pkl_file = Path('/media/ankit/New Volume1/BatterySafetyProject/data/raw/Test/0.pkl')

with open(pkl_file, 'rb') as f:
    battery = pickle.load(f)

print(f"Battery ID: {battery['cell_id']}")
print(f"Number of cycles: {len(battery['cycle_data'])}")

cycle = battery['cycle_data'][0]
print(f"\nCycle keys: {cycle.keys()}")
print(f"Has additional_data: {'additional_data' in cycle}")

if 'additional_data' in cycle:
    print(f"additional_data type: {type(cycle['additional_data'])}")
    print(f"additional_data content: {cycle['additional_data']}")
