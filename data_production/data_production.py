import sys
sys.path.append('/sdf/home/c/carsmith/flash_reconstruction/siren-lartpc')
sys.path.append('/sdf/home/c/carsmith/flash_reconstruction/waveforms')

import numpy as np
import matplotlib.pyplot as plt
import torch
import time
import pickle
from tqdm import tqdm, trange
import os
from pathlib import Path
from waveforms_module.make_waveform import BatchedLightSimulation
from concurrent.futures import ThreadPoolExecutor

# Initializing a Simulator
device = torch.device('cuda:0')
sim = BatchedLightSimulation().to(device)

params = dict()
params['light_gain'] = -45.0
params['light_oscillation_period'] = 0.11
params['light_response_time'] = 0.055
params['tpb_tau'] = 0.002
sim.reconfigure(params)

# Find Single-Electron Response Amplitude
nphotons = 1
pmt_ids = torch.zeros(nphotons, dtype=torch.int64)

arrival_times = torch.zeros(nphotons, dtype=torch.int64) + 1000 # units of 1/10 ns
wf = sim.gen_waveform(mode='precise', pmt_ids=pmt_ids, arrival_times=arrival_times, n_pmts=1)
output, _ = sim(wf.to(device), combined=True, stochastic_gain=False, dark_rate=False)
output = output.detach().cpu().numpy()
single_phot_amplitude = output.min()
print("SER Amplitude: ", single_phot_amplitude)

def generate_waveform_params(max_hits=8, labels_per_waveform=800):
    """Generate random parameters for a single waveform"""
    nhits = np.random.randint(2, max_hits + 1)
    ns = np.random.randint(10, 10001, size=nhits)
    total_photons = ns.sum()
    arrival_times = np.random.randint(50, 65001, size=nhits)
    
    return {
        'nhits': nhits,
        'ns': ns,
        'total_photons': total_photons,
        'arrival_times': arrival_times
    }

def process_waveform_batch(sim, device, batch_params, single_phot_amplitude, sim_downsample, return_info=False):
    """Process a batch of waveform parameters through the simulator
    
    Args:
        sim: BatchedLightSimulation instance
        device: torch device
        batch_params: list of dicts with waveform parameters
        single_phot_amplitude: SER amplitude for noise generation
        sim_downsample: simulator downsample factor
    
    Returns:
        results: list of dicts with outputs and metadata
    """
    results = []
    infos = [] # will be a list of dicts
    
    for params in batch_params:
        nhits = params['nhits']
        ns = params['ns']
        total_photons = params['total_photons']
        arrival_times = params['arrival_times']
        
        # Generate tensors for this waveform
        pmt_ids = torch.full((total_photons,), 0, dtype=torch.int64)
        arrival_times_tensor = torch.cat([
            torch.full((ns[j],), arrival_times[j], dtype=torch.int64)
            for j in range(len(ns))
        ])
        
        # Generate waveform
        wf = sim.gen_waveform(mode='precise', pmt_ids=pmt_ids, 
                              arrival_times=arrival_times_tensor, n_pmts=1)
        output, info = sim(wf.to(device), combined=True, stochastic_gain=True, dark_rate=True)
        infos.append(info)
        
        # Calculate longest delayed photon in each flash
        per_flash_latest_phot = []
        running_phot_sum = 0
        for i in range(nhits):
            start = running_phot_sum
            end = running_phot_sum + ns[i]
            
            max_scint = max(info['scintillation_delays'][start:end])
            max_tpb = max(info['tpb_emission_delays'][start:end])
            
            per_flash_latest_phot.append(max_scint + max_tpb + 
                                        (arrival_times[i] // sim_downsample))
            running_phot_sum = end
        
        # Get output and add noise
        output = output.detach().cpu().numpy()
        noise = torch.normal(mean=0.0, std=(0.2 * abs(single_phot_amplitude)), 
                            size=output.shape)
        signal = output + noise.numpy()
        
        # Generate labels
        labels = np.zeros(800, dtype=np.int64)
        for j in range(nhits):
            start_bin = arrival_times[j] // 100  # 10 ns per label
            end_bin = min(start_bin + 8000 // 100, 800)  # 9000 ns duration
            labels[start_bin:end_bin] = 1
        
        results.append({
            'waveform': signal,
            'arrival_times': arrival_times / sim_downsample,
            'num_photons': ns,
            'labels': labels,
            'latest_photon_times': np.array(per_flash_latest_phot)
        })
    
    if return_info:
        return results, infos
    else:
        return results

# Main Data Production
dataset_sizes = [10000]
BATCH_SIZE = 32  # Process 32 waveforms per GPU batch
MAX_HITS = 8
LABELS_PER_WF = 800

for d_size in dataset_sizes:
    print(f"Generating dataset with {d_size} waveforms...")

    PATH_TO_SAVE = f'/sdf/home/c/carsmith/thesis_figures/10k_1pmt.npy'
    Path(PATH_TO_SAVE).parent.mkdir(parents=True, exist_ok=True)
    
    sim_waveforms = []
    per_wf_arrival_times = []
    per_wf_latest_photon_times = []
    per_wf_num_photons = []
    per_wf_labels = []
    
    num_batches = (d_size + BATCH_SIZE - 1) // BATCH_SIZE
    
    all_infos = []
    
    # Use ThreadPoolExecutor to parallelize parameter generation
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Pre-generate parameters for the first batch while waiting for GPU
        param_futures = []
        
        for batch_idx in trange(num_batches, desc='Processing batches', disable=True):
            batch_size_actual = min(BATCH_SIZE, d_size - batch_idx * BATCH_SIZE)
            
            # Submit next batch parameter generation
            future = executor.submit(
                lambda n=batch_size_actual: [
                    generate_waveform_params(MAX_HITS, LABELS_PER_WF) 
                    for _ in range(n)
                ]
            )
            
            # If we have previous batch parameters, process them on GPU
            if batch_idx > 0:
                batch_params = param_futures.pop(0).result()
                batch_results, infos = process_waveform_batch(
                    sim, device, batch_params, single_phot_amplitude, sim.downsample_factor, return_info=True
                )
                all_infos.extend(infos)
                
                # Store results
                for result in batch_results:
                    sim_waveforms.append(result['waveform'])
                    per_wf_arrival_times.append(result['arrival_times'])
                    per_wf_num_photons.append(result['num_photons'])
                    per_wf_labels.append(result['labels'])
                    per_wf_latest_photon_times.append(result['latest_photon_times'])
            
            param_futures.append(future)
        
        # Process remaining batches
        for future in param_futures:
            batch_params = future.result()
            batch_results, infos = process_waveform_batch(
                sim, device, batch_params, single_phot_amplitude, sim.downsample_factor, return_info=True
            )
            all_infos.extend(infos)
            
            for result in batch_results:
                sim_waveforms.append(result['waveform'])
                per_wf_arrival_times.append(result['arrival_times'])
                per_wf_num_photons.append(result['num_photons'])
                per_wf_labels.append(result['labels'])
                per_wf_latest_photon_times.append(result['latest_photon_times'])
    
    # Save dataset
    data = {}
    data['waveforms'] = [w.tolist() for w in sim_waveforms]
    data['arrival_times'] = [a.tolist() for a in per_wf_arrival_times]
    data['num_photons'] = [n.tolist() for n in per_wf_num_photons]
    data['token_labels'] = [l.tolist() for l in per_wf_labels]
    data['last_phot_arrival'] = [l.tolist() for l in per_wf_latest_photon_times]
    data['infos'] = all_infos

    import pickle
    with open(PATH_TO_SAVE, 'wb') as f:
        pickle.dump(data, f, protocol=4)
        
    print(f"Saved dataset to {PATH_TO_SAVE}")

