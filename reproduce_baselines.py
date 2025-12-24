import subprocess
import json
import os
import torch
import numpy as np

python_path = "/home/ruh/miniconda3/envs/qpm_env/bin/python3"
script_path = "inference_robustness.py"
models_dir = "models"
temp_dir = "temp_checkpoints"

if not os.path.exists(temp_dir):
    os.makedirs(temp_dir)

# GPC Parameters from Colab
gpc_experiments = {
    'MNIST_pi': [0.2640, 0.9652, 2.8833, 37037.7695, 3.7200],
    'MNIST_pi_phase': [1.0, 1.0, 2.6852, 74075.5391, 0.235],
    'MNIST_2pi': [0.164, 0.536, 3.2093, 37037.7695, 8.2],
    'MNIST_2pi_phase': [1.0, 1.0, 3.2507, 61729.6133, 0.205],
    'HeLa_pi': [0.5548, 0.9747, 1.5568, 53371.5, 3.3567],
    'HeLa_pi_phase': [1.0, 1.0, 1.5475, 51433.4219, 1.6629],
    'HeLa_2pi': [0.5001, 0.9843, 1.8024, 53371.5, 3.6208],
    'HeLa_2pi_phase': [1.0, 1.0, 1.8291, 61729.6133, 1.0],
    'Bacteria': [0.16, 0.96, 3.0229, 24691.8457, 8.44],
    'Bacteria_phase': [1.0, 1.0, 2.9502, 51433.4219, 0.1934]
}

# Methods and their suffixes
METHODS = {
    "CNN": "_cnn.pth",
    "LFF": "_lff_ap.pth",
    "Phase-LFF": "_lff_p.pth",
    "Phase-LRF": "_lrf.pth",
    "D2NN": "_d2nn_ap.pth",
    "Phase-D2NN": "_d2nn_p.pth",
    "GPC": "GPC_ap",
    "Phase-GPC": "GPC_p"
}

# Dataset Configurations
DATASETS = {
    "MNIST_pi": {"name": "MNIST [0, Pi]", "loader": "get_mnist_dataloaders", "max": "np.pi", "opt": "clip_phase"},
    "MNIST_2pi": {"name": "MNIST [0, 2Pi]", "loader": "get_mnist_dataloaders", "max": "2*np.pi", "opt": "clip_phase"},
    "HeLa_pi": {"name": "HeLa [0, Pi]", "loader": "get_qpm_np_dataloaders", "max": "np.pi", "opt": "clip_phase@phase_set_pi"},
    "HeLa_2pi": {"name": "HeLa [0, 2Pi]", "loader": "get_qpm_np_dataloaders", "max": "2*np.pi", "opt": "clip_phase"},
    "Bacteria": {"name": "Bacteria", "loader": "get_bacteria_dataloaders", "max": "2*np.pi", "opt": "clip_phase"}
}

# Benchmarks from README (SSIM)
BENCHMARKS = {
    "CNN": {"MNIST_pi": 0.9982, "MNIST_2pi": 0.7913, "HeLa_pi": 0.9417, "HeLa_2pi": 0.8619, "Bacteria": 0.9938},
    "LFF": {"MNIST_pi": 0.9205, "MNIST_2pi": 0.6814, "HeLa_pi": 0.7783, "HeLa_2pi": 0.6078, "Bacteria": 0.9823},
    "Phase-LFF": {"MNIST_pi": 0.9177, "MNIST_2pi": 0.6777, "HeLa_pi": 0.7771, "HeLa_2pi": 0.6096, "Bacteria": 0.9825},
    "Phase-LRF": {"MNIST_pi": 0.8573, "MNIST_2pi": 0.6211, "HeLa_pi": 0.7583, "HeLa_2pi": 0.6078, "Bacteria": 0.9508},
    "D2NN": {"MNIST_pi": 0.9433, "MNIST_2pi": 0.7703, "HeLa_pi": 0.6655, "HeLa_2pi": 0.4942, "Bacteria": 0.9926},
    "Phase-D2NN": {"MNIST_pi": 0.8796, "MNIST_2pi": 0.6906, "HeLa_pi": 0.6334, "HeLa_2pi": 0.4191, "Bacteria": 0.9867},
    "GPC": {"MNIST_pi": 0.9036, "MNIST_2pi": 0.4406, "HeLa_pi": 0.7786, "HeLa_2pi": 0.5509, "Bacteria": 0.9600},
    "Phase-GPC": {"MNIST_pi": 0.8466, "MNIST_2pi": 0.4191, "HeLa_pi": 0.7297, "HeLa_2pi": 0.5184, "Bacteria": 0.9479}
}

def create_gpc_checkpoint(ds_key, is_phase=False):
    params_key = ds_key if not is_phase else f"{ds_key}_phase"
    params = gpc_experiments[params_key]
    dconfig = DATASETS[ds_key]
    
    cfg = {
        'device': 'cuda:0',
        'lambda_': 6.328e-07,
        'neuron_size': 3.164e-07,
        'img_size': 256,
        'shrink_factor': 8,
        'n_layers': 1,
        'train_batch_size': 32,
        'torch_seed': 10,
        'task_type': 'phase2intensity',
        'get_dataloaders': dconfig['loader'],
        'angle_max': dconfig['max'],
        'dataset_debug_opts': dconfig['opt'],
        'gpc_params': params,
        'loss_func': "nn.MSELoss()", # Dummy
        'model': 'GPCModel',
        'input_circular': True,
        'filter_circular': True
    }
    
    path = os.path.join(temp_dir, f"GPC_{ds_key}_{'p' if is_phase else 'ap'}.pth")
    torch.save({'cfg': cfg, 'state_dict': {}}, path)
    return path

def run_bench(method, dataset):
    ds_cfg = DATASETS[dataset]
    suffix = METHODS[method]
    
    if "GPC" in method:
        is_phase = "Phase" in method
        checkpoint = create_gpc_checkpoint(dataset, is_phase)
    else:
        # Complex checkpoint name logic to match file system
        # MNIST_pi -> models/MNIST_XXX.pth
        # MNIST_2pi -> models/MNIST_2pi_XXX.pth
        # HeLa_pi -> models/HeLa_pi_XXX.pth
        # HeLa_2pi -> models/HeLa_2pi_XXX.pth
        # Bacteria -> models/Bacteria_XXX.pth
        
        prefix = dataset
        if prefix == "MNIST_pi": prefix = "MNIST"
        if prefix == "HeLa_pi": prefix = "Hela_pi" # Case sensitivity fix
        if prefix == "HeLa_2pi": prefix = "Hela_2pi"
        
        checkpoint = os.path.join(models_dir, f"{prefix}{suffix}")
        
        # Final case-insensitive fallback hunt
        if not os.path.exists(checkpoint):
             for f in os.listdir(models_dir):
                 if f.lower() == f"{prefix.lower()}{suffix.lower()}":
                     checkpoint = os.path.join(models_dir, f)
                     break
        
        if not os.path.exists(checkpoint):
            return None

    cmd = [python_path, script_path, "--checkpoint", checkpoint]
    try:
        output = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode()
        lines = output.split('\n')
        ssim, psnr = 0, 0
        for line in lines:
            if "SSIM:" in line: ssim = float(line.split(":")[1].strip())
            if "PSNR:" in line: psnr = float(line.split(":")[1].strip())
        return {"ssim": ssim, "psnr": psnr}
    except subprocess.CalledProcessError as e:
        print(f"Error evaluating {method} on {dataset}:")
        print(e.output.decode())
        return None
    except Exception as e:
        print(f"Error evaluating {method} on {dataset}: {e}")
        return None

def main():
    import sys
    target_method = sys.argv[1] if len(sys.argv) > 1 else "all"
    
    methods_to_run = [target_method] if target_method != "all" else METHODS.keys()
    
    print(f"\n{'='*80}")
    print(f"{'All-Optical-QPM Baseline Reproduction Matrix':^80}")
    print(f"{'='*80}")
    
    all_res = {}
    for method in methods_to_run:
        print(f"\nBenchmarking Method: {method}")
        all_res[method] = {}
        for ds in DATASETS.keys():
            res = run_bench(method, ds)
            if res:
                all_res[method][ds] = res
                target = BENCHMARKS[method].get(ds, 0.0)
                status = "✅" if abs(res['ssim'] - target) < 1e-2 else "❌" # Using 0.01 tolerance for different seeds/envs
                print(f"  {DATASETS[ds]['name']:<15}: SSIM={res['ssim']:.4f} [Target: {target:.4f}] {status} | PSNR={res['psnr']:.2f} dB")
            else:
                print(f"  {DATASETS[ds]['name']:<15}: Checkpoint not found.")

    # Final summary table
    print(f"\n{'='*80}")
    print(f"{'Final Summary: SSIM Matrix':^80}")
    print(f"{'='*80}")
    
    header = f"{'Method':<12} | " + " | ".join([f"{d[:7]:<7}" for d in DATASETS.keys()])
    print(header)
    print("-" * len(header))
    
    for method in methods_to_run:
        row = f"{method:<12} | "
        vals = []
        for ds in DATASETS.keys():
            v = all_res.get(method, {}).get(ds, {}).get("ssim", 0.0)
            row += f"{v:<7.4f} | "
        print(row)

if __name__ == "__main__":
    main()
