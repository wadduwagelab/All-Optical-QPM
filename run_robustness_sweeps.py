import subprocess
import json
import os

python_path = "/home/ruh/miniconda3/envs/qpm_env/bin/python3"
script_path = "inference_robustness.py"

checkpoints = [
    "models/MNIST_lff_p.pth",
    "models/Hela_pi_lff_p.pth",
    "models/Bacteria_lff_p.pth"
]

benchmarks = {
    "models/MNIST_lff_p.pth": 0.9177,
    "models/Hela_pi_lff_p.pth": 0.7771,
    "models/Bacteria_lff_p.pth": 0.9825
}

noise_levels = [0.01, 0.05, 0.1]
quantization_levels = [8, 4, 2]
weight_noise_levels = [0.05, 0.1, 0.2]

all_results = {}

for checkpoint in checkpoints:
    results = []
    print(f"\n{'='*50}")
    print(f"Starting sweeps for {checkpoint}...")
    print(f"{'='*50}")

    # Baseline (Ref)
    print(f"Running baseline for {checkpoint}...")
    cmd = [python_path, script_path, "--checkpoint", checkpoint]
    try:
        output = subprocess.check_output(cmd).decode()
        print(output)
        lines = output.split('\n')
        ssim, l1, psnr = 0, 0, 0
        for line in lines:
            if "SSIM:" in line: ssim = float(line.split(":")[1].strip())
            if "L1:" in line: l1 = float(line.split(":")[1].strip())
            if "PSNR:" in line: psnr = float(line.split(":")[1].strip())
        results.append({"type": "baseline", "value": 0.0, "ssim": ssim, "l1": l1, "psnr": psnr})
    except Exception as e:
        print(f"Error running baseline for {checkpoint}: {e}")

    # 1. Noise Sweep
    for noise in noise_levels:
        print(f"Running noise std={noise} for {checkpoint}...")
        cmd = [python_path, script_path, "--checkpoint", checkpoint, "--noise", str(noise)]
        try:
            output = subprocess.check_output(cmd).decode()
            lines = output.split('\n')
            ssim, l1, psnr = 0, 0, 0
            for line in lines:
                if "SSIM:" in line: ssim = float(line.split(":")[1].strip())
                if "L1:" in line: l1 = float(line.split(":")[1].strip())
                if "PSNR:" in line: psnr = float(line.split(":")[1].strip())
            results.append({"type": "noise", "value": noise, "ssim": ssim, "l1": l1, "psnr": psnr})
        except Exception as e:
            print(f"Error running noise sweep for {checkpoint}: {e}")

    # 2. Quantization Sweep
    for q in quantization_levels:
        print(f"Running quantization bits={q} for {checkpoint}...")
        cmd = [python_path, script_path, "--checkpoint", checkpoint, "--quantize", str(q)]
        try:
            output = subprocess.check_output(cmd).decode()
            lines = output.split('\n')
            ssim, l1, psnr = 0, 0, 0
            for line in lines:
                if "SSIM:" in line: ssim = float(line.split(":")[1].strip())
                if "L1:" in line: l1 = float(line.split(":")[1].strip())
                if "PSNR:" in line: psnr = float(line.split(":")[1].strip())
            results.append({"type": "quantization", "value": q, "ssim": ssim, "l1": l1, "psnr": psnr})
        except Exception as e:
            print(f"Error running quantization sweep for {checkpoint}: {e}")

    # 3. Weight Noise Sweep
    for w in weight_noise_levels:
        print(f"Running weight_noise={w} for {checkpoint}...")
        cmd = [python_path, script_path, "--checkpoint", checkpoint, "--weight_noise", str(w)]
        try:
            output = subprocess.check_output(cmd).decode()
            lines = output.split('\n')
            ssim, l1, psnr = 0, 0, 0
            for line in lines:
                if "SSIM:" in line: ssim = float(line.split(":")[1].strip())
                if "L1:" in line: l1 = float(line.split(":")[1].strip())
                if "PSNR:" in line: psnr = float(line.split(":")[1].strip())
            results.append({"type": "weight_noise", "value": w, "ssim": ssim, "l1": l1, "psnr": psnr})
        except Exception as e:
            print(f"Error running weight noise sweep for {checkpoint}: {e}")

    # Save results for this checkpoint
    all_results[checkpoint] = results

# Save all results
with open("robustness_results_all.json", "w") as f:
    json.dump(all_results, f, indent=4)

# Print Summary Table
print("\n--- Consolidated Robustness Summary ---")
header = f"{'Checkpoint':<25} | {'Test':<12} | {'Val':<6} | {'SSIM':<8} | {'Bench':<8} | {'L1':<8} | {'PSNR':<8}"
print(header)
print("-" * len(header))

for cp, res_list in all_results.items():
    cp_name = cp.split("/")[-1]
    bench = benchmarks.get(cp, 0.0)
    for r in res_list:
        bench_str = f"{bench:.4f}" if r['type'] == 'baseline' else "-"
        print(f"{cp_name:<25} | {r['type']:<12} | {str(r['value']):<6} | {r['ssim']:<8.4f} | {bench_str:<8} | {r['l1']:<8.4f} | {r['psnr']:<8.2f}")
