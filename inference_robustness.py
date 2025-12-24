import torch
import numpy as np
import os
import sys
import argparse
import matplotlib.pyplot as plt
from torch import nn

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from modules.dataloaders import *
from modules.fourier_model import *
from modules.d2nn_models import *
from modules.other_models import *
from modules.loss import *
from modules.vis_utils import *
from modules.eval_metrics import *
from modules.train_utils import loop

class GPCModel(nn.Module):
    """Functional GPC model to fit into the inference loop."""
    def __init__(self, cfg):
        super(GPCModel, self).__init__()
        self.cfg = cfg
        self.device = cfg['device']
        self.img_size = cfg['img_size']
        self.neuron_size = cfg['neuron_size']
        
        # Load experiment params
        params = cfg['gpc_params']
        self.A = torch.tensor(params[0]).to(self.device)
        self.B = torch.tensor(params[1]).to(self.device)
        self.theta = torch.tensor(params[2]).to(self.device)
        self.dfr = torch.tensor(params[3]).to(self.device)
        self.output_scale = torch.tensor(params[4]).to(self.device)

        # Prepare Filter H
        self.H = self._build_filter()

    def _build_filter(self):
        dx = self.neuron_size
        N = self.img_size
        fx = torch.arange(-1/(2*dx), 1/(2*dx), 1/(N*dx)).to(self.device)
        fx = torch.tile(fx, (1, N)).view(N, N)
        fy = torch.arange(1/(2*dx), -1/(2*dx), -1/(N*dx)).view(N, 1).to(self.device)
        fy = torch.tile(fy, (1, N)).view(N, N)
        
        # Binary or Sigmoid circle? Colab uses Sigmoid
        circle_val = ((self.dfr**2) - (abs(fx)**2 + abs(fy)**2)) + 100
        central_filter = torch.sigmoid(circle_val)
        
        H = self.A + (self.B * torch.exp(1j * self.theta) - self.A) * central_filter
        
        # Make circular mask
        rc = N // 2
        xc = torch.arange(-N//2, N//2, 1)
        xc = torch.tile(xc, (1, N)).view(N, N).to(torch.cfloat)
        yc = torch.arange(N//2, -N//2, -1).view(N, 1)
        yc = torch.tile(yc, (1, N)).view(N, N).to(torch.cfloat)
        mask = (abs(xc)**2 + abs(yc)**2 <= (rc)**2).to(torch.float32).to(self.device)
        
        return H * mask

    def forward(self, x):
        batch_size = x.shape[0]
        X = torch.fft.fftshift(torch.fft.fft2(x))
        filtered = X * self.H.unsqueeze(dim=0)
        x_reconstructed = torch.fft.ifft2(torch.fft.ifftshift(filtered))
        return x_reconstructed, self.output_scale

def run_inference(checkpoint_path, device='cuda:0', noise_std=0.0, quantization_bits=None, weight_noise=0.0):
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['cfg']
    state_dict = checkpoint['state_dict']
    
    print("-" * 30)
    print("Configuration details:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print("-" * 30)
    
    # Ensure device matches
    cfg['device'] = device
    cfg['testing'] = False # Ensure we run full test
    
    # Initialize model
    model_type = cfg.get('model', 'fourier_model')
    ring_optimize = cfg.get('ring_optimize', False)
    
    if "GPC" in checkpoint_path:
        model = GPCModel(cfg)
    elif model_type == 'fourier_model' and ring_optimize:
        model = fourier_model(cfg, layer=fourier_ring_layer).to(device)
        model.load_state_dict(state_dict)
    elif model_type == 'fourier_model':
        model = fourier_model(cfg).to(device)
        model.load_state_dict(state_dict)
    elif model_type == 'd2nnASwWindow':
        model = d2nnASwWindow(cfg).to(device)
        model.load_state_dict(state_dict)
    elif model_type == 'complex_cnn':
        model = complex_cnn(cfg).to(device)
        model.load_state_dict(state_dict)
    else:
        # Fallback to eval() if name is exact
        try:
            model = eval(model_type)(cfg).to(device)
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"Error instantiating model {model_type}: {e}")
            raise
    
    model.eval()
    
    # Apply modifications for robustness tests (if any)
    # 1. Phase Quantization (Post-hoc)
    if quantization_bits is not None:
        print(f"Applying {quantization_bits}-bit phase quantization...")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if 'phase_weights' in name:
                    # Map to [0, 2pi] or [-pi, pi] based on how it was learned
                    # Most are learned in rads
                    # Quantize phase to 2^bits levels
                    levels = 2**quantization_bits
                    param.data = torch.round(param.data * (levels / (2 * np.pi))) * ((2 * np.pi) / levels)

    # 1.5. Weight Noise (Post-hoc)
    if weight_noise > 0:
        print(f"Applying {weight_noise} std weight noise...")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if 'phase_weights' in name or 'amp_weights' in name:
                    # Add Gaussian noise directly to the weights
                    noise = torch.randn_like(param.data) * weight_noise
                    param.data += noise

    # 2. Add Noise (Post-hoc)
    # Applied to the intensity at the camera sensor
    original_forward = model.forward
    
    def forward_with_noise(input_e_field):
        x_o, scale = original_forward(input_e_field)
        
        # Intensity I = |E|^2
        intensity = x_o.abs()**2
        if noise_std > 0:
            # Add Gaussian noise to intensity
            noise = torch.randn_like(intensity) * noise_std
            intensity = torch.clamp(intensity + noise, min=0.0)
        
        # Return something that behaves like x_o but with noise
        return torch.sqrt(intensity + 1e-12), scale

    model.forward = forward_with_noise

    # Set up dataloader
    # We want the test loader
    print(f"not using batch size {cfg['train_batch_size']}")

    _, _, test_loader = eval(cfg['get_dataloaders'])(
        cfg['img_size'], 
        256, 
        cfg['torch_seed'], 
        task_type=cfg['task_type'], 
        shrinkFactor=cfg.get('shrink_factor', 1), 
        cfg=cfg
    )
    
    criterion = eval(cfg['loss_func'])

    # Run loop (inference mode)
    loss, ssim, l1, psnr, gt_img, pred_img = loop(
        model, 
        test_loader, 
        criterion, 
        None, 
        device, 
        type_='val', 
        model_type=model_type, 
        cfg=cfg
    )
    
    print(f"Results for {checkpoint_path}:")
    print(f"Loss: {loss:.5f}")
    print(f"SSIM: {ssim:.5f}")
    print(f"L1: {l1:.5f}")
    print(f"PSNR: {psnr:.5f}")
    
    return loss, ssim, l1, psnr

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference and robustness tests on QPM models.")
    parser.get_checkpoint = parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device to run on")
    parser.add_argument("--noise", type=float, default=0.0, help="Standard deviation of noise to add")
    parser.add_argument("--quantize", type=int, default=None, help="Number of bits for phase quantization")
    parser.add_argument("--weight_noise", type=float, default=0.0, help="Standard deviation of weight noise to add")
    
    args = parser.parse_args()
    
    run_inference(args.checkpoint, args.device, args.noise, args.quantize, args.weight_noise)
