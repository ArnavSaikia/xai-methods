import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from torchvision import transforms

# Re-use your existing modules
from xai_methods import (
    init_model,
    load_and_prep_image,
    get_cam_heatmap,
    get_grad_pp_scorecam_heatmap,
    get_integrated_gradients,
    get_lime_explanation
)

# ---------------------------------------------------------
# 1. Similarity Metrics
# ---------------------------------------------------------
def calculate_heatmap_similarity(original_map, perturbed_map):
    """
    Computes Pearson Correlation and Mean Squared Error between two heatmaps.
    """
    orig_flat = original_map.flatten()
    pert_flat = perturbed_map.flatten()
    
    # Pearson Correlation Coefficient (r)
    # Adding small epsilon to avoid divide-by-zero if variance is zero
    if np.std(orig_flat) > 1e-8 and np.std(pert_flat) > 1e-8:
        corr, _ = pearsonr(orig_flat, pert_flat)
    else:
        corr = 0.0
        
    # Mean Squared Error
    mse = float(np.mean((orig_flat - pert_flat) ** 2))
    
    return float(corr), mse

# ---------------------------------------------------------
# 2. Perturbation Generator
# ---------------------------------------------------------
def add_gaussian_noise(tensor_img, noise_std=0.05):
    """
    Injects zero-mean Gaussian noise into the normalized input tensor.
    """
    noise = torch.randn_like(tensor_img) * noise_std
    noisy_tensor = tensor_img + noise
    return noisy_tensor

# ---------------------------------------------------------
# 3. Robustness Audit Engine
# ---------------------------------------------------------
def run_robustness_test(
    image_path,
    weights_path,
    output_root="results",
    noise_levels=[0.01, 0.03, 0.05, 0.10],
    skip_lime=False  # Set to True for faster runs since LIME is slow on CPU
):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    save_dir = os.path.join(output_root, image_name, "robustness")
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n[+] Running Robustness Evaluation for: {image_name}")
    print(f"    Outputs will be saved to: {os.path.abspath(save_dir)}")
    
    model = init_model(weights_path)
    target_layers = [model.layer4[-1]]
    raw_img, tensor_img, vis_img = load_and_prep_image(image_path)
    
    # Baseline Prediction
    with torch.no_grad():
        baseline_logits = model(tensor_img)
        baseline_probs = F.softmax(baseline_logits, dim=1)
        target_class = torch.argmax(baseline_probs, dim=1).item()
        baseline_conf = baseline_probs[0, target_class].item()
        
    class_names = ["NORMAL", "PNEUMONIA"]
    print(f"    Baseline Prediction: {class_names[target_class]} ({baseline_conf * 100:.2f}%)")
    
    # Compute baseline heatmaps (Noise std = 0.0)
    print("    Generating baseline explanations...")
    base_maps = {
        "Grad-CAM": get_cam_heatmap(model, target_layers, tensor_img, target_class, "gradcam"),
        "Grad-CAM++": get_cam_heatmap(model, target_layers, tensor_img, target_class, "gradcam++"),
        "Grad++ScoreCAM": get_grad_pp_scorecam_heatmap(model, target_layers, tensor_img, target_class),
        "Integrated Gradients": get_integrated_gradients(model, tensor_img, target_class)
    }
    
    if not skip_lime:
        _, lime_mask = get_lime_explanation(model, raw_img, target_class)
        lime_map = lime_mask.astype(np.float32)
        if lime_map.max() > 0:
            lime_map /= lime_map.max()
        base_maps["LIME"] = lime_map

    # Structure to hold metric trends
    metrics_summary = {
        method: {"noise_std": [0.0], "pearson_r": [1.0], "mse": [0.0]}
        for method in base_maps.keys()
    }
    
    # Store visualizations across noise levels
    vis_samples = {method: [base_maps[method]] for method in base_maps.keys()}
    
    # Iterate over noise levels
    for std in noise_levels:
        print(f"\n--- Testing Noise Level: std = {std:.2f} ---")
        noisy_tensor = add_gaussian_noise(tensor_img, noise_std=std)
        
        # Verify prediction stability
        with torch.no_grad():
            noisy_logits = model(noisy_tensor)
            noisy_probs = F.softmax(noisy_logits, dim=1)
            noisy_pred = torch.argmax(noisy_probs, dim=1).item()
            noisy_conf = noisy_probs[0, target_class].item()
            
        print(f"    Prediction under noise: {class_names[noisy_pred]} (Target class prob: {noisy_conf * 100:.2f}%)")
        
        # Generate perturbed explanations
        perturbed_maps = {
            "Grad-CAM": get_cam_heatmap(model, target_layers, noisy_tensor, target_class, "gradcam"),
            "Grad-CAM++": get_cam_heatmap(model, target_layers, noisy_tensor, target_class, "gradcam++"),
            "Grad++ScoreCAM": get_grad_pp_scorecam_heatmap(model, target_layers, noisy_tensor, target_class),
            "Integrated Gradients": get_integrated_gradients(model, noisy_tensor, target_class)
        }
        
        if not skip_lime:
            # Denormalize noisy tensor back to PIL for LIME
            # Undo ImageNet normalization: img = tensor * std + mean
            inv_tensor = noisy_tensor.squeeze(0).cpu().clone()
            for c, (m, s) in enumerate(zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])):
                inv_tensor[c] = inv_tensor[c] * s + m
            inv_tensor = torch.clamp(inv_tensor, 0, 1)
            noisy_pil = transforms.ToPILImage()(inv_tensor)
            
            _, lime_mask = get_lime_explanation(model, noisy_pil, target_class)
            lime_map = lime_mask.astype(np.float32)
            if lime_map.max() > 0:
                lime_map /= lime_map.max()
            perturbed_maps["LIME"] = lime_map
            
        # Compute similarities against baseline
        for method in base_maps.keys():
            corr, mse = calculate_heatmap_similarity(base_maps[method], perturbed_maps[method])
            metrics_summary[method]["noise_std"].append(float(std))
            metrics_summary[method]["pearson_r"].append(corr)
            metrics_summary[method]["mse"].append(mse)
            vis_samples[method].append(perturbed_maps[method])
            print(f"      {method:20s} | Pearson r: {corr:.4f} | MSE: {mse:.5f}")

    # ---------------------------------------------------------
    # 4. Plot Metric Degradation Curves
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for method, data in metrics_summary.items():
        ax1.plot(data["noise_std"], data["pearson_r"], marker="o", label=method)
        ax2.plot(data["noise_std"], data["mse"], marker="s", label=method)
        
    ax1.set_title("Heatmap Correlation vs. Noise (Higher = More Stable)")
    ax1.set_xlabel("Gaussian Noise Standard Deviation (σ)")
    ax1.set_ylabel("Pearson Correlation (r)")
    ax1.set_ylim(-0.1, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()
    
    ax2.set_title("Heatmap Mean Squared Error vs. Noise (Lower = More Stable)")
    ax2.set_xlabel("Gaussian Noise Standard Deviation (σ)")
    ax2.set_ylabel("MSE (drift from baseline)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "robustness_curves.png"), dpi=300)
    plt.close()
    
    # ---------------------------------------------------------
    # 5. Visual Heatmap Drift Across Noise Levels
    # ---------------------------------------------------------
    columns = [0.0] + noise_levels
    fig, axes = plt.subplots(len(base_maps), len(columns), figsize=(3 * len(columns), 3 * len(base_maps)))
    
    if len(base_maps) == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for row_idx, (method, maps) in enumerate(vis_samples.items()):
        for col_idx, (hmap, std) in enumerate(zip(maps, columns)):
            ax = axes[row_idx, col_idx]
            cmap = "hot" if method == "Integrated Gradients" else "jet"
            im = ax.imshow(hmap, cmap=cmap)
            if row_idx == 0:
                ax.set_title(f"Noise σ={std}")
            if col_idx == 0:
                ax.set_ylabel(method, fontsize=12, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "visual_robustness_drift.png"), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # 6. Save Metrics JSON
    # ---------------------------------------------------------
    with open(os.path.join(save_dir, "robustness_metrics.json"), "w") as f:
        json.dump(metrics_summary, f, indent=4)
        
    print(f"\n[✓] Robustness testing complete. Plots saved in: {save_dir}")

# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    image_path = os.path.join("data", "chest_xray", "test", "PNEUMONIA", "person3_virus_16.jpeg")
    weights_path = os.path.join("model", "best_ResNet-50_.pth")
    
    # Note: On CPU, setting skip_lime=True runs in ~10 seconds.
    # Set skip_lime=False to include LIME across all noise steps (~1.5 minutes).
    run_robustness_test(
        image_path=image_path,
        weights_path=weights_path,
        noise_levels=[0.02, 0.05, 0.10],
        skip_lime=False
    )