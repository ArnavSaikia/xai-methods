import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Deletion Test Implementation
# ---------------------------------------------------------
def run_deletion_test(model, input_tensor, heatmap, target_class, steps=10, baseline_value=0.0):
    """
    Gradually replaces the most salient pixels with a baseline (0 / gray)
    and tracks the model's confidence drop.
    
    Args:
        model: Evaluated PyTorch model in eval mode.
        input_tensor: Tensor of shape (1, 3, H, W).
        heatmap: 2D numpy array (H, W) attribution map normalized in [0, 1].
        target_class: int class index.
        steps: Number of perturbation increments (e.g. 10 steps = 10% per step).
    
    Returns:
        fractions_removed: List of floats [0.0, 0.1, ..., 1.0].
        scores: Model probability for target_class at each step.
        auc_score: Area under the deletion curve (lower is better/more faithful).
    """
    model.eval()
    device = input_tensor.device
    
    # 1. Flatten attribution map to rank pixel saliency
    h, w = heatmap.shape
    num_pixels = h * w
    ranked_indices = np.argsort(heatmap.flatten())[::-1]  # Highest saliency first
    
    # Working copy of input
    perturbed_tensor = input_tensor.clone()
    
    fractions_removed = [0.0]
    with torch.no_grad():
        initial_prob = F.softmax(model(perturbed_tensor), dim=1)[0, target_class].item()
    scores = [initial_prob]
    
    step_size = num_pixels // steps
    
    # 2. Iteratively mask top-k pixels
    for step in range(1, steps + 1):
        pixels_to_mask = ranked_indices[: step * step_size]
        
        # Convert 1D indices back to 2D coordinates
        rows = pixels_to_mask // w
        cols = pixels_to_mask % w
        
        # Apply mask across all channels
        for c in range(3):
            perturbed_tensor[0, c, rows, cols] = baseline_value
            
        with torch.no_grad():
            prob = F.softmax(model(perturbed_tensor), dim=1)[0, target_class].item()
            
        fractions_removed.append((step * step_size) / num_pixels)
        scores.append(prob)
        
    auc_score = float(np.trapz(scores, fractions_removed))
    return fractions_removed, scores, auc_score


    # ---------------------------------------------------------
# Inter-Method Agreement: Thresholded IoU
# ---------------------------------------------------------
def binarize_attribution(heatmap, top_quantile=0.80):
    """Thresholds heatmap to keep only the top (1 - quantile)% pixels."""
    threshold = np.quantile(heatmap, top_quantile)
    return (heatmap >= threshold).astype(np.uint8)

def compute_iou(mask_a, mask_b):
    """Computes Intersection over Union between two binary masks."""
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)

def compute_agreement_matrix(attribution_dict, top_quantile=0.80):
    """
    Computes a symmetric pairwise IoU matrix across all explanation methods.
    """
    method_names = list(attribution_dict.keys())
    n = len(method_names)
    iou_matrix = np.zeros((n, n))
    
    binary_masks = {
        name: binarize_attribution(attribution_dict[name], top_quantile)
        for name in method_names
    }
    
    for i, m1 in enumerate(method_names):
        for j, m2 in enumerate(method_names):
            iou_matrix[i, j] = compute_iou(binary_masks[m1], binary_masks[m2])
            
    return method_names, iou_matrix

import json
from xai_methods import init_model, load_and_prep_image

def evaluate_audit_result(result_dir, weights_path):
    print(f"\n--- Running Quantitative Evaluation for: {os.path.basename(result_dir)} ---")
    
    # 1. Load saved metadata and attribution maps
    meta_path = os.path.join(result_dir, "metadata.json")
    maps_path = os.path.join(result_dir, "attribution_maps.npz")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
        
    data = np.load(maps_path)
    # LIME superpixel mask needs to be scaled [0, 1] if not already
    lime_map = data["lime_mask"].astype(np.float32)
    if lime_map.max() > 0:
        lime_map /= lime_map.max()

    attributions = {
        "Grad-CAM": data["gradcam"],
        "Grad-CAM++": data["gradcam_pp"],
        "Grad++ScoreCAM": data["grad_pp_scorecam"],
        "Integrated Gradients": data["integrated_gradients"],
        "LIME": lime_map
    }
    
    # 2. Reload Model and Image Tensor
    model = init_model(weights_path)
    target_class = metadata["predicted_class_id"]
    _, tensor_img, _ = load_and_prep_image(metadata["source_image"])
    
    # 3. Faithfulness (Deletion Curves)
    plt.figure(figsize=(8, 5))
    deletion_results = {}
    
    for name, attr_map in attributions.items():
        fracs, scores, auc_val = run_deletion_test(
            model, tensor_img, attr_map, target_class=target_class, steps=10
        )
        deletion_results[name] = auc_val
        plt.plot(fracs, scores, marker="o", label=f"{name} (AUC: {auc_val:.3f})")
        
    plt.title(f"Deletion Test: {metadata['predicted_class_name']} (Lower AUC = More Faithful)")
    plt.xlabel("Fraction of Top Pixels Removed")
    plt.ylabel("Model Output Probability")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.savefig(os.path.join(result_dir, "faithfulness_deletion_curves.png"), dpi=300)
    plt.close()
    
    # 4. Pairwise Agreement Matrix
    method_names, iou_matrix = compute_agreement_matrix(attributions, top_quantile=0.80)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(iou_matrix, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(cax)
    
    ax.set_xticks(range(len(method_names)))
    ax.set_yticks(range(len(method_names)))
    ax.set_xticklabels(method_names, rotation=45, ha="left")
    ax.set_yticklabels(method_names)
    
    for i in range(len(method_names)):
        for j in range(len(method_names)):
            ax.text(j, i, f"{iou_matrix[i, j]:.2f}", ha="center", va="center", color="black" if iou_matrix[i, j] < 0.6 else "white")
            
    plt.title("Inter-Method Agreement (Top 20% Saliency IoU)", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, "inter_method_agreement_iou.png"), dpi=300)
    plt.close()
    
    # Save metrics JSON
    metrics = {
        "deletion_auc": deletion_results,
        "agreement_iou_matrix": {
            m1: {m2: float(iou_matrix[i, j]) for j, m2 in enumerate(method_names)}
            for i, m1 in enumerate(method_names)
        }
    }
    with open(os.path.join(result_dir, "quantitative_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"[✓] Evaluation plots and metrics saved in {result_dir}")


if __name__ == "__main__":
    result_folder = os.path.join("results", "person3_virus_16")
    weights_path = os.path.join("model", "best_ResNet-50_.pth")
    
    evaluate_audit_result(result_folder, weights_path)