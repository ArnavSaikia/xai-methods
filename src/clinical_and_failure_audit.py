import os
import glob
import random
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# Import from existing codebase
from xai_methods import (
    init_model,
    load_and_prep_image,
    get_cam_heatmap,
    get_grad_pp_scorecam_heatmap,
    get_integrated_gradients,
    get_lime_explanation,
    INPUT_SIZE
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# Phase 4: Automated Anatomical Lung Masking & Energy Ratio
# ---------------------------------------------------------
def extract_lung_mask(vis_img):
    """
    Extracts an approximate thoracic lung field mask from a chest X-ray
    using Otsu thresholding, morphological closing, and connected components.
    
    Args:
        vis_img: RGB image array normalized in [0, 1] of shape (H, W, 3).
    Returns:
        binary_mask: 2D uint8 numpy array (H, W) where 1 = lungs, 0 = non-lung.
    """
    gray = (vis_img[:, :, 0] * 255).astype(np.uint8)
    
    # 1. Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 2. Gaussian blur and inverted Otsu thresholding
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 3. Morphological cleaning: remove small artifacts and bridge internal lung boundaries
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    # 4. Connected components: select the 2 largest components inside the thorax (left and right lungs)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
    
    # Exclude background label 0 and keep components within realistic thorax coordinates
    valid_components = []
    h, w = gray.shape
    for i in range(1, num_labels):
        x, y, comp_w, comp_h, area = stats[i]
        # Reject border-touching or tiny noise
        if 0.05 * (h * w) < area < 0.60 * (h * w):
            if y > 0.05 * h and (y + comp_h) < 0.95 * h:
                valid_components.append((i, area))
                
    valid_components.sort(key=lambda item: item[1], reverse=True)
    
    mask = np.zeros_like(gray, dtype=np.uint8)
    # Pick the top 1 or 2 matching components
    for comp_idx, _ in valid_components[:2]:
        mask[labels == comp_idx] = 1
        
    # Fill internal holes inside the lung segments
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        cv2.drawContours(mask, [c], 0, 1, -1)
        
    return mask

def compute_parenchyma_energy_ratio(heatmap, lung_mask):
    """
    Calculates the percentage of attribution energy landing inside the lung field.
    PER = sum(heatmap * mask) / sum(heatmap)
    """
    total_energy = float(np.sum(heatmap))
    if total_energy <= 1e-8:
        return 0.0
    lung_energy = float(np.sum(heatmap * lung_mask))
    return lung_energy / total_energy

# ---------------------------------------------------------
# Phase 5: Failure Discovery & Blinded Case Generation
# ---------------------------------------------------------
def generate_explanations_dict(model, tensor_img, raw_img, target_class):
    """Computes all 4 XAI heatmaps for a given target class."""
    target_layer = model.layer4[-1]
    
    cam = get_cam_heatmap(model, [target_layer], tensor_img, target_class, "gradcam")
    cam_pp = get_cam_heatmap(model, [target_layer], tensor_img, target_class, "gradcam++")
    grad_pp_score = get_grad_pp_scorecam_heatmap(model, [target_layer], tensor_img, target_class)
    ig = get_integrated_gradients(model, tensor_img, target_class)
    
    # LIME with 200 samples for high responsiveness on CPU
    _, lime_mask = get_lime_explanation(model, raw_img, target_class)
    lime_map = lime_mask.astype(np.float32)
    if lime_map.max() > 0:
        lime_map /= lime_map.max()
        
    return {
        "Grad-CAM": cam,
        "Grad-CAM++": cam_pp,
        "Grad++ScoreCAM": grad_pp_score,
        "Integrated Gradients": ig,
        "LIME": lime_map
    }

def create_blinded_review_sheet(image_name, vis_img, true_label, pred_label, conf, explanations_dict, save_path):
    """
    Produces a blinded clinical rubric sheet (Method A-D anonymized and randomized).
    """
    methods = list(explanations_dict.keys())
    shuffled_methods = methods.copy()
    random.shuffle(shuffled_methods)
    
    # Key mapping to decode which method is which
    key_mapping = {f"Method {chr(65 + i)}": method_name for i, method_name in enumerate(shuffled_methods)}
    
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 1.0])
    
    # Row 1, Column 1-2: Original Image and Clinical Case Details
    ax_main = fig.add_subplot(gs[0, :2])
    ax_main.imshow(vis_img)
    ax_main.set_title(f"Case ID: {image_name}\nGround Truth: {true_label} | Model Predicted: {pred_label} (Conf: {conf * 100:.1f}%)", 
                      fontsize=13, fontweight="bold", pad=10)
    ax_main.axis("off")
    
    # Row 1, Column 3-4: Clinical Rubric Box for the Physician
    ax_info = fig.add_subplot(gs[0, 2:])
    ax_info.axis("off")
    rubric_text = (
        "CLINICAL EVALUATION RUBRIC (To be filled by Doctor):\n"
        "--------------------------------------------------------------------\n"
        "Score each method below on a 1 - 5 scale:\n"
        " 1: Severe False Positive / Spurious (points outside lungs, borders, markers)\n"
        " 3: General Thorax / Partial Overlap (covers healthy parenchyma + lesion)\n"
        " 5: Clinically Accurate (precisely pinpoints infiltrates / consolidation)\n\n"
        "Scores:\n"
        " [ ] Method A: Score (1-5) ____ | Clinically Acceptable? [ ] Yes  [ ] No\n"
        " [ ] Method B: Score (1-5) ____ | Clinically Acceptable? [ ] Yes  [ ] No\n"
        " [ ] Method C: Score (1-5) ____ | Clinically Acceptable? [ ] Yes  [ ] No\n"
        " [ ] Method D: Score (1-5) ____ | Clinically Acceptable? [ ] Yes  [ ] No\n"
        "--------------------------------------------------------------------\n"
        "Comments on visual shortcuts / artifacts:"
    )
    ax_info.text(0.05, 0.95, rubric_text, fontsize=11, fontfamily="monospace", va="top",
                 bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8f9fa", edgecolor="#ced4da"))
    
    # Row 2: Four Blinded Heatmaps
    for idx, (label_key, method_name) in enumerate(key_mapping.items()):
        ax = fig.add_subplot(gs[1, idx])
        hmap = explanations_dict[method_name]
        
        ax.imshow(vis_img)
        cmap = "hot" if method_name == "Integrated Gradients" else "jet"
        ax.imshow(hmap, cmap=cmap, alpha=0.45)
        ax.set_title(f"{label_key}", fontsize=12, fontweight="bold")
        ax.axis("off")
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    return key_mapping

# ---------------------------------------------------------
# Main Execution Pipeline: Phases 4 & 5
# ---------------------------------------------------------
def run_phases_4_and_5(data_dir, weights_path, output_dir="results"):
    print("=" * 70)
    print("EXECUTING PHASE 4 (CLINICAL RELEVANCE) & PHASE 5 (FAILURE ANALYSIS)")
    print("=" * 70)
    
    model = init_model(weights_path)
    class_names = ["NORMAL", "PNEUMONIA"]
    
    # Collect test images
    normal_files = glob.glob(os.path.join(data_dir, "test", "NORMAL", "*.jpeg"))
    pneumonia_files = glob.glob(os.path.join(data_dir, "test", "PNEUMONIA", "*.jpeg"))
    
    all_files = [(f, 0) for f in normal_files] + [(f, 1) for f in pneumonia_files]
    random.seed(42)
    random.shuffle(all_files)
    
    # Folders setup
    phase4_dir = os.path.join(output_dir, "phase4_clinical_relevance")
    phase5_dir = os.path.join(output_dir, "phase5_failure_analysis")
    blinded_dir = os.path.join(output_dir, "doctor_review_sheets")
    
    for d in [phase4_dir, phase5_dir, blinded_dir]:
        os.makedirs(d, exist_ok=True)
        
    # Track statistics
    parenchyma_scores = {
        "Grad-CAM": [],
        "Grad-CAM++": [],
        "Grad++ScoreCAM": [],
        "Integrated Gradients": [],
        "LIME": []
    }
    false_positives = []
    false_negatives = []
    true_positives = []
    
    evaluated_count = 0
    max_eval_images = 30  # 30 cases provides statistically sound clinical metrics without excessive wait
    
    print(f"\n[Step 1] Auditing {max_eval_images} images for Lung Masking & Failure Modes...")
    
    for img_path, true_label_idx in all_files:
        if evaluated_count >= max_eval_images:
            break
            
        raw_img, tensor_img, vis_img = load_and_prep_image(img_path)
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        
        with torch.no_grad():
            logits = model(tensor_img)
            probs = F.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            conf = probs[0, pred_idx].item()
            
        true_label = class_names[true_label_idx]
        pred_label = class_names[pred_idx]
        
        # Determine failure status
        is_fp = (true_label_idx == 0 and pred_idx == 1)
        is_fn = (true_label_idx == 1 and pred_idx == 0)
        is_tp = (true_label_idx == 1 and pred_idx == 1 and conf > 0.90)
        
        if is_fp:
            false_positives.append((img_path, img_name, true_label, pred_label, conf))
        elif is_fn:
            false_negatives.append((img_path, img_name, true_label, pred_label, conf))
        elif is_tp and len(true_positives) < 10:
            true_positives.append((img_path, img_name, true_label, pred_label, conf))
            
        # Compute Explanations for Phase 4
        print(f" -> Processing [{evaluated_count + 1}/{max_eval_images}]: {img_name} ({pred_label})")
        explanations = generate_explanations_dict(model, tensor_img, raw_img, pred_idx)
        
        # Segment lungs and compute Parenchyma Energy Ratio
        lung_mask = extract_lung_mask(vis_img)
        for method_name, hmap in explanations.items():
            per_score = compute_parenchyma_energy_ratio(hmap, lung_mask)
            parenchyma_scores[method_name].append(per_score)
            
        evaluated_count += 1

    # ---------------------------------------------------------
    # Save Phase 4 Quantitative Output
    # ---------------------------------------------------------
    print("\n[Step 2] Summarizing Phase 4 Parenchyma Energy Ratios...")
    phase4_summary = {}
    for method_name, scores in parenchyma_scores.items():
        phase4_summary[method_name] = {
            "mean_energy_in_lungs": float(np.mean(scores)),
            "std_energy_in_lungs": float(np.std(scores))
        }
        print(f"   {method_name:20s} | In-Lung Energy: {np.mean(scores) * 100:.2f}% ± {np.std(scores) * 100:.2f}%")
        
    with open(os.path.join(phase4_dir, "parenchyma_energy_ratios.json"), "w") as f:
        json.dump(phase4_summary, f, indent=4)
        
    # Plot Phase 4 Bar Chart
    plt.figure(figsize=(8, 5))
    methods = list(phase4_summary.keys())
    means = [phase4_summary[m]["mean_energy_in_lungs"] * 100 for m in methods]
    stds = [phase4_summary[m]["std_energy_in_lungs"] * 100 for m in methods]
    
    plt.bar(methods, means, yerr=stds, capsize=5, color=["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#d62728"], alpha=0.85)
    plt.ylabel("Attribution Energy Inside Lungs (%)", fontsize=11)
    plt.title("Phase 4: Anatomical Plausibility (Higher = Less Spurious Focus)", fontsize=12, fontweight="bold")
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(phase4_dir, "parenchyma_energy_barchart.png"), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Phase 5: Build Blinded Review Sheets for the Clinician
    # ---------------------------------------------------------
    print("\n[Step 3] Assembling Blinded Doctor Review Sheets & Failure Packets...")
    master_keys = {}
    
    # Select cases for Doctor: up to 5 True Positives, plus all False Positives / False Negatives discovered
    cases_for_review = true_positives[:5] + false_positives[:3] + false_negatives[:3]
    
    for case_path, case_name, t_label, p_label, c_score in cases_for_review:
        raw_img, tensor_img, vis_img = load_and_prep_image(case_path)
        pred_idx = 1 if p_label == "PNEUMONIA" else 0
        exps = generate_explanations_dict(model, tensor_img, raw_img, pred_idx)
        
        sheet_filename = f"review_sheet_{case_name}.png"
        sheet_path = os.path.join(blinded_dir, sheet_filename)
        
        key_map = create_blinded_review_sheet(
            case_name, vis_img, t_label, p_label, c_score, exps, sheet_path
        )
        master_keys[case_name] = {
            "ground_truth": t_label,
            "prediction": p_label,
            "confidence": float(c_score),
            "key_decoder": key_map
        }
        
    # Save the secret unblinding key
    with open(os.path.join(blinded_dir, "SECRET_BLINDING_KEY.json"), "w") as f:
        json.dump(master_keys, f, indent=4)
        
    print(f"\n[✓] Generated {len(cases_for_review)} doctor review sheets in: {blinded_dir}")
    print(f"[✓] Secret unblinding key saved at: {os.path.join(blinded_dir, 'SECRET_BLINDING_KEY.json')}")
    print(f"[✓] Phase 4 and Phase 5 artifacts successfully created.")

# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    data_dir = os.path.join("data", "chest_xray")
    weights_path = os.path.join("model", "best_ResNet-50_.pth")
    
    run_phases_4_and_5(data_dir=data_dir, weights_path=weights_path)