import os
import glob
import json
import random
import time
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Reuse your existing functions
from xai_methods import (
    init_model,
    load_and_prep_image,
    get_cam_heatmap,
    get_grad_pp_scorecam_heatmap,
    get_integrated_gradients,
    get_lime_explanation
)
from evaluation import run_deletion_test, compute_agreement_matrix
from robustness import add_gaussian_noise, calculate_heatmap_similarity
from clinical_and_failure_audit import extract_lung_mask, compute_parenchyma_energy_ratio

def run_full_report_pipeline(
    data_dir="data/chest_xray",
    weights_path="model/best_ResNet-50_.pth",
    output_dir="results/final_report_bundle",
    n_per_class=10,
    lime_limit=20
):
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    cases_dir = os.path.join(output_dir, "sample_visuals")
    os.makedirs(cases_dir, exist_ok=True)

    print("=" * 70)
    print(f"RUNNING FULL BATCH AUDIT ({n_per_class * 2} IMAGES) FOR FINAL REPORT")
    print("=" * 70)

    model = init_model(weights_path)
    target_layers = [model.layer4[-1]]
    class_names = ["NORMAL", "PNEUMONIA"]

    # Sample balanced test images
    random.seed(42)
    normal_imgs = random.sample(glob.glob(os.path.join(data_dir, "test", "NORMAL", "*.jpeg")), n_per_class)
    pneumonia_imgs = random.sample(glob.glob(os.path.join(data_dir, "test", "PNEUMONIA", "*.jpeg")), n_per_class)
    dataset = [(p, 0) for p in normal_imgs] + [(p, 1) for p in pneumonia_imgs]
    random.shuffle(dataset)

    methods = ["Grad-CAM", "Grad-CAM++", "Grad++ScoreCAM", "Integrated Gradients", "LIME"]

    # Storage for aggregate metrics
    records = {
        m: {
            "deletion_auc": [],
            "robustness_r_005": [],
            "robustness_mse_005": [],
            "lung_energy_per": [],
            "runtime_sec": []
        }
        for m in methods
    }
    iou_matrices = []
    failure_cases = []
    correct_count = 0

    for idx, (img_path, true_idx) in enumerate(dataset):
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        raw_img, tensor_img, vis_img = load_and_prep_image(img_path)

        with torch.no_grad():
            logits = model(tensor_img)
            probs = F.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            conf = probs[0, pred_idx].item()

        is_correct = (pred_idx == true_idx)
        if is_correct:
            correct_count += 1
        else:
            failure_cases.append((img_name, class_names[true_idx], class_names[pred_idx], conf))

        print(f"[{idx + 1:02d}/{len(dataset)}] {img_name} | True: {class_names[true_idx]} | Pred: {class_names[pred_idx]} ({conf*100:.1f}%)")

        # 1. Generate Explanations & Time Each
        attr_maps = {}

        t0 = time.time()
        attr_maps["Grad-CAM"] = get_cam_heatmap(model, target_layers, tensor_img, pred_idx, "gradcam")
        records["Grad-CAM"]["runtime_sec"].append(time.time() - t0)

        t0 = time.time()
        attr_maps["Grad-CAM++"] = get_cam_heatmap(model, target_layers, tensor_img, pred_idx, "gradcam++")
        records["Grad-CAM++"]["runtime_sec"].append(time.time() - t0)

        t0 = time.time()
        attr_maps["Grad++ScoreCAM"] = get_grad_pp_scorecam_heatmap(model, target_layers, tensor_img, pred_idx)
        records["Grad++ScoreCAM"]["runtime_sec"].append(time.time() - t0)

        t0 = time.time()
        attr_maps["Integrated Gradients"] = get_integrated_gradients(model, tensor_img, pred_idx)
        records["Integrated Gradients"]["runtime_sec"].append(time.time() - t0)

        include_lime = (idx < lime_limit)
        if include_lime:
            t0 = time.time()
            lime_viz, lime_mask = get_lime_explanation(model, raw_img, pred_idx)
            lime_map = lime_mask.astype(np.float32)
            if lime_map.max() > 0:
                lime_map /= lime_map.max()
            attr_maps["LIME"] = lime_map
            records["LIME"]["runtime_sec"].append(time.time() - t0)

        # 2. Faithfulness (Deletion AUC) & Clinical Lung Energy (PER)
        lung_mask = extract_lung_mask(vis_img)
        for m, hmap in attr_maps.items():
            _, _, auc_val = run_deletion_test(model, tensor_img, hmap, pred_idx, steps=10)
            records[m]["deletion_auc"].append(auc_val)

            per_val = compute_parenchyma_energy_ratio(hmap, lung_mask)
            records[m]["lung_energy_per"].append(per_val)

        # 3. Inter-Method Agreement (IoU on images where all 5 ran)
        if include_lime:
            _, iou_mat = compute_agreement_matrix(attr_maps, top_quantile=0.80)
            iou_matrices.append(iou_mat)

        # 4. Robustness at sigma = 0.05
        noisy_tensor = add_gaussian_noise(tensor_img, noise_std=0.05)
        noisy_maps = {
            "Grad-CAM": get_cam_heatmap(model, target_layers, noisy_tensor, pred_idx, "gradcam"),
            "Grad-CAM++": get_cam_heatmap(model, target_layers, noisy_tensor, pred_idx, "gradcam++"),
            "Grad++ScoreCAM": get_grad_pp_scorecam_heatmap(model, target_layers, noisy_tensor, pred_idx),
            "Integrated Gradients": get_integrated_gradients(model, noisy_tensor, pred_idx)
        }
        if include_lime:
            from torchvision import transforms
            inv_tensor = noisy_tensor.squeeze(0).cpu().clone()
            for c, (mean_c, std_c) in enumerate(zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])):
                inv_tensor[c] = inv_tensor[c] * std_c + mean_c
            noisy_pil = transforms.ToPILImage()(torch.clamp(inv_tensor, 0, 1))
            _, n_lime_mask = get_lime_explanation(model, noisy_pil, pred_idx)
            n_lime = n_lime_mask.astype(np.float32)
            if n_lime.max() > 0:
                n_lime /= n_lime.max()
            noisy_maps["LIME"] = n_lime

        for m, n_map in noisy_maps.items():
            r_val, mse_val = calculate_heatmap_similarity(attr_maps[m], n_map)
            records[m]["robustness_r_005"].append(r_val)
            records[m]["robustness_mse_005"].append(mse_val)

        # Save visual panel for failure cases + first 4 true cases
        if (not is_correct) or (idx in [0, 1, n_per_class, n_per_class + 1]):
            tag = "FAILURE" if not is_correct else "SUCCESS"
            cols = len(attr_maps) + 1
            fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))
            axes[0].imshow(vis_img)
            axes[0].set_title(f"{tag}\nTrue: {class_names[true_idx]}\nPred: {class_names[pred_idx]} ({conf:.2f})")
            axes[0].axis("off")

            for col_i, (m_name, hmap) in enumerate(attr_maps.items(), start=1):
                axes[col_i].imshow(vis_img)
                cmap = "hot" if m_name == "Integrated Gradients" else "jet"
                axes[col_i].imshow(hmap, cmap=cmap, alpha=0.45)
                axes[col_i].set_title(m_name)
                axes[col_i].axis("off")

            plt.tight_layout()
            plt.savefig(os.path.join(cases_dir, f"{tag}_{img_name}.png"), dpi=250)
            plt.close(fig)

    # ---------------------------------------------------------
    # Aggregate & Export Report Figures + Master Table
    # ---------------------------------------------------------
    summary_rows = []
    md_lines = [
        "| Explanation Method | Deletion AUC (↓) | Robustness r @ σ=0.05 (↑) | Robustness MSE @ σ=0.05 (↓) | Lung Energy PER (↑) | Avg Runtime / Image |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |"
    ]

    for m in methods:
        d_auc = records[m]["deletion_auc"]
        r_val = records[m]["robustness_r_005"]
        mse_val = records[m]["robustness_mse_005"]
        per_val = [x * 100 for x in records[m]["lung_energy_per"]]
        rt_val = records[m]["runtime_sec"]

        row = {
            "Method": m,
            "Deletion_AUC_Mean": np.mean(d_auc),
            "Deletion_AUC_Std": np.std(d_auc),
            "Robustness_r_Mean": np.mean(r_val),
            "Robustness_r_Std": np.std(r_val),
            "Robustness_MSE_Mean": np.mean(mse_val),
            "Robustness_MSE_Std": np.std(mse_val),
            "Lung_Energy_Pct_Mean": np.mean(per_val),
            "Lung_Energy_Pct_Std": np.std(per_val),
            "Runtime_Sec_Mean": np.mean(rt_val)
        }
        summary_rows.append(row)

        md_lines.append(
            f"| **{m}** | {row['Deletion_AUC_Mean']:.3f} ± {row['Deletion_AUC_Std']:.3f} | "
            f"{row['Robustness_r_Mean']:.3f} ± {row['Robustness_r_Std']:.3f} | "
            f"{row['Robustness_MSE_Mean']:.4f} ± {row['Robustness_MSE_Std']:.4f} | "
            f"{row['Lung_Energy_Pct_Mean']:.1f}% ± {row['Lung_Energy_Pct_Std']:.1f}% | "
            f"{row['Runtime_Sec_Mean']:.2f} s |"
        )

    df = pd.DataFrame(summary_rows)
    df.to_csv(os.path.join(output_dir, "master_results_table.csv"), index=False)

    # Save Mean Pairwise IoU Matrix Plot
    mean_iou = np.mean(iou_matrices, axis=0)
    fig, ax = plt.subplots(figsize=(7, 6))
    cax = ax.matshow(mean_iou, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(cax)
    ax.set_xticks(range(len(methods)))
    ax.set_yticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha="left")
    ax.set_yticklabels(methods)
    for i in range(len(methods)):
        for j in range(len(methods)):
            ax.text(j, i, f"{mean_iou[i, j]:.2f}", ha="center", va="center",
                    color="black" if mean_iou[i, j] < 0.6 else "white")
    plt.title(f"Mean Inter-Method Agreement (Top 20% IoU, N={lime_limit})", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mean_agreement_iou_matrix.png"), dpi=300)
    plt.close(fig)

    # Save Multi-Metric Comparison Bar Chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#d62728"]

    axes[0].bar(df["Method"], df["Deletion_AUC_Mean"], yerr=df["Deletion_AUC_Std"], capsize=4, color=colors)
    axes[0].set_title("Faithfulness: Deletion AUC (Lower = Better)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(df["Method"], df["Robustness_r_Mean"], yerr=df["Robustness_r_Std"], capsize=4, color=colors)
    axes[1].set_title("Robustness: Pearson r @ σ=0.05 (Higher = Better)")
    axes[1].set_ylim(0, 1.1)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    axes[2].bar(df["Method"], df["Lung_Energy_Pct_Mean"], yerr=df["Lung_Energy_Pct_Std"], capsize=4, color=colors)
    axes[2].set_title("Anatomical Focus: Lung Energy % (Higher = Better)")
    axes[2].set_ylim(0, 100)
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "master_metrics_comparison.png"), dpi=300)
    plt.close(fig)

    # Write Ready-to-Paste Markdown Summary
    report_txt_path = os.path.join(output_dir, "REPORT_NUMBERS.md")
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(f"# Batch Evaluation Summary (N = {len(dataset)} images)\n\n")
        f.write(f"- **Sample Accuracy:** {correct_count}/{len(dataset)} ({correct_count/len(dataset)*100:.1f}%)\n")
        f.write(f"- **Misclassified Failure Cases Found:** {len(failure_cases)}\n")
        for fc in failure_cases:
            f.write(f"  - `{fc[0]}`: Ground Truth = **{fc[1]}**, Predicted = **{fc[2]}** (Conf: {fc[3]*100:.1f}%)\n")
        f.write("\n## Copy-Paste Table for Section 5.1\n\n")
        f.write("\n".join(md_lines) + "\n")

    elapsed = (time.time() - start_time) / 60.0
    print("\n" + "=" * 70)
    print(f"[✓] ALL DONE in {elapsed:.2f} minutes!")
    print(f"[✓] Copy-paste table saved at: {report_txt_path}")
    print(f"[✓] Report figures saved in:   {output_dir}")
    print("=" * 70)

if __name__ == "__main__":
    run_full_report_pipeline()