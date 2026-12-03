import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms

# XAI toolkits
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from captum.attr import IntegratedGradients
from lime import lime_image
from skimage.segmentation import mark_boundaries

# ---------------------------------------------------------
# 1. Device and Constants
# ---------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = 224

preprocess = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def load_and_prep_image(image_path):
    raw_img = Image.open(image_path).convert("RGB")
    tensor_img = preprocess(raw_img).unsqueeze(0).to(device)
    vis_img = np.array(raw_img.resize((INPUT_SIZE, INPUT_SIZE)), dtype=np.float32) / 255.0
    return raw_img, tensor_img, vis_img

def init_model(weights_path):
    """Initializes ResNet-50 and loads fine-tuned Kaggle checkpoint."""
    model = models.resnet50(weights=None)
    num_classes = 2  # 0: NORMAL, 1: PNEUMONIA
    
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.2),
        torch.nn.Linear(model.fc.in_features, num_classes)
    )
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {weights_path}")
        
    checkpoint = torch.load(weights_path, map_location=device)
    
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        model = checkpoint

    model = model.to(device)
    model.eval()
    return model

# ---------------------------------------------------------
# 2. XAI Methods
# ---------------------------------------------------------
def get_cam_heatmap(model, target_layers, input_tensor, target_class, method="gradcam"):
    CamClass = GradCAM if method == "gradcam" else GradCAMPlusPlus
    targets = [ClassifierOutputTarget(target_class)]
    
    with CamClass(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0, :]

def get_grad_pp_scorecam_heatmap(model, target_layers, input_tensor, target_class):
    """
    Grad++ScoreCAM (Soomro et al., IEEE Access 2024):
    Combines Grad-CAM++ gradient localization with Score-CAM forward-pass
    channel confidence weighting to suppress gradient noise.
    """
    targets = [ClassifierOutputTarget(target_class)]
    
    # 1. Compute Grad-CAM++ attribution map
    with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam_pp:
        map_pp = cam_pp(input_tensor=input_tensor, targets=targets)[0, :]
        
    # 2. Compute Score-CAM attribution map (batched forward passes for CPU speed)
    with ScoreCAM(model=model, target_layers=target_layers) as score_cam:
        score_cam.batch_size = 64
        map_score = score_cam(input_tensor=input_tensor, targets=targets)[0, :]
        
    # 3. Fuse both maps and min-max normalize to [0, 1]
    hybrid_map = 0.5 * map_pp + 0.5 * map_score
    denom = hybrid_map.max() - hybrid_map.min()
    if denom > 1e-8:
        hybrid_map = (hybrid_map - hybrid_map.min()) / denom
    return hybrid_map

def get_integrated_gradients(model, input_tensor, target_class):
    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(input_tensor)
    
    attribution, delta = ig.attribute(
        input_tensor, 
        baselines=baseline, 
        target=target_class,
        n_steps=50,
        return_convergence_delta=True
    )
    
    attr_np = attribution.squeeze(0).cpu().detach().numpy()
    attr_np = np.transpose(attr_np, (1, 2, 0))
    attr_map = np.sum(np.abs(attr_np), axis=-1)
    
    attr_map = (attr_map - attr_map.min()) / (attr_map.max() - attr_map.min() + 1e-8)
    return attr_map

def get_lime_explanation(model, raw_pil_image, target_class):
    def batch_predict(images):
        model.eval()
        batch = torch.stack([
            preprocess(Image.fromarray((img * 255).astype(np.uint8))) for img in images
        ]).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = F.softmax(logits, dim=1)
        return probs.cpu().numpy()

    explainer = lime_image.LimeImageExplainer()
    np_img = np.array(raw_pil_image.resize((INPUT_SIZE, INPUT_SIZE)))
    
    explanation = explainer.explain_instance(
        image=np_img,
        classifier_fn=batch_predict,
        top_labels=2,
        hide_color=0,
        num_samples=300
    )
    
    temp, mask = explanation.get_image_and_mask(
        label=target_class,
        positive_only=True,
        num_features=5,
        hide_rest=False
    )
    lime_boundary_img = mark_boundaries(temp / 255.0, mask)
    return lime_boundary_img, mask

# ---------------------------------------------------------
# 3. Execution, Saving & Visualization Pipeline
# ---------------------------------------------------------
def save_single_plot(save_path, base_img, overlay=None, cmap="jet", alpha=0.45):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(base_img)
    if overlay is not None:
        ax.imshow(overlay, cmap=cmap, alpha=alpha)
    ax.axis("off")
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0, dpi=300)
    plt.close(fig)

def run_xai_audit(image_path, weights_path, output_root="results"):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    save_dir = os.path.join(output_root, image_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n[+] Saving all outputs to: {os.path.abspath(save_dir)}")

    print("[1/6] Loading model...")
    model = init_model(weights_path)
    target_layers = [model.layer4[-1]]

    raw_img, tensor_img, vis_img = load_and_prep_image(image_path)
    
    with torch.no_grad():
        logits = model(tensor_img)
        probs = F.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    
    class_names = ["NORMAL", "PNEUMONIA"]
    pred_label = class_names[pred_class]
    print(f"      Predicted: {pred_label} ({confidence * 100:.2f}%)")
    
    print("[2/6] Computing Grad-CAM...")
    gradcam_map = get_cam_heatmap(model, target_layers, tensor_img, pred_class, "gradcam")
    
    print("[3/6] Computing Grad-CAM++...")
    gradcam_pp_map = get_cam_heatmap(model, target_layers, tensor_img, pred_class, "gradcam++")

    print("[4/6] Computing Grad++ScoreCAM...")
    grad_pp_score_map = get_grad_pp_scorecam_heatmap(model, target_layers, tensor_img, pred_class)
    
    print("[5/6] Computing Integrated Gradients...")
    ig_map = get_integrated_gradients(model, tensor_img, pred_class)
    
    print("[6/6] Computing LIME (perturbation sampling)...")
    lime_viz, lime_mask = get_lime_explanation(model, raw_img, pred_class)
    
    # Save Individual Plots
    print("      Saving individual visual assets...")
    save_single_plot(os.path.join(save_dir, "original.png"), vis_img)
    save_single_plot(os.path.join(save_dir, "gradcam.png"), vis_img, overlay=gradcam_map, cmap="jet", alpha=0.45)
    save_single_plot(os.path.join(save_dir, "gradcam_plus_plus.png"), vis_img, overlay=gradcam_pp_map, cmap="jet", alpha=0.45)
    save_single_plot(os.path.join(save_dir, "grad_pp_scorecam.png"), vis_img, overlay=grad_pp_score_map, cmap="jet", alpha=0.45)
    save_single_plot(os.path.join(save_dir, "integrated_gradients.png"), ig_map, cmap="hot")
    
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(lime_viz)
    ax.axis("off")
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.savefig(os.path.join(save_dir, "lime.png"), bbox_inches="tight", pad_inches=0, dpi=300)
    plt.close(fig)

    # Save 6-Panel Summary Canvas
    fig, axes = plt.subplots(1, 6, figsize=(26, 5))
    
    axes[0].imshow(vis_img)
    axes[0].set_title(f"Input: {pred_label}\n(Conf: {confidence:.2f})")
    axes[0].axis("off")
    
    axes[1].imshow(vis_img)
    axes[1].imshow(gradcam_map, cmap="jet", alpha=0.45)
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")
    
    axes[2].imshow(vis_img)
    axes[2].imshow(gradcam_pp_map, cmap="jet", alpha=0.45)
    axes[2].set_title("Grad-CAM++")
    axes[2].axis("off")

    axes[3].imshow(vis_img)
    axes[3].imshow(grad_pp_score_map, cmap="jet", alpha=0.45)
    axes[3].set_title("Grad++ScoreCAM")
    axes[3].axis("off")
    
    axes[4].imshow(ig_map, cmap="hot")
    axes[4].set_title("Integrated Gradients")
    axes[4].axis("off")
    
    axes[5].imshow(lime_viz)
    axes[5].set_title("LIME (Top Superpixels)")
    axes[5].axis("off")
    
    plt.tight_layout()
    summary_path = os.path.join(save_dir, "comparison_summary.png")
    plt.savefig(summary_path, dpi=300)
    plt.close(fig)

    # Save Raw Attribution Arrays & Metadata
    np.savez_compressed(
        os.path.join(save_dir, "attribution_maps.npz"),
        gradcam=gradcam_map,
        gradcam_pp=gradcam_pp_map,
        grad_pp_scorecam=grad_pp_score_map,
        integrated_gradients=ig_map,
        lime_mask=lime_mask
    )
    
    metadata = {
        "source_image": os.path.abspath(image_path),
        "predicted_class_id": pred_class,
        "predicted_class_name": pred_label,
        "confidence": float(confidence),
        "probabilities": {
            class_names[i]: float(probs[0, i].item()) for i in range(len(class_names))
        }
    }
    with open(os.path.join(save_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"[✓] Successfully generated and stored all artifacts for '{image_name}'.")

if __name__ == "__main__":
    image_path = os.path.join("data", "chest_xray", "test", "PNEUMONIA", "person3_virus_16.jpeg")
    weights_path = os.path.join("model", "best_ResNet-50_.pth")

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {os.path.abspath(image_path)}")

    run_xai_audit(image_path=image_path, weights_path=weights_path, output_root="results")