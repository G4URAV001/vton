"""
Dataset-based Inference UI for Vton
Browse VITON-HD/DressCode datasets and run batch inference with visual preview
"""
import argparse
import os
from pathlib import Path
import gradio as gr
import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import snapshot_download
from PIL import Image
from tqdm import tqdm

from model.pipeline import VtonPipeline
from utils import init_weight_dtype


def parse_args():
    parser = argparse.ArgumentParser(description="Dataset inference UI for Vton")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="booksforcharlie/stable-diffusion-inpainting",
        help="Base model path or identifier"
    )
    parser.add_argument(
        "--resume_path",
        type=str,
        default="zhengchong/Vton",
        help="Checkpoint path for trained tryon model"
    )
    parser.add_argument(
        "--data_root_path",
        type=str,
        default="/home/aura/VITON-HD",
        help="Root path to VITON-HD or DressCode dataset"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/aura/Vton/resource/demo/output",
        help="Output directory for results"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=768,
        help="Width for input images"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1024,
        help="Height for input images"
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode"
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        default=True,
        help="Allow TF32 on Ampere GPUs"
    )
    return parser.parse_args()


class DatasetBrowser:
    """Browse and load images from VITON-HD or DressCode datasets"""
    
    def __init__(self, data_root_path):
        self.data_root_path = Path(data_root_path)
        self.dataset_type = self.detect_dataset_type()
        self.load_pairs()
    
    def detect_dataset_type(self):
        """Auto-detect dataset type based on folder structure"""
        if (self.data_root_path / "test" / "image").exists():
            return "vitonhd"
        elif (self.data_root_path / "upper_body").exists():
            return "dresscode"
        else:
            raise ValueError(f"Unknown dataset structure at {self.data_root_path}")
    
    def load_pairs(self):
        """Load all person-cloth pairs from dataset"""
        self.pairs = []
        
        if self.dataset_type == "vitonhd":
            pair_file = self.data_root_path / "test_pairs_unpaired.txt"
            if not pair_file.exists():
                print(f"Warning: {pair_file} not found, using paired test")
                pair_file = self.data_root_path / "test_pairs_paired.txt"
            
            with open(pair_file, 'r') as f:
                lines = f.readlines()
            
            test_dir = self.data_root_path / "test"
            for line in lines:
                person_img, cloth_img = line.strip().split()
                self.pairs.append({
                    'person_name': person_img,
                    'person': str(test_dir / "image" / person_img),
                    'cloth': str(test_dir / "cloth" / cloth_img),
                    'mask': str(test_dir / "agnostic-mask" / person_img.replace('.jpg', '_mask.png')),
                    'agnostic': str(test_dir / "image-parse-agnostic-v3.2" / person_img.replace('.jpg', '.png')),
                })
        
        elif self.dataset_type == "dresscode":
            for sub_folder in ['upper_body', 'lower_body', 'dresses']:
                sub_path = self.data_root_path / sub_folder
                if not sub_path.exists():
                    continue
                
                pair_file = sub_path / "test_pairs_unpaired.txt"
                if not pair_file.exists():
                    pair_file = sub_path / "test_pairs_paired.txt"
                
                with open(pair_file, 'r') as f:
                    lines = f.readlines()
                
                for line in lines:
                    person_img, cloth_img = line.strip().split()
                    self.pairs.append({
                        'person_name': f"{sub_folder}/{person_img}",
                        'person': str(sub_path / "images" / person_img),
                        'cloth': str(sub_path / "images" / cloth_img),
                        'mask': str(sub_path / "agnostic_masks" / person_img.replace('.jpg', '.png')),
                        'agnostic': str(sub_path / "agnostic" / person_img),  # DressCode structure
                        'category': sub_folder
                    })
    
    def get_pair(self, idx):
        """Get a specific pair by index"""
        if 0 <= idx < len(self.pairs):
            return self.pairs[idx]
        return None
    
    def get_person_gallery(self, start_idx=0, count=12):
        """Get a gallery of person images for preview"""
        gallery = []
        for i in range(start_idx, min(start_idx + count, len(self.pairs))):
            pair = self.pairs[i]
            if os.path.exists(pair['person']):
                gallery.append((pair['person'], f"#{i}: {pair['person_name']}"))
        return gallery
    
    def get_cloth_gallery(self, start_idx=0, count=12):
        """Get a gallery of cloth images for preview"""
        gallery = []
        for i in range(start_idx, min(start_idx + count, len(self.pairs))):
            pair = self.pairs[i]
            if os.path.exists(pair['cloth']):
                gallery.append((pair['cloth'], f"#{i}: {os.path.basename(pair['cloth'])}"))
        return gallery


def to_pil_image(images):
    """Convert tensor to PIL Image"""
    images = (images / 2 + 0.5).clamp(0, 1)
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()
    if images.ndim == 3:
        images = images[None, ...]
    images = (images * 255).round().astype("uint8")
    if images.shape[-1] == 1:
        pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
    else:
        pil_images = [Image.fromarray(image) for image in images]
    return pil_images


def image_grid(imgs, rows, cols):
    """Create an image grid"""
    assert len(imgs) == rows * cols
    w, h = imgs[0].size
    grid = Image.new("RGB", size=(cols * w, rows * h))
    for i, img in enumerate(imgs):
        grid.paste(img, box=(i % cols * w, i // cols * h))
    return grid


# Global state
args = None
pipeline = None
browser = None
vae_processor = None
mask_processor = None


def initialize(data_root_path):
    """Initialize pipeline and dataset browser"""
    global args, pipeline, browser, vae_processor, mask_processor
    
    args = parse_args()
    if data_root_path:
        args.data_root_path = data_root_path
    
    # Initialize browser
    browser = DatasetBrowser(args.data_root_path)
    
    # Initialize processors
    vae_processor = VaeImageProcessor(vae_scale_factor=8)
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8, 
        do_normalize=False, 
        do_binarize=True, 
        do_convert_grayscale=True
    )
    
    # Initialize pipeline
    repo_path = snapshot_download(repo_id=args.resume_path)
    pipeline = VtonPipeline(
        base_ckpt=args.base_model_path,
        attn_ckpt=repo_path,
        attn_ckpt_version="mix",
        weight_dtype=init_weight_dtype(args.mixed_precision),
        use_tf32=args.allow_tf32,
        device='cuda',
        skip_safety_check=True
    )
    
    return f"✅ Initialized {browser.dataset_type.upper()} dataset with {len(browser.pairs)} pairs"


def update_galleries(page_idx):
    """Update person and cloth galleries based on page"""
    page_idx = int(page_idx)
    start_idx = page_idx * 12
    person_gallery = browser.get_person_gallery(start_idx, 12)
    cloth_gallery = browser.get_cloth_gallery(start_idx, 12)
    max_pages = (len(browser.pairs) + 11) // 12
    return person_gallery, cloth_gallery, f"Page {page_idx + 1} / {max_pages}"


def on_person_select(evt: gr.SelectData, page_idx):
    """When a person image is clicked in gallery"""
    gallery_idx = evt.index
    page_idx = int(page_idx)
    actual_idx = page_idx * 12 + gallery_idx
    
    if actual_idx < len(browser.pairs):
        pair = browser.pairs[actual_idx]
        info = f"Pair #{actual_idx}\nPerson: {pair['person_name']}\nCloth: {os.path.basename(pair['cloth'])}"
        return actual_idx, info
    return actual_idx, "Invalid selection"


def on_cloth_select(evt: gr.SelectData, page_idx):
    """When a cloth image is clicked in gallery"""
    gallery_idx = evt.index
    page_idx = int(page_idx)
    actual_idx = page_idx * 12 + gallery_idx
    
    if actual_idx < len(browser.pairs):
        pair = browser.pairs[actual_idx]
        info = f"Pair #{actual_idx}\nPerson: {pair['person_name']}\nCloth: {os.path.basename(pair['cloth'])}"
        return actual_idx, info
    return actual_idx, "Invalid selection"


def run_inference_on_pair(
    pair_idx,
    num_inference_steps,
    guidance_scale,
    seed,
    repaint,
    show_intermediates
):
    """Run inference on a single pair"""
    global pipeline, browser, vae_processor, mask_processor, args
    
    if pipeline is None or browser is None:
        return None, "❌ Please initialize first!"
    
    pair_idx = int(pair_idx)
    pair = browser.get_pair(pair_idx)
    
    if pair is None:
        return None, f"❌ Invalid pair index: {pair_idx}"
    
    try:
        # Load images - these are the ACTUAL images being used
        person_image = Image.open(pair['person']).convert("RGB")
        cloth_image = Image.open(pair['cloth']).convert("RGB")
        mask_image = Image.open(pair['mask']).convert("L")
        
        # Load agnostic image if it exists
        agnostic_image = None
        if 'agnostic' in pair and os.path.exists(pair['agnostic']):
            agnostic_image = Image.open(pair['agnostic']).convert("RGB")
        
        print(f"[DEBUG] Processing Pair #{pair_idx}")
        print(f"  Person: {pair['person']}")
        print(f"  Cloth: {pair['cloth']}")
        print(f"  Mask: {pair['mask']}")
        if agnostic_image:
            print(f"  Agnostic: {pair['agnostic']}")
        
        # Resize
        person_image = person_image.resize((args.width, args.height), Image.LANCZOS)
        cloth_image = cloth_image.resize((args.width, args.height), Image.LANCZOS)
        mask_image = mask_image.resize((args.width, args.height), Image.NEAREST)
        if agnostic_image:
            agnostic_image = agnostic_image.resize((args.width, args.height), Image.LANCZOS)
        
        # Preprocess
        person_tensor = vae_processor.preprocess(person_image, args.height, args.width)[0]
        cloth_tensor = vae_processor.preprocess(cloth_image, args.height, args.width)[0]
        mask_tensor = mask_processor.preprocess(mask_image, args.height, args.width)[0]
        
        # Add batch dimension
        person_tensor = person_tensor.unsqueeze(0)
        cloth_tensor = cloth_tensor.unsqueeze(0)
        mask_tensor = mask_tensor.unsqueeze(0)
        
        # Generator
        generator = None
        if seed != -1:
            generator = torch.Generator(device='cuda').manual_seed(seed)
        
        # Inference
        results = pipeline(
            person_tensor,
            cloth_tensor,
            mask_tensor,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=args.height,
            width=args.width,
            generator=generator,
        )
        
        result_image = results[0]
        
        # Repaint if requested
        if repaint:
            from PIL import ImageFilter
            kernal_size = args.height // 50
            if kernal_size % 2 == 0:
                kernal_size += 1
            mask_blur = mask_image.filter(ImageFilter.GaussianBlur(kernal_size))
            person_np = np.array(person_image)
            result_np = np.array(result_image)
            mask_np = np.array(mask_blur) / 255
            # Ensure mask has 3 channels for broadcasting
            if mask_np.ndim == 2:
                mask_np = mask_np[:, :, np.newaxis]
            repaint_result = person_np * (1 - mask_np) + result_np * mask_np
            result_image = Image.fromarray(repaint_result.astype(np.uint8))
        
        # Save result
        output_subdir = os.path.join(args.output_dir, browser.dataset_type)
        os.makedirs(output_subdir, exist_ok=True)
        output_path = os.path.join(output_subdir, pair['person_name'].replace('/', '_'))
        result_image.save(output_path)
        
        # Create display image with labels
        if show_intermediates:
            # Create images with text labels
            from PIL import ImageDraw, ImageFont
            
            images_to_show = []
            
            # Input Person
            labeled_person = person_image.copy()
            draw_person = ImageDraw.Draw(labeled_person)
            draw_person.text((10, 10), "INPUT PERSON", fill=(255, 255, 0))
            images_to_show.append(labeled_person)
            
            # Agnostic Person (if available)
            if agnostic_image:
                labeled_agnostic = agnostic_image.copy()
                draw_agnostic = ImageDraw.Draw(labeled_agnostic)
                draw_agnostic.text((10, 10), "AGNOSTIC PERSON\n(clothes removed)", fill=(255, 255, 0))
                images_to_show.append(labeled_agnostic)
            
            # Input Garment
            labeled_cloth = cloth_image.copy()
            draw_cloth = ImageDraw.Draw(labeled_cloth)
            draw_cloth.text((10, 10), "INPUT GARMENT", fill=(255, 255, 0))
            images_to_show.append(labeled_cloth)
            
            # Mask
            labeled_mask = mask_image.convert("RGB").copy()
            draw_mask = ImageDraw.Draw(labeled_mask)
            draw_mask.text((10, 10), "MASK\n(white=keep, black=replace)", fill=(255, 255, 0))
            images_to_show.append(labeled_mask)
            
            # Result
            labeled_result = result_image.copy()
            draw_result = ImageDraw.Draw(labeled_result)
            draw_result.text((10, 10), "RESULT", fill=(255, 255, 0))
            images_to_show.append(labeled_result)
            
            # Create grid (1 row, N columns)
            display_image = image_grid(images_to_show, 1, len(images_to_show))
        else:
            display_image = result_image
        
        status = f"""✅ Pair #{pair_idx} processed successfully!

📸 Input Person: {os.path.basename(pair['person'])}
� Agnostic Person: {os.path.basename(pair.get('agnostic', 'N/A')) if agnostic_image else 'Not available'}
👕 Input Garment: {os.path.basename(pair['cloth'])}
🎭 Mask: {os.path.basename(pair['mask'])}

💾 Saved to: {output_path}"""
        return display_image, status
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"


def run_batch_inference(
    start_idx,
    end_idx,
    num_inference_steps,
    guidance_scale,
    seed,
    repaint,
    progress=gr.Progress()
):
    """Run inference on a batch of pairs"""
    global pipeline, browser, vae_processor, mask_processor, args
    
    if pipeline is None or browser is None:
        return "❌ Please initialize first!"
    
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    
    if start_idx < 0 or end_idx > len(browser.pairs) or start_idx >= end_idx:
        return f"❌ Invalid range: {start_idx}-{end_idx} (dataset has {len(browser.pairs)} pairs)"
    
    output_subdir = os.path.join(args.output_dir, browser.dataset_type, "batch")
    os.makedirs(output_subdir, exist_ok=True)
    
    generator = torch.Generator(device='cuda').manual_seed(seed) if seed != -1 else None
    
    successful = 0
    failed = 0
    
    for pair_idx in progress.tqdm(range(start_idx, end_idx), desc="Processing"):
        pair = browser.get_pair(pair_idx)
        if pair is None:
            failed += 1
            continue
        
        try:
            # Load and preprocess
            person_image = Image.open(pair['person']).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
            cloth_image = Image.open(pair['cloth']).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
            mask_image = Image.open(pair['mask']).convert("L").resize((args.width, args.height), Image.NEAREST)
            
            person_tensor = vae_processor.preprocess(person_image, args.height, args.width)[0].unsqueeze(0)
            cloth_tensor = vae_processor.preprocess(cloth_image, args.height, args.width)[0].unsqueeze(0)
            mask_tensor = mask_processor.preprocess(mask_image, args.height, args.width)[0].unsqueeze(0)
            
            # Inference
            results = pipeline(
                person_tensor,
                cloth_tensor,
                mask_tensor,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=args.height,
                width=args.width,
                generator=generator,
            )
            
            result_image = results[0]
            
            # Repaint
            if repaint:
                from PIL import ImageFilter
                kernal_size = args.height // 50
                if kernal_size % 2 == 0:
                    kernal_size += 1
                mask_blur = mask_image.filter(ImageFilter.GaussianBlur(kernal_size))
                person_np = np.array(person_image)
                result_np = np.array(result_image)
                mask_np = np.array(mask_blur) / 255
                # Ensure mask has 3 channels for broadcasting
                if mask_np.ndim == 2:
                    mask_np = mask_np[:, :, np.newaxis]
                repaint_result = person_np * (1 - mask_np) + result_np * mask_np
                result_image = Image.fromarray(repaint_result.astype(np.uint8))
            
            # Save
            output_path = os.path.join(output_subdir, pair['person_name'].replace('/', '_'))
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            result_image.save(output_path)
            successful += 1
            
        except Exception as e:
            print(f"Failed on pair {pair_idx}: {e}")
            failed += 1
    
    return f"✅ Batch complete: {successful} successful, {failed} failed. Saved to {output_subdir}"


def create_ui():
    """Create Gradio UI"""
    with gr.Blocks(title="VTON Dataset Inference", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # VTON Dataset Inference UI
        Browse VITON-HD or DressCode datasets and run inference with visual preview
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1️⃣ Initialize Dataset")
                data_root_input = gr.Textbox(
                    value="/home/aura/VITON-HD",
                    label="Dataset Root Path",
                    placeholder="/path/to/VITON-HD or /path/to/DressCode"
                )
                init_btn = gr.Button("🔄 Initialize", variant="primary")
                init_status = gr.Textbox(label="Status", interactive=False)
                
                gr.Markdown("### 2️⃣ Browse Dataset")
                page_slider = gr.Slider(
                    minimum=0,
                    maximum=100,
                    step=1,
                    value=0,
                    label="Page (12 pairs per page)"
                )
                page_info = gr.Textbox(label="Page Info", interactive=False)
                
            with gr.Column(scale=2):
                gr.Markdown("### Person Images (Click image to auto-fill pair index below)")
                person_gallery = gr.Gallery(
                    label="Person Images",
                    columns=4,
                    rows=3,
                    height="auto",
                    object_fit="contain",
                    selected_index=None
                )
        
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Garment Images (Click image to auto-fill pair index below)")
                cloth_gallery = gr.Gallery(
                    label="Garment Images",
                    columns=4,
                    rows=3,
                    height="auto",
                    object_fit="contain",
                    selected_index=None
                )
            
            with gr.Column(scale=1):
                gr.Markdown("### 3️⃣ Run Inference")
                
                gr.Markdown("""
                <div style="background: #1f2937; padding: 10px; border-radius: 5px; margin-bottom: 10px;">
                <b>ℹ️ What you'll see in the output:</b><br>
                • <b>Input Person</b>: Original person image with their clothes<br>
                • <b>Agnostic Person</b>: Person with original clothes removed (preprocessed)<br>
                • <b>Input Garment</b>: The new cloth to try on<br>
                • <b>Mask</b>: Shows body regions (white = keep, black = replace with garment)<br>
                • <b>Result</b>: Person wearing the new garment
                </div>
                """)
                
                with gr.Tab("Single Pair"):
                    gr.Markdown("**Selected Pair Info:**")
                    pair_idx_input = gr.Number(
                        value=0,
                        label="Pair Index (auto-filled when clicking gallery, or enter manually)",
                        precision=0
                    )
                    selected_info = gr.Textbox(
                        label="Current Pair Details",
                        interactive=False,
                        value="Click a gallery image to select a pair"
                    )
                    
                    with gr.Accordion("Advanced Settings", open=False):
                        num_steps = gr.Slider(10, 100, value=50, step=5, label="Inference Steps")
                        guidance = gr.Slider(0.0, 7.5, value=2.5, step=0.5, label="Guidance Scale")
                        seed_input = gr.Number(value=555, label="Seed (-1 for random)", precision=0)
                        repaint_check = gr.Checkbox(value=True, label="Repaint Background")
                        show_inter = gr.Checkbox(value=True, label="Show Intermediates")
                    
                    run_single_btn = gr.Button("▶️ Run Inference", variant="primary")
                    single_status = gr.Textbox(label="Status", interactive=False)
                
                with gr.Tab("Batch Processing"):
                    batch_start = gr.Number(value=0, label="Start Index", precision=0)
                    batch_end = gr.Number(value=10, label="End Index", precision=0)
                    
                    with gr.Accordion("Batch Settings", open=False):
                        batch_steps = gr.Slider(10, 100, value=50, step=5, label="Inference Steps")
                        batch_guidance = gr.Slider(0.0, 7.5, value=2.5, step=0.5, label="Guidance Scale")
                        batch_seed = gr.Number(value=555, label="Seed (-1 for random)", precision=0)
                        batch_repaint = gr.Checkbox(value=True, label="Repaint Background")
                    
                    run_batch_btn = gr.Button("▶️ Run Batch", variant="primary")
                    batch_status = gr.Textbox(label="Status", interactive=False)
        
        gr.Markdown("### 4️⃣ Result")
        result_image = gr.Image(
            label="Output", 
            type="pil", 
            height=600,
            interactive=False,
            show_label=True
        )
        
        # Event handlers
        init_btn.click(
            fn=initialize,
            inputs=[data_root_input],
            outputs=[init_status]
        ).then(
            fn=update_galleries,
            inputs=[page_slider],
            outputs=[person_gallery, cloth_gallery, page_info]
        )
        
        page_slider.change(
            fn=update_galleries,
            inputs=[page_slider],
            outputs=[person_gallery, cloth_gallery, page_info]
        )
        
        # Gallery selection handlers
        person_gallery.select(
            fn=on_person_select,
            inputs=[page_slider],
            outputs=[pair_idx_input, selected_info]
        )
        
        cloth_gallery.select(
            fn=on_cloth_select,
            inputs=[page_slider],
            outputs=[pair_idx_input, selected_info]
        )
        
        run_single_btn.click(
            fn=run_inference_on_pair,
            inputs=[pair_idx_input, num_steps, guidance, seed_input, repaint_check, show_inter],
            outputs=[result_image, single_status]
        )
        
        run_batch_btn.click(
            fn=run_batch_inference,
            inputs=[batch_start, batch_end, batch_steps, batch_guidance, batch_seed, batch_repaint],
            outputs=[batch_status]
        )
    
    return demo


if __name__ == "__main__":
    demo = create_ui()
    
    # Get allowed paths from args
    temp_args = parse_args()
    allowed_paths = [
        temp_args.data_root_path,
        temp_args.output_dir,
        "/home/aura/VITON-HD",
        "/home/aura/DressCode",
        "/tmp"
    ]
    
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        allowed_paths=allowed_paths
    )
