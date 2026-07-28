"""
inspect_nlp_pipeline.py - A utility to inspect the NLP preprocessing pipeline.
This script demonstrates the end-to-end process from semantic metadata generation
to DistilBERT embedding extraction and simulated multimodal fusion.
"""

import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path to allow importing project modules
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Graceful imports
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.markdown import Markdown
    from rich import print as rprint
except ImportError:
    print("Error: 'rich' library is not installed. Please install it with 'pip install rich'.")
    sys.exit(1)

console = Console()

try:
    import torch
    from nlp.encoder import SemanticEncoder
except ImportError as e:
    console.print(f"[red]Error importing torch or project NLP modules: {e}[/red]")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    console.print("[red]Error: PIL (Pillow) is not available. Please install it with 'pip install Pillow'.[/red]")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def find_image_path(image_name, class_label, dataset_dir="dataset"):
    """Attempts to locate the image in the dataset directory."""
    path = os.path.join(dataset_dir, class_label, image_name)
    if os.path.exists(path):
        return path
    
    # Fallback search
    for root, _, files in os.walk(dataset_dir):
        if image_name in files:
            return os.path.join(root, image_name)
    return None

def process_image(row, encoder, dataset_dir, save_report, output_dir):
    """Processes a single image record through the NLP inspection pipeline."""
    
    image_name = row.get("image_name", "Unknown")
    class_label = row.get("class_label", "Unknown")
    description = row.get("semantic_description", "No description available.")
    
    img_path = find_image_path(image_name, class_label, dataset_dir)
    img_dims = "Unknown (Image not found)"
    
    if img_path:
        try:
            with Image.open(img_path) as img:
                img_dims = f"{img.width}x{img.height}"
        except Exception as e:
            img_dims = f"Error loading image: {e}"
    else:
        img_path = "File not found"

    # ==========================================
    # 1. IMAGE INFORMATION
    # ==========================================
    info_table = Table(show_header=False, box=None)
    info_table.add_row("[bold cyan]Image filename:[/bold cyan]", str(image_name))
    info_table.add_row("[bold cyan]Dataset class:[/bold cyan]", str(class_label))
    info_table.add_row("[bold cyan]Image dimensions:[/bold cyan]", str(img_dims))
    info_table.add_row("[bold cyan]Image path:[/bold cyan]", str(img_path))
    
    console.print(Panel(info_table, title="[bold green]IMAGE INFORMATION[/bold green]", border_style="green"))

    # ==========================================
    # 2. GENERATED NLP METADATA
    # ==========================================
    meta_table = Table(show_header=False, box=None)
    skip_cols = ["image_name", "class_label", "semantic_description", "encoded_label", "split"]
    metadata_fields = {k: v for k, v in row.items() if k not in skip_cols and not pd.isna(v)}
    
    for k, v in metadata_fields.items():
        pretty_key = k.replace("_", " ").title() + ":"
        meta_table.add_row(f"[bold yellow]{pretty_key}[/bold yellow]", str(v))
        
    console.print(Panel(meta_table, title="[bold green]GENERATED NLP METADATA[/bold green]", border_style="green"))

    # ==========================================
    # 3. GENERATED DESCRIPTION
    # ==========================================
    console.print(Panel(f"[bold italic white]\"{description}\"[/bold italic white]", 
                        title="[bold green]GENERATED DESCRIPTION[/bold green]", border_style="green"))

    # ==========================================
    # 4. TOKENIZATION
    # ==========================================
    tokenizer = encoder.tokenizer
    tokens = tokenizer.tokenize(description)
    token_ids = tokenizer.encode(description, add_special_tokens=True)
    
    tok_table = Table(show_header=False, box=None)
    tok_table.add_row("[bold magenta]Input Text:[/bold magenta]", description)
    tok_table.add_row("[bold magenta]Tokens:[/bold magenta]", str(tokens))
    tok_table.add_row("[bold magenta]Token IDs:[/bold magenta]", str(token_ids))
    tok_table.add_row("[bold magenta]Number of Tokens:[/bold magenta]", str(len(tokens)))
    
    console.print(Panel(tok_table, title="[bold green]TOKENIZATION[/bold green]", border_style="green"))

    # ==========================================
    # 5. DISTILBERT EMBEDDING
    # ==========================================
    # We use the existing encoder to generate the 768-D embedding
    embedding_numpy = encoder.encode([description])[0] # Get the first (and only) embedding
    
    emb_shape = f"torch.Size([{len(embedding_numpy)}])"
    
    # First 20 values formatted
    first_20 = [f"{x:.4f}" for x in embedding_numpy[:20]]
    first_20_str = "[\n  " + ",\n  ".join(first_20) + ",\n  ...\n]"
    
    emb_mean = np.mean(embedding_numpy)
    emb_std = np.std(embedding_numpy)
    emb_min = np.min(embedding_numpy)
    emb_max = np.max(embedding_numpy)
    
    emb_table = Table(show_header=False, box=None)
    emb_table.add_row("[bold cyan]Embedding Shape:[/bold cyan]", emb_shape)
    emb_table.add_row("[bold cyan]First 20 Values:[/bold cyan]", first_20_str)
    emb_table.add_row("[bold cyan]Embedding Mean:[/bold cyan]", f"{emb_mean:.4f}")
    emb_table.add_row("[bold cyan]Embedding Std:[/bold cyan]", f"{emb_std:.4f}")
    emb_table.add_row("[bold cyan]Embedding Min:[/bold cyan]", f"{emb_min:.4f}")
    emb_table.add_row("[bold cyan]Embedding Max:[/bold cyan]", f"{emb_max:.4f}")
    
    console.print(Panel(emb_table, title="[bold green]DISTILBERT EMBEDDING[/bold green]", border_style="green"))

    # ==========================================
    # 6. FUSION INPUT
    # ==========================================
    # Simulating what happens in MultimodalFusion (models/multimodal_fusion.py)
    # The CNN bottleneck output is (Batch, 1024, 8, 8)
    # DistilBERT (768) is projected to (128) by MetadataProjectionNetwork
    # Then expanded to (128, 8, 8) and fused to yield (1152, 8, 8)
    
    fusion_table = Table(show_header=False, box=None)
    fusion_table.add_row("[bold yellow]CNN Feature Shape:[/bold yellow]", "(Batch_Size, 1024, 8, 8)")
    fusion_table.add_row("[bold yellow]Text Embedding Shape (Projected):[/bold yellow]", "(Batch_Size, 128)")
    fusion_table.add_row("[bold yellow]Expanded Embedding Shape:[/bold yellow]", "(Batch_Size, 128, 8, 8)")
    fusion_table.add_row("[bold yellow]Final Fused Tensor Shape:[/bold yellow]", "(Batch_Size, 1152, 8, 8)")
    
    console.print(Panel(fusion_table, title="[bold green]FUSION INPUT[/bold green]", border_style="green"))

    # ==========================================
    # 7. SAVE REPORT
    # ==========================================
    if save_report:
        report_path = os.path.join(output_dir, f"nlp_inspection_report_{image_name}.md")
        
        md_content = f"""# NLP Inspection Report: {image_name}

## Original Image
Path: `{img_path}`
Dimensions: `{img_dims}`
Class: `{class_label}`

## Metadata
"""
        for k, v in metadata_fields.items():
            pretty_key = k.replace("_", " ").title()
            md_content += f"- **{pretty_key}**: {v}\n"
            
        md_content += f"""
## Description
> {description}

## Tokenization
- **Number of Tokens**: {len(tokens)}
- **Tokens**: `{tokens}`
- **Token IDs**: `{token_ids}`

## Embedding Statistics
- **Shape**: `{emb_shape}`
- **Mean**: `{emb_mean:.6f}`
- **Std**: `{emb_std:.6f}`
- **Min**: `{emb_min:.6f}`
- **Max**: `{emb_max:.6f}`

## Tensor Shapes (Simulated Fusion)
- **CNN Feature Shape**: `(B, 1024, 8, 8)`
- **Projected Text Embedding**: `(B, 128)`
- **Expanded Embedding**: `(B, 128, 8, 8)`
- **Final Fused Tensor**: `(B, 1152, 8, 8)`
"""
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            console.print(f"[bold cyan]Report saved to:[/bold cyan] {report_path}")
        except Exception as e:
            console.print(f"[bold red]Failed to save report:[/bold red] {e}")

    # ==========================================
    # 8. OPTIONAL VISUALIZATION
    # ==========================================
    if MATPLOTLIB_AVAILABLE and img_path != "File not found":
        try:
            fig = plt.figure(figsize=(12, 5))
            
            # Left Subplot: Image + Description
            ax1 = plt.subplot(1, 2, 1)
            img = Image.open(img_path)
            ax1.imshow(img)
            ax1.axis('off')
            ax1.set_title(f"Class: {class_label}", fontweight='bold')
            
            # Wrap text to fit
            import textwrap
            wrapped_text = textwrap.fill(description, width=50)
            ax1.text(0.5, -0.1, wrapped_text, size=10, ha="center", va="top", 
                     transform=ax1.transAxes, style='italic',
                     bbox=dict(boxstyle="round", ec=(1., 0.5, 0.5), fc=(1., 0.8, 0.8), alpha=0.3))
            
            # Right Subplot: Embedding Histogram
            ax2 = plt.subplot(1, 2, 2)
            ax2.hist(embedding_numpy, bins=50, color='skyblue', edgecolor='black')
            ax2.set_title("768-D DistilBERT Embedding Distribution", fontweight='bold')
            ax2.set_xlabel("Value")
            ax2.set_ylabel("Frequency")
            ax2.grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            
            if save_report:
                plot_path = os.path.join(output_dir, f"nlp_inspection_viz_{image_name}.png")
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                console.print(f"[bold cyan]Visualization saved to:[/bold cyan] {plot_path}")
            
            plt.show()
        except Exception as e:
            console.print(f"[red]Error during visualization: {e}[/red]")


def main():
    parser = argparse.ArgumentParser(description="Inspect the NLP pipeline of the Haze project.")
    parser.add_argument("--image", type=str, help="Specific image filename to inspect (must be in metadata.csv)")
    parser.add_argument("--random", type=int, default=5, help="Number of random images to inspect (default: 5)")
    parser.add_argument("--dataset", type=str, default="dataset", help="Path to the dataset directory")
    parser.add_argument("--metadata", type=str, default="metadata_text.csv", help="Path to the metadata CSV")
    parser.add_argument("--save", action="store_true", help="Save the output reports to disk")
    
    args = parser.parse_args()

    console.print(Panel("[bold cyan]Initializing NLP Pipeline Inspection...[/bold cyan]", border_style="cyan"))
    
    # 1. Load Metadata
    metadata_path = args.metadata
    if not os.path.exists(metadata_path):
        console.print(f"[yellow]Warning: '{metadata_path}' not found. Looking for 'metadata.csv' instead...[/yellow]")
        metadata_path = "metadata.csv"
        if not os.path.exists(metadata_path):
            console.print("[red]Error: Could not find any metadata CSV file. Run preprocessing first.[/red]")
            sys.exit(1)
            
    try:
        df = pd.read_csv(metadata_path)
    except Exception as e:
        console.print(f"[red]Error reading CSV: {e}[/red]")
        sys.exit(1)
        
    # Ensure description column exists
    if "semantic_description" not in df.columns:
        console.print("[red]Error: 'semantic_description' column not found in metadata. Run phase 5 (metadata_text_generator) first.[/red]")
        sys.exit(1)

    # 2. Setup output dir
    output_dir = "outputs"
    if args.save:
        os.makedirs(output_dir, exist_ok=True)

    # 3. Load NLP Encoder
    console.print("[cyan]Loading Semantic Encoder (DistilBERT)...[/cyan]")
    try:
        # Prevent SemanticEncoder from printing to stdout during initialization if needed
        encoder = SemanticEncoder()
    except Exception as e:
        console.print(f"[red]Failed to initialize SemanticEncoder: {e}[/red]")
        sys.exit(1)
        
    # 4. Select rows
    selected_rows = []
    if args.image:
        row = df[df["image_name"] == args.image]
        if row.empty:
            console.print(f"[red]Error: Image '{args.image}' not found in {metadata_path}.[/red]")
            sys.exit(1)
        selected_rows.append(row.iloc[0])
    else:
        # Select N random rows
        sample_size = min(args.random, len(df))
        selected_rows = [df.iloc[i] for i in random.sample(range(len(df)), sample_size)]
        
    # 5. Process
    for idx, row in enumerate(selected_rows):
        console.print(f"\n[bold white on blue] --- Inspecting Image {idx+1}/{len(selected_rows)} --- [/bold white on blue]")
        process_image(row, encoder, args.dataset, args.save, output_dir)
        
    console.print("\n[bold green]Inspection Complete.[/bold green]")

if __name__ == "__main__":
    main()
