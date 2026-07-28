"""
inspect_pth.py - A utility to inspect PyTorch checkpoint (.pth) files.

This script loads a PyTorch checkpoint and provides a detailed, human-readable
report containing file information, object types, dictionary keys, tensor shapes,
and overall model statistics (like parameter counts and sizes).
"""

import argparse
import os
import sys
import json
from pathlib import Path

# Gracefully handle missing PyTorch dependency
try:
    import torch
except ImportError:
    print("Error: PyTorch is not installed. Please install it using 'pip install torch'.")
    sys.exit(1)

# Gracefully handle missing Rich dependency
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import print as rprint
except ImportError:
    print("Error: 'rich' library is not installed. Please install it using 'pip install rich'.")
    sys.exit(1)

# Initialize Rich console for colored output
console = Console()

def get_file_size_mb(file_path):
    """Returns the file size in Megabytes."""
    return os.path.getsize(file_path) / (1024 * 1024)

def format_shape(shape):
    """Formats a torch.Size object to a readable string like [64, 3, 3, 3]."""
    return f"[{', '.join(map(str, shape))}]"

def analyze_value(value):
    """Analyzes a Python object/tensor and returns its basic properties."""
    info = {"type": type(value).__name__}
    
    if isinstance(value, torch.Tensor):
        info["shape"] = list(value.shape)
        info["dtype"] = str(value.dtype)
        info["numel"] = value.numel()
        info["element_size"] = value.element_size()
    elif isinstance(value, (list, tuple, dict, set)):
        info["length"] = len(value)
        
    return info

def extract_model_state_dict(checkpoint):
    """Attempts to intelligently find the model state_dict within the checkpoint."""
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        
        # If the checkpoint is just a flat dictionary of tensors, it is likely the state_dict
        if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
            
    return None

def inspect_file(file_path, args):
    """Inspects a single PyTorch checkpoint file and returns a dictionary of findings."""
    result = {
        "file_path": file_path,
        "status": "success",
    }
    
    if not os.path.exists(file_path):
        result["status"] = "error"
        result["error"] = "File not found."
        return result
        
    result["file_size_mb"] = get_file_size_mb(file_path)
    
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # PyTorch 2.6+ restricts weights_only by default; we explicitly allow objects 
            # to inspect things like optimizer states safely.
            try:
                checkpoint = torch.load(file_path, map_location="cpu", weights_only=False)
            except TypeError:
                # Fallback for older PyTorch versions that do not have the weights_only argument
                checkpoint = torch.load(file_path, map_location="cpu")
            
        result["object_type"] = type(checkpoint).__name__
        
        if isinstance(checkpoint, dict):
            result["is_dict"] = True
            result["keys"] = {}
            
            # Analyze all top-level keys
            for k, v in checkpoint.items():
                result["keys"][k] = analyze_value(v)
                
            # Check for specific predefined keys common in training checkpoints
            expected_keys = ["model_state_dict", "optimizer_state_dict", "epoch", "loss", "scheduler_state_dict"]
            result["special_keys"] = {}
            for k in expected_keys:
                if k in checkpoint:
                    # Capture primitive values to show in summary
                    if isinstance(checkpoint[k], torch.Tensor) and checkpoint[k].numel() <= 1:
                        result["special_keys"][k] = checkpoint[k].item()
                    elif isinstance(checkpoint[k], (int, float, str, bool)):
                        result["special_keys"][k] = checkpoint[k]
                    else:
                        result["special_keys"][k] = f"<{type(checkpoint[k]).__name__}>"
                        
            # Extract and analyze layers if a state_dict is found
            state_dict = extract_model_state_dict(checkpoint)
            if state_dict and isinstance(state_dict, dict):
                result["layers"] = {}
                total_tensors = 0
                total_params = 0
                approx_size_bytes = 0
                
                for k, v in state_dict.items():
                    if isinstance(v, torch.Tensor):
                        total_tensors += 1
                        total_params += v.numel()
                        approx_size_bytes += v.numel() * v.element_size()
                        result["layers"][k] = analyze_value(v)
                        
                result["stats"] = {
                    "total_tensors": total_tensors,
                    "total_trainable_parameters": total_params,
                    "approx_model_size_mb": approx_size_bytes / (1024 * 1024)
                }
                
    except RuntimeError as e:
        result["status"] = "error"
        result["error"] = f"RuntimeError (Corrupted or incompatible format): {str(e)}"
    except Exception as e:
        result["status"] = "error"
        result["error"] = f"Error loading checkpoint: {str(e)}"
        
    return result

def print_rich_report(result, args):
    """Prints the inspection result to the terminal using rich formatting."""
    file_path = result["file_path"]
    
    if result["status"] == "error":
        console.print(Panel(f"[bold red]Error:[/bold red] {result['error']}", title=f"[bold red]Inspection Failed: {os.path.basename(file_path)}[/bold red]", border_style="red"))
        return
        
    # Main Panel Title
    title = f"[bold green]Checkpoint Inspection: {os.path.basename(file_path)}[/bold green]"
    
    # Basic Info Table
    info_table = Table(show_header=False, box=None)
    info_table.add_row("[bold cyan]File Path:[/bold cyan]", str(file_path))
    info_table.add_row("[bold cyan]File Size:[/bold cyan]", f"{result['file_size_mb']:.2f} MB")
    info_table.add_row("[bold cyan]Object Type:[/bold cyan]", result["object_type"])
    
    console.print(Panel(info_table, title=title, border_style="green"))
    
    if result.get("is_dict"):
        # Special Keys Panel (e.g., epoch, loss)
        if result.get("special_keys") and not args.layers:
            special_table = Table(title="Special Dictionary Entries", title_style="bold magenta", box=None)
            special_table.add_column("Key", style="cyan", no_wrap=True)
            special_table.add_column("Value / Type", style="yellow")
            
            for k, v in result["special_keys"].items():
                special_table.add_row(k, str(v))
                
            console.print(special_table)
            console.print()
            
        # Top-level keys Panel
        if result.get("keys") and not args.summary and not args.layers:
            keys_table = Table(title="Top-Level Keys", title_style="bold blue")
            keys_table.add_column("Key Name", style="cyan")
            keys_table.add_column("Data Type", style="green")
            keys_table.add_column("Details (Shape/Length)", style="yellow")
            
            for k, v in result["keys"].items():
                details = []
                if "shape" in v: details.append(f"Shape: {format_shape(v['shape'])}")
                if "length" in v: details.append(f"Length: {v['length']}")
                keys_table.add_row(k, v["type"], " | ".join(details) if details else "-")
                
            console.print(keys_table)
            console.print()

        # Model Layers Panel
        if result.get("layers") and not args.summary:
            layers_table = Table(title="Model Layers (state_dict)", title_style="bold cyan")
            layers_table.add_column("Layer Name", style="magenta")
            layers_table.add_column("Shape", style="green")
            layers_table.add_column("Data Type", style="yellow")
            
            for k, v in result["layers"].items():
                shape_str = f"torch.Size({format_shape(v['shape'])})" if "shape" in v else "-"
                dtype_str = v.get("dtype", "-")
                layers_table.add_row(k, shape_str, dtype_str)
                
            console.print(layers_table)
            console.print()
            
        # Model Stats Panel
        if result.get("stats") and not args.layers:
            stats = result["stats"]
            stats_text = Text()
            stats_text.append("Total Number of Tensors: ", style="bold cyan")
            stats_text.append(f"{stats['total_tensors']}\n", style="white")
            stats_text.append("Total Parameters: ", style="bold cyan")
            stats_text.append(f"{stats['total_trainable_parameters']:,}\n", style="white")
            stats_text.append("Approximate Model Size: ", style="bold cyan")
            stats_text.append(f"{stats['approx_model_size_mb']:.2f} MB", style="white")
            
            console.print(Panel(stats_text, title="[bold yellow]Model Statistics[/bold yellow]", border_style="yellow"))

def main():
    parser = argparse.ArgumentParser(description="Inspect PyTorch .pth checkpoint files.")
    parser.add_argument("files", nargs="*", help="Paths to .pth files to inspect.")
    parser.add_argument("--json", action="store_true", help="Output the report in JSON format.")
    parser.add_argument("--layers", action="store_true", help="Print only layer names and tensor shapes.")
    parser.add_argument("--summary", action="store_true", help="Print only high-level information and statistics.")
    
    args = parser.parse_args()
    
    # Default files if none provided
    if not args.files:
        args.files = [
            "outputs/checkpoints/best_model.pth",
            "outputs/checkpoints/last_model_state.pth"
        ]
        if not args.json:
            console.print("[yellow]No files provided. Inspecting default paths...[/yellow]\n")
            
    all_results = []
    
    for i, file_path in enumerate(args.files):
        result = inspect_file(file_path, args)
        all_results.append(result)
        
        if not args.json:
            print_rich_report(result, args)
            if i < len(args.files) - 1:
                console.print("\n" + "="*80 + "\n")
            
    if args.json:
        print(json.dumps(all_results, indent=4))

if __name__ == "__main__":
    main()
