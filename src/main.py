import typer
from pathlib import Path
from typing import Optional, List
from tqdm import tqdm
from collections import defaultdict

from src.config import Config
from src.utils import setup_logging, create_dirs, save_json_metadata
from src.pipeline import PhotoCarnetPipeline

app = typer.Typer()

@app.command()
def process(
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to a YAML configuration file."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory containing input images."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Directory to save processed images."),
    error_dir: Optional[Path] = typer.Option(None, "--error-dir", "-e", help="Directory to save images that failed processing."),
    output_size: Optional[str] = typer.Option(None, "--size", "-s", help="Output image size, e.g., '600x800'."),
    aspect_ratio: Optional[str] = typer.Option(None, "--ratio", "-r", help="Output aspect ratio, e.g., '3:4' or '4:5'."),
    output_format: Optional[str] = typer.Option(None, "--format", "-f", help="Output image format, e.g., 'jpg' or 'png'."),
    expand_top_ratio: Optional[float] = typer.Option(None, "--top-margin", help="Ratio of face height to expand top margin."),
    expand_bottom_ratio: Optional[float] = typer.Option(None, "--bottom-margin", help="Ratio of face height to expand bottom margin."),
    expand_sides_ratio: Optional[float] = typer.Option(None, "--side-margin", help="Ratio of face width to expand side margins."),
    min_headroom_ratio: Optional[float] = typer.Option(None, "--min-headroom", help="Minimum headroom ratio in the final image."),
):
    """Process images in the input directory to create passport-style photos."""
    
    # Load configuration
    config = Config(config_path)

    # Override config with CLI arguments if provided
    if input_dir: config.input_dir = input_dir
    if output_dir: config.output_dir = output_dir
    if error_dir: config.error_dir = error_dir
    if output_size:
        w, h = map(int, output_size.split("x"))
        config.output_size = (w, h)
    if aspect_ratio: config.aspect_ratio = aspect_ratio
    if output_format: config.output_format = output_format
    if expand_top_ratio: config.expand_top_ratio = expand_top_ratio
    if expand_bottom_ratio: config.expand_bottom_ratio = expand_bottom_ratio
    if expand_sides_ratio: config.expand_sides_ratio = expand_sides_ratio
    if min_headroom_ratio: config.min_headroom_ratio = min_headroom_ratio

    # Create necessary directories
    create_dirs(config)

    # Setup logging
    logger = setup_logging(config.logs_dir)
    logger.info("Starting photo carnet processing pipeline.")
    logger.info(f"Configuration: {config.to_dict()}")

    pipeline = PhotoCarnetPipeline(config)

    image_files = [f for f in config.input_dir.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']]
    
    results = []
    error_summary = defaultdict(int)

    for image_file in tqdm(image_files, desc="Processing images"):
        logger.info(f"Processing {image_file.name}...")
        result = pipeline.process_image(image_file)
        results.append(result)
        if result["status"] == "error":
            error_summary[result["error_reason"]] += 1

    logger.info("Processing complete.")

    # Print summary
    typer.echo("\n--- Processing Summary ---")
    ok_count = sum(1 for r in results if r["status"] == "ok")
    error_count = sum(1 for r in results if r["status"] == "error")
    typer.echo(f"Processed OK: {ok_count}")
    typer.echo(f"Sent to Error: {error_count}")
    if error_count > 0:
        typer.echo("Error Reasons:")
        for reason, count in error_summary.items():
            typer.echo(f"  - {reason}: {count} images")
    typer.echo("--------------------------")

@app.command()
def analyze(
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to a YAML configuration file."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory containing input images."),
):
    """Analyze images and extract face metadata to JSON."""
    typer.echo("Analyze command not yet implemented.")

@app.command()
def crop(
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to a YAML configuration file."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory containing input images."),
):
    """Crop faces using existing JSON metadata."""
    typer.echo("Crop command not yet implemented.")

@app.command()
def segment(
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to a YAML configuration file."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory containing input images."),
):
    """Segment background using existing JSON metadata."""
    typer.echo("Segment command not yet implemented.")

@app.command()
def all(
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to a YAML configuration file."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory containing input images."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Directory to save processed images."),
    error_dir: Optional[Path] = typer.Option(None, "--error-dir", "-e", help="Directory to save images that failed processing."),
    output_size: Optional[str] = typer.Option(None, "--size", "-s", help="Output image size, e.g., '600x800'."),
    aspect_ratio: Optional[str] = typer.Option(None, "--ratio", "-r", help="Output aspect ratio, e.g., '3:4' or '4:5'."),
    output_format: Optional[str] = typer.Option(None, "--format", "-f", help="Output image format, e.g., 'jpg' or 'png'."),
    expand_top_ratio: Optional[float] = typer.Option(None, "--top-margin", help="Ratio of face height to expand top margin."),
    expand_bottom_ratio: Optional[float] = typer.Option(None, "--bottom-margin", help="Ratio of face height to expand bottom margin."),
    expand_sides_ratio: Optional[float] = typer.Option(None, "--side-margin", help="Ratio of face width to expand side margins."),
    min_headroom_ratio: Optional[float] = typer.Option(None, "--min-headroom", help="Minimum headroom ratio in the final image."),
):
    """Run the complete pipeline (default action)."""
    process(
        config_path=config_path,
        input_dir=input_dir,
        output_dir=output_dir,
        error_dir=error_dir,
        output_size=output_size,
        aspect_ratio=aspect_ratio,
        output_format=output_format,
        expand_top_ratio=expand_top_ratio,
        expand_bottom_ratio=expand_bottom_ratio,
        expand_sides_ratio=expand_sides_ratio,
        min_headroom_ratio=min_headroom_ratio,
    )

if __name__ == "__main__":
    app()
