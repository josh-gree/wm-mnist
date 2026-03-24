from pathlib import Path

import click
import modal

from wm import App
from wm_mnist.mnist_cnn import MnistCnn
from wm_mnist.mnist_mlp import MnistMlp

app = App.from_pyproject()
app.register(MnistCnn)
app.register(MnistMlp)


@app.cli.command("prepare-data")
@click.option("--force", is_flag=True, default=False, help="Skip confirmation prompt")
def prepare_data(force):
    """Create the mnist-data volume and download the MNIST dataset into it."""
    volume_name = app._project.volume
    if not volume_name:
        click.echo("No volume configured in pyproject.toml.")
        return

    click.echo(f"Volume: {volume_name}")
    if not force:
        click.confirm("Continue?", abort=True)

    modal_app = modal.App("wm-mnist-prepare-data")
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    image = modal.Image.debian_slim().pip_install("torch", "torchvision")

    @modal_app.function(image=image, volumes={"/data": vol}, serialized=True)
    def download():
        from torchvision import datasets, transforms
        datasets.MNIST("/data", train=True, download=True, transform=transforms.ToTensor())
        datasets.MNIST("/data", train=False, download=True, transform=transforms.ToTensor())
        vol.commit()
        print("MNIST downloaded.")

    click.echo("Downloading MNIST into Modal volume...")
    with modal.enable_output():
        with modal_app.run():
            download.remote()
    click.echo("Done.")


if __name__ == "__main__":
    app.cli()
