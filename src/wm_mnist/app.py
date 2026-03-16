from wm import App
from wm_mnist.mnist_cnn import MnistCnn
from wm_mnist.mnist_mlp import MnistMlp

app = App.from_pyproject()
app.register(MnistCnn)
app.register(MnistMlp)

if __name__ == "__main__":
    app.cli()
