from pydantic import BaseModel
from wm import Experiment


# cache test v2
class MnistCnn(Experiment):
    name = "mnist_cnn"
    gpu = "T4"

    class Config(BaseModel):
        lr: float = 1e-3
        batch_size: int = 64
        epochs: int = 5
        num_filters: int = 32
        dropout: float = 0.25

    @staticmethod
    def run(config: "MnistCnn.Config", wandb_run) -> None:
        import torch
        import torch.nn as nn
        import torch.optim as optim

        from wm_mnist.data import get_mnist_loaders
        from wm_mnist.models import CNN

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_loader, val_loader = get_mnist_loaders(config.batch_size)

        model = CNN(config.num_filters, config.dropout).to(device)
        optimizer = optim.Adam(model.parameters(), lr=config.lr)
        criterion = nn.CrossEntropyLoss()

        wandb_run.define_metric("batch_step")
        wandb_run.define_metric("batch_*", step_metric="batch_step")
        wandb_run.define_metric("epoch")
        wandb_run.define_metric("epoch_*", step_metric="epoch")

        step = 0
        for epoch in range(1, config.epochs + 1):
            model.train()
            total_loss, correct, total = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                batch_loss = loss.item()
                batch_acc = (logits.argmax(1) == y).float().mean().item()
                wandb_run.log({"batch_loss": batch_loss, "batch_acc": batch_acc, "batch_step": step})
                step += 1
                total_loss += batch_loss * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                total += len(y)
            train_loss, train_acc = total_loss / total, correct / total

            model.eval()
            total_loss, correct, total = 0.0, 0, 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    loss = criterion(logits, y)
                    total_loss += loss.item() * len(y)
                    correct += (logits.argmax(1) == y).sum().item()
                    total += len(y)
            val_loss, val_acc = total_loss / total, correct / total

            print(f"Epoch {epoch}/{config.epochs} — train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")

            wandb_run.log({
                "epoch_train_loss": train_loss,
                "epoch_train_acc": train_acc,
                "epoch_val_loss": val_loss,
                "epoch_val_acc": val_acc,
                "epoch": epoch,
            })
