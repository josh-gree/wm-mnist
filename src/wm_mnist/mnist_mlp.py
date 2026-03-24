from pydantic import BaseModel
from wm import Experiment


class MnistMlp(Experiment):
    name = "mnist_mlp"

    class Config(BaseModel):
        lr: float = 1e-3
        batch_size: int = 64
        epochs: int = 5
        hidden_dim: int = 128
        dropout: float = 0.2

    @staticmethod
    def run(config: "MnistMlp.Config", wandb_run, run_dir) -> None:
        import torch
        import torch.nn as nn
        import torch.optim as optim

        from wm_mnist.data import get_mnist_loaders
        from wm_mnist.models import MLP

        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        train_loader, val_loader = get_mnist_loaders(config.batch_size)

        model = MLP(config.hidden_dim, config.dropout)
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

            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()},
                checkpoint_dir / f"epoch_{epoch:03d}.pt",
            )

        torch.save(model.state_dict(), run_dir / "model_final.pt")
