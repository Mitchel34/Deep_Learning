import argparse
import copy
import inspect
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.utils.tensorboard as tb

from .models import ClassificationLoss, load_model, model_factory, save_model
from .utils import compute_accuracy, load_data


def train(
    exp_dir: str = "logs",
    model_name: str = "linear",
    num_epoch: int = 50,
    lr: float = 1e-3,
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 2024,
    **kwargs,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        print("CUDA not available, using CPU")
        device = torch.device("cpu")

    # set random seed so each run is deterministic
    torch.manual_seed(seed)
    np.random.seed(seed)

    # directory with timestamp to save tensorboard logs and model checkpoints
    log_dir = Path(exp_dir) / f"{model_name}_{datetime.now().strftime('%m%d_%H%M%S')}"
    logger = tb.SummaryWriter(log_dir)

    # note: the grader uses default kwargs, you'll have to bake them in for the final submission
    model_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in inspect.signature(model_factory[model_name].__init__).parameters
    }
    model = load_model(model_name, **model_kwargs)
    model = model.to(device)
    model.train()

    train_data = load_data("classification_data/train", shuffle=True, batch_size=batch_size, num_workers=num_workers)
    val_data = load_data("classification_data/val", shuffle=False, batch_size=batch_size, num_workers=num_workers)

    # create loss function and optimizer
    loss_func = ClassificationLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    global_step = 0
    metrics = {"train_acc": [], "val_acc": []}
    best_val_acc = float("-inf")
    best_state_dict = None

    # training loop
    for epoch in range(num_epoch):
        # clear metrics at beginning of epoch
        for key in metrics:
            metrics[key].clear()

        model.train()

        for img, label in train_data:
            img, label = img.to(device), label.to(device)

            optimizer.zero_grad()
            logits = model(img)
            loss = loss_func(logits, label)
            loss.backward()
            optimizer.step()

            train_acc = compute_accuracy(logits, label)
            metrics["train_acc"].append(train_acc.detach().cpu())
            logger.add_scalar("train_loss", loss.item(), global_step)

            global_step += 1

        # disable gradient computation and switch to evaluation mode
        with torch.inference_mode():
            model.eval()

            for img, label in val_data:
                img, label = img.to(device), label.to(device)

                logits = model(img)
                val_acc = compute_accuracy(logits, label)
                metrics["val_acc"].append(val_acc.cpu())

        # log average train and val accuracy to tensorboard
        epoch_train_acc = torch.stack(metrics["train_acc"]).mean()
        epoch_val_acc = torch.stack(metrics["val_acc"]).mean()

        epoch_step = max(global_step - 1, 0)
        logger.add_scalar("train_accuracy", epoch_train_acc.item(), epoch_step)
        logger.add_scalar("val_accuracy", epoch_val_acc.item(), epoch_step)

        if epoch_val_acc.item() > best_val_acc:
            best_val_acc = epoch_val_acc.item()
            best_state_dict = copy.deepcopy(model.state_dict())

        # print on first, last, every 10th epoch
        if epoch == 0 or epoch == num_epoch - 1 or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:2d} / {num_epoch:2d}: "
                f"train_acc={epoch_train_acc:.4f} "
                f"val_acc={epoch_val_acc:.4f}"
            )

    # save and overwrite the model in the root directory for grading
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    save_model(model)

    # save a copy of model weights in the log directory
    torch.save(model.state_dict(), log_dir / f"{model_name}.th")
    print(f"Model saved to {log_dir / f'{model_name}.th'}")
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--exp_dir", type=str, default="logs")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--num_epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2024)

    # optional: additional model hyperparamters
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_blocks", type=int, default=3)

    # pass all arguments to train
    train(**vars(parser.parse_args()))
