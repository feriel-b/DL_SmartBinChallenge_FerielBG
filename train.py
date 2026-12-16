"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import argparse
import hashlib
from pathlib import Path
import os
from tempfile import NamedTemporaryFile, TemporaryDirectory
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, build_model, eval_transform, load_model, save_model, view_probabilities, material_descriptor, batch_probabilities

# Your settings: change them, and write down what each change gives.
MODEL = "mobilenet_v3_small"        # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# TO_DO 5: data augmentation. With 100 images per class, this matters.
#   For now, training images are not changed at all. Build your own T.Compose([...]) with random changes,
#   and end it with the same ToTensor and Normalize as eval_transform (see model.py).
# Switch this on for a second run using the same validation split.
USE_AUGMENTATION = False
train_transform = T.Compose([
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.15, contrast=0.15),
    eval_transform,
]) if USE_AUGMENTATION else eval_transform


def make_loaders(val_share=0.2, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck."""
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE))


def train_one_epoch(model, loader, optimizer, loss_fn, freeze_batch_norm=False):
    """One pass over the training images. Return the average loss."""
    model.train()
    if freeze_batch_norm:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        #   Reset the gradients, compute the outputs and the loss, backpropagate, update the weights.
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: add to `correct` the number of images whose highest output is the right class.
        correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)


def fine_tune(name=MODEL, checkpoint="model.pt"):
    """Continue from the best baseline saved by the first training phase."""
    torch.set_num_threads(4)
    torch.manual_seed(0)
    train_loader, val_loader = make_loaders()
    train_loader.dataset.dataset.transform = T.Compose([
        T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        eval_transform,
    ])
    model = load_model(checkpoint).to(DEVICE)
    best = evaluate(model, val_loader)
    if name == "resnet18":
        last_blocks, head = model.layer4, model.fc
    else:
        last_blocks, head = model.features[-4:], model.classifier
    last_blocks.requires_grad_(True)
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": last_blocks.parameters(), "lr": 0.00015},
        {"params": head.parameters(), "lr": 0.0006},
    ], weight_decay=0.01)
    epochs = 10
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optimizer, loss_fn, freeze_batch_norm=True)
        schedule.step()
        accuracy = evaluate(model, val_loader)
        if accuracy > best:
            best = accuracy
            save_model(model, name, checkpoint)
        print(f"Fine-tuning {epoch}/{epochs}: validation {accuracy:.1%}")
    print(f"Best validation accuracy across both phases: {best:.1%}")


@torch.inference_mode()
def compare_views(model, loader):
    model.eval()
    single_hits = multi_hits = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        single = model(images).softmax(1)
        multi = view_probabilities(model, images, single)
        single_hits += (single.argmax(1) == labels).sum().item()
        multi_hits += (multi.argmax(1) == labels).sum().item()
    return single_hits / len(loader.dataset), multi_hits / len(loader.dataset)


@torch.inference_mode()
def deployed_accuracy(model, loader):
    model.eval()
    correct = 0
    for images, labels in loader:
        prediction = batch_probabilities(model, images.to(DEVICE)).argmax(1)
        correct += (prediction.cpu() == labels).sum().item()
    return correct / len(loader.dataset)


@torch.inference_mode()
def add_texture_classifier(checkpoint="model.pt"):
    """Fit texture scores on training photos and compare on the fixed validation split."""
    torch.set_num_threads(4)
    torch.manual_seed(0)
    train, val = make_loaders()
    train.dataset.dataset.transform = eval_transform
    checkpoint = Path(checkpoint)
    initial_hash = hashlib.sha256(checkpoint.read_bytes()).digest()
    model = load_model(checkpoint).to(DEVICE)
    before = deployed_accuracy(model, val)
    encoder = build_model("mobilenet_v3_small").features.to(DEVICE).eval()
    descriptors, targets = [], []
    for images, labels in train:
        descriptors.append(material_descriptor(encoder, images.to(DEVICE)))
        targets.append(labels.to(DEVICE))
    x = torch.cat(descriptors)
    y = nn.functional.one_hot(torch.cat(targets), len(CLASSES)).float()
    # Solve a 400 x 400 ridge regression system, one row per training photo.
    kernel = x @ x.T + 0.15 * torch.eye(len(x), device=DEVICE)
    weights = x.T @ torch.linalg.solve(kernel, y)
    model.texture_encoder = encoder
    model.register_buffer("texture_weights", weights)
    after = deployed_accuracy(model, val)
    print(f"Current checkpoint {before:.1%}; with texture classifier {after:.1%}")
    if after > before:
        if hashlib.sha256(checkpoint.read_bytes()).digest() != initial_hash:
            raise RuntimeError("Checkpoint changed during the experiment; finish the other training run first.")
        with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as tmp:
            path = tmp.name
        try:
            save_model(model, model.backbone_name, path)
            os.replace(path, checkpoint)
        finally:
            if os.path.exists(path):
                os.remove(path)


def improve():
    """Test extra views and then fine-tune the whole network from the best checkpoint."""
    torch.set_num_threads(4)
    torch.manual_seed(7)
    train_loader, val_loader = make_loaders()
    train_loader.dataset.dataset.transform = T.Compose([
        T.RandomResizedCrop(224, scale=(0.70, 1.0), ratio=(0.85, 1.18)),
        T.RandomHorizontalFlip(),
        T.RandomChoice([T.RandomRotation((0, 0)), T.RandomRotation((90, 90))]),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        eval_transform,
    ])
    model = load_model().to(DEVICE)
    incumbent = deployed_accuracy(model, val_loader)
    if hasattr(model, "texture_encoder"):
        del model.texture_encoder
        del model.texture_weights
    single, multi = compare_views(model, val_loader)
    best = incumbent
    print(f"Current weights: single view {single:.1%}, four views {multi:.1%}")
    if max(single, multi) > best:
        model.average_views = multi > single
        best = max(single, multi)
        save_model(model, model.backbone_name)

    model.requires_grad_(True)
    head = model.fc if model.backbone_name == "resnet18" else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": 0.00010},
        {"params": head.parameters(), "lr": 0.00025},
    ], weight_decay=0.01)
    epochs = 12
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optimizer, loss_fn, freeze_batch_norm=True)
        schedule.step()
        single, multi = compare_views(model, val_loader)
        if max(single, multi) > best:
            best = max(single, multi)
            model.average_views = multi > single
            save_model(model, model.backbone_name)
        print(f"Full fine-tuning {epoch}/{epochs}: single {single:.1%}, four views {multi:.1%}, best {best:.1%}")


def main(name=MODEL, checkpoint="model.pt"):
    torch.manual_seed(0)
    train_loader, val_loader = make_loaders()
    model = build_model(name).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{name} on {DEVICE}: {sum(p.numel() for p in trainable):,} parameters to train")
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        accuracy = evaluate(model, val_loader)
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, name, checkpoint)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    print(f"Baseline validation accuracy: {best:.1%}")
    fine_tune(name, checkpoint)


def compare_efficientnet():
    """Run the existing two-phase recipe on the same split, preserving the incumbent."""
    torch.set_num_threads(4)
    active = Path("model.pt")
    original_hash = hashlib.sha256(active.read_bytes()).digest()
    _, validation = make_loaders()
    baseline = deployed_accuracy(load_model(active).to(DEVICE), validation)
    print(f"Current model: {baseline:.1%}", flush=True)
    with TemporaryDirectory(dir=active.parent) as workspace:
        candidate = Path(workspace) / "candidate.pt"
        main("efficientnet_b0", candidate)
        accuracy = deployed_accuracy(load_model(candidate).to(DEVICE), validation)
        print(f"EfficientNet-B0 {accuracy:.1%} | current model {baseline:.1%}")
        if hashlib.sha256(active.read_bytes()).digest() != original_hash:
            print("Another run changed model.pt during training. Keeping that checkpoint.")
        elif accuracy > baseline:
            os.replace(candidate, active)
            print("Saved EfficientNet-B0 as model.pt.")
        else:
            print("Keeping the current model.pt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--efficientnet", action="store_true", help="Compare EfficientNet-B0 against the current checkpoint")
    mode.add_argument("--texture", action="store_true", help="Fit and compare a texture classifier")
    mode.add_argument("--improve", action="store_true", help="Continue from the current model.pt")
    args = parser.parse_args()
    if args.efficientnet:
        compare_efficientnet()
    elif args.texture:
        add_texture_classifier()
    elif args.improve:
        improve()
    else:
        main()
        improve()
        add_texture_classifier()
