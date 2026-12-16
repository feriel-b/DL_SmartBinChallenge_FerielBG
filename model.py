"""The model: which network, how images enter it, how it is saved. m2""" 
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1: adapt the network to our 5 classes.
    #   a) Replace its last layer by a new nn.Linear with len(CLASSES) outputs.
    #      ResNet-18 ends with model.fc, the two others with model.classifier[-1]. Use print(model) to look inside.
    #   b) Choose what to train: freeze everything except your new layer (fast), or leave more layers free (slower).
    #   Later, come back and change what you like: dropout, a bigger head, more free layers...
    for p in model.parameters():
        p.requires_grad = False                                  # b) freeze the pretrained backbone
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))  # a) new head (trainable by default)
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, len(CLASSES))

    return model


def view_probabilities(model, batch, single=None):
    """Average predictions across the original, flipped and rotated views."""
    original = model(batch).softmax(1) if single is None else single
    rotated = batch.rot90(1, (-2, -1))
    total = original
    for view in (batch.flip((-1,)), rotated, rotated.flip((-1,))):
        total = total + model(view).softmax(1)
    return total / 4


def material_features(encoder, images):
    """Combine texture correlations with pooled features from the ImageNet backbone."""
    features = []
    for index, block in enumerate(encoder):
        images = block(images)
        if index in (3, 8, 11):
            maps = images.flatten(2)
            gram = maps @ maps.transpose(1, 2) / maps.size(2)
            signed_root = gram.sign() * gram.abs().sqrt()
            features.append(nn.functional.normalize(signed_root.flatten(1)))
    pooled = images.mean(dim=(2, 3))
    features.append(nn.functional.normalize(pooled))
    return nn.functional.normalize(torch.cat(features, dim=1))


def material_descriptor(encoder, batch):
    original = material_features(encoder, batch)
    flipped = material_features(encoder, batch.flip((-1,)))
    return nn.functional.normalize(original + flipped)

def batch_probabilities(model, batch):
    if getattr(model, "average_views", False):
        base = view_probabilities(model, batch)
    else:
        base = model(batch).softmax(1)
    if hasattr(model, "texture_encoder"):
        descriptor = material_descriptor(model.texture_encoder, batch)
        texture = (descriptor @ model.texture_weights / 0.15).softmax(1)
        return (base + texture) / 2
    return base


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    #   a) Apply eval_transform to each image and stack the results into one batch.
    #   b) Give the batch to the model, then turn its outputs into probabilities that sum to 1 for each image.
    device = next(model.parameters()).device
    batch = torch.stack([eval_transform(img) for img in images]).to(device)
    return batch_probabilities(model, batch).cpu()


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict(), "average_views": getattr(model, "average_views", False)}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(saved["name"], pretrained=False)
    state = saved["weights"]
    if "texture_weights" in state:
        model.texture_encoder = build_model("mobilenet_v3_small", pretrained=False).features
        model.register_buffer("texture_weights", torch.empty_like(state["texture_weights"]))
    model.load_state_dict(state)
    model.backbone_name = saved["name"]
    model.average_views = saved.get("average_views", False)
    return model.eval()