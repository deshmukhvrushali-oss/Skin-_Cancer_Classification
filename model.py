"""Model factory for the HAM10000 educational classifier."""
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def build_model(num_classes: int = len(CLASS_NAMES), pretrained: bool = True):
    """Create EfficientNet-B0 with a task-specific classification head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
