from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet


class ResNet18(ResNet):
    """Torchvision ResNet-18 with a full-resolution stem for 32 × 32 inputs."""

    def __init__(self, num_classes: int, input_channels: int = 3):
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.maxpool = nn.Identity()

    @property
    def input_conv(self) -> nn.Module:
        return self.conv1

    @staticmethod
    def block_name(layer: str) -> str:
        stage = layer.partition(".")[0]
        if stage in ("conv1", "bn1"):
            return "stem"
        return "classifier" if stage == "fc" else stage
