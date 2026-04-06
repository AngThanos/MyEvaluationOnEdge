import matplotlib.pyplot as plt
import torch


def plot(image, path=None):
    image = image.squeeze(0).mean(0).detach().numpy()

    plt.figure()
    plt.imshow(image)
    plt.axis("off")

    if path:
        plt.savefig(path, bbox_inches="tight", pad_inches=0, dpi=300)
    else:
        plt.show()


def shuffle_channel(x):
    C1, C2 = torch.chunk(x, 2, dim=1)
    out = torch.cat((C2, C1), dim=1)

    return out
