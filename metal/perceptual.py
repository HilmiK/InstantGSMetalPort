"""LPIPS, the perceptual distance between two images, from the network of the CUDA version. Lower is better."""
import os
import pickle
from collections import OrderedDict
import numpy as np

LINEAR_WEIGHTS = "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth"


class OldWeights(pickle.Unpickler):
    """Reads the tensors of a file from before torch 1.6, and refuses everything else that a pickle could run."""
    allowed = {("collections", "OrderedDict"): OrderedDict, ("torch", "FloatStorage"): "<f4",
               ("torch._utils", "_rebuild_tensor_v2"): lambda storage, offset, shape, *_: (*storage, offset, shape)}

    def find_class(self, module, name):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"the weights file asks for {module}.{name}")
        return self.allowed[module, name]

    def persistent_load(self, identity):
        _, number_type, key, *_ = identity
        return key, number_type


def read_old_weights(path):
    """The float tensors of the file by name, as arrays. Each is taken to be contiguous."""
    with open(path, "rb") as file:
        for _ in range(3):  # a magic number, the version and the machine
            OldWeights(file).load()
        tensors, keys = OldWeights(file).load(), OldWeights(file).load()
        storages = {}
        for key in keys:
            count = int(np.frombuffer(file.read(8), "<i8")[0])
            storages[key] = file.read(4 * count)
    return {name: np.frombuffer(storages[key], number_type, int(np.prod(shape)), 4 * offset).reshape(shape)
            for name, (key, number_type, offset, shape) in tensors.items()}


def network():
    """The network and the torch device it is on. Its weights are downloaded the first time."""
    import torch
    import lpipsPyTorch

    def linear_weights():
        path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(LINEAR_WEIGHTS))
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.hub.download_url_to_file(LINEAR_WEIGHTS, path, progress=False)
        return {name: torch.tensor(values) for name, values in read_old_weights(path).items()}

    lpipsPyTorch.vgg_linear_weights = linear_weights  # its own loader fails on this old file with recent versions of torch
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return lpipsPyTorch.LPIPS().to(device), device


def load_lpips():
    """A function that scores two H x W x 3 images, and None; or None and why there is no score."""
    try:
        distance, device = network()
        import torch
    except Exception as error:  # whatever goes wrong here must not lose the other scores of a training
        return None, f"not computed: {error}"

    def score(image, target):
        with torch.no_grad():
            pair = [torch.tensor(picture, dtype=torch.float32, device=device).permute(2, 0, 1)[None]
                    for picture in (image, target)]
            return float(distance(*pair))

    return score, None
