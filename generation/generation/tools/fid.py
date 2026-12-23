"""FID and Inception Score of a sample file, with PyTorch (the metric of the paper's training curves).

    python tools/fid.py --samples out/hc_10k.npz --ref VIRTUAL_imagenet256_labeled.npz

--samples: npz of sample.py --npz (arr_0 uint8 (N, 256, 256, 3)). --ref: any npz with "mu" and "sigma"; the paper uses the
ImageNet training-set statistics stored in the 256x256 reference batch of openai/guided-diffusion.

Features and logits come from torch-fidelity's InceptionV3 (`pip install torch-fidelity`; it downloads the network weights
on first use, or pass --weights). FID uses the 2048-d pool features; the Inception Score is averaged over consecutive
splits of 5000 samples, as in the ADM evaluator.

FID depends on the number of samples: FID-10K is higher than FID-50K, and the two must not be compared. The FID-50K values of
the paper's table come from the original ADM evaluator (TensorFlow), not from this script. inception_score follows that
evaluator (openai/guided-diffusion, MIT licence, Copyright (c) 2021 OpenAI; see LICENSE).
"""
import argparse
import json

import numpy as np
import torch


@torch.inference_mode()
def inception_features(images, weights=None, device="cuda", batch=250):
    """uint8 (N, H, W, 3) -> float64 pool features (N, 2048) and logits without bias (N, 1008)."""
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"],
                                      feature_extractor_weights_path=weights).to(device).eval()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    pool, logits = [], []
    for i in range(0, len(images), batch):
        f, l = net(torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).to(device).permute(0, 3, 1, 2))
        pool.append(f.double().cpu().numpy())
        logits.append(l.double().cpu().numpy())
    return np.concatenate(pool), np.concatenate(logits)


def frechet_distance(mu1, sigma1, mu2, sigma2):
    """|mu1 - mu2|^2 + tr(sigma1) + tr(sigma2) - 2 tr((sigma1 sigma2)^(1/2)), with the last trace taken from the
    eigenvalues of the symmetric matrix sigma1^(1/2) sigma2 sigma1^(1/2)."""
    w, v = np.linalg.eigh(sigma1)
    root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    eig = np.linalg.eigvalsh(root @ sigma2 @ root)
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.sqrt(np.clip(eig, 0, None)).sum())


def inception_score(logits, split=5000):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    scores = []
    for i in range(0, len(p), split):
        q = p[i:i + split]
        kl = q * (np.log(q + 1e-30) - np.log(q.mean(axis=0, keepdims=True)))
        scores.append(np.exp(kl.sum(axis=1).mean()))
    return float(np.mean(scores))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--weights", default=None, help="InceptionV3 weights file of torch-fidelity (default: its own download)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--json", help="also write the result to this file")
    a = p.parse_args()
    with np.load(a.samples) as d:
        images = d["arr_0"]
    with np.load(a.ref) as d:
        mu, sigma = d["mu"].astype(np.float64), d["sigma"].astype(np.float64)
    pool, logits = inception_features(images, a.weights, a.device, a.batch)
    result = dict(fid=frechet_distance(pool.mean(axis=0), np.cov(pool, rowvar=False), mu, sigma),
                  inception_score=inception_score(logits), n=len(images))
    print(json.dumps(result))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
