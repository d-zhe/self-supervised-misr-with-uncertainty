"""
Evaluate self-supervised multi-image super-resolution models
with uncertainty estimation on synthetic satellite image bursts.
"""

import numpy as np
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import argparse
from time import time

import torch
from torch.utils.data import Dataset
from models import EncoderNet, DecoderNet, FNet

from warpingOperator import WarpedLoss, base_detail_decomp, GaussianLayer
import iio


from simulated_data_self_uncer import (
    DeepSaaSuperresolve_weighted_base,
    flowEstimation,
    seed_everything,
)


def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)


def psnr(SR, HR, peak=1):
    assert SR.shape == HR.shape, f"shape of SR is {SR.shape}, shape of HR is {HR.shape}"
    mse = np.mean((HR - SR) ** 2)
    return 10 * np.log10(peak**2 / mse)


def add_signal_dependent_noise(samplesLR, a, c, eps=1e-12):
    """
    samplesLR:
        clean exposure-scaled LR observation, normalized by 3400.
        shape: B,T,H,W

    Noise model:
        Var(n) = a * samplesLR + c

    returns:
        noisy samplesLR
    """
    var = a * torch.clamp(samplesLR, min=0.0) + c
    std = torch.sqrt(torch.clamp(var, min=eps))
    noise = torch.randn_like(samplesLR) * std
    return samplesLR + noise


def zoombase_weighted(LR_base, expotime, flow, device, warping, mean="geo"):
    b, num_im, h, w = LR_base.shape
    if mean == "geo":
        LR_base = LR_base.view(-1, 1, h, w)
        LR_base = warping.warp(LR_base, -flow.view(-1, 2, h, w))
        LR_base = LR_base.view(b, num_im, h, w)
        LR_base = torch.log(LR_base)
        LR_base = torch.mean(LR_base, 1, keepdim=True)
        LR_base = torch.exp(LR_base)
    elif mean == "ari":
        LR_base = LR_base.view(-1, 1, h, w)
        LR_base = warping.warp(LR_base, -flow.view(-1, 2, h, w))
        LR_base = LR_base.view(b, num_im, h, w)
        LR_base = torch.mean(LR_base * expotime, 1, keepdim=True) / torch.mean(
            expotime, 1, keepdim=True
        )
    else:
        LR_base = LR_base[:, :1]
    SR_base = torch.nn.functional.interpolate(
        LR_base, size=[2 * h - 1, 2 * w - 1], mode="bilinear", align_corners=True
    )
    SR_base = torch.cat((SR_base, torch.zeros(b, 1, 1, 2 * w - 1).to(device)), dim=2)
    SR_base = torch.cat((SR_base, torch.zeros(b, 1, 2 * h, 1).to(device)), dim=3)
    return SR_base


class SkySatSyntheticDataset_forTesting(Dataset):
    def __init__(
        self, data_path, dataHR_path, shift_path, expotime_path, normalize=3400.0
    ):
        self.data = torch.from_numpy(np.load(data_path) / normalize)
        self.dataHR = torch.from_numpy(np.load(dataHR_path) / normalize)
        self.shift = torch.from_numpy(np.load(shift_path))
        self.expotime = torch.from_numpy(np.load(expotime_path))

        self.len = self.data.size()[0]

    def __getitem__(self, idx):
        data = self.data[idx]
        dataHR = self.dataHR[idx]
        shift = self.shift[idx]
        expotime = self.expotime[idx]

        return data, dataHR, shift, expotime

    def __len__(self):
        return self.len


def evaluate(args):
    seed_everything()
    num_features, num_blocks = args.num_features, args.num_blocks
    sr_ratio = args.sr_ratio
    feature_mode = ["Avg", "Max", "Std"]

    nb_mode = len(feature_mode)
    print(feature_mode)

    ################## load Models
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    checkpoint_path = os.path.join(
        args.checkpoint_path, args.folder_name, "best_checkpoint.pth.tar"
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    Decoder = (
        DecoderNet(in_dim=1 + nb_mode * num_features, out_dim=2).float().to(device)
    )
    Decoder.load_state_dict(checkpoint["state_dictDecoder"])
    Encoder = (
        EncoderNet(in_dim=2, conv_dim=64, out_dim=num_features, num_blocks=num_blocks)
        .float()
        .to(device)
    )
    Encoder.load_state_dict(checkpoint["state_dictEncoder"])
    Fnet = FNet().float().to(device)
    Fnet.load_state_dict(checkpoint["state_dictFnet"])
    print(checkpoint["epoch"])
    gaussian_filter = GaussianLayer(sigma=1).to(device)
    warping = WarpedLoss(interpolation="bicubicTorch", device=device)

    ##################
    # Test loader
    # path = '~/cnn-sr/datasynL1B_ME/Test/'
    path = args.test_datapath
    

    DatasetHR_path = os.path.join(path, "testHR_ME.npy")
    Shift_path = os.path.join(path, "testshift_ME.npy")
    expotime_path = os.path.join(path, "test_expojit.npy")
    if args.noise_model == "precomputed":
        Dataset_path = os.path.join(path, "testLR_ME_noisy.npy")
    else:
        Dataset_path = os.path.join(path, "testLR_ME.npy")

    transformedDataset = SkySatSyntheticDataset_forTesting(
        Dataset_path, DatasetHR_path, Shift_path, expotime_path
    )

    test_loader = torch.utils.data.DataLoader(
        transformedDataset, batch_size=1, num_workers=args.num_workers, shuffle=False
    )

    test_numim = np.load(os.path.join(path, "test_numim.npy"))

    ##################
    ##################

    with torch.no_grad():
        Fnet.eval()
        Encoder.eval()
        Decoder.eval()
        image_folder = (
            args.output_dir
            if args.output_dir is not None
            else f"Z_TestME/Syn_signal_dep/{args.folder_name}"
        )
        safe_mkdir(image_folder)

        num_images = "variables"

        PSNRARI = []

        starttime = time()

        for k, (samplesLR, samplesHR, _shift, expotime) in enumerate(test_loader):
            if args.max_bursts is not None and k >= args.max_bursts:
                break
            """
                samplesLR, samplesLRblur : b, num_im, h, w
                shifts: b, num_im, 2  
                samplesHR: b, 2h, 2w
            """

            n_frames = int(test_numim[k])
            samplesLR = samplesLR[:, :n_frames].float().to(device)

            if args.noise_model == "awgn":
                assert (
                    args.noise_level is not None
                ), "AWGN testing requires --noise_level"
                nl = args.noise_level / 3400
                samplesLR = samplesLR + torch.randn_like(samplesLR) * nl

            elif args.noise_model == "signal_dependent":
                a = 0.1187 / 3400
                c = 12.0497 / (3400 * 3400)
                samplesLR = add_signal_dependent_noise(samplesLR, a=a, c=c)

            elif args.noise_model == "precomputed":
                pass

            else:
                raise ValueError(f"Unknown noise_model: {args.noise_model}")

            expotime = expotime[:, :n_frames].float().to(device)

            normalized_lr = samplesLR / expotime
            flow, _valwarploss = flowEstimation(
                normalized_lr * 3.4,
                ME=Fnet,
                gaussian_filter=gaussian_filter,
                warping=warping,
                device=device,
            )  # b*(num_im-1), 2, h, w

            base, detail = base_detail_decomp(
                normalized_lr, gaussian_filter
            )  # b, 1, h, w random

            SR_detail = DeepSaaSuperresolve_weighted_base(
                detail,
                flow=flow,
                ObservationLR=samplesLR,
                Encoder=Encoder,
                Decoder=Decoder,
                device=device,
                feature_mode=feature_mode,
                num_features=num_features,
                sr_ratio=sr_ratio,
                phase="validation",
            )

            # Reconstruct the HR base by aligning and averaging LR bases.
            SR_baseAri = zoombase_weighted(
                base, expotime, flow, device, warping, mean="ari"
            )

            # Combine the base and predicted detail.
            SR_detail_img = SR_detail[:, 0:1, :, :]
            SR_detail_logvar = SR_detail[:, 1:2, :, :]
            SR_Ari_img = SR_detail_img + SR_baseAri

            c = 4
            SR_Ari_img_np = torch.squeeze(SR_Ari_img).detach().cpu().numpy()[c:-c, c:-c]
            SR_detail_logvar_np = (
                torch.squeeze(SR_detail_logvar).detach().cpu().numpy()[c:-c, c:-c]
            )
            SR_detail_std_np = np.sqrt(np.exp(SR_detail_logvar_np[:, :]))  # std
            SR_detail_img_np = (
                torch.squeeze(SR_detail_img).detach().cpu().numpy()[c:-c, c:-c]
            )

            HR_image = samplesHR.squeeze().detach().cpu().numpy()[c:-c, c:-c]

            SR_Ari_img_np = SR_Ari_img_np / np.sum(SR_Ari_img_np) * np.sum(HR_image)

            PsnrAri = psnr(SR_Ari_img_np, HR_image)

            print(k, PsnrAri)
            PSNRARI.append(PsnrAri)

            iio.write(
                os.path.join(
                    image_folder, "img_{:03d}_{:.2f}dB.tif".format(k, PsnrAri)
                ),
                SR_Ari_img_np,
            )
            iio.write(
                os.path.join(
                    image_folder, "uncer_{:03d}_{:.2f}dB.tif".format(k, PsnrAri)
                ),
                SR_detail_std_np,
            )

    print("{:.2f}s".format(time() - starttime))

    with open(os.path.join(image_folder, "metric.txt"), "a") as f:
        f.write(
            "Epoch {:04d}, num_images = {}, PSNR = {:.2f}\n".format(
                checkpoint["epoch"] - 1,
                num_images,
                np.mean(PSNRARI),
            )
        )
        f.write("-----------------------------------------------\n")

    np.save(os.path.join(image_folder, "PSNR_expojit.npy"), np.array(PSNRARI))

    print(np.mean(PSNRARI))

    return


def main(args):
    """Run synthetic-data evaluation using a trained MISR checkpoint."""
    torch.cuda.empty_cache()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    print(f"--> Script will only see physical GPU: {args.gpu}")
    evaluate(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-srr", "--sr_ratio", help="Super-resolution factor", type=int, default=2
    )
    parser.add_argument("--checkpoint_path", type=str, help="path for the checkpoint")
    parser.add_argument(
        "-nf",
        "--num_features",
        help="Num of features for each frame",
        type=int,
        default=64,
    )
    parser.add_argument(
        "-nb",
        "--num_blocks",
        help="Number of residual blocks in encoder",
        type=int,
        default=4,
    )
    parser.add_argument("--test_datapath", type=str, help="Path to the test data.")
    parser.add_argument(
        "--folder_name",
        type=str,
        help="the folder name. For loading the checkpoint and also the saving directory.",
    )
    parser.add_argument(
        "--gpu", type=int, default=0, help="GPU id to use (ignored on cluster)"
    )
    parser.add_argument(
        "--noise_level", type=float, default=None, help="noise level for awgn noise."
    )
    parser.add_argument(
        "--noise_model",
        type=str,
        default="awgn",
        choices=["awgn", "signal_dependent", "precomputed"],
        help="Noise model used during testing. precomputed means read noisy from disk",
    )
    parser.add_argument(
        "--max_bursts",
        type=int,
        default=None,
        help="Maximum number of test bursts to evaluate. Default: all.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for evaluation results.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=1,
        help="Number of data loader workers. Use 0 for single-process loading.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="specify device.",
    )

    args = parser.parse_args()
    main(args)
