"""Train a self-supervised super-resolution model on synthetic SkySat bursts."""

import datetime
import random
import numpy as np
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import json
import argparse
from time import time
from torch.utils.tensorboard import SummaryWriter

from numpy import mean
from torch.utils.data import Dataset

import torch
import torch.nn as nn

from models import EncoderNet, DecoderNet, FNet

from shiftandadd_ import featureAdd, featureWeight

from warpingOperator import WarpedLoss, TVL1, base_detail_decomp, GaussianLayer
import iio

import csv

from utils import (
    estimate_detail_noise_variance,
    estimate_detail_noise_variance_from_xproxy,
)


def seed_everything(seed=0):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def safe_mkdir(path):
    """Create a directory if there isn't one already."""
    os.makedirs(path, exist_ok=True)


def flowEstimation(samplesLR, ME, device, gaussian_filter, warping):
    """
    Estimate the optical flows between each frame and the reference frame.

    The first is used as the reference. Each frame is paired with the reference and
    passed to the Motion Estimator.

    Args:
    samplesLR: LR image sequence of shape [B, N, H, W].
    ME: Motion Estimator.
    device: Device used for computation.
    gaussian_filter: Gaussian smoothing module.
    warping: Module used to compute registration loss.

    Returns:
        flow: Estimated flows of shape [B, N, 2, H, W]. Flow for the reference is set to 0.
        warploss: registration loss.
    """

    b, num_im, h, w = samplesLR.shape

    samplesLRblur = gaussian_filter(samplesLR.view(-1, 1, h, w))
    samplesLRblur = samplesLRblur.view(b, num_im, h, w)

    samplesLR_0 = samplesLRblur[:, :1, ...]  # b, 1, h, w
    samplesLR_0 = samplesLR_0.repeat(1, num_im, 1, 1)  # b, num_im, h, w
    samplesLR_0 = samplesLR_0.reshape(-1, h, w)

    samplesLRblur = samplesLRblur.reshape(-1, h, w)  # b*num_im, h, w

    concat = torch.cat(
        (samplesLRblur.unsqueeze(1), samplesLR_0.unsqueeze(1)), axis=1
    )  # b*(num_im), 2, h, w

    flow = ME(concat.to(device))  # b*(num_im), 2, h, w
    flow[::num_im] = 0  # set to 0 every `num_im` step, reference frames
    warploss = warping(
        samplesLRblur.unsqueeze(1).to(device),
        samplesLR_0.unsqueeze(1).to(device),
        flow,
        losstype="Detail",
        Gaussian_Filter=gaussian_filter,
    )

    return flow.reshape(b, num_im, 2, h, w), warploss


def DeepSaaSuperresolve_weighted_base(
    detailLR,
    flow,
    ObservationLR,
    Encoder,
    Decoder,
    device,
    feature_mode,
    num_features=64,
    sr_ratio=2,
    phase="training",
):
    """
    Super-resolve the detail component...
    For each burst, both normalized detail component and its noisy LR observations are used for extracting features.
    The features are aligned with on an HR grid using the shift-and-add, aggregated across frames, and decoded.

    The first frame is excluded during training for the reconstruction.

    Args:
        detailLR: LR detail components obtained after exposure normalization
                    and base-detail decomposition. Shape: [B, N, H, W].
        flow: Optical flow. [B, N, 2, H, W].
        observationLR: Original noisy LR observations, without exposure
                    normalization. Shape: [B, N, H, W].
        feature_mode: required. Aggregation modes, e.g. ['Avg', 'Max', 'Std'].
        num_features: Number of outputed channels by Encoder.

    Returns:
        Reconstruction (channel 0) and estimated uncertainty (channel 1) of detail component.
        Tensor of shape [B, 2, sr_ratio*H, sr_ratio*W].
    """
    nb_mode = len(feature_mode)

    # b, num_im, h, w = detailLR.shape

    if phase == "training":
        # remove the first frame during training
        detailLR = detailLR[:, 1:, ...].contiguous()  # b, (num_im-1), h, w
        flow = flow[:, 1:].contiguous()  # .view(-1, 1, 2, h, w)
        ObservationLR = ObservationLR[:, 1:].contiguous()
    b, num_im, h, w = detailLR.shape

    detailLR = detailLR.view(-1, 1, h, w)
    ObservationLR = ObservationLR.view(-1, 1, h, w)

    inputEncoder = torch.cat(
        (detailLR, ObservationLR), dim=1
    )  # detailLR_detail.view(-1, 1, h, w) #b*(num_im-1), 1, h, w

    features = Encoder(inputEncoder)  # b * (num_im-1), num_features, h, w
    features = features.view(-1, h, w)  # b * num_im-1 *num_features, h, w

    dacc = featureWeight(flow.view(-1, 2, h, w), sr_ratio=sr_ratio, device=device)
    flow = (
        flow.contiguous()
        .view(-1, 1, 2, h, w)
        .repeat(1, num_features, 1, 1, 1)
        .view(-1, 2, h, w)
    )  # b * num_im-1 * num_features, 2, h, w
    dadd = featureAdd(
        features, flow, sr_ratio=sr_ratio, device=device
    )  # b * num_im * num_features, 2h, 2w

    dadd = dadd.view(b, num_im, num_features, sr_ratio * h, sr_ratio * w)
    dacc = dacc.view(b, num_im, 1, sr_ratio * h, sr_ratio * w)

    decoder_input = torch.empty(
        b, 1 + nb_mode * num_features, sr_ratio * h, sr_ratio * w
    )
    for i in range(nb_mode):
        if feature_mode[i] == "Max":
            decoder_input[:, i * num_features : (i + 1) * num_features], _ = torch.max(
                dadd, dim=1, keepdim=False
            )
        elif feature_mode[i] == "Std":
            decoder_input[:, i * num_features : (i + 1) * num_features] = torch.std(
                dadd, dim=1, keepdim=False
            )
        elif feature_mode[i] == "Avg":
            total_weight = torch.sum(dacc, 1)
            total_weight[total_weight == 0] = 1

            decoder_input[:, i * num_features : (i + 1) * num_features] = (
                torch.sum(dadd, 1) / total_weight
            )
            decoder_input[:, -1:] = total_weight / 15.0

    SR = Decoder(decoder_input.to(device))  # b, 1, sr_ration*h, sr_ratio*w
    return SR


class SkySatSyntheticDataset_ME(Dataset):
    def __init__(
        self, data_path, shift_path, expotime_path, normalize=3400.0, augmentation=True
    ):
        self.data = torch.from_numpy(
            np.load(data_path) / normalize
        )  # len, num_im, h, w (h = hcrop, w = wcrop)
        self.expotime = torch.from_numpy(
            np.load(expotime_path)
        )  # len, num_im, h, w (h = hcrop, w = wcrop)

        self.shift = torch.from_numpy(
            np.load(shift_path)
        )  # len, num_im, h, w (h = hcrop, w = wcrop)
        self.len = self.data.size()[0]
        self.augmentation = augmentation

    def transform(self, data):
        # Random crop
        h, w = data.shape[-2:]
        new_h, new_w = (64, 64)

        top = torch.randint(1, h - new_h - 1, (1,))
        left = torch.randint(1, w - new_w - 1, (1,))

        data = data[..., top : top + new_h, left : left + new_w]

        return data

    def __getitem__(self, idx):
        data = self.data[idx]
        shift = self.shift[idx]
        expotime = self.expotime[idx]
        if self.augmentation:
            data = self.transform(data)
        return data, shift, expotime

    def __len__(self):
        return self.len


def BicubicWarping(x, flo, device, ds_factor=2):
    """
    Sample an HR reconstruction on an LR observation grid.
    For each poistion p on LR domain, sample the HR reconstruction at 2 * ( p + flo(p) ) using bicubic interpolation.

    Args:
        x: HR reconstruction, [B, C, ds_factor*H, ds_factor*W].
        flo: Optical flow on the LR grid, [B, 2, H, W],
            in (x, y) channel order.
        ds_factor: Spatial scale factor (currently assumes 2
            in the zero-flow shortcut).

    Returns:
        Warped and downsampled tensor, [B, C, H, W].
    """
    if torch.sum(flo * flo) == 0:
        return x[..., ::2, ::2]

    else:
        B, _, H, W = flo.size()

        # mesh grid
        xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
        xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
        yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
        grid = torch.cat((xx, yy), 1).float().to(device)

        vgrid = ds_factor * (grid + flo)
        vgrid[:, 0, :, :] = (
            2.0 * vgrid[:, 0, :, :].clone() / max(ds_factor * W - 1, 1) - 1.0
        )
        vgrid[:, 1, :, :] = (
            2.0 * vgrid[:, 1, :, :].clone() / max(ds_factor * H - 1, 1) - 1.0
        )

        vgrid = vgrid.permute(0, 2, 3, 1)

        output = nn.functional.grid_sample(
            x, vgrid, align_corners=True, mode="bicubic", padding_mode="reflection"
        )

        return output


class NLLGaussianloss(nn.Module):
    def __init__(self):
        super(NLLGaussianloss, self).__init__()

    def forward(self, input, target):
        img = input[:, :-1]
        sigma2_log = input[:, -1:]
        assert (
            target.shape[1] == img.shape[1]
        ), "restoration and gt should have the same number of channels"
        loss = (((target - img) ** 2 / torch.exp(sigma2_log) + sigma2_log) / 2).mean()
        return loss


class Dynamic_NLLGaussianloss(nn.Module):
    """
    Gaussian NLL with observation noise variance compensation.

    The network predicts the mean and log variance of
    detail component. The known or estimated observation
    noise variance is added to the predicted variance before
    evaluating the likelihood of the noisy target.
    """

    def __init__(self):
        super().__init__()

    def forward(self, input, target, sigma=0.0, obs_var=None):
        """
        Args:
            input: Predicted mean and log variance, [B, 2, H, W].
            target: Noisy target, [B, 1, H, W].
            sigma: Observation detail noise standard deviation
                for spatially constant noise.
            obs_var: Optional observation detail noise variance
                map, broadcastable to [B, 1, H, W].
                Takes precedence over sigma.

        Returns:
            Mean Gaussian negative log-likelihood (scalar).
        """

        pred_mean = input[:, :-1]
        pred_logvar = input[:, -1:]

        assert (
            target.shape[1] == pred_mean.shape[1]
        ), "restoration and gt should have the same number of channels"

        pred_var = torch.exp(pred_logvar)
        if obs_var is not None:
            obs_var = obs_var.to(input.device)
            total_var = pred_var + obs_var
            # sigma2_compensate = a * img.detach() + b    # signal-dependent noise variance
        else:
            sigma2_const = (torch.tensor(sigma) ** 2).to(input.device)
            total_var = pred_var + sigma2_const

        loss = 0.5 * ((target - pred_mean) ** 2 / total_var + torch.log(total_var))

        return loss.mean()


def setup_training(args, device, checkpoint_mode="new", checkpoint_path=None):
    """
    Initialize models, optimizers, and learning-rate schedulers.

    Checkpoint modes:
        new: Start a new run, optionally using pretrained networks.
        init: Load model weights, but initialize fresh training states.
        auto_resume: Restore an existing training run.
        branch: Resume training state from a specified checkpoint.

    Returns:
        models: Dictionary containing Fnet, Encoder, and Decoder.
        optimizers: Dictionary of optimizers, with None for frozen networks.
        schedulers: Dictionary of learning-rate schedulers.
        start_epoch: Starting epoch index.
        best_score: Best validation score recorded for this run.
    """

    nb_mode = len(args.feature_mode)
    Decoder = (
        DecoderNet(in_dim=1 + nb_mode * args.num_features, out_dim=2).float().to(device)
    )  # out_dim = 2, reconstruction & uncertainty
    Encoder = (
        EncoderNet(
            in_dim=2, conv_dim=64, out_dim=args.num_features, num_blocks=args.num_blocks
        )
        .float()
        .to(device)
    )
    Fnet = FNet().float().to(device)

    start_epoch = 0
    best_score = float("inf")
    optimizerFnet, optimizerEncoder, optimizerDecoder = None, None, None
    schedulerFnet, schedulerEncoder, schedulerDecoder = None, None, None

    if checkpoint_mode in ["auto_resume", "branch"]:
        print(f"--> Loading full training state from checkpoint: '{checkpoint_path}'")

        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Load models and start epoch
        start_epoch = checkpoint["epoch"]
        best_score = checkpoint.get(
            "best_score", float("inf")
        )  # if no 'best_score', it still works
        Decoder.load_state_dict(checkpoint["state_dictDecoder"])
        Encoder.load_state_dict(checkpoint["state_dictEncoder"])
        Fnet.load_state_dict(checkpoint["state_dictFnet"])

        # Check the mode from the file, defaulting to False for older checkpoints
        was_decoder_only = checkpoint.get("is_decoder_only", False)

        assert (
            args.decoder_only == was_decoder_only
        ), "flag decoder_only doesn't match with resumed checkpoint."
        last_completed_epoch = start_epoch - 1

        if was_decoder_only:
            print("--> Checkpoint is from a 'decoder only' run. Freezing Encoder/Fnet.")
            # Freeze the networks
            for param in Encoder.parameters():
                param.requires_grad = False
            for param in Fnet.parameters():
                param.requires_grad = False

            optimizerDecoder = torch.optim.Adam(
                Decoder.parameters(), lr=args.lr_decoder
            )
            optimizerDecoder.load_state_dict(checkpoint["optimizerDecoder"])
            schedulerDecoder = torch.optim.lr_scheduler.StepLR(
                optimizerDecoder,
                step_size=args.patience_decoder,
                gamma=args.factor_decoder,
                last_epoch=last_completed_epoch,
            )
        else:
            print(
                "--> Checkpoint is from a full training run. Configuring all optimizers."
            )
            # Create and load all optimizers
            optimizerFnet = torch.optim.Adam(Fnet.parameters(), lr=args.lr_fnet)
            optimizerFnet.load_state_dict(checkpoint["optimizerFnet"])

            optimizerEncoder = torch.optim.Adam(
                Encoder.parameters(), lr=args.lr_encoder
            )
            optimizerEncoder.load_state_dict(checkpoint["optimizerEncoder"])

            optimizerDecoder = torch.optim.Adam(
                Decoder.parameters(), lr=args.lr_decoder
            )
            optimizerDecoder.load_state_dict(checkpoint["optimizerDecoder"])

            schedulerFnet = torch.optim.lr_scheduler.StepLR(
                optimizerFnet,
                step_size=args.patience_fnet,
                gamma=args.factor_fnet,
                last_epoch=last_completed_epoch,
            )
            schedulerDecoder = torch.optim.lr_scheduler.StepLR(
                optimizerDecoder,
                step_size=args.patience_decoder,
                gamma=args.factor_decoder,
                last_epoch=last_completed_epoch,
            )
            schedulerEncoder = torch.optim.lr_scheduler.StepLR(
                optimizerEncoder,
                step_size=args.patience_encoder,
                gamma=args.factor_encoder,
                last_epoch=last_completed_epoch,
            )

    elif checkpoint_mode == "init":
        print(f"--> Initializing model weights from checkpoint: '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        Decoder.load_state_dict(checkpoint["state_dictDecoder"])
        Encoder.load_state_dict(checkpoint["state_dictEncoder"])
        Fnet.load_state_dict(checkpoint["state_dictFnet"])

        start_epoch = 0
        best_score = float("inf")

        if args.decoder_only:
            print("--> Decoder-only new run. Freezing Encoder/Fnet.")

            for param in Encoder.parameters():
                param.requires_grad = False
            for param in Fnet.parameters():
                param.requires_grad = False

            optimizerDecoder = torch.optim.Adam(
                Decoder.parameters(), lr=args.lr_decoder
            )
            schedulerDecoder = torch.optim.lr_scheduler.StepLR(
                optimizerDecoder,
                step_size=args.patience_decoder,
                gamma=args.factor_decoder,
            )
        else:
            print("--> Full new run initialized from checkpoint. Fresh optimizers.")

            optimizerFnet = torch.optim.Adam(Fnet.parameters(), lr=args.lr_fnet)
            optimizerEncoder = torch.optim.Adam(
                Encoder.parameters(), lr=args.lr_encoder
            )
            optimizerDecoder = torch.optim.Adam(
                Decoder.parameters(), lr=args.lr_decoder
            )

            schedulerFnet = torch.optim.lr_scheduler.StepLR(
                optimizerFnet, step_size=args.patience_fnet, gamma=args.factor_fnet
            )
            schedulerDecoder = torch.optim.lr_scheduler.StepLR(
                optimizerDecoder,
                step_size=args.patience_decoder,
                gamma=args.factor_decoder,
            )
            schedulerEncoder = torch.optim.lr_scheduler.StepLR(
                optimizerEncoder,
                step_size=args.patience_encoder,
                gamma=args.factor_encoder,
            )
    elif checkpoint_mode == "new":
        print("--> A NEW run......")

        if args.decoder_only:
            print("--> Training Decoder only. Freezing Encoder and Fnet.")
            print("--> Loading the Encoder and Fnet......")
            if not args.pretrained_checkpoint:
                raise ValueError(
                    f"--decoder_only mode is active, but no pre-trained model was provided. "
                    "Please specify a path using the --pretrained_checkpoint argument."
                )

            if os.path.isfile(args.pretrained_checkpoint):
                print(
                    f"--> Loading PRE-TRAINED weights from: '{args.pretrained_checkpoint}'"
                )
                checkpoint = torch.load(args.pretrained_checkpoint, map_location=device)

                Encoder.load_state_dict(checkpoint["state_dictEncoder"])
                Fnet.load_state_dict(checkpoint["state_dictFnet"])
            else:
                raise FileNotFoundError(
                    f"--> No pre-trained file found at '{args.pretrained_checkpoint}'. Starting from scratch."
                )

            print("-->Freezing Encoder and Fnet.")
            for param in Fnet.parameters():
                param.requires_grad = False
            for param in Encoder.parameters():
                param.requires_grad = False

            optimizerDecoder = torch.optim.Adam(
                Decoder.parameters(), lr=args.lr_decoder
            )
            schedulerDecoder = torch.optim.lr_scheduler.StepLR(
                optimizerDecoder,
                step_size=args.patience_decoder,
                gamma=args.factor_decoder,
            )
        else:
            print("--> Training all networks: Fnet, Encoder, and Decoder.")
            print("--> Loading a pretrained FNet for motion estimation.")

            checkpoint_path = args.FNet_pretrained
            checkpoint = torch.load(checkpoint_path, map_location=device)
            Fnet.load_state_dict(checkpoint["state_dictFnet"])

            optimizerFnet = torch.optim.Adam(Fnet.parameters(), lr=args.lr_fnet)
            optimizerDecoder = torch.optim.Adam(
                Decoder.parameters(), lr=args.lr_decoder
            )
            optimizerEncoder = torch.optim.Adam(
                Encoder.parameters(), lr=args.lr_encoder
            )

            schedulerFnet = torch.optim.lr_scheduler.StepLR(
                optimizerFnet, step_size=args.patience_fnet, gamma=args.factor_fnet
            )
            schedulerDecoder = torch.optim.lr_scheduler.StepLR(
                optimizerDecoder,
                step_size=args.patience_decoder,
                gamma=args.factor_decoder,
            )
            schedulerEncoder = torch.optim.lr_scheduler.StepLR(
                optimizerEncoder,
                step_size=args.patience_encoder,
                gamma=args.factor_encoder,
            )
    else:
        raise ValueError(f"Unknown checkpoint_mode: {checkpoint_mode}")
    # --- Return all the created objects ---
    models = {"Fnet": Fnet, "Encoder": Encoder, "Decoder": Decoder}
    optimizers = {
        "Fnet": optimizerFnet,
        "Encoder": optimizerEncoder,
        "Decoder": optimizerDecoder,
    }
    schedulers = {
        "Fnet": schedulerFnet,
        "Encoder": schedulerEncoder,
        "Decoder": schedulerDecoder,
    }

    return models, optimizers, schedulers, start_epoch, best_score


def trainESA(args):
    seed_everything()
    
    criterion = Dynamic_NLLGaussianloss()
    
    train_bs = args.train_bs
    val_bs = args.val_bs
    num_epochs = args.num_epochs

    warp_weight = args.warp_weight
    TVflow_weight = args.TVflow_weight

    num_features = args.num_features
    # sigma = args.sigma
    sr_ratio = args.sr_ratio
    feature_mode = args.feature_mode

    # nb_mode = len(feature_mode)
    # mode_string = '_'.join(feature_mode)
    print(feature_mode)
    folder_name = f"sim_signal_dep_Self_GNLL_{args.run_id}"

    base = os.getcwd()

    logdir = os.path.join(base, "runsSelfSR-Uncertain", folder_name)
    safe_mkdir(logdir)
    tb = SummaryWriter(logdir)

    checkpoint_dir = os.path.join(
        base, f"TrainHistory-uncertainty-sim-signal-dep/{folder_name}"
    )

    # resume training, auto or specified checkpoint
    latest_checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth.tar")

    if os.path.isfile(latest_checkpoint_path):
        checkpoint_mode = "auto_resume"
        checkpoint_path = latest_checkpoint_path
        print(f"--> Existing run found. Auto-resuming from: '{checkpoint_path}'")

    elif args.branch_checkpoint:
        # for rewind training
        if not os.path.isfile(args.branch_checkpoint):
            raise FileNotFoundError(
                f"branch_checkpoint not found: {args.branch_checkpoint}"
            )

        checkpoint_mode = "branch"
        checkpoint_path = args.branch_checkpoint
        print(
            f"--> Starting a NEW run by branching from checkpoint: '{checkpoint_path}'"
        )
        print(f"--> New checkpoints will be saved under run_id='{args.run_id}'")
        safe_mkdir(checkpoint_dir)

    elif args.init_model_checkpoint:
        # for finetune, only take the model weight
        if not os.path.isfile(args.init_model_checkpoint):
            raise FileNotFoundError(
                f"init_checkpoint not found: {args.init_model_checkpoint}"
            )

        checkpoint_mode = "init"
        checkpoint_path = args.init_model_checkpoint
        print(
            f"--> Starting a NEW run initialized from checkpoint: '{checkpoint_path}'"
        )
        print(f"--> Optimizers/schedulers will be newly created.")
        safe_mkdir(checkpoint_dir)

    else:
        checkpoint_mode = "new"
        checkpoint_path = None
        print(f"--> No checkpoint found for run '{args.run_id}'. Starting a new run.")
        safe_mkdir(checkpoint_dir)

    # path for saving args
    args_path = os.path.join(checkpoint_dir, "args.txt")
    args_to_save = vars(args).copy()
    args_to_save["checkpoint_mode"] = checkpoint_mode
    args_to_save["checkpoint_path"] = checkpoint_path

    if not os.path.isfile(args_path):
        args_save_path = args_path
    else:
        args_save_path = os.path.join(
            checkpoint_dir, f"args_resume_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
        )

    with open(args_save_path, "w") as f:
        json.dump(args_to_save, f, indent=2)

    log_path = os.path.join(checkpoint_dir, "training_log.csv")
    file_exists = os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    log_writer = csv.writer(log_file)

    if not file_exists:
        log_writer.writerow(
            ["epoch", "train_loss", "val_loss", "train_n2n_loss", "val_n2n_loss"]
        )
        log_file.flush()

    ################## load Models
    print(torch.cuda.is_available())

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    models, optimizers, schedulers, start_epoch, best_score = setup_training(
        args, device, checkpoint_mode=checkpoint_mode, checkpoint_path=checkpoint_path
    )

    # Unpack for convenience
    Fnet, Encoder, Decoder = models["Fnet"], models["Encoder"], models["Decoder"]
    optimizerFnet, optimizerEncoder, optimizerDecoder = (
        optimizers["Fnet"],
        optimizers["Encoder"],
        optimizers["Decoder"],
    )
    schedulerFnet, schedulerEncoder, schedulerDecoder = (
        schedulers["Fnet"],
        schedulers["Encoder"],
        schedulers["Decoder"],
    )

    TVLoss = TVL1(TVLoss_weight=1)
    gaussian_filter = GaussianLayer(sigma=1).to(device)
    warping = WarpedLoss(interpolation="bicubicTorch", device=device)

    n_factor = 0.8725  # match the gaussian filter, (n_factor * nl)^2 is the variance of the noise in the detail
    ########################################################################

    ####################### Dataset
    if args.noise_model == "awgn":
        if args.noise_range is None:
            raise ValueError("AWGN training requires --noise_range.")

        min_noise, max_noise = args.noise_range
        if min_noise > max_noise:
            raise ValueError("Invalid noise range: MIN must not exceed MAX.")

        if args.val_noise_level is None:
            raise ValueError("AWGN validation requires --val_noise_level.")

        print(f"Training with AWGN in [{min_noise}, {max_noise}]")
        print(f"Validation noise level: {args.val_noise_level}")

    elif args.noise_model == "signal_dependent":
        print(
            "Training with signal-dependent noise. Noise model parameters are estimated separately."
        )

    path = args.data_path
    train_workers = 8 if args.num_workers is None else args.num_workers
    val_workers = 1 if args.num_workers is None else args.num_workers

    val_dataset = SkySatSyntheticDataset_ME(
        os.path.join(path, "valLR_ME.npy"),
        os.path.join(path, "valshift_ME.npy"),
        os.path.join(path, "val_expojit.npy"),
        augmentation=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=val_bs, num_workers=val_workers, shuffle=False
    )

    train_dataset = SkySatSyntheticDataset_ME(
        os.path.join(path, "trainLR_ME.npy"),
        os.path.join(path, "trainshift_ME.npy"),
        os.path.join(path, "traincoeff_ME.npy"),
        augmentation=True,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=train_bs, num_workers=train_workers, shuffle=True
    )

    ##################
    starttime = time()
    # best_score = 100 #val_score
    # LRlist = []
    val_numim = np.load(os.path.join(path, "val_numim.npy"))

    ####################################
    ################## Main Loop
    for epoch in range(start_epoch, num_epochs):
        TrainLoss = []
        ValLoss = []

        TrainN2NLoss = []
        ValN2NLoss = []

        TrainWarpLoss = []
        TrainTVLoss = []

        ValWarpLoss = []
        ValTVLoss = []
        RegisError_Train = []
        RegisError_Val = []

        Fnet.train()
        Encoder.train()
        Decoder.train()

        print("__________________________________________________")
        print("Training epoch {0:3d}".format(epoch))
        for i, (samplesLR, shift, expotime) in enumerate(train_loader):
            """
            samplesLR, samplesLRblur : b, num_im, h, w
            shifts: b, num_im, 2
            samplesHR: b, 2h, 2w
            """

            optimizerDecoder.zero_grad()
            if not args.decoder_only:
                optimizerFnet.zero_grad()
                optimizerEncoder.zero_grad()

            # randomly select 4-15 frames, frame 0 is always taken and set as reference.
            nb = random.randint(3, 14)
            idx = [0] + random.sample(range(1, 15), nb)

            samplesLR = samplesLR[:, idx].float().to(device)

            b, num_im, h, w = samplesLR.shape
            shift = shift[:, idx].float().to(device)
            expotime = expotime[:, idx].float().to(device)

            # add noise
            if args.noise_model == "awgn":
                min_noise, max_noise = args.noise_range
                current_noise_level = np.random.uniform(min_noise, max_noise) / 3400
                samplesLR = (
                    samplesLR + torch.randn_like(samplesLR) * current_noise_level
                )

                sigma_known_for_loss = current_noise_level
                obs_var_detail = None
            elif args.noise_model == "signal_dependent":
                a, c = 0.1187 / 3400, 12.0497 / (3400 * 3400)
                noise_var = a * samplesLR + c
                noise_std = torch.sqrt(noise_var)
                samplesLR = samplesLR + torch.randn_like(samplesLR) * noise_std

                sigma_known_for_loss = None
                obs_var_detail = "to_be_computed"
            else:
                raise ValueError(f"Unknown noise_model: {args.noise_model}")

            base, detail = base_detail_decomp(
                samplesLR / expotime, gaussian_filter
            )  # b, 1, h, w

            if args.noise_model == "signal_dependent" and args.signal_for_noise in [
                "observation",
                "base",
            ]:
                obs_var_detail = estimate_detail_noise_variance(
                    samplesLR=samplesLR[:, :1],
                    expotime=expotime[:, :1],
                    gaussian_filter=gaussian_filter,
                    a=a,
                    c=c,
                    signal_for_noise=args.signal_for_noise,
                    base=base[:, :1],
                )

            elif (
                args.noise_model == "signal_dependent"
                and args.signal_for_noise == "model_output"
            ):
                obs_var_detail = None  # computed later, after SR1_ds is available

            else:
                obs_var_detail = None

            #######Flow
            # loss between the warped sample with the first frame.
            flow, trainwarploss = flowEstimation(
                samplesLR / expotime * 3.4,
                ME=Fnet,
                gaussian_filter=gaussian_filter,
                warping=warping,
                device=device,
            )  # output flow of the shape [b, num_im, 2, h, w]

            metric = torch.norm(flow - shift[..., None, None], p=1) / (
                b * num_im * h * w * 2
            )
            RegisError_Train.append(metric.item())

            traintvloss = TVLoss(flow)

            TrainTVLoss.append(traintvloss.item())
            TrainWarpLoss.append(trainwarploss.item())

            random_shifts = torch.randint(low=0, high=2, size=(b, 1, 2, 1, 1)) / 2.0
            flow = flow - random_shifts.to(device)  # (b, num_img, 2, 64, 64)

            SR1 = DeepSaaSuperresolve_weighted_base(
                detail,
                flow=flow,
                ObservationLR=samplesLR,
                Encoder=Encoder,
                Decoder=Decoder,
                device=device,
                feature_mode=feature_mode,
                num_features=num_features,
                sr_ratio=sr_ratio,
                phase="training",
            )

            SR1_ds = BicubicWarping(
                SR1, flow[:, :1].view(-1, 2, h, w), device
            )  # warp both the reconstruction and uncertainty estimate

            if (
                args.noise_model == "signal_dependent"
                and args.signal_for_noise == "model_output"
            ):
                # SR1_ds[:, 0:1] is the degraded predicted HR detail mean
                pred_detail_lr = SR1_ds[:, 0:1]

                # base[:, :1] is the LR reference base component
                # Together they approximate the clean exposure-normalized LR image x.
                x_proxy = base[:, :1] + pred_detail_lr

                # Important: detach the proxy to avoid gradients through the
                # observation-noise-estimation branch.
                x_proxy = x_proxy.detach()

                obs_var_detail = estimate_detail_noise_variance_from_xproxy(
                    x_proxy=x_proxy,
                    expotime=expotime[:, :1],
                    gaussian_filter=gaussian_filter,
                    a=a,
                    c=c,
                )

            if args.noise_model == "awgn":
                N2Nloss = criterion(
                    SR1_ds[:, :, 2:-2, 2:-2],
                    detail[:, :1, 2:-2, 2:-2],
                    sigma=n_factor * sigma_known_for_loss,
                )
            elif args.noise_model == "signal_dependent":
                N2Nloss = criterion(
                    SR1_ds[:, :, 2:-2, 2:-2],
                    detail[:, :1, 2:-2, 2:-2],
                    obs_var=obs_var_detail[:, :, 2:-2, 2:-2],
                )

            trainloss = (
                N2Nloss + warp_weight * trainwarploss + TVflow_weight * traintvloss
            )

            TrainN2NLoss.append(N2Nloss.item())
            TrainLoss.append(trainloss.item())

            trainloss.backward()
            optimizerDecoder.step()
            if not args.decoder_only:
                optimizerFnet.step()
                optimizerEncoder.step()

        if epoch < 3000:
            print("Train")
            print(
                "{:.5f} = {:.5f} + {} * {:.5f} + {} * {:.5f}".format(
                    1000 * mean(TrainLoss),
                    1000 * mean(TrainN2NLoss),
                    warp_weight,
                    1000 * mean(TrainWarpLoss),
                    TVflow_weight,
                    1000 * mean(TrainTVLoss),
                )
            )
            print("Regis Error = {:.5f}".format(mean(RegisError_Train)))

            # print('TrainLoss = {:.5f}'.format(mean(TrainLoss) ))

        Fnet.eval()
        Decoder.eval()
        Encoder.eval()

        with torch.no_grad():
            print(f"Starting validation....")
            for k, (samplesLR, shift, expotime) in enumerate(val_loader):
                print(f"the iteration: {k}...")

                # samplesLR, samplesLRblur : b, num_im, h, w
                # shifts: b, num_im, 2
                # samplesHR: b, 2h, 2w

                idx = [0] + list(range(1, val_numim[k]))
                samplesLR = samplesLR[:, idx].float().to(device)

                b, num_im, h, w = samplesLR.shape
                shift = shift[:, idx].float().to(device)
                expotime = expotime[:, idx].float().to(device)

                # Addnoise
                a, c = 0.1187 / 3400, 12.0497 / (3400 * 3400)
                if args.noise_model == "awgn":
                    val_nl = args.val_noise_level / 3400
                    samplesLR = samplesLR + torch.randn_like(samplesLR) * val_nl
                    obs_var_detail = None
                elif args.noise_model == "signal_dependent":
                    # val_nl = 0.0
                    a, c = 0.1187 / 3400, 12.0497 / (3400 * 3400)
                    noise_map = torch.sqrt(a * samplesLR + c)
                    samplesLR = samplesLR + torch.randn_like(samplesLR) * noise_map

                    val_nl = None
                    obs_var_detail = "to_be_computed"

                #######Flow
                flow, valwarploss = flowEstimation(
                    samplesLR / expotime * 3.4,
                    ME=Fnet,
                    gaussian_filter=gaussian_filter,
                    warping=warping,
                    device=device,
                )

                metric = torch.norm(flow - shift[..., None, None], p=1) / (
                    b * h * w * num_im * 2
                )
                RegisError_Val.append(metric.item())

                valtvloss = TVLoss(flow)

                ValWarpLoss.append(valwarploss.item())
                ValTVLoss.append(valtvloss.item())

                base, detail = base_detail_decomp(
                    samplesLR / expotime, gaussian_filter
                )  # b, 1, h, w

                if (
                    args.noise_model == "signal_dependent"
                    and args.signal_for_noise in ["observation", "base"]
                ):
                    obs_var_detail = estimate_detail_noise_variance(
                        samplesLR=samplesLR[:, :1],
                        expotime=expotime[:, :1],
                        gaussian_filter=gaussian_filter,
                        a=a,
                        c=c,
                        signal_for_noise=args.signal_for_noise,
                        base=base[:, :1],
                    )

                elif (
                    args.noise_model == "signal_dependent"
                    and args.signal_for_noise == "model_output"
                ):
                    obs_var_detail = None  # computed later, after SR1_ds is available

                else:
                    obs_var_detail = None

                SR = DeepSaaSuperresolve_weighted_base(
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

                SR_ds = SR[..., ::2, ::2]

                if (
                    args.noise_model == "signal_dependent"
                    and args.signal_for_noise == "model_output"
                ):
                    # SR1_ds[:, 0:1] is the degraded predicted HR detail mean
                    pred_detail_lr = SR_ds[:, 0:1]

                    # base[:, :1] is the LR reference base component
                    # Together they approximate the clean exposure-normalized LR image x.
                    x_proxy = base[:, :1] + pred_detail_lr

                    # Important: detach the proxy to avoid gradients through the
                    # observation-noise-estimation branch.
                    x_proxy = x_proxy.detach()

                    obs_var_detail = estimate_detail_noise_variance_from_xproxy(
                        x_proxy=x_proxy,
                        expotime=expotime[:, :1],
                        gaussian_filter=gaussian_filter,
                        a=a,
                        c=c,
                    )

                if args.noise_model == "awgn":
                    N2Nloss = criterion(
                        SR_ds[:, :, 1:-1, 1:-1],
                        detail[:, :1, 1:-1, 1:-1],
                        sigma=n_factor * val_nl,
                    )

                elif args.noise_model == "signal_dependent":
                    N2Nloss = criterion(
                        SR_ds[:, :, 1:-1, 1:-1],
                        detail[:, :1, 1:-1, 1:-1],
                        obs_var=obs_var_detail[:, :, 1:-1, 1:-1],
                    )

                ValN2NLoss.append(N2Nloss.item())

                valloss = (
                    N2Nloss + warp_weight * valwarploss + TVflow_weight * valtvloss
                )

                ValLoss.append(valloss.item())

                if k == 0:
                    SR_ = SR[0].squeeze().cpu().detach().numpy()
                if k >= 3:
                    break

            print(f"learning rate: {optimizerDecoder.param_groups[0]['lr']}")

        tb.add_scalars(
            "LRloss", {"Train": mean(TrainLoss), "Val": mean(ValLoss)}, epoch
        )
        log_writer.writerow(
            [
                epoch,
                mean(TrainLoss),
                mean(ValLoss),
                mean(TrainN2NLoss),
                mean(ValN2NLoss),
            ]
        )
        # Flush the file buffer to ensure data is written to disk immediately
        log_file.flush()

        if epoch < 300:
            print("Val")
            print(
                "{:.5f} = {:.5f} + {} * {:.5f} + {} * {:.5f}".format(
                    1000 * mean(ValLoss),
                    1000 * mean(ValN2NLoss),
                    warp_weight,
                    1000 * mean(ValWarpLoss),
                    TVflow_weight,
                    1000 * mean(ValTVLoss),
                )
            )
            print("Regis Error = {:.5f}".format(mean(RegisError_Val)))

        current_val = float(mean(ValLoss))

        schedulerDecoder.step()
        if not args.decoder_only:
            schedulerFnet.step()
            schedulerEncoder.step()

        is_best = epoch >= 10 and current_val < best_score

        if is_best:
            print(
                "Epoch {:04d}, old_score = {:.5f}, new_score = {:.5f}".format(
                    epoch, best_score, current_val
                )
            )
            best_score = current_val

        # Build the checkpoint state once.
        checkpoint_state = {
            "epoch": epoch + 1,
            "best_score": best_score,
            "is_decoder_only": bool(args.decoder_only),
            "state_dictDecoder": Decoder.state_dict(),
            "optimizerDecoder": optimizerDecoder.state_dict(),
            "state_dictEncoder": Encoder.state_dict(),
            "optimizerEncoder": (
                optimizerEncoder.state_dict() if not args.decoder_only else None
            ),
            "state_dictFnet": Fnet.state_dict(),
            "optimizerFnet": (
                optimizerFnet.state_dict() if not args.decoder_only else None
            ),
        }

        if is_best:
            torch.save(
                checkpoint_state,
                os.path.join(checkpoint_dir, "best_checkpoint.pth.tar"),
            )

            if SR_.ndim == 3:
                iio.write(os.path.join(checkpoint_dir, "resto_val0.tif"), SR_[0])
                iio.write(os.path.join(checkpoint_dir, "uncer_log_val0.tif"), SR_[1])
            else:
                iio.write(os.path.join(checkpoint_dir, "resto_val0.tif"), SR_)

        # always save the latest checkpoint
        torch.save(
            checkpoint_state, os.path.join(checkpoint_dir, "latest_checkpoint.pth.tar")
        )

        if epoch % 100 == 0:
            torch.save(
                checkpoint_state,
                os.path.join(checkpoint_dir, f"{epoch+1}_checkpoint.pth.tar"),
            )
            if SR_.ndim == 3:
                iio.write(
                    os.path.join(checkpoint_dir, f"resto_val0_e{epoch+1}.tif"), SR_[0]
                )
                iio.write(
                    os.path.join(checkpoint_dir, f"uncer_log_val0_e{epoch+1}.tif"),
                    SR_[1],
                )
            else:
                iio.write(os.path.join(checkpoint_dir, "resto_val0.tif"), SR_)

    tb.close()
    log_file.close()

    print("Execution time = {:.0f}s".format(time() - starttime))

    return



def main(args):
    """
    Run synthetic training with the parsed command-line arguments.
    """
    torch.cuda.empty_cache()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    print(f"--> Script will only see physical GPU: {args.gpu}")

    trainESA(args)
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("-on", "--option_name", help="Option id", default="J_selfSR")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Override data loader workers for training (8) and validation (1). Use 0 for single-process loading.",
    )
    parser.add_argument(
        "-bst", "--train_bs", help="Batch size of train loader", type=int, default=9
    )
    parser.add_argument(
        "-bsv", "--val_bs", help="Batch size of val loader", type=int, default=1
    )
    parser.add_argument(
        "-lrf", "--lr_fnet", help="Learning rate of fnet", type=float, default=1e-5
    )
    parser.add_argument(
        "-lre",
        "--lr_encoder",
        help="Learning rate of Encoder",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "-lrd",
        "--lr_decoder",
        help="Learning rate of Decoder",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "-ff",
        "--factor_fnet",
        help="Learning rate decay factor of fnet",
        type=float,
        default=0.3,
    )
    parser.add_argument(
        "-fe",
        "--factor_encoder",
        help="Learning rate decay factor of Encoder",
        type=float,
        default=0.3,
    )
    parser.add_argument(
        "-fd",
        "--factor_decoder",
        help="Learning rate decay factor of Decoder",
        type=float,
        default=0.3,
    )
    parser.add_argument(
        "-pf",
        "--patience_fnet",
        help="Step size for learning rate of fnet",
        type=int,
        default=400,
    )
    parser.add_argument(
        "-pe",
        "--patience_encoder",
        help="Step size for learning rate of Encoder",
        type=int,
        default=500,
    )
    parser.add_argument(
        "-pd",
        "--patience_decoder",
        help="Step size for learning rate of Decoder",
        type=int,
        default=500,
    )
    parser.add_argument(
        "-ne", "--num_epochs", help="Num_epochs", type=int, default=2501
    )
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
    parser.add_argument(
        "-ww",
        "--warp_weight",
        help="Weight for the warping loss",
        type=float,
        default=3,
    )
    parser.add_argument(
        "-tvw",
        "--TVflow_weight",
        help="Weight for the TV flow loss",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "-s", "--sigma", help="Std for SR filtering", type=float, default=1
    )
    parser.add_argument(
        "-srr", "--sr_ratio", help="Super-resolution factor", type=int, default=2
    )
    parser.add_argument(
        "-fm",
        "--feature_mode",
        nargs="+",
        help="feature mode (Avg, Max, Std)",
        default=["Avg", "Max", "Std"],
    )
    parser.add_argument(
        "--gpu", type=int, default=0, help="GPU id to use (ignored on cluster)"
    )
    parser.add_argument(
        "--decoder_only",
        type=int,
        default=0,
        help="set to 1 to freeze encoder and fnet, training only the decoder.",
    )
    parser.add_argument(
        "--data_path", type=str, required=True, help="Root directory of dataset."
    )
    parser.add_argument(
        "--init_model_checkpoint",
        type=str,
        default="",
        help="Initialize a new run from this checkpoint. Igored if latest checkpoint exists for run_id. Loads model weights only.",
    )
    parser.add_argument(
        "--branch_checkpoint",
        type=str,
        default="",
        help="Optional checkpoint used to branch a new run from an old training state. Ignored if this run already has latest_checkpoint.pth.tar. Loads model and optimizer states.",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        required=True,
        help="Unique name for the training run, used for saving and resuming.",
    )
    parser.add_argument(
        "--FNet_pretrained", type=str, required=True, help="Path the pretrained FNet."
    )
    parser.add_argument(
        "--pretrained_checkpoint",
        type=str,
        default="",
        help="required when only decoder is trained.",
    )
    parser.add_argument(
        "--noise_range",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN", "MAX"),
        help="Specify a MIN MAX range for AWGN. A level is sampled for each batch. Default None for signal-dependent noise.",
    )
    parser.add_argument(
        "--noise_model", type=str, default="awgn", choices=["awgn", "signal_dependent"]
    )
    parser.add_argument(
        "--signal_for_noise",
        type=str,
        default="base",
        choices=["observation", "base", "model_output"],
        help="Signal estimate used to compute signal-dependent noise variance.",
    )
    parser.add_argument(
        "--val_noise_level",
        type=float,
        default=None,
        help="Specify the noise level for validation. Required if --noise_range is used.",
    )

    args = parser.parse_args()

    main(args)
