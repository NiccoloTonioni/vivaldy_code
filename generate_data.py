"""generate_data.py — Full inference pipeline for the ViVaLDy publication.

Stages
------
transformer : Generate latent trajectories from cylinder-displacement signals
              using the pretrained bidirectional transformer.
decoder     : Reconstruct flow fields from the saved latent trajectories using
              the pretrained VAE-GAN decoder.
all         : Run both stages in sequence (default).

Usage
-----
    # Full pipeline
    python generate_data.py --config configs/run.yaml --stage all

    # Transformer only (produces latents/*.npz)
    python generate_data.py --config configs/run.yaml --stage transformer

    # Decoder only (reads existing latents/*.npz)
    python generate_data.py --config configs/run.yaml --stage decoder
"""

import argparse
import logging
import os

import numpy as np
import yaml
import matplotlib.pyplot as plt
from cmcrameri import cm
from torchvision.transforms import v2

import src.post.post_transformer.post_transf as post_transformer
import src.post.post_autoencoder.post_gan_vae as post_gan_vae
from src.models.transformer.trajectory_transformer import TrajctoryTransformer
from src.models.autoencoder.mask_gan_vae import mask_Gan_VAE, Discriminator
from src.utils.utils import apply_transforms, inverse_scale_tensor


########################################################
#                    PLOT OPTIONS                      #
########################################################
plt.rc('text', usetex=True)
plt.rc('font', family='serif')
plt.rc('font', serif='Times New Roman')
plt.rc('font', size=22)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with timestamp formatting for HPC job logs."""
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=getattr(logging, level.upper(), logging.INFO),
    )


def run_transformer_stage(cfg: dict) -> None:
    """Generate and save latent trajectories from cylinder-displacement signals.

    Loads the pretrained bidirectional transformer, iterates over all test
    ``.npz`` files, runs forward inference and saves scaled latent trajectories
    together with the inverse-scaled cylinder displacement.

    Args:
        cfg: Configuration dictionary loaded from ``configs/run.yaml``.
    """
    log = logging.getLogger(__name__)
    working_directory = cfg["paths"]["working_directory"]
    save_directory    = cfg["paths"]["save_directory"]

    model_hparams = {
        "block_size":   cfg["transformer"]["block_size"],
        "n_embd":       cfg["transformer"]["n_embd"],
        "n_head":       cfg["transformer"]["n_head"],
        "n_layer":      cfg["transformer"]["n_layer"],
        "dropout_rate": cfg["transformer"]["dropout_rate"],
        "use_bias":     cfg["transformer"]["use_bias"],
    }
    # Checkpoint directory — the trainer appends the model-code sub-directory
    # (e.g. gpt_nl_6_nh_6_ne_36_ps_64_dr_0.2) automatically from model_hparams.
    logger_params = {
        "log_dir": os.path.join(
            working_directory,
            "pretrained_models", "checkpoints_transformer",
        )
    }

    inf_mod_gpt = post_transformer.initialize_inference_module(
        model_class=TrajctoryTransformer,
        model_hparams=model_hparams,
        logger_params=logger_params,
    )

    # gpt_inputs_dir is the external directory of pre-processed test .npz files
    data_dir   = cfg["paths"]["gpt_inputs_dir"]
    data_files = sorted(os.listdir(data_dir))

    saving_path           = os.path.join(save_directory, "results")
    saving_path_traj      = os.path.join(saving_path, "trajectories")
    saving_path_plot_traj = os.path.join(saving_path, "plots_traj")
    os.makedirs(saving_path_traj,      exist_ok=True)
    os.makedirs(saving_path_plot_traj, exist_ok=True)

    sequence_size = model_hparams["block_size"]
    nat_freq      = cfg["physics"]["nat_freq"]    # [Hz] Strouhal frequency of the cylinder
    sampl_freq    = cfg["physics"]["sampl_freq"]  # [Hz] PIV acquisition frequency
    n_time_steps  = cfg["physics"]["n_time_steps"]  # snapshots used per case

    for file in data_files:
        case_name     = post_transformer.get_case_name_from_file(file)
        inpt_dt       = np.load(os.path.join(data_dir, file))
        inpt_sgnl_raw = inpt_dt["y_cyl"]
        # Reshape into non-overlapping blocks of length block_size for parallel processing
        inpt_sgnl = post_transformer.reshape_signal_to_batches_1d(inpt_sgnl_raw, sequence_size)

        if not np.allclose(inpt_sgnl.flatten(), inpt_sgnl_raw[:n_time_steps]):
            log.warning("Input signal reshaping mismatch for case %s", case_name)

        gt_sgnl = inpt_dt["latents"]

        gen_sgnl = inf_mod_gpt.model_bd(inpt_sgnl)
        gen_sgnl = gen_sgnl.reshape(-1, gt_sgnl.shape[-1])
        log.info("Case %s — input %s, output %s", case_name, inpt_sgnl.shape, gt_sgnl.shape)

        # Load scaler once and reuse for both cylinder and latent inverse-scaling.
        # Scaler files live alongside the input .npz files in gpt_inputs_dir.
        file_scaler = os.path.join(data_dir, f"scaler_{case_name}.npz")
        if not os.path.exists(file_scaler):
            raise FileNotFoundError(f"Scaler file not found: {file_scaler}")

        scaler   = np.load(file_scaler)
        cyl_displ = inverse_scale_tensor(
            inpt_sgnl_raw[:n_time_steps],
            scaler["min_val_cyl"], scaler["max_val_cyl"],
            range_scaling=[0, 1],
        )
        gen_sgnl = inverse_scale_tensor(
            gen_sgnl, scaler["min_val_lat"], scaler["max_val_lat"], range_scaling=[0, 1],
        )
        gt_sgnl = inverse_scale_tensor(
            gt_sgnl, scaler["min_val_lat"], scaler["max_val_lat"], range_scaling=[0, 1],
        )

        np.savez(
            os.path.join(saving_path_traj, f"latents_{case_name}.npz"),
            target_latents=gt_sgnl,
            predicted_latents=gen_sgnl,
            input_displacement=cyl_displ,
        )

        if cfg["plot"]["signals"]:
            gen_sgnl_2d = gen_sgnl.reshape(-1, 3)
            gt_sgnl_2d  = gt_sgnl.reshape(-1, 3)[:n_time_steps]
            time      = np.arange(gen_sgnl_2d.shape[0]) / sampl_freq  # [s]
            norm_time = time * nat_freq  # normalised by Strouhal period

            color_truth = "dimgray"
            color_pred  = "seagreen"

            fig, ax = plt.subplots(3, 1, figsize=(12, 9))
            ax[0].plot(norm_time, gt_sgnl_2d[:, 0], color=color_truth, label="Ground truth")
            ax[0].plot(norm_time, gen_sgnl_2d[:, 0], color=color_pred,  label="Predicted")
            ax[0].tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
            ax[0].set_ylabel(r"$\zeta_1$")
            ax[1].plot(norm_time, gt_sgnl_2d[:, 1], color=color_truth, label="Ground truth")
            ax[1].plot(norm_time, gen_sgnl_2d[:, 1], color=color_pred,  label="Predicted")
            ax[1].tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
            ax[1].set_ylabel(r"$\zeta_2$")
            ax[2].plot(norm_time, gt_sgnl_2d[:, 2], color=color_truth, label="Ground truth")
            ax[2].plot(norm_time, gen_sgnl_2d[:, 2], color=color_pred,  label="Predicted")
            ax[2].set_ylabel(r"$\zeta_3$")
            ax[2].set_xlabel("$t/t_n$")
            plt.tight_layout()
            plt.savefig(os.path.join(saving_path_plot_traj, f"{case_name}_traj.pdf"))
            plt.close(fig)  # prevent figure accumulation over many cases


def run_decoder_stage(cfg: dict) -> None:
    """Reconstruct flow fields from saved latent trajectories.

    Loads the pretrained VAE-GAN decoder, reads the latent ``.npz`` files
    produced by :func:`run_transformer_stage`, and generates predicted and
    target flow-field reconstructions for every test case.

    Args:
        cfg: Configuration dictionary loaded from ``configs/run.yaml``.
    """
    log = logging.getLogger(__name__)
    working_directory = cfg["paths"]["working_directory"]
    save_directory    = cfg["paths"]["save_directory"]
    saving_path       = os.path.join(save_directory, "results")

    generator_hparams = {
        "filter_chn":    cfg["vae_gan"]["filter_chn"],
        "latent_dim":    cfg["vae_gan"]["latent_dim"],
        "activation_fn": cfg["vae_gan"]["activation_fn"],
    }
    logger_params = {
        "log_dir": os.path.join(
            working_directory, "pretrained_models", "checkpoints_autoencoder",
        )
    }

    sample_file = cfg["paths"]["sample_file"]
    sample_data = np.load(sample_file)
    crop_h, crop_w = cfg["decoder"]["crop_height"], cfg["decoder"]["crop_width"]
    sample_batch = (
        sample_data["velocities"][:8, :crop_h, :crop_w],
        np.zeros(8),
        sample_data["mask"][:8, :crop_h, :crop_w],
    )
    inf_mod_gen = post_gan_vae.initialize_inference_module(
        generator_class=mask_Gan_VAE,
        generator_hparams=generator_hparams,
        logger_params=logger_params,
        sample_batch=sample_batch,
    )

    flow_data_dir = cfg["paths"]["flow_data_dir"]
    flow_files    = sorted(os.listdir(flow_data_dir))
    log.info("Flow files found: %s", flow_files)

    latent_data_dir = os.path.join(saving_path, "trajectories")
    latent_files    = sorted(os.listdir(latent_data_dir))
    log.info("Latent files found: %s", latent_files)

    if len(flow_files) != len(latent_files):
        raise RuntimeError(
            f"Mismatch: {len(flow_files)} flow files vs {len(latent_files)} latent files. "
            "Run the transformer stage first."
        )

    transform = v2.CenterCrop(size=(crop_h, crop_w))
    shape     = tuple(cfg["decoder"]["shape"])  # (H_feat, W_feat) fed to CNN decoder

    save_path_plots = os.path.join(saving_path, "plots_flow")
    data_save_path  = os.path.join(saving_path, "flow_data")
    os.makedirs(save_path_plots, exist_ok=True)
    os.makedirs(data_save_path,  exist_ok=True)

    batch_size     = cfg["transformer"]["block_size"]
    n_time_steps   = cfg["physics"]["n_time_steps"]
    diameter       = cfg["physics"]["diameter"]         # [m] cylinder outer diameter
    frame_idx_plot = cfg["physics"]["frame_index_plot"] # snapshot index for single-frame plots
    y_start        = cfg["physics"]["y_slice_start"]    # valid PIV grid rows
    y_end          = cfg["physics"]["y_slice_end"]

    for case_idx in range(len(latent_files)):
        case_name   = post_transformer.get_case_name_from_file(flow_files[case_idx])
        log.info("Processing case: %s", case_name)

        flow_file   = os.path.join(flow_data_dir,  flow_files[case_idx])
        latent_file = os.path.join(latent_data_dir, latent_files[case_idx])

        scale_values = np.load(flow_file)["norm_values"]
        latents_pred = np.load(latent_file)["predicted_latents"]
        latents_gt   = np.load(latent_file)["target_latents"]
        log.info("  latents_pred %s  latents_gt %s", latents_pred.shape, latents_gt.shape)

        n_batches = latents_pred.shape[0] // batch_size

        rcnst_pred = np.concatenate([
            inf_mod_gen.model_bd.decoder(
                latents_pred[j * batch_size:(j + 1) * batch_size]
                            .reshape(batch_size, 1, 1, latents_pred.shape[-1]),
                shape,
            )
            for j in range(n_batches)
        ], axis=0)
        rcnst_pred = inverse_scale_tensor(
            rcnst_pred, scale_values[:1], scale_values[1:], range_scaling=[0, 1],
        )
        log.info("  rcnst_pred %s", rcnst_pred.shape)

        rcnst_trgt = np.concatenate([
            inf_mod_gen.model_bd.decoder(
                latents_gt[j * batch_size:(j + 1) * batch_size]
                          .reshape(batch_size, 1, 1, latents_gt.shape[-1]),
                shape,
            )
            for j in range(n_batches)
        ], axis=0)
        rcnst_trgt = inverse_scale_tensor(
            rcnst_trgt, scale_values[:1], scale_values[1:], range_scaling=[0, 1],
        )
        log.info("  rcnst_trgt %s", rcnst_trgt.shape)

        flow_data = np.load(flow_file)
        gt   = apply_transforms(flow_data["velocities"][:n_time_steps], transform)
        gt   = inverse_scale_tensor(gt, scale_values[:1], scale_values[1:], range_scaling=[0, 1])
        mask = apply_transforms(flow_data["mask"][:n_time_steps, ..., None], transform)
        log.info("  gt %s  mask %s", gt.shape, mask.shape)

        np.savez(
            os.path.join(data_save_path, f"flow_data_{case_name}.npz"),
            ground_truth_fields=gt,
            predicted_fields=rcnst_pred,
            target_fields=rcnst_trgt,
            mask=mask,
        )
        log.info("  Saved flow data → %s", data_save_path)

        if cfg["plot"]["fields"]:
            mgn_gt         = np.sqrt(np.sum(gt**2,         axis=-1))
            mgn_rcnst_trgt = np.sqrt(np.sum(rcnst_trgt**2, axis=-1))
            mgn_rcnst_pred = np.sqrt(np.sum(rcnst_pred**2, axis=-1))

            plot_mask      = 1 - mask  # 1 where cylinder body occludes the flow
            mgn_gt         = np.ma.masked_array(mgn_gt,         plot_mask)
            mgn_rcnst_trgt = np.ma.masked_array(mgn_rcnst_trgt, plot_mask)
            mgn_rcnst_pred = np.ma.masked_array(mgn_rcnst_pred, plot_mask)

            x        = flow_data["x"] / 1000                       # [mm] → [m], then /D done via axis labels
            y        = flow_data["y"][y_start:y_end] / 1000
            cyl_disp = flow_data["cyl_displ"][frame_idx_plot] / diameter  # normalised displacement

            np.savez(os.path.join(data_save_path, "grid.npz"), x=x, y=y)

            fill_color = [0.76, 0.77, 0.8, 0.8]
            edge_color = [0.0,  0.0,  0.0, 1.0]

            vmin   = min(np.min(mgn_gt), np.min(mgn_rcnst_trgt), np.min(mgn_rcnst_pred))
            vmax   = max(np.max(mgn_gt), np.max(mgn_rcnst_trgt), np.max(mgn_rcnst_pred))
            levels = np.linspace(vmin, vmax, 20)

            img2plot  = [mgn_gt[frame_idx_plot], mgn_rcnst_trgt[frame_idx_plot], mgn_rcnst_pred[frame_idx_plot]]
            save_name = ["gt", "rcnst_trgt", "rcnst_pred"]

            # fig_idx used here to avoid shadowing the outer case_idx variable
            for fig_idx, img in enumerate(img2plot):
                fig, ax = plt.subplots(1, 1, figsize=(10, 6))
                cf0 = ax.contourf(x, y, img, levels=levels, cmap=cm.vik, vmin=vmin, vmax=vmax)
                ax.contour(cf0, levels=cf0.levels, colors="k", linewidths=0.5)
                ax.add_patch(plt.Circle(
                    (0.0, cyl_disp), 0.5, fill=True,
                    facecolor=fill_color, edgecolor=edge_color,
                ))
                cbar = fig.colorbar(cf0, ax=ax, orientation="vertical", pad=0.05, shrink=0.6)
                cbar.ax.tick_params(labelsize=18)
                ax.set_xlabel("$x/D$", fontsize=28, labelpad=5)
                ax.set_ylabel("$y/D$", fontsize=28, labelpad=5)
                ax.set_aspect("equal", "box")
                plt.savefig(
                    os.path.join(save_path_plots, f"{case_name}_{save_name[fig_idx]}.pdf"),
                    bbox_inches="tight",
                )
                plt.close(fig)  # prevent figure accumulation over many cases


def main() -> None:
    """Parse CLI arguments, load config, and dispatch pipeline stages."""
    parser = argparse.ArgumentParser(
        description="ViVaLDy inference pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="configs/run.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--stage",
        choices=["transformer", "decoder", "all"],
        default="all",
        help=(
            "'transformer': generate latent trajectories from cylinder signals; "
            "'decoder': reconstruct flow fields from saved latents; "
            "'all': run both stages in sequence."
        ),
    )
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    working_directory = cfg["paths"]["working_directory"]
    os.chdir(working_directory)

    setup_logging(cfg.get("logging", {}).get("level", "INFO"))
    log = logging.getLogger(__name__)
    log.info("ViVaLDy pipeline starting — stage: %s", args.stage)

    if args.stage in ("transformer", "all"):
        run_transformer_stage(cfg)
    if args.stage in ("decoder", "all"):
        run_decoder_stage(cfg)

    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()
