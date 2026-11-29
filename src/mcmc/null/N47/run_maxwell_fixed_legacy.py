import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import gaussian_kde, maxwell, weibull_min
from scipy.special import logsumexp, gamma

import time
import multiprocessing as mp
import sys
import pickle
from pathlib import Path


# Resolve inputs and output directories from the repository location.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_root = next(p for p in _ArchivePath(__file__).resolve().parents if (p / "config.json").is_file())
_archive_sys.path.insert(0, str(_archive_root / "scripts"))
from archive_paths import DATA as _archive_data, run_dir as _archive_run_dir

# ============================================================
# 0. Output directory
# ============================================================

outdir = _archive_run_dir("mcmc_null/N47/maxwell_fixed")

outdir.mkdir(parents=True, exist_ok=True)

try:
    import corner
except ImportError:
    corner = None


# ============================================================
# 1. No-kick-spin-up physical model
# ============================================================
def simulate_population_no_kick_spinup(N_sim, theta):
    """
    No-kick-spin-up comparison model.

    This is the model requested by the referee:
        Delta Omega_rms = 0

    Therefore, the spin angular momentum is not affected by the natal kick.
    The initial spin scale is determined only by the birth-spin component.

    Parameters
    ----------
    theta : array-like, length 4

        0. sigma_v      : Maxwellian 3D kick velocity scale, km/s
        1. P_b_star_ms  : baseline birth spin period, ms
        2. k_w          : Weibull shape parameter
        3. f_evo        : period evolution factor

    Returns
    -------
    sim_logP : ndarray
        log10(P_obs / s)

    sim_logV : ndarray
        log10(V_trans / cm s^-1)
    """

    try:
        sigma_v, P_b_star_ms, k_w, f_evo = theta
    except ValueError:
        return np.array([]), np.array([])

    # --------------------------------------------------------
    # Fixed neutron-star constants
    # --------------------------------------------------------
    I_ns = 1.0e45  # g cm^2

    # --------------------------------------------------------
    # Birth spin angular momentum
    # --------------------------------------------------------
    P_b_s = P_b_star_ms * 1.0e-3
    S_b_star = (2.0 * np.pi * I_ns) / P_b_s

    # --------------------------------------------------------
    # Kick velocity distribution
    # --------------------------------------------------------
    v_3d_kms = maxwell.rvs(scale=sigma_v, size=N_sim)
    v_3d_cgs = v_3d_kms * 1.0e5

    # Isotropic projection from 3D velocity to transverse velocity
    u = np.random.uniform(-1.0, 1.0, N_sim)
    sin_proj = np.sqrt(1.0 - u**2)
    v_trans = v_3d_cgs * sin_proj

    # --------------------------------------------------------
    # Referee-requested null model:
    # Delta Omega_rms = 0
    #
    # Since Delta Omega_rms = Delta S_rms / I_ns,
    # this is equivalent to Delta S_rms = 0.
    # --------------------------------------------------------
    delta_S_sq_mean = 0.0

    S0_rms_val = np.sqrt(S_b_star**2 + delta_S_sq_mean)

    # In this model, P0_rms is exactly P_b_s.
    # We keep the expression below to preserve the same structure
    # as the full model.
    P0_rms = (2.0 * np.pi * I_ns) / S0_rms_val

    # --------------------------------------------------------
    # Weibull birth-period distribution
    # --------------------------------------------------------
    gamma_factor = np.sqrt(gamma(1.0 + 2.0 / k_w))
    lambda_w = P0_rms / gamma_factor

    P_birth = weibull_min.rvs(c=k_w, scale=lambda_w, size=N_sim)

    # --------------------------------------------------------
    # Period evolution and selection
    # --------------------------------------------------------
    P_obs = P_birth * f_evo

    # Smooth detectability around P = 0.1 s
    p_detect = 1.0 / (1.0 + np.exp(-(P_obs - 0.1) / 0.01))
    random_roll = np.random.rand(N_sim)

    mask = (random_roll < p_detect) & (P_obs < 100.0) & (v_trans > 0.0)

    return np.log10(P_obs[mask]), np.log10(v_trans[mask])


# ============================================================
# 2. Prior and likelihood for no-kick-spin-up model
# ============================================================
def log_prior_no_kick(theta):
    """
    Prior for the Delta Omega_rms = 0 comparison model.

    Parameters
    ----------
    theta : array-like, length 4

        0. sigma_v
        1. P_b_star_ms
        2. k_w
        3. f_evo
    """

    if len(theta) != 4:
        return -np.inf

    sigma_v, P_b_star_ms, k_w, f_evo = theta

    if not (10.0 < sigma_v < 1500.0):
        return -np.inf

    if not (10.0 < P_b_star_ms < 5000.0):
        return -np.inf

    if not (0.1 < k_w < 5.0):
        return -np.inf

    if not (1.0 < f_evo < 50.0):
        return -np.inf

    return 0.0


def log_likelihood_no_kick(theta, obs_data):
    """
    KDE likelihood for the Delta Omega_rms = 0 model.
    """

    lp = log_prior_no_kick(theta)

    if not np.isfinite(lp):
        return -np.inf

    try:
        sim_logP, sim_logV = simulate_population_no_kick_spinup(5000, theta)
    except Exception:
        return -np.inf

    if len(sim_logP) < 50:
        return -np.inf

    try:
        values = np.vstack([sim_logP, sim_logV])
        kernel = gaussian_kde(values, bw_method="scott")

        obs_P_mat, obs_V_mat = obs_data
        n_obs, n_samples = obs_P_mat.shape

        check_points = np.vstack([
            obs_P_mat.ravel(),
            obs_V_mat.ravel(),
        ])

        log_pdf_all = kernel.logpdf(check_points)

        # Avoid extremely negative numerical tails from dominating
        log_pdf_all = np.maximum(log_pdf_all, -100.0)

        log_pdf_mat = log_pdf_all.reshape(n_obs, n_samples)

        log_likelihood_per_star = (
            logsumexp(log_pdf_mat, axis=1) - np.log(n_samples)
        )

        return np.sum(log_likelihood_per_star) + lp

    except Exception:
        return -np.inf


# ============================================================
# 3. Single-chain MCMC
# ============================================================
def run_single_chain_no_kick(args):
    """
    Run one Metropolis-Hastings chain for the no-kick-spin-up model.
    """

    seed, start_theta, n_steps, obs_data, is_representative = args

    np.random.seed(seed)

    ndim = len(start_theta)

    current_theta = np.array(start_theta) * (
        1.0 + np.random.normal(0.0, 0.01, ndim)
    )

    current_lp = log_likelihood_no_kick(current_theta, obs_data)

    if current_lp == -np.inf:
        current_theta = np.array(start_theta, dtype=float)
        current_lp = log_likelihood_no_kick(current_theta, obs_data)

    chain = []
    accepted = 0

    # Parameter order:
    # sigma_v, P_b_star_ms, k_w, f_evo
    step_scale = np.array([
        10.0,   # sigma_v
        20.0,   # P_b_star_ms
        0.05,   # k_w
        0.20,   # f_evo
    ])

    start_time = time.time()

    for i in range(n_steps):
        proposal = current_theta + np.random.normal(0.0, 1.0, ndim) * step_scale

        proposal_lp = log_likelihood_no_kick(proposal, obs_data)

        if proposal_lp > -np.inf:
            if current_lp == -np.inf:
                ratio = 1.0
            else:
                # Prevent overflow
                delta_lp = proposal_lp - current_lp
                ratio = np.exp(min(delta_lp, 700.0))

            if np.random.rand() < ratio:
                current_theta = proposal
                current_lp = proposal_lp
                accepted += 1

        chain.append(current_theta.copy())

        if is_representative and (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            steps_done = i + 1
            avg_time = elapsed / steps_done
            remain = (n_steps - steps_done) * avg_time

            print(
                f"[进度] {steps_done / n_steps * 100:.1f}% "
                f"({steps_done}/{n_steps}) "
                f"| Acc: {accepted / steps_done:.2f} "
                f"| ETA: {remain / 60:.1f} min"
            )
            sys.stdout.flush()

    return np.array(chain), accepted / n_steps


# ============================================================
# 4. Main program
# ============================================================
if __name__ == "__main__":
    import argparse as _archive_argparse
    _parser = _archive_argparse.ArgumentParser(description="Re-run the archived MCMC configuration.")
    _parser.add_argument("--execute-fit", action="store_true")
    _parser.add_argument("--ncores", type=int, default=300)
    _parser.add_argument("--steps", type=int, default=2000)
    _args = _parser.parse_args()
    if not _args.execute_fit:
        _parser.error("Use --execute-fit to launch sampling.")
    if _args.ncores < 1 or _args.steps < 2:
        _parser.error("Require positive ncores and at least two steps.")

    # --------------------------------------------------------
    # Data path
    # --------------------------------------------------------
    base_path = str(_archive_data) + "/"

    # --------------------------------------------------------
    # Load original data only for consistency check
    # --------------------------------------------------------
    try:
        raw_velocities = np.loadtxt(base_path + "vtrans_87_data.txt")
        raw_periods = np.loadtxt(base_path + "period_87_data.txt")
        raw_v_err_low = np.loadtxt(base_path + "v_err_low_87_data.txt")
        raw_v_err_up = np.loadtxt(base_path + "v_err_up_87_data.txt")
    except Exception as e:
        print(f"数据加载失败: {e}")
        sys.exit(1)

    mask_period = raw_periods > 0.1
    mask_velocity = (raw_velocities <= 1000.0) & (raw_velocities > 10.0)
    final_mask = mask_period & mask_velocity

    print("Original raw sample size:", len(raw_periods))
    print("Raw sample after mask:", np.sum(final_mask))

    # --------------------------------------------------------
    # Load 47-source LSR-corrected velocity data
    # --------------------------------------------------------
    clean_velocities = np.loadtxt(base_path + "vpec_lsr_median_47.txt")
    clean_err_low = np.loadtxt(base_path + "vpec_lsr_err_low_47.txt")
    clean_err_up = np.loadtxt(base_path + "vpec_lsr_err_up_47.txt")
    clean_periods = np.loadtxt(base_path + "period_2_new_47.txt")

    n_obs = len(clean_periods)

    print(f"载入 {n_obs} 个有效观测源。")

    # --------------------------------------------------------
    # Load LSR-corrected transverse peculiar velocity samples
    # --------------------------------------------------------
    N_samples_per_obs = 100

    obs_velocity_samples = np.loadtxt(
        base_path + "vpec_lsr_samples_matrix_47x100.txt"
    )

    print("obs_velocity_samples shape:", obs_velocity_samples.shape)

    if obs_velocity_samples.shape == (N_samples_per_obs, n_obs):
        print("Detected transposed velocity matrix. Transposing.")
        obs_velocity_samples = obs_velocity_samples.T

    if obs_velocity_samples.shape != (n_obs, N_samples_per_obs):
        raise ValueError(
            f"Expected obs_velocity_samples shape "
            f"{(n_obs, N_samples_per_obs)}, "
            f"but got {obs_velocity_samples.shape}."
        )

    if not np.all(np.isfinite(obs_velocity_samples)):
        raise ValueError("obs_velocity_samples contains NaN or inf.")

    if np.any(obs_velocity_samples <= 0):
        raise ValueError("obs_velocity_samples contains non-positive velocities.")

    # --------------------------------------------------------
    # Construct observed cloud in log space
    #
    # Model returns log10(V_trans / cm s^-1).
    # Observed velocities are km/s, so multiply by 1e5.
    # --------------------------------------------------------
    obs_logV_cloud = np.log10(obs_velocity_samples * 1.0e5)

    obs_logP_cloud = np.tile(
        np.log10(clean_periods)[:, np.newaxis],
        (1, N_samples_per_obs),
    )

    obs_data = (obs_logP_cloud, obs_logV_cloud)

    # --------------------------------------------------------
    # Parallel MCMC setup
    # --------------------------------------------------------
    n_cores = _args.ncores

    try:
        max_cpu = mp.cpu_count()
        if n_cores > max_cpu:
            n_cores = max_cpu
    except Exception:
        pass

    print(
        f"\n>>> 启动并行 MCMC ({n_cores} 核心) "
        f"- DeltaOmega_rms = 0 no-kick-spin-up model..."
    )

    steps_per_chain = _args.steps

    # Parameter order:
    # sigma_v, P_b_star_ms, k_w, f_evo
    init_guess = [
        265.0,   # sigma_v
        400.0,   # P_b_star_ms
        1.0,     # k_w
        5.0,     # f_evo
    ]

    seeds = [1000 + i for i in range(n_cores)]

    tasks = []
    for i, seed in enumerate(seeds):
        is_representative = (i == 0)
        tasks.append(
            (seed, init_guess, steps_per_chain, obs_data, is_representative)
        )

    start_time = time.time()

    results = []

    with mp.Pool(processes=n_cores) as pool:
        iterator = pool.imap_unordered(run_single_chain_no_kick, tasks)
        for result in iterator:
            results.append(result)

    print(f"\n>>> 计算完成! 耗时: {time.time() - start_time:.1f} s")

    # --------------------------------------------------------
    # Combine chains
    # --------------------------------------------------------
    all_chains = []
    acc_rates = []

    for chain, acc in results:
        burn_in = int(steps_per_chain * 0.3)

        if len(chain) > burn_in:
            all_chains.append(chain[burn_in:])

        acc_rates.append(acc)

    print(f"平均接受率: {np.mean(acc_rates):.3f}")

    combined_samples = np.vstack(all_chains)

    best_theta = np.median(combined_samples, axis=0)

    labels = [
        r"$\sigma_v$ (km/s)",
        r"$P_{b,*}$ (ms)",
        r"$k_w$",
        r"$f_{\rm evo}$",
    ]

    print("\n>>> 最佳拟合参数 Median:")
    for label, value in zip(labels, best_theta):
        print(f"{label}: {value:.4f}")

    # Also print 16/50/84 intervals
    q16, q50, q84 = np.percentile(combined_samples, [16, 50, 84], axis=0)

    print("\n>>> 16/50/84 percentiles:")
    for label, a, b, c in zip(labels, q16, q50, q84):
        print(
            f"{label}: "
            f"{b:.4f} +{c - b:.4f} -{b - a:.4f}"
        )

    # --------------------------------------------------------
    # Save posterior samples
    # --------------------------------------------------------
    save_dict = {
        "model_name": "M_47_no_kick_spinup_DeltaOmega0",
        "description": "Comparison model with Delta Omega_rms = 0",
        "columns": [
            "sigma_v",
            "Pb_ms",
            "k_w",
            "f_evo",
        ],
        "samples": combined_samples,
        "best_theta_median": best_theta,
        "percentile_16": q16,
        "percentile_50": q50,
        "percentile_84": q84,
        "acceptance_rates": np.array(acc_rates),
    }

    posterior_file = outdir / "posterior_young_M_47_no_kick_spinup_4param.pkl"

    with open(posterior_file, "wb") as f:
        pickle.dump(save_dict, f)

    print(f">>> 已保存 posterior pickle: {posterior_file}")

    np.savetxt(
        outdir / "posterior_young_M_47_no_kick_spinup_4param.txt",
        combined_samples,
        header="sigma_v Pb_ms k_w f_evo",
    )

    # --------------------------------------------------------
    # Corner plot
    # --------------------------------------------------------
    if corner is not None:
        fig = corner.corner(
            combined_samples,
            labels=labels,
            quantiles=[0.16, 0.5, 0.84],
            color="#444444",
            show_titles=True,
            title_fmt=".2f",
        )

        corner_file = outdir / "corner_47_no_kick_spinup_4param.png"
        fig.savefig(corner_file, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f">>> 已保存 corner plot: {corner_file}")
    else:
        print(">>> 未安装 corner，跳过 corner plot。")

    # --------------------------------------------------------
    # Posterior predictive scatter for the no-kick-spin-up model
    # --------------------------------------------------------
    sim_logP_no_kick, sim_logV_cgs_no_kick = simulate_population_no_kick_spinup(
        20000,
        best_theta,
    )

    sim_logV_kms_no_kick = sim_logV_cgs_no_kick - 5.0

    data_out = np.column_stack([
        sim_logP_no_kick,
        sim_logV_kms_no_kick,
    ])

    no_kick_scatter_file = outdir / "p_v_scatter_47_no_kick_spinup_4param.txt"

    np.savetxt(
        no_kick_scatter_file,
        data_out,
        header="log10P log10V_kms",
    )

    print(f">>> 已保存 no-kick-spin-up 散点数据: {no_kick_scatter_file}")

    # --------------------------------------------------------
    # Observational data for plotting
    # --------------------------------------------------------
    v_lsr_16 = np.percentile(obs_velocity_samples, 16, axis=1)
    v_lsr_50 = np.percentile(obs_velocity_samples, 50, axis=1)
    v_lsr_84 = np.percentile(obs_velocity_samples, 84, axis=1)

    obs_logP_plot = np.log10(clean_periods)
    obs_logV_plot = np.log10(v_lsr_50)

    yerr_low = obs_logV_plot - np.log10(np.maximum(v_lsr_16, 1.0e-10))
    yerr_up = np.log10(v_lsr_84) - obs_logV_plot

    # --------------------------------------------------------
    # Figure 2 extension:
    # observed data + full model if available + no-kick model
    # --------------------------------------------------------
    plt.figure(figsize=(9, 7))

    # Try to overlay the previous full model posterior predictive scatter
    full_model_scatter_file = outdir / "p_v_scatter_47_M_8.txt"

    if full_model_scatter_file.exists():
        full_model_data = np.loadtxt(full_model_scatter_file)

        plt.scatter(
            full_model_data[:, 0],
            full_model_data[:, 1],
            s=10,
            color="red",
            alpha=0.08,
            label=r"Full model, kick spin-up allowed",
            zorder=1,
        )

        print(f">>> 已叠加 full model scatter: {full_model_scatter_file}")
    else:
        print(
            f">>> 未找到 full model scatter 文件: {full_model_scatter_file}"
        )
        print(">>> 本图只显示 no-kick-spin-up model 和观测点。")

    # No-kick-spin-up posterior predictive scatter
    plt.scatter(
        sim_logP_no_kick,
        sim_logV_kms_no_kick,
        s=10,
        color="gray",
        alpha=0.12,
        label=r"No kick spin-up, $\Delta\Omega_{\rm rms}=0$",
        zorder=2,
    )

    # Observed data
    plt.errorbar(
        obs_logP_plot,
        obs_logV_plot,
        yerr=[yerr_low, yerr_up],
        fmt="o",
        color="blue",
        ecolor="#2C7BB6",
        elinewidth=1.0,
        capsize=2,
        label="Observed LSR-corrected",
        zorder=10,
    )

    plt.xlabel(r"$\log_{10}(P / {\rm s})$")
    plt.ylabel(r"$\log_{10}(V_{\rm trans} / {\rm km\,s^{-1}})$")

    plt.title(
        r"Period--velocity comparison with "
        r"$\Delta\Omega_{\rm rms}=0$ model"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_file = outdir / "pv_scatter_47_compare_full_vs_no_kick_spinup.png"

    plt.savefig(fig_file, dpi=300, bbox_inches="tight")
    plt.close()

    print(f">>> 已保存 Figure 2 对照图: {fig_file}")

    # --------------------------------------------------------
    # Also save a no-kick-only version
    # --------------------------------------------------------
    plt.figure(figsize=(9, 7))

    plt.scatter(
        sim_logP_no_kick,
        sim_logV_kms_no_kick,
        s=10,
        color="gray",
        alpha=0.12,
        label=r"No kick spin-up, $\Delta\Omega_{\rm rms}=0$",
        zorder=2,
    )

    plt.errorbar(
        obs_logP_plot,
        obs_logV_plot,
        yerr=[yerr_low, yerr_up],
        fmt="o",
        color="blue",
        ecolor="#2C7BB6",
        elinewidth=1.0,
        capsize=2,
        label="Observed LSR-corrected",
        zorder=10,
    )

    plt.xlabel(r"$\log_{10}(P / {\rm s})$")
    plt.ylabel(r"$\log_{10}(V_{\rm trans} / {\rm km\,s^{-1}})$")

    plt.title(
        r"No-kick-spin-up model "
        r"($\Delta\Omega_{\rm rms}=0$)"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_file_no_kick_only = outdir / "pv_scatter_47_no_kick_spinup_only.png"

    plt.savefig(fig_file_no_kick_only, dpi=300, bbox_inches="tight")
    plt.close()

    print(f">>> 已保存 no-kick-only 图: {fig_file_no_kick_only}")

    print()
    print("=" * 80)
    print("Finished no-kick-spin-up comparison run.")
    print("=" * 80)
    print("Saved files:")
    print(f"  {posterior_file}")
    print(f"  {outdir / 'posterior_young_M_47_no_kick_spinup_4param.txt'}")
    print(f"  {outdir / 'corner_47_no_kick_spinup_4param.png'}")
    print(f"  {no_kick_scatter_file}")
    print(f"  {fig_file}")
    print(f"  {fig_file_no_kick_only}")
