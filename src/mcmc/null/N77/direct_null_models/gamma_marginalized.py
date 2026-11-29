# Direct null model derived from the recovered original 47-source null program.
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, maxwell, weibull_min
from scipy.special import logsumexp, gamma
import time
import multiprocessing as mp
import sys
import pickle
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, gamma as gamma_dist, weibull_min, norm
from scipy.special import logsumexp, gamma
import time
import multiprocessing as mp
import sys
from pathlib import Path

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
        k_kick, theta_kick, P_b_star_ms, k_w, f_evo, M_sol, I_45 = theta
    except ValueError:
        return (np.array([]), np.array([]))
    I_ns = I_45 * 1e+45
    P_b_s = P_b_star_ms * 0.001
    S_b_star = 2.0 * np.pi * I_ns / P_b_s
    v_3d_kms = gamma_dist.rvs(a=k_kick, scale=theta_kick, size=N_sim)
    v_3d_cgs = v_3d_kms * 100000.0
    u = np.random.uniform(-1.0, 1.0, N_sim)
    sin_proj = np.sqrt(1.0 - u ** 2)
    v_trans = v_3d_cgs * sin_proj
    delta_S_sq_mean = 0.0
    S0_rms_val = np.sqrt(S_b_star ** 2 + delta_S_sq_mean)
    P0_rms = 2.0 * np.pi * I_ns / S0_rms_val
    gamma_factor = np.sqrt(gamma(1.0 + 2.0 / k_w))
    lambda_w = P0_rms / gamma_factor
    P_birth = weibull_min.rvs(c=k_w, scale=lambda_w, size=N_sim)
    P_obs = P_birth * f_evo
    p_detect = 1.0 / (1.0 + np.exp(-(P_obs - 0.1) / 0.01))
    random_roll = np.random.rand(N_sim)
    mask = (random_roll < p_detect) & (P_obs < 100.0) & (v_trans > 0.0)
    return (np.log10(P_obs[mask]), np.log10(v_trans[mask]))

def log_prior_no_kick(theta):
    if len(theta) != 7:
        return -np.inf
    k_kick, theta_kick, Pb_ms, k, f, M_sol, I_45 = theta
    if not 0.5 < k_kick < 10.0:
        return -np.inf
    if not 10.0 < theta_kick < 1000.0:
        return -np.inf
    if not 10.0 < Pb_ms < 5000.0:
        return -np.inf
    if not 0.1 < k < 5.0:
        return -np.inf
    if not 1.0 < f < 50.0:
        return -np.inf
    if not 0.8 < M_sol < 2.5:
        return -np.inf
    if not 0.5 < I_45 < 3.0:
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
        kernel = gaussian_kde(values, bw_method='scott')
        obs_P_mat, obs_V_mat = obs_data
        n_obs, n_samples = obs_P_mat.shape
        check_points = np.vstack([obs_P_mat.ravel(), obs_V_mat.ravel()])
        log_pdf_all = kernel.logpdf(check_points)
        log_pdf_all = np.maximum(log_pdf_all, -100.0)
        log_pdf_mat = log_pdf_all.reshape(n_obs, n_samples)
        log_likelihood_per_star = logsumexp(log_pdf_mat, axis=1) - np.log(n_samples)
        return np.sum(log_likelihood_per_star) + lp
    except Exception:
        return -np.inf

def run_single_chain_no_kick(args):
    """
    Run one Metropolis-Hastings chain for the no-kick-spin-up model.
    """
    seed, start_theta, n_steps, obs_data, is_representative = args
    np.random.seed(seed)
    ndim = len(start_theta)
    current_theta = np.array(start_theta) * (1.0 + np.random.normal(0.0, 0.01, ndim))
    current_lp = log_likelihood_no_kick(current_theta, obs_data)
    if current_lp == -np.inf:
        current_theta = np.array(start_theta, dtype=float)
        current_lp = log_likelihood_no_kick(current_theta, obs_data)
    chain = []
    accepted = 0
    step_scale = np.array([0.1, 10, 20.0, 0.05, 0.2, 0.05, 0.05])
    start_time = time.time()
    for i in range(n_steps):
        proposal = current_theta + np.random.normal(0.0, 1.0, ndim) * step_scale
        proposal_lp = log_likelihood_no_kick(proposal, obs_data)
        if proposal_lp > -np.inf:
            if current_lp == -np.inf:
                ratio = 1.0
            else:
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
            print(f'[进度] {steps_done / n_steps * 100:.1f}% ({steps_done}/{n_steps}) | Acc: {accepted / steps_done:.2f} | ETA: {remain / 60:.1f} min')
            sys.stdout.flush()
    return (np.array(chain), accepted / n_steps)
