"""Configuration for reproducing Chen et al. (2025), AL-SAC EV charging.

Paper: "A deep reinforcement learning-based charging scheduling approach
with augmented Lagrangian for electric vehicles",
Applied Energy 378 (2025) 124706.

All values come from the paper (Table 1, Table 2, Section 4.1/4.2) unless
marked [ASSUMPTION] -- those are NOT reported in the paper and were chosen
by us. See README.md -> "Reproduction assumptions and deviations".
"""
from dataclasses import dataclass

# Penalty coefficients used for the DDPG / SAC baselines (Section 4.2):
# reward is reshaped as R_t - sigma * R^c_t with sigma in {1.2, 0.12}.
PENALTY_SIGMAS = (1.2, 0.12)


@dataclass
class EnvConfig:
    # ---- episode / battery (Section 4.1) ----
    n_hours: int = 24                    # one episode = one entire day
    battery_capacity_kwh: float = 24.0   # Nissan Leaf
    soc_min_kwh: float = 4.8             # 20 % of capacity
    soc_target_kwh: float = 24.0         # fully charged at departure
    p_max_kw: float = 6.0                # action a in [-6, 6] kW (negative = discharge)
    charge_efficiency: float = 1.0       # E7: grid-side charging energy -> battery
    discharge_efficiency: float = 1.0    # E7: battery energy -> grid-side sales
    degradation_cny_per_kwh: float = 0.0 # E7: linear cost per grid-side throughput
    time_step_hours: float = 1.0
    jc_bar_kwh: float = 0.1              # E4/A4: one compliant-session threshold (kWh)
    gamma: float = 0.995

    # ---- EV behaviour model, truncated normals (Table 1) ----
    arrival_mean: float = 18.0
    arrival_std: float = 1.0
    arrival_low: float = 15.0
    arrival_high: float = 21.0
    departure_mean: float = 8.0
    departure_std: float = 1.0
    departure_low: float = 6.0
    departure_high: float = 11.0
    soc0_mean: float = 0.50              # arrival SOC as fraction of capacity
    soc0_std: float = 0.10               # Table 1 prints N(0.5, 0.1^2); Sec. 4.1
                                         # text agrees ("50 % and 10 %")
    soc0_low: float = 0.30
    soc0_high: float = 0.80

    # ---- state representation ----
    price_history: int = 24              # s = (SOC_t, P_{t-23}, ..., P_t)
    normalize_state: bool = True         # [ASSUMPTION] paper does not mention scaling
    price_scale: float = 1.25            # [ASSUMPTION] ~0.02-0.10 EUR/kWh -> ~0.2-1.0
                                         # 2026-09-27: the real-time-price series runs
                                         # 0.236-0.860 CNY/kWh, so the old factor of 10
                                         # would give ~2.4-8.6 -- an order of magnitude
                                         # past the design target. 1.25 maps the 99th
                                         # percentile to ~1.0 (see
                                         # envs/rtprice_data.suggest_price_scale).


@dataclass
class ALSACConfig:
    # ---- networks (Table 2) ----
    state_dim: int = 25                  # 1 SOC + 24 historical prices
    action_dim: int = 1
    hidden: tuple = (256, 256)
    batch_size: int = 256
    gamma: float = 0.995
    cost_gamma: float = 1.0               # E3: per-session constraint sum is undiscounted
    lr: float = 5e-4                     # learning rate for all neural networks
    tau: float = 5e-3                    # [ASSUMPTION] soft-update rate eta, not reported
    buffer_size: int = 200_000           # [ASSUMPTION]

    # ---- Lagrange multipliers (Table 2) ----
    mult_lr: float = 1e-5                # learning rate for multipliers alpha, lambda
    alpha_init: float = 0.0              # entropy multiplier
    lambda_init: float = 0.0             # cost-constraint multiplier
    target_entropy: float = -1.0         # H_bar = -dim(A)
    jc_bar: float = 0.1                  # E4/A4 compliant-session threshold
    dual_window_sessions: int = 20        # E3: recent session-cost average for multiplier
    # [ASSUMPTION] augmented-Lagrangian penalty coefficient delta_lambda of
    # Eq. (13)/(21). The paper never reports it, so it has to be assumed.
    #
    # 2026-09-23 (user decision): 0.5 is the value adopted for EVERY reported
    # AL-SAC run. Rationale, measured on this environment:
    #   delta_lam = 0.05 -> 2.145 kWh/day violation, 62.5 % of test days broken
    #   delta_lam = 0.5  -> 0.040 kWh/day violation (essentially feasible)
    # Reporting 0.05 would handicap the baseline and make any comparison
    # against it meaningless. The full sensitivity across {0.05, 0.5, 5, 50}
    # stays available as an appendix result (see SweepConfig).
    delta_lam: float = 0.5

    action_bound: float = 6.0
    device: str = "cpu"                  # [256,256] MLPs: CPU is sufficient


@dataclass
class PenalizedRLConfig:
    """Shared settings for the penalty-shaped DDPG / SAC baselines.

    Section 4.2: DDPG and SAC cannot handle the CMDP directly, so their
    reward is reshaped as  r' = R_t - sigma * R^c_t  (sigma = 1.2 / 0.12).
    Network/training hyperparameters are shared with AL-SAC per Table 2.
    """
    sigma: float = 1.2
    state_dim: int = 25
    action_dim: int = 1
    hidden: tuple = (256, 256)
    batch_size: int = 256
    gamma: float = 0.995
    lr: float = 5e-4
    tau: float = 5e-3                    # [ASSUMPTION]
    buffer_size: int = 200_000           # [ASSUMPTION]
    action_bound: float = 6.0
    # SAC entropy multiplier: paper's Table 2 lists multiplier settings only
    # under AL-SAC; we reuse them for the SAC baseline ("partially shared").
    alpha_init: float = 0.0
    mult_lr: float = 1e-5
    target_entropy: float = -1.0
    device: str = "cpu"


@dataclass
class DDPGConfig(PenalizedRLConfig):
    # [ASSUMPTION] exploration noise: OU process as in the original DDPG
    # paper (Lillicrap et al., 2016); not specified in the EV paper.
    ou_theta: float = 0.15
    ou_sigma: float = 0.2
    noise_scale: float = 1.0             # noise multiplied by action_bound
    exploration: str = "ou"              # ou | scheduled_gaussian (E3 parity sweep)
    noise_start: float = 0.5
    noise_end: float = 0.05
    noise_decay_steps: int = 40_000


@dataclass
class CPOConfig:
    """CPO baseline (Achiam et al. 2017). Table 2: hidden [64,64];
    Section 4.2: 256 samples per iteration. Everything else is
    [ASSUMPTION] (the paper does not report trust-region/GAE settings)."""
    state_dim: int = 25
    action_dim: int = 1
    hidden: tuple = (64, 64)
    steps_per_iter: int = 256
    gamma: float = 0.995
    cost_gamma: float = 1.0               # E3: per-session constraint sum is undiscounted
    jc_bar: float = 0.1                  # E4/A4 compliant-session threshold
    gae_lambda: float = 0.95             # [ASSUMPTION]
    delta_kl: float = 0.01               # [ASSUMPTION] trust-region radius
    damping: float = 0.1                 # [ASSUMPTION] Fisher damping coefficient
    cg_iters: int = 10                   # [ASSUMPTION] conjugate-gradient iterations
    backtrack_iters: int = 15            # [ASSUMPTION] line-search steps
    value_lr: float = 1e-3               # [ASSUMPTION] value-function fitting
    value_iters: int = 80                # [ASSUMPTION]
    init_log_std: float = 0.0            # [ASSUMPTION] state-independent std = 1
    device: str = "cpu"


@dataclass
class TQCConfig(PenalizedRLConfig):
    """E3 TQC baseline using SB3-Contrib with the paper's reward (Eq. 9)."""
    top_quantiles_to_drop_per_net: int = 2
    learning_starts: int = 2_000
    train_freq: int = 1
    gradient_steps: int = 1


@dataclass
class MPCConfig:
    """MPC baseline (Section 4.2): 24 h planning horizon; ideal variant uses
    true prices/departure, realistic variant adds N(0, (0.1 P_t)^2) price
    noise and samples the departure time from the known distribution.
    Paper solves with MOSEK; we use open LP solvers -- for an LP the optimum
    is solver-independent (README #D4)."""
    battery_capacity_kwh: float = 24.0
    soc_min_kwh: float = 4.8
    soc_target_kwh: float = 24.0
    p_max_kw: float = 6.0
    price_noise_rel: float = 0.10
    receding: bool = True                # re-solve every hour (receding horizon)


@dataclass
class DataConfig:
    total_days: int = 577                # 2024-10-01 .. 2026-05-01, complete days
    n_test_days: int = 175               # keep the original 175-day test horizon


@dataclass
class TrainConfig:
    """Phase 3-5 pipeline settings (training budgets, evaluation protocol).

    The sample budgets mirror the x-axes of the paper's Fig. 1/2:
      20 x 10^4 env steps for the off-policy methods (AL-SAC, DDPG, SAC)
       8 x 10^5 env steps for CPO (on-policy, needs ~4x more).
    `n_env` is only used to report a wall-clock ETA.

    Model selection
    ---------------
    `selection = "objective"` scores every periodic probe with

        score = mean_cost + sigma * mean_violation

    and keeps the checkpoint with the lowest score. `sigma` is taken from each
    run's own objective:

      * DDPG / SAC (penalised reward r - sigma * c) -> the run's sigma;
      * AL-SAC (augmented Lagrangian)               -> the agent's current
        Lagrange multiplier lambda, evaluated at that probe, i.e. exactly the
        weight its own augmented-Lagrangian actor loss puts on the cost;
      * CPO -> no scalar multiplier is exposed by the implementation, so it
        falls back to `selection="feasible_first"` (lowest cost among strictly
        feasible probes), which is the nu -> infinity limit of its own CPO
        primal-dual objective.

    `selection = "feasible_first"` is the older rule (lowest cost among probes
    with violation <= 1e-9, else lowest cost) and is kept for comparison.
    """
    seed: int = 0
    budget_offpolicy: int = 200_000
    budget_cpo: int = 800_000
    warmup_steps: int = 2_000            # exploration only, no gradient steps
    train_every: int = 1                 # gradient updates per env step
    eval_every: int = 10_000             # periodic TRAIN-set evaluation
    eval_days: int = 48                  # fixed train days used for that eval
    log_every: int = 1                   # log every N episodes
    out_dir: str = "results"
    # Device for every agent network. `train.py --device cuda` (or the
    # V2G_DEVICE env var) injects this into each agent's config, so the same
    # code runs on a CPU box and on a GPU box without editing configs.
    device: str = "cpu"
    selection: str = "objective"         # "objective" | "feasible_first"
    # 175-day test protocol: days 0..174 of the test split, identical for every
    # agent (same env seed => identical arrival/departure/SOC draws).
    test_seed: int = 12345
    validation_scenario_seed: int = 23456
    validation_fraction: float = 0.20
    violation_tolerance_kwh: float = 0.1  # E4/A4, applied to per-session mean violation
    train_eval_seed: int = 999
    # Fig. 6-11 windows (0-based indices into the 175-day test split)
    window_7d_start: int = 40
    window_10d_start: int = 100


@dataclass
class SweepConfig:
    """One-factor sensitivity analysis for the AL-SAC penalty term.

    `delta_lam` is the augmented-Lagrangian penalty coefficient of Eq. (13)/(21)
    and is the one AL-SAC hyperparameter the paper never reports (we assumed
    0.05). `mult_lr` is reported (1e-5) and is the other lever on how fast the
    constraint is enforced. The sweep mirrors the main pipeline (same env, same
    seeds, same probe days) and varies one factor at a time.
    """
    out_dir: str = "results_v2"
    result_subdir: str = "sweep"
    budget: int = 50_000                 # env steps per sweep run
    base_delta_lam: float = 0.05         # historical baseline of the results/ run.
                                         # NOTE: the value ADOPTED for reported
                                         # runs is now ALSACConfig.delta_lam = 0.5
                                         # (changed 2026-09-23). This one is kept
                                         # only to reproduce the original sweep.
    base_mult_lr: float = 1e-5           # paper Table 2
    delta_lam_grid: tuple = (0.05, 0.5, 5.0, 50.0)
    mult_lr_extra: tuple = (1e-3,)       # secondary lever, at base_delta_lam
    seed: int = 0


# ===========================================================================
# NAF / IQN-SAC / IQN-NAF (added 2026-09-22)
# ---------------------------------------------------------------------------
# Design: iqn_naf_ev_reproduction/扩展对比实验设计.md
#
# The five learned methods form a 2x2 factorial over
# {has actor} x {expectation vs distribution}:
#
#                 | expectation        | distribution / distorted
#   ------------- | ------------------ | ------------------------
#   has actor     | SAC, DDPG          | IQN-SAC
#   no actor      | NAF                | IQN-NAF
#
# ALL hyperparameters below are inherited from PenalizedRLConfig, i.e. they are
# IDENTICAL to the already-trained DDPG / SAC baselines (Table 2 of the paper:
# hidden (256,256), batch 256, lr 5e-4, gamma 0.995, tau 5e-3, buffer 200k).
# That is deliberate -- the comparison is only meaningful if the five methods
# share the same optimiser settings; only the architectural/objective factor
# varies. The reference implementation's lr 1e-4 / gamma 0.99 belong to its own
# fleet environment (different reward scale) and are NOT used here.
#
# Constraint handling: P-penalty only (decision 6). Every new agent reshapes
# the reward as  r' = R_t - sigma * R^c_t  exactly like DDPG / SAC.
# ===========================================================================


@dataclass
class NAFConfig(PenalizedRLConfig):
    """NAF: no actor, expectation-based. Cell (no-actor, expectation).

    Exploration is Gaussian noise on mu(s) annealed over the first
    `noise_decay_steps` env steps, as in the reference implementation.
    The TD target is  y = r' + gamma (1-d) V(s')  -- no target-policy
    smoothing, matching the reference NAFAgent.
    """
    noise_start: float = 1.0                  # in normalised action units
    noise_end: float = 0.05
    noise_decay_steps: int = 120_000          # 60 % of the 20e4 budget
    grad_clip: float = 10.0


@dataclass
class IQNSACConfig(PenalizedRLConfig):
    """IQN-SAC: stochastic actor + DISTRIBUTIONAL (quantile) critic.

    Completes the 2x2 (has-actor, distribution). Not present in the reference
    code and therefore defined here: SAC's twin-Q critic is replaced by a twin
    IQN quantile critic, and the entropy term is subtracted at every quantile
    level. The entropy multiplier keeps SAC's projected update so that the
    baseline and this variant differ only in the critic.
    """
    risk: str = "none"                        # none | cpw | cvar
    xi: float = 0.71                          # CPW parameter
    cvar_alpha: float = 0.1                   # CVaR level
    n_cos: int = 64
    n_tau: int = 32
    n_tau_prime: int = 32
    kappa: float = 1.0
    grad_clip: float = 10.0


@dataclass
class IQNNAFConfig(PenalizedRLConfig):
    """IQN-NAF: no actor + distributional. The method under test.

    `mu(s)` is the closed-form greedy action for EVERY risk setting (the
    risk-invariant lemma). This is an invariance at fixed network weights;
    separately trained risk settings can learn different shared parameters
    and consequently different actions (E6/E6.1).
    """
    risk: str = "none"                        # none | cpw | cpw_mirror | cvar | wang
    xi: float = 0.71
    cvar_alpha: float = 0.1
    wang_eta: float = 0.0
    distortion_location: str = "both"          # both | loss_only | target_only
    n_cos: int = 64
    n_tau: int = 32
    n_tau_prime: int = 32
    kappa: float = 1.0
    noise_start: float = 1.0
    noise_end: float = 0.05
    noise_decay_steps: int = 120_000
    grad_clip: float = 10.0


@dataclass
class IQNRunConfig:
    """Run matrix for the extended comparison (user decisions 1-7)."""
    out_dir: str = "results_iqn"
    budget: int = 200_000                     # decision 7: 20 x 10^4 env steps
    seeds: tuple = (42, 43, 44)               # decision 4: three seeds
    # decision 5: probe scoring. Plain runs use cost + sigma*violation; the
    # distorted (cpw/cvar) runs use the same rule on lower-tail CVaR instead.
    cvar_alpha: float = 0.1
    sigma_main: float = 0.12                  # sigma for the IQN family
    nafsigmas: tuple = (1.2, 0.12)            # decision 2: NAF gets both levels
    risks: tuple = ("none", "cpw", "cvar")    # decision 3: all three


@dataclass
class RiskSweepConfig:
    """Locate the distortion range in which the risk preference actually binds.

    Motivation (measured on the 3-seed x 200k matrix, 2026-09-23):
      * `cvar`  with alpha = 0.1 -> 20-34 kWh/day violation, huge seed variance
      * `cpw`   with xi   = 0.71 -> 0.86-2.47 kWh/day, i.e. barely different
                                    from the undistorted `none` arm (0.20-0.34)
      * `none`                    0.20-0.34 kWh/day  <- the best of the three

    So neither published default is inside the useful range. This sweep walks
    the OTHER direction in both families:

      cvar: beta(tau) = alpha * tau maps every sampled quantile into [0, alpha],
            so a LARGER alpha covers more of the distribution and is MILDER.
            alpha = 0.1 is the most extreme setting and it is pathological, so
            we probe 0.2 / 0.3 / 0.5.
      cpw:  beta(tau) = tau^xi / (tau^xi + (1-tau)^xi)^(1/xi) is the identity at
            xi = 1 and the distortion STRENGTHENS as xi falls. xi = 0.71 is the
            Tversky-Kahneman (1992) value; weaker (0.8) and stronger (0.5, 0.6)
            settings bracket it.

    Screening protocol: one seed and a reduced budget first (cheap), then the
    winning settings are re-run on the full matrix. `selection_alpha` is pinned
    so every sweep point is scored with the SAME rule -- using each run's own
    alpha would make the points incomparable.
    """
    out_dir: str = "results_iqn"
    result_subdir: str = "sweep_risk"
    budget: int = 200_000
    seed: int = 42
    sigma: float = 0.12                  # same penalty level as the main matrix
    cvar_alphas: tuple = (0.2, 0.3, 0.5)
    cpw_xis: tuple = (0.5, 0.6, 0.8)
    selection_alpha: float = 0.1         # fixed, so the points stay comparable


# ===========================================================================
# 2026-09-27 -- real-time-price / fleet extension
#
# Two stages, one environment (verified bit-identical at N=1):
#   stage 1  single EV  (n_evs=1)      -> cost and violation per algorithm
#   stage 2  fleet      (n_evs=1000)   -> aggregate load fluctuation
# The policy is trained once on the single-EV MDP (its own load contribution is
# ~1e-7 of the grid, so the price it faces is exogenous) and then FROZEN while
# 1000 vehicles run it. Load flattening is therefore an emergent property of
# individually optimal behaviour, not an explicit objective.
# ===========================================================================
@dataclass
class PriceModelConfig:
    """Xiao et al. 2024 Eq.(2)-(6), made recomputable (see `pricing.py`)."""

    alpha: float = 0.5           # paper's base/float blend, Ct = a*C0 + (1-a)*Cf
    mode: str = "history"        # calibration constants fixed on the no-EV load
    #: optional causal replacement for Eq.(3)'s whole-window variance. OFF by
    #: default because that changes the model, not the implementation.
    use_rolling_s2: bool = False
    rolling_s2_days: int = 30


@dataclass
class RTDataConfig:
    """Where the real-time-price series comes from and how it is split."""

    csv: str = ""                # "" -> envs.rtprice_data.DEFAULT_CSV
    n_test: int = 175            # keep the original protocol's test horizon
    split_mode: str = "protocol"  # "protocol" (fixed 175) | "ratio"


@dataclass
class FleetEnvConfig:
    """Fleet / community-scale knobs (stage 2)."""

    n_evs: int = 1000
    #: EV peak as a share of the scaled community base-load peak. The base load
    #: is rescaled so that (n_evs * p_max) / penetration == its peak, which makes
    #: the PENETRATION -- not an arbitrary MW figure -- the reported parameter.
    penetration: float = 0.20
    close_loop_rounds: int = 6
    close_loop_tol: float = 1e-4
    schedule_seed: int = 42      # which seed's policy the schedule figures show

    @property
    def ev_peak_kw(self) -> float:
        """Fleet draw if every vehicle charged at full power (kW)."""
        return float(self.n_evs * 6.0)

    @property
    def base_peak_kw(self) -> float:
        """Community base-load peak (kW) implied by the penetration."""
        if not 0.0 < self.penetration <= 1.0:
            raise ValueError(f"penetration must be in (0, 1], got "
                             f"{self.penetration}")
        return self.ev_peak_kw / self.penetration


#: algorithms for this study. AL-SAC and CPO are deliberately absent: AL-SAC's
#: key hyperparameter is unpublished and its headline zero-violation claim does
#: not reproduce, and CPO runs on a different sample-budget axis.
RT_ALGORITHMS = ("iqn_naf", "iqn_sac", "naf", "sac", "ddpg")

#: reference policies that need no training
RT_REFERENCES = ("plug_and_play", "mpc_ideal", "mpc_10pct")
