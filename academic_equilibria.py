"""
Two Equilibria in Academic Publishing: A Minimal Model
=======================================================

Researchers allocate a fixed effort budget across papers. Peer review
degrades as the community produces more papers (reviewer overload).
This strategic complementarity yields two stable equilibria:

  "Econ" — few papers, careful review, quality rewarded
  "CS"   — many papers, noisy review, quantity rewarded

Model
-----
  n_i     = papers by researcher i (choice variable)
  e_i     = 1/n_i = effort per paper (budget normalized to 1)
  q(n)    = n^{-α}  = true quality (concave in effort)
  s       = q + ε, ε ~ N(0,σ²) = review score
  P(n,σ)  = Φ((q(n)-τ)/σ) = acceptance probability

  σ(n̄) = σ_min + (σ_max-σ_min) · (n̄/k)^m / (1+(n̄/k)^m)
    Review noise: S-shaped in community avg papers n̄.
    Below capacity ≈ k, reviewers are thorough (σ ≈ σ_min).
    Above capacity, system is overloaded (σ → σ_max).

  Payoff:
    U(n; n̄) = n · Φ((n^{-α} - τ)/σ(n̄)) - (c/2)·n²
    First term = expected accepted papers; second = overhead cost.

Equilibrium: n* such that BR(n*) = n*, where BR(n̄) = argmax_n U(n; n̄).
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════════════════
#  Model primitives
# ═══════════════════════════════════════════════════════════════════════

def quality(n, alpha):
    return (1.0 / n) ** alpha


def review_noise(n_bar, sigma_min, sigma_max, k, m):
    """S-shaped noise: capacity-constrained review system."""
    r = (n_bar / k) ** m
    return sigma_min + (sigma_max - sigma_min) * r / (1.0 + r)


def acceptance_prob(n, sigma, tau, alpha):
    q = quality(n, alpha)
    return norm.cdf((q - tau) / sigma)


def payoff(n, sigma, tau, alpha, c):
    p = acceptance_prob(n, sigma, tau, alpha)
    return n * p - (c / 2.0) * n ** 2


def best_response(n_bar, p):
    sigma = review_noise(n_bar, p["sigma_min"], p["sigma_max"], p["k"], p["m"])
    result = minimize_scalar(
        lambda n: -payoff(n, sigma, p["tau"], p["alpha"], p["c"]),
        bounds=(1.0, p["n_max"]),
        method="bounded",
    )
    return result.x


# ═══════════════════════════════════════════════════════════════════════
#  Equilibrium analysis
# ═══════════════════════════════════════════════════════════════════════

def find_equilibria(p, n_grid=600):
    ns = np.linspace(1.0, p["n_max"], n_grid)
    brs = np.array([best_response(n, p) for n in ns])
    gap = brs - ns

    equilibria = []
    for i in range(len(gap) - 1):
        if gap[i] * gap[i + 1] < 0:
            try:
                n_eq = brentq(lambda n: best_response(n, p) - n,
                              ns[i], ns[i + 1], xtol=1e-4)
            except ValueError:
                continue
            stable = gap[i] > 0
            equilibria.append((n_eq, stable))

    if abs(gap[0]) < 0.1 and (not equilibria or abs(equilibria[0][0] - ns[0]) > 0.5):
        equilibria.insert(0, (ns[0], True))
    if abs(gap[-1]) < 0.1 and (not equilibria or abs(equilibria[-1][0] - ns[-1]) > 0.5):
        equilibria.append((ns[-1], True))

    return equilibria, ns, brs


def simulate_dynamics(n0, p, T=100, dt=0.25):
    trajectory = [n0]
    n = n0
    for _ in range(T):
        br = best_response(n, p)
        n = n + dt * (br - n)
        n = max(1.0, min(n, p["n_max"]))
        trajectory.append(n)
    return np.array(trajectory)


# ═══════════════════════════════════════════════════════════════════════
#  Default parameters (tuned for two stable equilibria)
# ═══════════════════════════════════════════════════════════════════════

DEFAULT_PARAMS = {
    "alpha": 0.5,        # quality concavity: q = (1/n)^α
    "tau": 0.4,          # acceptance threshold
    "c": 0.02,           # quadratic overhead cost
    "sigma_min": 0.02,   # noise floor (thorough review)
    "sigma_max": 0.50,   # noise ceiling (overloaded review)
    "k": 8.0,            # review capacity threshold
    "m": 4,              # sharpness of capacity transition
    "n_max": 20.0,       # max papers per researcher
}


# ═══════════════════════════════════════════════════════════════════════
#  Plots
# ═══════════════════════════════════════════════════════════════════════

def _eq_label(n_eq, stable):
    if stable and n_eq < 10:
        return '"Econ"'
    elif stable:
        return '"CS"'
    return "Unstable"


def plot_best_response(p, ax):
    equilibria, ns, brs = find_equilibria(p)

    ax.fill_between(ns, ns, brs, where=brs >= ns,
                    color="#a6cee3", alpha=0.15, label="BR > $\\bar{n}$ (↑)")
    ax.fill_between(ns, ns, brs, where=brs < ns,
                    color="#fb9a99", alpha=0.15, label="BR < $\\bar{n}$ (↓)")
    ax.plot(ns, brs, "#1f78b4", linewidth=2.5, label="Best response $n^*(\\bar{n})$")
    ax.plot(ns, ns, "k--", linewidth=1, alpha=0.4, label="45° line")

    for n_eq, stable in equilibria:
        marker = "o" if stable else "D"
        color = "#33a02c" if stable else "#e31a1c"
        size = 10 if stable else 7
        ax.plot(n_eq, n_eq, marker, color=color, markersize=size,
                markeredgewidth=2, markeredgecolor="white", zorder=6)
        sigma = review_noise(n_eq, p["sigma_min"], p["sigma_max"], p["k"], p["m"])
        prob = acceptance_prob(n_eq, sigma, p["tau"], p["alpha"])
        label = _eq_label(n_eq, stable)
        offset = (12, -18) if n_eq < 10 else (12, 12)
        ax.annotate(
            f'{label}\n$n^*$={n_eq:.1f}  $\\sigma$={sigma:.2f}  $P$={prob:.0%}',
            (n_eq, n_eq), textcoords="offset points", xytext=offset, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.9),
            arrowprops=dict(arrowstyle="-|>", color="gray", lw=0.8),
        )

    ax.set_xlabel("Community avg papers $\\bar{n}$", fontsize=11)
    ax.set_ylabel("Best response $n^*(\\bar{n})$", fontsize=11)
    ax.set_title("(a) Strategic Complementarity", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(1, p["n_max"])
    ax.set_ylim(1, p["n_max"])
    ax.grid(True, alpha=0.2)


def plot_dynamics(p, ax):
    equilibria, _, _ = find_equilibria(p)
    initial_conditions = np.linspace(1.5, p["n_max"] - 0.5, 10)
    cmap = plt.cm.RdYlBu_r(np.linspace(0.1, 0.9, len(initial_conditions)))

    for n0, color in zip(initial_conditions, cmap):
        traj = simulate_dynamics(n0, p, T=100, dt=0.25)
        ax.plot(traj, color=color, linewidth=1.2, alpha=0.8)

    for n_eq, stable in equilibria:
        style, color = ("-", "#33a02c") if stable else (":", "#e31a1c")
        lbl = _eq_label(n_eq, stable)
        ax.axhline(n_eq, color=color, linestyle=style, alpha=0.7, linewidth=1.5)
        if stable:
            ax.text(95, n_eq + 0.4, lbl, fontsize=10, fontweight="bold",
                    color=color, ha="right")

    ax.set_xlabel("Time (myopic BR dynamics)", fontsize=11)
    ax.set_ylabel("Community avg papers $\\bar{n}$", fontsize=11)
    ax.set_title("(b) Convergence from Different ICs", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2)


def plot_payoff_landscape(p, ax):
    equilibria, _, _ = find_equilibria(p)
    ns = np.linspace(1.0, p["n_max"], 400)
    stable_eqs = [n for n, s in equilibria if s]
    colors = ["#2166ac", "#b2182b", "#4daf4a"]

    for idx, n_eq in enumerate(stable_eqs[:2]):
        sigma = review_noise(n_eq, p["sigma_min"], p["sigma_max"], p["k"], p["m"])
        us = np.array([payoff(n, sigma, p["tau"], p["alpha"], p["c"]) for n in ns])
        c = colors[idx % len(colors)]
        lbl = '"Econ"' if n_eq < 10 else '"CS"'
        ax.plot(ns, us, color=c, linewidth=2,
                label=f'{lbl} ($\\sigma$={sigma:.2f})')
        opt_u = payoff(n_eq, sigma, p["tau"], p["alpha"], p["c"])
        ax.plot(n_eq, opt_u, "o", color=c, markersize=8, zorder=5)
        ax.axvline(n_eq, color=c, linestyle=":", alpha=0.4)

    ax.set_xlabel("Researcher's choice $n$", fontsize=11)
    ax.set_ylabel("Payoff $U(n)$", fontsize=11)
    ax.set_title("(c) Payoff at Each Equilibrium's Noise", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)


def plot_mechanism(p, ax):
    ns = np.linspace(1.0, p["n_max"], 200)
    sigmas = [review_noise(n, p["sigma_min"], p["sigma_max"], p["k"], p["m"])
              for n in ns]

    ax.plot(ns, sigmas, "#1f78b4", linewidth=2.5, label="$\\sigma(\\bar{n})$")
    ax.axhline(p["sigma_min"], color="gray", linestyle=":", alpha=0.5)
    ax.axhline(p["sigma_max"], color="gray", linestyle=":", alpha=0.5)
    ax.text(1.5, p["sigma_min"] + 0.01, "$\\sigma_{min}$ (thorough)", fontsize=8, color="gray")
    ax.text(1.5, p["sigma_max"] - 0.03, "$\\sigma_{max}$ (overloaded)", fontsize=8, color="gray")

    ax2 = ax.twinx()
    q_low = quality(3, p["alpha"])
    q_high = quality(14, p["alpha"])
    probs_low_n = [acceptance_prob(3, s, p["tau"], p["alpha"]) for s in sigmas]
    probs_high_n = [acceptance_prob(14, s, p["tau"], p["alpha"]) for s in sigmas]

    ax2.plot(ns, probs_low_n, "#33a02c", linewidth=2, linestyle="--",
             label=f"P(accept | n=3, q={q_low:.2f})")
    ax2.plot(ns, probs_high_n, "#e31a1c", linewidth=2, linestyle="--",
             label=f"P(accept | n=14, q={q_high:.2f})")

    ax.set_xlabel("Community avg papers $\\bar{n}$", fontsize=11)
    ax.set_ylabel("Review noise $\\sigma$", fontsize=11, color="#1f78b4")
    ax2.set_ylabel("Acceptance probability", fontsize=11)
    ax.set_title("(d) Reinforcing Feedback Loop", fontsize=12, fontweight="bold")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax.grid(True, alpha=0.2)


def plot_all(p=None, save_path=None):
    if p is None:
        p = DEFAULT_PARAMS
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "Two Equilibria in Academic Publishing\n"
        "Effort allocation × endogenous review noise → strategic complementarity",
        fontsize=14, fontweight="bold", y=0.99,
    )
    plot_best_response(p, axes[0, 0])
    plot_dynamics(p, axes[0, 1])
    plot_payoff_landscape(p, axes[1, 0])
    plot_mechanism(p, axes[1, 1])
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Comparative statics / bifurcation
# ═══════════════════════════════════════════════════════════════════════

def bifurcation(param_name, values, base=None, save_path=None):
    if base is None:
        base = DEFAULT_PARAMS.copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    stable_lo, stable_hi, unstable_pts = [], [], []

    for v in values:
        pp = base.copy()
        pp[param_name] = v
        eqs, _, _ = find_equilibria(pp)
        s = [n for n, st in eqs if st]
        u = [n for n, st in eqs if not st]
        if s:
            stable_lo.append((v, s[0]))
        if len(s) >= 2:
            stable_hi.append((v, s[-1]))
        for uu in u:
            unstable_pts.append((v, uu))

    if stable_lo:
        arr = np.array(stable_lo)
        axes[0].plot(arr[:, 0], arr[:, 1], "o-", color="#33a02c", linewidth=2,
                     label='"Econ" eq.')
    if stable_hi:
        arr = np.array(stable_hi)
        axes[0].plot(arr[:, 0], arr[:, 1], "s-", color="#e31a1c", linewidth=2,
                     label='"CS" eq.')
    if unstable_pts:
        arr = np.array(unstable_pts)
        axes[0].scatter(arr[:, 0], arr[:, 1], color="gray", marker="x", s=50,
                        zorder=5, label="Unstable")

    axes[0].set_xlabel(param_name, fontsize=12)
    axes[0].set_ylabel("Equilibrium $n^*$", fontsize=12)
    axes[0].set_title(f"Bifurcation ({param_name})", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.2)

    n_grid = np.linspace(1.0, base["n_max"], 200)
    idxs = np.linspace(0, len(values) - 1, min(5, len(values))).astype(int)
    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(idxs)))
    for i, c in zip(idxs, cmap):
        pp = base.copy()
        pp[param_name] = values[i]
        brs = [best_response(n, pp) for n in n_grid]
        axes[1].plot(n_grid, brs, color=c, linewidth=1.8,
                     label=f"{param_name}={values[i]:.3f}")
    axes[1].plot(n_grid, n_grid, "k--", alpha=0.3)
    axes[1].set_xlabel("$\\bar{n}$", fontsize=12)
    axes[1].set_ylabel("$n^*(\\bar{n})$", fontsize=12)
    axes[1].set_title("Best Response Curves", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Report
# ═══════════════════════════════════════════════════════════════════════

def print_report(p=None):
    if p is None:
        p = DEFAULT_PARAMS
    equilibria, _, _ = find_equilibria(p)

    print("=" * 65)
    print("  TWO EQUILIBRIA IN ACADEMIC PUBLISHING")
    print("=" * 65)
    print()
    print("  Payoff: U(n) = n·Φ((n^{-α}-τ)/σ(n̄)) - (c/2)·n²")
    print("  Noise:  σ(n̄) = σ_min + (σ_max-σ_min)·(n̄/k)^m/(1+(n̄/k)^m)")
    print()
    print(f"  Parameters:")
    for key, val in p.items():
        print(f"    {key:12s} = {val}")
    print()
    print(f"  Equilibria found: {len(equilibria)}")
    print()
    for n_eq, stable in equilibria:
        sigma = review_noise(n_eq, p["sigma_min"], p["sigma_max"], p["k"], p["m"])
        q = quality(n_eq, p["alpha"])
        prob = acceptance_prob(n_eq, sigma, p["tau"], p["alpha"])
        u = payoff(n_eq, sigma, p["tau"], p["alpha"], p["c"])
        tag = "STABLE" if stable else "UNSTABLE"
        label = _eq_label(n_eq, stable)
        print(f"  [{tag}] {label:10s}  n*={n_eq:5.2f}  "
              f"e=1/n={1/n_eq:.3f}  q={q:.3f}  σ={sigma:.3f}  "
              f"P(acc)={prob:.1%}  U={u:.3f}")
    print()
    print("  Feedback loop:")
    print("    ↑n̄ → ↑σ (overloaded review) → ↓return to quality → ↑n*")
    print("    ↓n̄ → ↓σ (thorough review)   → ↑return to quality → ↓n*")
    print("=" * 65)


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = DEFAULT_PARAMS.copy()
    print_report(p)
    plot_all(p, save_path="equilibria_main.png")

    bifurcation("k", np.linspace(4, 14, 30), save_path="bifurcation_k.png")
    bifurcation("tau", np.linspace(0.2, 0.6, 30), save_path="bifurcation_tau.png")
    bifurcation("c", np.linspace(0.005, 0.05, 30), save_path="bifurcation_c.png")

    print("\nPlots saved: equilibria_main.png, bifurcation_*.png")
