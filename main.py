"""Can regression rediscover the laws of physics? Three challenges on NASA's exoplanet data.

  1. Kepler's third law: a planet's year from its distance and its star's mass.
  2. Planet temperature from the star's heat and the planet's distance (and two data traps).
  3. Planet mass from its size: messy, curved, with a leakage trap; model chosen honestly.

Every law here is a power law (y = c * x1^a * x2^b). Taking log10 of everything turns it into
a straight line:  log y = log c + a * log x1 + b * log x2,  so linear regression can learn a and b.

Run:  python main.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spacelab import (
    cv_r2, fit_least_squares, is_calculated, kfold_indices, poly_columns, predict, r2_score,
    ridge_fit,
)

HERE = Path(__file__).parent
IMAGES = HERE / "images"
IMAGES.mkdir(exist_ok=True)
SUN_RADIUS_AU = 0.00465047          # the Sun's radius measured in AU (Earth-Sun distances)


def challenge_1(d: pd.DataFrame) -> None:
    print("1) Kepler's third law:  period = c * distance^a * star_mass^b")
    k = d.dropna(subset=["pl_orbper", "pl_orbsmax", "st_mass"])
    x = np.column_stack([np.log10(k["pl_orbsmax"]), np.log10(k["st_mass"])])
    y = np.log10(k["pl_orbper"].to_numpy())
    w = fit_least_squares(x, y)
    print(f"   {len(k):,} planets")
    print(f"   learned:  a = {w[1]:.3f}   b = {w[2]:.3f}   c = {10 ** w[0]:,.1f} days")
    print(f"   physics:  a = 1.500   b = -0.500   c = 365.3 days (one Earth year)")
    print(f"   R^2 = {r2_score(y, predict(x, w)):.4f}, 5-fold CV R^2 = {np.mean(cv_r2(x, y)):.4f}\n")

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(10 ** predict(x, w), k["pl_orbper"], s=5, alpha=0.5, c=np.log10(k["st_mass"]), cmap="viridis")
    lim = [k["pl_orbper"].min() * 0.5, k["pl_orbper"].max() * 2]
    ax.plot(lim, lim, color="crimson", lw=1.5, label="perfect prediction")
    ax.set(xscale="log", yscale="log", xlabel="predicted period (days)", ylabel="real period (days)",
           title=f"Kepler's third law, learned from {len(k):,} planets\n"
                 f"distance^{w[1]:.3f} x star_mass^{w[2]:.3f}  (physics: 1.5 and -0.5)")
    fig.colorbar(sc, label="log10 star mass (Sun = 0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "kepler.png", dpi=120)


def challenge_2(d: pd.DataFrame) -> None:
    print("2) Temperature:  T = c * T_star^a * R_star^b * distance^e")
    t = d.dropna(subset=["pl_eqt", "st_teff", "st_rad", "pl_orbsmax"]).copy()
    t["calculated"] = is_calculated(t["pl_eqt_reflink"])

    def fit(rows: pd.DataFrame) -> tuple[np.ndarray, float]:
        x = np.column_stack([np.log10(rows["st_teff"]), np.log10(rows["st_rad"]), np.log10(rows["pl_orbsmax"])])
        y = np.log10(rows["pl_eqt"].to_numpy())
        w = fit_least_squares(x, y)
        return w, r2_score(y, predict(x, w))

    steps = [
        ("trap 1: temperatures NASA CALCULATED", t[t["calculated"]]),
        ("measured, all", t[~t["calculated"]]),
        ("measured, without imaging planets", t[~t["calculated"] & (t["discoverymethod"] != "Imaging")]),
    ]
    print(f"   {'data':<40}{'planets':>8}{'a':>8}{'b':>8}{'e':>8}{'R^2':>8}")
    results = []
    for name, rows in steps:
        w, r2 = fit(rows)
        results.append((name, len(rows), w, r2))
        print(f"   {name:<40}{len(rows):>8,}{w[1]:>8.3f}{w[2]:>8.3f}{w[3]:>8.3f}{r2:>8.3f}")
    print(f"   {'physics':<40}{'':>8}{1.0:>8.3f}{0.5:>8.3f}{-0.5:>8.3f}")
    imaging = t[~t["calculated"] & (t["discoverymethod"] == "Imaging")]
    print(f"   -> {len(imaging)} imaging planets are young and glow from their own heat, so the star formula")
    print("      does not apply to them. Removing them is a physics rule, not 'remove what the model gets wrong'.\n")

    measured = t[~t["calculated"]]
    theory = measured["st_teff"] * np.sqrt(measured["st_rad"] * SUN_RADIUS_AU / (2 * measured["pl_orbsmax"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    is_img = measured["discoverymethod"] == "Imaging"
    ax.scatter(theory[~is_img], measured["pl_eqt"][~is_img], s=5, alpha=0.4, label="heated by their star")
    ax.scatter(theory[is_img], measured["pl_eqt"][is_img], s=25, color="#B7791F", label="imaging: glow from own heat")
    lim = [20, 5000]
    ax.plot(lim, lim, color="crimson", lw=1.2, label="physics formula")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="temperature from the star formula (K)",
           ylabel="measured temperature (K)", title="Why the imaging planets break the fit")
    ax.legend()
    ax = axes[1]
    labels = ["calculated\n(trap)", "measured,\nall", "measured,\nno imaging"]
    xs = np.arange(3)
    for j, (name, color, true) in enumerate([("a (T_star)", "#0E7A6B", 1.0), ("b (R_star)", "#B7791F", 0.5), ("e (distance)", "#B5432F", -0.5)]):
        ax.bar(xs + (j - 1) * 0.25, [r[2][j + 1] for r in results], width=0.25, color=color, label=f"{name}, physics {true}")
        ax.axhline(true, color=color, ls=":", lw=1)
    ax.set_xticks(xs, labels)
    ax.set(ylabel="learned power", title="Learned powers vs physics (dotted lines)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES / "temperature.png", dpi=120)


def mass_features(rows: pd.DataFrame, degree: int, extra: bool) -> np.ndarray:
    """log radius up to `degree`, plus (optionally) how hot the star makes the planet and the star mass."""
    cols = [poly_columns(np.log10(rows["pl_rade"].to_numpy()), degree)]
    if extra:
        heat = rows["st_teff"] * np.sqrt(rows["st_rad"] * SUN_RADIUS_AU / (2 * rows["pl_orbsmax"]))  # law from challenge 2
        cols += [np.log10(heat.to_numpy())[:, None], np.log10(rows["st_mass"].to_numpy())[:, None]]
    return np.column_stack(cols)


def challenge_3(d: pd.DataFrame) -> None:
    print("3) Planet mass from its size (log10 mass, Earth = 0)")
    m = d.dropna(subset=["pl_rade", "pl_bmasse", "st_teff", "st_rad", "pl_orbsmax", "st_mass"]).copy()
    m["mass_from_formula"] = m["pl_bmassprov"] == "M-R relationship"
    m["radius_from_formula"] = is_calculated(m["pl_rade_reflink"])
    honest = m[(m["pl_bmassprov"] == "Mass") & ~m["radius_from_formula"]].reset_index(drop=True)
    print(f"   trap: {m['mass_from_formula'].sum():,} masses were CALCULATED from the radius, and "
          f"{m['radius_from_formula'].sum():,} radii from the mass.")
    leaky_cv = np.mean(cv_r2(mass_features(m, 3, False), np.log10(m["pl_bmasse"].to_numpy())))
    honest_cv = np.mean(cv_r2(mass_features(honest, 3, False), np.log10(honest["pl_bmasse"].to_numpy())))
    print(f"   CV R^2 with all {len(m):,} planets (leaky): {leaky_cv:.3f}   "
          f"only the {len(honest):,} measured ones: {honest_cv:.3f}")

    # Honest model choice: keep 20% as the final exam, choose on the other 80% with CV.
    y = np.log10(honest["pl_bmasse"].to_numpy())
    order = np.random.default_rng(42).permutation(len(honest))
    n_test = len(honest) // 5
    test, train = order[:n_test], order[n_test:]
    candidates = [(f"radius, degree {deg}", deg, False, 0.0) for deg in (1, 2, 3, 5)]
    candidates += [(f"degree 5 + star heat + star mass, Ridge lambda {lam:g}", 5, True, lam) for lam in (0.0, 1.0, 10.0, 100.0)]
    print(f"   choosing a model with 5-fold CV on {len(train):,} planets:")
    scores = []
    for name, deg, extra, lam in candidates:
        x = mass_features(honest.iloc[train], deg, extra)
        s = np.mean(cv_r2(x, y[train], lam=lam))
        scores.append(s)
        print(f"     {name:<50} CV R^2 = {s:.3f}")
    best = candidates[int(np.argmax(scores))]
    name, deg, extra, lam = best
    x_tr, x_te = mass_features(honest.iloc[train], deg, extra), mass_features(honest.iloc[test], deg, extra)
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0)
    w = ridge_fit((x_tr - mean) / std, y[train], lam) if lam > 0 else fit_least_squares((x_tr - mean) / std, y[train])
    test_r2 = r2_score(y[test], predict((x_te - mean) / std, w))
    print(f"   chosen: {name}")
    print(f"   final exam on {len(test)} unseen planets (used once): R^2 = {test_r2:.3f}")

    # Chart: mass vs radius with the radius-only degree-3 curve, and the trap
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.scatter(honest["pl_rade"], honest["pl_bmasse"], s=6, alpha=0.4, label="measured masses")
    xr = mass_features(honest, 3, False)
    mu, sd = xr.mean(axis=0), xr.std(axis=0)
    wc = fit_least_squares((xr - mu) / sd, y)
    grid = np.linspace(np.log10(honest["pl_rade"].min()), np.log10(honest["pl_rade"].max()), 200)
    gx = (poly_columns(grid, 3) - mu) / sd
    ax.plot(10 ** grid, 10 ** predict(gx, wc), color="crimson", lw=2.5, label="degree-3 curve (log space)")
    for r, txt in ((1, "Earth"), (3.9, "Neptune"), (11.2, "Jupiter")):
        ax.axvline(r, color="gray", ls=":", lw=1)
        ax.text(r * 1.05, 0.15, txt, fontsize=9, color="gray")
    ax.set(xscale="log", yscale="log", xlabel="radius (Earth = 1)", ylabel="mass (Earth = 1)",
           title="Rocky planets grow heavier fast; gas giants stop growing in size")
    ax.legend()
    ax = axes[1]
    bars = [("all planets\n(leaky)", leaky_cv, "#B5432F"), ("measured only\n(honest)", honest_cv, "#9AB0A9"),
            ("best model,\nfinal exam", test_r2, "#0E7A6B")]
    ax.bar([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars])
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.01, f"{b[1]:.3f}", ha="center")
    ax.set(ylim=(0, 1), ylabel="R^2", title="The leakage trap: calculated masses inflate the score")
    fig.tight_layout()
    fig.savefig(IMAGES / "mass.png", dpi=120)


def main() -> None:
    d = pd.read_csv(HERE / "data" / "exoplanets.csv")
    print(f"NASA Exoplanet Archive: {len(d):,} confirmed planets\n")
    challenge_1(d)
    challenge_2(d)
    challenge_3(d)
    print("\nCharts saved in images/")


if __name__ == "__main__":
    main()
