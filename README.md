# Exoplanet Regression: Can Regression Rediscover Physics?

![tests](https://github.com/Mohdsuhail06/exoplanet-regression/actions/workflows/tests.yml/badge.svg)

The final project of the **Regression** part of my ML journey. I used NASA's catalogue of **6,473 confirmed
planets around other stars** and asked a simple question: if I give linear regression only the numbers,
can it find the laws of physics by itself?

All the regression tools are my own, written from scratch in NumPy (`spacelab.py`): least squares,
polynomial features, Ridge, K-fold cross-validation.

**The key trick:** the laws here are power laws, like `period = c × distance^1.5`. Taking `log10` of every
number turns a power law into a straight line, `log(period) = log(c) + 1.5 × log(distance)`, so a linear model
can learn the powers as its weights.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py          # the 3 challenges, prints the results, saves 3 charts
python -m pytest -v     # run the 8 tests
```

## Challenge 1: Kepler's third law (1619)

How long is a planet's year, given its distance from its star and the star's mass?

| | power of distance | power of star mass | constant |
|---|---|---|---|
| learned from 5,623 planets | **1.497** | **−0.474** | 364.3 days |
| physics | 1.5 | −0.5 | 365.3 days (one Earth year) |

R² = 0.9986 (5-fold CV: 0.9986). The model found Kepler's law, and even the length of an Earth year.

One caveat: for some planets, the papers computed the distance *from* the period with this same law,
so part of this fit is circular. The archive does not mark which ones, so I can't remove them.

![kepler](images/kepler.png)

## Challenge 2: a planet's temperature, and two traps

Physics: `T = c × T_star¹ × R_star^0.5 × distance^−0.5` (hotter, bigger stars heat more; farther planets are colder).

| data used | planets | T_star | R_star | distance | R² |
|---|---|---|---|---|---|
| **trap 1:** temperatures NASA *calculated* with the formula | 1,094 | 1.000 | 0.500 | −0.500 | **1.000** |
| measured temperatures, all | 4,548 | 0.164 | 0.609 | −0.222 | 0.494 |
| measured, without directly imaged planets | 4,494 | **1.003** | **0.494** | **−0.500** | **0.961** |
| physics | | 1 | 0.5 | −0.5 | |

- **Trap 1 (leakage):** a perfect R² of 1.000 is fake. Those temperatures were computed by the archive from
  this exact formula, so the model is only reading the formula back. I detect them from the archive's own
  source links (`is_calculated`).
- **Trap 2 (outliers):** 54 planets found by **direct imaging** are young and glow from the heat left from
  their formation, not from their star. A few of them pulled the whole line away from physics.
  Removing them is a rule from physics, written before looking at the score, and it brings the powers back to 1, 0.5, −0.5.

![temperature](images/temperature.png)

## Challenge 3: a planet's mass from its size

The hardest one: the mass-radius relation bends (rocky planets get heavy fast, gas giants stop growing in size).

**The leakage trap:** the archive **calculated 2,643 masses from the radius** (and 1,161 radii from the mass) with a
formula. Using them makes the score look much better than it is:

| data | 5-fold CV R² |
|---|---|
| all 5,579 planets (calculated values included) | 0.842 (fake) |
| only the 1,758 planets with measured mass and radius | 0.683 (honest) |

**Choosing the model honestly:** 20% of the honest planets were locked away as the final exam.
Every choice was made with 5-fold CV on the other 1,407:

| model | CV R² |
|---|---|
| radius, degree 1 | 0.675 |
| radius, degree 3 | 0.678 |
| radius, degree 5 | 0.637 (overfitting) |
| degree 5 + star heat + star mass, no penalty | 0.622 (overfitting) |
| degree 5 + star heat + star mass, **Ridge λ = 10** | **0.693** (chosen) |
| degree 5 + star heat + star mass, Ridge λ = 100 | 0.686 |

"Star heat" is the temperature formula found in challenge 2, reused as a feature.
Final exam, used once on 351 unseen planets: **R² = 0.722**.

![mass](images/mass.png)

## What this project uses from each lesson

| lesson | where |
|---|---|
| 1.1 least squares, R² | every fit |
| 1.2 several features, scaling | challenges 2 and 3 |
| 1.3 honest evaluation, leakage, cleaning rules | calculated values, imaging planets, locked final exam |
| 1.4 polynomial features, overfitting | the curved mass-radius relation; degree 5 overfits |
| 1.5 Ridge | rescues the degree-5 model in challenge 3 |

## Limitations

- Kepler: some distances were derived from the period by the original authors (circular, not flagged).
- Mass: "Msini" planets (only a minimum mass is known) are left out, so the honest set is mostly transiting planets.
- The degree-3 curve in the mass chart bends upward below 0.5 Earth radii only because very few planets are that small.
- A straight line in log space cannot capture the sharp change between planet types; trees (Part 3) may do better.

## Data source

[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), Planetary Systems Composite Parameters table
(`pscomppars`), downloaded 2026-11-26 through the archive's TAP service.
This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology,
under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program.
