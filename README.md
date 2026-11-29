# Numerical certificates for radial implosion with constant viscosity

These scripts reproduce the interval calculations for Andrey Borovikov's preprint *Exact self-similar radial implosion for compressible Navier–Stokes flow with constant viscosity*. The calculation certifies a zero of the shooting equations for the radial profile at $\theta=0$. It checks the center and far-field initial data, the short ODE flows, and the Brouwer self-map bound used in Proposition 4 of the preprint.

## Reproduce the main result

The recorded runs used Python 3.12.14 and NumPy 2.3.5 on a 64-bit platform with IEEE 754 binary64 arithmetic. From the repository root, run these commands with Python assertions enabled.

```sh
python -m pip install -r requirements.txt
python -B work/cert-match/verify.py
```

The main run uses 768 center steps, 4096 far-field steps, and Taylor order 14. It verifies a Brouwer self-map bound below $1.2\times10^{-9}$ on the cube of radius $10^{-8}$ and encloses $\varepsilon_*$ in $[0.53873080994,0.53873081013]$. The recorded bound is $1.11758108837\times10^{-9}$. The run ends by printing `VERIFIED` and enclosures for $\varepsilon_*$, $\log A$, and $B$.

## Additional checks

```sh
python -B work/cert-match/verify.py --center 896 --tail 4608 --order 12
python -B work/cert-tail/check.py
```

The alternate grid verifies the strict self-map on the same cube. The standalone tail check reports the far-field residual and contraction estimates. The three transcripts are [verified.log](verification/verified.log), [alternate.log](verification/alternate.log), and [tail.log](verification/tail.log).

## Source files

| File | Calculation |
| --- | --- |
| [center.py](work/cert-center/center.py) | Bounds the center series and its parameter derivative with rational intervals. |
| [check.py](work/cert-tail/check.py) | Checks the far-field approximation and contraction using directed `Decimal` arithmetic. |
| [affine.py](work/cert-tail/affine.py) | Encloses the dependence of the far-field starting state on the three shooting parameters. |
| [flows.py](work/cert-match/flows.py) | Encloses the local flows and their derivatives with interval Taylor expansions. |
| [interval.py](work/cert-match/interval.py) | Implements outward-rounded binary64 interval arithmetic. |
| [verify.py](work/cert-match/verify.py) | Propagates the enclosures and checks the Brouwer bound and parameter interval. |

`SHA256SUMS` records the file hashes for this release. On systems with GNU Coreutils, verify them with `sha256sum -c SHA256SUMS`.

## License

The code and verification logs are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE).
