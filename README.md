# Radial implosion certificates

Computational supplement to *Exact self-similar radial implosion for
compressible Navier–Stokes flow with smooth forcing* by Andrey Borovikov.

## Run the checker

Use Python 3.12 on an IEEE 754 binary64 platform. The recorded runs used
Python 3.12.14 and NumPy 2.3.5. Run these commands from the repository
root with Python assertions enabled (the default).

~~~sh
python -m pip install numpy==2.3.5
python work/cert-match/verify.py
~~~

The checker recomputes the center and tail enclosures and validates the
short flows. It verifies the finite-dimensional inclusion and the
enclosure for the viscosity exponent `theta` used in the manuscript.
A successful run prints `VERIFIED` and the parameter enclosures.
See `verification/canonical.log` for the recorded output.

Use this command to reproduce the alternate grid check.

~~~sh
python work/cert-match/verify.py --center 768 --tail 4608 --order 12 --radius .0000001
~~~

See `verification/alternate-grid.log` for the recorded output.
