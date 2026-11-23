"""Directed rational enclosure of the regular center, gamma=5/3, eps=3/5."""
import argparse
from dataclasses import dataclass
from fractions import Fraction

SCALE = 10**36
THETA_LO = Fraction("0.00807")
THETA_HI = Fraction("0.00808")
THETA_CENTER = Fraction("0.008075")
COMPLEX_RADIUS = Fraction("0.001")
PARAMETER_GAP = Fraction("0.00099")
SERIES_RADIUS = Fraction("0.5")
MAX_ETA = Fraction("0.2")
ORDER = 11


def floor_fraction(x):
    return x.numerator // x.denominator


@dataclass(frozen=True)
class Interval:
    # Endpoints are integers in units of 1/SCALE.
    lo: int
    hi: int

    @staticmethod
    def hull(lo, hi):
        return Interval(floor_fraction(Fraction(lo) * SCALE),
                        -floor_fraction(-Fraction(hi) * SCALE))

    @staticmethod
    def cast(x):
        return x if isinstance(x, Interval) else Interval.hull(x, x)

    def __add__(self, other):
        other = self.cast(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-self.cast(other))

    def __mul__(self, other):
        other = self.cast(other)
        products = [x * y for x in (self.lo, self.hi)
                    for y in (other.lo, other.hi)]
        return Interval(min(products) // SCALE, -(-max(products) // SCALE))

    def __truediv__(self, other):
        other = self.cast(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError(other)
        inverse = Interval.hull(Fraction(SCALE, other.hi),
                                Fraction(SCALE, other.lo))
        return self * inverse

    def plus_radius(self, radius):
        return self + Interval.hull(-radius, radius)

    def as_rationals(self):
        return Fraction(self.lo, SCALE), Fraction(self.hi, SCALE)

    def __str__(self):
        def decimal(k):
            whole, tail = divmod(abs(k), SCALE)
            return f"{'-' if k < 0 else ''}{whole}.{tail:036d}"
        return f"[{decimal(self.lo)}, {decimal(self.hi)}]"


@dataclass(frozen=True)
class Jet:
    val: Interval
    dtheta: Interval

    @staticmethod
    def cast(x):
        if isinstance(x, Jet):
            return x
        return Jet(Interval.cast(x), Interval.cast(0))

    def __add__(self, other):
        other = self.cast(other)
        return Jet(self.val + other.val, self.dtheta + other.dtheta)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.val, -self.dtheta)

    def __sub__(self, other):
        return self + (-self.cast(other))

    def __rsub__(self, other):
        return self.cast(other) + (-self)

    def __mul__(self, other):
        other = self.cast(other)
        return Jet(self.val * other.val,
                   self.dtheta * other.val + self.val * other.dtheta)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.cast(other)
        quotient = self.val / other.val
        return Jet(quotient, (self.dtheta - quotient * other.dtheta) / other.val)


def product_coefficient(a, b, n):
    return sum(a[j] * b[n - j] for j in range(n + 1))


def check_constants():
    f = Fraction
    kappa_min, kappa_max = f(".597"), f(".603")
    s_bound, inv_bound, v_bound = f(".04"), f("1.7"), f(".008")
    l_bound, w_bound, c_bound = f(".034"), f(".258"), f(".202")
    b_bound = f(".802")
    theta_bound = f(".01")
    pressure_exponent = f("1.677")
    visc_multiplier = f(5, 6)
    assert THETA_CENTER + COMPLEX_RADIUS < theta_bound
    assert max(THETA_CENTER - THETA_LO, THETA_HI - THETA_CENTER) \
        + PARAMETER_GAP < COMPLEX_RADIUS
    assert f(5, 3) + theta_bound < pressure_exponent
    assert theta_bound / (5 * (f(5, 3) - theta_bound)) < f(".00125")
    assert c_bound > f(".2") + f(".00125")
    assert b_bound > f(".8") + f(".00125")
    assert kappa_min < f(".6") - 2 * f(".00125")
    assert kappa_max > f(".6") + 2 * f(".00125")
    assert f(25, 18) - visc_multiplier * f(".003") / (kappa_min * f(".6")) \
        - theta_bound * c_bound / kappa_min > f("1.37")
    assert s_bound / 5 == v_bound
    assert 1 / (kappa_min - v_bound) < inv_bound
    assert s_bound * inv_bound / 2 == l_bound
    assert c_bound + s_bound + 2 * v_bound == w_bound
    lipschitz_l = (inv_bound + s_bound * inv_bound**2 / 5) / 2
    assert lipschitz_l < f(".862")
    j_size = c_bound * b_bound + kappa_max * (2 * v_bound + s_bound) \
        + v_bound * s_bound + 2 * v_bound**2
    j_lip = 2 * kappa_max / 5 + kappa_max + v_bound + s_bound / 5 + 4 * v_bound / 5
    assert j_size < f(".197")
    assert j_lip < f(".867")
    # The estimates exp(x) <= 1/(1-x) and exp(x)-1 <= x/(1-x)
    # apply to the nonnegative norm bounds x below, all smaller than 1.
    pressure_exp = 1 / (1 - pressure_exponent * l_bound)
    assert pressure_exp < f("1.062")
    e_size = (f(".836") * v_bound / kappa_min
              + visc_multiplier * (pressure_exp - 1)
              + theta_bound * (s_bound + 2 * v_bound)) * inv_bound
    assert visc_multiplier + theta_bound * c_bound < f(".836")
    assert e_size < f(".108")
    k_lip = visc_multiplier * pressure_exponent * pressure_exp * f(".862") \
        + theta_bound * (1 + f(2, 5))
    k_bound = visc_multiplier * pressure_exp + theta_bound * w_bound
    e_lip = inv_bound * k_lip + k_bound * inv_bound**2 / 5
    assert e_lip < f("2.73")
    exp_bound = 1 / (1 - f("1.01") * l_bound)
    assert exp_bound < f("1.036")
    rhs = SERIES_RADIUS * visc_multiplier * exp_bound * j_size + f(".108") * s_bound
    rhs_lip = SERIES_RADIUS * visc_multiplier * exp_bound \
        * (j_lip + j_size * f("1.01") * f(".862")) + f(".108") + s_bound * f("2.73")
    assert rhs / f("3.37") < f(".027")
    assert rhs_lip / f("3.37") < f(".2")


def enclose_center(theta_lo, theta_hi, eta=MAX_ETA, order=ORDER):
    """Return exact q,w,L and theta derivative enclosures at a rational eta."""
    theta_lo, theta_hi, eta = map(Fraction, (theta_lo, theta_hi, eta))
    if not THETA_LO <= theta_lo <= theta_hi <= THETA_HI:
        raise ValueError("Theta must be contained in [0.00807, 0.00808].")
    if not 0 <= eta <= MAX_ETA or order < 1:
        raise ValueError("Require 0 <= eta <= .2 and order >= 1.")
    theta = Jet(Interval.hull(theta_lo, theta_hi), Interval.cast(1))
    zero, one = Jet.cast(0), Jet.cast(1)
    gamma = Fraction(5, 3)
    c = -(one / (gamma - theta)) / 3
    kappa = 1 + 2 * c
    visc = Fraction(5, 6)
    k = visc - theta * c
    beta = k / kappa

    s, v, ell = [zero], [zero], [zero]
    inv = [one / kappa]
    density_exp, pressure_exp = [one], [one]
    k_actual, error, transport = [k], [zero], [c * (1 + c)]

    for n in range(1, order + 1):
        rhs = visc * product_coefficient(density_exp, transport, n - 1)
        rhs += sum(error[j] * s[n - j] for j in range(1, n))
        s.append(rhs / (2 * n + beta))
        v.append(s[n] / (2 * n + 3))
        ell.append(-sum(s[j] * inv[n - j] for j in range(1, n + 1)) / (2 * n))
        inv.append(-sum(v[j] * inv[n - j] for j in range(1, n + 1)) / kappa)
        for coeffs, exponent in ((density_exp, 1 - theta), (pressure_exp, gamma - theta)):
            increment = sum(j * ell[j] * coeffs[n - j] for j in range(1, n + 1))
            coeffs.append(exponent * increment / n)
        k_actual.append(visc * pressure_exp[n] - theta * (s[n] - 2 * v[n]))
        error.append(-product_coefficient(k_actual, inv, n))
        transport.append(kappa * (s[n] - 2 * v[n])
                         + sum(v[j] * (s[n - j] - 2 * v[n - j])
                               for j in range(1, n)))

    q_coeffs = [c, *v[1:]]
    w_coeffs = [c, *(s[n] - 2 * v[n] for n in range(1, order + 1))]
    z = eta**2
    proportion = (z / SERIES_RADIUS)**(order + 1)
    state = []
    for coeffs, norm_bound in zip((q_coeffs, w_coeffs, ell),
                                  (Fraction(".008"), Fraction(".056"), Fraction(".034"))):
        value = zero
        for coefficient in reversed(coeffs):
            value = value * z + coefficient
        tail = proportion * norm_bound
        state.append(Jet(value.val.plus_radius(tail),
                         value.dtheta.plus_radius(tail / PARAMETER_GAP)))
    return tuple(state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta", nargs=2, default=[str(THETA_LO), str(THETA_HI)])
    parser.add_argument("--eta", default=str(MAX_ETA))
    parser.add_argument("--order", type=int, default=ORDER)
    args = parser.parse_args()
    check_constants()
    for name, enclosure in zip(("q", "w", "L"), enclose_center(*args.theta, args.eta, args.order)):
        print(f"{name} = {enclosure.val}")
        print(f"dtheta {name} = {enclosure.dtheta}")

