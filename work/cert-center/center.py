"""Directed rational enclosure of the regular center at theta=0."""
import argparse
from dataclasses import dataclass
from fractions import Fraction

SCALE = 10**36
EPSILON_CENTER = Fraction("0.5387308100335")
MAX_PARAMETER_RADIUS = Fraction("0.000004")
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
    derivative: Interval

    @staticmethod
    def cast(x):
        if isinstance(x, Jet):
            return x
        return Jet(Interval.cast(x), Interval.cast(0))

    def __add__(self, other):
        other = self.cast(other)
        return Jet(self.val + other.val, self.derivative + other.derivative)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.val, -self.derivative)

    def __sub__(self, other):
        return self + (-self.cast(other))

    def __rsub__(self, other):
        return self.cast(other) + (-self)

    def __mul__(self, other):
        other = self.cast(other)
        return Jet(self.val * other.val,
                   self.derivative * other.val + self.val * other.derivative)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.cast(other)
        quotient = self.val / other.val
        return Jet(quotient, (self.derivative - quotient * other.derivative) / other.val)


def product_coefficient(a, b, n):
    return sum(a[j] * b[n - j] for j in range(n + 1))


def check_constants():
    f = Fraction
    c, h0, gamma = f(-1, 5), f(3, 5), f(5, 3)
    s_bound, inv_bound, v_bound = f(".04"), f("1.7"), f(".008")
    l_bound = f(".034")
    eps_min = EPSILON_CENTER - COMPLEX_RADIUS
    assert eps_min > 0 and MAX_PARAMETER_RADIUS + PARAMETER_GAP < COMPLEX_RADIUS
    visc_bound = 1 / (2 * eps_min)
    visc_center = 1 / (2 * EPSILON_CENTER)
    visc_error = COMPLEX_RADIUS / (2 * eps_min * EPSILON_CENTER)
    assert visc_bound < f(".931")
    assert (visc_center - visc_error) / h0 > f("1.54")
    assert s_bound / 5 == v_bound
    assert 1 / (h0 - v_bound) < inv_bound
    assert s_bound * inv_bound / 2 == l_bound
    lipschitz_l = (inv_bound + s_bound * inv_bound**2 / 5) / 2
    assert lipschitz_l < f(".862")
    j_size = abs(c * (1+c)) + h0*(2*v_bound + s_bound) + v_bound*s_bound + 2*v_bound**2
    j_lip = 2*h0/5 + h0 + v_bound + s_bound/5 + 4*v_bound/5
    assert j_size < f(".195") and j_lip < f(".863")
    assert 0 < gamma*l_bound < 1
    pressure_exp = 1 / (1 - gamma * l_bound)
    e_size = visc_bound * (v_bound / h0 + pressure_exp - 1) * inv_bound
    e_lip = visc_bound * pressure_exp * (inv_bound * gamma * lipschitz_l + inv_bound**2 / 5)
    assert e_size < f(".117") and e_lip < f("3.0")
    exp_bound = 1 / (1 - l_bound)
    assert exp_bound < f("1.036")
    rhs = SERIES_RADIUS * f(".931") * f("1.036") * f(".195") + f(".117") * s_bound
    rhs_lip = SERIES_RADIUS * f(".931") * f("1.036") * (f(".863") + f(".195")*f(".862")) \
        + f(".117") + s_bound*f("3.0")
    assert rhs / f("3.54") < f(".03")
    assert rhs_lip / f("3.54") < f(".22")


def enclose_center(epsilon_lo, epsilon_hi, eta=MAX_ETA, order=ORDER):
    """Return exact q, W, ell and epsilon derivative enclosures at radius eta."""
    epsilon_lo, epsilon_hi, eta = map(Fraction, (epsilon_lo, epsilon_hi, eta))
    if not EPSILON_CENTER-MAX_PARAMETER_RADIUS <= epsilon_lo <= epsilon_hi <= EPSILON_CENTER+MAX_PARAMETER_RADIUS:
        raise ValueError('epsilon range leaves the analytic estimate')
    if not 0 <= eta <= MAX_ETA or order < 1:
        raise ValueError("Require 0 <= eta <= .2 and order >= 1.")
    epsilon = Jet(Interval.hull(epsilon_lo, epsilon_hi), Interval.cast(1))
    zero, one = Jet.cast(0), Jet.cast(1)
    gamma = Fraction(5, 3)
    c = Jet.cast(Fraction(-1, 5))
    kappa = Jet.cast(Fraction(3, 5))
    visc = one / (2 * epsilon)
    beta = visc / kappa

    s, v, ell = [zero], [zero], [zero]
    inv = [one / kappa]
    density_exp, pressure_exp = [one], [one]
    k_actual, error, transport = [visc], [zero], [c * (1 + c)]

    for n in range(1, order + 1):
        rhs = visc * product_coefficient(density_exp, transport, n - 1)
        rhs += sum(error[j] * s[n - j] for j in range(1, n))
        s.append(rhs / (2 * n + beta))
        v.append(s[n] / (2 * n + 3))
        ell.append(-sum(s[j] * inv[n - j] for j in range(1, n + 1)) / (2 * n))
        inv.append(-sum(v[j] * inv[n - j] for j in range(1, n + 1)) / kappa)
        for coeffs, exponent in ((density_exp, 1), (pressure_exp, gamma)):
            increment = sum(j * ell[j] * coeffs[n - j] for j in range(1, n + 1))
            coeffs.append(exponent * increment / n)
        k_actual.append(visc * pressure_exp[n])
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
                         value.derivative.plus_radius(tail / PARAMETER_GAP)))
    return tuple(state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsilon", nargs=2, default=[str(EPSILON_CENTER)]*2)
    parser.add_argument("--eta", default=str(MAX_ETA))
    parser.add_argument("--order", type=int, default=ORDER)
    args = parser.parse_args()
    check_constants()
    for name, enclosure in zip(("q", "W", "ell"), enclose_center(*args.epsilon, args.eta, args.order)):
        print(f"{name} = {enclosure.val}")
        print(f"d epsilon {name} = {enclosure.derivative}")

