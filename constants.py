from collections import namedtuple
import pint

si = pint.UnitRegistry()
Q_ = ureg.Quantity

Constants = namedtuple("Constants", ["g"])

C = Constants(
    g=9.80665 * si.m / si.s**2,
)
