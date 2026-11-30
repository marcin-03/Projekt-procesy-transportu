"""
Stałe fizyczne i parametry do modelu.
Źródło parametrów: Zhong et al. (2025)
"""

from collections import namedtuple
import pint

si = pint.UnitRegistry()
Q_ = ureg.Quantity

Constants = namedtuple(
    "Constants",
    ["D", "h", "H", "T", "K1", "K2", "K3", "K4", "phi0", "t_half_F18"],
)

C = Constants(
    D=6e-10 * ureg.m**2 / ureg.s,        # dyfuzja FDG w pożywce
    h=11.55 * ureg.um,                    # grubość warstwy komórek
    H=2 * ureg.mm,                        # wysokość pożywki
    T=240 * ureg.min,                     # czas symulacji (tyle ile w badaniu, 4h)
    K1=0.605 / ureg.min,                  # wychwyt FDG
    K2=0.0056 / ureg.min,                 # wypływ FDG
    K3=0.0043 / ureg.min,                 # fosfo-cośtam
    K4=0.0 / ureg.min,                    # defosfo-cośtam
    phi0=2 * ureg.uCi / ureg.ml,          # początkowa aktywność (stężenie aktywności)
    t_half_F18=109.8 * ureg.min,          # okres półrozpadu 18F (do weryfikacji w apce IAEA)
)
