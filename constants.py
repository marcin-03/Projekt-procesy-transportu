from collections import namedtuple
import numpy as np
import pint

ureg = pint.UnitRegistry()
Q_ = ureg.Quantity

Constants = namedtuple(
    "Constants",
    ["D", "h", "H", "T", "K1", "K2", "K3", "K4", "phi0", "t_half_F18"],
)

C = Constants(
    D = 6e-10 * ureg.m**2 / ureg.s,             # dyfuzja FDG w pożywce
    h = 11.55 * ureg.um,                        # grubość warstwy komórek
    H = 2 * ureg.mm,                            # wysokość pożywki (2 ml)
    T = 240 * ureg.min,                         # czas symulacji (tyle ile w badaniu, 4h)
    K1 = 0.605 / ureg.min,                      # wychwyt FDG
    K2 = 0.0056 / ureg.min,                     # wypływ FDG
    K3 = 0.0043 / ureg.min,                     # fosforylacja
    K4 = 0.0 / ureg.min,                        # defosforylacja
    phi0 = 2 * ureg.uCi / ureg.ml,              # początkowa aktywność (stężenie aktywności)
    t_half_F18 = 109.8 * ureg.min,              # okres półrozpadu 18F (źródło: IAEA)
)

def to_si(c=C):
    """
    Zwraca słownik zwykłych liczb
    Do użycia w pętlach numerycznych
    """
    return dict(
        D=c.D.to("m**2/s").magnitude,
        h=c.h.to("m").magnitude,
        H=c.H.to("m").magnitude,
        T=c.T.to("s").magnitude,
        K1=c.K1.to("1/s").magnitude,
        K2=c.K2.to("1/s").magnitude,
        K3=c.K3.to("1/s").magnitude,
        K4=c.K4.to("1/s").magnitude,
    )

base = to_si()
par_long = dict(base, T=260 * 60.0)    # pomiary sięgają 252 min > 240 min


def dimensionless(c=C):
    """H_hat = H/(h K1 T), D_hat = D/(h^2 K1^2 T). .to('dimensionless') rzuci błąd, jeśli wymiary się nie zgadzają."""
    H_hat = (c.H / (c.h * c.K1 * c.T)).to("dimensionless").magnitude
    D_hat = (c.D / (c.h**2 * c.K1**2 * c.T)).to("dimensionless").magnitude
    return float(H_hat), float(D_hat)


# Dane pomiarowe: Zhong, Nguyen, Takematsu, Pratx, Phys. Rev. E 111, 044409 (2025), rys. 7a,
# MDA-MB-231, ciągłe podawanie FDG. WARTOŚCI ODCZYTANE Z WYKRESU (niepewność odczytu ok. +-2).
T_OBS = np.array([40, 90, 122, 172, 212, 252])           # [min]
Y_OBS = {                                                # (C1+C2)/phi0 [-], klucz: H [mm] = V [ml]
    1: np.array([13.0, 29.0, 38.0, 39.0, 44.0, 37.0]),
    2: np.array([13.0, 33.0, 44.0, 58.0, 66.0, 63.0]),
    3: np.array([12.5, 34.0, 45.0, 60.0, 72.0, 69.0]),
}
SIGMA_Y = 4.0   # ZAŁOŻONA niepewność pojedynczego punktu pomiarowego [-]
