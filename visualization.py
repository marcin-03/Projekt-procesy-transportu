import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from methods import explicit_euler, backward_euler, convergence_order


def _show(name):
    """Zapis wykresu wektorowego (PDF) i wyświetlenie."""
    os.makedirs("figs", exist_ok=True)
    plt.savefig(f"figs/{name}.pdf")
    plt.show()


def plot_stability(N=20):
    """
    Wykresy stabilności
    """
    plt.figure(figsize=(5, 3.2))

    for dt in [5, 15]:
        r, t, Ye = explicit_euler(N=N, dt=dt)
        t, Yi = backward_euler(N=N, dt=dt)

        plt.plot(t/60, Yi,label=f"Sch. niejawny, dt={dt} s, r={r:.2f}")
        plt.plot(t/60, Ye, linestyle=":",label=f"Sch. jawny, dt={dt} s, r={r:.2f}")

    plt.ylim(0, 100)
    plt.xlabel(r"$t$ [min]")
    plt.ylabel(r"$\frac{(C1+C2)}{\phi_0}$ [-]")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    _show("stabilnosc")


def plot_convergence(dzs, e_dz, dts, e_dt):
    """
    Wykresy zbieżności
    """
    order_dz = convergence_order(dzs, e_dz)
    order_dt = convergence_order(dts, e_dt)

    plt.figure(figsize=(7, 3))

    plt.subplot(1, 2, 1)
    plt.loglog(dzs * 1e6, e_dz * 100, "o-")
    plt.xlabel(r"$\Delta z$ [$\mu$m]")
    plt.ylabel("Błąd względny [%]")
    plt.title(f"Rząd zbieżności przestrzennej: {order_dz:.2f}")
    plt.grid(alpha=0.3, which="both")
    plt.gca().xaxis.set_minor_formatter(NullFormatter())

    plt.subplot(1, 2, 2)
    plt.loglog(dts, e_dt * 100, "o-")
    plt.xlabel(r"$\Delta t$ [s]")
    plt.ylabel("Błąd względny [%]")
    plt.title(f"Rząd zbieżności czasowej: {order_dt:.2f}")
    plt.grid(alpha=0.3, which="both")
    plt.gca().xaxis.set_minor_formatter(NullFormatter())

    plt.tight_layout()
    _show("zbieznosc")


def plot_model_comparison(H_values, err_H, T_values, err_T):
    """
    Zależność błędu modelu dwukomorowego od wysokości i czasu
    """
    plt.figure(figsize=(7, 3))

    plt.subplot(1, 2, 1)
    plt.semilogx(H_values * 1e3, err_H * 100, "o-")
    plt.xlabel(r"Wysokość $H$ [mm]")
    plt.ylabel("Błąd modelu dwukomorowego [%]")
    plt.title("Wpływ wysokości układu")

    plt.subplot(1, 2, 2)
    plt.semilogx(T_values / 60, err_T * 100, "o-")
    plt.xlabel(r"Czas obserwacji $T$ [min]")
    plt.ylabel("Błąd modelu dwukomorowego [%]")
    plt.title("Wpływ czasu obserwacji")

    for i in [1, 2]:
        plt.subplot(1, 2, i)
        plt.axhline(10, color="black", linestyle="--", linewidth=0.8)
        plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    _show("pytanie_badawcze")


def plot_experimental_comparison(results, observation_times, observed_values, observation_error=2, reference_height=2):
    """
    Porównanie modeli z danymi eksperymentalnymi
    """
    plt.figure(figsize=(5, 3.4))

    for H_mm, result in results.items():

        line = plt.plot(result["time"] / 60, result["diffusion"], label=f"Model dyfuzyjny, H={H_mm} mm")[0]
        plt.errorbar(observation_times, observed_values[H_mm], yerr=observation_error, fmt="o", ms=4, color=line.get_color(), mfc="none", capsize=2)
        if H_mm == reference_height:
            plt.plot(result["time"] / 60, result["two_compartment"], "--", color=line.get_color(), label="Model dwukomorowy")
    plt.xlabel(r"Czas $t$ [min]")
    plt.ylabel(r"$(C_1+C_2)/\phi_0$ [-]")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    _show("porownanie_artykul")


def plot_posterior(K1_samples, K2_samples, chi2,
                   predictions, observation_times,
                   observed_values, article_K1=0.605,
                   article_K2=5.6):
    """
    Rozkład parametrów i predykcje z niepewnością
    """
    plt.figure(figsize=(7.4, 3.2))
    plt.subplot(1, 2, 1)

    delta_chi2 = chi2 - chi2.min()
    scatter = plt.scatter(K1_samples * 60, K2_samples * 60 * 1e3, c=np.minimum(delta_chi2, 20), s=6, cmap="viridis_r")

    plt.plot(article_K1, article_K2, "*", markersize=9, label="Wartości z artykułu")

    plt.xlabel(r"$K_1$ [min$^{-1}$]")
    plt.ylabel(r"$K_2$ [$10^{-3}$ min$^{-1}$]")
    plt.legend(fontsize=7)
    plt.colorbar(scatter, label=r"$\Delta\chi^2$ (maks. 20)")

    plt.subplot(1, 2, 2)
    for H_mm, result in predictions.items():
        line = plt.plot(result["time"], result["mean"], label=f"H = {H_mm} mm")[0]
        plt.fill_between(result["time"], result["lower"], result["upper"], color=line.get_color(), alpha=0.25)
        plt.errorbar(
            observation_times,
            observed_values[H_mm],
            yerr=2,
            fmt="o",
            ms=4,
            color=line.get_color(),
            mfc="none",
            capsize=2
        )
    plt.xlabel(r"Czas $t$ [min]")
    plt.ylabel(r"$(C_1+C_2)/\phi_0$ [-]")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    _show("mc")