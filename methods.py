import numpy as np
from constants import to_si

trapz = getattr(np, "trapezoid", None) or np.trapz   # NumPy 1.x / 2.x

def backward_euler(N=100, dt=60.0, params=None, full=False):
    """
    Rozwiązanie równania dyfuzji w pożywce
    Niejawny schemat Eulera
    Zwraca t, Y; przy full=True dodatkowo końcowy profil phi (do bilansu masy)
    """
    params = params or to_si()
    h, H, D = params["h"], params["H"], params["D"]
    K1, K2, K3, T = params["K1"], params["K2"], params["K3"], params["T"]

    dz = H / N
    r = D * dt / dz**2
    nt = int(round(T/dt))
    t = np.arange(nt+1) * dt

    Y = np.zeros(nt+1)
    phi = np.ones(N+1)

    A = np.zeros((N+1, N+1))
    for i in range(1, N):
        A[i, i-1], A[i, i], A[i, i+1] = -r, 1+2*r, -r
    A[0, 0] = 1+2*r + 2*dt*h*K1/dz
    A[0, 1] = -2*r
    A[N, N], A[N, N-1] = 1+2*r, -2*r

    C1, C2 = 0.0, 0.0
    for n in range(nt):
        RHS = phi.copy()
        RHS[0] += 2*dt*h*K2*C1/dz
        phi = np.linalg.solve(A, RHS)
        C1, C2 = C1 + dt*(K1*phi[0] - (K2+K3)*C1), C2 + dt*K3*C1
        Y[n+1] = C1 + C2
    if full:
        return t, Y, phi
    return t, Y


def explicit_euler(N=100, dt=60.0, params=None):
    """
    Rozwiązanie równania dyfuzji w pożywce
    Jawny schemat Eulera
    Stabilny dla r = D*dt/dz**2 < 0.5
    """
    params = params or to_si()
    h, H, D = params["h"], params["H"], params["D"]
    K1, K2, K3, T = params["K1"], params["K2"], params["K3"], params["T"]

    dz = H / N
    r = D * dt / dz**2
    nt = int(round(T/dt))
    t = np.arange(nt+1) * dt

    Y = np.zeros(nt+1)
    phi = np.ones(N+1)

    C1, C2 = 0.0, 0.0
    for n in range(nt):
        new = phi.copy()
        new[1:-1] += r*(phi[2:] - 2*phi[1:-1] + phi[:-2])
        new[0]    += 2*r*(phi[1] - phi[0]) - 2*dt*h*K1/dz*phi[0] + 2*dt*h*K2*C1/dz
        new[-1]   += 2*r*(phi[-2] - phi[-1])
        phi = new

        if not np.all(np.isfinite(phi)) or np.abs(phi).max() > 1e6:
            Y[n+1:] = np.nan          # rozbieżność - przerywamy
            break

        C1, C2 = C1 + dt*(K1*phi[0] - (K2+K3)*C1), C2 + dt*K3*C1
        Y[n+1] = C1 + C2
    return r, t, Y


def two_compartment(t, K1, K2, K3):
    """
    Rozwiązanie analityczne modelu dwukomorowego
    Równanie 9 z artykułu
    """
    s = K2 + K3
    return K1*K3/s * t + K1*K2/s**2 * (1 - np.exp(-s*t))


def rel_error(Y, Yref, t):
    """
    Średni błąd względny
    """
    return trapz(np.abs(Y - Yref), t) / trapz(np.abs(Yref), t)


def analytical_limit(base):
    """
    Sprawdzenie czy rozwiązanie zgadza się z modelem dwukomorowym
    dla dużego H i D
    """
    p = dict(base, H=10.0, D=1.0)
    t, Y = backward_euler(N=10, dt=60.0, params=p)
    err_an = rel_error(Y, two_compartment(t, p["K1"], p["K2"], p["K3"]), t)
    print(f"Błąd względem równ. (9) w granicy H, D -> inf: {err_an*100:.3f} %")
    return err_an


def mass_conservation(base, N=100):
    """
    Bilans masy FDG
    """
    t, Y, phi = backward_euler(N=N, dt=60.0, full=True)
    dz = base["H"] / N
    w = np.full(N+1, dz)
    w[[0, -1]] = dz/2
    M = w @ phi + base["h"] * Y[-1]
    error = abs(M/base["H"] - 1)
    print(f"Względna zmiana całkowitej ilości FDG: {abs(M/base['H'] - 1):.1e}")
    return error



def stability_analysis(base, N=20):
    """
    Analiza stabilności obu metod
    """
    dz = base["H"] / N
    dt_max = 0.5 * dz**2 / base["D"]

    print(f"Stabilność dla największego dt (r = 0.5): {dt_max:.1f} s")

    dt_values = [2, 5, 8, 15, 60]

    print(f"{'dt [s]':>7} {'r':>6} {'Jawny Y':>13} {'Niejawny Y':>16}")

    for dt in dt_values:
        r, t, Ye = explicit_euler(N=N, dt=dt)
        t, Yi = backward_euler(N=N, dt=dt)

        print(f"{dt:7.1f} {r:6.2f} {Ye[-1]:13.2f} {Yi[-1]:16.2f}")
    return dt_max



def convergence_dz(H, Ns=(5, 10, 20, 40, 80), Nref=480, dt=10.0):
    """
    Błąd dla różnych kroków przestrzennych
    """
    t_ref, Yref = backward_euler(N=Nref, dt=dt)
    errors = []
    for N in Ns:
        t, Y = backward_euler(N=N, dt=dt)
        errors.append(rel_error(Y, Yref, t))
    dzs = H / np.array(Ns)
    return dzs, np.array(errors)


def convergence_dt(dts=(240, 120, 60, 30, 15), N=100, dt_ref=5.0):
    """
    Błąd dla różnych kroków czasowych
    """
    t_ref, Yref = backward_euler(N=N, dt=dt_ref)
    errors = []
    for dt in dts:
        dt = float(dt)
        ratio = int(round(dt / dt_ref))
        t, Y = backward_euler(N=N, dt=dt)
        Yref_sampled = Yref[::ratio]
        errors.append(rel_error(Y, Yref_sampled, t))
    return np.array(dts, dtype=float), np.array(errors)


def convergence_order(x, errors):
    """
    Rząd zbieżności metody
    """

    return np.polyfit(np.log(x), np.log(errors), 1)[0]


def model_error_vs_height(base, H_values=(0.25, 0.5, 1, 2, 3, 5, 10, 20), N=100, dt=60.0):
    """
    Błąd modelu dwukomorowego dla różnych wysokości układu
    """
    H_values = np.array(H_values) * 1e-3
    errors = []

    for H in H_values:
        params = dict(base, H=H)
        t, Y = backward_euler(N=N, dt=dt, params=params)
        Y_two = two_compartment(t, params["K1"], params["K2"], params["K3"])
        errors.append(rel_error(Y_two, Y, t))
    return H_values, np.array(errors)


def model_error_vs_duration(base, T_values=(5, 10, 20, 30, 60, 120, 240), N=100, dt_max=60.0):
    """
    Błąd modelu dwukomorowego dla różnych czasów obserwacji
    """
    T_values = np.array(T_values) * 60.0
    errors = []

    for T in T_values:
        params = dict(base, T=T)
        dt = min(dt_max, T / 20)
        t, Y = backward_euler(N=N, dt=dt, params=params)
        Y_two = two_compartment(t, params["K1"], params["K2"], params["K3"])
        errors.append(rel_error(Y_two, Y, t))
    return T_values, np.array(errors)



def calculate_rmse(model_values, observed_values):
    """Oblicza pierwiastek ze średniego błędu kwadratowego."""
    return np.sqrt(np.mean((model_values - observed_values)**2))


def compare_with_experiment(par_long, observation_times, observed_values,
                            heights=(1, 2, 3), N=100, dt=60.0):
    """
    Porównuje modele dyfuzyjny i dwukomorowy z danymi z artykułu
    """
    results = {}

    for H_mm in heights:
        params = dict(par_long, H=H_mm * 1e-3)

        t, Y_diff = backward_euler(N=N, dt=dt, params=params)

        Y_two = two_compartment(t, params["K1"], params["K2"], params["K3"])
        t_obs = observation_times * 60.0

        Y_diff_obs = np.interp(t_obs, t, Y_diff)
        Y_two_obs = np.interp(t_obs, t, Y_two)

        rmse_diff = calculate_rmse(Y_diff_obs, observed_values[H_mm])
        rmse_two = calculate_rmse(Y_two_obs, observed_values[H_mm])

        results[H_mm] = {
            "time": t,
            "diffusion": Y_diff,
            "two_compartment": Y_two,
            "rmse_diffusion": rmse_diff,
            "rmse_two_compartment": rmse_two
        }
    return results


def run_model(K1, K2, H_mm, params_base, N=40, dt=60.0):
    """
    Model dyfuzyjny dla zadanych parametrów
    """
    params = dict(params_base, H=H_mm * 1e-3, K1=K1, K2=K2)
    t, Y = backward_euler(N=N, dt=dt, params=params)

    return t, Y


def numerical_error(params_base, N=40, dt=60.0,
                    N_ref=200, dt_ref=10.0):
    """
    Szacowanie błędu numerycznego zgrubnej siatki względem referencyjnej
    """
    t, Y = run_model(params_base["K1"], params_base["K2"], 2, params_base, N=N, dt=dt)
    _, Y_ref = run_model(params_base["K1"], params_base["K2"], 2, params_base, N=N_ref, dt=dt_ref)

    ratio = int(round(dt / dt_ref))
    Y_ref = Y_ref[::ratio]
    return rel_error(Y, Y_ref, t)


def sample_parameters(ns=3000, seed=0):
    """
    Losowanie parametrów kinetycznych z przyjętych rozkładów a priori
    """
    rng = np.random.default_rng(seed)
    K1_samples = rng.uniform(0.35, 0.85, ns) / 60
    K2_samples = rng.uniform(0.0, 0.02, ns) / 60
    return K1_samples, K2_samples, rng


def calculate_chi_squared(K1_samples, K2_samples, params_base,
                          observation_times, observed_values,
                          sigma_y, heights=(2, 3), N=40, dt=60.0):
    """
    Obliczam chi2 dla każdego zestawu parametrów
    """
    chi2 = np.zeros(len(K1_samples))

    for j in range(len(K1_samples)):
        for H_mm in heights:
            t, Y = run_model(K1_samples[j], K2_samples[j], H_mm, params_base, N=N, dt=dt)

            Y_obs_model = np.interp(observation_times * 60, t, Y)
            residuals = (Y_obs_model - observed_values[H_mm]) / sigma_y
            chi2[j] += np.sum(residuals**2)
    return chi2


def posterior_weights(chi2):
    """
    Znormalizowane wagi próbek a posteriori
    """
    weights = np.exp(-0.5 * (chi2 - chi2.min()))
    weights /= weights.sum()

    return weights


def weighted_statistics(values, weights):
    """
    Średnia ważona i odchylenie standardowe
    """
    mean = np.sum(weights * values)
    std = np.sqrt(np.sum(weights * (values - mean)**2))

    return mean, std


def posterior_statistics(K1_samples, K2_samples, weights):
    """
    Statystyki parametrów i ich korelacja
    """
    K1_mean, K1_std = weighted_statistics(K1_samples * 60, weights)
    K2_mean, K2_std = weighted_statistics(K2_samples * 60, weights)

    n_eff = 1 / np.sum(weights**2)
    covariance = np.sum(weights * (K1_samples * 60 - K1_mean) * (K2_samples * 60 - K2_mean))

    correlation = covariance / (K1_std * K2_std)

    return {
        "K1_mean": K1_mean,
        "K1_std": K1_std,
        "K2_mean": K2_mean,
        "K2_std": K2_std,
        "n_eff": n_eff,
        "correlation": correlation,
        "chi2_min": None
    }


def posterior_prediction(K1_samples, K2_samples, weights,
                         params_base, observation_times,
                         observed_values, rng, heights=(1, 2, 3),
                         n_predictions=150, N=40, dt=60.0):
    """
    Predykcje modelu i przedziały niepewności a posteriori
    """
    indices = rng.choice(len(weights), size=n_predictions, p=weights)

    predictions = {}

    for H_mm in heights:
        simulations = []

        for j in indices:
            t, Y = run_model(K1_samples[j], K2_samples[j], H_mm, params_base, N=N, dt=dt)
            simulations.append(Y)
        simulations = np.array(simulations)

        mean = simulations.mean(axis=0)
        lower, upper = np.percentile(simulations, [2.5, 97.5], axis=0)
        t_obs = observation_times * 60
        mean_at_obs = np.interp(t_obs, t, mean)
        rmse = calculate_rmse(mean_at_obs, observed_values[H_mm])

        predictions[H_mm] = {
            "time": t / 60,
            "mean": mean,
            "lower": lower,
            "upper": upper,
            "rmse": rmse
        }
    return predictions
