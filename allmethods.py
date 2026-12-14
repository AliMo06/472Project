
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd


def BlackScholes(SO, K, R, sigma, T):
    # Calculate d1
    d1 = (np.log(SO/K) + (R + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))

    # Calculate d2
    d2 = d1 - sigma*np.sqrt(T)

    # Calculate call option price
    C = SO*norm.cdf(d1) - K*np.exp(-R*T)*norm.cdf(d2)

    return C


def S_TClosedForm(SO, R, sigma, T, Z):
    # Calculate terminal stock price
    A = (R - 0.5*sigma**2) * T
    B = sigma * math.sqrt(T) * Z

    return SO * np.exp(A + B)


def MonteCarlo(SO, K, R, sigma, T, N):
    # Generate random standard normal variables
    Z = np.random.normal(0, 1, N)

    ST = S_TClosedForm(SO, R, sigma, T, Z)

    payoff = np.maximum(ST - K, 0)
    discounted_payoff = np.exp(-R*T) * payoff

    price = np.mean(discounted_payoff)

    standard_error = np.std(discounted_payoff, ddof=1) / np.sqrt(N)

    lower = price - 1.96 * standard_error
    upper = price + 1.96 * standard_error

    return price, standard_error, lower, upper


def StockVolatility(prices):
    # Daily logarithmic returns
    Rt = np.log(prices[1:] / prices[:-1])

    # Annualized historical volatility
    sigma = np.std(Rt, ddof=1) * np.sqrt(252)

    return sigma


def PrepareIntegration(SO, K, R, sigma, T, N):

    if N <= 0:
        raise ValueError("N must be positive.")

    if SO <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        raise ValueError("SO, K, sigma, and T must be positive.")

    # Find Z where ST = K
    zK = (
        np.log(K/SO) - (R - 0.5*sigma**2)*T
    ) / (sigma*np.sqrt(T))

    # Integrate only where payoff is positive
    a = max(zK, -8)
    b = 8

    if a >= b:
        return None, None, None

    h = (b-a)/N

    z = np.linspace(a, b, N+1)

    # Terminal stock prices
    ST = S_TClosedForm(SO, R, sigma, T, z)

    # Option payoff
    payoff = np.maximum(ST-K, 0)

    # Standard normal PDF
    pdf = np.exp(-0.5*z**2) / np.sqrt(2*np.pi)

    # Integrand
    f = payoff * pdf

    return a, b, f


def Trapezoidal(SO, K, R, sigma, T, N):

    a, b, f = PrepareIntegration(SO, K, R, sigma, T, N)

    if a is None:
        return 0.0

    h = (b-a)/N

    # Composite Trapezoidal Rule
    integral = h * (
        0.5*f[0] + np.sum(f[1:-1]) + 0.5*f[-1]
    )

    price = np.exp(-R*T) * integral

    return price


def Simpson(SO, K, R, sigma, T, N):

    # Simpson requires an even number of intervals
    if N % 2 != 0:
        raise ValueError("N must be even.")

    a, b, f = PrepareIntegration(SO, K, R, sigma, T, N)

    if a is None:
        return 0.0

    h = (b-a)/N

    # Simpson coefficients
    weights = np.ones(N+1)

    weights[1:-1:2] = 4
    weights[2:-1:2] = 2

    # Composite Simpson's Rule
    integral = (h/3) * np.sum(weights*f)

    price = np.exp(-R*T) * integral

    return price


def Gaussian2Point(SO, K, R, sigma, T, N):

    a, b, f = PrepareIntegration(SO, K, R, sigma, T, N)

    if a is None:
        return 0.0

    h = (b-a)/N

    # Two-point Gauss-Legendre nodes
    node = 1/np.sqrt(3)

    # Divide integration interval into N subintervals
    left = a + np.arange(N)*h
    midpoint = left + h/2

    # Transform Gaussian nodes into each subinterval
    z1 = midpoint - (h/2)*node
    z2 = midpoint + (h/2)*node

    # Evaluate integrand at Gaussian nodes
    def integrand(z):

        ST = S_TClosedForm(SO, R, sigma, T, z)

        payoff = np.maximum(ST-K, 0)

        pdf = np.exp(-0.5*z**2) / np.sqrt(2*np.pi)

        return payoff*pdf

    # Composite two-point Gaussian quadrature
    integral = (h/2) * np.sum(
        integrand(z1) + integrand(z2)
    )

    price = np.exp(-R*T) * integral

    return price


def MakeMonteCarloPlot(SO, K, R, sigma, T, VO):

    simulation_counts = np.array([100, 300, 1000, 3000, 10000, 30000, 100000, 1000000, 10000000])

    replications = 30

    rmse_values = []

    for N in simulation_counts:

        squared_errors = []

        for i in range(replications):

            MC, SE, lower, upper = MonteCarlo(
                SO, K, R, sigma, T, N
            )

            error = MC - VO

            squared_errors.append(error**2)

        rmse = np.sqrt(np.mean(squared_errors))

        rmse_values.append(rmse)

    rmse_values = np.array(rmse_values)

    # Estimate convergence rate
    slope, intercept = np.polyfit(
        np.log(simulation_counts),
        np.log(rmse_values),
        1
    )

    # Theoretical O(N^-1/2)
    reference_line = rmse_values[0] * np.sqrt(
        simulation_counts[0]/simulation_counts
    )

    plt.figure(figsize=(9,6))

    plt.loglog(
        simulation_counts,
        rmse_values,
        marker='o',
        label='Monte Carlo RMSE'
    )

    plt.loglog(
        simulation_counts,
        reference_line,
        linestyle='--',
        label='Theoretical O(N^-1/2)'
    )

    plt.xlabel("Number of Simulations (N)")
    plt.ylabel("Root Mean Squared Error (RMSE)")
    plt.title("Monte Carlo Convergence")

    plt.grid(True, which="both")
    plt.legend()

    plt.show()

    print(f"Monte Carlo convergence: O(N^{slope:.3f})")


def MakeQuadraturePlot(SO, K, R, sigma, T, VO):

    interval_counts = np.array([100, 300, 1000, 3000, 10000, 30000, 100000])

    trapezoid_errors = []
    simpson_errors = []
    gaussian_errors = []

    for N in interval_counts:

        TR = Trapezoidal(SO, K, R, sigma, T, N)

        SP = Simpson(SO, K, R, sigma, T, N)

        G2 = Gaussian2Point(SO, K, R, sigma, T, N)

        trapezoid_errors.append(abs(TR-VO))
        simpson_errors.append(abs(SP-VO))
        gaussian_errors.append(abs(G2-VO))

    trapezoid_errors = np.array(trapezoid_errors)
    simpson_errors = np.array(simpson_errors)
    gaussian_errors = np.array(gaussian_errors)

    # Estimate convergence rates
    def EstimateSlope(errors, name):

        valid = errors > 1e-14

        if np.sum(valid) >= 2:

            slope, intercept = np.polyfit(
                np.log(interval_counts[valid]),
                np.log(errors[valid]),
                1
            )

            print(f"{name} convergence: O(N^{slope:.3f})")

        else:
            print(f"{name} reached floating-point precision.")

    print("\n-------- Convergence Rates --------")

    EstimateSlope(trapezoid_errors, "Trapezoidal")
    EstimateSlope(simpson_errors, "Simpson")
    EstimateSlope(gaussian_errors, "Two-point Gaussian")

    # Theoretical reference lines
    trapezoid_reference = trapezoid_errors[0] * (
        interval_counts[0]/interval_counts
    )**2

    simpson_reference = simpson_errors[0] * (
        interval_counts[0]/interval_counts
    )**4

    gaussian_reference = gaussian_errors[0] * (
        interval_counts[0]/interval_counts
    )**4

    floor = 1e-16

    plt.figure(figsize=(10,7))

    plt.loglog(
        interval_counts,
        np.maximum(trapezoid_errors, floor),
        marker='o',
        label='Trapezoidal Absolute Error'
    )

    plt.loglog(
        interval_counts,
        np.maximum(simpson_errors, floor),
        marker='o',
        label='Simpson Absolute Error'
    )

    plt.loglog(
        interval_counts,
        np.maximum(gaussian_errors, floor),
        marker='o',
        label='Two-point Gaussian Absolute Error'
    )

    plt.loglog(
        interval_counts,
        np.maximum(trapezoid_reference, floor),
        linestyle='--',
        label='Trapezoidal O(N^-2)'
    )

    plt.loglog(
        interval_counts,
        np.maximum(simpson_reference, floor),
        linestyle='--',
        label='Simpson O(N^-4)'
    )

    plt.loglog(
        interval_counts,
        np.maximum(gaussian_reference, floor),
        linestyle='--',
        label='Gaussian O(N^-4)'
    )

    plt.xlabel("Number of Subintervals (N)")
    plt.ylabel("Absolute Error")
    plt.title("Numerical Quadrature Convergence")

    plt.grid(True, which="both")
    plt.legend()

    plt.show()


if __name__ == "__main__":

    data = pd.read_csv("datasets/Mercedes_Stock.csv")

   # Options to use other things, though it's traditional to use close data in these situations.
   # option  = input("Enter the pricing you would like to calculate with \n1. Open \n2. Close \n3.Adjusted Close \n4. High \n5. Low\n").lower() #User input for option type
   # if option == "1":
   #     prices = data["Open"].to_numpy()
   # elif option == "2":
   #     prices = data["Close"].to_numpy()
   # elif option == "3":
   #     prices = data["Adj Close"].to_numpy()
   # elif option == "4":
   #     prices = data["High"].to_numpy()
   # elif option == "5":
   #     prices = data["Low"].to_numpy()
   # else:
   #     raise ValueError("Invalid selection")

    prices = data["Close"].to_numpy() #use the close data, it is traditional for these types of sims

    SO = prices[-1]
    K = SO + 5
    R = 0.05
    T = 1.0

    # Monte Carlo sample count
    N = 10000000

    # Calculate historical volatility
    sigma = StockVolatility(prices)

    # Black-Scholes reference price
    VO = BlackScholes(SO, K, R, sigma, T)

    # Monte Carlo
    MC, SE, lower, upper = MonteCarlo(
        SO, K, R, sigma, T, N
    )

    # Numerical integration methods
    quadrature_N = 1000

    TR = Trapezoidal(
        SO, K, R, sigma, T, quadrature_N
    )

    SP = Simpson(
        SO, K, R, sigma, T, quadrature_N
    )

    G2 = Gaussian2Point(
        SO, K, R, sigma, T, quadrature_N
    )

    # Display results
    print("\n-------- Results --------")

    print(f"Historical Volatility: {sigma:.4f}")
    print(f"Black-Scholes Price: ${VO:.6f}")

    print("\nMonte Carlo:")
    print(f"Price: ${MC:.6f}")
    print(f"Standard Error: ${SE:.6f}")
    print(f"95% Confidence Interval: (${lower:.6f}, ${upper:.6f})")
    print(f"Absolute Difference: ${abs(VO-MC):.6f}")

    print("\nTrapezoidal Rule:")
    print(f"Price: ${TR:.6f}")
    print(f"Absolute Difference: ${abs(VO-TR):.6f}")

    print("\nSimpson's Rule:")
    print(f"Price: ${SP:.6f}")
    print(f"Absolute Difference: ${abs(VO-SP):.6f}")

    print("\nTwo-point Gaussian Quadrature:")
    print(f"Price: ${G2:.6f}")
    print(f"Absolute Difference: ${abs(VO-G2):.6f}")

    # Generate convergence plots
    MakeMonteCarloPlot(SO, K, R, sigma, T, VO)

    MakeQuadraturePlot(SO, K, R, sigma, T, VO)
