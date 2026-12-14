import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd

def BlackScholes(SO, K, R, sigma, T):
    #Calculate d1
    d1 = (np.log(SO/K) + (R + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))

    #Calculate d2
    d2 = d1 - sigma*np.sqrt(T)

    #Calculate call option price
    C = SO*norm.cdf(d1) - K*np.exp(-R*T)*norm.cdf(d2)

    return C

def S_TClosedForm(SO, R, sigma, T, Z):
    #Let the close form be expressed as ST = S_0 * e^(A + B)
    #(r - 1/2(sigma^2)) * T = A
    A = (R - ((1/2)*(sigma**2))) * T

    #sigma * sqrt(T) * Z = B
    B = sigma * math.sqrt(T) * Z

    #e ^ (A+B)
    eAB = np.exp((A + B))

    #S_0 * e^(a+b)
    return ((SO * eAB))

def MonteCarlo(SO, K, R, sigma, T, N):
    #Vectorized Monte Calro by initializing Z as a numpy array of random variables where Z ~ N(0,1)
    Z = np.random.normal(0, 1, N)

    ST = S_TClosedForm(SO, R, sigma, T, Z)

    payoff = np.maximum(ST - K, 0)
    discounted_payoff = np.exp(-R*T) * payoff
    price = np.mean(discounted_payoff)

    standard_error = np.std(discounted_payoff, ddof=1) / np.sqrt(N)
    lower = price - (1.96 * standard_error)
    upper = price + (1.96 * standard_error)

    return price, standard_error, lower, upper


def StockVolatility(prices):
    #R_t = ln(S_t/S_t-1)

    Rt = np.log(prices[1:] / prices[:-1])

    #sigma = std(R_t) * sqrt(252)
    sigma = np.std(Rt, ddof=1) * np.sqrt(252)

    return sigma


def MakePlots(SO, K, R, sigma, T, VO):

    #Different numbers of Monte Carlo samples
    simulation_counts = np.array([100, 300, 1000, 3000, 10000, 30000, 100000, 1000000, 10000000])

    #Number of independent Monte Carlo runs per sample size
    replications = 30

    rmse_values = []

    #Repeat Monte Carlo simulations for every N
    for N in simulation_counts:

        squared_errors = []

        for i in range(replications):

            MC, SE, lower, upper = MonteCarlo(SO, K, R, sigma, T, N)

            #Difference between Monte Carlo and Black-Scholes
            error = MC - VO

            squared_errors.append(error**2)

        #Calculate RMSE for this sample size
        rmse = np.sqrt(np.mean(squared_errors))
        rmse_values.append(rmse)

    #Estimate convergence rate using log-log regression
    slope, intercept = np.polyfit(
        np.log(simulation_counts),
        np.log(rmse_values),
        1
    )

    #Reference line with theoretical O(N^-1/2) convergence
    reference_line = rmse_values[0] * np.sqrt(
        simulation_counts[0] / simulation_counts
    )

    #Plot
    plt.figure(figsize=(9, 6))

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

    print(f"Estimated convergence rate: O(N^{slope:.3f})")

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

    print(len(prices))

    SO = prices[-1] # use most recent price
    K = SO + 2 # strike price is stock price + 2 euro
    R = 0.05 #arbitrary risk free rate
    sigma = 0 #calculated using stock volatility
    T = 1 #one year strike 
    N = 10000000 #number of monte carlo simulations (for the print)

    #Calculate Volatility
    sigma = StockVolatility(prices)

    #Black-Scholes
    VO = BlackScholes(SO, K, R, sigma, T)

    #Monte Carlo
    MC, SE, lower, upper = MonteCarlo(SO, K, R, sigma, T, N)

    #Display results
    print("\n--------    Results    --------")
    print(f"Historical Volatility: {sigma:.4f}")
    print(f"Black-Scholes Price: ${VO:.4f}")
    print(f"Monte Carlo Price: ${MC:.4f}")
    print(f"Standard Error: {SE:.4f}")
    print(f"95% Confidence Interval: (${lower:.4f}, ${upper:.4f})")
    print(f"Absolute Difference: ${abs(VO - MC):.4f}")

    #Generate Monte Carlo convergence plot
    MakePlots(SO, K, R, sigma, T, VO)