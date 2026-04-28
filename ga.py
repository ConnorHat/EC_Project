#######################
# Genetic Algorithm for Profile Optimization Problem
#######################

import random
import matplotlib.pyplot as plt
import time
import nn
import numpy as np


# Store portfolio data for each individual
class Portfolio_Data:
    def __init__(self, actual_portfolio, predicted_portfolio, test_date_range, history):
        self.actual_portfolio = actual_portfolio
        self.predicted_portfolio = predicted_portfolio
        self.test_date_range = test_date_range
        self.history = history
    
    def plot_portfolio_results(self):
        nn.plot_results(self.actual_portfolio, self.predicted_portfolio, self.test_date_range)

    def plot_mse_results(self):
        nn.plot_mse_history(self.history)

    def __str__(self):
        mse_history = self.history.history['loss']
        epochs = list(range(1, len(mse_history) + 1))
        mse_str = ", ".join(map(str, mse_history))
        epochs_str = ", ".join(map(str, epochs))
        return f"Actual Portfolio: {self.actual_portfolio}\n\nPredicted Portfolio: {self.predicted_portfolio}\n\nTest Date Range: {self.test_date_range}\n\nMSE History: {mse_str}\n\nEpochs: {epochs_str}"


# Generate an initial population
def generate_initial_population(pop_size, max_sequence_length, max_batch_size):
    population = []
    fitnesses = []
    portfolios = []
    for _ in range(pop_size):
        individual = (random.randint(1, max_sequence_length), random.randint(1, max_batch_size))
        population.append(individual)
        fitnesses.append(-1)
        portfolios.append(None)
    return population, fitnesses, portfolios


# Apply crossover
def do_crossover(population, fitnesses, portfolios, n, crossover_rate, odd):
    for _ in range(n):

        # Get parents
        parent1 = None
        if odd:
            parent1 = random.randint(0, n - 2)
        else:
            parent1 = random.randint(0, n - 1)
        parent2 = parent1
        while parent2 == parent1:
            if odd:
                parent2 = random.randint(0, n - 2)
            else:
                parent2 = random.randint(0, n - 1)
        print(f"Parents = {parent1} {parent2} | {n}")
        fitness1 = fitnesses[parent1]
        fitness2 = fitnesses[parent2]
        portfolio1 = portfolios[parent1]
        portfolio2 = portfolios[parent2]
        parent1 = population[parent1]
        parent2 = population[parent2]
        
        # See if we apply crossover, or just duplicate a parent
        rand = random.random()
        
        # Crossover!
        if rand < crossover_rate:
            child1 = (parent1[0], parent2[1])
            child2 = (parent2[0], parent1[1])
            population.append(child1)
            population.append(child2)
            fitnesses.append(-1)
            fitnesses.append(-1)
            portfolios.append(None)
            portfolios.append(None)
        
        # Duplicate
        else:
            population.append(parent1)
            population.append(parent2)
            fitnesses.append(fitness1)
            fitnesses.append(fitness2)
            portfolios.append(portfolio1)
            portfolios.append(portfolio2)

    return population, fitnesses, portfolios


# Apply Mutation
def do_mutation(population, fitnesses, portfolios, n, mutation_rate, max_sequence_length, max_batch_size):

    # Replace with a mutated population
    mutated_population = []
    mutated_fitnesses = []
    mutated_portfolios = []
    for i in range(n):
        parent = population[i]
        fitness = fitnesses[i]
        portfolio = portfolios[i]

        # Run a chance for each integer
        if random.random() < mutation_rate:
            parent = (random.randint(1, max_sequence_length), parent[1])
            fitness = -1
            portfolio = None
        if random.random() < mutation_rate:
            parent = (parent[0], random.randint(0, max_batch_size))
            fitness = -1
            portfolio = None
        mutated_population.append(parent)
        mutated_fitnesses.append(fitness)
        mutated_portfolios.append(portfolio)
        
    return mutated_population, mutated_fitnesses, mutated_portfolios


# Apply Selection
def do_selection(population, fitnesses, portfolios, n, half_n, elitism_number, tournament_size):
    
    # Store the new data sets
    selected_population = []
    selected_fitnesses = []
    selected_portfolios = []

    # Elitism
    combined_data = list(zip(population, fitnesses, portfolios))
    sorted_data = sorted(combined_data, key=lambda x: x[1], reverse=False)
    for individual, fitness, portfolio in sorted_data[:elitism_number]:
        selected_population.append(individual)
        selected_fitnesses.append(fitness)
        selected_portfolios.append(portfolio)
    num_counted = elitism_number
    
    # Tournament selection
    while num_counted < half_n:
        tournament = random.sample(range(n), tournament_size)
        tournament_fitnesses = [fitnesses[i] for i in tournament]
        best_index = tournament[tournament_fitnesses.index(min(tournament_fitnesses))]
        selected_population.append(population[best_index])
        selected_fitnesses.append(fitnesses[best_index])
        selected_portfolios.append(portfolios[best_index])
        num_counted += 1
    
    return selected_population, selected_fitnesses, selected_portfolios


# Get the fitness for every individual
def do_fitness(population, fitnesses, portfolios, n, scaled_data, scaler, date_range, train_ratio, epochs, r, g):
    new_fitnesses = []
    new_portfolios = []
    for i in range(n):

        # Already evaluated
        if fitnesses[i] != -1:
            new_fitnesses.append(fitnesses[i])
            new_portfolios.append(portfolios[i])
            continue

        # Evaluate (lengthy)
        print(f"Run = {r} ||| Generation = {g} ||| Iteration = {i}")
        fitness, actual_portfolio, predicted_portfolio, test_date_range, history = nn.main(scaled_data, scaler, date_range, population[i][0], train_ratio, population[i][1], epochs)
        new_fitnesses.append(fitness)
        new_portfolios.append(Portfolio_Data(actual_portfolio, predicted_portfolio, test_date_range, history))

    return new_fitnesses, new_portfolios


# Measure statistics for plotting purposes
def do_statistics(population, fitnesses, portfolio_data, n):
    
    # Iterate
    average = 0
    best = 0
    for i in range(n):
        if fitnesses[i] < fitnesses[best]:
            best = i
        average += fitnesses[i]
    average /= n

    # Return best individual, best fitness, average fitness
    return population[best], fitnesses[best], portfolio_data[best], average


# Wrapper Method
def main(pop_size, max_sequence_length, max_batch_size, crossover_rate, mutation_rate, elitism_number, tournament_size,
         num_generations, num_runs, tickers, start_date, end_date, epochs, train_ratio):
    start_time = time.time()

    # Initialize the ticker information
    scaled_data, scaler, date_range = nn.initialize(tickers, start_date, end_date)

    # Half population size
    half_pop_size = pop_size // 2

    # Statistics
    best_overall_individual = None
    best_overall_fitness = float('inf')
    best_overall_portfolio = None
    best_individual_each_run = []
    best_fitness_each_run = []
    best_portfolio_each_run = []
    average_best_fitness_each_gen = [0] * num_generations
    average_average_fitness_each_gen = [0] * num_generations

    # Standard deviation tracking
    average_std_dev_each_gen = [0] * num_generations

    # Flags
    odd = pop_size % 2 == 1

    # Iterate for number of runs
    for r in range(num_runs):

        # Generate initial population
        population, fitnesses, portfolios = generate_initial_population(pop_size, max_sequence_length, max_batch_size)
        best_run_individual = None
        best_run_fitness = 100000000
        best_run_portfolio = None
        
        # Loop for each generation
        for g in range(num_generations):

            # Evaluate the fitness of every individual that hasn't been evaluated
            fitnesses, portfolios = do_fitness(population, fitnesses, portfolios, pop_size, scaled_data, scaler,
                                               date_range, train_ratio, epochs, r, g)

            # Store for standard deviation info
            std_dev = np.std(fitnesses)
            average_std_dev_each_gen[g] += std_dev

            # Update statistics
            best_individual, best_fitness, best_portfolio, average_fitness = do_statistics(population, fitnesses,
                                                                                           portfolios, pop_size)
            average_best_fitness_each_gen[g] += best_fitness
            average_average_fitness_each_gen[g] += average_fitness
            if best_fitness < best_run_fitness:
                best_run_fitness = best_fitness
                best_run_individual = best_individual
                best_run_portfolio = best_portfolio

            # Apply selection
            population, fitnesses, portfolios = do_selection(population, fitnesses, portfolios, pop_size, half_pop_size,
                                                             elitism_number, tournament_size)

            # Apply crossover
            population, fitnesses, portfolios = do_crossover(population, fitnesses, portfolios, pop_size - half_pop_size
                                                             , crossover_rate, odd)

            # Apply mutation
            population, fitnesses, portfolios = do_mutation(population, fitnesses, portfolios, pop_size, mutation_rate,
                                                            max_sequence_length, max_batch_size)
            print(f"Population size! = {len(population)}")
        
        # One more fitness evaluation
        # fitnesses, portfolios = do_fitness(population, fitnesses, pop_size, scaled_data, scaler, date_range,
        #                                    train_ratio, epochs)

        # Update bests (only check here because of elitism)
        best_fitness_each_run.append(best_run_fitness)
        best_individual_each_run.append(best_run_individual)
        best_portfolio_each_run.append(best_run_portfolio)
        if best_run_fitness < best_overall_fitness:
            best_overall_fitness = best_run_fitness
            best_overall_individual = best_run_individual
            best_overall_portfolio = best_run_portfolio
    
    # Fix statistics
    for i in range(num_generations):
        average_best_fitness_each_gen[i] /= num_runs
        average_average_fitness_each_gen[i] /= num_runs
        average_std_dev_each_gen[i] /= num_runs

    # Print processing time
    end_time = time.time()
    hours, remainder = divmod(start_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    formatted_time = "{:02}:{:02}:{:02}".format(int(hours % 24), int(minutes), int(seconds))
    print(f"Start Time = {formatted_time}")
    hours, remainder = divmod(end_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    formatted_time = "{:02}:{:02}:{:02}".format(int(hours % 24), int(minutes), int(seconds))
    print(f"End Time = {formatted_time}")
    print(f"Difference (in seconds) = {end_time - start_time}")
    
    # Plots!
    generations = range(num_generations)

    # Plot average best fitness over generations
    plt.figure()
    plt.plot(generations, average_best_fitness_each_gen)
    plt.title('Average Best Fitness Over Generations')
    plt.xlabel('Generation')
    plt.ylabel('Average Best Fitness')
    plt.savefig('average_best_fitness_over_generations.png')
    plt.show()
    plt.close()

    # Plot average fitness over generations
    plt.figure()
    plt.plot(generations, average_average_fitness_each_gen)
    plt.title('Average Fitness Over Generations')
    plt.xlabel('Generation')
    plt.ylabel('Average Fitness')
    plt.savefig('average_fitness_over_generations.png')
    plt.show()
    plt.close()

    # Plot best fitness for each run
    plt.figure()
    plt.plot(range(num_runs), best_fitness_each_run)
    plt.title('Best Fitness for Each Run')
    plt.xlabel('Run')
    plt.ylabel('Best Fitness')
    plt.savefig('best_fitness_for_each_run.png')
    plt.show()
    plt.close()

    # Plot standard deviation over generations
    plt.figure()
    plt.plot(generations, average_std_dev_each_gen)
    plt.title('Average Standard Deviation (of Fitness) Over Generations')
    plt.xlabel('Run')
    plt.ylabel('Standard Deviation')
    plt.savefig('best_std_dev_over_generations.png')
    plt.show()
    plt.close()

    # Plot portfolios
    best_overall_portfolio.plot_portfolio_results()
    best_overall_portfolio.plot_mse_results()

    # Output file!
    with open("ga_statistics.txt", "w") as file:
        file.write("Best Overall Individual: {}\n".format(best_overall_individual))
        file.write("Best Overall Fitness: {}\n".format(best_overall_fitness))
        file.write("Best Individual Each Run: {}\n".format(best_individual_each_run))
        file.write("Best Fitness Each Run: {}\n".format(best_fitness_each_run))
        file.write("Average Best Fitness Each Generation: {}\n".format(average_best_fitness_each_gen))
        file.write("Average Average Fitness Each Generation: {}\n\n".format(average_average_fitness_each_gen))
        file.write(f"Best Portfolio Data: \n------------------------\n{str(best_overall_portfolio)}\n\n")


# MODIFY PARAMETERS HERE
if __name__ == "__main__":

    # GA Parameters
    pop_size = 70
    max_sequence_length = 365
    max_batch_size = 32
    crossover_rate = 0.7
    mutation_rate = 0.1
    elitism_number = 1
    tournament_size = 5
    num_generations = 25
    num_runs = 10

    # Portfolio Parameters
    epochs = 5
    train_ratio = 0.8
    start_date = '2015-01-01'
    end_date = '2023-04-09'

    # Ticker set 1
    # tickers = ["XOM", "CVX", "SLB", "HAL", "BKR",
    #            "COP", "EOG", "OXY", "MPC",
    #            "VLO", "NEE", "DUK", "D", "SO",
    #            "FSLR", "SPWR", "BP", "TTE", "KMI", ]

    # Ticker set 2
    tickers = ["TSLA", "NEE", "VWDRY", "SIEGY", "ENPH",
               "ASML", "ADBE", "CRM", "NVDA", "MSFT",
               "GOOGL", "AAPL", "PLD", "DHR", "ETN",
               "ISRG", "ADSK", "MMM", "CSCO", "HON",
               "SBUX", "UL", "JNJ", "PEP", "V"]

    # Ticker set 3
    # tickers = ["NVDA", "GOOGL", "AMZN", "AAPL", "MSFT",
    #            "TSLA", "META", "CRM", "ADBE", "NFLX",
    #            "ILMN"]

    # Ticker set 4
    # tickers = ["MSFT", "JNJ", "PG", "JPM", "XOM",
    #            "KO", "AMZN", "HD", "VZ", "INTC",
    #            "MCD", "BA", "DIS", "NKE", "GS",
    #            "PFE", "CAT", "CVX", "MMM", "V",
    #            "WMT", "GE", "T", "MRK", "AAPL"]

    # Ticker set 5
    # tickers = ["DE", "MOS", "ADM", "BG", "CF",
    #            "AGCO", "BHP", "RIO", "VALE",  "FCX",
    #            "NEM", "GOLD", "SCCO", "TECK", "WPM",
    #            "YARIY", "KGC", "GFI"]

    # GA Call!
    main(pop_size, max_sequence_length, max_batch_size, crossover_rate, mutation_rate, elitism_number, tournament_size,
         num_generations, num_runs, tickers, start_date, end_date, epochs, train_ratio)
