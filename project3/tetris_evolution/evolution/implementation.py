"""
Implement the algorithm.py file here.
"""
from evolution.algorithm import (
    TournamentSelection,
    RouletteWheelSelection,
    SinglePointCrossover,
    UniformCrossover,
    RandomMutation,
    GeneticAlgorithm
)
from tetris.constants import SHAPES, COLS, SHAPE_SEQUENCE
from tetris.agent import Agent
import random
import sys
import os
from typing import List, Tuple

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')))


class CompletedTournamentSelection(TournamentSelection):
    def select(self, population: List[Agent], fitnesses: List[int]) -> List[Agent]:
        """
        Implement tournament selection.

        1. Randomly select tournament_size individuals from the population
        2. Choose the one with the highest fitness
        3. Repeat until you have selected the same number as the original population
        """
        selected = []

        """ TODO: Student implementation """

        return selected


class CompletedRouletteWheelSelection(RouletteWheelSelection):
    def select(self, population: List[Agent], fitnesses: List[int]) -> List[Agent]:
        """
        Implement roulette wheel selection.

        1. Calculate the sum of all fitness values
        2. Select individuals with probability proportional to their fitness
        3. Repeat until you have selected the same number as the original population
        """
        selected = []

        """ TODO: Student implementation """

        return selected


class CompletedSinglePointCrossover(SinglePointCrossover):
    def crossover(self, parent1: Agent, parent2: Agent) -> Tuple[Agent, Agent]:
        """
        Implement single point crossover.

        1. Choose a random crossover point
        2. Create two children by swapping parts of the parents' placements
        3. Return the two new agents
        """

        child1 = Agent()
        child2 = Agent()

        """ TODO: Student implementation """

        return child1, child2


class CompletedUniformCrossover(UniformCrossover):
    def crossover(self, parent1: Agent, parent2: Agent) -> Tuple[Agent, Agent]:
        """
        Implement uniform crossover.

        1. For each position in the genome, swap the genes with probability swap_probability
        2. Create two children with the resulting genomes
        3. Return the two new agents
        """
        if len(parent1.placements) != len(parent2.placements):
            raise ValueError("Parents must have the same genome length")

        child1 = Agent()
        child2 = Agent()

        """ TODO: Student implementation """

        return child1, child2


class CompletedRandomMutation(RandomMutation):
    def mutate(self, agent: Agent) -> Agent:
        """
        Implement random mutation.

        1. For each placement in the agent's genome:
           a. With probability mutation_rate, replace it with a random valid placement
           b. Otherwise, keep it unchanged
        2. Return a new agent with the mutated genome
        """
        mutated = Agent()

        """ TODO: Student implementation """

        return mutated


class CompletedGeneticAlgorithm(GeneticAlgorithm):
    def run_generation(self) -> Tuple[Agent, int]:
        """
        Run one generation of the genetic algorithm.

        1. Evaluate the fitness of the population
        2. Select parents using the selection operator
        3. Create offspring using crossover and mutation
        4. Apply elitism (keep the best individuals)
        5. Replace the old population with the new one
        6. Return the best agent and its fitness
        """
        best_agent = Agent()
        best_fitness = 0

        """ TODO: Student implementation """

        return best_agent, best_fitness
