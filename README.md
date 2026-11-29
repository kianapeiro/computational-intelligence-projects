# Computational Intelligence — Course Projects

Three projects from the *Computational Intelligence* course at **Amirkabir University of Technology** (Computer Engineering, Spring 1404 ≈ 2025–26).

## Project 1 — `mytorch`: a mini deep-learning framework from scratch

`project1/mytorch/` implements the core building blocks of a neural-network framework in pure NumPy:

- `tensor.py` — tensor abstraction
- `layer/` — fully-connected and other layers
- `activation/` — activation functions
- `loss/` — loss functions
- `optimizer/` — gradient-descent based optimizers
- `model.py` — model container (forward/backward orchestration)

Applied to binary classification on the **Wisconsin Breast Cancer (WDBC)** dataset (`wdbc.data`) in `task1.ipynb` / `notebooks/`.

## Project 2 — CNN for facial expression recognition (FER2013)

`project2/mytorch/` extends the framework with convolutional components:

- `cnn_model.py`, `layer/` — convolution & pooling layers
- `data_loader.py` — FER2013 data pipeline
- `initializer.py`, `flatten.py` — weight initialization and flatten layer

The notebooks in `project2/notebooks/` train and improve a CNN for the **FER2013** facial-expression dataset. The dataset is not included — download it from [Kaggle: fer2013](https://www.kaggle.com/datasets/msambare/fer2013) and place the CSV files next to the notebooks.

## Project 3 — Evolutionary Tetris agent

`project3/tetris_evolution/` evolves Tetris-playing agents with a **genetic algorithm**:

- `run_evolution.py` — GA loop (population, selection, crossover, mutation)
- `evolution/` — evolution machinery
- `tetris/` — Tetris environment and heuristics
- `visualize_agent.py` — replay a learned agent
- `results/` — best weight vectors (`best_agent.txt`) and fitness-evolution curves

## 📊 Results

**GA Tetris agent** — fitness evolution across generations (runs 1–3, run 1 shown; ):

![GA Tetris fitness evolution](project3/results/1.fitness_evolution.png)

## Homeworks

The course's written homework assignments (HW1–3) with the official solutions, in addition to the three projects.