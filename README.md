# CartPole Agent - Reinforcement Learning Project

A simple yet complete reinforcement learning project implementing Q-Learning with neural networks to solve the CartPole-v1 environment from OpenAI Gym.

## Project Structure

```
cartpole-agent/
├── agent.py          # Q-Learning agent with PyTorch neural network
├── train.py          # Training script
├── evaluate.py       # Evaluation script
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## Overview

This project demonstrates:
- **Q-Learning Algorithm**: Uses neural networks for function approximation
- **Epsilon-Greedy Strategy**: Balances exploration and exploitation
- **PyTorch Implementation**: Clean, educational neural network code
- **CartPole Environment**: Classic control task from Gymnasium

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train the agent on the CartPole environment:

```bash
python train.py
```

This will:
- Train for 500 episodes
- Save the trained model to `models/cartpole_agent.pth`
- Print progress every 50 episodes

### Evaluation

Evaluate the trained agent:

```bash
python evaluate.py
```

This will:
- Load the trained model
- Run 10 evaluation episodes
- Display rewards and statistics

## How It Works

### The Agent

The `QLearningAgent` uses a simple neural network with 2 hidden layers to approximate Q-values. The network learns to predict the expected reward for each action in a given state.

### The Network

```
State (4 inputs) 
    ↓
Dense Layer (64 units, ReLU)
    ↓
Dense Layer (64 units, ReLU)
    ↓
Output Layer (2 units, Q-values for each action)
```

### Training Loop

1. Environment resets to initial state
2. Agent selects action using epsilon-greedy strategy
3. Environment executes action and returns reward + next state
4. Agent trains on the transition using MSE loss
5. Process repeats until episode ends
6. Epsilon (exploration rate) decays over time

## Results

After training:
- The agent should achieve an average reward of 400+ out of 500 maximum
- The network learns to balance the pole by exploring and exploiting learned behaviors

## Customization

You can adjust hyperparameters in `train.py`:
- `episodes`: Number of training episodes (default: 500)
- `max_steps`: Max steps per episode (default: 500)
- `epsilon_start`: Initial exploration rate (default: 1.0)
- `epsilon_decay`: How fast epsilon decreases (default: 0.995)
- `learning_rate`: Neural network learning rate (default: 0.001)
- `gamma`: Discount factor for rewards (default: 0.99)

## Dependencies

- **torch**: Deep learning framework
- **gymnasium**: Environment for testing RL agents
- **numpy**: Numerical computing

## License

MIT License - Feel free to use and modify!

## Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Train the agent: `python train.py`
3. Evaluate results: `python evaluate.py`

Happy learning! 🚀
