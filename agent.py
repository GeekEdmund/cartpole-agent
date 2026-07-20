"""
Simple Q-Learning Agent for CartPole using PyTorch
"""
import torch
import torch.nn as nn
import numpy as np


class QNetwork(nn.Module):
    """Simple neural network for Q-value approximation"""
    
    def __init__(self, state_size, action_size, hidden_size=64):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        
    def forward(self, state):
        """Forward pass through the network"""
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class QLearningAgent:
    """Q-Learning agent with neural network function approximation"""
    
    def __init__(self, state_size, action_size, learning_rate=0.001, gamma=0.99):
        """
        Initialize the agent
        
        Args:
            state_size: Size of the state space
            action_size: Size of the action space
            learning_rate: Learning rate for the optimizer
            gamma: Discount factor for future rewards
        """
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Create network and optimizer
        self.q_network = QNetwork(state_size, action_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        
    def select_action(self, state, epsilon=0.1):
        """
        Select action using epsilon-greedy strategy
        
        Args:
            state: Current state
            epsilon: Exploration rate
            
        Returns:
            Action to take
        """
        if np.random.random() < epsilon:
            # Explore: random action
            return np.random.randint(self.action_size)
        else:
            # Exploit: best known action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax(dim=1).item()
    
    def train_step(self, state, action, reward, next_state, done):
        """
        Train the network on a single transition
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        # Convert to tensors
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        action_tensor = torch.LongTensor([action]).to(self.device)
        reward_tensor = torch.FloatTensor([reward]).to(self.device)
        
        # Predict Q-values for current state
        q_values = self.q_network(state_tensor)
        q_value = q_values.gather(1, action_tensor.unsqueeze(1))
        
        # Compute target Q-value
        with torch.no_grad():
            next_q_values = self.q_network(next_state_tensor)
            max_next_q = next_q_values.max(dim=1)[0]
            
            if done:
                target_q = reward_tensor
            else:
                target_q = reward_tensor + self.gamma * max_next_q
        
        # Compute loss and update
        loss = self.loss_fn(q_value.squeeze(), target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def save(self, filepath):
        """Save model to file"""
        torch.save(self.q_network.state_dict(), filepath)
    
    def load(self, filepath):
        """Load model from file"""
        self.q_network.load_state_dict(torch.load(filepath, map_location=self.device))
