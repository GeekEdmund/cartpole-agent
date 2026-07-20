"""
Training script for CartPole agent
"""
import gymnasium as gym
import numpy as np
from agent import QLearningAgent
import os


def train(episodes=500, max_steps=500, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
    """
    Train the agent on CartPole environment
    
    Args:
        episodes: Number of training episodes
        max_steps: Maximum steps per episode
        epsilon_start: Initial exploration rate
        epsilon_end: Final exploration rate
        epsilon_decay: Decay rate for epsilon
    """
    # Create environment
    env = gym.make("CartPole-v1")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    # Create agent
    agent = QLearningAgent(state_size, action_size)
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # Training loop
    episode_rewards = []
    epsilon = epsilon_start
    
    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            # Select and perform action
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Train agent
            loss = agent.train_step(state, action, reward, next_state, done)
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        episode_rewards.append(episode_reward)
        
        # Print progress
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode + 1}/{episodes}, Avg Reward: {avg_reward:.2f}, Epsilon: {epsilon:.3f}")
    
    # Save trained model
    agent.save("models/cartpole_agent.pth")
    print(f"\nTraining complete! Model saved to models/cartpole_agent.pth")
    print(f"Final average reward (last 50 episodes): {np.mean(episode_rewards[-50:]):.2f}")
    
    env.close()
    return agent


if __name__ == "__main__":
    train()
