"""
Evaluation script for trained CartPole agent
"""
import gymnasium as gym
import numpy as np
from agent import QLearningAgent


def evaluate(model_path="models/cartpole_agent.pth", episodes=10, render=False):
    """
    Evaluate the trained agent
    
    Args:
        model_path: Path to saved model
        episodes: Number of evaluation episodes
        render: Whether to render the environment
    """
    # Create environment
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    # Create and load agent
    agent = QLearningAgent(state_size, action_size)
    agent.load(model_path)
    
    episode_rewards = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        while True:
            # Use greedy policy (no exploration)
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            
            if render:
                env.render()
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}/{episodes}, Reward: {episode_reward:.0f}")
    
    print(f"\nEvaluation complete!")
    print(f"Average reward: {np.mean(episode_rewards):.2f}")
    print(f"Max reward: {np.max(episode_rewards):.0f}")
    print(f"Min reward: {np.min(episode_rewards):.0f}")
    
    env.close()


if __name__ == "__main__":
    evaluate(render=True)
