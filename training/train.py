# training/train.py
import numpy as np
import matplotlib.pyplot as plt
from environment.city_model import CityModel
from agents.rl_agent import QLearningAgent
import config

def train():
    model = CityModel(use_rl=True)
    episode_rewards = []
    epsilon_history = []

    for episode in range(config.EPISODES):
        # Exécuter un épisode
        for step in range(config.MAX_STEPS_PER_EPISODE):
            model.step()
            # Arrêt anticipé si tous les bacs sont vides et camions au dépôt ?
            # (optionnel)
        # Récupérer les récompenses totales de chaque camion
        total_reward = sum(t.episode_reward for t in model.trucks)
        episode_rewards.append(total_reward)
        # Enregistrer epsilon du premier agent (ils partagent souvent la même valeur)
        if model.trucks and isinstance(model.trucks[0].policy_agent, QLearningAgent):
            epsilon_history.append(model.trucks[0].policy_agent.epsilon)
        # Réinitialiser pour le prochain épisode
        model.reset()
        # Afficher progression
        if (episode+1) % config.EVALUATION_INTERVAL == 0:
            avg_reward = np.mean(episode_rewards[-config.EVALUATION_INTERVAL:])
            print(f"Episode {episode+1}/{config.EPISODES}, "
                  f"Reward moyen: {avg_reward:.2f}, "
                  f"Epsilon: {epsilon_history[-1]:.3f}")

    # Sauvegarder la Q‑table (optionnel)
    # Pour le moment, on ne sauvegarde pas.
    return episode_rewards, epsilon_history

def plot_rewards(rewards, epsilons):
    fig, ax1 = plt.subplots()
    color = 'tab:red'
    ax1.set_xlabel('Épisode')
    ax1.set_ylabel('Récompense totale', color=color)
    ax1.plot(rewards, color=color)
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Epsilon', color=color)
    ax2.plot(epsilons, color=color)
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("Courbe d'apprentissage")
    plt.savefig('learning_curve.png')
    plt.show(block=True) 

if __name__ == "__main__":
    rewards, eps = train()
    plot_rewards(rewards, eps)