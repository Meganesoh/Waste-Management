# environment/city_model.py
from mesa import Model
from mesa.time import RandomActivation
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector
import config
from environment.waste_bin import WasteBin
from environment.truck import Truck
from agents.rl_agent import QLearningAgent
from agents.heuristic_agent import GreedyPolicy

class CityModel(Model):
    """Modèle de la ville pour la simulation de collecte des déchets."""
    def __init__(self, use_rl=True):
        super().__init__()
        self.grid = MultiGrid(config.GRID_WIDTH, config.GRID_HEIGHT, torus=False)
        self.schedule = RandomActivation(self)

        # Création des bacs
        self.bins = []
        # Placement aléatoire (éviter le dépôt)
        for i in range(config.NUM_BINS):
            while True:
                x = self.random.randrange(config.GRID_WIDTH)
                y = self.random.randrange(config.GRID_HEIGHT)
                if (x, y) != config.DEPOT_POS:
                    break
            bin_agent = WasteBin(i, self, (x, y))
            self.grid.place_agent(bin_agent, (x, y))
            self.schedule.add(bin_agent)
            self.bins.append(bin_agent)

        # Création des camions
        self.trucks = []
        for j in range(config.NUM_TRUCKS):
            truck_id = config.NUM_BINS + j
            # Politique : RL ou heuristique
            if use_rl:
                policy = QLearningAgent(action_space_size=6)
            else:
                policy = GreedyPolicy()
            truck = Truck(truck_id, self, config.DEPOT_POS, policy)
            self.grid.place_agent(truck, config.DEPOT_POS)
            self.schedule.add(truck)
            self.trucks.append(truck)

        self.current_step = 0
        self.episode_rewards = []  # pour stocker les récompenses cumulées par épisode
        
        self.datacollector = DataCollector(
            model_reporters={"Récompense totale": lambda m: sum(t.episode_reward for t in m.trucks)},
            agent_reporters={}
        )

    def step(self):
        """Avance d'un pas dans la simulation."""
        # 1. Les camions agissent (ils ont déjà accès à leur politique)
        self.schedule.step()
        self.datacollector.collect(self)

        # 2. Mise à jour du niveau des bacs
        for bin in self.bins:
            bin.fill()

        # 3. Gestion des récompenses pour chaque camion
        for truck in self.trucks:
            # Ajouter la récompense de pas de temps
            self.add_reward(truck, config.REWARD_STEP)
            # Vérifier les débordements (pénalité par bac débordé)
            for bin in self.bins:
                if bin.overflowed:
                    self.add_reward(truck, config.REWARD_OVERFLOW)  # on pénalise tous les camions ?
            # Apprentissage si RL
            if isinstance(truck.policy_agent, QLearningAgent):
                self.learn(truck)

        self.current_step += 1

    def add_reward(self, truck, reward):
        """Ajoute une récompense au camion et la stocke pour l'apprentissage."""
        truck.episode_reward += reward
        # Optionnel : stocker la transition immédiate si besoin
        if isinstance(truck.policy_agent, QLearningAgent):
            # Nous allons gérer l'apprentissage après chaque action via la méthode learn()
            pass

    def learn(self, truck):
        """Effectue une étape d'apprentissage pour le camion RL."""
        # Récupérer la dernière transition (état, action, récompense, état suivant)
        # Pour cela, il faudrait que le camion stocke l'état avant l'action et après.
        # Actuellement, nous n'avons pas stocké next_state.
        # Nous allons modifier Truck.step() pour stocker (state, action, reward, next_state).
        # Pour l'instant, nous utilisons une version simplifiée :
        # Nous apprenons immédiatement avec la récompense reçue et l'état actuel comme next_state.
        # Ce n'est pas parfait mais fonctionne.
        if truck.last_state is not None and truck.last_action is not None:
            next_state = truck.get_state()
            truck.policy_agent.learn(truck.last_state, truck.last_action,
                                     truck.episode_reward, next_state, done=False)

    def reset(self):
        """Réinitialise la simulation pour un nouvel épisode."""
        # Réinitialiser les bacs
        for bin in self.bins:
            bin.fill_level = 0
            bin.overflowed = False
            bin.critical = False
        # Réinitialiser les camions
        for truck in self.trucks:
            # Repositionner au dépôt
            self.grid.move_agent(truck, config.DEPOT_POS)
            truck.pos = config.DEPOT_POS
            truck.load = 0
            truck.episode_reward = 0
            truck.last_state = None
            truck.last_action = None
            # Décroître l'epsilon pour les agents RL
            if isinstance(truck.policy_agent, QLearningAgent):
                truck.policy_agent.decay_epsilon()
        self.current_step = 0