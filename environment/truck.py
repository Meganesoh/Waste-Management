# environment/truck.py
from mesa import Agent
from environment.waste_bin import WasteBin
from agents.rl_agent import QLearningAgent
import config

class Truck(Agent):
    """Camion de collecte. Se déplace, vide les bacs, retourne au dépôt."""
    def __init__(self, unique_id, model, pos, policy_agent):
        super().__init__(unique_id, model)
        self.pos = pos
        self.capacity = config.TRUCK_CAPACITY
        self.load = 0                     # quantité actuelle de déchets
        self.policy_agent = policy_agent  # objet avec méthode choose_action()
        self.episode_reward = 0           # récompense cumulée sur l'épisode
        self.last_action = None
        self.last_state = None

    def step(self):
        """À chaque pas, le camion :
           1. Observe l'état
           2. Choisit une action
           3. Exécute l'action
           4. Reçoit une récompense (gérée par le modèle)
        """
        # 1. Construire l'état (observation)
        state = self.get_state()
        self.last_state = state

        # 2. Choisir l'action
        action = self.policy_agent.choose_action(state)
        self.last_action = action

        # 3. Exécuter l'action (déplacement, vidage, etc.)
        self.perform_action(action)

    def get_state(self):
        """Retourne une représentation discrète de l'état pour le RL.
           Ici, nous incluons :
           - position (x,y)
           - charge du camion (normalisée)
           - niveaux des bacs (sous forme d'une liste triée ou d'un résumé)
           Pour simplifier, nous utilisons une grille réduite : 
           on encode la position relative du bac le plus proche,
           et le niveau du bac le plus critique dans un certain rayon.
           Cette version est volontairement simple pour une Q-table.
        """
        # Position absolue (on discrétise si nécessaire)
        x, y = self.pos

        # Charge normalisée en 5 paliers
        load_bin = int((self.load / self.capacity) * 5)  # 0..5

        # Chercher les bacs dans un rayon de 2 cases
        neighbors = self.model.grid.get_neighbors(
            self.pos, moore=True, include_center=False, radius=2
        )
        bins = [obj for obj in neighbors if isinstance(obj, WasteBin)]

        if bins:
            # Bac le plus plein parmi les voisins
            max_fill = max(b.fill_level for b in bins)
            fill_bin = int((max_fill / config.BIN_CAPACITY) * 5)  # 0..5
        else:
            fill_bin = 0

        # Retourner un tuple (état discret)
        return (x, y, load_bin, fill_bin)

    def perform_action(self, action):
        """Exécute l'action choisie.
           Actions possibles (codées en entiers) :
           0 : Nord
           1 : Sud
           2 : Est
           3 : Ouest
           4 : Vider le bac (si présent)
           5 : Retourner au dépôt (trajet direct, vidage)
        """
        if action == 0:   # Nord
            new_pos = (self.pos[0], self.pos[1] - 1)
            self.move(new_pos)
        elif action == 1: # Sud
            new_pos = (self.pos[0], self.pos[1] + 1)
            self.move(new_pos)
        elif action == 2: # Est
            new_pos = (self.pos[0] + 1, self.pos[1])
            self.move(new_pos)
        elif action == 3: # Ouest
            new_pos = (self.pos[0] - 1, self.pos[1])
            self.move(new_pos)
        elif action == 4: # Vider
            self.empty_bin()
        elif action == 5: # Retour dépôt
            self.go_to_depot()

    def move(self, new_pos):
        """Déplace le camion si la case est dans la grille."""
        if self.model.grid.out_of_bounds(new_pos):
            # Mur – reste sur place, pénalité implicite via REWARD_STEP
            return
        self.model.grid.move_agent(self, new_pos)
        self.pos = new_pos

    def empty_bin(self):
        """Vide le bac situé sur la même case (s'il y en a un)."""
        cell_agents = self.model.grid.get_cell_list_contents(self.pos)
        bins = [obj for obj in cell_agents if isinstance(obj, WasteBin)]
        if bins:
            bin = bins[0]  # un seul bac par case (hypothèse)
            if bin.fill_level > 0:
                amount = bin.empty()
                self.load += amount
                # Récompense immédiate (le modèle l'ajoutera)
                self.model.add_reward(self, config.REWARD_BIN_EMPTIED)
                # Si le camion est plein, il retournera automatiquement plus tard
                if self.load >= self.capacity:
                    # Option : forcer le retour au dépôt ?
                    pass
        else:
            # Pénalité pour avoir essayé de vider sans bac
            self.model.add_reward(self, -2)

    def go_to_depot(self):
        """Retourne immédiatement au dépôt et vide la charge."""
        # Se téléporter au dépôt (simplification)
        self.model.grid.move_agent(self, config.DEPOT_POS)
        self.pos = config.DEPOT_POS
        # Vider le camion
        self.load = 0
        # Récompense (coût du trajet)
        self.model.add_reward(self, config.REWARD_FULL_TRIP)

    def receive_reward(self, reward):
        """Ajoute la récompense à la mémoire de l'agent et à l'épisode."""
        self.episode_reward += reward
        # On peut aussi stocker la transition (état, action, récompense, état suivant)
        # Cela sera fait par le modèle ou par l'agent RL
    
    # environment/truck.py (extrait modifié)

    def step(self):
        # État avant action
        state = self.get_state()
        self.last_state = state

        # Choisir action
        if isinstance(self.policy_agent, QLearningAgent):
            action = self.policy_agent.choose_action(state)
        else:  # heuristique
            action = self.policy_agent.choose_action(self)
        self.last_action = action

        # Exécuter
        self.perform_action(action)

        # État après action
        next_state = self.get_state()
        self.next_state = next_state

    def receive_reward(self, reward):
        # Cette méthode peut être appelée par le modèle pour ajouter une récompense
        self.episode_reward += reward