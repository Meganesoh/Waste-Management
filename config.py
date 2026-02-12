# config.py
# Paramètres de la simulation et de l'apprentissage

# Taille de la grille
GRID_WIDTH = 10
GRID_HEIGHT = 10

# Dépôt (décharge) – position fixe
DEPOT_POS = (0, 0)

# Nombre d'agents
NUM_TRUCKS = 5
NUM_BINS = 15

# Caractéristiques des bacs
BIN_CAPACITY = 100          # Capacité maximale (unités)
BIN_FILL_RATE = 1          # Unités ajoutées à chaque pas de temps
BIN_CRITICAL_THRESHOLD = 80 # Seuil de criticité (pour info)

# Caractéristiques des camions
TRUCK_CAPACITY = 300        # Capacité de charge
TRUCK_SPEED = 1             # Cases par pas (1 = déplacement orthogonal)

# Paramètres d'apprentissage
USE_RL = True               # Si False, utilise l'heuristique
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
EXPLORATION_RATE = 0.3      # Epsilon-greedy
EXPLORATION_DECAY = 0.995   # Décroissance de l'exploration
MIN_EXPLORATION_RATE = 0.01

# Récompenses
REWARD_BIN_EMPTIED = 20     # Bac vidé
REWARD_STEP = -1            # Par pas de temps (coût du temps)
REWARD_OVERFLOW = -100      # Bac débordé
REWARD_FULL_TRIP = -5       # Trajet retour décharge (pénalité légère)

# Paramètres d'entraînement
EPISODES = 500
MAX_STEPS_PER_EPISODE = 200
EVALUATION_INTERVAL = 20    # Évaluer tous les N épisodes