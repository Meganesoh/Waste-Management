# environment/waste_bin.py
from mesa import Agent
import config

class WasteBin(Agent):
    """Bac à déchets positionné sur une case de la grille."""
    def __init__(self, unique_id, model, pos):
        super().__init__(unique_id, model)
        self.pos = pos
        self.capacity = config.BIN_CAPACITY
        self.fill_level = 0   # niveau initial
        self.overflowed = False   # indicateur de débordement (pour pénalité)
        self.critical = False     # seuil critique atteint

    def fill(self):
        """Augmente le niveau de déchets (appelé à chaque pas)."""
        if self.fill_level < self.capacity:
            self.fill_level += config.BIN_FILL_RATE
            # Ne pas dépasser la capacité
            if self.fill_level > self.capacity:
                self.fill_level = self.capacity
        # Détection du débordement (pour la récompense)
        if self.fill_level >= self.capacity:
            if not self.overflowed:
                self.overflowed = True
                # Optionnel : notifier le modèle pour pénalité
        else:
            self.overflowed = False

        self.critical = (self.fill_level >= config.BIN_CRITICAL_THRESHOLD)

    def empty(self):
        """Vider le bac (appelé par un camion)."""
        emptied_amount = self.fill_level
        self.fill_level = 0
        self.overflowed = False
        self.critical = False
        return emptied_amount

    def step(self):
        """Appelé par le scheduler – on pourrait laisser vide car le modèle
        gère le remplissage de manière synchronisée."""
        pass