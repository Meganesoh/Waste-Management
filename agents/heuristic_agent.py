# agents/heuristic_agent.py
import numpy as np
from environment.waste_bin import WasteBin
import config

class HeuristicAgent:
    """Politique gloutonne : toujours aller vers le bac le plus proche
       (ou le plus urgent) et vider dès que possible."""
    def __init__(self):
        self.name = "Greedy"

    def choose_action(self, state):
        # On a besoin d'accéder au modèle et à la position réelle
        # Cette méthode sera appelée depuis le camion, qui a accès à self.model
        # Pour simplifier, nous passons par le camion pour obtenir les infos.
        # Ici, on reçoit l'état mais on va plutôt utiliser les attributs du camion.
        # Donc cette implémentation dépend du camion – on peut laisser le camion
        # interroger son environnement et décider.
        # Solution : dans truck.py, si on utilise l'agent heuristique,
        # on peut directement appeler une méthode de décision qui utilise self.model.
        # Nous allons plutôt définir une fonction de décision qui prend le camion en argument.
        pass

# Pour une meilleure intégration, nous créons une classe qui sera appelée
# avec l'objet camion et retourne une action.
class GreedyPolicy:
    def choose_action(self, truck):
        # 1. Si le camion est sur un bac non vide -> vider
        cell_agents = truck.model.grid.get_cell_list_contents(truck.pos)
        bins = [obj for obj in cell_agents if isinstance(obj, WasteBin)]
        if bins and bins[0].fill_level > 0:
            return 4  # action 'Vider'

        # 2. Si le camion est plein -> retour au dépôt
        if truck.load >= truck.capacity:
            return 5  # retour dépôt

        # 3. Sinon, trouver le bac le plus proche (distance de Manhattan)
        #    parmi les bacs non vides.
        all_bins = truck.model.bins  # liste des bacs (stockée dans le modèle)
        non_empty_bins = [b for b in all_bins if b.fill_level > 0]
        if non_empty_bins:
            target_bin = min(non_empty_bins,
                             key=lambda b: abs(b.pos[0]-truck.pos[0]) + abs(b.pos[1]-truck.pos[1]))
            # Déterminer la direction pour se rapprocher
            dx = target_bin.pos[0] - truck.pos[0]
            dy = target_bin.pos[1] - truck.pos[1]
            if abs(dx) > abs(dy):
                return 2 if dx > 0 else 3  # Est / Ouest
            else:
                return 1 if dy > 0 else 0  # Sud / Nord
        else:
            # Aucun bac à vider : aller au dépôt ou errer
            return 5