# visualization/visualizer.py
from mesa.visualization import CanvasGrid, ChartModule, ModularServer
from mesa.visualization import Checkbox
from environment.city_model import CityModel
from environment.waste_bin import WasteBin
from environment.truck import Truck
import config
import os

def agent_portrayal(agent):
    if isinstance(agent, WasteBin):
        # Emoji différent selon le niveau
        if agent.fill_level < 30:
            emoji = "🗑️"
        elif agent.fill_level < 70:
            emoji = "⚠️"
        else:
            emoji = "🚨"
            
        color = "#28a745" if agent.fill_level < 50 else "#ffc107" if agent.fill_level < 80 else "#dc3545"
            
        return {
            "Shape": "rect",
            "Filled": "true",
            "Layer": 1,
            "w": 0.9,
            "h": 0.9,
            "Color": color,
            "text": f"{emoji} {agent.fill_level}",
            "text_color": "white"
        }
        
    elif isinstance(agent, Truck):
        # Emoji différent selon la charge
        emoji = "🚛" if agent.load < 80 else "🚨"
        
        return {
            "Shape": "rect",
            "Filled": "true",
            "Layer": 2,
            "w": 0.9,
            "h": 0.9,
            "Color": "#007bff",
            "text": f"{emoji} {agent.load}",
            "text_color": "white"
        }
    
    return {}

# Grille
grid = CanvasGrid(agent_portrayal, config.GRID_WIDTH, config.GRID_HEIGHT, 500, 500)

# 📊 Graphique – la donnée doit correspondre au nom utilisé dans le DataCollector
chart = ChartModule(
    [{"Label": "Récompense totale", "Color": "blue"}],
    data_collector_name="datacollector"
)

# Paramètre
model_params = {
    "use_rl": Checkbox("Apprentissage RL", value=True)
}

# Serveur avec grille + graphique
server = ModularServer(
    CityModel,
    [grid, chart],
    "Gestion des déchets urbains - Système multi-agents",
    model_params
)

if __name__ == "__main__":
    server.launch()