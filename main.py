# main.py
import sys
from training.train import train
from visualization.visualizer import server

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    else:
        # Lancer le serveur de visualisation
        server.launch()