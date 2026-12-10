from gui import App
from model import lemodel

def main():
    # Etant donner que je ne sais pas trop comment le model va fonctionner pour le moment je vais créer des méthode 'virtuel' qu'il faudra implementer pour que l'ui fonctionne bien
    # On passe la CLASSE (sans parenthèses), c'est le thread du modèle, dans App, qui se charge de l'instancier.
    App(lemodel).mainloop()


if __name__ == "__main__":
    main()
