import gc
import customtkinter as ctk
import threading
import queue
import keras
from PIL import Image, ImageOps

from .toolbar import Toolbar
from .image_panel import ImagePanel
from .result_panel import ResultPanel

class App(ctk.CTk):
    def __init__(self, models, title = "Reconnaissance de panneaux"):
        super().__init__()
        self.title(title)
        self.geometry("1100x650")
        self.minsize(800, 500)

        self.__models = models
        self.__model_ready = False

        # Deux files thread-safe pour communiquer avec le thread du modèle
        self.__requests = queue.Queue()  # UI -> worker : envoi les images à analyser
        self.__results = queue.Queue()   # worker -> UI : récupere les résultats
        self.__worker = threading.Thread(target=self._model_loop, daemon=True)
        # Pour le moment le model est unique et charger au démarage de l'APP, si on veut plus tard gérer plusieurs model faudra charger sur demande
        self.__worker.start()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._check_results)

        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)

        names = list(models.keys())
        self.toolbar = Toolbar(self, on_open=self._open_image, on_analyze=self._analyze, model_names=names, on_model_change=self._load_model)
        self.toolbar.grid(row=0, column=0, columnspan=2, sticky="ew")

        self.image_panel = ImagePanel(self)
        self.image_panel.grid(row=1, column=0, sticky="nsew", padx=(10, 5), pady=10)

        self.result_panel = ResultPanel(self)
        self.result_panel.grid(row=1, column=1, sticky="nsew", padx=(5, 10), pady=10)

    # Thread du modèle (ne JAMAIS toucher aux widgets ici)
    def _model_loop(self):
        model = None
        while True:
            request = self.__requests.get()  # bloquant
            if request is None:
                break
            kind, data = request

            if kind == "load":
                model = None
                keras.backend.clear_session()
                gc.collect()
                try:
                    model = data()
                except Exception as e:
                    self.__results.put(("load_error", e))
                    continue
                self.__results.put(("ready", None))

            elif kind == "predict":
                try:
                    self.__results.put(("ok", model.predict(data)))
                except Exception as e:
                    self.__results.put(("error", e))

    #  Thread principal de Tkinter
    def _load_model(self, name):
        self.__model_ready = False
        self.toolbar.set_analyze_enabled(False)
        self.toolbar.set_model_menu_enabled(False)
        self.toolbar.set_status(f"Chargement de {name}...")
        self.result_panel.clear()
        self.__requests.put(("load", self.__models[name]))

    def _open_image(self):
        path = ctk.filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.ppm"), ("Tous les fichiers", "*.*")],
        )
        if not path:
            return

        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print("Impossible d'ouvrir l'image :", e)
            return

        self.image_panel.set_image(image)
        if self.__model_ready :
            self.toolbar.set_analyze_enabled(True)
        self.result_panel.clear()

    def _analyze(self):
        image = self.image_panel.get_image()
        if image is None or not self.__model_ready:
            return
        self.toolbar.set_analyze_enabled(False)
        self.toolbar.set_model_menu_enabled(False)
        self.__requests.put(("predict", image.copy()))

    def _check_results(self):
        while True:
            try:
                kind, data = self.__results.get_nowait()
            except queue.Empty:
                break
            if kind == "ready":
                self._on_model_ready()
            elif kind == "ok":
                self._on_result(data)
            elif kind == "error":
                self._on_error(data)
            elif kind == "load_error":
                self._on_load_error(data)
        self.after(50, self._check_results)

    def _on_model_ready(self):
        self.__model_ready = True
        self.toolbar.set_model_menu_enabled(True)
        self.toolbar.set_status("Modèle prêt")
        if self.image_panel.get_image() is not None:
            self.toolbar.set_analyze_enabled(True)

    def _on_result(self, result):
        image, probas = result
        self.image_panel.set_image(image)
        self.result_panel.render(probas)
        self.toolbar.set_model_menu_enabled(True)

    def _on_error(self, error):
        print("Erreur pendant l'analyse :", error)
        self.toolbar.set_model_menu_enabled(True)
        self.toolbar.set_analyze_enabled(True)

    def _on_load_error(self, error):
        print("Impossible de charger le modèle :", error)
        self.toolbar.set_model_menu_enabled(True)
        self.toolbar.set_status("Échec du chargement")

    def _on_close(self):
        self.__requests.put(None)  # demande au worker de s'arrêter
        self.destroy()
