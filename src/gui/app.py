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
        self.__needs_box = False
        self.__busy = False
        self.__original = None
        self.__showing_result = False 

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

        self.image_panel = ImagePanel(self, on_selection_change=self._on_selection_change)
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
                image, box = data
                try:
                    if box is None:
                        result = model.predict(image)
                    else:
                        result = model.predict(image, box)
                    self.__results.put(("ok", result))
                except Exception as e:
                    self.__results.put(("error", e))

    #  Thread principal de Tkinter
    def _update_analyze_button(self):
        enabled = (
            self.__model_ready
            and not self.__busy
            and self.__original is not None
            and (not self.__needs_box or self.image_panel.get_selection() is not None)
        )
        self.toolbar.set_analyze_enabled(enabled)

    def _show_original(self, keep_selection):
        if self.__showing_result:
            self.image_panel.set_image(self.__original, keep_selection=keep_selection)
            self.result_panel.clear()
            self.__showing_result = False

    def _load_model(self, name):
        model_class = self.__models[name]
        self.__needs_box = getattr(model_class, "NEEDS_BOX", False)
        self.__model_ready = False
        self.__busy = True

        self._show_original(keep_selection=False)
        self.image_panel.set_selection_enabled(self.__needs_box)
        self.result_panel.clear()
        self.toolbar.set_model_menu_enabled(False)
        self.toolbar.set_status(f"Chargement de {name}...")
        self._update_analyze_button()

        self.__requests.put(("load", model_class))

    def _open_image(self):
        path = ctk.filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.ppm"), ("Tous les fichiers", "*.*")],
        )
        if not path:
            return

        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            print("Impossible d'ouvrir l'image :", e)
            return

        self.__original = image
        self.__showing_result = False
        self.image_panel.set_image(image)
        self.result_panel.clear()
        self._update_analyze_button()

    def _on_selection_change(self, selection):
        self._show_original(keep_selection=True)
        self._update_analyze_button()

    def _analyze(self):
        if self.__original is None or not self.__model_ready:
            return
        box = self.image_panel.get_selection() if self.__needs_box else None
        if self.__needs_box and box is None:
            return

        self.__busy = True
        self._update_analyze_button()
        self.toolbar.set_model_menu_enabled(False)
        self.__requests.put(("predict", (self.__original.copy(), box)))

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
        self.__busy = False
        self.toolbar.set_model_menu_enabled(True)
        if self.__needs_box:
            self.toolbar.set_status("Modèle prêt : tracez un cadre autour du panneau")
        else:
            self.toolbar.set_status("Modèle prêt")
        self._update_analyze_button()

    def _on_result(self, result):
        image, probas = result
        self.__busy = False
        self.__showing_result = True
        self.image_panel.set_image(image)
        self.result_panel.render(probas)
        self.toolbar.set_model_menu_enabled(True)
        self._update_analyze_button()

    def _on_error(self, error):
        print("Erreur pendant l'analyse :", error)
        self.__busy = False
        self.toolbar.set_model_menu_enabled(True)
        self._update_analyze_button()

    def _on_load_error(self, error):
        print("Impossible de charger le modèle :", error)
        self.__busy = False
        self.toolbar.set_model_menu_enabled(True)
        self.toolbar.set_status("Échec du chargement")
        self._update_analyze_button()

    def _on_close(self):
        self.__requests.put(None)
        self.destroy()
