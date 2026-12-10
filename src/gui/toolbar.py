import customtkinter as ctk


class Toolbar(ctk.CTkFrame):

    def __init__(self, master, on_open, on_analyze):
        super().__init__(master, height=50, corner_radius=0)

        self.open_button = ctk.CTkButton(self, text="Ouvrir une image", command=on_open)
        self.open_button.pack(side="left", padx=(10, 5), pady=10)

        self.analyze_button = ctk.CTkButton(self, text="Analyser", command=on_analyze, state="disabled")
        self.analyze_button.pack(side="left", padx=5, pady=10)

        self.theme_menu = ctk.CTkOptionMenu(
            self, values=["Sombre", "Clair"], command=self._change_theme, width=110
        )
        self.theme_menu.pack(side="right", padx=10, pady=10)

    def set_analyze_enabled(self, enabled):
        self.analyze_button.configure(state="normal" if enabled else "disabled")

    def _change_theme(self, choice):
        modes = {"Sombre": "dark", "Clair": "light"}
        ctk.set_appearance_mode(modes[choice])