import customtkinter as ctk

TOP_N = 5


class ResultPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._title = ctk.CTkLabel(self, text="Résultat", font=ctk.CTkFont(size=18, weight="bold"))
        self._title.grid(row=0, column=0, sticky="w", padx=15, pady=(15, 5))

        self._content = ctk.CTkFrame(self, fg_color="transparent")
        self._content.grid(row=1, column=0, sticky="nsew", padx=15, pady=(5, 15))
        self._content.grid_columnconfigure(0, weight=1)

        self.clear()

    def render(self, result):
        
        self._empty_content()
        ranking = sorted(result.items(), key=lambda item: item[1], reverse=True)
        if not ranking:
            self.clear()
            return

        best_name, best_value = ranking[0]

        ctk.CTkLabel(self._content, text=best_name, font=ctk.CTkFont(size=24, weight="bold"), wraplength=300, justify="center").grid(row=0, column=0, pady=(20, 0))
        ctk.CTkLabel(self._content, text=f"Confiance : {best_value * 100:.1f} %", text_color="gray").grid(row=1, column=0, pady=(0, 20))
        ctk.CTkLabel(self._content, text=f"Top {min(TOP_N, len(ranking))}", font=ctk.CTkFont(weight="bold")).grid(row=2, column=0, sticky="w")

        for i, (name, value) in enumerate(ranking[:TOP_N]):
            row = ctk.CTkFrame(self._content, fg_color="transparent")
            row.grid(row=3 + i, column=0, sticky="ew", pady=3)
            row.grid_columnconfigure(0, weight=1)

            ctk.CTkLabel(row, text=name, anchor="w").grid(row=0, column=0, sticky="w")
            ctk.CTkLabel(row, text=f"{value * 100:.1f} %", anchor="e").grid(row=0, column=1, sticky="e")

            bar = ctk.CTkProgressBar(row)
            bar.set(max(0.0, min(1.0, float(value))))
            bar.grid(row=1, column=0, columnspan=2, sticky="ew")

    def clear(self):
        self._empty_content()
        ctk.CTkLabel(self._content, text="Aucun résultat", text_color="gray").grid(row=0, column=0, pady=40)

    def _empty_content(self):
        for widget in self._content.winfo_children():
            widget.destroy()