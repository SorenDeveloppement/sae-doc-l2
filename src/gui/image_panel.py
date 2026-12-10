import customtkinter as ctk

class ImagePanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master)
        self._image = None
        self._resize_id = None

        self._label = ctk.CTkLabel(self, text="Aucune image chargée")
        self._label.place(relx=0.5, rely=0.5, anchor="center")

        self.bind("<Configure>", self._on_resize)

    def set_image(self, pil_image):
        self._image = pil_image
        self._redraw()

    def get_image(self):
        return self._image

    def _on_resize(self, event):
        if self._resize_id is not None:
            self.after_cancel(self._resize_id)
        self._resize_id = self.after(100, self._redraw)

    def _redraw(self):
        self._resize_id = None
        if self._image is None:
            return

        scaling = ctk.ScalingTracker.get_widget_scaling(self)
        max_w = max(self.winfo_width() / scaling - 20, 1)
        max_h = max(self.winfo_height() / scaling - 20, 1)

        img_w, img_h = self._image.size
        ratio = min(max_w / img_w, max_h / img_h)
        size = (max(int(img_w * ratio), 1), max(int(img_h * ratio), 1))

        ctk_image = ctk.CTkImage(light_image=self._image, size=size)
        self._label.configure(image=ctk_image, text="")