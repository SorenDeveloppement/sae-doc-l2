import customtkinter as ctk
from PIL import Image, ImageTk

MIN_SELECTION = 5

class ImagePanel(ctk.CTkFrame):
    def __init__(self, master, on_selection_change=None):
        super().__init__(master)
        self._image = None
        self._photo = None
        self._resize_id = None
        self._on_selection_change = on_selection_change

        self._scale = 1.0
        self._offset = (0, 0)

        self._selection_enabled = False
        self._selection = None
        self._drag_start = None

        self._canvas = ctk.CTkCanvas(self, highlightthickness=0, bd=0)
        self._canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self._update_canvas_bg()

        self._canvas.bind("<Configure>", self._on_resize)
        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)

    def set_image(self, pil_image, keep_selection=False):
        self._image = pil_image
        if not keep_selection:
            self._selection = None
        self._redraw()

    def get_image(self):
        return self._image

    def _on_resize(self, event):
        if self._resize_id is not None:
            self.after_cancel(self._resize_id)
        self._resize_id = self.after(100, self._redraw)

    def get_selection(self):
        return self._selection

    def clear_selection(self):
        self._selection = None
        self._redraw()

    def set_selection_enabled(self, enabled):
        self._selection_enabled = enabled
        self._canvas.configure(cursor="crosshair" if enabled else "")
        if not enabled:
            self.clear_selection()

    def _redraw(self):
        self._resize_id = None
        self._canvas.delete("all")
        cw, ch = self._canvas.winfo_width(), self._canvas.winfo_height()

        if self._image is None:
            self._canvas.create_text(cw // 2, ch // 2, text="Aucune image chargée", fill="gray")
            return

        img_w, img_h = self._image.size
        self._scale = min(cw / img_w, ch / img_h)
        w, h = max(int(img_w * self._scale), 1), max(int(img_h * self._scale), 1)
        self._offset = ((cw - w) // 2, (ch - h) // 2)

        self._photo = ImageTk.PhotoImage(self._image.resize((w, h), Image.Resampling.BILINEAR))
        self._canvas.create_image(*self._offset, anchor="nw", image=self._photo)
        self._draw_selection()

    def _draw_selection(self):
        self._canvas.delete("selection")
        if self._selection is None:
            return
        x1, y1 = self._to_canvas(*self._selection[:2])
        x2, y2 = self._to_canvas(*self._selection[2:])
        self._canvas.create_rectangle(x1, y1, x2, y2, outline="#00b4ff", width=2, dash=(6, 3), tags="selection")

    def _to_image(self, cx, cy):
        ox, oy = self._offset
        x = (cx - ox) / self._scale
        y = (cy - oy) / self._scale
        img_w, img_h = self._image.size
        return min(max(x, 0), img_w), min(max(y, 0), img_h)

    def _to_canvas(self, x, y):
        ox, oy = self._offset
        return x * self._scale + ox, y * self._scale + oy

    def _on_press(self, event):
        if not self._selection_enabled or self._image is None:
            return
        self._drag_start = self._to_image(event.x, event.y)
        self._selection = None
        self._draw_selection()

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = self._to_image(event.x, event.y)
        self._selection = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self._draw_selection()

    def _on_release(self, event):
        if self._drag_start is None:
            return
        self._drag_start = None
        if self._selection is not None:
            x1, y1, x2, y2 = self._selection
            if x2 - x1 < MIN_SELECTION or y2 - y1 < MIN_SELECTION:
                self._selection = None
                self._draw_selection()
        if self._on_selection_change:
            self._on_selection_change(self._selection)

    def _update_canvas_bg(self):
        self._canvas.configure(bg=self._apply_appearance_mode(self._fg_color))

    def _set_appearance_mode(self, mode_string):
        super()._set_appearance_mode(mode_string)
        self._update_canvas_bg()