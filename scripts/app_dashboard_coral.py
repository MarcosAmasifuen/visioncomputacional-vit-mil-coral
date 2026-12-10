import os
import sys
import json
import time
from collections import deque
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

from configs.config import ProjectConfig, PARENT_WORKSPACE
from inference.predictor_coral import CORALPredictor3D


class AppMonitoreoCORAL:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sistema de Vigilancia Inteligente | CORAL-ViT-3D & XAI Híbrido")
        self.root.geometry("1200x790")
        self.root.configure(bg="#f0f0f0")
        self.root.protocol("WM_DELETE_WINDOW", self.cerrar_aplicacion)

        self.cfg = ProjectConfig()
        self.reporte_test = self._cargar_reporte_test()
        self.modelo_var = tk.StringVar(value="coral")

        try:
            self.predictor = CORALPredictor3D(cfg=self.cfg, model_variant="coral")
        except FileNotFoundError as exc:
            messagebox.showerror("Checkpoint no encontrado", str(exc))
            raise

        self.cap = None
        self.en_reproduccion = False
        self.pausado = False
        self.mostrar_xai = False

        self.tiempo_inicio = time.time()
        self.tiempos_hist = deque(maxlen=160)
        self.riesgo_hist = deque(maxlen=160)
        self.fps_estimado = 0.0
        self.ultimo_tiempo_frame = time.time()

        self._construir_interfaz()
        self._actualizar_tabla_metricas("coral")

    def _cargar_reporte_test(self) -> dict:
        path = os.path.join(self.cfg.outputs_dir, "reporte_test_ab.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _construir_interfaz(self):
        frame_superior = tk.Frame(self.root, bg="#f0f0f0")
        frame_superior.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(10, 5))

        # Visor de video izquierdo
        frame_video = tk.Frame(frame_superior, bg="#111827", bd=1, relief=tk.SUNKEN)
        frame_video.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.lbl_video = tk.Label(
            frame_video,
            text="CARGUE UN VIDEO DEL DATASET SCVD PARA INICIAR EL ANÁLISIS CORAL-ViT-3D",
            fg="#cbd5e1",
            bg="#111827",
            font=("Segoe UI", 11, "bold"),
        )
        self.lbl_video.pack(fill=tk.BOTH, expand=True)

        # Panel derecho de mando y telemetría
        panel_derecho = tk.Frame(frame_superior, bg="#ffffff", width=335, bd=1, relief=tk.GROOVE)
        panel_derecho.pack(side=tk.RIGHT, fill=tk.Y)
        panel_derecho.pack_propagate(False)

        # --- CONTROL DE MANDO ---
        tk.Label(
            panel_derecho, text="CONTROL DE MANDO (A/B)", bg="#ffffff", fg="#0f172a",
            font=("Segoe UI", 11, "bold"),
        ).pack(pady=(12, 6))

        # Selector A/B en vivo: CORAL vs Baseline
        selector_frame = tk.Frame(panel_derecho, bg="#f8fafc", bd=1, relief=tk.SOLID)
        selector_frame.pack(fill=tk.X, padx=16, pady=(0, 8))

        tk.Radiobutton(
            selector_frame, text="CORAL-ViT-3D (Propuesto)", variable=self.modelo_var,
            value="coral", bg="#f8fafc", fg="#0369a1", font=("Segoe UI", 9, "bold"),
            command=self.cambiar_modelo,
        ).pack(anchor=tk.W, padx=8, pady=(4, 1))

        tk.Radiobutton(
            selector_frame, text="Baseline ViT-3D (Sin SupCon)", variable=self.modelo_var,
            value="baseline", bg="#f8fafc", fg="#475569", font=("Segoe UI", 9),
            command=self.cambiar_modelo,
        ).pack(anchor=tk.W, padx=8, pady=(1, 4))

        style = ttk.Style()
        style.configure("TButton", font=("Segoe UI", 9), padding=5)

        ttk.Button(
            panel_derecho, text="Cargar Video (Dataset SCVD)", command=self.cargar_video_archivo
        ).pack(fill=tk.X, padx=18, pady=3)

        ttk.Button(
            panel_derecho, text="Pausar / Reanudar", command=self.alternar_pausa
        ).pack(fill=tk.X, padx=18, pady=3)

        self.btn_xai = ttk.Button(
            panel_derecho, text="Ver Análisis XAI (Heatmap)", command=self.alternar_xai
        )
        self.btn_xai.pack(fill=tk.X, padx=18, pady=3)

        ttk.Separator(panel_derecho, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=14, pady=10)

        # --- TELEMETRÍA EN VIVO ---
        tk.Label(
            panel_derecho, text="TELEMETRÍA EN VIVO", bg="#ffffff", fg="#0f172a",
            font=("Segoe UI", 11, "bold"),
        ).pack(pady=(0, 4))

        self.lbl_estado = tk.Label(
            panel_derecho, text="ESTADO: EN ESPERA", bg="#ffffff", fg="#16a34a",
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_estado.pack(pady=2)

        self.lbl_certeza = tk.Label(
            panel_derecho, text="Certeza EMA: 0.0%", bg="#ffffff", fg="#334155",
            font=("Consolas", 9),
        )
        self.lbl_certeza.pack(pady=1)

        self.lbl_desglose = tk.Label(
            panel_derecho, text="N: 0% | V: 0% | A: 0%", bg="#ffffff", fg="#475569",
            font=("Consolas", 9),
        )
        self.lbl_desglose.pack(pady=1)

        self.lbl_fps = tk.Label(
            panel_derecho, text="Velocidad: 0 FPS (0.0 ms)", bg="#ffffff", fg="#334155",
            font=("Consolas", 9),
        )
        self.lbl_fps.pack(pady=1)

        ttk.Separator(panel_derecho, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=14, pady=10)

        # --- MÉTRICAS VALIDADAS EN TEST SET ---
        tk.Label(
            panel_derecho, text="MÉTRICAS TEST SET (0% LEAKAGE)", bg="#ffffff", fg="#0f172a",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 4))

        tabla_frame = tk.Frame(panel_derecho, bg="#ffffff")
        tabla_frame.pack(fill=tk.X, padx=10, pady=2)

        self.tree = ttk.Treeview(
            tabla_frame, columns=("Variable", "Valor"), show="headings", height=6
        )
        self.tree.heading("Variable", text="Indicador")
        self.tree.heading("Valor", text="Valor Test")
        self.tree.column("Variable", width=155, anchor=tk.W)
        self.tree.column("Valor", width=150, anchor=tk.CENTER)
        self.tree.pack(fill=tk.X)

        # --- GRÁFICA INFERIOR DE RIESGO ---
        frame_inferior = tk.Frame(self.root, bg="#ffffff", height=205, bd=1, relief=tk.GROOVE)
        frame_inferior.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(5, 10))
        frame_inferior.pack_propagate(False)

        self.fig, self.ax = plt.subplots(figsize=(11.5, 2.0), dpi=100)
        self.fig.patch.set_facecolor("#ffffff")
        self.ax.set_title("Curva de Riesgo Sostenido (Violencia + Arma | EMA Asimétrico)", fontsize=10, fontweight="bold")
        self.ax.set_ylabel("Riesgo (%)", fontsize=9)
        self.ax.set_ylim(-5, 105)
        self.ax.set_xlim(0, 30)
        self.ax.axhline(50, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.7)
        self.ax.grid(True, linestyle=":", alpha=0.45)
        (self.linea_riesgo,) = self.ax.plot([], [], color="#e11d48", linewidth=2.2)
        self.fig.tight_layout()

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=frame_inferior)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _actualizar_tabla_metricas(self, variant: str):
        for item in self.tree.get_children():
            self.tree.delete(item)

        datos = self.reporte_test.get(variant, {})
        if datos:
            f1_arma = datos.get("video_per_class_f1", {}).get("Weaponized", 0.0)
            ms = datos.get("benchmark", {}).get("ms_per_clip", 0.0)
            filas = [
                ("Modelo Activo", "CORAL-ViT-3D" if variant == "coral" else "Baseline ViT-3D"),
                ("Test Accuracy (Vid)", f"{datos.get('video_accuracy', 0.0)*100:.2f}%"),
                ("Test Macro-F1 (Vid)", f"{datos.get('video_macro_f1', 0.0):.4f}"),
                ("F1 Arma (Tail)", f"{f1_arma:.4f}"),
                ("Silhouette Latente", f"{datos.get('latent_silhouette_cosine', 0.0):.4f}"),
                ("Latencia GPU (T=5)", f"{ms:.2f} ms (sin f_phi)"),
            ]
        else:
            filas = [
                ("Modelo Activo", "CORAL-ViT-3D" if variant == "coral" else "Baseline ViT-3D"),
                ("Arquitectura", "ViT-Tiny + AttnPool"),
                ("Regularización", "SupCon (solo train)" if variant == "coral" else "Cross-Entropy"),
                ("Resolución", "T=5, 224x224"),
                ("Filtro Señal", "EMA Asimétrico"),
                ("Explicabilidad", "ViT Var ⊙ MOG2"),
            ]

        for fila in filas:
            self.tree.insert("", tk.END, values=fila)

    def cambiar_modelo(self):
        variant = self.modelo_var.get()
        try:
            self.predictor.load_variant(variant)
            self._actualizar_tabla_metricas(variant)
            self.tiempos_hist.clear()
            self.riesgo_hist.clear()
            self.tiempo_inicio = time.time()
        except FileNotFoundError as exc:
            messagebox.showwarning("Modelo no disponible", str(exc))

    def cargar_video_archivo(self):
        ruta_raw_v1 = os.path.join(PARENT_WORKSPACE, "visioncomputacional", "data", "raw")
        ruta_raw_local = os.path.join(PROJECT_ROOT, "data", "raw")
        ruta_inicial = ruta_raw_v1 if os.path.exists(ruta_raw_v1) else (
            ruta_raw_local if os.path.exists(ruta_raw_local) else PROJECT_ROOT
        )

        ruta = filedialog.askopenfilename(
            initialdir=ruta_inicial,
            title="Seleccionar Video CCTV (Dataset SCVD)",
            filetypes=[("Archivos de Video", "*.avi *.mp4 *.mkv *.mov")],
        )
        if not ruta:
            return

        self._detener_video()
        self.cap = cv2.VideoCapture(ruta)
        self.en_reproduccion = True
        self.pausado = False
        self.ultimo_tiempo_frame = time.time()
        self._procesar_siguiente_fotograma()

    def _detener_video(self):
        self.en_reproduccion = False
        self.pausado = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.predictor.reset_state()
        self.tiempos_hist.clear()
        self.riesgo_hist.clear()
        self.tiempo_inicio = time.time()

    def alternar_pausa(self):
        if self.en_reproduccion:
            self.pausado = not self.pausado
            if not self.pausado:
                self.ultimo_tiempo_frame = time.time()
                self._procesar_siguiente_fotograma()

    def alternar_xai(self):
        self.mostrar_xai = not self.mostrar_xai
        etiqueta = "Ocultar Análisis XAI (Heatmap)" if self.mostrar_xai else "Ver Análisis XAI (Heatmap)"
        self.btn_xai.config(text=etiqueta)

    def _procesar_siguiente_fotograma(self):
        if not self.en_reproduccion or self.pausado or self.cap is None:
            return

        ret, frame_bgr = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.root.after(15, self._procesar_siguiente_fotograma)
            return

        ahora = time.time()
        dt = max(ahora - self.ultimo_tiempo_frame, 1e-5)
        self.fps_estimado = 0.85 * self.fps_estimado + 0.15 * (1.0 / dt)
        self.ultimo_tiempo_frame = ahora

        res = self.predictor.predict_frame(frame_bgr, compute_xai=self.mostrar_xai)
        frame_mostrar = res["xai_frame"] if (self.mostrar_xai and res["xai_frame"] is not None) else frame_bgr.copy()

        frame_mostrar = self._dibujar_hud(frame_mostrar, res)
        self._actualizar_telemetria(res)
        self._mostrar_imagen(frame_mostrar)

        self.root.after(15, self._procesar_siguiente_fotograma)

    def _dibujar_hud(self, frame_bgr, res: dict):
        colores_bgr = {0: (34, 197, 94), 1: (0, 165, 255), 2: (38, 38, 220)}
        color = colores_bgr[res["class_idx"]]
        etiqueta_modelo = "CORAL-ViT-3D" if self.modelo_var.get() == "coral" else "Baseline ViT-3D"

        cv2.rectangle(frame_bgr, (10, 10), (350, 92), (15, 23, 42), -1)
        cv2.circle(frame_bgr, (28, 35), 7, color, -1)
        cv2.putText(
            frame_bgr, res["class_name"], (44, 41),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr, f"{etiqueta_modelo} | Riesgo: {res['risk_score']:.1f}%", (20, 74),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (241, 245, 249), 1, cv2.LINE_AA,
        )
        return frame_bgr

    def _actualizar_telemetria(self, res: dict):
        colores_hex = {0: "#16a34a", 1: "#d97706", 2: "#dc2626"}
        color = colores_hex[res["class_idx"]]
        p = res["ema_probs"] * 100.0

        self.lbl_estado.config(text=f"ESTADO: {res['class_name']}", fg=color)
        self.lbl_certeza.config(text=f"Certeza EMA: {res['confidence']:.1f}%")
        self.lbl_desglose.config(text=f"N:{p[0]:4.1f}% | V:{p[1]:4.1f}% | A:{p[2]:4.1f}%")
        self.lbl_fps.config(text=f"Velocidad: {int(round(self.fps_estimado))} FPS ({res['latency_ms']:.1f} ms)")

        t_actual = time.time() - self.tiempo_inicio
        self.tiempos_hist.append(t_actual)
        self.riesgo_hist.append(res["risk_score"])

        self.linea_riesgo.set_data(list(self.tiempos_hist), list(self.riesgo_hist))
        if t_actual > 30:
            self.ax.set_xlim(t_actual - 30, t_actual)
        else:
            self.ax.set_xlim(0, 30)
        self.canvas_plot.draw_idle()

    def _mostrar_imagen(self, frame_bgr):
        ancho_panel = max(self.lbl_video.winfo_width(), 640)
        alto_panel = max(self.lbl_video.winfo_height(), 480)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        img_pil.thumbnail((ancho_panel, alto_panel), Image.Resampling.LANCZOS)

        img_tk = ImageTk.PhotoImage(image=img_pil)
        self.lbl_video.configure(image=img_tk, text="")
        self.lbl_video.image = img_tk

    def cerrar_aplicacion(self):
        self._detener_video()
        plt.close("all")
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AppMonitoreoCORAL(root)
    root.mainloop()