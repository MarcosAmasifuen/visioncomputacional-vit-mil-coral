# Detección Jerárquica de Violencia y Armas en Videovigilancia (ViT + Gated MIL-20 + CORAL)

Sistema jerárquico multimodal en dos etapas para la clasificación de incidentes en video CCTV en tres clases (**Normal**, **Violence** y **Weaponized**), combinando Vision Transformers 2D/3D (**SigLIP-2 SO400M@384**, **SigLIP-2 Base@384**, **CLIP-ViT-B/16** y **Swin3D-B**), agregación temporal **Gated Multiple Instance Learning (MIL-20)**, calibración probabilística **Platt** y regularización contrastiva del espacio latente (**CORAL**, descartable en inferencia con 0% de sobrecarga).

## Arquitectura y Protocolo Experimental

- **Partición estricta por video (0% Data Leakage):** 399 videos CCTV divididos en **339 videos de desarrollo** (validación cruzada estratificada 5-Fold OOF) y **60 videos inéditos** en Test Set (30 Normal, 15 Violence, 15 Weaponized).
- **Etapa 1 (Normal vs. Amenaza):** Swin3D-B + SigLIP-2 SO400M@384 + SigLIP-2 Base@384 + CLIP-ViT-B/16.
- **Etapa 2 (Violence vs. Weaponized):** Especialista entrenado exclusivamente sobre amenazas con bolsa **MIL-20** (12 fotogramas completos + 8 recortes de zoom activo guiado por movimiento) y *logit smooth-max* (`LogSumExp`).
- **Regularización CORAL:** Cabeza residual de proyección con pérdida contrastiva supervisada binaria durante entrenamiento; se elimina en inferencia.
- **Calibración:** Escalado de Platt ajustado exclusivamente sobre predicciones OOF (`n = 339`).

## Resultados Principales (Test Set Inédito, n = 60)

| Fase / Configuración | OOF Acc (339) | Test Acc (60) | Macro-F1 | Macro ROC-AUC | S2 AUC (V/A) | Silhouette (Cos ↑) | DBI (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 — CORAL ViT-Tiny | — | 75.00% | 0.7094 | 0.8819 | — | 0.2689 | — |
| v2.1 — CORAL CLIP-ViT-B/16 | — | 85.00% | 0.8196 | 0.9310 | — | 0.5405 | — |
| v3.1 — Dual-Stream Swin3D + CLIP | — | 86.67% | 0.8284 | 0.9419 | — | 0.4255 | 1.7819 |
| Fase H — Jerárquico HD (SO400M + Zoom) | 85.84% | 86.67% | 0.8289 | 0.9654 | 0.9200 | 0.4341 | 1.3701 |
| **Fase J — Baseline MIL-20** | 85.55% | **88.33%** | **0.8550** | 0.9680 | 0.8933 | 0.4826 | 1.1758 |
| **Fase J — CORAL MIL-20 (Modelo Activo)** | 85.55% | **88.33%** | **0.8550** | 0.9685 | 0.8978 | **0.5026** | **1.1343** |
| Fase M — CORAL SO400M 2×2 Tiles | 86.43% | 86.67% | 0.8318 | **0.9723** | **0.9289** | 0.4976 | 1.1631 |

![Evaluación A/B en Test Set](outputs/02_evaluacion_test_ab.png)

## Estructura del Repositorio

```text
visioncomputacional_coral/
├── app/
│   └── dashboard_coral.py                # Dashboard interactivo Streamlit + demo en tiempo real
├── configs/
│   └── config.py                         # Hiperparámetros y rutas base
├── data/                                 # (Excluido en Git) Videos, frames y cachés .pt
├── evaluation/
│   └── evaluate_coral.py                 # Evaluación A/B y auditoría latente
├── models/
│   ├── coral_losses.py                   # Pérdidas contrastivas SupCon / CORAL
│   ├── coral_vit.py                      # Arquitectura Dual-Stream end-to-end
│   └── mil_coral_arch.py                 # Arquitectura jerárquica Gated MIL-20 (S1 y S2)
├── outputs/                              # Gráficas de resultados y reporte_test_ab.json
├── scripts/
│   ├── extract_16frames_384.py           # Extracción de fotogramas 384x384
│   ├── extract_tristream_features.py     # Extracción Swin3D, CLIP, SigLIP-2 y OWLv2
│   ├── extract_stage2_hd_features.py     # Extracción SO400M@384 Full + Zoom activo
│   ├── extract_hd_tiling_dinov2.py       # Extracción cuadrantes 2x2 y DINOv2@518
│   └── export_final_dashboard_bundle.py  # Exportación de pesos y métricas para el dashboard
├── training/
│   ├── train_coral.py                    # Entrenamiento Dual-Stream end-to-end
│   ├── train_mil_coral.py                # Entrenamiento jerárquico MIL-20 (Fase J)
│   └── train_so400m_tiles_coral.py       # Entrenamiento depurado con cuadrantes 2x2 (Fase M)
├── .streamlit/config.toml                # Tema minimalista claro para Streamlit
├── run_dashboard.py                      # Lanzador directo del dashboard
└── requirements.txt