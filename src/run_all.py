"""
TalentBridge - Corre todo el pipeline en orden:
  1. Generación de datos sintéticos
  2. Entrenamiento y evaluación del modelo
  3. Análisis de sensibilidad de la capa glass-box
  4. Evaluación de métricas de ranking (Precision@k, NDCG, MRR)
  5. Armonización entre el puntaje glass-box y el modelo

Uso (con el venv activado, desde la carpeta src/):
    python run_all.py

Se detiene inmediatamente si algún paso falla, para no seguir con
datos o un modelo inconsistente.
"""
import sys
import time

PASOS = [
    ("Generación de datos sintéticos", "generate_data"),
    ("Entrenamiento y evaluación del modelo", "train_model"),
    ("Análisis de sensibilidad (capa glass-box)", "sensitivity_analysis"),
    ("Evaluación de métricas de ranking", "ranking_evaluation"),
    ("Armonización glass-box vs. modelo", "score_harmonization"),
]


def run_step(titulo, modulo):
    print("\n" + "=" * 70)
    print(f"  {titulo}  ({modulo}.py)")
    print("=" * 70)
    inicio = time.time()
    try:
        mod = __import__(modulo)
        mod.main()
    except Exception as e:
        print(f"\n❌ FALLÓ el paso '{titulo}': {e}")
        sys.exit(1)
    print(f"\n✅ Completado en {time.time() - inicio:.1f}s")


def main():
    print("TalentBridge — corriendo el pipeline completo\n")
    for titulo, modulo in PASOS:
        run_step(titulo, modulo)

    print("\n" + "=" * 70)
    print("  TODO EL PIPELINE TERMINÓ CORRECTAMENTE")
    print("=" * 70)
    print("Revisa los resultados en: ../models/*.json")


if __name__ == "__main__":
    main()
