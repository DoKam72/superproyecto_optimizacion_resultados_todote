"""Colonia Artificial de Abejas (ABC) implementada sin optimizadores externos.

Cada fuente de alimento es una configuración de decodificación:
    x = (num_beams, length_penalty)
Se maximiza chrF calculado EXCLUSIVAMENTE sobre validación.

Fases por iteración: empleadas, observadoras y exploradoras.
La fórmula de vecindad es v_ij = x_ij + phi*(x_ij - x_kj).
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import math
from pathlib import Path
import random
import time
from typing import Callable

# Los límites se corresponden con el ejemplo del profesor y deben validarse
# para el modelo específico. El primer componente se redondea a entero.
LIMITES = ((2.0, 8.0), (0.6, 1.4))
CAMPOS = (
    "ejecucion", "semilla", "iteracion", "fase", "solucion", "evaluacion",
    "num_beams", "length_penalty", "chrf_validacion", "funcion_objetivo",
    "mejor_chrf_acumulado", "mejor_objetivo_acumulado", "intentos_sin_mejorar",
    "segundos_transcurridos",
)


def decodificar(posicion: list[float]) -> dict:
    """Convierte una fuente continua en valores que acepta model.generate()."""
    n = min(8, max(2, int(math.floor(posicion[0] + 0.5))))
    lp = min(1.4, max(0.6, float(posicion[1])))
    return {"num_beams": n, "length_penalty": round(lp, 4)}


@dataclass
class Fuente:
    posicion: list[float]
    puntuacion: float
    intentos: int = 0


def aptitud(chrf: float) -> float:
    """Aptitud positiva para ruleta de observadoras; chrF mayor = mejor."""
    return max(0.0, chrf) + 1e-9


def ejecutar_abc(
    evaluar: Callable[[dict], float],
    *,
    semilla: int = 42,
    ejecucion: int = 1,
    poblacion: int = 5,
    iteraciones: int = 10,
    limite_abandono: int = 5,
    archivo_csv: str | Path | None = None,
) -> tuple[dict, float, list[dict]]:
    """Busca parámetros que maximizan chrF.

    evaluar(configuracion) -> chrF sobre validación (0..100).
    Devuelve (mejores_parametros, mejor_chrF, registros).
    Se registra la solución actual después de cada operación, y la mejor
    puntuación acumulada al cierre de cada iteración puede graficarse.
    """
    if poblacion < 2 or iteraciones < 1 or limite_abandono < 1:
        raise ValueError("Se requiere poblacion>=2, iteraciones>=1 y limite_abandono>=1")

    azar = random.Random(semilla)
    inicio = time.perf_counter()
    cache: dict[tuple, float] = {}
    registros: list[dict] = []
    evaluaciones = 0

    def nueva_posicion() -> list[float]:
        return [azar.uniform(bajo, alto) for bajo, alto in LIMITES]

    def puntuar(posicion: list[float]) -> float:
        nonlocal evaluaciones
        config = decodificar(posicion)
        clave = (config["num_beams"], config["length_penalty"])
        if clave not in cache:
            valor = float(evaluar(config))
            if not math.isfinite(valor) or not 0 <= valor <= 100:
                raise ValueError(f"chrF inválido: {valor}; se esperaba un valor 0..100")
            cache[clave] = valor
            evaluaciones += 1
        return cache[clave]

    fuentes = [Fuente(p, puntuar(p)) for p in (nueva_posicion() for _ in range(poblacion))]
    mejor = max(fuentes, key=lambda f: f.puntuacion)
    mejor_posicion = mejor.posicion.copy()
    mejor_chrf = mejor.puntuacion

    def registrar(it: int, fase: str, indice: int) -> None:
        fuente = fuentes[indice]
        config = decodificar(fuente.posicion)
        registros.append({
            "ejecucion": ejecucion, "semilla": semilla, "iteracion": it,
            "fase": fase, "solucion": indice + 1, "evaluacion": evaluaciones,
            **config, "chrf_validacion": round(fuente.puntuacion, 6),
            "funcion_objetivo": round(100 - fuente.puntuacion, 6),
            "mejor_chrf_acumulado": round(mejor_chrf, 6),
            "mejor_objetivo_acumulado": round(100 - mejor_chrf, 6),
            "intentos_sin_mejorar": fuente.intentos,
            "segundos_transcurridos": round(time.perf_counter() - inicio, 3),
        })

    def vecina(i: int) -> list[float]:
        j = azar.randrange(len(LIMITES))
        k = azar.choice([otro for otro in range(poblacion) if otro != i])
        propuesta = fuentes[i].posicion.copy()
        phi = azar.uniform(-1.0, 1.0)
        propuesta[j] += phi * (propuesta[j] - fuentes[k].posicion[j])
        bajo, alto = LIMITES[j]
        propuesta[j] = min(alto, max(bajo, propuesta[j]))
        return propuesta

    def actualizar(i: int) -> None:
        nonlocal mejor_posicion, mejor_chrf
        candidata = vecina(i)
        score = puntuar(candidata)
        if score > fuentes[i].puntuacion:
            fuentes[i] = Fuente(candidata, score, 0)
        else:
            fuentes[i].intentos += 1
        if fuentes[i].puntuacion > mejor_chrf:
            mejor_chrf = fuentes[i].puntuacion
            mejor_posicion = fuentes[i].posicion.copy()

    for i in range(poblacion):
        registrar(0, "inicial", i)

    for it in range(1, iteraciones + 1):
        # Empleadas: una búsqueda vecina por cada fuente de alimento.
        for i in range(poblacion):
            actualizar(i)
            registrar(it, "empleada", i)

        # Observadoras: ruleta con probabilidades proporcionales a aptitud.
        for _ in range(poblacion):
            pesos = [aptitud(f.puntuacion) for f in fuentes]
            i = azar.choices(range(poblacion), weights=pesos, k=1)[0]
            actualizar(i)
            registrar(it, "observadora", i)

        # Exploradoras: sustituir fuentes estancadas por posiciones nuevas.
        for i in range(poblacion):
            if fuentes[i].intentos >= limite_abandono:
                p = nueva_posicion()
                fuentes[i] = Fuente(p, puntuar(p), 0)
                if fuentes[i].puntuacion > mejor_chrf:
                    mejor_chrf = fuentes[i].puntuacion
                    mejor_posicion = p.copy()
                registrar(it, "exploradora", i)

        # Un registro fijo por iteración, adecuado para curvas de convergencia.
        indice_mejor = max(range(poblacion), key=lambda k: fuentes[k].puntuacion)
        registrar(it, "fin_iteracion", indice_mejor)

    if archivo_csv is not None:
        ruta = Path(archivo_csv)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=CAMPOS)
            escritor.writeheader()
            escritor.writerows(registros)

    return decodificar(mejor_posicion), mejor_chrf, registros


if __name__ == "__main__":
    # Prueba rápida SIN modelo ni GPU: no representa resultados científicos.
    def prueba(config: dict) -> float:
        return max(0, 85 - abs(config["num_beams"] - 5) * 3
                   - abs(config["length_penalty"] - 1.1) * 10)

    config, chrf, _ = ejecutar_abc(prueba, archivo_csv="prueba_abc.csv")
    print("Prueba de funcionamiento:", config, "chrF simulado:", round(chrf, 3))
