"""Completa mediciones faltantes sin reentrenar ni volver a ejecutar ABC.

Desde la raiz del proyecto:
  python completar_tabla_experimentos.py
  python completar_tabla_experimentos.py --solo-validacion

Entradas esperadas:
  modelo-es-ru-finetuned/
  corpus/validacion.csv   (columnas es,ru)
  corpus/test.csv         (columnas es,ru)
  experimentos/evaluacion_final/tabla_comparativa.csv (opcional)

Salida:
  experimentos/tabla_ampliada/
    resultados_adicionales.csv
    traducciones_O1_prueba.csv
    traducciones_O3_prueba.csv
    tabla_consolidada.csv
    metadatos_adicionales.json

IMPORTANTE: Los resultados de O1/O3 sobre test son DESCRIPTIVOS; O2 ya fue
seleccionada por validacion y NO se debe volver a elegir con base en test.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import pandas as pd

CONFIGURACIONES = {
    "B1": {"num_beams": 4, "length_penalty": 1.0},
    "O1": {"num_beams": 4, "length_penalty": 1.2831},
    "O2": {"num_beams": 4, "length_penalty": 1.3121},
    "O3": {"num_beams": 4, "length_penalty": 1.2880},
}


def argumentos():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="modelo-es-ru-finetuned")
    p.add_argument("--validacion", default="corpus/validacion.csv")
    p.add_argument("--test", default="corpus/test.csv")
    p.add_argument("--salida", default="experimentos/tabla_ampliada")
    p.add_argument("--resultados-previos", default="experimentos/evaluacion_final/tabla_comparativa.csv")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--solo-validacion", action="store_true")
    return p.parse_args()


def leer_csv(ruta):
    datos = pd.read_csv(ruta)
    if not {"es", "ru"}.issubset(datos.columns):
        raise ValueError(f"{ruta} requiere columnas 'es' y 'ru'")
    datos = datos.dropna(subset=["es", "ru"]).copy()
    datos = datos[(datos["es"].astype(str).str.strip() != "") & (datos["ru"].astype(str).str.strip() != "")]
    return datos


def main():
    args = argumentos()
    if args.batch_size < 1 or args.max_tokens < 1:
        raise ValueError("--batch-size y --max-tokens deben ser positivos")
    import torch
    import transformers
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    destino = Path(args.salida)
    destino.mkdir(parents=True, exist_ok=True)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cargando {args.modelo}, dispositivo={dispositivo}")
    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    modelo = AutoModelForSeq2SeqLM.from_pretrained(args.modelo).to(dispositivo)
    modelo.eval()
    bleu = BLEU(tokenize="13a")
    chrf = CHRF()

    @torch.inference_mode()
    def traducir(textos, config):
        resultados = []
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for inicio in range(0, len(textos), args.batch_size):
            lote = textos[inicio:inicio + args.batch_size]
            entradas = tokenizer(lote, return_tensors="pt", padding=True,
                                 truncation=True, max_length=args.max_tokens).to(dispositivo)
            tokens = modelo.generate(**entradas, max_new_tokens=args.max_tokens,
                                     num_beams=config["num_beams"],
                                     length_penalty=config["length_penalty"], do_sample=False)
            resultados.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        return resultados, round(time.perf_counter() - t0, 4)

    resultados_adicionales = []
    val = leer_csv(args.validacion)
    # Mismo procedimiento de muestreo utilizado en abc/optimizar.py
    val = val.sample(n=min(128, len(val)), random_state=42)
    print(f"Validacion base: {len(val)} pares, semilla muestreo=42")
    tr, segundos = traducir(val["es"].astype(str).tolist(), CONFIGURACIONES["B1"])
    chrf_base_val = float(chrf.corpus_score(tr, [val["ru"].astype(str).tolist()]).score)
    resultados_adicionales.append({"ID": "B1", "conjunto": "validacion_128", "pares": len(val),
                                   "BLEU": None, "chrF": round(chrf_base_val, 6),
                                   "tiempo_inferencia_segundos": segundos})
    print(f"B1: chrF validacion (128)={chrf_base_val:.4f}, tiempo={segundos:.2f}s")

    if not args.solo_validacion:
        test = leer_csv(args.test)
        print(f"Test: {len(test)} pares. O1 y O3 NO participan en nueva seleccion.")
        es = test["es"].astype(str).tolist()
        ru = test["ru"].astype(str).tolist()
        for ident in ("O1", "O3"):
            trad, segundos = traducir(es, CONFIGURACIONES[ident])
            b = float(bleu.corpus_score(trad, [ru]).score)
            c = float(chrf.corpus_score(trad, [ru]).score)
            print(f"{ident}: BLEU={b:.4f}, chrF={c:.4f}, tiempo={segundos:.2f}s")
            pd.DataFrame({"es": es, "referencia_ru": ru, "traduccion": trad}).to_csv(
                destino / f"traducciones_{ident}_prueba.csv", index=False, encoding="utf-8-sig")
            resultados_adicionales.append({"ID": ident, "conjunto": "test_completo", "pares": len(test),
                                           "BLEU": round(b, 6), "chrF": round(c, 6),
                                           "tiempo_inferencia_segundos": segundos})

    pd.DataFrame(resultados_adicionales).to_csv(destino / "resultados_adicionales.csv", index=False, encoding="utf-8-sig")

    # La columna evaluaciones se refiere a configuraciones diferentes
    # puntuadas dentro de cada ejecucion, no a corpus BLEU ni numero de frases.
    resumen = [
        {"ID": "B1", "variante": "Modelo base", "semilla": "—", "num_beams": 4,
         "length_penalty": 1.0, "evaluaciones_ABC": "No aplica",
         "chrF_validacion_128": round(chrf_base_val, 4),
         "BLEU_test_1636": None, "chrF_test_1636": None, "tiempo_inferencia_test_s": None,
         "tiempo_busqueda_ABC_s": None},
        {"ID": "O1", "variante": "ABC semilla 42", "semilla": 42, "num_beams": 4,
         "length_penalty": 1.2831, "evaluaciones_ABC": 71,
         "chrF_validacion_128": 41.074538,
         "BLEU_test_1636": None, "chrF_test_1636": None, "tiempo_inferencia_test_s": None,
         "tiempo_busqueda_ABC_s": 964.23},
        {"ID": "O2", "variante": "ABC semilla 123 (ganadora)", "semilla": 123, "num_beams": 4,
         "length_penalty": 1.3121, "evaluaciones_ABC": 91,
         "chrF_validacion_128": 41.089628,
         "BLEU_test_1636": 14.0657, "chrF_test_1636": 39.7656,
         "tiempo_inferencia_test_s": 209.9651,
         "tiempo_busqueda_ABC_s": 901.89},
        {"ID": "O3", "variante": "ABC semilla 2026", "semilla": 2026, "num_beams": 4,
         "length_penalty": 1.2880, "evaluaciones_ABC": 77,
         "chrF_validacion_128": 41.074538,
         "BLEU_test_1636": None, "chrF_test_1636": None, "tiempo_inferencia_test_s": None,
         "tiempo_busqueda_ABC_s": 773.171},
    ]
    prev = Path(args.resultados_previos)
    if prev.exists():
        datos_prev = pd.read_csv(prev)
        for id_, key in (("B1", "base"), ("O2", "abc")):
            filas = datos_prev[datos_prev["configuracion"].astype(str) == key]
            if len(filas) == 1:
                fila = filas.iloc[0]
                destino_fila = next(r for r in resumen if r["ID"] == id_)
                destino_fila["BLEU_test_1636"] = float(fila["BLEU"])
                destino_fila["chrF_test_1636"] = float(fila["chrF"])
                destino_fila["tiempo_inferencia_test_s"] = float(fila["tiempo_segundos"])
    for nuevo in resultados_adicionales:
        if nuevo["conjunto"] == "test_completo":
            destino_fila = next(r for r in resumen if r["ID"] == nuevo["ID"])
            destino_fila["BLEU_test_1636"] = nuevo["BLEU"]
            destino_fila["chrF_test_1636"] = nuevo["chrF"]
            destino_fila["tiempo_inferencia_test_s"] = nuevo["tiempo_inferencia_segundos"]
    pd.DataFrame(resumen).to_csv(destino / "tabla_consolidada.csv", index=False, encoding="utf-8-sig")
    meta = {"modelo": args.modelo, "dispositivo": dispositivo, "validacion": args.validacion,
            "test": args.test, "semilla_subconjunto_validacion": 42, "pares_validacion": len(val),
            "configuraciones": CONFIGURACIONES, "bleu_signature": str(bleu.get_signature()),
            "chrf_signature": str(chrf.get_signature()), "sacrebleu_version": sacrebleu.__version__,
            "transformers_version": transformers.__version__, "torch_version": torch.__version__,
            "regla": "La configuracion ganadora O2 fue seleccionada previamente en validacion; no elegir otra con los resultados de test."}
    (destino / "metadatos_adicionales.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Archivos guardados en", destino.resolve())

if __name__ == "__main__":
    main()
