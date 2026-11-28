import os
import shutil
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def clasificar_y_generar_dataset(ruta_audio, carpeta_base_salida, ruta_zip_salida):
    clases = ["silencio", "voz", "ruido_fondo"]
    for clase in clases:
        os.makedirs(os.path.join(carpeta_base_salida, clase), exist_ok=True)

    print(f"Cargando audio: {ruta_audio}...")
    y, sr = librosa.load(ruta_audio, sr=None)

    # Referencia global de amplitud máxima para medir silencio real en todo el audio
    max_global = np.max(np.abs(y)) + 1e-10
    duracion_total = len(y) / sr
    num_segundos = int(np.floor(duracion_total))
    print(f"Duración: {duracion_total:.2f}s | Procesando {num_segundos} segmentos...")

    # Precalcular frecuencias para filtrar la banda vocal (300 Hz - 3400 Hz)
    freqs = librosa.fft_frequencies(sr=sr)
    idx_voz = np.where((freqs >= 300) & (freqs <= 3400))[0]

    conteo = {c: 0 for c in clases}

    for segundo in range(num_segundos):
        inicio = segundo * sr
        fin = (segundo + 1) * sr
        segmento = y[inicio:fin]

        # 1. Calcular magnitud espectral
        S = np.abs(librosa.stft(segmento))

        # 2. Energía relativa al máximo global (en dB) para detectar silencio real
        rms_seg = np.sqrt(np.mean(segmento**2)) + 1e-10
        db_relativo = 20 * np.log10(rms_seg / max_global)

        # 3. Métricas espectrales para separar voz de ruido de fondo
        flatness = np.mean(librosa.feature.spectral_flatness(S=S))
        energia_total = np.sum(S**2) + 1e-10
        energia_banda_voz = np.sum(S[idx_voz, :]**2)
        ratio_voz = energia_banda_voz / energia_total

        # Reglas de clasificación (ajustables según el nivel de ruido de la grabación)
        if db_relativo < -45.0:
            clase_asignada = "silencio"
        elif ratio_voz > 0.45 and flatness < 0.08:
            clase_asignada = "voz"
        else:
            clase_asignada = "ruido_fondo"

        conteo[clase_asignada] += 1

        # 4. Generar espectrograma limpio (sin ejes/colorbar si es para entrenar CNN)
        S_db = librosa.amplitude_to_db(S, ref=max_global)  # Ref global conserva contraste real
        plt.figure(figsize=(8, 4))
        librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='log', cmap='magma', vmin=-80, vmax=0)
        plt.colorbar(format='%+2.0f dB')
        plt.title(f'Espectrograma - Seg {segundo} ({clase_asignada})')
        plt.tight_layout()

        nombre_archivo = os.path.join(
            carpeta_base_salida, clase_asignada, f"espectrograma_{segundo:04d}.png"
        )
        plt.savefig(nombre_archivo, dpi=150)
        plt.close()

    # 5. Empaquetar en .zip
    shutil.make_archive(ruta_zip_salida, 'zip', carpeta_base_salida)
    print("\n--- Resumen de clasificación ---")
    for c, total in conteo.items():
        print(f"  {c}: {total} imágenes")
    print(f"\n¡Listo! Archivo generado en: {ruta_zip_salida}.zip")


if __name__ == "__main__":
    archivo_entrada = r"C:\Emilio\UV\Doctorado\Semestre 3\Clase IA\Actividad4_CNN\Audio de consulta médica\MP3\videoplayback.mp3"
    carpeta_destino = r"C:\Emilio\UV\Doctorado\Semestre 3\Clase IA\Actividad4_CNN\dataset_clasificado"
    archivo_zip = r"C:\Emilio\UV\Doctorado\Semestre 3\Clase IA\Actividad4_CNN\espectrogramas_clasificados"

    clasificar_y_generar_dataset(archivo_entrada, carpeta_destino, archivo_zip)