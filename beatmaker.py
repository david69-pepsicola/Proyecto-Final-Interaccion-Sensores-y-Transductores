import json
import numpy as np
import codinf as ci

def micro_fade(trozo, fs, ms=5):
    # Rampa de entrada y salida de 5 ms para eliminar clics entre cortes
    n = max(1, int(fs * ms / 1000))
    y = trozo.astype('float64')                # P2: operar siempre en float64
    rampa = np.linspace(0, 1, n)
    if y.ndim == 2:                            # Estéreo: aplicar la rampa a ambos canales
        rampa = rampa[:, None]
    y[:n] *= rampa                             # Fade-in: 0 -> 1
    y[-n:] *= rampa[::-1]                      # Fade-out: 1 -> 0
    y = np.clip(np.rint(y), -32768, 32767)     # P6: redondeo y saturación
    return y.astype('int16')

# 1. Leemos la pista (fs y vector int16, como en la practica 1)
pista = input("¿Que archivo deberiamos pasar a node?: ")
fs, x = ci.lee_audio(pista)
print('fs:', fs, 'Hz | dimensiones:', x.ndim, '| muestras:', x.shape[0])

# 2. Parametros del algoritmo
semilla = 1234          # misma semilla -> misma mezcla
dur_seg = 0.5           # duracion de cada segmento en segundos
n_seg = 8               # numero de segmentos de la secuencia

rng = np.random.default_rng(semilla)
N = int(dur_seg * fs)   # muestras por segmento

# comprobaciones para ver con que archivo estamos trabajando
print('tipo de datos:', x.dtype, '| minimo:', x.min(), '| maximo:', x.max())
potencia_total = np.mean((x.astype('float64') / 2**15)**2)
print('potencia media de toda la pista:', potencia_total)

# el umbral ahora depende de la pista: un trozo vale si tiene al menos
# la mitad de la potencia media de toda la pista (asi no depende del volumen)
umbral = 0.5 * potencia_total

# 3. Elegimos segmentos al azar descartando los silenciosos (potencia media, P1)
segmentos = []
secuencia = []
intentos = 0
max_intentos = 1000 * n_seg     # limite para que no se quede en bucle infinito
while len(segmentos) < n_seg and intentos < max_intentos:
    intentos += 1
    ini = int(rng.integers(0, x.shape[0] - N))
    trozo = x[ini:ini + N].astype('float64') / 2**15
    potencia = np.mean(trozo**2)
    if potencia > umbral:
        segmentos.append(micro_fade(x[ini:ini + N], fs))
        secuencia.append({
            'inicio_s': ini / fs,
            'potencia': float(potencia)
            })

if len(segmentos) < n_seg:
    raise ValueError('No se han encontrado suficientes segmentos, prueba con otra pista o baja el umbral')

y = np.concatenate(segmentos)
ci.sonido(y, fs)

# 5. Guardamos la secuencia en JSON para que la lea Node
datos_salida = {
    'pista': pista,
    'semilla': int(semilla),
    'fs': int(fs),
    'dur_seg': dur_seg,
    'duracion_total_s': round(float(x.shape[0] / fs), 3),
    'segmentos': secuencia
}

with open('secuencia.json', 'w', encoding='utf-8') as f:
    json.dump(datos_salida, f, indent=2)

print("secuencia.json generado correctamente con", len(secuencia), "segmentos.")