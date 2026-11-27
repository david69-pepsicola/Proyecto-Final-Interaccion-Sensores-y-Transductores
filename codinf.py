"""Funciones para la realización de las prácticas de CODINF."""
import numpy as np 
import matplotlib.pyplot as mpimg
import IPython.display as ipd
import scipy.io.wavfile as wav
from scipy.signal import correlate
from scipy.fftpack import dct, idct, dctn, idctn
from scipy.linalg import solve_toeplitz


def sonido(x,fs):
    """Reproduce el sonido en x con frecuencia de muestreo fs (Hz).""" 
    ipd.display(ipd.Audio(x.T,rate=fs))

    
def lee_audio(fichero):
    """Lee fichero de audio wav (devuelve frecuencia de muestreo y array)."""    
    fs,x = wav.read(fichero)
    return fs,x


def lee_im(fichero):
    """Lee fichero de imagen RGB y devuelve el array."""    
    x = mpimg.imread(fichero);
    x = x * 255
    x = x.astype(np.uint8)
    return x


def rgb_gris(x):
    """Transforma imagen RGB en imagen monocroma Y de acuerdo con Y = 0.2125R + 0.7154G + 0.0721B."""
    R = x[:,:,0]
    G = x[:,:,1]
    B = x[:,:,2]
    Y = 0.298936021293775 * R + 0.587043074451121 * G + 0.114020904255103 * B
    Y = np.asarray(np.clip(Y,0,255),dtype=np.uint8)
    return Y


def rgb_ycbcr(x):
    """Transforma imagen RGB en imagen YCbCr de acuerdo con la norma ITU BT.601 (8 bits)"""
    R = np.asarray(x[:,:,0],dtype=np.float64)
    G = np.asarray(x[:,:,1],dtype=np.float64)
    B = np.asarray(x[:,:,2],dtype=np.float64)
    Y = (65.481*R)/255.0 + (128.553*G)/255.0 + (24.966*B)/255.0 + 16.0
    Cb = -(37.797*R)/255.0 - (74.203*G)/255.0 + (112.0*B)/255.0 + 128.0
    Cr = (112.0*R)/255.0 - (93.786*G)/255.0 - (18.214*B)/255.0 + 128.0
    Y  = np.rint(Y)
    Cb = np.rint(Cb)
    Cr = np.rint(Cr)
    ycbcr = np.zeros(x.shape,dtype=np.uint8)
    ycbcr[:,:,0] = np.asarray(np.clip(Y,0,255),dtype=np.uint8)
    ycbcr[:,:,1] = np.asarray(np.clip(Cb,0,255),dtype=np.uint8)
    ycbcr[:,:,2] = np.asarray(np.clip(Cr,0,255),dtype=np.uint8)
    return ycbcr


def ycbcr_rgb(x):
    """Transforma imagen YCbCr en imagen RGB de acuerdo con la norma ITU BT.601 (8 bits)."""
    Y  = np.asarray(x[:,:,0],dtype=np.float64)
    Cb = np.asarray(x[:,:,1],dtype=np.float64)
    Cr = np.asarray(x[:,:,2],dtype=np.float64)
    R = 1.16438356 * (Y-16) + 0.000000301124397 * (Cb-128) + 1.596026887 * (Cr-128)
    G = 1.16438356 * (Y-16) - 0.391762539 *(Cb-128) - 0.81296829 *(Cr-128)
    B = 1.16438356 * (Y-16) + 2.0172326 *(Cb-128) + 0.000003054261745 *(Cr-128) 
    R = np.rint(R)
    G = np.rint(G)
    B = np.rint(B)    
    rgb = np.zeros(x.shape,dtype=np.uint8);
    rgb[:,:,0] = np.asarray(np.clip(R,0,255),dtype=np.uint8)
    rgb[:,:,1] = np.asarray(np.clip(G,0,255),dtype=np.uint8)
    rgb[:,:,2] = np.asarray(np.clip(B,0,255),dtype=np.uint8)
    return rgb


def entropia(p):
    """Entropía de una variable aleatoria discreta con vector de probabilidades p."""
    H = - np.sum(p[p>0] * np.log2(p[p>0]))
    return H


def mse(x,y):
    """Error cuadrático medio entre dos vectores Numpy."""
    E  = x.astype(np.float64) - y.astype(np.float64);
    E2 = np.square(E) 
    MSE = np.mean(E2)
    return MSE


def autocor(x):
    """Autocorrelación de una secuencia 1D en m = 0,1,...,N-1."""
    N  = np.size(x)
    rx = correlate(x,x)/N
    return rx[N-1:]


def coeficientes(Rx,P):
    """Coeficientes de predicción óptimos (a1,...,aP) de secuencia con autocorrelación Rx."""     
    a = solve_toeplitz(Rx[0:P],Rx[1:P+1])
    return a


def dct1d(x):
    """DCT directa del vector undimensional x"""
    return dct(x,norm='ortho')


def idct1d(x):
    """DCT inversa del vector undimensional x"""
    return idct(x,norm='ortho')


def dct2d(x):
    """DCT directa del array bidimensional x"""
    return dctn(x,norm='ortho')


def idct2d(x):
    """DCT inversa del array bidimensional x"""
    return idctn(x,norm='ortho')


def deltas(s):
    """Matriz con los pasos de cuantificación de referencia de JPEG
       escalados por el factor s"""
    d = np.array([ 
        [16,  11,   10,   16,   24,   40,   51,   61],
        [12,  12,   14,   19,   26,   58,   60,   55],
        [14,  13,   16,   24,   40,   57,   69,   56],
        [14,  17,   22,   29,   51,   87,   80,   62],
        [18,  22,   37,   56,   68,  109,  103,   77],
        [24,  35,   55,   64,   81,  104,  113,   92],
        [49,  64,   78,   87,  103,  121,  120,  101],
        [72,  92,   95,   98,  112,  100,  103,   99]
    ],dtype=np.float64)
    d = np.multiply(d,s)
    return d




