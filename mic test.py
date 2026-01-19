import sounddevice as sd
import numpy as np

SR = 16000
CHUNK = 160

def callback(indata, frames, time, status):
    if status:
        print(status)
    print("Mic data:", indata[0,0])  # print first sample to confirm capture

with sd.InputStream(samplerate=SR, channels=1, blocksize=CHUNK, dtype='float32', callback=callback):
    print("Recording… Press Ctrl+C to stop")
    while True:
        pass
