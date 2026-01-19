import socket
import numpy as np
import sounddevice as sd
import torch

from src.codec.simple_codec import SimpleEncoder, SimpleDecoder

CHUNK = 160       # 10 ms at 16 kHz
SR = 16000
LATENT_DIM = 32

UDP_IP = "127.0.0.1"
UDP_PORT = 5005

encoder = SimpleEncoder().eval()
decoder = SimpleDecoder().eval()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

######################################
# SENDER SIDE
######################################
def send_audio_stream():
    print("Sending compressed microphone audio...")

    def callback(indata, frames, time, status):
        audio = indata[:, 0]

        # Convert to PyTorch tensor
        x = torch.tensor(audio, dtype=torch.float32)

        # Encode
        z = encoder(x)

        # Convert latent to bytes
        z_bytes = z.detach().numpy().tobytes()

        # Send over UDP
        sock.sendto(z_bytes, (UDP_IP, UDP_PORT))

    with sd.InputStream(samplerate=SR, channels=1, blocksize=CHUNK, callback=callback):
        print("Press Ctrl+C to stop")
        while True:
            pass


######################################
# RECEIVER SIDE
######################################
def receive_audio_stream():
    print("Receiving compressed audio...")
    sd_stream = sd.OutputStream(samplerate=SR, channels=1, blocksize=CHUNK)
    sd_stream.start()

    sock.bind((UDP_IP, UDP_PORT))

    latent_bytes = LATENT_DIM * 4   # float32 = 4 bytes

    while True:
        data, addr = sock.recvfrom(latent_bytes)

        # Convert bytes to latent vector
        z = np.frombuffer(data, dtype=np.float32)
        z = torch.tensor(z, dtype=torch.float32)

        # Decode
        audio = decoder(z).detach().numpy().astype(np.float32)

        sd_stream.write(audio)
