
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import time

# Audio settings
SAMPLE_RATE = 16000
DURATION = 10

def record_audio():

    print("Get ready...")
    time.sleep(2)

    print("Recording started...")
    print("Speak into your microphone!")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='int16'
    )

    sd.wait()

    print("Recording completed!")

    return audio


def save_audio(audio):

    write("recorded_audio.wav", SAMPLE_RATE, audio)

    print("Audio saved successfully!")


if __name__ == "__main__":

    recorded_data = record_audio()

    save_audio(recorded_data)
