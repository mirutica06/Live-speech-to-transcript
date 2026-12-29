
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import noisereduce as nr

# Standard audio settings
TARGET_SAMPLE_RATE = 16000


def load_audio(file_path):
    """Load an audio file and return its sample rate and audio data."""

    sample_rate, audio = wavfile.read(file_path)

    print("Audio file loaded successfully!")
    print("Original sample rate:", sample_rate)

    return sample_rate, audio


def convert_to_mono(audio):
    """Convert stereo audio into mono."""

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    return audio


def convert_to_float32(audio):
    """Convert audio data into float32 format."""

    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = max(abs(info.min), info.max)
        audio = audio.astype(np.float32) / scale

    else:
        audio = audio.astype(np.float32)

    return audio


def resample_audio(audio, original_rate):
    """Convert audio to 16000 Hz."""

    if original_rate == TARGET_SAMPLE_RATE:
        return audio

    common = gcd(original_rate, TARGET_SAMPLE_RATE)

    up = TARGET_SAMPLE_RATE // common
    down = original_rate // common

    audio = resample_poly(audio, up, down)

    return audio.astype(np.float32)



def process_audio(file_path):
    """Prepare audio for speech recognition."""

    sample_rate, audio = load_audio(file_path)

    # Step 1: Convert stereo to mono
    audio = convert_to_mono(audio)

    # Step 2: Convert to float32
    audio = convert_to_float32(audio)

    # Step 3: Convert sample rate to 16000 Hz
    audio = resample_audio(audio, sample_rate)

    # Step 4: Reduce background noise
    audio = nr.reduce_noise(
        y=audio,
        sr=TARGET_SAMPLE_RATE,
        stationary=True,
        prop_decrease=0.7
    )

    print("Background noise reduction completed!")

    print("Audio processing completed!")
    print("Final sample rate:", TARGET_SAMPLE_RATE)
    print("Audio duration:", round(len(audio) / TARGET_SAMPLE_RATE, 2), "seconds")

    return audio



def split_into_chunks(audio, chunk_duration=5, overlap_duration=0):
    """Split audio into smaller overlapping chunks."""

    chunk_size = int(chunk_duration * TARGET_SAMPLE_RATE)
    overlap_size = int(overlap_duration * TARGET_SAMPLE_RATE)

    if chunk_size <= 0 or overlap_size < 0 or overlap_size >= chunk_size:
        raise ValueError("Invalid chunk or overlap duration.")

    chunks = []
    step = chunk_size - overlap_size

    for start in range(0, len(audio), step):

        end = min(start + chunk_size, len(audio))

        chunk = audio[start:end]

        if len(chunk) > 0:
            chunks.append(chunk)

    return chunks


if __name__ == "__main__":

    # Process our recorded audio
    processed_audio = process_audio("recorded_audio.wav")

    # Split into 5-second chunks
    chunks = split_into_chunks(processed_audio)

    print("Number of audio chunks:", len(chunks))

    # Save processed audio for testing
    processed_int16 = np.clip(
        processed_audio * 32768,
        -32768,
        32767
    ).astype(np.int16)

    wavfile.write(
        "processed_audio.wav",
        TARGET_SAMPLE_RATE,
        processed_int16
    )

    print("Processed audio saved successfully!")
