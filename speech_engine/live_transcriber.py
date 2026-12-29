

import sounddevice as sd
import numpy as np
import queue

from faster_whisper import WhisperModel

# ==========================================
# AUDIO CONFIGURATION
# ==========================================

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION = 8
OVERLAP_DURATION = 2

audio_queue = queue.Queue()


# ==========================================
# REMOVE DUPLICATE WORDS
# ==========================================

def merge_transcripts(previous_text, new_text):

    previous_words = previous_text.split()
    new_words = new_text.split()

    max_overlap = min(len(previous_words), len(new_words), 15)

    for overlap in range(max_overlap, 0, -1):

        previous_part = [
            word.lower().strip(".,!?;:")
            for word in previous_words[-overlap:]
        ]

        new_part = [
            word.lower().strip(".,!?;:")
            for word in new_words[:overlap]
        ]

        if previous_part == new_part:

            new_words = new_words[overlap:]
            break

    return " ".join(new_words)


# ==========================================
# MICROPHONE CALLBACK
# ==========================================

def audio_callback(indata, frames, time_info, status):

    if status:
        print("Audio status:", status)

    audio_queue.put(indata.copy())


# ==========================================
# CAPTURE LIVE AUDIO
# ==========================================

def capture_live_audio():

    


    chunk_size = SAMPLE_RATE * CHUNK_DURATION

    overlap_size = SAMPLE_RATE * OVERLAP_DURATION

    step_size = chunk_size - overlap_size

    audio_buffer = np.empty(
        (0, CHANNELS),
        dtype=np.float32
    )

    print("\nStarting microphone...")
    print("Speak naturally into your microphone.")
    print("Press Ctrl + C to stop.\n")

    try:

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            callback=audio_callback
        ):

            print("Live recording started!\n")

            while True:

                new_audio = audio_queue.get()

                audio_buffer = np.concatenate(
                    (audio_buffer, new_audio),
                    axis=0
                )

                while len(audio_buffer) >= chunk_size:

                    audio_chunk = audio_buffer[:chunk_size]

                    audio_buffer = audio_buffer[step_size:]

                    yield audio_chunk.flatten()

    except KeyboardInterrupt:

        print("\nRecording stopped.")

    # Process the remaining audio before exiting
    if len(audio_buffer) > SAMPLE_RATE:

        print("Processing final audio...")
        yield audio_buffer.flatten()



# ==========================================
# TRANSCRIBE AUDIO CHUNK
# ==========================================

def transcribe_chunk(model, audio_chunk):

    segments, info = model.transcribe(
        audio_chunk,
        language="en",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt="Python, Faster-Whisper, Information Technology, speech recognition."
    )

    chunk_text = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    return chunk_text


# ==========================================
# LIVE TRANSCRIPTION
# ==========================================

def transcribe_live():

    print("Loading speech recognition model...")

    model = WhisperModel(
        "small.en",
        device="cpu",
        compute_type="int8"
    )

    print("Model loaded successfully!")

    transcript_parts = []

    chunk_number = 1

    try:

        for audio_chunk in capture_live_audio():

            print(f"\nProcessing chunk {chunk_number}...")

            chunk_text = transcribe_chunk(
                model,
                audio_chunk
            )

            if chunk_text:

                previous_text = " ".join(transcript_parts)

                new_text = merge_transcripts(
                    previous_text,
                    chunk_text
                )

                if new_text:
                    transcript_parts.append(new_text)

                print("\n========== CURRENT TRANSCRIPT ==========")

                print(" ".join(transcript_parts))

                print("=========================================")

            else:

                print("No speech detected in this chunk.")

            chunk_number += 1

    except KeyboardInterrupt:

        print("\nStopping transcription...")

    # ======================================
    # SAVE FINAL TRANSCRIPT
    # ======================================

    final_transcript = " ".join(transcript_parts)

    with open("live_transcript.txt", "w", encoding="utf-8") as file:

        file.write(final_transcript)

    print("\n========== FINAL TRANSCRIPT ==========")

    print(final_transcript)

    print("======================================")

    print("\nTranscript saved to live_transcript.txt")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    transcribe_live()
