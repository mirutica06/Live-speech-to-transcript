
from faster_whisper import WhisperModel
from speech_engine.audio_processor import process_audio


class SpeechTranscriber:

    def __init__(self, model_size="small.en"):

        print("Loading speech recognition model...")

        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )

        print("Speech recognition model loaded!")


    def transcribe_audio(self, file_path):

        print("Processing audio...")

        # Prepare the audio
        audio = process_audio(file_path)

        print("Converting speech into text...")

        # Perform speech recognition
        segments, info = self.model.transcribe(
    audio,
    language="en",
    beam_size=5,
    best_of=5,
    vad_filter=True,
    condition_on_previous_text=False,
    initial_prompt=None
)

        # Collect the recognised text
        transcription = []

        for segment in segments:
            transcription.append(segment.text.strip())

        final_text = " ".join(transcription)

        return final_text


if __name__ == "__main__":

    # Create the transcriber
    transcriber = SpeechTranscriber()

    # Transcribe the recorded audio
    result = transcriber.transcribe_audio("recorded_audio.wav")

    print("\n========== TRANSCRIPTION ==========")
    print(result)
    print("===================================")
