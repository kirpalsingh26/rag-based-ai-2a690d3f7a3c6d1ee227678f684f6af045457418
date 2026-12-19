import json
import os
# pyrefly: ignore[missing-import]
import whisper

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac")


def main():
    if not os.path.isdir("audios"):
        raise FileNotFoundError("Directory 'audios' not found. Run process_video.py first.")

    os.makedirs("jsons", exist_ok=True)
    model = whisper.load_model("large-v2")
    audios = sorted(f for f in os.listdir("audios") if f.lower().endswith(AUDIO_EXTENSIONS))

    for audio in audios:
        if "_" not in audio:
            print(f"Skipping unrecognized audio filename: {audio}")
            continue
        number, rest = audio.split("_", 1)
        title = os.path.splitext(rest)[0]
        print(number, title)
        result = model.transcribe(
            audio=f"audios/{audio}",
            language="hi",
            task="translate",
            word_timestamps=False,
        )

        chunks = [
            {
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
            }
            for segment in result["segments"]
        ]

        chunks_with_metadata = {"chunks": chunks, "text": result["text"]}
        with open(f"jsons/{audio}.json", "w", encoding="utf-8") as f:
            json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()