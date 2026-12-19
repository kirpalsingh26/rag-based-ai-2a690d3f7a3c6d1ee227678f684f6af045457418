# Converts the videos to mp3
import os
import subprocess

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".avi")


def main():
    if not os.path.isdir("videos"):
        raise FileNotFoundError("Directory 'videos' not found.")

    os.makedirs("audios", exist_ok=True)
    files = sorted(f for f in os.listdir("videos") if f.lower().endswith(VIDEO_EXTENSIONS))

    for file in files:
        if " #" not in file or " [" not in file or " ｜ " not in file:
            print(f"Skipping unrecognized filename format: {file}")
            continue
        tutorial_number = file.split(" [")[0].split(" #")[1]
        file_name = file.split(" ｜ ")[0]
        print(tutorial_number, file_name)
        subprocess.run(
            ["ffmpeg", "-y", "-i", f"videos/{file}", f"audios/{tutorial_number}_{file_name}.mp3"],
            check=True,
        )


if __name__ == "__main__":
    main()