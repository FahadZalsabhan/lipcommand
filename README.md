# LipCommand

Train a small vocabulary of silent commands with a webcam. The browser sends a short, muted video to a local FastAPI service. MediaPipe tracks 40 lip points per frame. The classifier learns the movements of the person who recorded the examples.

[دليل التشغيل بالعربية](README_AR.txt) · [Feature extraction](starter/lipcmd/features.py) · [Classifier](starter/lipcmd/classifier.py) · [API](starter/lipcmd/api/routers)

## Try it locally

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12. On Windows run `Start_Windows.cmd`, or run the following commands from the repository root.

```sh
uv sync --frozen
uv run --frozen python prefetch.py
uv run --frozen python -m uvicorn lipcmd.api:create_app --app-dir starter --factory --host 127.0.0.1 --port 8000
```

Open [localhost](http://127.0.0.1:8000), allow camera access and add two visually distinct commands. Record at least five clips per command. Select **Train a new model**, then **Record and recognise** with a fresh example. The first setup downloads the MediaPipe landmark model.

## What the score measures

The pipeline resamples each clip to 16 frames and standardizes the resulting 1,280 coordinates inside each cross-validation fold. Logistic regression predicts a command. Below the configured 60% cutoff the app can return an unknown result.

Clips from the same session can share lighting, posture and timing. Test again on a different day and include silent, motionless clips. A high score can still accompany a wrong prediction. The vocabulary is limited to recorded commands.

## Tests and privacy

```sh
uv run --frozen python -m pytest starter/tests -m "not real_model" -q
```

The automated tests use generated clips and a fake tracker. They exercise the service without estimating real-world recognition accuracy.

Keep the server on localhost. The app processes video and stores derived landmarks, command names, local model files and recognition logs. Treat those files as sensitive. This repository excludes recordings, databases, model artifacts and logs.

Team coursework at Tuwaiq Academy, based on the supplied LipCommand starter. This version uses the logistic regression classifier.
