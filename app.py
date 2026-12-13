from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
import tf_keras
from PIL import Image, ImageTk


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "keras_model.h5"
LABELS_PATH = BASE_DIR / "model" / "labels.txt"


def load_labels(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Не знайдено файл класів: {path}")

    labels = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            label = line.strip().split(" ", 1)[-1]
            if label:
                labels.append(label)

    if not labels:
        raise ValueError(f"Файл класів порожній: {path}")
    return labels


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Не знайдено модель: {path}")
    return tf_keras.models.load_model(str(path), compile=False)


def preprocess_frame(frame: np.ndarray, size: int) -> np.ndarray:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(rgb_frame, (size, size))
    image_array = np.asarray(image, dtype=np.float32)
    image_array = (image_array / 127.5) - 1.0
    return np.expand_dims(image_array, axis=0)


class GestureApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Розпізнавання жестів")
        self.root.geometry("760x620")
        self.root.minsize(620, 520)

        self.camera = None
        self.model = None
        self.class_names = []
        self.input_size = 224
        self.running = False

        self._build_ui()
        self._load_ai()
        self._start_camera()

    def _build_ui(self) -> None:
        self.root.configure(bg="#f4f6f8")

        title = tk.Label(
            self.root,
            text="Розпізнавання жестів",
            font=("Arial", 24, "bold"),
            bg="#f4f6f8",
            fg="#1f2937",
        )
        title.pack(pady=(18, 6))

        subtitle = tk.Label(
            self.root,
            text="Покажіть жест перед камерою",
            font=("Arial", 12),
            bg="#f4f6f8",
            fg="#4b5563",
        )
        subtitle.pack(pady=(0, 12))

        self.video_label = tk.Label(
            self.root,
            bg="#111827",
            width=640,
            height=360,
        )
        self.video_label.pack(padx=20)

        result_frame = tk.Frame(self.root, bg="#ffffff", padx=18, pady=14)
        result_frame.pack(fill="x", padx=20, pady=16)

        tk.Label(
            result_frame,
            text="Результат:",
            font=("Arial", 12),
            bg="#ffffff",
            fg="#4b5563",
        ).pack(side="left")

        self.result_label = tk.Label(
            result_frame,
            text="Очікування...",
            font=("Arial", 18, "bold"),
            bg="#ffffff",
            fg="#2563eb",
        )
        self.result_label.pack(side="left", padx=8)

        self.confidence_label = tk.Label(
            result_frame,
            text="Впевненість: 0%",
            font=("Arial", 12),
            bg="#ffffff",
            fg="#4b5563",
        )
        self.confidence_label.pack(side="right")

        self.status_label = tk.Label(
            self.root,
            text="Завантаження...",
            font=("Arial", 10),
            bg="#f4f6f8",
            fg="#6b7280",
        )
        self.status_label.pack(pady=(0, 10))

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _load_ai(self) -> None:
        try:
            self.class_names = load_labels(LABELS_PATH)
            self.model = load_model(MODEL_PATH)
            input_shape = self.model.input_shape
            if len(input_shape) >= 4 and input_shape[1]:
                self.input_size = int(input_shape[1])
            self.status_label.config(
                text=f"Модель завантажено: {len(self.class_names)} класів"
            )
        except Exception as error:
            messagebox.showerror("Помилка завантаження", str(error))
            self.status_label.config(text="Модель не завантажено")

    def _start_camera(self) -> None:
        if self.model is None:
            return

        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            messagebox.showerror(
                "Помилка камери",
                "Не вдалося відкрити камеру. Перевірте, чи не використовується вона іншим застосунком.",
            )
            self.status_label.config(text="Камера недоступна")
            return

        self.running = True
        self.status_label.config(text="Камера активна")
        self._update_frame()

    def _update_frame(self) -> None:
        if not self.running or self.camera is None:
            return

        success, frame = self.camera.read()
        if not success:
            self.status_label.config(text="Не вдалося отримати кадр з камери")
            self.root.after(100, self._update_frame)
            return

        display_frame = cv2.resize(frame, (640, 360))
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=photo)
        self.video_label.image = photo

        try:
            model_input = preprocess_frame(frame, self.input_size)
            predictions = self.model.predict(model_input, verbose=0)
            probabilities = np.asarray(predictions[0]).reshape(-1)

            if probabilities.size != len(self.class_names):
                raise ValueError(
                    "Кількість результатів моделі не відповідає кількості класів у labels.txt"
                )

            index = int(np.argmax(probabilities))
            confidence = float(probabilities[index]) * 100.0
            self.result_label.config(text=self.class_names[index])
            self.confidence_label.config(text=f"Впевненість: {confidence:.1f}%")
        except Exception as error:
            self.running = False
            self.status_label.config(text=f"Помилка прогнозування: {error}")
            messagebox.showerror("Помилка прогнозування", str(error))

        if self.running:
            self.root.after(50, self._update_frame)

    def close(self) -> None:
        self.running = False
        if self.camera is not None:
            self.camera.release()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    GestureApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
