import tkinter as tk
from tkinter import filedialog, scrolledtext
from PIL import Image, ImageTk
import numpy as np
import matplotlib.pyplot as plt


def load_image():
    global img, img_array
    path = filedialog.askopenfilename(filetypes=[("BMP files", "*.bmp")])
    if not path:
        return
    img = Image.open(path).convert('1')  
    img_array = np.array(img)

    img_resized = img.resize((200, 200))
    tk_img = ImageTk.PhotoImage(img_resized)
    canvas.create_image(0, 0, anchor='nw', image=tk_img)
    canvas.image = tk_img

def segment_image(rows=5, cols=5):
    h, w = img_array.shape
    block_h = h // rows
    block_w = w // cols
    features = []
    for i in range(rows):
        for j in range(cols):
            block = img_array[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
            features.append(np.sum(block == 0))  
    return np.array(features)

def normalize_vector(vector):
    return vector / np.sum(vector)

def process_image():
    vector = segment_image()
    norm_vector = normalize_vector(vector)

    vector_str = "\n".join([f"{i+1}: {v}" for i, v in enumerate(vector)])
    norm_vector_str = "\n".join([f"{i+1}: {v:.4f}" for i, v in enumerate(norm_vector)])

    feature_text.delete("1.0", tk.END)
    feature_text.insert(tk.END, vector_str)

    norm_feature_text.delete("1.0", tk.END)
    norm_feature_text.insert(tk.END, norm_vector_str)

    plt.figure(figsize=(6, 2))
    plt.bar(range(len(vector)), norm_vector)
    plt.title("Normalized Feature Vector")
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.show()


# --- GUI ---
root = tk.Tk()
root.title("Feature Vector Extraction")

canvas = tk.Canvas(root, width=200, height=200, bg="white", relief="solid", bd=1)
canvas.grid(row=0, column=0, rowspan=6, padx=10, pady=10)

btn_load = tk.Button(root, text="Load Image", command=load_image, width=15)
btn_load.grid(row=0, column=1, pady=5, sticky="ew")

btn_process = tk.Button(root, text="Process", command=process_image, width=15)
btn_process.grid(row=1, column=1, pady=5, sticky="ew")

tk.Label(root, text="Feature Vector:").grid(row=2, column=1, sticky="w", padx=5)
feature_text = scrolledtext.ScrolledText(root, height=5, width=40, wrap=tk.WORD)
feature_text.grid(row=3, column=1, padx=5, pady=5)

tk.Label(root, text="Normalized Vector:").grid(row=4, column=1, sticky="w", padx=5)
norm_feature_text = scrolledtext.ScrolledText(root, height=5, width=40, wrap=tk.WORD)
norm_feature_text.grid(row=5, column=1, padx=5, pady=5)

root.mainloop()
